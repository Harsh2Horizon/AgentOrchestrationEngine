package orchestrator_test

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/orchestrator"
	"agentorchestra/internal/planner"
	"agentorchestra/internal/runtime"
	"agentorchestra/internal/tools"
)

// ---------------------------------------------------------------------------
// Test doubles
// ---------------------------------------------------------------------------

// fakeClient satisfies llm.Client for sessions whose planner and executor
// are injected; per-call usage feeds the token meter.
type fakeClient struct{ per llm.Usage }

func (f *fakeClient) Complete(context.Context, llm.Request) (*llm.Response, error) {
	return &llm.Response{Content: []llm.Content{llm.Text("ok")}, StopReason: llm.StopEndTurn, Usage: f.per}, nil
}
func (f *fakeClient) Model() string          { return "fake" }
func (f *fakeClient) Provider() llm.Provider { return "fake" }

// testPlanner scripts the reasoning layer.
type testPlanner struct {
	mu            sync.Mutex
	clarifyFirst  bool // ask a question until a user message arrives
	riskyNode     bool // include an approval-gated node
	replanAddNode bool // user-request replans add one extra node
	specCalls     int
	replanCalls   int
}

func (p *testPlanner) ProposeSpec(_ context.Context, pc planner.PlanningContext) (*planner.TaskSpec, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.specCalls++
	spec := &planner.TaskSpec{Goal: pc.UserGoal, Objectives: []string{pc.UserGoal}}
	if p.clarifyFirst && len(pc.UserMessages) == 0 {
		spec.ClarificationQuestions = []string{"Which directory should I work in?", "Any style constraints?", "Which language?"}
	}
	return spec, nil
}

func (p *testPlanner) ProposePlan(_ context.Context, _ planner.PlanningContext, spec *planner.TaskSpec) (*planner.PlanProposal, error) {
	nodes := []planner.Node{{
		ID: "n1", Name: "implement", Capability: "general",
		Params:             map[string]any{"instruction": spec.Goal},
		ValidationCriteria: []string{"work done"},
	}}
	var edges []planner.Edge
	if p.riskyNode {
		nodes = append(nodes, planner.Node{
			ID: "n2", Name: "deploy", Capability: "general", Risk: planner.RiskHigh,
			Params:             map[string]any{"instruction": "deploy it"},
			ValidationCriteria: []string{"deployed"},
		})
		edges = append(edges, planner.Edge{From: "n1", To: "n2", Kind: planner.EdgeSequence})
	}
	return &planner.PlanProposal{Nodes: nodes, Edges: edges}, nil
}

func (p *testPlanner) ProposeReplan(_ context.Context, _ planner.PlanningContext, plan *planner.Plan, req planner.ReplanRequest) (*planner.PlanPatch, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.replanCalls++
	if req.Trigger == planner.TriggerUserRequest && p.replanAddNode {
		id := fmt.Sprintf("extra%d", p.replanCalls)
		node := planner.Node{
			ID: id, Name: "extra work from steering", Capability: "general",
			Params:             map[string]any{"instruction": req.Details},
			ValidationCriteria: []string{"extra done"},
		}
		return &planner.PlanPatch{
			Reason: "user asked for more",
			Ops:    []planner.PatchOp{{Type: planner.PatchAddNode, Node: &node, Reason: "steering"}},
		}, nil
	}
	return nil, nil
}

// testExecutor records executed nodes; optional gates let tests hold a node
// mid-flight; optional per-node token burn draws from the session budget.
type testExecutor struct {
	mu       sync.Mutex
	executed []string
	hold     map[string]chan struct{} // node -> release gate
	started  chan string
	client   llm.Client // when set, one Complete call per node (burns budget)
}

func (e *testExecutor) Execute(ctx context.Context, node planner.ExecutableNode, _ []planner.ArtifactRef) (runtime.NodeResult, error) {
	if e.started != nil {
		e.started <- node.ID
	}
	e.mu.Lock()
	gate := e.hold[node.ID]
	e.mu.Unlock()
	if gate != nil {
		select {
		case <-gate:
		case <-ctx.Done():
			return runtime.NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed}, ctx.Err()
		}
	}
	if e.client != nil {
		if _, err := e.client.Complete(ctx, llm.Request{}); err != nil {
			return runtime.NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed, Message: err.Error()}, err
		}
	}
	e.mu.Lock()
	e.executed = append(e.executed, node.ID)
	e.mu.Unlock()
	return runtime.NodeResult{NodeID: node.ID, Status: planner.NodeStatusSucceeded, Message: "done"}, nil
}

func (e *testExecutor) ran() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]string(nil), e.executed...)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func newSession(t *testing.T, p *testPlanner, exec runtime.Executor, opts ...func(*orchestrator.Config)) *orchestrator.Session {
	t.Helper()
	cfg := orchestrator.Config{
		Client:       &fakeClient{},
		PlannerAgent: p,
		Executor:     exec,
		Registry:     tools.NewRegistry(),
		MaxRounds:    4,
	}
	for _, opt := range opts {
		opt(&cfg)
	}
	s, err := orchestrator.New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(s.Close)
	return s
}

// collect drains updates in the background and returns a getter.
func collect(s *orchestrator.Session) func() []orchestrator.Update {
	var mu sync.Mutex
	var all []orchestrator.Update
	go func() {
		for u := range s.Updates() {
			mu.Lock()
			all = append(all, u)
			mu.Unlock()
		}
	}()
	return func() []orchestrator.Update {
		mu.Lock()
		defer mu.Unlock()
		return append([]orchestrator.Update(nil), all...)
	}
}

// waitFor polls until pred passes or the deadline hits.
func waitFor(t *testing.T, what string, pred func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if pred() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func waitFinished(t *testing.T, updates func() []orchestrator.Update) orchestrator.Update {
	t.Helper()
	var fin orchestrator.Update
	waitFor(t, "run to finish", func() bool {
		for _, u := range updates() {
			if u.Kind == orchestrator.UpdateRunFinished {
				fin = u
				return true
			}
		}
		return false
	})
	return fin
}

func firstApproval(updates func() []orchestrator.Update) *orchestrator.ApprovalRequest {
	for _, u := range updates() {
		if u.Kind == orchestrator.UpdateApproval && u.Approval != nil {
			return u.Approval
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

func TestSessionLifecycleWithApproval(t *testing.T) {
	p := &testPlanner{riskyNode: true}
	exec := &testExecutor{}
	s := newSession(t, p, exec)
	updates := collect(s)

	if err := s.Submit("build the thing"); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := s.Submit("second goal"); err != orchestrator.ErrBusy {
		t.Errorf("second Submit err = %v, want ErrBusy", err)
	}

	// The risky node must surface an approval request.
	waitFor(t, "approval request", func() bool { return firstApproval(updates) != nil })
	req := firstApproval(updates)
	if req.Node.ID != "n2" {
		t.Errorf("approval for %s, want n2", req.Node.ID)
	}
	if s.PendingApprovals() != 1 {
		t.Errorf("PendingApprovals = %d, want 1", s.PendingApprovals())
	}
	req.Respond(true)
	req.Respond(false) // duplicate answers must be ignored

	fin := waitFinished(t, updates)
	if !fin.Ok {
		t.Errorf("run finished not-ok: %s", fin.Text)
	}
	if got := exec.ran(); len(got) != 2 || got[0] != "n1" || got[1] != "n2" {
		t.Errorf("executed = %v, want [n1 n2]", got)
	}
	if s.Phase() != orchestrator.PhaseIdle {
		t.Errorf("phase = %s, want idle", s.Phase())
	}

	// DAG reflects final statuses.
	dag, ok := s.DAG()
	if !ok {
		t.Fatal("no DAG snapshot")
	}
	for _, id := range []string{"n1", "n2"} {
		if dag.Nodes[id].Status != planner.NodeStatusSucceeded {
			t.Errorf("dag node %s status = %s", id, dag.Nodes[id].Status)
		}
	}
	if !dag.Nodes["n2"].ApprovalGate {
		t.Error("n2 lost its approval gate in the DAG view")
	}
}

func TestSessionApprovalDeniedBlocksNode(t *testing.T) {
	p := &testPlanner{riskyNode: true}
	exec := &testExecutor{}
	s := newSession(t, p, exec)
	updates := collect(s)

	if err := s.Submit("build the thing"); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	waitFor(t, "approval request", func() bool { return firstApproval(updates) != nil })
	firstApproval(updates).Respond(false)

	fin := waitFinished(t, updates)
	if fin.Ok {
		t.Error("run reported ok despite a denied approval")
	}
	if got := exec.ran(); len(got) != 1 || got[0] != "n1" {
		t.Errorf("executed = %v, want only n1", got)
	}
	dag, _ := s.DAG()
	if dag.Nodes["n2"].Status != planner.NodeStatusBlocked {
		t.Errorf("n2 status = %s, want blocked", dag.Nodes["n2"].Status)
	}
}

func TestSessionSteeringTriggersReplan(t *testing.T) {
	p := &testPlanner{replanAddNode: true}
	release := make(chan struct{})
	exec := &testExecutor{
		hold:    map[string]chan struct{}{"n1": release},
		started: make(chan string, 8),
	}
	s := newSession(t, p, exec)
	updates := collect(s)

	if err := s.Submit("build the thing"); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	// n1 is mid-flight; steer now.
	<-exec.started
	if err := s.Steer("also add logging everywhere"); err != nil {
		t.Fatalf("Steer: %v", err)
	}
	close(release)

	fin := waitFinished(t, updates)
	if !fin.Ok {
		t.Fatalf("run finished not-ok: %s", fin.Text)
	}
	ran := exec.ran()
	if len(ran) != 2 || ran[0] != "n1" || !strings.HasPrefix(ran[1], "extra") {
		t.Fatalf("executed = %v, want [n1 extra*]", ran)
	}
	// The patch update must be visible in the stream.
	sawPatch := false
	for _, u := range updates() {
		if u.Kind == orchestrator.UpdatePatch {
			sawPatch = true
		}
	}
	if !sawPatch {
		t.Error("no patch update emitted for the steering replan")
	}
	if p.replanCalls == 0 {
		t.Error("planner never saw the user-request replan")
	}
}

func TestSessionExplicitReplanRequest(t *testing.T) {
	p := &testPlanner{replanAddNode: true}
	release := make(chan struct{})
	exec := &testExecutor{
		hold:    map[string]chan struct{}{"n1": release},
		started: make(chan string, 8),
	}
	s := newSession(t, p, exec)
	updates := collect(s)

	if err := s.RequestReplan("nothing running yet"); err != orchestrator.ErrNoRun {
		t.Errorf("RequestReplan while idle = %v, want ErrNoRun", err)
	}
	if err := s.Submit("build the thing"); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	<-exec.started
	if err := s.RequestReplan("restructure the rest"); err != nil {
		t.Fatalf("RequestReplan: %v", err)
	}
	close(release)

	fin := waitFinished(t, updates)
	if !fin.Ok {
		t.Fatalf("run finished not-ok: %s", fin.Text)
	}
	if ran := exec.ran(); len(ran) != 2 {
		t.Fatalf("executed = %v, want n1 plus the replanned node", ran)
	}
}

func TestSessionClarificationFlow(t *testing.T) {
	p := &testPlanner{clarifyFirst: true}
	exec := &testExecutor{}
	s := newSession(t, p, exec)
	updates := collect(s)

	if err := s.Submit("do something vague"); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	waitFor(t, "clarification question", func() bool {
		for _, u := range updates() {
			if u.Kind == orchestrator.UpdateQuestion && len(u.Questions) > 0 {
				return true
			}
		}
		return false
	})
	waitFor(t, "awaiting-answer phase", func() bool { return s.Phase() == orchestrator.PhaseAwaitingAnswer })

	if err := s.Steer("work in ./src, Go, no other constraints"); err != nil {
		t.Fatalf("Steer(answer): %v", err)
	}
	fin := waitFinished(t, updates)
	if !fin.Ok {
		t.Fatalf("run finished not-ok: %s", fin.Text)
	}
	if got := exec.ran(); len(got) != 1 || got[0] != "n1" {
		t.Errorf("executed = %v, want [n1]", got)
	}
	if p.specCalls < 2 {
		t.Errorf("specCalls = %d, want >= 2 (question round + answered round)", p.specCalls)
	}
}

func TestSessionTokenBudgetStopsReplanning(t *testing.T) {
	p := &testPlanner{replanAddNode: true}
	release := make(chan struct{})
	client := &fakeClient{per: llm.Usage{InputTokens: 400, OutputTokens: 100}}
	exec := &testExecutor{
		hold:    map[string]chan struct{}{"n1": release},
		started: make(chan string, 8),
	}
	s := newSession(t, p, exec, func(cfg *orchestrator.Config) {
		cfg.Client = client
		cfg.MaxTokens = 500 // one executor call exhausts it
	})
	exec.client = s.Client() // node execution draws from the session budget
	updates := collect(s)

	if err := s.Submit("build the thing"); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	<-exec.started
	if err := s.Steer("also do more work"); err != nil {
		t.Fatalf("Steer: %v", err)
	}
	close(release)

	fin := waitFinished(t, updates)
	if fin.Ok {
		t.Error("run reported ok but the budget should have stopped the steering replan")
	}
	sawBudget := false
	for _, u := range updates() {
		if u.Kind == orchestrator.UpdateWarn && strings.Contains(u.Text, "budget") {
			sawBudget = true
		}
	}
	if !sawBudget {
		t.Error("no budget-exhausted warning emitted")
	}
	if ran := exec.ran(); len(ran) != 1 {
		t.Errorf("executed = %v, want just n1 (no replanned node under an exhausted budget)", ran)
	}

	used, requests, limit := s.TokenUsage()
	if used.InputTokens != 400 || used.OutputTokens != 100 || requests != 1 || limit != 500 {
		t.Errorf("TokenUsage = %+v/%d/%d, want 400+100 over 1 request, limit 500", used, requests, limit)
	}

	// Raising the limit lets a new goal proceed.
	s.SetTokenLimit(10_000)
	if _, _, limit := s.TokenUsage(); limit != 10_000 {
		t.Errorf("limit = %d, want 10000", limit)
	}
}

func TestSessionStopCancelsRun(t *testing.T) {
	p := &testPlanner{}
	release := make(chan struct{}) // never closed; Stop must unblock
	exec := &testExecutor{
		hold:    map[string]chan struct{}{"n1": release},
		started: make(chan string, 8),
	}
	s := newSession(t, p, exec)
	updates := collect(s)

	if err := s.Submit("build the thing"); err != nil {
		t.Fatalf("Submit: %v", err)
	}
	<-exec.started
	s.Stop()

	fin := waitFinished(t, updates)
	if fin.Ok {
		t.Error("stopped run reported ok")
	}
	waitFor(t, "idle after stop", func() bool { return s.Phase() == orchestrator.PhaseIdle })

	// The session must accept a fresh goal afterwards.
	exec.hold = nil
	if err := s.Submit("try again"); err != nil {
		t.Fatalf("Submit after stop: %v", err)
	}
}
