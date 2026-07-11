package runtime_test

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/planner"
	"agentorchestra/internal/runtime"
)

// fakeExecutor succeeds unless the node ID is listed in fail; failN limits
// how many times a node fails before succeeding (0 = always).
type fakeExecutor struct {
	mu       sync.Mutex
	fail     map[string]int // node -> failures before success; -1 = always fail
	attempts map[string]int
}

func (f *fakeExecutor) Execute(_ context.Context, node planner.ExecutableNode, _ []planner.ArtifactRef) (runtime.NodeResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.attempts == nil {
		f.attempts = map[string]int{}
	}
	f.attempts[node.ID]++
	limit, failing := f.fail[node.ID]
	if failing && (limit < 0 || f.attempts[node.ID] <= limit) {
		return runtime.NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed, Message: "boom"},
			fmt.Errorf("node %s failed", node.ID)
	}
	return runtime.NodeResult{
		NodeID: node.ID, Status: planner.NodeStatusSucceeded, Message: "ok",
		Artifacts: []planner.ArtifactRef{{ID: node.ID + "/out", Name: "out-" + node.ID, ProducedBy: node.ID}},
	}, nil
}

func compiled(t *testing.T, nodes []planner.Node, edges []planner.Edge) *planner.ExecutablePlan {
	t.Helper()
	plan := &planner.Plan{
		ID: "plan-t-v1", TaskID: "t", Version: 1, Goal: "test",
		Nodes: nodes, Edges: edges,
		Validation: planner.ValidationPlan{SuccessCriteria: []string{"done"}},
		Status:     planner.PlanStatusValidated,
	}
	ep, err := planner.TopoCompiler{}.Compile(context.Background(), plan)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	return ep
}

func node(id string, retries int, deps ...string) (planner.Node, []planner.Edge) {
	n := planner.Node{
		ID: id, Name: id, Capability: "general", AssignedAgent: "a",
		Retry:              planner.RetryPolicy{MaxAttempts: retries, InitialBackoff: time.Millisecond, BackoffMultiplier: 1},
		ValidationCriteria: []string{"ok"},
		Status:             planner.NodeStatusPending,
	}
	var edges []planner.Edge
	for _, d := range deps {
		edges = append(edges, planner.Edge{From: d, To: id, Kind: planner.EdgeSequence})
	}
	return n, edges
}

func TestSchedulerRunsChainAndPassesArtifacts(t *testing.T) {
	n1, _ := node("n1", 1)
	n2, e2 := node("n2", 1, "n1")
	n2.Inputs = []string{"out-n1"}
	ep := compiled(t, []planner.Node{n1, n2}, e2)

	exec := &fakeExecutor{}
	log := runtime.NewExecutionLog(nil)
	var events []planner.Event
	s := &runtime.LayeredScheduler{Log: log}
	report, err := s.RunWithReport(context.Background(), ep, exec, func(ev planner.Event) { events = append(events, ev) })
	if err != nil {
		t.Fatalf("RunWithReport: %v", err)
	}
	if !report.Completed() {
		t.Fatalf("report not completed: %+v", report.Statuses)
	}
	if len(report.Artifacts) != 2 {
		t.Errorf("artifacts = %d, want 2", len(report.Artifacts))
	}

	// The log must carry both nodes with full timelines.
	snap := log.Snapshot()
	if len(snap) != 2 {
		t.Fatalf("log has %d nodes, want 2", len(snap))
	}
	for _, e := range snap {
		if e.Status != planner.NodeStatusSucceeded {
			t.Errorf("node %s log status = %s", e.NodeID, e.Status)
		}
		if len(e.Transitions) == 0 {
			t.Errorf("node %s has no transitions", e.NodeID)
		}
	}

	var started, succeeded int
	for _, ev := range events {
		switch ev.Type {
		case planner.EventNodeStarted:
			started++
		case planner.EventNodeSucceeded:
			succeeded++
		}
	}
	if started != 2 || succeeded != 2 {
		t.Errorf("events started/succeeded = %d/%d, want 2/2", started, succeeded)
	}
}

func TestSchedulerRetriesThenSucceeds(t *testing.T) {
	n1, _ := node("n1", 3)
	ep := compiled(t, []planner.Node{n1}, nil)

	exec := &fakeExecutor{fail: map[string]int{"n1": 2}} // fail twice, succeed third
	s := &runtime.LayeredScheduler{}
	report, err := s.RunWithReport(context.Background(), ep, exec, nil)
	if err != nil {
		t.Fatalf("RunWithReport: %v", err)
	}
	if report.Statuses["n1"] != planner.NodeStatusSucceeded {
		t.Errorf("n1 = %s, want succeeded", report.Statuses["n1"])
	}
	if exec.attempts["n1"] != 3 {
		t.Errorf("attempts = %d, want 3", exec.attempts["n1"])
	}
}

func TestSchedulerDoesNotRetryBudgetErrors(t *testing.T) {
	n1, _ := node("n1", 5)
	ep := compiled(t, []planner.Node{n1}, nil)

	exec := &budgetFailExecutor{}
	s := &runtime.LayeredScheduler{}
	report, err := s.RunWithReport(context.Background(), ep, exec, nil)
	if err != nil {
		t.Fatalf("RunWithReport: %v", err)
	}
	if report.Statuses["n1"] != planner.NodeStatusFailed {
		t.Errorf("n1 = %s, want failed", report.Statuses["n1"])
	}
	if exec.attempts != 1 {
		t.Errorf("attempts = %d, want 1 (budget errors must not retry)", exec.attempts)
	}
}

type budgetFailExecutor struct{ attempts int }

func (e *budgetFailExecutor) Execute(_ context.Context, node planner.ExecutableNode, _ []planner.ArtifactRef) (runtime.NodeResult, error) {
	e.attempts++
	return runtime.NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed},
		fmt.Errorf("agent run: %w", llm.ErrTokenBudget)
}

func TestSchedulerBlocksDownstreamOfFailure(t *testing.T) {
	n1, _ := node("n1", 1)
	n2, e2 := node("n2", 1, "n1")
	n3, _ := node("n3", 1) // independent branch keeps running
	ep := compiled(t, []planner.Node{n1, n2, n3}, e2)

	exec := &fakeExecutor{fail: map[string]int{"n1": -1}}
	s := &runtime.LayeredScheduler{}
	report, err := s.RunWithReport(context.Background(), ep, exec, nil)
	if err != nil {
		t.Fatalf("RunWithReport: %v", err)
	}
	if report.Statuses["n1"] != planner.NodeStatusFailed {
		t.Errorf("n1 = %s, want failed", report.Statuses["n1"])
	}
	if report.Statuses["n2"] != planner.NodeStatusBlocked {
		t.Errorf("n2 = %s, want blocked", report.Statuses["n2"])
	}
	if report.Statuses["n3"] != planner.NodeStatusSucceeded {
		t.Errorf("n3 = %s, want succeeded (parallel branch)", report.Statuses["n3"])
	}
	if len(report.Failed) != 1 || report.Failed[0] != "n1" {
		t.Errorf("Failed = %v, want [n1]", report.Failed)
	}
}

func TestSchedulerSkipsCompletedNodes(t *testing.T) {
	n1, _ := node("n1", 1)
	n2, e2 := node("n2", 1, "n1")
	ep := compiled(t, []planner.Node{n1, n2}, e2)

	exec := &fakeExecutor{}
	s := &runtime.LayeredScheduler{Skip: map[string]bool{"n1": true}}
	report, err := s.RunWithReport(context.Background(), ep, exec, nil)
	if err != nil {
		t.Fatalf("RunWithReport: %v", err)
	}
	if exec.attempts["n1"] != 0 {
		t.Errorf("skipped node n1 was executed %d time(s)", exec.attempts["n1"])
	}
	if report.Statuses["n2"] != planner.NodeStatusSucceeded {
		t.Errorf("n2 = %s, want succeeded on top of skipped n1", report.Statuses["n2"])
	}
}

func TestSchedulerHonorsApprovalGate(t *testing.T) {
	n1, _ := node("n1", 1)
	n1.RequiresApproval = true
	ep := compiled(t, []planner.Node{n1}, nil)
	if !ep.Nodes["n1"].ApprovalGate {
		t.Fatal("compiler did not emit an approval gate")
	}

	// Denied: node blocks, executor never runs.
	exec := &fakeExecutor{}
	s := &runtime.LayeredScheduler{Approval: func(planner.ExecutableNode) bool { return false }}
	report, _ := s.RunWithReport(context.Background(), ep, exec, nil)
	if report.Statuses["n1"] != planner.NodeStatusBlocked || exec.attempts["n1"] != 0 {
		t.Errorf("denied gate: status=%s attempts=%d", report.Statuses["n1"], exec.attempts["n1"])
	}

	// Granted: node runs.
	s.Approval = func(planner.ExecutableNode) bool { return true }
	report, _ = s.RunWithReport(context.Background(), ep, exec, nil)
	if report.Statuses["n1"] != planner.NodeStatusSucceeded {
		t.Errorf("granted gate: status=%s", report.Statuses["n1"])
	}
}
