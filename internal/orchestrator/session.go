// Package orchestrator is the interactive layer over the planner and
// runtime: one Session owns a task's whole life — agentic planning,
// layer-by-layer execution, live steering, human approval gates, dynamic
// replanning and token budgeting — and streams everything it does as
// Updates. Frontends (the cmd/orchestra CLI, tests, a future server) drive
// it entirely through methods; nothing here touches a terminal.
package orchestrator

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/memory"
	"agentorchestra/internal/planner"
	"agentorchestra/internal/runtime"
	"agentorchestra/internal/tools"
)

var (
	ErrBusy     = errors.New("orchestrator: a task is already running")
	ErrNoRun    = errors.New("orchestrator: no task is running")
	ErrNoAnswer = errors.New("orchestrator: the planner is not waiting for an answer")
	ErrNoClient = errors.New("orchestrator: config requires an llm client")
)

// Config wires a Session. Client is required; everything else has working
// defaults so the CLI stays thin. PlannerAgent and Executor are injectable
// for tests and for embedding the session in other harnesses.
type Config struct {
	Client       llm.Client
	PlannerAgent planner.PlannerAgent // default: planner.NewLLMPlannerAgent(metered client)
	Executor     runtime.Executor     // default: runtime.AgentExecutor over Registry
	Registry     *tools.Registry      // default: coding tools jailed to Workspace
	Memory       *memory.Manager      // default: memory.NewManager over the metered client
	Workspace    string               // required unless Registry or Executor is supplied
	TaskID       string               // default "task-cli"
	MaxTokens    int64                // initial token budget; 0 = unlimited
	AutoApprove  bool
	MaxRounds    int // execute/replan rounds per goal; default 6
	Logger       planner.Logger
}

// Session is one interactive orchestration session. All exported methods are
// safe to call from any goroutine.
type Session struct {
	cfg      Config
	client   llm.Client // metered
	meter    *llm.Meter
	engine   *planner.Engine
	registry *tools.Registry
	memory   *memory.Manager
	execLog  *runtime.ExecutionLog
	executor runtime.Executor
	taskID   string

	updates chan Update
	dropped atomic.Int64

	phase       atomic.Int32
	autoApprove atomic.Bool
	pendingAppr atomic.Int32

	mu           sync.Mutex
	goal         string
	pc           planner.PlanningContext
	plan         *planner.Plan
	lastExec     *planner.ExecutablePlan
	statuses     map[string]planner.NodeStatus
	completed    map[string]bool
	instructions []string    // every steering line for this goal (fed to node prompts)
	pendingSteer []string    // steering not yet folded into a replan
	replanAsk    string      // non-empty when the user requested a replan
	answerCh     chan string // non-nil while awaiting a clarification answer
	runCtx       context.Context
	runCancel    context.CancelFunc

	wg sync.WaitGroup
}

// New builds a Session. The client is wrapped in a token meter shared by the
// planner, the node executors and the memory manager, so /tokens and the
// budget cover every model call the session makes.
func New(cfg Config) (*Session, error) {
	if cfg.Client == nil {
		return nil, ErrNoClient
	}
	s := &Session{cfg: cfg, updates: make(chan Update, 1024)}
	s.autoApprove.Store(cfg.AutoApprove)

	s.taskID = cfg.TaskID
	if s.taskID == "" {
		s.taskID = "task-cli"
	}

	logger := cfg.Logger
	if logger == nil {
		logger = &sessionLogger{s: s}
	}

	s.meter = llm.NewMeter(cfg.MaxTokens)
	s.client = s.meter.Wrap(cfg.Client)

	s.registry = cfg.Registry
	if s.registry == nil {
		s.registry = tools.NewRegistry()
		if cfg.Workspace != "" {
			if err := tools.RegisterCodingTools(s.registry, tools.Workspace{Root: cfg.Workspace}); err != nil {
				return nil, fmt.Errorf("orchestrator: registering coding tools: %w", err)
			}
		}
	}

	s.memory = cfg.Memory
	if s.memory == nil {
		s.memory = memory.NewManager(nil, nil, s.client)
	}

	s.execLog = runtime.NewExecutionLog(logger)

	agent := cfg.PlannerAgent
	if agent == nil {
		agent = planner.NewLLMPlannerAgent(s.client, planner.WithPlannerLogger(logger))
	}
	s.engine = planner.NewEngine(planner.WithAgent(agent), planner.WithLogger(logger))

	s.executor = cfg.Executor
	if s.executor == nil {
		s.executor = &runtime.AgentExecutor{
			LLM: s.client, Tools: s.registry, Memory: s.memory, Log: s.execLog,
			TaskID: s.taskID, ExtraContext: s.steeringContext,
		}
	}
	return s, nil
}

// ---------------------------------------------------------------------------
// Introspection
// ---------------------------------------------------------------------------

// Updates is the session's live event stream. Consume it continuously; if
// the buffer overflows, updates are dropped (see Dropped) rather than
// blocking execution.
func (s *Session) Updates() <-chan Update { return s.updates }

// Dropped reports how many updates were discarded because nothing drained
// the stream fast enough.
func (s *Session) Dropped() int64 { return s.dropped.Load() }

func (s *Session) Phase() Phase { return Phase(s.phase.Load()) }

// PendingApprovals is how many sensitive actions are currently waiting on a
// human decision.
func (s *Session) PendingApprovals() int { return int(s.pendingAppr.Load()) }

// Client returns the metered client, so embedders draw from the same budget.
func (s *Session) Client() llm.Client { return s.client }

// TokenUsage returns tokens used, model requests made, and the limit
// (0 = unlimited).
func (s *Session) TokenUsage() (used llm.Usage, requests, limit int64) {
	u, r := s.meter.Used()
	return u, r, s.meter.Limit()
}

// SetTokenLimit caps total tokens (input+output) across all model calls.
// 0 removes the cap. Takes effect on the next model request.
func (s *Session) SetTokenLimit(limit int64) { s.meter.SetLimit(limit) }

func (s *Session) SetAutoApprove(on bool) { s.autoApprove.Store(on) }
func (s *Session) AutoApprove() bool      { return s.autoApprove.Load() }

func (s *Session) Goal() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.goal
}

// Plan returns a copy of the active logical plan, or nil.
func (s *Session) Plan() *planner.Plan {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.plan.Clone()
}

// ExecutionSummary renders the per-node execution log.
func (s *Session) ExecutionSummary() string { return s.execLog.Summary() }

// NodeExecutions exposes the raw execution log records.
func (s *Session) NodeExecutions() []runtime.NodeExecution { return s.execLog.Snapshot() }

// Memories lists everything the memory manager currently holds.
func (s *Session) Memories(ctx context.Context) ([]memory.Memory, error) {
	return s.memory.Store().List(ctx, memory.Filter{})
}

// DAG snapshots the executable graph with live node statuses. ok is false
// before the first plan compiles.
func (s *Session) DAG() (DAGView, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.lastExec == nil {
		return DAGView{}, false
	}
	view := DAGView{
		PlanID:  s.lastExec.PlanID,
		Version: s.lastExec.Version,
		Goal:    s.lastExec.Goal,
		Order:   append([]string(nil), s.lastExec.Order...),
		Edges:   append([]planner.Edge(nil), s.lastExec.Edges...),
		Nodes:   make(map[string]DAGNode, len(s.lastExec.Nodes)),
	}
	for _, layer := range s.lastExec.Layers {
		view.Layers = append(view.Layers, append([]string(nil), layer...))
	}
	for id, n := range s.lastExec.Nodes {
		status := s.statuses[id]
		if status == "" {
			status = planner.NodeStatusPending
		}
		view.Nodes[id] = DAGNode{
			ID: n.ID, Name: n.Name, Capability: n.Capability,
			Tool: n.ToolName, Agent: n.AgentID, Risk: n.Risk,
			DependsOn:    append([]string(nil), n.DependsOn...),
			Status:       status,
			ApprovalGate: n.ApprovalGate,
		}
	}
	return view, true
}

// ---------------------------------------------------------------------------
// Control surface
// ---------------------------------------------------------------------------

// Submit starts a new task. Fails with ErrBusy while one is in flight.
func (s *Session) Submit(goal string) error {
	goal = strings.TrimSpace(goal)
	if goal == "" {
		return errors.New("orchestrator: empty goal")
	}
	if !s.phase.CompareAndSwap(int32(PhaseIdle), int32(PhasePlanning)) {
		return ErrBusy
	}

	ctx, cancel := context.WithCancel(context.Background())
	s.mu.Lock()
	s.goal = goal
	s.plan = nil
	s.lastExec = nil
	s.statuses = make(map[string]planner.NodeStatus)
	s.completed = make(map[string]bool)
	s.instructions = nil
	s.pendingSteer = nil
	s.replanAsk = ""
	s.runCtx, s.runCancel = ctx, cancel
	s.pc = planner.PlanningContext{
		TaskID:   s.taskID,
		UserGoal: goal,
		Agents: []planner.AgentCapability{{
			ID: "agent-coder", Name: "Coding agent",
			Description: "LLM agent with filesystem, search and shell tools",
			Skills:      []string{"*"}, MaxRisk: planner.RiskCritical, Available: true,
		}},
		Tools:  s.registry.Capabilities(),
		Budget: planner.Budget{MaxNodes: 20, MaxTokens: s.meter.Limit()},
	}
	s.mu.Unlock()

	s.wg.Add(1)
	go s.runTask(ctx, goal)
	return nil
}

// Steer feeds the session a plain user line while a task is active. During
// planning clarification it answers the planner's questions; during a run it
// becomes (a) extra context for every node dispatched from now on and (b) a
// replan trigger at the next round boundary.
func (s *Session) Steer(text string) error {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	switch s.Phase() {
	case PhaseAwaitingAnswer:
		s.mu.Lock()
		ch := s.answerCh
		s.mu.Unlock()
		if ch == nil {
			return ErrNoAnswer
		}
		select {
		case ch <- text:
			return nil
		default:
			return ErrNoAnswer
		}
	case PhasePlanning, PhaseRunning:
		s.mu.Lock()
		s.instructions = append(s.instructions, text)
		s.pendingSteer = append(s.pendingSteer, text)
		s.pc.UserMessages = append(s.pc.UserMessages, planner.Message{Role: "user", Content: text, At: time.Now()})
		s.mu.Unlock()
		s.emit(Update{Kind: UpdateInfo, Text: "instruction noted — applies to nodes from now on; the planner reviews it at the next round boundary"})
		return nil
	default:
		return ErrNoRun
	}
}

// RequestReplan asks the planner to revise the plan at the next round
// boundary without restarting the process or losing completed nodes.
func (s *Session) RequestReplan(reason string) error {
	if p := s.Phase(); p != PhaseRunning && p != PhasePlanning {
		return ErrNoRun
	}
	if strings.TrimSpace(reason) == "" {
		reason = "user requested a replan of the remaining work"
	}
	s.mu.Lock()
	s.replanAsk = reason
	s.mu.Unlock()
	s.emit(Update{Kind: UpdateInfo, Text: "replan queued — the planner will revise the DAG at the next round boundary"})
	return nil
}

// Stop cancels the in-flight run (pending approvals are denied, running
// nodes are abandoned). The session returns to idle and can accept a new
// goal.
func (s *Session) Stop() {
	s.mu.Lock()
	cancel := s.runCancel
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// Close stops any run and waits for the worker to exit.
func (s *Session) Close() {
	s.Stop()
	s.wg.Wait()
}

// ---------------------------------------------------------------------------
// The run loop
// ---------------------------------------------------------------------------

func (s *Session) runTask(ctx context.Context, goal string) {
	defer s.wg.Done()
	ok := s.runTaskInner(ctx, goal)

	used, _ := s.meter.Used()
	s.phase.Store(int32(PhaseIdle))
	s.emit(Update{
		Kind: UpdateRunFinished, Ok: ok,
		Text: fmt.Sprintf("tokens used so far: %d in / %d out", used.InputTokens, used.OutputTokens),
	})
}

func (s *Session) runTaskInner(ctx context.Context, goal string) bool {
	plan, ok := s.planWithClarification(ctx)
	if !ok {
		return false
	}
	s.adoptPlan(plan)

	maxRounds := s.cfg.MaxRounds
	if maxRounds <= 0 {
		maxRounds = 6
	}

	for round := 1; round <= maxRounds; round++ {
		if ctx.Err() != nil {
			s.emit(Update{Kind: UpdateWarn, Text: "run stopped"})
			return false
		}

		exec, err := s.engine.CompilePlan(ctx, plan)
		if err != nil {
			s.emit(Update{Kind: UpdateError, Text: fmt.Sprintf("compile failed: %v", err)})
			return false
		}
		s.adoptExec(exec)

		s.phase.Store(int32(PhaseRunning))
		s.emit(Update{Kind: UpdateInfo, Text: fmt.Sprintf("round %d: executing plan v%d (%d node(s), %d layer(s))",
			round, exec.Version, len(exec.Nodes), len(exec.Layers))})

		scheduler := &runtime.LayeredScheduler{
			Log:      s.execLog,
			Skip:     s.completedSet(),
			Approval: s.approve,
		}
		report, err := scheduler.RunWithReport(ctx, exec, s.executor, s.sink)
		if err != nil {
			s.emit(Update{Kind: UpdateWarn, Text: fmt.Sprintf("run interrupted: %v", err)})
			return false
		}
		s.absorbReport(plan, report)

		steer, replanAsk := s.drainControl()

		switch {
		case len(report.Failed) > 0:
			if s.budgetExhausted() {
				return false
			}
			next := s.replanFailures(ctx, plan, report)
			if next == nil {
				s.emit(Update{Kind: UpdateError, Text: fmt.Sprintf("no recovery plan for failed node(s) %v; stopping", report.Failed)})
				return false
			}
			plan = next
			continue

		case replanAsk != "" || len(steer) > 0:
			if s.budgetExhausted() {
				return false
			}
			next := s.replanForUser(ctx, replanAsk, steer)
			if next != nil {
				plan = next
				continue
			}
			if report.Completed() {
				s.emit(Update{Kind: UpdateInfo, Text: "plan unchanged and all nodes done"})
				return true
			}
			s.emit(Update{Kind: UpdateWarn, Text: "plan unchanged but nodes remain blocked; stopping"})
			return false

		case report.Completed():
			s.emit(Update{Kind: UpdateInfo, Text: "all nodes succeeded"})
			return true

		default:
			// Blocked nodes (e.g. denied approvals) with nothing queued to
			// change the plan: rerunning the same DAG would just re-ask.
			s.emit(Update{Kind: UpdateWarn, Text: "nodes are blocked and no new instructions arrived; stopping"})
			return false
		}
	}
	s.emit(Update{Kind: UpdateWarn, Text: fmt.Sprintf("giving up after %d rounds", maxRounds)})
	return false
}

// planWithClarification runs CreatePlan, looping through the ask-the-user
// gate: questions go out as an update, the next Steer call is the answer.
func (s *Session) planWithClarification(ctx context.Context) (*planner.Plan, bool) {
	for {
		s.phase.Store(int32(PhasePlanning))
		s.mu.Lock()
		pc := s.pc
		s.mu.Unlock()

		plan, err := s.engine.CreatePlan(ctx, pc)
		var clarify *planner.ClarificationNeededError
		switch {
		case err == nil:
			return plan, true

		case errors.As(err, &clarify):
			s.emit(Update{Kind: UpdateQuestion, Questions: clarify.Questions,
				Text: "the planner needs more detail before it can plan"})
			answer, ok := s.waitForAnswer(ctx)
			if !ok {
				s.emit(Update{Kind: UpdateWarn, Text: "run stopped while waiting for an answer"})
				return nil, false
			}
			s.mu.Lock()
			s.pc.UserMessages = append(s.pc.UserMessages, planner.Message{Role: "user", Content: answer, At: time.Now()})
			// The answer is context, not a new goal; keep the goal stable.
			s.mu.Unlock()
			s.emit(Update{Kind: UpdateInfo, Text: "answer received; planning again"})

		default:
			s.emit(Update{Kind: UpdateError, Text: fmt.Sprintf("planning failed: %v", err)})
			return nil, false
		}
	}
}

func (s *Session) waitForAnswer(ctx context.Context) (string, bool) {
	ch := make(chan string, 1)
	s.mu.Lock()
	s.answerCh = ch
	s.mu.Unlock()
	s.phase.Store(int32(PhaseAwaitingAnswer))
	defer func() {
		s.mu.Lock()
		s.answerCh = nil
		s.mu.Unlock()
	}()
	select {
	case answer := <-ch:
		return answer, true
	case <-ctx.Done():
		return "", false
	}
}

// replanFailures feeds failed-node events into the engine and applies the
// first patch it proposes.
func (s *Session) replanFailures(ctx context.Context, plan *planner.Plan, report runtime.RunReport) *planner.Plan {
	s.mu.Lock()
	pc := s.pc
	s.mu.Unlock()

	for _, nodeID := range report.Failed {
		res := report.Results[nodeID]
		attempts := planner.DefaultRetryPolicy().MaxAttempts
		if n := plan.NodeByID(nodeID); n != nil && n.Retry.MaxAttempts > 0 {
			attempts = n.Retry.MaxAttempts
		}
		patch, err := s.engine.HandleEvent(ctx, pc, planner.Event{
			Type: planner.EventNodeFailed, NodeID: nodeID, Message: res.Message,
			Payload: map[string]string{"attempts": strconv.Itoa(attempts)},
		})
		if err != nil {
			s.emit(Update{Kind: UpdateError, Text: fmt.Sprintf("replanning %s: %v", nodeID, err)})
			return nil
		}
		if patch == nil || len(patch.Ops) == 0 {
			continue
		}
		return s.applyPatch(ctx, patch)
	}
	return nil
}

// replanForUser folds queued steering / an explicit replan request into a
// planner revision. Returns nil when the planner keeps the plan as-is.
func (s *Session) replanForUser(ctx context.Context, reason string, steer []string) *planner.Plan {
	s.mu.Lock()
	pc := s.pc
	s.mu.Unlock()

	var details strings.Builder
	if reason != "" {
		details.WriteString(reason)
	}
	for _, line := range steer {
		if details.Len() > 0 {
			details.WriteString("\n")
		}
		details.WriteString("user instruction: " + line)
	}

	patch, err := s.engine.Replan(ctx, pc, planner.ReplanRequest{
		Trigger: planner.TriggerUserRequest,
		Details: details.String(),
	})
	if err != nil {
		s.emit(Update{Kind: UpdateError, Text: fmt.Sprintf("replan failed: %v", err)})
		return nil
	}
	if patch == nil || len(patch.Ops) == 0 {
		return nil
	}
	return s.applyPatch(ctx, patch)
}

func (s *Session) applyPatch(ctx context.Context, patch *planner.PlanPatch) *planner.Plan {
	next, err := s.engine.ApplyPatch(ctx, patch.PlanID, *patch)
	if err != nil {
		s.emit(Update{Kind: UpdateError, Text: fmt.Sprintf("applying patch: %v", err)})
		return nil
	}
	s.adoptPlan(next)
	s.emit(Update{Kind: UpdatePatch, Text: fmt.Sprintf("plan revised to v%d: %s (%d op(s))",
		next.Version, patch.Reason, len(patch.Ops))})
	return next
}

// ---------------------------------------------------------------------------
// Scheduler integration
// ---------------------------------------------------------------------------

// approve is the scheduler's ApprovalFunc: it publishes an ApprovalRequest
// and blocks the gated node until the user (or auto-approve) decides.
func (s *Session) approve(node planner.ExecutableNode) bool {
	if s.autoApprove.Load() {
		s.emit(Update{Kind: UpdateInfo, NodeID: node.ID,
			Text: fmt.Sprintf("auto-approved %s (%s, risk=%s)", node.ID, node.Name, node.Risk)})
		return true
	}
	s.mu.Lock()
	ctx := s.runCtx
	s.mu.Unlock()
	if ctx == nil {
		return false
	}

	req := newApprovalRequest(node)
	s.pendingAppr.Add(1)
	defer s.pendingAppr.Add(-1)
	s.emit(Update{Kind: UpdateApproval, NodeID: node.ID, Approval: req,
		Text: fmt.Sprintf("%s (%s) wants to run — capability=%s tool=%s risk=%s",
			node.ID, node.Name, node.Capability, node.ToolName, node.Risk)})
	return req.wait(ctx)
}

// sink converts scheduler events into UI updates and live status tracking.
func (s *Session) sink(ev planner.Event) {
	if ev.NodeID != "" {
		var status planner.NodeStatus
		switch ev.Type {
		case planner.EventNodeStarted:
			status = planner.NodeStatusRunning
		case planner.EventNodeSucceeded:
			status = planner.NodeStatusSucceeded
		case planner.EventNodeFailed:
			status = planner.NodeStatusFailed
		case planner.EventNodeBlocked:
			status = planner.NodeStatusBlocked
		}
		if status != "" {
			s.mu.Lock()
			s.statuses[ev.NodeID] = status
			s.mu.Unlock()
		}
	}

	switch ev.Type {
	case planner.EventNodeStarted:
		s.emit(Update{Kind: UpdateNodeStarted, NodeID: ev.NodeID, Text: s.nodeName(ev.NodeID)})
	case planner.EventNodeSucceeded:
		s.emit(Update{Kind: UpdateNodeSucceeded, NodeID: ev.NodeID, Text: ev.Message})
	case planner.EventNodeFailed:
		s.emit(Update{Kind: UpdateNodeFailed, NodeID: ev.NodeID, Text: ev.Message})
	case planner.EventNodeBlocked:
		s.emit(Update{Kind: UpdateNodeBlocked, NodeID: ev.NodeID, Text: ev.Message})
	case planner.EventApprovalGranted:
		s.emit(Update{Kind: UpdateInfo, NodeID: ev.NodeID, Text: "approval granted"})
	}
}

// steeringContext is the AgentExecutor hook: nodes dispatched after a Steer
// call see the accumulated instructions immediately.
func (s *Session) steeringContext(_ context.Context, _ planner.ExecutableNode) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.instructions) == 0 {
		return ""
	}
	return "- " + strings.Join(s.instructions, "\n- ")
}

// ---------------------------------------------------------------------------
// State bookkeeping
// ---------------------------------------------------------------------------

func (s *Session) adoptPlan(plan *planner.Plan) {
	s.mu.Lock()
	s.plan = plan
	keep := make(map[string]planner.NodeStatus, len(plan.Nodes))
	for _, n := range plan.Nodes {
		if st, ok := s.statuses[n.ID]; ok {
			keep[n.ID] = st
		} else {
			keep[n.ID] = planner.NodeStatusPending
		}
	}
	s.statuses = keep
	s.mu.Unlock()

	var b strings.Builder
	fmt.Fprintf(&b, "plan %s v%d — %d node(s)", plan.ID, plan.Version, len(plan.Nodes))
	for _, n := range plan.Nodes {
		gate := ""
		if n.RequiresApproval {
			gate = " [needs approval]"
		}
		fmt.Fprintf(&b, "\n  %s: %s (%s, risk=%s)%s", n.ID, n.Name, n.Capability, n.Risk, gate)
	}
	s.emit(Update{Kind: UpdatePlan, Text: b.String()})
}

func (s *Session) adoptExec(exec *planner.ExecutablePlan) {
	s.mu.Lock()
	s.lastExec = exec
	s.mu.Unlock()
}

func (s *Session) absorbReport(plan *planner.Plan, report runtime.RunReport) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for id, st := range report.Statuses {
		s.statuses[id] = st
		if st == planner.NodeStatusSucceeded {
			s.completed[id] = true
		}
	}
	s.pc.CurrentState = planner.TaskState{
		Status:       planner.TaskStatusRunning,
		ActivePlanID: plan.ID,
		NodeStatuses: report.Statuses,
		NodeAttempts: map[string]int{},
		Artifacts:    report.Artifacts,
	}
	for _, id := range report.Failed {
		attempts := planner.DefaultRetryPolicy().MaxAttempts
		if n := plan.NodeByID(id); n != nil && n.Retry.MaxAttempts > 0 {
			attempts = n.Retry.MaxAttempts
		}
		s.pc.CurrentState.NodeAttempts[id] = attempts
	}
	s.pc.Artifacts = append(s.pc.Artifacts, report.Artifacts...)
}

func (s *Session) completedSet() map[string]bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]bool, len(s.completed))
	for id := range s.completed {
		out[id] = true
	}
	return out
}

func (s *Session) drainControl() (steer []string, replanAsk string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	steer = s.pendingSteer
	replanAsk = s.replanAsk
	s.pendingSteer = nil
	s.replanAsk = ""
	return steer, replanAsk
}

func (s *Session) budgetExhausted() bool {
	if !s.meter.Exceeded() {
		return false
	}
	used, _ := s.meter.Used()
	s.emit(Update{Kind: UpdateWarn, Text: fmt.Sprintf(
		"token budget exhausted (%d/%d used) — raise it with a higher limit and resubmit or replan",
		used.InputTokens+used.OutputTokens, s.meter.Limit())})
	return true
}

func (s *Session) nodeName(id string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.lastExec != nil {
		if n, ok := s.lastExec.Nodes[id]; ok {
			return n.Name
		}
	}
	return id
}

func (s *Session) emit(u Update) {
	if u.Time.IsZero() {
		u.Time = time.Now()
	}
	select {
	case s.updates <- u:
	default:
		s.dropped.Add(1)
	}
}

// sessionLogger routes engine/runtime text logs into the update stream so a
// frontend renders one interleaved timeline.
type sessionLogger struct{ s *Session }

func (l *sessionLogger) Debugf(format string, args ...any) {
	l.s.emit(Update{Kind: UpdateDebug, Text: fmt.Sprintf(format, args...)})
}
func (l *sessionLogger) Infof(format string, args ...any) {
	l.s.emit(Update{Kind: UpdateDebug, Text: fmt.Sprintf(format, args...)})
}
func (l *sessionLogger) Warnf(format string, args ...any) {
	l.s.emit(Update{Kind: UpdateWarn, Text: fmt.Sprintf(format, args...)})
}
func (l *sessionLogger) Errorf(format string, args ...any) {
	l.s.emit(Update{Kind: UpdateError, Text: fmt.Sprintf(format, args...)})
}
