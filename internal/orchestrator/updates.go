package orchestrator

import (
	"context"
	"sync"
	"time"

	"agentorchestra/internal/planner"
)

// Phase is the session's coarse state, driving what user input means: a
// plain line is a new goal when idle, a clarification answer when the
// planner asked something, and a steering instruction while running.
type Phase int32

const (
	PhaseIdle Phase = iota
	PhasePlanning
	PhaseAwaitingAnswer
	PhaseRunning
)

func (p Phase) String() string {
	switch p {
	case PhaseIdle:
		return "idle"
	case PhasePlanning:
		return "planning"
	case PhaseAwaitingAnswer:
		return "awaiting answer"
	case PhaseRunning:
		return "running"
	default:
		return "unknown"
	}
}

type UpdateKind string

const (
	UpdateDebug UpdateKind = "debug"
	UpdateInfo  UpdateKind = "info"
	UpdateWarn  UpdateKind = "warn"
	UpdateError UpdateKind = "error"

	UpdatePlan          UpdateKind = "plan"     // a plan version became active
	UpdatePatch         UpdateKind = "patch"    // a replan patch was applied
	UpdateQuestion      UpdateKind = "question" // planner needs answers to proceed
	UpdateNodeStarted   UpdateKind = "node_started"
	UpdateNodeSucceeded UpdateKind = "node_succeeded"
	UpdateNodeFailed    UpdateKind = "node_failed"
	UpdateNodeBlocked   UpdateKind = "node_blocked"
	UpdateApproval      UpdateKind = "approval" // carries an *ApprovalRequest to answer
	UpdateRunFinished   UpdateKind = "run_finished"
)

// Update is one entry in the session's live event stream. The CLI renders
// these; tests assert on them.
type Update struct {
	Time      time.Time
	Kind      UpdateKind
	NodeID    string
	Text      string
	Questions []string         // set for UpdateQuestion
	Approval  *ApprovalRequest // set for UpdateApproval
	Ok        bool             // set for UpdateRunFinished
}

// ApprovalRequest is a pending sensitive action awaiting a human decision.
// Exactly one Respond call wins; the executing side blocks until then (or
// until the run is stopped).
type ApprovalRequest struct {
	Node planner.ExecutableNode

	once  sync.Once
	reply chan bool
}

func newApprovalRequest(node planner.ExecutableNode) *ApprovalRequest {
	return &ApprovalRequest{Node: node, reply: make(chan bool, 1)}
}

// Respond answers the request. Later calls are ignored.
func (r *ApprovalRequest) Respond(approve bool) {
	r.once.Do(func() { r.reply <- approve })
}

// wait blocks until a decision arrives or ctx ends (which counts as denial).
func (r *ApprovalRequest) wait(ctx context.Context) bool {
	select {
	case ok := <-r.reply:
		return ok
	case <-ctx.Done():
		return false
	}
}

// DAGNode is one node in the inspectable execution graph.
type DAGNode struct {
	ID           string
	Name         string
	Capability   string
	Tool         string
	Agent        string
	Risk         planner.RiskLevel
	DependsOn    []string
	Status       planner.NodeStatus
	ApprovalGate bool
}

// DAGView is a point-in-time snapshot of the executable DAG with live
// statuses, for `/dag`-style inspection.
type DAGView struct {
	PlanID  string
	Version int
	Goal    string
	Layers  [][]string
	Order   []string
	Nodes   map[string]DAGNode
	Edges   []planner.Edge
}
