// Package planner converts a user goal plus task state, capabilities,
// policies and past execution events into a validated, versioned, executable
// DAG.
//
// The package is split into two layers:
//
//   - PlannerAgent (agent.go) is the reasoning layer. It proposes task specs,
//     decompositions and replans. It may be backed by an LLM or by the
//     deterministic heuristics shipped here. It never executes tools and
//     never mutates runtime state.
//   - Engine (engine.go) is the deterministic layer. It normalizes,
//     resolves capabilities, applies policies, validates, versions, diffs,
//     stores and compiles plans. Every proposal coming out of the reasoning
//     layer is treated as untrusted input until the engine has validated it.
package planner

import "time"

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------

// RiskLevel orders how dangerous a node or tool is. Ordering matters:
// comparisons like risk >= RiskHigh gate approvals.
type RiskLevel int

const (
	RiskLow RiskLevel = iota
	RiskMedium
	RiskHigh
	RiskCritical
)

func (r RiskLevel) String() string {
	switch r {
	case RiskLow:
		return "low"
	case RiskMedium:
		return "medium"
	case RiskHigh:
		return "high"
	case RiskCritical:
		return "critical"
	default:
		return "unknown"
	}
}

type PlanStatus string

const (
	PlanStatusDraft      PlanStatus = "draft"
	PlanStatusValidated  PlanStatus = "validated"
	PlanStatusActive     PlanStatus = "active"
	PlanStatusCompleted  PlanStatus = "completed"
	PlanStatusFailed     PlanStatus = "failed"
	PlanStatusSuperseded PlanStatus = "superseded"
)

// IsTerminal reports whether a plan in this status can never become the
// active plan again.
func (s PlanStatus) IsTerminal() bool {
	return s == PlanStatusCompleted || s == PlanStatusFailed || s == PlanStatusSuperseded
}

type NodeStatus string

const (
	NodeStatusPending          NodeStatus = "pending"
	NodeStatusReady            NodeStatus = "ready"
	NodeStatusAwaitingApproval NodeStatus = "awaiting_approval"
	NodeStatusRunning          NodeStatus = "running"
	NodeStatusSucceeded        NodeStatus = "succeeded"
	NodeStatusFailed           NodeStatus = "failed"
	NodeStatusBlocked          NodeStatus = "blocked"
	NodeStatusSkipped          NodeStatus = "skipped"
)

type TaskStatus string

const (
	TaskStatusPending   TaskStatus = "pending"
	TaskStatusPlanning  TaskStatus = "planning"
	TaskStatusRunning   TaskStatus = "running"
	TaskStatusPaused    TaskStatus = "paused"
	TaskStatusCompleted TaskStatus = "completed"
	TaskStatusFailed    TaskStatus = "failed"
)

type EdgeKind string

const (
	EdgeData     EdgeKind = "data"     // consumer reads an artifact the producer emits
	EdgeSequence EdgeKind = "sequence" // ordering without a data hand-off
	EdgeControl  EdgeKind = "control"  // gating (approval, checkpoint)
)

// ---------------------------------------------------------------------------
// Planning input
// ---------------------------------------------------------------------------

// Message is one turn of the user conversation the planner may draw on.
type Message struct {
	Role    string // "user", "assistant", "system"
	Content string
	At      time.Time
}

// TaskState is the runtime's view of task progress, fed back into planning.
type TaskState struct {
	Status       TaskStatus
	ActivePlanID string
	NodeStatuses map[string]NodeStatus
	NodeAttempts map[string]int
	Artifacts    []ArtifactRef
}

// AgentCapability describes an agent the orchestrator can dispatch work to.
type AgentCapability struct {
	ID             string
	Name           string
	Description    string
	Skills         []string // capability tags this agent covers; "*" matches any
	MaxRisk        RiskLevel
	CostPerTaskUSD float64
	Available      bool
}

// ToolCapability describes a callable tool.
type ToolCapability struct {
	Name           string
	Description    string
	Capabilities   []string // capability tags this tool covers
	Risk           RiskLevel
	CostPerCallUSD float64
	SideEffects    bool // true if calls are not safely repeatable/reversible
	Available      bool
}

type PolicyEffect string

const (
	PolicyDeny            PolicyEffect = "deny"
	PolicyRequireApproval PolicyEffect = "require_approval"
)

// PolicySelector matches plan nodes. Empty fields match everything, so a
// selector with only MinRisk set applies to every node at or above that risk.
type PolicySelector struct {
	Capabilities    []string
	Tools           []string
	MinRisk         *RiskLevel
	SideEffectsOnly bool // only match nodes bound to side-effecting tools
}

// Policy is a declarative rule the deterministic engine enforces. Policies
// are data, not code, so they can come from config or an admin API.
type Policy struct {
	ID          string
	Name        string
	Description string
	Effect      PolicyEffect
	Selector    PolicySelector
}

// Budget bounds what a plan may consume. Zero values mean "unlimited".
// Cost and node count are enforced at planning time; tokens and wall clock
// are carried through for the runtime to enforce.
type Budget struct {
	MaxTotalCostUSD float64
	MaxTokens       int64
	MaxNodes        int
	MaxWallClock    time.Duration
}

// ArtifactRef points at data produced by a node or supplied by the user.
type ArtifactRef struct {
	ID         string
	Name       string
	Type       string // free-form: "document", "dataset", "url", ...
	URI        string
	ProducedBy string // node ID; empty when supplied by the user
}

type ConstraintType string

const (
	ConstraintDeadline      ConstraintType = "deadline"
	ConstraintNoAssumptions ConstraintType = "no_assumptions" // force clarification instead of assuming
	ConstraintPreference    ConstraintType = "preference"
	ConstraintRequiredTool  ConstraintType = "required_tool"
)

type Constraint struct {
	Type  ConstraintType
	Key   string
	Value string
}

// PlanningContext is everything the planner is allowed to know when creating
// or revising a plan. It is a snapshot: the planner never reaches around it
// into live runtime state.
type PlanningContext struct {
	TaskID       string
	UserGoal     string
	UserMessages []Message
	CurrentState TaskState
	Agents       []AgentCapability
	Tools        []ToolCapability
	Policies     []Policy
	Budget       Budget
	Artifacts    []ArtifactRef
	PastEvents   []Event
	Constraints  []Constraint
}

// ---------------------------------------------------------------------------
// Task specification (output of the reasoning layer's first stage)
// ---------------------------------------------------------------------------

// TaskSpec is the structured form of a raw user goal.
type TaskSpec struct {
	Goal                   string
	Summary                string
	Objectives             []string // ordered sub-goals extracted from the goal
	Deliverables           []string
	Inputs                 []ArtifactRef
	Constraints            []Constraint
	Assumptions            []string
	ClarificationQuestions []string // open questions; the gate decides ask vs. assume
	Metadata               map[string]string
}

// ---------------------------------------------------------------------------
// Plan model
// ---------------------------------------------------------------------------

// RetryPolicy tells the runtime how to retry a node before the planner gets
// involved via a node_failed replan.
type RetryPolicy struct {
	MaxAttempts       int
	InitialBackoff    time.Duration
	BackoffMultiplier float64
	MaxBackoff        time.Duration
}

func DefaultRetryPolicy() RetryPolicy {
	return RetryPolicy{
		MaxAttempts:       3,
		InitialBackoff:    2 * time.Second,
		BackoffMultiplier: 2,
		MaxBackoff:        time.Minute,
	}
}

// Node is one unit of work in the logical plan.
type Node struct {
	ID          string
	Name        string
	Description string
	Capability  string         // required capability tag; the resolver matches executors on it
	Params      map[string]any // executor inputs (e.g. the instruction text)
	Inputs      []string       // artifact names consumed
	Outputs     []string       // artifact names produced

	AssignedAgent string // AgentCapability.ID, set by the capability resolver
	AssignedTool  string // ToolCapability.Name, set by the capability resolver

	Risk             RiskLevel
	RequiresApproval bool
	ApprovalGranted  bool

	Retry              RetryPolicy
	ValidationCriteria []string
	EstimatedCostUSD   float64

	Status   NodeStatus
	Attempts int
}

func (n Node) Clone() Node {
	c := n
	c.Params = cloneMapAny(n.Params)
	c.Inputs = cloneStrings(n.Inputs)
	c.Outputs = cloneStrings(n.Outputs)
	c.ValidationCriteria = cloneStrings(n.ValidationCriteria)
	return c
}

// Edge is a dependency: From must finish before To may start.
type Edge struct {
	From   string
	To     string
	Kind   EdgeKind
	Reason string
}

// ValidationPlan captures how plan success will be judged.
type ValidationPlan struct {
	SuccessCriteria []string            // plan-level acceptance criteria
	NodeCriteria    map[string][]string // node ID -> criteria snapshot
}

// Plan is a validated, versioned logical plan for one task.
type Plan struct {
	ID          string
	TaskID      string
	Version     int
	Goal        string
	Assumptions []string
	Nodes       []Node
	Edges       []Edge
	Validation  ValidationPlan
	Status      PlanStatus
	CreatedAt   time.Time
}

func (p *Plan) Clone() *Plan {
	if p == nil {
		return nil
	}
	c := *p
	c.Assumptions = cloneStrings(p.Assumptions)
	c.Nodes = make([]Node, len(p.Nodes))
	for i, n := range p.Nodes {
		c.Nodes[i] = n.Clone()
	}
	c.Edges = append([]Edge(nil), p.Edges...)
	c.Validation = ValidationPlan{
		SuccessCriteria: cloneStrings(p.Validation.SuccessCriteria),
		NodeCriteria:    make(map[string][]string, len(p.Validation.NodeCriteria)),
	}
	for k, v := range p.Validation.NodeCriteria {
		c.Validation.NodeCriteria[k] = cloneStrings(v)
	}
	return &c
}

// NodeByID returns a pointer into p.Nodes, or nil.
func (p *Plan) NodeByID(id string) *Node {
	for i := range p.Nodes {
		if p.Nodes[i].ID == id {
			return &p.Nodes[i]
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Replanning
// ---------------------------------------------------------------------------

type ReplanTrigger string

const (
	TriggerGoalChanged         ReplanTrigger = "goal_changed"
	TriggerNodeFailed          ReplanTrigger = "node_failed"
	TriggerNewInformation      ReplanTrigger = "new_information"
	TriggerResourceUnavailable ReplanTrigger = "resource_unavailable"
	TriggerValidationFailed    ReplanTrigger = "validation_failed"
	TriggerPolicyBlocked       ReplanTrigger = "policy_blocked"
	TriggerUserRequest         ReplanTrigger = "user_request"
)

// ReplanRequest asks the planner to revise an existing plan.
type ReplanRequest struct {
	PlanID  string // empty = latest plan for the task
	Trigger ReplanTrigger
	NodeID  string // node the trigger refers to, when applicable
	NewGoal string // for TriggerGoalChanged
	Details string // free-form context, e.g. the unavailable resource name
}

type PatchOpType string

const (
	PatchAddNode    PatchOpType = "add_node"
	PatchRemoveNode PatchOpType = "remove_node"
	PatchUpdateNode PatchOpType = "update_node"
	PatchAddEdge    PatchOpType = "add_edge"
	PatchRemoveEdge PatchOpType = "remove_edge"
	PatchSetGoal    PatchOpType = "set_goal"
)

// PatchOp is one atomic change to a plan. Which auxiliary field is read
// depends on Type: Node for add/update_node, NodeID for remove_node, Edge for
// add/remove_edge, Goal for set_goal.
type PatchOp struct {
	Type   PatchOpType
	Node   *Node
	NodeID string
	Edge   *Edge
	Goal   string
	Reason string
}

// PlanPatch is a proposed diff against one specific plan version. Applying it
// produces the next version; BaseVersion guards against racing a stale patch
// onto a newer plan.
type PlanPatch struct {
	ID          string
	PlanID      string
	BaseVersion int
	Trigger     ReplanTrigger
	Reason      string
	Ops         []PatchOp
	CreatedAt   time.Time
}

func (p *PlanPatch) Clone() *PlanPatch {
	if p == nil {
		return nil
	}
	c := *p
	c.Ops = make([]PatchOp, len(p.Ops))
	for i, op := range p.Ops {
		oc := op
		if op.Node != nil {
			n := op.Node.Clone()
			oc.Node = &n
		}
		if op.Edge != nil {
			e := *op.Edge
			oc.Edge = &e
		}
		c.Ops[i] = oc
	}
	return &c
}

// ---------------------------------------------------------------------------
// Executable form (the runtime contract)
// ---------------------------------------------------------------------------

// ExecutableNode is a fully-bound unit of work: everything the runtime needs
// without consulting planner internals.
type ExecutableNode struct {
	ID                 string
	Name               string
	Capability         string
	AgentID            string
	ToolName           string
	Params             map[string]any
	DependsOn          []string // node IDs that must succeed first
	Inputs             []string // artifact names consumed
	Outputs            []string // artifact names produced
	Retry              RetryPolicy
	ApprovalGate       bool // runtime must pause here until approval is granted
	Risk               RiskLevel
	ValidationCriteria []string
}

// ExecutablePlan is the compiled DAG handed to the runtime scheduler.
type ExecutablePlan struct {
	PlanID          string
	TaskID          string
	Version         int
	Goal            string
	Nodes           map[string]ExecutableNode
	Order           []string   // deterministic topological order
	Layers          [][]string // parallelizable batches, in execution order
	Roots           []string   // nodes with no dependencies
	Edges           []Edge
	SuccessCriteria []string
	CreatedAt       time.Time
}

// ---------------------------------------------------------------------------
// small shared helpers
// ---------------------------------------------------------------------------

func cloneStrings(in []string) []string {
	if in == nil {
		return nil
	}
	return append([]string(nil), in...)
}

func cloneMapAny(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func hasConstraint(cs []Constraint, t ConstraintType) bool {
	for _, c := range cs {
		if c.Type == t {
			return true
		}
	}
	return false
}
