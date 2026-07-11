package planner

import (
	"errors"
	"fmt"
	"strings"
)

var (
	ErrEmptyTaskID     = errors.New("planner: planning context has no task id")
	ErrEmptyGoal       = errors.New("planner: planning context has no user goal")
	ErrPlanNotFound    = errors.New("planner: plan not found")
	ErrVersionConflict = errors.New("planner: patch base version does not match current plan version")
	ErrNodeNotFound    = errors.New("planner: node not found")
	ErrDuplicateNodeID = errors.New("planner: duplicate node id")
	ErrUnknownPatchOp  = errors.New("planner: unknown patch op")
	ErrEmptyPatch      = errors.New("planner: patch has no operations")
	ErrNoPlannerAgent  = errors.New("planner: no PlannerAgent configured; planning is agentic — inject one with WithAgent (e.g. NewLLMPlannerAgent)")
)

// IssueCode classifies a validation failure so callers (and tests) can react
// to specific problems without parsing messages.
type IssueCode string

const (
	IssueEmptyPlan         IssueCode = "empty_plan"
	IssueDuplicateNode     IssueCode = "duplicate_node"
	IssueMissingDependency IssueCode = "missing_dependency"
	IssueSelfDependency    IssueCode = "self_dependency"
	IssueCycle             IssueCode = "cycle"
	IssueMissingExecutor   IssueCode = "missing_executor"
	IssueUnknownAgent      IssueCode = "unknown_agent"
	IssueUnknownTool       IssueCode = "unknown_tool"
	IssueAgentUnavailable  IssueCode = "agent_unavailable"
	IssueToolUnavailable   IssueCode = "tool_unavailable"
	IssueRiskUnsupported   IssueCode = "risk_unsupported"
	IssueApprovalMissing   IssueCode = "approval_missing"
	IssueMissingValidation IssueCode = "missing_validation"
	IssueBudgetExceeded    IssueCode = "budget_exceeded"
	IssuePolicyViolation   IssueCode = "policy_violation"
)

type ValidationIssue struct {
	Code    IssueCode
	NodeID  string // empty for plan-level issues
	Message string
}

// ValidationError aggregates every problem found in one validation pass, so
// a reasoning layer (or a human) can fix all of them in one round trip.
type ValidationError struct {
	PlanID string
	Issues []ValidationIssue
}

func (e *ValidationError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "planner: plan %s failed validation with %d issue(s):", e.PlanID, len(e.Issues))
	for _, iss := range e.Issues {
		b.WriteString("\n  - [")
		b.WriteString(string(iss.Code))
		b.WriteString("] ")
		if iss.NodeID != "" {
			b.WriteString("node " + iss.NodeID + ": ")
		}
		b.WriteString(iss.Message)
	}
	return b.String()
}

// Has reports whether the error contains at least one issue with the code.
func (e *ValidationError) Has(code IssueCode) bool {
	for _, iss := range e.Issues {
		if iss.Code == code {
			return true
		}
	}
	return false
}

// AsValidationError unwraps err into a *ValidationError when possible.
func AsValidationError(err error) (*ValidationError, bool) {
	var ve *ValidationError
	if errors.As(err, &ve) {
		return ve, true
	}
	return nil, false
}

// ClarificationNeededError is returned by CreatePlan when the clarification
// gate decides the goal is too ambiguous to plan against. The caller should
// surface Questions to the user and retry with an enriched context.
type ClarificationNeededError struct {
	TaskID    string
	Questions []string
}

func (e *ClarificationNeededError) Error() string {
	return fmt.Sprintf("planner: task %s needs clarification before planning: %s",
		e.TaskID, strings.Join(e.Questions, " | "))
}

type PolicyViolation struct {
	PolicyID string
	NodeID   string // empty for plan-level violations (e.g. budget)
	Message  string
}

// PolicyViolationError blocks a plan that breaks a deny policy or the budget.
type PolicyViolationError struct {
	TaskID     string
	Violations []PolicyViolation
}

func (e *PolicyViolationError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "planner: task %s blocked by %d policy violation(s):", e.TaskID, len(e.Violations))
	for _, v := range e.Violations {
		b.WriteString("\n  - [" + v.PolicyID + "] ")
		if v.NodeID != "" {
			b.WriteString("node " + v.NodeID + ": ")
		}
		b.WriteString(v.Message)
	}
	return b.String()
}
