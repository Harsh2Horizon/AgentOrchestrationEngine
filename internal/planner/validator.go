package planner

import (
	"context"
	"fmt"
	"strings"

	"agentorchestra/internal/graph"
)

// PlanValidator checks that a plan is structurally sound and executable.
//
// pc supplies the capability catalog, budget and policies; passing nil limits
// the check to structural invariants. The engine uses the nil form when
// validating stored plans outside a planning session (e.g. during patch
// application, where no fresh capability snapshot exists).
type PlanValidator interface {
	Validate(ctx context.Context, pc *PlanningContext, plan *Plan) error
}

// DefaultValidator collects every problem it can find into one
// ValidationError rather than failing fast, so a reasoning layer can repair
// all issues in a single round trip.
//
// Structural checks (always):
//   - plan is non-empty, node IDs are unique
//   - every edge endpoint exists, no self-dependencies, no cycles
//   - every node has an executor (agent and/or tool) assigned
//   - nodes at or above ApprovalRisk carry RequiresApproval
//   - every node and the plan itself have validation criteria
//
// Catalog checks (only with pc):
//   - assigned tools/agents exist and are available
//   - assigned agents support the node's risk level
//   - budget (total cost, node count) is respected
//   - no deny policy matches any node
type DefaultValidator struct {
	ApprovalRisk RiskLevel // keep aligned with the policy checker's threshold
}

var _ PlanValidator = (*DefaultValidator)(nil)

func NewDefaultValidator() *DefaultValidator {
	return &DefaultValidator{ApprovalRisk: RiskHigh}
}

func (v *DefaultValidator) Validate(_ context.Context, pc *PlanningContext, plan *Plan) error {
	if plan == nil || len(plan.Nodes) == 0 {
		return &ValidationError{
			PlanID: planIDOrEmpty(plan),
			Issues: []ValidationIssue{{Code: IssueEmptyPlan, Message: "plan has no nodes"}},
		}
	}

	var issues []ValidationIssue
	add := func(code IssueCode, nodeID, format string, args ...any) {
		issues = append(issues, ValidationIssue{Code: code, NodeID: nodeID, Message: fmt.Sprintf(format, args...)})
	}

	// Graph shape.
	d := graph.New()
	for _, n := range plan.Nodes {
		if err := d.AddNode(n.ID); err != nil {
			add(IssueDuplicateNode, n.ID, "node id %q appears more than once", n.ID)
		}
	}
	for _, e := range plan.Edges {
		switch {
		case e.From == e.To:
			add(IssueSelfDependency, e.From, "edge %s -> %s depends on itself", e.From, e.To)
		case !d.HasNode(e.From):
			add(IssueMissingDependency, e.To, "edge references unknown node %q", e.From)
		case !d.HasNode(e.To):
			add(IssueMissingDependency, e.From, "edge references unknown node %q", e.To)
		default:
			_ = d.AddEdge(e.From, e.To) // endpoints verified above
		}
	}
	if cycle := graph.FindCycle(d); cycle != nil {
		add(IssueCycle, "", "dependency cycle: %s", strings.Join(cycle, " -> "))
	}

	// Per-node checks.
	for _, n := range plan.Nodes {
		if n.AssignedAgent == "" && n.AssignedTool == "" {
			add(IssueMissingExecutor, n.ID, "no agent or tool can execute capability %q", n.Capability)
		}
		if n.Risk >= v.ApprovalRisk && !n.RequiresApproval {
			add(IssueApprovalMissing, n.ID, "risk %s requires approval but the node is not flagged", n.Risk)
		}
		if len(n.ValidationCriteria) == 0 {
			add(IssueMissingValidation, n.ID, "node has no validation criteria")
		}
		if pc != nil {
			if n.AssignedTool != "" {
				switch t := findTool(pc.Tools, n.AssignedTool); {
				case t == nil:
					add(IssueUnknownTool, n.ID, "assigned tool %q is not in the catalog", n.AssignedTool)
				case !t.Available:
					add(IssueToolUnavailable, n.ID, "assigned tool %q is unavailable", n.AssignedTool)
				}
			}
			if n.AssignedAgent != "" {
				switch a := findAgent(pc.Agents, n.AssignedAgent); {
				case a == nil:
					add(IssueUnknownAgent, n.ID, "assigned agent %q is not in the catalog", n.AssignedAgent)
				case !a.Available:
					add(IssueAgentUnavailable, n.ID, "assigned agent %q is unavailable", n.AssignedAgent)
				case a.MaxRisk < n.Risk:
					add(IssueRiskUnsupported, n.ID, "agent %q max risk %s < node risk %s", a.ID, a.MaxRisk, n.Risk)
				}
			}
		}
	}

	if len(plan.Validation.SuccessCriteria) == 0 {
		add(IssueMissingValidation, "", "plan has no success criteria")
	}

	// Budget and policy checks need the context.
	if pc != nil {
		totalCost := 0.0
		for _, n := range plan.Nodes {
			totalCost += n.EstimatedCostUSD
		}
		if pc.Budget.MaxTotalCostUSD > 0 && totalCost > pc.Budget.MaxTotalCostUSD {
			add(IssueBudgetExceeded, "", "estimated cost $%.4f exceeds budget $%.4f", totalCost, pc.Budget.MaxTotalCostUSD)
		}
		if pc.Budget.MaxNodes > 0 && len(plan.Nodes) > pc.Budget.MaxNodes {
			add(IssueBudgetExceeded, "", "%d nodes exceeds budget of %d", len(plan.Nodes), pc.Budget.MaxNodes)
		}
		for _, n := range plan.Nodes {
			for _, pol := range pc.Policies {
				if pol.Effect == PolicyDeny && policyMatches(pol.Selector, n, pc.Tools) {
					add(IssuePolicyViolation, n.ID, "deny policy %q matches this node", pol.Name)
				}
			}
		}
	}

	if len(issues) > 0 {
		return &ValidationError{PlanID: plan.ID, Issues: issues}
	}
	return nil
}

func planIDOrEmpty(p *Plan) string {
	if p == nil {
		return ""
	}
	return p.ID
}
