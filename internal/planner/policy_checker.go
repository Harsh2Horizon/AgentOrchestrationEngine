package planner

import (
	"context"
	"fmt"
)

// PolicyChecker evaluates plan nodes against organizational policies and the
// budget. Deterministic engine stage. It returns annotations (which nodes
// need approval) and hard violations (which block the plan) — it never
// mutates the plan itself; the engine applies the result.
type PolicyChecker interface {
	Check(ctx context.Context, pc PlanningContext, plan *Plan) (PolicyResult, error)
}

type PolicyResult struct {
	// RequireApproval lists node IDs that must carry RequiresApproval.
	RequireApproval map[string]bool
	// Violations are hard blocks; a plan with violations must not be saved.
	Violations []PolicyViolation
}

// RuleBasedPolicyChecker enforces three things:
//   - any node at or above ApprovalRisk needs human approval;
//   - deny policies produce violations, require_approval policies mark nodes;
//   - budget limits (total cost, node count) are enforced as violations.
type RuleBasedPolicyChecker struct {
	ApprovalRisk RiskLevel
}

var _ PolicyChecker = (*RuleBasedPolicyChecker)(nil)

func NewRuleBasedPolicyChecker() *RuleBasedPolicyChecker {
	return &RuleBasedPolicyChecker{ApprovalRisk: RiskHigh}
}

func (c *RuleBasedPolicyChecker) Check(_ context.Context, pc PlanningContext, plan *Plan) (PolicyResult, error) {
	res := PolicyResult{RequireApproval: make(map[string]bool)}

	totalCost := 0.0
	for _, n := range plan.Nodes {
		totalCost += n.EstimatedCostUSD
		if n.Risk >= c.ApprovalRisk {
			res.RequireApproval[n.ID] = true
		}
		for _, pol := range pc.Policies {
			if !policyMatches(pol.Selector, n, pc.Tools) {
				continue
			}
			switch pol.Effect {
			case PolicyDeny:
				res.Violations = append(res.Violations, PolicyViolation{
					PolicyID: pol.ID,
					NodeID:   n.ID,
					Message:  fmt.Sprintf("policy %q denies node %q (capability %q)", pol.Name, n.Name, n.Capability),
				})
			case PolicyRequireApproval:
				res.RequireApproval[n.ID] = true
			}
		}
	}

	if pc.Budget.MaxTotalCostUSD > 0 && totalCost > pc.Budget.MaxTotalCostUSD {
		res.Violations = append(res.Violations, PolicyViolation{
			PolicyID: "budget.max_cost",
			Message: fmt.Sprintf("estimated plan cost $%.4f exceeds budget $%.4f",
				totalCost, pc.Budget.MaxTotalCostUSD),
		})
	}
	if pc.Budget.MaxNodes > 0 && len(plan.Nodes) > pc.Budget.MaxNodes {
		res.Violations = append(res.Violations, PolicyViolation{
			PolicyID: "budget.max_nodes",
			Message:  fmt.Sprintf("plan has %d nodes, budget allows %d", len(plan.Nodes), pc.Budget.MaxNodes),
		})
	}
	return res, nil
}

func policyMatches(sel PolicySelector, n Node, tools []ToolCapability) bool {
	if len(sel.Capabilities) > 0 && !containsFold(sel.Capabilities, n.Capability) {
		return false
	}
	if len(sel.Tools) > 0 && !containsFold(sel.Tools, n.AssignedTool) {
		return false
	}
	if sel.MinRisk != nil && n.Risk < *sel.MinRisk {
		return false
	}
	if sel.SideEffectsOnly {
		t := findTool(tools, n.AssignedTool)
		if t == nil || !t.SideEffects {
			return false
		}
	}
	return true
}
