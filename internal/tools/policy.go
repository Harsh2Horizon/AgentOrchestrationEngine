package tools

import (
	"fmt"

	"agentorchestra/internal/planner"
)

// Convenience builders for common tool-related policies. Policies are plain
// data; these just spare call sites the selector plumbing.

// DenyCapability blocks planning any node that carries the capability tag.
func DenyCapability(id, capability, why string) planner.Policy {
	return planner.Policy{
		ID:          id,
		Name:        fmt.Sprintf("deny capability %q", capability),
		Description: why,
		Effect:      planner.PolicyDeny,
		Selector:    planner.PolicySelector{Capabilities: []string{capability}},
	}
}

// DenyTool blocks planning any node bound to the named tool.
func DenyTool(id, tool, why string) planner.Policy {
	return planner.Policy{
		ID:          id,
		Name:        fmt.Sprintf("deny tool %q", tool),
		Description: why,
		Effect:      planner.PolicyDeny,
		Selector:    planner.PolicySelector{Tools: []string{tool}},
	}
}

// RequireApprovalAtOrAbove forces human approval for nodes at or above risk.
func RequireApprovalAtOrAbove(id string, risk planner.RiskLevel) planner.Policy {
	r := risk
	return planner.Policy{
		ID:       id,
		Name:     fmt.Sprintf("require approval at risk >= %s", risk),
		Effect:   planner.PolicyRequireApproval,
		Selector: planner.PolicySelector{MinRisk: &r},
	}
}

// RequireApprovalForSideEffects forces human approval for nodes bound to
// side-effecting tools.
func RequireApprovalForSideEffects(id string) planner.Policy {
	return planner.Policy{
		ID:       id,
		Name:     "require approval for side-effecting tools",
		Effect:   planner.PolicyRequireApproval,
		Selector: planner.PolicySelector{SideEffectsOnly: true},
	}
}
