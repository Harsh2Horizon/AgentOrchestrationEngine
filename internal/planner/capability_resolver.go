package planner

import (
	"context"
	"strings"
)

// CapabilityResolver assigns executors (an agent and/or a tool) to nodes.
// Deterministic engine stage: pure matching against declared capabilities,
// no reasoning involved.
type CapabilityResolver interface {
	Resolve(ctx context.Context, pc PlanningContext, nodes []Node) ([]Node, error)
}

// GreedyCapabilityResolver picks, per node, the cheapest available tool whose
// capability list covers the node's capability, then the cheapest available
// agent whose skills cover it and whose MaxRisk allows the node's risk (after
// escalating node risk to the chosen tool's risk). Nodes it cannot satisfy
// are left unassigned for the validator to report — the resolver never fails
// a plan on its own.
type GreedyCapabilityResolver struct{}

var _ CapabilityResolver = (*GreedyCapabilityResolver)(nil)

func (GreedyCapabilityResolver) Resolve(_ context.Context, pc PlanningContext, nodes []Node) ([]Node, error) {
	out := make([]Node, len(nodes))
	for i, n := range nodes {
		nn := n.Clone()
		cost := 0.0

		if nn.AssignedTool == "" {
			if t, ok := pickTool(pc.Tools, nn.Capability); ok {
				nn.AssignedTool = t.Name
				cost += t.CostPerCallUSD
				if t.Risk > nn.Risk {
					nn.Risk = t.Risk // a risky tool makes the node risky
				}
			}
		} else if t := findTool(pc.Tools, nn.AssignedTool); t != nil {
			cost += t.CostPerCallUSD
		}

		if nn.AssignedAgent == "" {
			if a, ok := pickAgent(pc.Agents, nn.Capability, nn.Risk); ok {
				nn.AssignedAgent = a.ID
				cost += a.CostPerTaskUSD
			}
		} else if a := findAgent(pc.Agents, nn.AssignedAgent); a != nil {
			cost += a.CostPerTaskUSD
		}

		nn.EstimatedCostUSD = cost
		out[i] = nn
	}
	return out, nil
}

// pickTool returns the cheapest available tool covering the capability,
// skipping excluded names. Ties break on name for determinism.
func pickTool(tools []ToolCapability, capability string, exclude ...string) (ToolCapability, bool) {
	var best ToolCapability
	found := false
	for _, t := range tools {
		if !t.Available || isExcluded(t.Name, exclude) || !containsFold(t.Capabilities, capability) {
			continue
		}
		if !found || t.CostPerCallUSD < best.CostPerCallUSD ||
			(t.CostPerCallUSD == best.CostPerCallUSD && t.Name < best.Name) {
			best, found = t, true
		}
	}
	return best, found
}

// pickAgent returns the cheapest available agent whose skills cover the
// capability and whose MaxRisk admits the node risk, skipping excluded IDs.
func pickAgent(agents []AgentCapability, capability string, risk RiskLevel, exclude ...string) (AgentCapability, bool) {
	var best AgentCapability
	found := false
	for _, a := range agents {
		if !a.Available || isExcluded(a.ID, exclude) || a.MaxRisk < risk || !skillMatches(a.Skills, capability) {
			continue
		}
		if !found || a.CostPerTaskUSD < best.CostPerTaskUSD ||
			(a.CostPerTaskUSD == best.CostPerTaskUSD && a.ID < best.ID) {
			best, found = a, true
		}
	}
	return best, found
}

func findTool(tools []ToolCapability, name string) *ToolCapability {
	for i := range tools {
		if tools[i].Name == name {
			return &tools[i]
		}
	}
	return nil
}

func findAgent(agents []AgentCapability, id string) *AgentCapability {
	for i := range agents {
		if agents[i].ID == id {
			return &agents[i]
		}
	}
	return nil
}

func skillMatches(skills []string, capability string) bool {
	for _, s := range skills {
		if s == "*" || strings.EqualFold(s, capability) {
			return true
		}
	}
	return false
}

func containsFold(list []string, s string) bool {
	for _, v := range list {
		if strings.EqualFold(v, s) {
			return true
		}
	}
	return false
}

func isExcluded(name string, exclude []string) bool {
	for _, e := range exclude {
		if e != "" && e == name {
			return true
		}
	}
	return false
}
