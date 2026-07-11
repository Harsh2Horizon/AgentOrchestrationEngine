// Package agents hosts the agent-capability catalog the orchestrator
// projects into planner.PlanningContext. Agent execution belongs to the
// runtime layer, not here — this package only answers "who can do what, at
// which risk, for what cost".
package agents

import (
	"strings"

	"agentorchestra/internal/planner"
)

// Capability aliases the planner's agent descriptor so callers of this
// package don't need a planner import just for the type name.
type Capability = planner.AgentCapability

// HasSkill reports whether the capability covers the skill tag ("*" matches
// everything).
func HasSkill(c Capability, skill string) bool {
	for _, s := range c.Skills {
		if s == "*" || strings.EqualFold(s, skill) {
			return true
		}
	}
	return false
}
