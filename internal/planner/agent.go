package planner

import (
	"context"
)

// PlannerAgent is the reasoning layer of the planner. It proposes — it never
// disposes: no tool execution, no runtime mutation, no direct store access.
// Everything it returns is treated by the Engine as untrusted input that must
// survive capability resolution, policy checks and validation before it can
// become (or amend) a plan.
//
// Planning is agentic by design: the shipped implementation is
// LLMPlannerAgent (llm_agent.go), which prompts a model for structured output
// (a TaskSpec, a node/edge list, a patch op list) and parses it into these
// types. There is no heuristic fallback — an Engine without an agent refuses
// to plan. Tests supply scripted PlannerAgent stubs.
type PlannerAgent interface {
	// ProposeSpec structures the raw user goal.
	ProposeSpec(ctx context.Context, pc PlanningContext) (*TaskSpec, error)
	// ProposePlan decomposes the spec into nodes and edges.
	ProposePlan(ctx context.Context, pc PlanningContext, spec *TaskSpec) (*PlanProposal, error)
	// ProposeReplan suggests a patch against the current plan.
	ProposeReplan(ctx context.Context, pc PlanningContext, plan *Plan, req ReplanRequest) (*PlanPatch, error)
}

// PlanProposal is the raw material a PlannerAgent hands the engine. IDs,
// defaults, executor assignment, policy annotation and validation are all the
// engine's job — a proposal is allowed to be incomplete, never to be final.
type PlanProposal struct {
	Assumptions     []string
	Nodes           []Node
	Edges           []Edge
	SuccessCriteria []string
}
