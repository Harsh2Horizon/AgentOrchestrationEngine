// Package runtime defines the contract between the planner and the (future)
// executor. Nothing here executes yet — the planner deliverable stops at the
// compiled DAG — but these interfaces pin down how the two sides talk:
//
//  1. the orchestrator compiles a plan: engine.CompilePlan -> *planner.ExecutablePlan
//  2. a Scheduler walks ExecutablePlan.Layers, dispatching nodes whose
//     DependsOn are all satisfied (layers within a level may run in parallel)
//  3. each dispatch goes through an Executor bound to the node's agent/tool;
//     nodes with ApprovalGate pause in awaiting_approval until granted
//  4. every state change is reported as a planner.Event
//  5. the orchestrator feeds those events into planner.Engine.HandleEvent,
//     which may return a planner.PlanPatch; applying it yields a new plan
//     version that is re-compiled and swapped in at the next layer boundary.
//
// The planner never calls into this package — the dependency is one-way,
// which is what keeps the reasoning/validation side free of execution
// authority.
package runtime

import (
	"context"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/planner"
)

// Executor runs a single node to completion using the agent/tool binding the
// planner compiled into it.
type Executor interface {
	Execute(ctx context.Context, node planner.ExecutableNode, inputs []planner.ArtifactRef) (NodeResult, error)
}

// NodeResult is what a node run produced, in planner vocabulary so it can be
// fed straight back into events and the next PlanningContext.
type NodeResult struct {
	NodeID    string
	Status    planner.NodeStatus
	Artifacts []planner.ArtifactRef
	CostUSD   float64
	Message   string
	Usage     llm.Usage
}
