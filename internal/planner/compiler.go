package planner

import (
	"context"
	"fmt"
	"sort"
	"time"

	"agentorchestra/internal/graph"
)

// PlanCompiler lowers a validated logical plan into the runtime contract: a
// fully-bound DAG with a deterministic execution order. Deterministic engine
// stage.
type PlanCompiler interface {
	Compile(ctx context.Context, plan *Plan) (*ExecutablePlan, error)
}

// TopoCompiler emits a topological order plus parallelizable layers. Nodes
// with RequiresApproval and no grant are compiled with an ApprovalGate — the
// runtime pauses there; the planner itself never blocks on approvals.
type TopoCompiler struct{}

var _ PlanCompiler = (*TopoCompiler)(nil)

func (TopoCompiler) Compile(_ context.Context, plan *Plan) (*ExecutablePlan, error) {
	d := graph.New()
	for _, n := range plan.Nodes {
		if err := d.AddNode(n.ID); err != nil {
			return nil, fmt.Errorf("planner: compile plan %s: %w", plan.ID, err)
		}
	}
	for _, e := range plan.Edges {
		if err := d.AddEdge(e.From, e.To); err != nil {
			return nil, fmt.Errorf("planner: compile plan %s: %w", plan.ID, err)
		}
	}

	layers, err := graph.Layers(d)
	if err != nil {
		return nil, fmt.Errorf("planner: compile plan %s: %w", plan.ID, err)
	}
	order := make([]string, 0, len(plan.Nodes))
	for _, layer := range layers {
		order = append(order, layer...)
	}

	nodes := make(map[string]ExecutableNode, len(plan.Nodes))
	for _, n := range plan.Nodes {
		deps := d.In(n.ID)
		sort.Strings(deps)
		nodes[n.ID] = ExecutableNode{
			ID:                 n.ID,
			Name:               n.Name,
			Capability:         n.Capability,
			AgentID:            n.AssignedAgent,
			ToolName:           n.AssignedTool,
			Params:             cloneMapAny(n.Params),
			DependsOn:          deps,
			Inputs:             cloneStrings(n.Inputs),
			Outputs:            cloneStrings(n.Outputs),
			Retry:              n.Retry,
			ApprovalGate:       n.RequiresApproval && !n.ApprovalGranted,
			Risk:               n.Risk,
			ValidationCriteria: cloneStrings(n.ValidationCriteria),
		}
	}

	var roots []string
	if len(layers) > 0 {
		roots = append([]string(nil), layers[0]...)
	}

	return &ExecutablePlan{
		PlanID:          plan.ID,
		TaskID:          plan.TaskID,
		Version:         plan.Version,
		Goal:            plan.Goal,
		Nodes:           nodes,
		Order:           order,
		Layers:          layers,
		Roots:           roots,
		Edges:           append([]Edge(nil), plan.Edges...),
		SuccessCriteria: cloneStrings(plan.Validation.SuccessCriteria),
		CreatedAt:       time.Now(),
	}, nil
}
