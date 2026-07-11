package planner_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"agentorchestra/internal/planner"
)

var fixedTime = time.Date(2026, 7, 6, 12, 0, 0, 0, time.UTC)

// scriptedAgent is the deterministic PlannerAgent used by these tests.
// Planning in production is agentic (LLMPlannerAgent); the engine tests only
// need reproducible proposals to exercise the deterministic pipeline —
// resolution, policies, validation, versioning and patching.
type scriptedAgent struct{}

var _ planner.PlannerAgent = scriptedAgent{}

func (scriptedAgent) ProposeSpec(_ context.Context, pc planner.PlanningContext) (*planner.TaskSpec, error) {
	spec := &planner.TaskSpec{Goal: pc.UserGoal, Constraints: pc.Constraints}
	if strings.TrimSpace(pc.UserGoal) == "fix it" {
		spec.Objectives = []string{"fix it"}
		spec.ClarificationQuestions = []string{"What exactly should be fixed?"}
		return spec, nil
	}
	for _, part := range strings.Split(pc.UserGoal, ", then ") {
		if p := strings.TrimSpace(part); p != "" {
			spec.Objectives = append(spec.Objectives, p)
		}
	}
	return spec, nil
}

func (scriptedAgent) ProposePlan(_ context.Context, _ planner.PlanningContext, spec *planner.TaskSpec) (*planner.PlanProposal, error) {
	proposal := &planner.PlanProposal{}
	for i, obj := range spec.Objectives {
		proposal.Nodes = append(proposal.Nodes, scriptedNode(fmt.Sprintf("n%d", i+1), obj))
		if i > 0 {
			proposal.Edges = append(proposal.Edges, planner.Edge{
				From: fmt.Sprintf("n%d", i), To: fmt.Sprintf("n%d", i+1),
				Kind: planner.EdgeSequence, Reason: "sequential objectives",
			})
		}
	}
	return proposal, nil
}

func (scriptedAgent) ProposeReplan(_ context.Context, pc planner.PlanningContext, plan *planner.Plan, req planner.ReplanRequest) (*planner.PlanPatch, error) {
	switch req.Trigger {
	case planner.TriggerNodeFailed:
		node := plan.NodeByID(req.NodeID)
		if node == nil {
			return nil, nil
		}
		return reassignPatch(pc, *node, node.AssignedTool)

	case planner.TriggerResourceUnavailable:
		for _, n := range plan.Nodes {
			if n.AssignedTool == req.Details {
				return reassignPatch(pc, n, req.Details)
			}
		}
		return nil, nil

	case planner.TriggerGoalChanged:
		patch := &planner.PlanPatch{
			Reason: "goal changed; regenerating plan",
			Ops:    []planner.PatchOp{{Type: planner.PatchSetGoal, Goal: req.NewGoal, Reason: "new goal"}},
		}
		for _, n := range plan.Nodes {
			patch.Ops = append(patch.Ops, planner.PatchOp{Type: planner.PatchRemoveNode, NodeID: n.ID, Reason: "obsolete"})
		}
		for i, part := range strings.Split(req.NewGoal, ", then ") {
			n := scriptedNode(fmt.Sprintf("n%d", i+1), strings.TrimSpace(part))
			patch.Ops = append(patch.Ops, planner.PatchOp{Type: planner.PatchAddNode, Node: &n, Reason: "new objective"})
			if i > 0 {
				patch.Ops = append(patch.Ops, planner.PatchOp{Type: planner.PatchAddEdge,
					Edge: &planner.Edge{From: fmt.Sprintf("n%d", i), To: fmt.Sprintf("n%d", i+1), Kind: planner.EdgeSequence}})
			}
		}
		return patch, nil

	default:
		return nil, nil
	}
}

func scriptedNode(id, objective string) planner.Node {
	capability, risk := "general", planner.RiskLow
	lower := strings.ToLower(objective)
	switch {
	case strings.Contains(lower, "research") || strings.Contains(lower, "gather"):
		capability = "research"
	case strings.Contains(lower, "draft") || strings.Contains(lower, "write"):
		capability = "generation"
	case strings.Contains(lower, "publish") || strings.Contains(lower, "deploy"):
		capability, risk = "execution", planner.RiskHigh
	}
	return planner.Node{
		ID:                 id,
		Name:               objective,
		Description:        objective,
		Capability:         capability,
		Params:             map[string]any{"instruction": objective},
		Outputs:            []string{"artifact-" + id},
		Risk:               risk,
		ValidationCriteria: []string{fmt.Sprintf("Output of %q is present", objective)},
	}
}

// reassignPatch moves a node onto the cheapest available alternative tool
// with the same capability, resetting its runtime state.
func reassignPatch(pc planner.PlanningContext, node planner.Node, avoid string) (*planner.PlanPatch, error) {
	var alt *planner.ToolCapability
	for i := range pc.Tools {
		t := pc.Tools[i]
		if !t.Available || t.Name == avoid || !hasCapabilityFold(t.Capabilities, node.Capability) {
			continue
		}
		if alt == nil || t.CostPerCallUSD < alt.CostPerCallUSD {
			alt = &pc.Tools[i]
		}
	}
	if alt == nil {
		return nil, nil
	}
	moved := node.Clone()
	moved.AssignedTool = alt.Name
	moved.Status = planner.NodeStatusPending
	moved.Attempts = 0
	return &planner.PlanPatch{
		Reason: fmt.Sprintf("reassigning %s from %s to %s", node.ID, avoid, alt.Name),
		Ops:    []planner.PatchOp{{Type: planner.PatchUpdateNode, Node: &moved, Reason: "executor reassignment"}},
	}, nil
}

func hasCapabilityFold(list []string, want string) bool {
	for _, c := range list {
		if strings.EqualFold(c, want) {
			return true
		}
	}
	return false
}

// baseContext yields a three-step goal (research -> generation -> execution)
// with enough agents and tools to satisfy every step, and one execution
// alternative (channel.broadcast) so replans have somewhere to go.
func baseContext() planner.PlanningContext {
	return planner.PlanningContext{
		TaskID:   "task-1",
		UserGoal: "Research the top three competitors, then draft a comparison brief, then publish the brief to the leadership channel",
		Agents: []planner.AgentCapability{
			{ID: "agent-researcher", Name: "Researcher", Skills: []string{"research", "analysis"}, MaxRisk: planner.RiskMedium, CostPerTaskUSD: 0.10, Available: true},
			{ID: "agent-writer", Name: "Writer", Skills: []string{"generation", "review"}, MaxRisk: planner.RiskMedium, CostPerTaskUSD: 0.15, Available: true},
			{ID: "agent-operator", Name: "Operator", Skills: []string{"execution"}, MaxRisk: planner.RiskCritical, CostPerTaskUSD: 0.05, Available: true},
		},
		Tools: []planner.ToolCapability{
			{Name: "web.search", Capabilities: []string{"research"}, Risk: planner.RiskLow, CostPerCallUSD: 0.01, Available: true},
			{Name: "doc.compose", Capabilities: []string{"generation"}, Risk: planner.RiskLow, CostPerCallUSD: 0.05, Available: true},
			{Name: "channel.publish", Capabilities: []string{"execution"}, Risk: planner.RiskHigh, CostPerCallUSD: 0.02, SideEffects: true, Available: true},
			{Name: "channel.broadcast", Capabilities: []string{"execution"}, Risk: planner.RiskHigh, CostPerCallUSD: 0.04, SideEffects: true, Available: true},
		},
		Budget: planner.Budget{MaxTotalCostUSD: 10, MaxNodes: 20},
	}
}

func newEngine(opts ...planner.Option) *planner.Engine {
	base := []planner.Option{
		planner.WithAgent(scriptedAgent{}),
		planner.WithClock(func() time.Time { return fixedTime }),
	}
	return planner.NewEngine(append(base, opts...)...)
}

// executableNode builds a hand-assembled node that passes structural
// validation, for validator-focused tests.
func executableNode(id string) planner.Node {
	return planner.Node{
		ID:                 id,
		Name:               id,
		Capability:         "general",
		AssignedAgent:      "agent-x",
		Retry:              planner.DefaultRetryPolicy(),
		ValidationCriteria: []string{"output exists"},
		Status:             planner.NodeStatusPending,
	}
}

func handmadePlan(nodes []planner.Node, edges []planner.Edge) *planner.Plan {
	return &planner.Plan{
		ID:      "plan-hand-v1",
		TaskID:  "task-hand",
		Version: 1,
		Goal:    "hand-built plan",
		Nodes:   nodes,
		Edges:   edges,
		Validation: planner.ValidationPlan{
			SuccessCriteria: []string{"goal satisfied"},
		},
		Status:    planner.PlanStatusDraft,
		CreatedAt: fixedTime,
	}
}

func mustValidationError(t *testing.T, err error, code planner.IssueCode) *planner.ValidationError {
	t.Helper()
	ve, ok := planner.AsValidationError(err)
	if !ok {
		t.Fatalf("error = %v, want *ValidationError", err)
	}
	if !ve.Has(code) {
		t.Fatalf("validation error lacks issue %q:\n%v", code, ve)
	}
	return ve
}

// ---------------------------------------------------------------------------
// Plan creation
// ---------------------------------------------------------------------------

func TestCreatePlanBuildsValidDAG(t *testing.T) {
	e := newEngine()
	plan, err := e.CreatePlan(context.Background(), baseContext())
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	if plan.Version != 1 {
		t.Errorf("Version = %d, want 1", plan.Version)
	}
	if plan.Status != planner.PlanStatusValidated {
		t.Errorf("Status = %s, want validated", plan.Status)
	}
	if len(plan.Nodes) != 3 {
		t.Fatalf("len(Nodes) = %d, want 3", len(plan.Nodes))
	}
	for _, n := range plan.Nodes {
		if n.AssignedAgent == "" && n.AssignedTool == "" {
			t.Errorf("node %s has no executor", n.ID)
		}
		if len(n.ValidationCriteria) == 0 {
			t.Errorf("node %s has no validation criteria", n.ID)
		}
	}
	if len(plan.Edges) != 2 {
		t.Fatalf("len(Edges) = %d, want 2 (chain)", len(plan.Edges))
	}

	// The publish step is execution/high-risk: it must be flagged for approval.
	publish := plan.Nodes[2]
	if publish.Capability != "execution" {
		t.Errorf("n3 capability = %q, want execution", publish.Capability)
	}
	if !publish.RequiresApproval {
		t.Error("high-risk publish node is not flagged RequiresApproval")
	}
	// The resolver should have picked the cheaper of the two execution tools.
	if publish.AssignedTool != "channel.publish" {
		t.Errorf("n3 tool = %q, want channel.publish", publish.AssignedTool)
	}

	if err := e.ValidatePlan(context.Background(), plan); err != nil {
		t.Errorf("ValidatePlan on a fresh plan: %v", err)
	}

	exec, err := e.CompilePlan(context.Background(), plan)
	if err != nil {
		t.Fatalf("CompilePlan: %v", err)
	}
	if want := []string{"n1", "n2", "n3"}; len(exec.Order) != 3 ||
		exec.Order[0] != want[0] || exec.Order[1] != want[1] || exec.Order[2] != want[2] {
		t.Errorf("Order = %v, want %v", exec.Order, want)
	}
	if !exec.Nodes["n3"].ApprovalGate {
		t.Error("compiled publish node lost its approval gate")
	}
	if got := exec.Nodes["n3"].DependsOn; len(got) != 1 || got[0] != "n2" {
		t.Errorf("n3 DependsOn = %v, want [n2]", got)
	}
}

func TestCreatePlanRejectsEmptyInputs(t *testing.T) {
	e := newEngine()
	if _, err := e.CreatePlan(context.Background(), planner.PlanningContext{UserGoal: "x y z"}); !errors.Is(err, planner.ErrEmptyTaskID) {
		t.Errorf("missing task id error = %v, want ErrEmptyTaskID", err)
	}
	if _, err := e.CreatePlan(context.Background(), planner.PlanningContext{TaskID: "t"}); !errors.Is(err, planner.ErrEmptyGoal) {
		t.Errorf("missing goal error = %v, want ErrEmptyGoal", err)
	}
}

// ---------------------------------------------------------------------------
// Validator
// ---------------------------------------------------------------------------

func TestValidatorDetectsCycle(t *testing.T) {
	plan := handmadePlan(
		[]planner.Node{executableNode("n1"), executableNode("n2"), executableNode("n3")},
		[]planner.Edge{{From: "n1", To: "n2"}, {From: "n2", To: "n3"}, {From: "n3", To: "n1"}},
	)
	err := newEngine().ValidatePlan(context.Background(), plan)
	mustValidationError(t, err, planner.IssueCycle)
}

func TestValidatorDetectsMissingDependency(t *testing.T) {
	plan := handmadePlan(
		[]planner.Node{executableNode("n1")},
		[]planner.Edge{{From: "ghost", To: "n1"}},
	)
	err := newEngine().ValidatePlan(context.Background(), plan)
	mustValidationError(t, err, planner.IssueMissingDependency)
}

func TestValidatorDetectsMissingExecutor(t *testing.T) {
	bare := executableNode("n1")
	bare.AssignedAgent = ""
	bare.AssignedTool = ""
	plan := handmadePlan([]planner.Node{bare}, nil)

	err := newEngine().ValidatePlan(context.Background(), plan)
	mustValidationError(t, err, planner.IssueMissingExecutor)
}

func TestValidatorDetectsUnknownToolAndAgent(t *testing.T) {
	n := executableNode("n1")
	n.AssignedAgent = "ghost-agent"
	n.AssignedTool = "ghost-tool"
	plan := handmadePlan([]planner.Node{n}, nil)

	err := newEngine().ValidatePlanInContext(context.Background(), baseContext(), plan)
	ve := mustValidationError(t, err, planner.IssueUnknownTool)
	if !ve.Has(planner.IssueUnknownAgent) {
		t.Errorf("validation error lacks unknown_agent:\n%v", ve)
	}
}

func TestCreatePlanFailsWhenNoCapableExecutor(t *testing.T) {
	pc := baseContext()
	// Remove everything that can handle the "execution" capability.
	pc.Agents = pc.Agents[:2]
	pc.Tools = pc.Tools[:2]

	_, err := newEngine().CreatePlan(context.Background(), pc)
	mustValidationError(t, err, planner.IssueMissingExecutor)
}

func TestHighRiskNodeRequiresApprovalFlag(t *testing.T) {
	risky := executableNode("n1")
	risky.Risk = planner.RiskHigh
	risky.RequiresApproval = false
	plan := handmadePlan([]planner.Node{risky}, nil)

	err := newEngine().ValidatePlan(context.Background(), plan)
	mustValidationError(t, err, planner.IssueApprovalMissing)

	risky.RequiresApproval = true
	plan = handmadePlan([]planner.Node{risky}, nil)
	if err := newEngine().ValidatePlan(context.Background(), plan); err != nil {
		t.Errorf("flagged high-risk node should validate, got: %v", err)
	}
}

func TestValidatorDetectsMissingValidationCriteria(t *testing.T) {
	n := executableNode("n1")
	n.ValidationCriteria = nil
	plan := handmadePlan([]planner.Node{n}, nil)

	err := newEngine().ValidatePlan(context.Background(), plan)
	mustValidationError(t, err, planner.IssueMissingValidation)
}

// ---------------------------------------------------------------------------
// Policies and budget
// ---------------------------------------------------------------------------

func TestDenyPolicyBlocksPlan(t *testing.T) {
	pc := baseContext()
	pc.Policies = []planner.Policy{{
		ID:       "pol-no-exec",
		Name:     "no external execution",
		Effect:   planner.PolicyDeny,
		Selector: planner.PolicySelector{Capabilities: []string{"execution"}},
	}}

	_, err := newEngine().CreatePlan(context.Background(), pc)
	var pve *planner.PolicyViolationError
	if !errors.As(err, &pve) {
		t.Fatalf("error = %v, want *PolicyViolationError", err)
	}
	if len(pve.Violations) == 0 || pve.Violations[0].PolicyID != "pol-no-exec" {
		t.Errorf("violations = %+v, want pol-no-exec", pve.Violations)
	}
}

func TestBudgetExceededBlocksPlan(t *testing.T) {
	pc := baseContext()
	pc.Budget.MaxTotalCostUSD = 0.001

	_, err := newEngine().CreatePlan(context.Background(), pc)
	var pve *planner.PolicyViolationError
	if !errors.As(err, &pve) {
		t.Fatalf("error = %v, want *PolicyViolationError", err)
	}
	if pve.Violations[0].PolicyID != "budget.max_cost" {
		t.Errorf("violation = %+v, want budget.max_cost", pve.Violations[0])
	}
}

// ---------------------------------------------------------------------------
// Clarification gate
// ---------------------------------------------------------------------------

func TestClarificationGateAsksWhenAssumptionsForbidden(t *testing.T) {
	pc := baseContext()
	pc.UserGoal = "fix it"
	pc.Constraints = []planner.Constraint{{Type: planner.ConstraintNoAssumptions}}

	_, err := newEngine().CreatePlan(context.Background(), pc)
	var cne *planner.ClarificationNeededError
	if !errors.As(err, &cne) {
		t.Fatalf("error = %v, want *ClarificationNeededError", err)
	}
	if len(cne.Questions) == 0 {
		t.Error("clarification error carries no questions")
	}
}

func TestClarificationGateProceedsWithAssumptions(t *testing.T) {
	pc := planner.PlanningContext{
		TaskID:   "task-vague",
		UserGoal: "fix it",
		Agents: []planner.AgentCapability{
			{ID: "agent-generalist", Skills: []string{"*"}, MaxRisk: planner.RiskCritical, Available: true},
		},
		Tools: []planner.ToolCapability{
			{Name: "toolbox", Capabilities: []string{"general"}, Available: true},
		},
	}

	plan, err := newEngine().CreatePlan(context.Background(), pc)
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}
	if len(plan.Assumptions) == 0 {
		t.Error("plan proceeded past open questions without recording assumptions")
	}
}

// ---------------------------------------------------------------------------
// Versioning and patches
// ---------------------------------------------------------------------------

func TestPlanVersioning(t *testing.T) {
	store := planner.NewInMemoryPlanStore()
	e := newEngine(planner.WithStore(store))
	ctx := context.Background()
	pc := baseContext()

	p1, err := e.CreatePlan(ctx, pc)
	if err != nil {
		t.Fatalf("CreatePlan #1: %v", err)
	}
	p2, err := e.CreatePlan(ctx, pc)
	if err != nil {
		t.Fatalf("CreatePlan #2: %v", err)
	}

	if p1.Version != 1 || p2.Version != 2 {
		t.Errorf("versions = %d, %d, want 1, 2", p1.Version, p2.Version)
	}
	if p1.ID == p2.ID {
		t.Errorf("plan IDs collide: %s", p1.ID)
	}

	stored1, err := store.GetPlan(ctx, p1.ID)
	if err != nil {
		t.Fatalf("GetPlan(v1): %v", err)
	}
	if stored1.Status != planner.PlanStatusSuperseded {
		t.Errorf("v1 status = %s, want superseded", stored1.Status)
	}

	all, err := store.ListPlans(ctx, pc.TaskID)
	if err != nil {
		t.Fatalf("ListPlans: %v", err)
	}
	if len(all) != 2 {
		t.Errorf("ListPlans returned %d plans, want 2", len(all))
	}

	latest, err := store.LatestPlan(ctx, pc.TaskID)
	if err != nil {
		t.Fatalf("LatestPlan: %v", err)
	}
	if latest.ID != p2.ID {
		t.Errorf("latest = %s, want %s", latest.ID, p2.ID)
	}
}

func TestApplyPatchAddsNodeAndBumpsVersion(t *testing.T) {
	e := newEngine()
	ctx := context.Background()

	plan, err := e.CreatePlan(ctx, baseContext())
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	review := planner.Node{
		ID:                 "n4",
		Name:               "Final review",
		Capability:         "review",
		AssignedAgent:      "agent-writer",
		ValidationCriteria: []string{"review sign-off recorded"},
	}
	patch := planner.PlanPatch{
		ID:          "patch-manual-1",
		PlanID:      plan.ID,
		BaseVersion: plan.Version,
		Reason:      "add a review step before completion",
		Ops: []planner.PatchOp{
			{Type: planner.PatchAddNode, Node: &review},
			{Type: planner.PatchAddEdge, Edge: &planner.Edge{From: "n3", To: "n4", Kind: planner.EdgeSequence}},
		},
	}

	next, err := e.ApplyPatch(ctx, plan.ID, patch)
	if err != nil {
		t.Fatalf("ApplyPatch: %v", err)
	}
	if next.Version != 2 {
		t.Errorf("Version = %d, want 2", next.Version)
	}
	if len(next.Nodes) != 4 {
		t.Errorf("len(Nodes) = %d, want 4", len(next.Nodes))
	}
	if next.NodeByID("n4") == nil {
		t.Error("patched plan lacks n4")
	}
	if _, ok := next.Validation.NodeCriteria["n4"]; !ok {
		t.Error("node criteria snapshot was not rebuilt for n4")
	}

	old, err := e.Store().GetPlan(ctx, plan.ID)
	if err != nil {
		t.Fatalf("GetPlan(old): %v", err)
	}
	if old.Status != planner.PlanStatusSuperseded {
		t.Errorf("old plan status = %s, want superseded", old.Status)
	}
}

func TestApplyPatchVersionConflict(t *testing.T) {
	e := newEngine()
	ctx := context.Background()

	plan, err := e.CreatePlan(ctx, baseContext())
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	stale := planner.PlanPatch{
		PlanID:      plan.ID,
		BaseVersion: plan.Version + 5, // wrong base
		Ops:         []planner.PatchOp{{Type: planner.PatchSetGoal, Goal: "anything"}},
	}
	if _, err := e.ApplyPatch(ctx, plan.ID, stale); !errors.Is(err, planner.ErrVersionConflict) {
		t.Errorf("error = %v, want ErrVersionConflict", err)
	}
}

func TestApplyPatchRejectsInvalidResult(t *testing.T) {
	e := newEngine()
	ctx := context.Background()

	plan, err := e.CreatePlan(ctx, baseContext())
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	// A cycle-creating patch must be rejected and must not touch the stored plan.
	bad := planner.PlanPatch{
		PlanID:      plan.ID,
		BaseVersion: plan.Version,
		Ops: []planner.PatchOp{
			{Type: planner.PatchAddEdge, Edge: &planner.Edge{From: "n3", To: "n1"}},
		},
	}
	err = func() error { _, err := e.ApplyPatch(ctx, plan.ID, bad); return err }()
	mustValidationError(t, err, planner.IssueCycle)

	current, err := e.Store().LatestPlan(ctx, "task-1")
	if err != nil {
		t.Fatalf("LatestPlan: %v", err)
	}
	if current.Version != 1 || current.Status != planner.PlanStatusValidated {
		t.Errorf("rejected patch mutated stored state: v%d %s", current.Version, current.Status)
	}
}

// ---------------------------------------------------------------------------
// Replanning
// ---------------------------------------------------------------------------

func TestReplanAfterNodeFailureReassignsTool(t *testing.T) {
	e := newEngine()
	ctx := context.Background()
	pc := baseContext()

	plan, err := e.CreatePlan(ctx, pc)
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	// The runtime exhausted n3's retry budget (default max 3 attempts).
	pc.CurrentState = planner.TaskState{
		Status:       planner.TaskStatusRunning,
		ActivePlanID: plan.ID,
		NodeAttempts: map[string]int{"n3": 3},
	}
	patch, err := e.HandleEvent(ctx, pc, planner.Event{
		Type:    planner.EventNodeFailed,
		NodeID:  "n3",
		Message: "publish endpoint returned 503",
	})
	if err != nil {
		t.Fatalf("HandleEvent: %v", err)
	}
	if patch == nil {
		t.Fatal("expected a replan patch, got nil")
	}
	if patch.Trigger != planner.TriggerNodeFailed {
		t.Errorf("Trigger = %s, want node_failed", patch.Trigger)
	}
	if len(patch.Ops) != 1 || patch.Ops[0].Type != planner.PatchUpdateNode {
		t.Fatalf("Ops = %+v, want one update_node", patch.Ops)
	}
	if got := patch.Ops[0].Node.AssignedTool; got != "channel.broadcast" {
		t.Errorf("reassigned tool = %q, want channel.broadcast", got)
	}

	next, err := e.ApplyPatch(ctx, plan.ID, *patch)
	if err != nil {
		t.Fatalf("ApplyPatch: %v", err)
	}
	moved := next.NodeByID("n3")
	if moved.AssignedTool != "channel.broadcast" {
		t.Errorf("v2 n3 tool = %q, want channel.broadcast", moved.AssignedTool)
	}
	if moved.Status != planner.NodeStatusPending || moved.Attempts != 0 {
		t.Errorf("v2 n3 not reset: status=%s attempts=%d", moved.Status, moved.Attempts)
	}
	if !moved.RequiresApproval {
		t.Error("v2 n3 lost its approval requirement")
	}
}

func TestHandleEventLeavesRetryToRuntime(t *testing.T) {
	e := newEngine()
	ctx := context.Background()
	pc := baseContext()

	if _, err := e.CreatePlan(ctx, pc); err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	pc.CurrentState.NodeAttempts = map[string]int{"n3": 1} // budget not exhausted
	patch, err := e.HandleEvent(ctx, pc, planner.Event{Type: planner.EventNodeFailed, NodeID: "n3"})
	if err != nil {
		t.Fatalf("HandleEvent: %v", err)
	}
	if patch != nil {
		t.Errorf("expected no patch while retries remain, got %+v", patch)
	}
}

func TestReplanOnGoalChange(t *testing.T) {
	e := newEngine()
	ctx := context.Background()
	pc := baseContext()

	plan, err := e.CreatePlan(ctx, pc)
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	newGoal := "Gather customer feedback from the last quarter, then draft a satisfaction report"
	patch, err := e.HandleEvent(ctx, pc, planner.Event{
		Type:    planner.EventGoalChanged,
		Payload: map[string]string{"goal": newGoal},
	})
	if err != nil {
		t.Fatalf("HandleEvent(goal change): %v", err)
	}
	if patch == nil {
		t.Fatal("expected a goal-change patch")
	}

	next, err := e.ApplyPatch(ctx, plan.ID, *patch)
	if err != nil {
		t.Fatalf("ApplyPatch: %v", err)
	}
	if next.Goal != newGoal {
		t.Errorf("Goal = %q, want the new goal", next.Goal)
	}
	if len(next.Nodes) != 2 {
		t.Fatalf("len(Nodes) = %d, want 2 for the two-step goal", len(next.Nodes))
	}
	for _, n := range next.Nodes {
		if n.AssignedAgent == "" && n.AssignedTool == "" {
			t.Errorf("replanned node %s has no executor", n.ID)
		}
	}
	if err := e.ValidatePlan(ctx, next); err != nil {
		t.Errorf("replanned plan is invalid: %v", err)
	}
}

func TestReplanWhenToolBecomesUnavailable(t *testing.T) {
	e := newEngine()
	ctx := context.Background()
	pc := baseContext()

	plan, err := e.CreatePlan(ctx, pc)
	if err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}

	patch, err := e.HandleEvent(ctx, pc, planner.Event{
		Type:    planner.EventToolUnavailable,
		Payload: map[string]string{"tool": "channel.publish"},
	})
	if err != nil {
		t.Fatalf("HandleEvent: %v", err)
	}
	if patch == nil || len(patch.Ops) != 1 {
		t.Fatalf("patch = %+v, want one op for the publish node", patch)
	}
	if got := patch.Ops[0].Node.AssignedTool; got != "channel.broadcast" {
		t.Errorf("reassigned tool = %q, want channel.broadcast", got)
	}

	next, err := e.ApplyPatch(ctx, plan.ID, *patch)
	if err != nil {
		t.Fatalf("ApplyPatch: %v", err)
	}
	if next.NodeByID("n3").AssignedTool != "channel.broadcast" {
		t.Error("v2 did not move off the unavailable tool")
	}
}

// ---------------------------------------------------------------------------
// Store behavior
// ---------------------------------------------------------------------------

func TestStoreIsolatesStoredState(t *testing.T) {
	store := planner.NewInMemoryPlanStore()
	ctx := context.Background()

	plan := handmadePlan([]planner.Node{executableNode("n1")}, nil)
	if err := store.SavePlan(ctx, plan); err != nil {
		t.Fatalf("SavePlan: %v", err)
	}

	got, err := store.GetPlan(ctx, plan.ID)
	if err != nil {
		t.Fatalf("GetPlan: %v", err)
	}
	got.Nodes[0].Name = "mutated"
	got.Validation.SuccessCriteria[0] = "mutated"

	again, err := store.GetPlan(ctx, plan.ID)
	if err != nil {
		t.Fatalf("GetPlan #2: %v", err)
	}
	if again.Nodes[0].Name == "mutated" || again.Validation.SuccessCriteria[0] == "mutated" {
		t.Error("mutating a returned plan leaked into the store")
	}

	if _, err := store.GetPlan(ctx, "nope"); !errors.Is(err, planner.ErrPlanNotFound) {
		t.Errorf("missing plan error = %v, want ErrPlanNotFound", err)
	}
}

func TestEngineRecordsEvents(t *testing.T) {
	e := newEngine()
	ctx := context.Background()
	pc := baseContext()

	if _, err := e.CreatePlan(ctx, pc); err != nil {
		t.Fatalf("CreatePlan: %v", err)
	}
	events, err := e.Store().ListEvents(ctx, pc.TaskID)
	if err != nil {
		t.Fatalf("ListEvents: %v", err)
	}
	if len(events) == 0 || events[len(events)-1].Type != planner.EventPlanCreated {
		t.Errorf("events = %+v, want a trailing plan.created", events)
	}
}
