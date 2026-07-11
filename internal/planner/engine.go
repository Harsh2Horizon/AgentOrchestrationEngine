package planner

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// Engine is the deterministic layer of the planner. It owns the pipeline
//
//	goal -> spec -> clarification gate -> decompose -> dependencies
//	     -> capability resolution -> policy check -> validation
//	     -> versioned plan -> compiled DAG
//
// The reasoning stages (spec, decomposition, replans) are delegated to a
// PlannerAgent; everything the agent proposes is normalized, resolved,
// policy-checked and validated here before it is stored. The Engine never
// executes tools: its outputs are plans, patches and compiled DAGs for a
// runtime to execute, and its only inputs from that runtime are events.
type Engine struct {
	agent     PlannerAgent
	gate      ClarificationGate
	resolver  CapabilityResolver
	policy    PolicyChecker
	validator PlanValidator
	compiler  PlanCompiler
	store     PlanStore
	hooks     Hooks
	log       Logger
	now       func() time.Time
	seq       atomic.Uint64
}

type Option func(*Engine)

func WithAgent(a PlannerAgent) Option          { return func(e *Engine) { e.agent = a } }
func WithGate(g ClarificationGate) Option      { return func(e *Engine) { e.gate = g } }
func WithResolver(r CapabilityResolver) Option { return func(e *Engine) { e.resolver = r } }
func WithPolicyChecker(p PolicyChecker) Option { return func(e *Engine) { e.policy = p } }
func WithValidator(v PlanValidator) Option     { return func(e *Engine) { e.validator = v } }
func WithCompiler(c PlanCompiler) Option       { return func(e *Engine) { e.compiler = c } }
func WithStore(s PlanStore) Option             { return func(e *Engine) { e.store = s } }
func WithHooks(h Hooks) Option                 { return func(e *Engine) { e.hooks = h } }
func WithLogger(l Logger) Option               { return func(e *Engine) { e.log = l } }
func WithClock(now func() time.Time) Option    { return func(e *Engine) { e.now = now } }

// NewEngine returns an Engine with deterministic defaults for every
// validation/compilation stage; any of them can be replaced via options.
// The reasoning layer has NO default: planning is agentic, so an agent —
// normally NewLLMPlannerAgent — must be injected via WithAgent, and an
// engine without one refuses to plan with ErrNoPlannerAgent.
func NewEngine(opts ...Option) *Engine {
	e := &Engine{
		gate:      NewThresholdClarificationGate(),
		resolver:  GreedyCapabilityResolver{},
		policy:    NewRuleBasedPolicyChecker(),
		validator: NewDefaultValidator(),
		compiler:  TopoCompiler{},
		store:     NewInMemoryPlanStore(),
		log:       NopLogger(),
		now:       time.Now,
	}
	for _, opt := range opts {
		opt(e)
	}
	return e
}

// Store exposes the engine's plan store (read access for callers that want
// to inspect versions, patches and events).
func (e *Engine) Store() PlanStore { return e.store }

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// CreatePlan runs the full planning pipeline and stores the result as the
// next plan version for the task. It returns *ClarificationNeededError when
// the gate decides the goal is too ambiguous, *PolicyViolationError when a
// deny policy or the budget blocks the plan, and *ValidationError when the
// proposal cannot be made executable.
func (e *Engine) CreatePlan(ctx context.Context, pc PlanningContext) (*Plan, error) {
	if e.agent == nil {
		return nil, ErrNoPlannerAgent
	}
	if err := checkContext(pc); err != nil {
		return nil, err
	}

	spec, err := e.agent.ProposeSpec(ctx, pc)
	if err != nil {
		return nil, fmt.Errorf("task specification: %w", err)
	}

	decision, err := e.gate.Evaluate(ctx, pc, spec)
	if err != nil {
		return nil, fmt.Errorf("clarification gate: %w", err)
	}
	if decision.NeedsClarification {
		e.log.Infof("planner: task %s paused for clarification (%d question(s))", pc.TaskID, len(decision.Questions))
		return nil, &ClarificationNeededError{TaskID: pc.TaskID, Questions: decision.Questions}
	}

	proposal, err := e.agent.ProposePlan(ctx, pc, spec)
	if err != nil {
		return nil, fmt.Errorf("decomposition: %w", err)
	}
	if proposal == nil || len(proposal.Nodes) == 0 {
		return nil, fmt.Errorf("planner: agent proposed an empty plan for task %s", pc.TaskID)
	}

	plan := e.assemble(pc, spec, proposal, decision.Assumptions)

	// Version against the current head. Read first, validate, then commit —
	// an invalid proposal must not supersede a working plan.
	prev, err := e.store.LatestPlan(ctx, pc.TaskID)
	switch {
	case err == nil:
		plan.Version = prev.Version + 1
	case errors.Is(err, ErrPlanNotFound):
		plan.Version = 1
		prev = nil
	default:
		return nil, fmt.Errorf("loading previous plan: %w", err)
	}
	plan.ID = formatPlanID(pc.TaskID, plan.Version)

	if err := e.finalize(ctx, &pc, plan); err != nil {
		return nil, err
	}
	plan.Status = PlanStatusValidated

	if prev != nil && !prev.Status.IsTerminal() {
		prev.Status = PlanStatusSuperseded
		if err := e.store.SavePlan(ctx, prev); err != nil {
			return nil, fmt.Errorf("superseding plan %s: %w", prev.ID, err)
		}
		e.appendEvent(ctx, Event{Type: EventPlanSuperseded, TaskID: pc.TaskID, PlanID: prev.ID,
			Message: fmt.Sprintf("superseded by %s", plan.ID)})
	}
	if err := e.store.SavePlan(ctx, plan); err != nil {
		return nil, fmt.Errorf("saving plan %s: %w", plan.ID, err)
	}

	e.appendEvent(ctx, Event{Type: EventPlanCreated, TaskID: pc.TaskID, PlanID: plan.ID,
		Message: fmt.Sprintf("version %d with %d node(s)", plan.Version, len(plan.Nodes))})
	e.hooks.planCreated(plan)
	e.log.Infof("planner: created plan %s (v%d, %d nodes, %d edges)", plan.ID, plan.Version, len(plan.Nodes), len(plan.Edges))
	return plan, nil
}

// Replan asks the reasoning layer for a patch against the current plan (or
// req.PlanID if set), dry-run applies it, re-resolves and re-validates the
// result, enriches the patch with the engine's deterministic resolution and
// stores it. The patch is NOT applied — the caller decides when to call
// ApplyPatch, so a running executor is never re-planned underneath.
func (e *Engine) Replan(ctx context.Context, pc PlanningContext, req ReplanRequest) (*PlanPatch, error) {
	if e.agent == nil {
		return nil, ErrNoPlannerAgent
	}
	if strings.TrimSpace(pc.TaskID) == "" {
		return nil, ErrEmptyTaskID
	}

	var plan *Plan
	var err error
	if req.PlanID != "" {
		plan, err = e.store.GetPlan(ctx, req.PlanID)
	} else {
		plan, err = e.store.LatestPlan(ctx, pc.TaskID)
	}
	if err != nil {
		return nil, err
	}

	patch, err := e.agent.ProposeReplan(ctx, pc, plan, req)
	if err != nil {
		return nil, fmt.Errorf("replan proposal: %w", err)
	}
	if patch == nil {
		return nil, nil // the agent sees nothing to change
	}

	// The proposal only owns Ops and Reason; bookkeeping is the engine's.
	patch.PlanID = plan.ID
	patch.BaseVersion = plan.Version
	if patch.Trigger == "" {
		patch.Trigger = req.Trigger
	}
	patch.ID = e.newID("patch")
	patch.CreatedAt = e.now()

	if len(patch.Ops) > 0 {
		// Dry run: only patches that yield a valid next version are stored.
		candidate, err := applyOps(plan.Clone(), patch.Ops)
		if err != nil {
			return nil, fmt.Errorf("planner: proposed patch does not apply: %w", err)
		}
		candidate.Version = plan.Version + 1
		candidate.ID = formatPlanID(candidate.TaskID, candidate.Version)
		candidate.Status = PlanStatusDraft
		if err := e.finalize(ctx, &pc, candidate); err != nil {
			return nil, fmt.Errorf("planner: proposed patch yields an invalid plan: %w", err)
		}
		// Enrich node ops with the finalized state (executors assigned,
		// approval flags set) so the stored patch is self-contained and
		// ApplyPatch reproduces exactly what was validated here.
		for i := range patch.Ops {
			op := &patch.Ops[i]
			if (op.Type == PatchAddNode || op.Type == PatchUpdateNode) && op.Node != nil {
				if finalized := candidate.NodeByID(op.Node.ID); finalized != nil {
					fn := finalized.Clone()
					op.Node = &fn
				}
			}
		}
	}

	if err := e.store.SavePatch(ctx, patch); err != nil {
		return nil, fmt.Errorf("saving patch: %w", err)
	}
	e.appendEvent(ctx, Event{Type: EventPatchProposed, TaskID: pc.TaskID, PlanID: plan.ID,
		NodeID: req.NodeID, Message: patch.Reason})
	e.hooks.patchProposed(patch)
	e.log.Infof("planner: proposed patch %s on %s (%s, %d op(s))", patch.ID, plan.ID, patch.Trigger, len(patch.Ops))
	return patch, nil
}

// ApplyPatch applies a patch to the identified plan, producing and storing
// the next version; the old version is marked superseded. The patch must
// target the plan's current version (ErrVersionConflict otherwise).
//
// Validation here is structural (no capability catalog is available);
// catalog-aware validation already ran when the patch was proposed via
// Replan. Hand-built patches that skip Replan get structural guarantees only.
func (e *Engine) ApplyPatch(ctx context.Context, planID string, patch PlanPatch) (*Plan, error) {
	plan, err := e.store.GetPlan(ctx, planID)
	if err != nil {
		return nil, err
	}
	if patch.BaseVersion != plan.Version {
		return nil, fmt.Errorf("%w: patch targets v%d, plan %s is at v%d",
			ErrVersionConflict, patch.BaseVersion, plan.ID, plan.Version)
	}
	if len(patch.Ops) == 0 {
		return nil, ErrEmptyPatch
	}

	next, err := applyOps(plan.Clone(), patch.Ops)
	if err != nil {
		return nil, err
	}
	next.Version = plan.Version + 1
	next.ID = formatPlanID(next.TaskID, next.Version)
	next.CreatedAt = e.now()
	next.Status = PlanStatusDraft

	if err := e.finalize(ctx, nil, next); err != nil {
		return nil, err
	}
	next.Status = PlanStatusValidated

	plan.Status = PlanStatusSuperseded
	if err := e.store.SavePlan(ctx, plan); err != nil {
		return nil, fmt.Errorf("superseding plan %s: %w", plan.ID, err)
	}
	if err := e.store.SavePlan(ctx, next); err != nil {
		return nil, fmt.Errorf("saving plan %s: %w", next.ID, err)
	}
	if patch.ID != "" {
		if err := e.store.SavePatch(ctx, &patch); err != nil { // idempotent for Replan-produced patches
			return nil, fmt.Errorf("saving patch: %w", err)
		}
	}

	e.appendEvent(ctx, Event{Type: EventPatchApplied, TaskID: next.TaskID, PlanID: next.ID,
		Message: fmt.Sprintf("patch %s: %s", patch.ID, patch.Reason)})
	e.hooks.patchApplied(next, &patch)
	e.log.Infof("planner: applied patch %s -> plan %s (v%d)", patch.ID, next.ID, next.Version)
	return next, nil
}

// CompilePlan validates the plan structurally and lowers it into the
// executable DAG the runtime consumes.
func (e *Engine) CompilePlan(ctx context.Context, plan *Plan) (*ExecutablePlan, error) {
	if plan == nil {
		return nil, fmt.Errorf("planner: cannot compile a nil plan")
	}
	if err := e.validator.Validate(ctx, nil, plan); err != nil {
		e.hooks.validationFailed(plan.ID, err)
		return nil, err
	}
	return e.compiler.Compile(ctx, plan)
}

// ValidatePlan checks structural invariants: DAG shape, executors assigned,
// approval flags, validation criteria. Catalog-aware checks (tool/agent
// existence and availability, budget, policies) need a PlanningContext — use
// ValidatePlanInContext, or rely on CreatePlan/Replan which always run them.
func (e *Engine) ValidatePlan(ctx context.Context, plan *Plan) error {
	return e.validator.Validate(ctx, nil, plan)
}

// ValidatePlanInContext runs the full validation, including catalog, budget
// and policy checks.
func (e *Engine) ValidatePlanInContext(ctx context.Context, pc PlanningContext, plan *Plan) error {
	return e.validator.Validate(ctx, &pc, plan)
}

// HandleEvent ingests runtime and user feedback while a plan executes; this
// is what keeps the planner live during execution. Every event is appended to
// the store. Events that invalidate the current plan (a node out of retries,
// a resource gone, a changed goal) trigger a replan, and the proposed —
// already validated — patch is returned. The caller decides when to
// ApplyPatch; the planner never swaps a plan under a running executor.
func (e *Engine) HandleEvent(ctx context.Context, pc PlanningContext, ev Event) (*PlanPatch, error) {
	if ev.TaskID == "" {
		ev.TaskID = pc.TaskID
	}
	if ev.ID == "" {
		ev.ID = e.newID("evt")
	}
	if ev.Timestamp.IsZero() {
		ev.Timestamp = e.now()
	}
	if err := e.store.AppendEvent(ctx, ev); err != nil {
		return nil, fmt.Errorf("appending event: %w", err)
	}
	e.hooks.event(ev)

	switch ev.Type {
	case EventNodeFailed:
		plan, err := e.store.LatestPlan(ctx, pc.TaskID)
		if err != nil {
			return nil, err
		}
		node := plan.NodeByID(ev.NodeID)
		if node == nil {
			return nil, fmt.Errorf("%w: %s", ErrNodeNotFound, ev.NodeID)
		}
		attempts := pc.CurrentState.NodeAttempts[ev.NodeID]
		if a, err := strconv.Atoi(ev.Payload["attempts"]); err == nil && a > attempts {
			attempts = a
		}
		if attempts < node.Retry.MaxAttempts {
			e.log.Debugf("planner: node %s failed (attempt %d/%d); leaving the retry to the runtime",
				ev.NodeID, attempts, node.Retry.MaxAttempts)
			return nil, nil
		}
		return e.Replan(ctx, pc, ReplanRequest{
			PlanID: plan.ID, Trigger: TriggerNodeFailed, NodeID: ev.NodeID, Details: ev.Message,
		})

	case EventToolUnavailable:
		return e.Replan(ctx, pc, ReplanRequest{Trigger: TriggerResourceUnavailable, Details: ev.Payload["tool"]})

	case EventAgentUnavailable:
		return e.Replan(ctx, pc, ReplanRequest{Trigger: TriggerResourceUnavailable, Details: ev.Payload["agent"]})

	case EventGoalChanged:
		return e.Replan(ctx, pc, ReplanRequest{Trigger: TriggerGoalChanged, NewGoal: ev.Payload["goal"]})

	case EventUserMessage:
		if goal := ev.Payload["new_goal"]; goal != "" {
			return e.Replan(ctx, pc, ReplanRequest{Trigger: TriggerGoalChanged, NewGoal: goal})
		}
		return nil, nil

	default:
		return nil, nil
	}
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

// assemble normalizes a proposal into a draft plan: stable IDs, defaults,
// deduplicated edges and a validation plan.
func (e *Engine) assemble(pc PlanningContext, spec *TaskSpec, proposal *PlanProposal, gateAssumptions []string) *Plan {
	plan := &Plan{
		TaskID:    pc.TaskID,
		Goal:      spec.Goal,
		Status:    PlanStatusDraft,
		CreatedAt: e.now(),
	}
	plan.Assumptions = append(append(cloneStrings(spec.Assumptions), proposal.Assumptions...), gateAssumptions...)
	plan.Assumptions = dedupeStrings(plan.Assumptions)

	nodes := make([]Node, len(proposal.Nodes))
	for i, n := range proposal.Nodes {
		nn := n.Clone()
		if nn.ID == "" {
			nn.ID = fmt.Sprintf("n%d", i+1)
		}
		if nn.Name == "" {
			nn.Name = nn.ID
		}
		if nn.Capability == "" {
			nn.Capability = "general"
		}
		if nn.Status == "" {
			nn.Status = NodeStatusPending
		}
		if nn.Retry == (RetryPolicy{}) {
			nn.Retry = DefaultRetryPolicy()
		}
		if len(nn.ValidationCriteria) == 0 {
			desc := nn.Description
			if desc == "" {
				desc = nn.Name
			}
			nn.ValidationCriteria = []string{fmt.Sprintf("Output of %q is present and consistent with: %s", nn.Name, desc)}
		}
		nodes[i] = nn
	}
	plan.Nodes = nodes
	plan.Edges = dedupeEdges(proposal.Edges)

	criteria := cloneStrings(proposal.SuccessCriteria)
	if len(criteria) == 0 {
		criteria = []string{fmt.Sprintf("Goal satisfied: %q", spec.Goal)}
	}
	plan.Validation = ValidationPlan{SuccessCriteria: criteria, NodeCriteria: nodeCriteria(nodes)}
	return plan
}

// finalize is the deterministic tail of the pipeline, shared by CreatePlan,
// Replan (dry run) and ApplyPatch: resolve executors, apply policy, rebuild
// the node-criteria snapshot, validate. With pc == nil the capability and
// policy stages are skipped and validation is structural only.
func (e *Engine) finalize(ctx context.Context, pc *PlanningContext, plan *Plan) error {
	if pc != nil {
		nodes, err := e.resolver.Resolve(ctx, *pc, plan.Nodes)
		if err != nil {
			return fmt.Errorf("capability resolution: %w", err)
		}
		plan.Nodes = nodes

		res, err := e.policy.Check(ctx, *pc, plan)
		if err != nil {
			return fmt.Errorf("policy check: %w", err)
		}
		for i := range plan.Nodes {
			if res.RequireApproval[plan.Nodes[i].ID] {
				plan.Nodes[i].RequiresApproval = true
			}
		}
		if len(res.Violations) > 0 {
			return &PolicyViolationError{TaskID: plan.TaskID, Violations: res.Violations}
		}
	}

	plan.Validation.NodeCriteria = nodeCriteria(plan.Nodes)

	if err := e.validator.Validate(ctx, pc, plan); err != nil {
		e.hooks.validationFailed(plan.ID, err)
		return err
	}
	return nil
}

// applyOps replays patch operations onto a plan clone. Removing a node
// cascades to its edges and criteria; set_goal rewrites the plan-level
// success criteria to track the new goal.
func applyOps(plan *Plan, ops []PatchOp) (*Plan, error) {
	for _, op := range ops {
		switch op.Type {
		case PatchAddNode:
			if op.Node == nil {
				return nil, fmt.Errorf("planner: add_node op without a node")
			}
			if plan.NodeByID(op.Node.ID) != nil {
				return nil, fmt.Errorf("%w: %s", ErrDuplicateNodeID, op.Node.ID)
			}
			n := op.Node.Clone()
			if n.Status == "" {
				n.Status = NodeStatusPending
			}
			if n.Retry == (RetryPolicy{}) {
				n.Retry = DefaultRetryPolicy()
			}
			plan.Nodes = append(plan.Nodes, n)

		case PatchUpdateNode:
			if op.Node == nil {
				return nil, fmt.Errorf("planner: update_node op without a node")
			}
			found := false
			for i := range plan.Nodes {
				if plan.Nodes[i].ID == op.Node.ID {
					plan.Nodes[i] = op.Node.Clone()
					found = true
					break
				}
			}
			if !found {
				return nil, fmt.Errorf("%w: %s", ErrNodeNotFound, op.Node.ID)
			}

		case PatchRemoveNode:
			id := op.NodeID
			if id == "" && op.Node != nil {
				id = op.Node.ID
			}
			idx := -1
			for i := range plan.Nodes {
				if plan.Nodes[i].ID == id {
					idx = i
					break
				}
			}
			if idx < 0 {
				return nil, fmt.Errorf("%w: %s", ErrNodeNotFound, id)
			}
			plan.Nodes = append(plan.Nodes[:idx], plan.Nodes[idx+1:]...)
			var kept []Edge
			for _, ed := range plan.Edges {
				if ed.From != id && ed.To != id {
					kept = append(kept, ed)
				}
			}
			plan.Edges = kept
			delete(plan.Validation.NodeCriteria, id)

		case PatchAddEdge:
			if op.Edge == nil {
				return nil, fmt.Errorf("planner: add_edge op without an edge")
			}
			exists := false
			for _, ed := range plan.Edges {
				if ed.From == op.Edge.From && ed.To == op.Edge.To {
					exists = true
					break
				}
			}
			if !exists {
				plan.Edges = append(plan.Edges, *op.Edge)
			}

		case PatchRemoveEdge:
			if op.Edge == nil {
				return nil, fmt.Errorf("planner: remove_edge op without an edge")
			}
			var kept []Edge
			for _, ed := range plan.Edges {
				if !(ed.From == op.Edge.From && ed.To == op.Edge.To) {
					kept = append(kept, ed)
				}
			}
			plan.Edges = kept

		case PatchSetGoal:
			plan.Goal = op.Goal
			plan.Validation.SuccessCriteria = []string{fmt.Sprintf("Goal satisfied: %q", op.Goal)}

		default:
			return nil, fmt.Errorf("%w: %q", ErrUnknownPatchOp, op.Type)
		}
	}
	return plan, nil
}

func (e *Engine) appendEvent(ctx context.Context, ev Event) {
	ev.ID = e.newID("evt")
	ev.Timestamp = e.now()
	if err := e.store.AppendEvent(ctx, ev); err != nil {
		e.log.Warnf("planner: failed to append %s event: %v", ev.Type, err)
	}
	e.hooks.event(ev)
}

func (e *Engine) newID(prefix string) string {
	return fmt.Sprintf("%s-%d", prefix, e.seq.Add(1))
}

func formatPlanID(taskID string, version int) string {
	return fmt.Sprintf("plan-%s-v%d", taskID, version)
}

func checkContext(pc PlanningContext) error {
	if strings.TrimSpace(pc.TaskID) == "" {
		return ErrEmptyTaskID
	}
	if strings.TrimSpace(pc.UserGoal) == "" {
		return ErrEmptyGoal
	}
	return nil
}

func nodeCriteria(nodes []Node) map[string][]string {
	m := make(map[string][]string, len(nodes))
	for _, n := range nodes {
		m[n.ID] = cloneStrings(n.ValidationCriteria)
	}
	return m
}

func dedupeEdges(edges []Edge) []Edge {
	seen := make(map[string]bool, len(edges))
	var out []Edge
	for _, e := range edges {
		key := e.From + "\x00" + e.To
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, e)
	}
	return out
}

func dedupeStrings(in []string) []string {
	seen := make(map[string]bool, len(in))
	var out []string
	for _, s := range in {
		if seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}
