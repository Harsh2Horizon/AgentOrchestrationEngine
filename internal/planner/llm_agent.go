package planner

import (
	"agentorchestra/internal/llm"
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// LLMPlannerAgent is the agentic reasoning layer: every planning decision —
// structuring the goal, decomposing it into a DAG, and patching the DAG as
// execution feedback arrives — is made by a model, never by keyword rules.
// The Engine still owns everything deterministic (capability resolution,
// policy, validation, versioning), so a hallucinated plan cannot reach the
// runtime unchecked.
type LLMPlannerAgent struct {
	client llm.Client
	log    Logger

	// MaxRepairAttempts is how many times a malformed JSON reply is sent
	// back to the model with the parse error before giving up. Default 1.
	MaxRepairAttempts int
}

var _ PlannerAgent = (*LLMPlannerAgent)(nil)

func NewLLMPlannerAgent(client llm.Client, opts ...LLMPlannerOption) *LLMPlannerAgent {
	a := &LLMPlannerAgent{client: client, log: NopLogger(), MaxRepairAttempts: 1}
	for _, opt := range opts {
		opt(a)
	}
	return a
}

type LLMPlannerOption func(*LLMPlannerAgent)

func WithPlannerLogger(l Logger) LLMPlannerOption {
	return func(a *LLMPlannerAgent) { a.log = l }
}

// ---------------------------------------------------------------------------
// Stage 1: goal -> spec
// ---------------------------------------------------------------------------

const specSystem = `You are the specification stage of a task planner for an autonomous agent orchestrator (think: a coding agent like Claude Code that plans before acting).
Turn the user's raw goal into a structured task spec.

Respond with ONE JSON object:
{
  "goal": "the goal, restated precisely",
  "summary": "one-sentence summary",
  "objectives": ["ordered concrete sub-goals"],
  "deliverables": ["artifacts the user should end up with"],
  "assumptions": ["assumptions you are making"],
  "clarification_questions": ["questions ONLY if the goal is too ambiguous to plan safely"]
}

Rules:
- Objectives must be concrete and verifiable, in execution order.
- Ask clarification questions only when a wrong assumption would waste significant work or cause damage; otherwise assume reasonable defaults and record them under "assumptions".
- Never invent deliverables the user did not imply.`

func (a *LLMPlannerAgent) ProposeSpec(ctx context.Context, pc PlanningContext) (*TaskSpec, error) {
	var payload struct {
		Goal        string   `json:"goal"`
		Messages    []string `json:"recent_user_messages,omitempty"`
		Constraints []string `json:"constraints,omitempty"`
		Artifacts   []string `json:"available_artifacts,omitempty"`
	}
	payload.Goal = pc.UserGoal
	for _, m := range pc.UserMessages {
		payload.Messages = append(payload.Messages, m.Role+": "+m.Content)
	}
	for _, c := range pc.Constraints {
		payload.Constraints = append(payload.Constraints, fmt.Sprintf("%s %s=%s", c.Type, c.Key, c.Value))
	}
	for _, art := range pc.Artifacts {
		payload.Artifacts = append(payload.Artifacts, fmt.Sprintf("%s (%s)", art.Name, art.Type))
	}

	var out struct {
		Goal                   string   `json:"goal"`
		Summary                string   `json:"summary"`
		Objectives             []string `json:"objectives"`
		Deliverables           []string `json:"deliverables"`
		Assumptions            []string `json:"assumptions"`
		ClarificationQuestions []string `json:"clarification_questions"`
	}
	if err := a.completeJSON(ctx, specSystem, payload, &out); err != nil {
		return nil, fmt.Errorf("llm planner spec: %w", err)
	}

	spec := &TaskSpec{
		Goal:                   strings.TrimSpace(out.Goal),
		Summary:                out.Summary,
		Objectives:             out.Objectives,
		Deliverables:           out.Deliverables,
		Assumptions:            out.Assumptions,
		ClarificationQuestions: out.ClarificationQuestions,
		Constraints:            pc.Constraints,
		Inputs:                 pc.Artifacts,
	}
	if spec.Goal == "" {
		spec.Goal = pc.UserGoal
	}
	a.log.Debugf("planner/llm: spec produced %d objective(s), %d question(s)", len(spec.Objectives), len(spec.ClarificationQuestions))
	return spec, nil
}

// ---------------------------------------------------------------------------
// Stage 2: spec -> DAG proposal
// ---------------------------------------------------------------------------

const planSystem = `You are the decomposition stage of a task planner for an autonomous agent orchestrator. You design a DAG of work nodes that agents will execute — like a coding agent breaking a feature request into explore/implement/test/verify steps.

You are given the task spec plus the catalog of available agents and tools (with capability tags, risk and cost). Respond with ONE JSON object:
{
  "assumptions": ["planning assumptions"],
  "success_criteria": ["how to judge the whole plan succeeded"],
  "nodes": [
    {
      "id": "n1",
      "name": "short name",
      "description": "what this node does and why",
      "capability": "one capability tag matching the catalog (e.g. coding, research, execution)",
      "instruction": "the full instruction the executing agent will receive; make it self-contained",
      "inputs": ["artifact names consumed"],
      "outputs": ["artifact names produced"],
      "risk": "low|medium|high|critical",
      "validation_criteria": ["how to verify this node's output"]
    }
  ],
  "edges": [{"from": "n1", "to": "n2", "kind": "data|sequence|control", "reason": "why n2 needs n1"}]
}

Rules:
- The graph must be acyclic; every edge endpoint must be a node id from this plan.
- Prefer the smallest DAG that achieves the goal; parallelize independent nodes by NOT adding edges between them.
- Every node's "capability" must be coverable by at least one available agent or tool from the catalog.
- Mark side-effecting or dangerous work (deploys, deletions, publishing, arbitrary shell) as high or critical risk.
- Write instructions like you would brief a competent engineer: goal, context, constraints, definition of done.`

type llmNode struct {
	ID                 string   `json:"id"`
	Name               string   `json:"name"`
	Description        string   `json:"description"`
	Capability         string   `json:"capability"`
	Instruction        string   `json:"instruction"`
	Inputs             []string `json:"inputs"`
	Outputs            []string `json:"outputs"`
	Risk               string   `json:"risk"`
	ValidationCriteria []string `json:"validation_criteria"`
	AssignedTool       string   `json:"assigned_tool,omitempty"`
	AssignedAgent      string   `json:"assigned_agent,omitempty"`
}

type llmEdge struct {
	From   string `json:"from"`
	To     string `json:"to"`
	Kind   string `json:"kind"`
	Reason string `json:"reason"`
}

func (a *LLMPlannerAgent) ProposePlan(ctx context.Context, pc PlanningContext, spec *TaskSpec) (*PlanProposal, error) {
	payload := map[string]any{
		"spec": map[string]any{
			"goal":         spec.Goal,
			"summary":      spec.Summary,
			"objectives":   spec.Objectives,
			"deliverables": spec.Deliverables,
			"assumptions":  spec.Assumptions,
		},
		"catalog": catalogPayload(pc),
		"budget": map[string]any{
			"max_total_cost_usd": pc.Budget.MaxTotalCostUSD,
			"max_nodes":          pc.Budget.MaxNodes,
		},
	}

	var out struct {
		Assumptions     []string  `json:"assumptions"`
		SuccessCriteria []string  `json:"success_criteria"`
		Nodes           []llmNode `json:"nodes"`
		Edges           []llmEdge `json:"edges"`
	}
	if err := a.completeJSON(ctx, planSystem, payload, &out); err != nil {
		return nil, fmt.Errorf("llm planner decomposition: %w", err)
	}
	if len(out.Nodes) == 0 {
		return nil, fmt.Errorf("llm planner decomposition: model proposed no nodes")
	}

	proposal := &PlanProposal{
		Assumptions:     out.Assumptions,
		SuccessCriteria: out.SuccessCriteria,
	}
	for i, n := range out.Nodes {
		proposal.Nodes = append(proposal.Nodes, nodeFromLLM(n, i))
	}
	for _, e := range out.Edges {
		proposal.Edges = append(proposal.Edges, Edge{From: e.From, To: e.To, Kind: edgeKind(e.Kind), Reason: e.Reason})
	}
	a.log.Debugf("planner/llm: proposed %d node(s), %d edge(s)", len(proposal.Nodes), len(proposal.Edges))
	return proposal, nil
}

// ---------------------------------------------------------------------------
// Stage 3: feedback -> patch (the dynamically changing DAG)
// ---------------------------------------------------------------------------

const replanSystem = `You are the replanning stage of a task planner. Execution feedback has invalidated part of the current plan; propose the SMALLEST patch that repairs it. This is how the DAG changes dynamically: you add, update or remove nodes and edges — you do not regenerate the whole plan unless the goal itself changed.

Respond with ONE JSON object:
{
  "reason": "one-sentence summary of the change",
  "ops": [
    {"op": "add_node", "node": {<same node shape as planning, including "id">}},
    {"op": "update_node", "node": {<full replacement node, same id>}},
    {"op": "remove_node", "node_id": "n3"},
    {"op": "add_edge", "edge": {"from": "n1", "to": "n2", "kind": "sequence", "reason": "..."}},
    {"op": "remove_edge", "edge": {"from": "n1", "to": "n2"}},
    {"op": "set_goal", "goal": "the new goal"}
  ]
}

Rules:
- Nodes that already succeeded are sunk cost: keep them and build on their outputs; never remove or rerun them without cause.
- For a failed node, diagnose from the failure details: fix the instruction, switch "assigned_tool"/"capability" to an alternative from the catalog, or replace the node with a different approach.
- For an unavailable tool/agent, move affected nodes to alternatives via update_node (set "assigned_tool"/"assigned_agent", or clear them and adjust "capability").
- For a changed goal: set_goal, remove nodes that no longer serve it, add what is missing.
- The patched graph must remain acyclic and executable.
- Return {"reason": "...", "ops": []} if no change is needed.`

func (a *LLMPlannerAgent) ProposeReplan(ctx context.Context, pc PlanningContext, plan *Plan, req ReplanRequest) (*PlanPatch, error) {
	payload := map[string]any{
		"trigger": string(req.Trigger),
		"details": req.Details,
		"current_plan": map[string]any{
			"goal":  plan.Goal,
			"nodes": nodesToLLM(plan.Nodes, pc.CurrentState),
			"edges": edgesToLLM(plan.Edges),
		},
		"catalog": catalogPayload(pc),
	}
	if req.NodeID != "" {
		payload["affected_node_id"] = req.NodeID
	}
	if req.NewGoal != "" {
		payload["new_goal"] = req.NewGoal
	}

	var out struct {
		Reason string `json:"reason"`
		Ops    []struct {
			Op     string   `json:"op"`
			Node   *llmNode `json:"node"`
			NodeID string   `json:"node_id"`
			Edge   *llmEdge `json:"edge"`
			Goal   string   `json:"goal"`
			Reason string   `json:"reason"`
		} `json:"ops"`
	}
	if err := a.completeJSON(ctx, replanSystem, payload, &out); err != nil {
		return nil, fmt.Errorf("llm planner replan: %w", err)
	}
	if len(out.Ops) == 0 {
		a.log.Debugf("planner/llm: replan for %s (%s) proposes no change", plan.ID, req.Trigger)
		return nil, nil
	}

	patch := &PlanPatch{Trigger: req.Trigger, Reason: out.Reason}
	for i, op := range out.Ops {
		po := PatchOp{Reason: op.Reason}
		switch strings.ToLower(op.Op) {
		case "add_node":
			po.Type = PatchAddNode
		case "update_node":
			po.Type = PatchUpdateNode
		case "remove_node":
			po.Type = PatchRemoveNode
			po.NodeID = op.NodeID
		case "add_edge":
			po.Type = PatchAddEdge
		case "remove_edge":
			po.Type = PatchRemoveEdge
		case "set_goal":
			po.Type = PatchSetGoal
			po.Goal = op.Goal
		default:
			return nil, fmt.Errorf("llm planner replan: unknown op %q at index %d", op.Op, i)
		}
		if op.Node != nil {
			n := nodeFromLLM(*op.Node, i)
			po.Node = &n
		}
		if op.Edge != nil {
			po.Edge = &Edge{From: op.Edge.From, To: op.Edge.To, Kind: edgeKind(op.Edge.Kind), Reason: op.Edge.Reason}
		}
		patch.Ops = append(patch.Ops, po)
	}
	a.log.Debugf("planner/llm: replan for %s (%s) proposes %d op(s)", plan.ID, req.Trigger, len(patch.Ops))
	return patch, nil
}

// ---------------------------------------------------------------------------
// Shared plumbing
// ---------------------------------------------------------------------------

// completeJSON sends payload under the stage system prompt and decodes the
// JSON reply into out, feeding parse errors back to the model for repair up
// to MaxRepairAttempts times.
func (a *LLMPlannerAgent) completeJSON(ctx context.Context, system string, payload any, out any) error {
	if a.client == nil {
		return fmt.Errorf("no llm client configured")
	}
	body, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return fmt.Errorf("marshaling payload: %w", err)
	}
	messages := []llm.Message{llm.UserMessage(llm.Text(string(body)))}

	attempts := a.MaxRepairAttempts + 1
	for i := 0; i < attempts; i++ {
		resp, err := a.client.Complete(ctx, llm.Request{
			System:   system,
			Messages: messages,
			JSONOnly: true,
		})
		if err != nil {
			return err
		}
		if resp.StopReason == llm.StopRefusal {
			return fmt.Errorf("model refused the planning request")
		}
		parseErr := llm.UnmarshalOutput(resp.Text(), out)
		if parseErr == nil {
			return nil
		}
		if i == attempts-1 {
			return fmt.Errorf("unparseable model output after %d attempt(s): %w", attempts, parseErr)
		}
		a.log.Warnf("planner/llm: repairing malformed output (attempt %d): %v", i+1, parseErr)
		messages = append(messages,
			llm.AssistantMessage(llm.Text(resp.Text())),
			llm.UserMessage(llm.Text(fmt.Sprintf(
				"Your previous reply could not be parsed: %v\nRespond again with only the corrected JSON object.", parseErr))),
		)
	}
	return nil // unreachable
}

func catalogPayload(pc PlanningContext) map[string]any {
	agents := make([]map[string]any, 0, len(pc.Agents))
	for _, ag := range pc.Agents {
		agents = append(agents, map[string]any{
			"id": ag.ID, "name": ag.Name, "description": ag.Description,
			"skills": ag.Skills, "max_risk": ag.MaxRisk.String(),
			"cost_per_task_usd": ag.CostPerTaskUSD, "available": ag.Available,
		})
	}
	tools := make([]map[string]any, 0, len(pc.Tools))
	for _, t := range pc.Tools {
		tools = append(tools, map[string]any{
			"name": t.Name, "description": t.Description,
			"capabilities": t.Capabilities, "risk": t.Risk.String(),
			"cost_per_call_usd": t.CostPerCallUSD, "side_effects": t.SideEffects, "available": t.Available,
		})
	}
	policies := make([]string, 0, len(pc.Policies))
	for _, p := range pc.Policies {
		policies = append(policies, fmt.Sprintf("%s: %s (%s)", p.Effect, p.Name, p.Description))
	}
	return map[string]any{"agents": agents, "tools": tools, "policies": policies}
}

func nodesToLLM(nodes []Node, state TaskState) []llmNode {
	out := make([]llmNode, 0, len(nodes))
	for _, n := range nodes {
		instruction, _ := n.Params["instruction"].(string)
		ln := llmNode{
			ID: n.ID, Name: n.Name, Description: n.Description,
			Capability: n.Capability, Instruction: instruction,
			Inputs: n.Inputs, Outputs: n.Outputs,
			Risk:               n.Risk.String(),
			ValidationCriteria: n.ValidationCriteria,
			AssignedTool:       n.AssignedTool,
			AssignedAgent:      n.AssignedAgent,
		}
		out = append(out, ln)
	}
	// Node statuses ride along so the model knows what already ran.
	for i := range out {
		if st, ok := state.NodeStatuses[out[i].ID]; ok {
			out[i].Description = fmt.Sprintf("[status: %s] %s", st, out[i].Description)
		}
	}
	return out
}

func edgesToLLM(edges []Edge) []llmEdge {
	out := make([]llmEdge, 0, len(edges))
	for _, e := range edges {
		out = append(out, llmEdge{From: e.From, To: e.To, Kind: string(e.Kind), Reason: e.Reason})
	}
	return out
}

func nodeFromLLM(n llmNode, idx int) Node {
	id := strings.TrimSpace(n.ID)
	if id == "" {
		id = fmt.Sprintf("n%d", idx+1)
	}
	params := map[string]any{}
	if n.Instruction != "" {
		params["instruction"] = n.Instruction
	}
	return Node{
		ID:                 id,
		Name:               n.Name,
		Description:        n.Description,
		Capability:         strings.ToLower(strings.TrimSpace(n.Capability)),
		Params:             params,
		Inputs:             n.Inputs,
		Outputs:            n.Outputs,
		Risk:               riskFromString(n.Risk),
		ValidationCriteria: n.ValidationCriteria,
		AssignedTool:       n.AssignedTool,
		AssignedAgent:      n.AssignedAgent,
		Status:             NodeStatusPending,
	}
}

func riskFromString(s string) RiskLevel {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "critical":
		return RiskCritical
	case "high":
		return RiskHigh
	case "medium":
		return RiskMedium
	default:
		return RiskLow
	}
}

func edgeKind(s string) EdgeKind {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "data":
		return EdgeData
	case "control":
		return EdgeControl
	default:
		return EdgeSequence
	}
}
