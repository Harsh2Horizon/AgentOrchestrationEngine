package runtime

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/memory"
	"agentorchestra/internal/planner"
	"agentorchestra/internal/tools"
)

// AgentExecutor runs one plan node the way a coding agent (Claude Code,
// Codex) runs a task: an LLM is briefed with the node's instruction, given
// the registry's tools (read/write/edit files, grep, run commands, ...) and
// looped until it reports the work done. Memory is recalled into the brief
// before the run and the outcome is remembered after it.
type AgentExecutor struct {
	LLM      llm.Client
	Tools    *tools.Registry
	Memory   *memory.Manager // optional
	Log      *ExecutionLog   // optional
	TaskID   string          // scopes memories; optional
	MaxIters int             // model round-trips per node; default 30

	// ExtraContext, when set, is called as each node starts and its return
	// value is appended to the node brief. It is the live-steering hook: an
	// interactive session injects user instructions that arrived after the
	// plan was made, so nodes dispatched later see them without a replan.
	ExtraContext func(ctx context.Context, node planner.ExecutableNode) string
}

var _ Executor = (*AgentExecutor)(nil)

const executorSystem = `You are an autonomous software engineering agent executing one node of a larger task plan. Work like a careful engineer:
- Explore before you change: read the relevant files before editing them.
- Make the change, then verify it (build, run tests, run the code) with run_command before declaring success.
- If something fails, diagnose from the output and fix it; do not report success with failing checks.
- Stay within the scope of this node's instruction; other nodes handle the rest of the plan.
When the node's work is complete and verified, reply with a short report of what you did and how you verified it. If the work cannot be completed, say so plainly and explain the blocker — do not pretend.`

func (x *AgentExecutor) Execute(ctx context.Context, node planner.ExecutableNode, inputs []planner.ArtifactRef) (NodeResult, error) {
	if x.LLM == nil {
		return NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed}, fmt.Errorf("runtime: executor has no llm client")
	}
	maxIters := x.MaxIters
	if maxIters <= 0 {
		maxIters = 30
	}

	prompt, err := x.buildPrompt(ctx, node, inputs)
	if err != nil {
		return NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed}, err
	}

	var agentTools []llm.AgentTool
	if x.Tools != nil {
		agentTools = x.Tools.AgentTools()
	}

	agent := &llm.Agent{
		Client:        x.LLM,
		System:        executorSystem,
		Tools:         agentTools,
		MaxIterations: maxIters,
		Hooks:         x.hooks(node.ID),
	}

	res, err := agent.Run(ctx, prompt)
	usage := llm.Usage{}
	if res != nil {
		usage = res.Usage
	}
	if err != nil {
		return NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed, Message: errString(err), Usage: usage},
			fmt.Errorf("runtime: node %s agent run: %w", node.ID, err)
	}
	if res.StopReason == llm.StopRefusal {
		return NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed, Message: "model refused the task", Usage: usage},
			fmt.Errorf("runtime: node %s: model refused", node.ID)
	}

	x.remember(ctx, node, res.Text)

	return NodeResult{
		NodeID:    node.ID,
		Status:    planner.NodeStatusSucceeded,
		Message:   res.Text,
		Artifacts: artifactsFor(node, res.Text),
		Usage:     usage,
	}, nil
}

func (x *AgentExecutor) buildPrompt(ctx context.Context, node planner.ExecutableNode, inputs []planner.ArtifactRef) (string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "# Node %s: %s\n\n", node.ID, node.Name)

	instruction, _ := node.Params["instruction"].(string)
	if instruction == "" {
		instruction = node.Name
	}
	b.WriteString("## Instruction\n" + instruction + "\n")

	if len(node.ValidationCriteria) > 0 {
		b.WriteString("\n## Definition of done\n")
		for _, c := range node.ValidationCriteria {
			b.WriteString("- " + c + "\n")
		}
	}
	if len(inputs) > 0 {
		b.WriteString("\n## Inputs from earlier nodes\n")
		for _, art := range inputs {
			fmt.Fprintf(&b, "- %s (%s, produced by %s)", art.Name, art.Type, art.ProducedBy)
			if art.URI != "" {
				fmt.Fprintf(&b, " at %s", art.URI)
			}
			b.WriteString("\n")
		}
	}
	if len(node.Outputs) > 0 {
		b.WriteString("\n## Expected outputs\n")
		for _, out := range node.Outputs {
			b.WriteString("- " + out + "\n")
		}
	}

	if x.Memory != nil {
		recalled, err := x.Memory.Recall(ctx, instruction, 5, memory.Filter{Scope: memory.Scope{TaskID: x.TaskID}})
		if err == nil {
			if section := memory.PromptSection(relevantOnly(recalled)); section != "" {
				b.WriteString("\n## " + section)
			}
		}
	}

	if x.ExtraContext != nil {
		if extra := strings.TrimSpace(x.ExtraContext(ctx, node)); extra != "" {
			b.WriteString("\n## Additional instructions from the user (arrived mid-run)\n" + extra + "\n")
		}
	}
	return b.String(), nil
}

// relevantOnly drops weak matches so stale memories don't pollute the brief.
func relevantOnly(in []memory.Scored) []memory.Scored {
	var out []memory.Scored
	for _, m := range in {
		if m.Score >= 0.2 {
			out = append(out, m)
		}
	}
	return out
}

func (x *AgentExecutor) remember(ctx context.Context, node planner.ExecutableNode, outcome string) {
	if x.Memory == nil || strings.TrimSpace(outcome) == "" {
		return
	}
	observation := fmt.Sprintf("Node %q (%s) completed. Agent report:\n%s", node.Name, node.ID, outcome)
	// Memory failures must never fail the node; recall quality just degrades.
	if _, err := x.Memory.Remember(ctx, observation, memory.TypeEpisodic, memory.Scope{TaskID: x.TaskID}); err != nil && x.Log != nil {
		x.Log.logger.Warnf("runtime: node %s: remember failed: %v", node.ID, err)
	}
}

func (x *AgentExecutor) hooks(nodeID string) llm.Hooks {
	if x.Log == nil {
		return llm.Hooks{}
	}
	return llm.Hooks{
		OnToolCall: func(name string, input json.RawMessage) {},
		OnToolDone: func(name, result string, err error, took time.Duration) {
			rec := ToolCallRecord{Name: name, Result: result, At: time.Now().Add(-took), Duration: took}
			if err != nil {
				rec.Result = errString(err)
				rec.IsError = true
			}
			x.Log.ToolCall(nodeID, rec)
		},
	}
}

func artifactsFor(node planner.ExecutableNode, output string) []planner.ArtifactRef {
	outs := node.Outputs
	if len(outs) == 0 {
		return []planner.ArtifactRef{{
			ID: node.ID + "/report", Name: node.Name + " report", Type: "text", ProducedBy: node.ID,
		}}
	}
	arts := make([]planner.ArtifactRef, 0, len(outs))
	for _, name := range outs {
		arts = append(arts, planner.ArtifactRef{
			ID: node.ID + "/" + name, Name: name, Type: "artifact", ProducedBy: node.ID,
		})
	}
	return arts
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
