package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"time"
)

// ToolFunc executes one tool call. It receives the model-produced input as
// raw JSON and returns the string fed back as the tool result. A returned
// error is reported to the model as an is_error tool result, not raised —
// the model gets a chance to recover.
type ToolFunc func(ctx context.Context, input json.RawMessage) (string, error)

// AgentTool couples a tool definition with its implementation.
type AgentTool struct {
	Def ToolDef
	Run ToolFunc
}

// Hooks are optional observation points on the agent loop. All fields may be
// nil. They are called synchronously; keep them fast.
type Hooks struct {
	OnText     func(text string)
	OnToolCall func(name string, input json.RawMessage)
	OnToolDone func(name string, result string, err error, took time.Duration)
}

// Agent is a provider-independent agentic loop: prompt in, tool calls
// executed until the model stops asking for them, final text out. The same
// Agent runs unchanged on Anthropic, OpenAI, Groq or any Client.
type Agent struct {
	Client        Client
	System        string
	Tools         []AgentTool
	MaxIterations int // model round-trips before giving up; default 25
	MaxTokens     int // per-request output cap; 0 = client default
	JSONOnly      bool
	Hooks         Hooks
}

// Result is what an Agent run produced.
type Result struct {
	Text       string // final assistant text
	StopReason StopReason
	Iterations int // model round-trips consumed
	ToolCalls  int // tool executions performed
	Usage      Usage
	Messages   []Message // full transcript, reusable as a follow-up seed
}

// ErrMaxIterations is returned (wrapped) when the loop hits MaxIterations
// while the model still wants tools.
var ErrMaxIterations = fmt.Errorf("llm: agent hit max iterations with tools still pending")

// Run drives the loop for one user prompt.
func (a *Agent) Run(ctx context.Context, prompt string) (*Result, error) {
	return a.Resume(ctx, []Message{UserMessage(Text(prompt))})
}

// Resume drives the loop over an existing transcript, which must end with a
// user message. It lets callers carry a conversation across Run calls.
func (a *Agent) Resume(ctx context.Context, messages []Message) (*Result, error) {
	if a.Client == nil {
		return nil, fmt.Errorf("llm: agent has no client")
	}
	maxIters := a.MaxIterations
	if maxIters <= 0 {
		maxIters = 25
	}

	defs := make([]ToolDef, 0, len(a.Tools))
	byName := make(map[string]ToolFunc, len(a.Tools))
	for _, t := range a.Tools {
		defs = append(defs, t.Def)
		byName[t.Def.Name] = t.Run
	}

	res := &Result{Messages: messages}
	for i := 0; i < maxIters; i++ {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		resp, err := a.Client.Complete(ctx, Request{
			System:    a.System,
			Messages:  res.Messages,
			Tools:     defs,
			MaxTokens: a.MaxTokens,
			JSONOnly:  a.JSONOnly && len(defs) == 0,
		})
		if err != nil {
			return res, err
		}
		res.Iterations++
		res.Usage.Add(resp.Usage)
		res.Messages = append(res.Messages, Message{Role: RoleAssistant, Content: resp.Content})

		if text := resp.Text(); text != "" && a.Hooks.OnText != nil {
			a.Hooks.OnText(text)
		}

		uses := resp.ToolUses()
		if resp.StopReason != StopToolUse || len(uses) == 0 {
			res.Text = resp.Text()
			res.StopReason = resp.StopReason
			return res, nil
		}

		results := make([]Content, 0, len(uses))
		for _, use := range uses {
			results = append(results, a.execute(ctx, byName, use))
			res.ToolCalls++
		}
		res.Messages = append(res.Messages, UserMessage(results...))
	}
	res.StopReason = StopOther
	return res, fmt.Errorf("%w (%d)", ErrMaxIterations, maxIters)
}

func (a *Agent) execute(ctx context.Context, byName map[string]ToolFunc, use Content) Content {
	if a.Hooks.OnToolCall != nil {
		a.Hooks.OnToolCall(use.ToolName, use.ToolInput)
	}
	run, ok := byName[use.ToolName]
	if !ok {
		msg := fmt.Sprintf("unknown tool %q", use.ToolName)
		if a.Hooks.OnToolDone != nil {
			a.Hooks.OnToolDone(use.ToolName, msg, fmt.Errorf("%s", msg), 0)
		}
		return ToolResult(use.ToolID, msg, true)
	}
	start := time.Now()
	out, err := run(ctx, use.ToolInput)
	took := time.Since(start)
	if a.Hooks.OnToolDone != nil {
		a.Hooks.OnToolDone(use.ToolName, out, err, took)
	}
	if err != nil {
		return ToolResult(use.ToolID, fmt.Sprintf("error: %v", err), true)
	}
	return ToolResult(use.ToolID, out, false)
}
