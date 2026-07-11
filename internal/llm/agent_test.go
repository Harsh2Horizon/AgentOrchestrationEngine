package llm_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"agentorchestra/internal/llm"
)

// fakeClient replays a scripted sequence of responses.
type fakeClient struct {
	responses []*llm.Response
	requests  []llm.Request
}

func (f *fakeClient) Complete(_ context.Context, req llm.Request) (*llm.Response, error) {
	f.requests = append(f.requests, req)
	if len(f.responses) == 0 {
		return nil, errors.New("fake client: no scripted responses left")
	}
	resp := f.responses[0]
	f.responses = f.responses[1:]
	return resp, nil
}

func (f *fakeClient) Model() string          { return "fake-model" }
func (f *fakeClient) Provider() llm.Provider { return "fake" }

func TestAgentRunsToolLoop(t *testing.T) {
	client := &fakeClient{responses: []*llm.Response{
		{
			Content: []llm.Content{
				llm.Text("let me check"),
				llm.ToolUse("t1", "echo", json.RawMessage(`{"say":"hi"}`)),
			},
			StopReason: llm.StopToolUse,
			Usage:      llm.Usage{InputTokens: 10, OutputTokens: 5},
		},
		{
			Content:    []llm.Content{llm.Text("done: hi")},
			StopReason: llm.StopEndTurn,
			Usage:      llm.Usage{InputTokens: 20, OutputTokens: 7},
		},
	}}

	var gotInput string
	agent := &llm.Agent{
		Client: client,
		Tools: []llm.AgentTool{{
			Def: llm.ToolDef{Name: "echo", InputSchema: map[string]any{"type": "object"}},
			Run: func(_ context.Context, input json.RawMessage) (string, error) {
				gotInput = string(input)
				return "hi", nil
			},
		}},
	}

	res, err := agent.Run(context.Background(), "say hi")
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if res.Text != "done: hi" {
		t.Errorf("Text = %q, want %q", res.Text, "done: hi")
	}
	if res.Iterations != 2 || res.ToolCalls != 1 {
		t.Errorf("Iterations/ToolCalls = %d/%d, want 2/1", res.Iterations, res.ToolCalls)
	}
	if gotInput != `{"say":"hi"}` {
		t.Errorf("tool input = %q", gotInput)
	}
	if got := res.Usage; got.InputTokens != 30 || got.OutputTokens != 12 {
		t.Errorf("Usage = %+v, want 30/12", got)
	}

	// The second request must carry the tool result back.
	second := client.requests[1]
	last := second.Messages[len(second.Messages)-1]
	if last.Role != llm.RoleUser || len(last.Content) != 1 || last.Content[0].Kind != llm.ContentToolResult {
		t.Fatalf("second request does not end with a tool_result: %+v", last)
	}
	if last.Content[0].ToolResult != "hi" || last.Content[0].IsError {
		t.Errorf("tool result = %+v, want hi/ok", last.Content[0])
	}
}

func TestAgentReportsToolErrorsToModel(t *testing.T) {
	client := &fakeClient{responses: []*llm.Response{
		{
			Content:    []llm.Content{llm.ToolUse("t1", "boom", json.RawMessage(`{}`))},
			StopReason: llm.StopToolUse,
		},
		{
			Content:    []llm.Content{llm.Text("recovered")},
			StopReason: llm.StopEndTurn,
		},
	}}
	agent := &llm.Agent{
		Client: client,
		Tools: []llm.AgentTool{{
			Def: llm.ToolDef{Name: "boom"},
			Run: func(context.Context, json.RawMessage) (string, error) {
				return "", fmt.Errorf("kaput")
			},
		}},
	}

	res, err := agent.Run(context.Background(), "go")
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if res.Text != "recovered" {
		t.Errorf("Text = %q", res.Text)
	}
	result := client.requests[1].Messages[len(client.requests[1].Messages)-1].Content[0]
	if !result.IsError {
		t.Error("tool error was not marked is_error")
	}
}

func TestAgentStopsAtMaxIterations(t *testing.T) {
	loop := &llm.Response{
		Content:    []llm.Content{llm.ToolUse("t", "echo", json.RawMessage(`{}`))},
		StopReason: llm.StopToolUse,
	}
	client := &fakeClient{responses: []*llm.Response{loop, loop, loop}}
	agent := &llm.Agent{
		Client:        client,
		MaxIterations: 2,
		Tools: []llm.AgentTool{{
			Def: llm.ToolDef{Name: "echo"},
			Run: func(context.Context, json.RawMessage) (string, error) { return "x", nil },
		}},
	}
	_, err := agent.Run(context.Background(), "loop forever")
	if !errors.Is(err, llm.ErrMaxIterations) {
		t.Fatalf("err = %v, want ErrMaxIterations", err)
	}
}

func TestExtractJSONToleratesFencesAndProse(t *testing.T) {
	cases := []string{
		`{"a":1}`,
		"Here you go:\n```json\n{\"a\":1}\n```\nanything else",
		"prefix text {\"a\":1} suffix",
	}
	for _, c := range cases {
		var out struct {
			A int `json:"a"`
		}
		if err := llm.UnmarshalOutput(c, &out); err != nil {
			t.Errorf("UnmarshalOutput(%q): %v", c, err)
		} else if out.A != 1 {
			t.Errorf("UnmarshalOutput(%q) = %+v", c, out)
		}
	}
	if _, err := llm.ExtractJSON("no json here"); err == nil {
		t.Error("expected an error for JSON-free text")
	}
}
