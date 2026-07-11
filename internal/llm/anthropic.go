package llm

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
)

const defaultAnthropicModel = "claude-opus-4-8"

// AnthropicClient adapts the official Anthropic Go SDK to the Client
// interface.
type AnthropicClient struct {
	client    anthropic.Client
	model     string
	maxTokens int
}

var _ Client = (*AnthropicClient)(nil)

func NewAnthropicClient(cfg Config) *AnthropicClient {
	var opts []option.RequestOption
	if cfg.APIKey != "" {
		opts = append(opts, option.WithAPIKey(cfg.APIKey))
	}
	if cfg.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(cfg.BaseURL))
	}
	if cfg.HTTPClient != nil {
		opts = append(opts, option.WithHTTPClient(cfg.HTTPClient))
	}
	model := cfg.Model
	if model == "" {
		model = defaultAnthropicModel
	}
	maxTokens := cfg.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultMaxTokens
	}
	return &AnthropicClient{client: anthropic.NewClient(opts...), model: model, maxTokens: maxTokens}
}

func (c *AnthropicClient) Model() string      { return c.model }
func (c *AnthropicClient) Provider() Provider { return ProviderAnthropic }

func (c *AnthropicClient) Complete(ctx context.Context, req Request) (*Response, error) {
	model := req.Model
	if model == "" {
		model = c.model
	}
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = c.maxTokens
	}

	params := anthropic.MessageNewParams{
		Model:     anthropic.Model(model),
		MaxTokens: int64(maxTokens),
		Messages:  toAnthropicMessages(req.Messages),
	}
	system := req.System
	if req.JSONOnly {
		// The Messages API has structured outputs, but a prompt-level
		// instruction keeps this adapter free of schema-compilation caveats
		// and behaves identically across backends.
		if system != "" {
			system += "\n\n"
		}
		system += "Respond with a single valid JSON object and nothing else: no prose, no markdown fences."
	}
	if system != "" {
		params.System = []anthropic.TextBlockParam{{Text: system}}
	}
	if len(req.Tools) > 0 {
		tools := make([]anthropic.ToolUnionParam, 0, len(req.Tools))
		for _, t := range req.Tools {
			tools = append(tools, anthropic.ToolUnionParam{OfTool: &anthropic.ToolParam{
				Name:        t.Name,
				Description: anthropic.String(t.Description),
				InputSchema: toAnthropicSchema(t.InputSchema),
			}})
		}
		params.Tools = tools
	}

	resp, err := c.client.Messages.New(ctx, params)
	if err != nil {
		return nil, fmt.Errorf("llm: anthropic request: %w", err)
	}

	out := &Response{
		Model: string(resp.Model),
		Usage: Usage{InputTokens: resp.Usage.InputTokens, OutputTokens: resp.Usage.OutputTokens},
	}
	for _, block := range resp.Content {
		switch v := block.AsAny().(type) {
		case anthropic.TextBlock:
			out.Content = append(out.Content, Text(v.Text))
		case anthropic.ToolUseBlock:
			out.Content = append(out.Content, ToolUse(v.ID, v.Name, json.RawMessage(v.JSON.Input.Raw())))
		}
	}
	switch resp.StopReason {
	case anthropic.StopReasonEndTurn:
		out.StopReason = StopEndTurn
	case anthropic.StopReasonToolUse:
		out.StopReason = StopToolUse
	case anthropic.StopReasonMaxTokens:
		out.StopReason = StopMaxTokens
	case anthropic.StopReasonRefusal:
		out.StopReason = StopRefusal
	default:
		out.StopReason = StopOther
	}
	return out, nil
}

func toAnthropicMessages(msgs []Message) []anthropic.MessageParam {
	out := make([]anthropic.MessageParam, 0, len(msgs))
	for _, m := range msgs {
		blocks := make([]anthropic.ContentBlockParamUnion, 0, len(m.Content))
		for _, c := range m.Content {
			switch c.Kind {
			case ContentText:
				blocks = append(blocks, anthropic.NewTextBlock(c.Text))
			case ContentToolUse:
				blocks = append(blocks, anthropic.NewToolUseBlock(c.ToolID, c.ToolInput, c.ToolName))
			case ContentToolResult:
				blocks = append(blocks, anthropic.NewToolResultBlock(c.ToolID, c.ToolResult, c.IsError))
			}
		}
		if m.Role == RoleAssistant {
			out = append(out, anthropic.NewAssistantMessage(blocks...))
		} else {
			out = append(out, anthropic.NewUserMessage(blocks...))
		}
	}
	return out
}

func toAnthropicSchema(schema map[string]any) anthropic.ToolInputSchemaParam {
	p := anthropic.ToolInputSchemaParam{}
	if props, ok := schema["properties"]; ok {
		p.Properties = props
	}
	if req, ok := schema["required"].([]string); ok {
		p.Required = req
	} else if reqAny, ok := schema["required"].([]any); ok {
		for _, r := range reqAny {
			if s, ok := r.(string); ok {
				p.Required = append(p.Required, s)
			}
		}
	}
	return p
}
