package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"
)

// OpenAICompatClient speaks the OpenAI chat-completions wire format over
// net/http. One adapter covers OpenAI itself, Groq, and any other
// OpenAI-compatible endpoint (Together, Fireworks, Ollama, vLLM, ...) — only
// BaseURL, APIKey and Model change.
type OpenAICompatClient struct {
	httpc     *http.Client
	provider  Provider
	baseURL   string
	apiKey    string
	model     string
	maxTokens int
}

var _ Client = (*OpenAICompatClient)(nil)

func NewOpenAICompatClient(cfg Config) *OpenAICompatClient {
	c := &OpenAICompatClient{
		httpc:     cfg.HTTPClient,
		provider:  cfg.Provider,
		baseURL:   cfg.BaseURL,
		apiKey:    cfg.APIKey,
		model:     cfg.Model,
		maxTokens: cfg.MaxTokens,
	}
	if c.provider == "" {
		c.provider = ProviderOpenAI
	}
	switch c.provider {
	case ProviderGroq:
		if c.baseURL == "" {
			c.baseURL = "https://api.groq.com/openai/v1"
		}
		if c.apiKey == "" {
			c.apiKey = os.Getenv("GROQ_API_KEY")
		}
		if c.model == "" {
			c.model = "llama-3.3-70b-versatile"
		}
	default:
		if c.baseURL == "" {
			c.baseURL = "https://api.openai.com/v1"
		}
		if c.apiKey == "" {
			c.apiKey = os.Getenv("OPENAI_API_KEY")
		}
		if c.model == "" {
			c.model = "gpt-4o"
		}
	}
	if c.httpc == nil {
		c.httpc = &http.Client{Timeout: 10 * time.Minute}
	}
	if c.maxTokens <= 0 {
		c.maxTokens = defaultMaxTokens
	}
	return c
}

func (c *OpenAICompatClient) Model() string      { return c.model }
func (c *OpenAICompatClient) Provider() Provider { return c.provider }

// --- wire types -------------------------------------------------------------

type oaFunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type oaToolCall struct {
	ID       string         `json:"id"`
	Type     string         `json:"type"`
	Function oaFunctionCall `json:"function"`
}

type oaMessage struct {
	Role       string       `json:"role"`
	Content    string       `json:"content,omitempty"`
	ToolCalls  []oaToolCall `json:"tool_calls,omitempty"`
	ToolCallID string       `json:"tool_call_id,omitempty"`
}

type oaTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string         `json:"name"`
		Description string         `json:"description,omitempty"`
		Parameters  map[string]any `json:"parameters,omitempty"`
	} `json:"function"`
}

type oaRequest struct {
	Model          string         `json:"model"`
	Messages       []oaMessage    `json:"messages"`
	Tools          []oaTool       `json:"tools,omitempty"`
	MaxTokens      int            `json:"max_completion_tokens,omitempty"`
	ResponseFormat map[string]any `json:"response_format,omitempty"`
}

type oaResponse struct {
	Model   string `json:"model"`
	Choices []struct {
		Message      oaMessage `json:"message"`
		FinishReason string    `json:"finish_reason"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int64 `json:"prompt_tokens"`
		CompletionTokens int64 `json:"completion_tokens"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

func (c *OpenAICompatClient) Complete(ctx context.Context, req Request) (*Response, error) {
	model := req.Model
	if model == "" {
		model = c.model
	}
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = c.maxTokens
	}

	body := oaRequest{Model: model, MaxTokens: maxTokens, Messages: toOpenAIMessages(req.System, req.Messages)}
	if req.JSONOnly {
		body.ResponseFormat = map[string]any{"type": "json_object"}
	}
	for _, t := range req.Tools {
		var ot oaTool
		ot.Type = "function"
		ot.Function.Name = t.Name
		ot.Function.Description = t.Description
		ot.Function.Parameters = t.InputSchema
		body.Tools = append(body.Tools, ot)
	}

	payload, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("llm: marshaling request: %w", err)
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+c.apiKey)

	httpResp, err := c.httpc.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("llm: %s request: %w", c.provider, err)
	}
	defer httpResp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(httpResp.Body, 32<<20))
	if err != nil {
		return nil, fmt.Errorf("llm: reading %s response: %w", c.provider, err)
	}

	var resp oaResponse
	if err := json.Unmarshal(raw, &resp); err != nil {
		return nil, fmt.Errorf("llm: decoding %s response (status %d): %w", c.provider, httpResp.StatusCode, err)
	}
	if httpResp.StatusCode != http.StatusOK {
		msg := string(raw)
		if resp.Error != nil {
			msg = resp.Error.Message
		}
		return nil, fmt.Errorf("llm: %s returned %d: %s", c.provider, httpResp.StatusCode, msg)
	}
	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("llm: %s returned no choices", c.provider)
	}

	choice := resp.Choices[0]
	out := &Response{
		Model: resp.Model,
		Usage: Usage{InputTokens: resp.Usage.PromptTokens, OutputTokens: resp.Usage.CompletionTokens},
	}
	if choice.Message.Content != "" {
		out.Content = append(out.Content, Text(choice.Message.Content))
	}
	for _, tc := range choice.Message.ToolCalls {
		out.Content = append(out.Content, ToolUse(tc.ID, tc.Function.Name, json.RawMessage(tc.Function.Arguments)))
	}
	switch choice.FinishReason {
	case "stop":
		out.StopReason = StopEndTurn
	case "tool_calls", "function_call":
		out.StopReason = StopToolUse
	case "length":
		out.StopReason = StopMaxTokens
	case "content_filter":
		out.StopReason = StopRefusal
	default:
		out.StopReason = StopOther
	}
	return out, nil
}

// toOpenAIMessages flattens the block-structured conversation into the
// OpenAI shape: tool results become their own role:"tool" messages, and
// assistant tool_use blocks become tool_calls on the assistant message.
func toOpenAIMessages(system string, msgs []Message) []oaMessage {
	out := make([]oaMessage, 0, len(msgs)+1)
	if system != "" {
		out = append(out, oaMessage{Role: "system", Content: system})
	}
	for _, m := range msgs {
		if m.Role == RoleAssistant {
			am := oaMessage{Role: "assistant"}
			for _, c := range m.Content {
				switch c.Kind {
				case ContentText:
					am.Content += c.Text
				case ContentToolUse:
					am.ToolCalls = append(am.ToolCalls, oaToolCall{
						ID:   c.ToolID,
						Type: "function",
						Function: oaFunctionCall{
							Name:      c.ToolName,
							Arguments: string(c.ToolInput),
						},
					})
				}
			}
			out = append(out, am)
			continue
		}
		// User turn: text blocks merge into one message; each tool result is
		// its own role:"tool" message and must precede further user text.
		text := ""
		for _, c := range m.Content {
			switch c.Kind {
			case ContentToolResult:
				content := c.ToolResult
				if c.IsError {
					content = "ERROR: " + content
				}
				out = append(out, oaMessage{Role: "tool", ToolCallID: c.ToolID, Content: content})
			case ContentText:
				text += c.Text
			}
		}
		if text != "" {
			out = append(out, oaMessage{Role: "user", Content: text})
		}
	}
	return out
}
