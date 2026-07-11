// Package llm is the provider-agnostic model layer of the orchestrator. It
// defines one vocabulary (messages, content blocks, tool definitions) that
// every backend maps onto its own wire format, so the planner, the runtime
// executor and the memory manager never mention a concrete vendor.
//
// Two backends ship here:
//
//   - AnthropicClient (anthropic.go), built on the official Go SDK
//   - OpenAICompatClient (openai.go), a net/http client for the OpenAI
//     chat-completions format, which also covers Groq, Together, Ollama and
//     any other OpenAI-compatible endpoint via BaseURL
//
// Agent (agent.go) sits on top of any Client and runs the tool-use loop.
package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
)

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

type ContentKind string

const (
	ContentText       ContentKind = "text"
	ContentToolUse    ContentKind = "tool_use"
	ContentToolResult ContentKind = "tool_result"
)

// Content is one block inside a message. Which fields are set depends on
// Kind: Text for text blocks; ToolID/ToolName/ToolInput for tool_use blocks
// (assistant); ToolID/ToolResult/IsError for tool_result blocks (user).
type Content struct {
	Kind ContentKind

	Text string

	ToolID    string
	ToolName  string
	ToolInput json.RawMessage

	ToolResult string
	IsError    bool
}

func Text(s string) Content { return Content{Kind: ContentText, Text: s} }

func ToolUse(id, name string, input json.RawMessage) Content {
	return Content{Kind: ContentToolUse, ToolID: id, ToolName: name, ToolInput: input}
}

func ToolResult(toolID, result string, isError bool) Content {
	return Content{Kind: ContentToolResult, ToolID: toolID, ToolResult: result, IsError: isError}
}

type Message struct {
	Role    Role
	Content []Content
}

func UserMessage(blocks ...Content) Message { return Message{Role: RoleUser, Content: blocks} }
func AssistantMessage(blocks ...Content) Message {
	return Message{Role: RoleAssistant, Content: blocks}
}

// ---------------------------------------------------------------------------
// Requests and responses
// ---------------------------------------------------------------------------

// ToolDef describes a callable tool in JSON-schema terms. InputSchema is a
// full JSON schema object: {"type":"object","properties":{...},"required":[...]}.
type ToolDef struct {
	Name        string
	Description string
	InputSchema map[string]any
}

type Request struct {
	Model     string // override; empty = client default
	System    string
	Messages  []Message
	Tools     []ToolDef
	MaxTokens int // 0 = client default

	// JSONOnly asks the model for a single JSON object as the entire reply.
	// Backends use native response-format controls where the API offers them
	// and prompt-level instruction otherwise.
	JSONOnly bool
}

type StopReason string

const (
	StopEndTurn   StopReason = "end_turn"
	StopToolUse   StopReason = "tool_use"
	StopMaxTokens StopReason = "max_tokens"
	StopRefusal   StopReason = "refusal"
	StopOther     StopReason = "other"
)

type Usage struct {
	InputTokens  int64
	OutputTokens int64
}

func (u *Usage) Add(o Usage) {
	u.InputTokens += o.InputTokens
	u.OutputTokens += o.OutputTokens
}

type Response struct {
	Content    []Content
	StopReason StopReason
	Model      string
	Usage      Usage
}

// Text returns the concatenated text blocks of the response.
func (r *Response) Text() string {
	out := ""
	for _, c := range r.Content {
		if c.Kind == ContentText {
			out += c.Text
		}
	}
	return out
}

// ToolUses returns the tool_use blocks of the response, in order.
func (r *Response) ToolUses() []Content {
	var out []Content
	for _, c := range r.Content {
		if c.Kind == ContentToolUse {
			out = append(out, c)
		}
	}
	return out
}

// Client is one chat-completion backend. Implementations must be safe for
// concurrent use.
type Client interface {
	Complete(ctx context.Context, req Request) (*Response, error)
	Model() string
	Provider() Provider
}

// ---------------------------------------------------------------------------
// Providers and construction
// ---------------------------------------------------------------------------

type Provider string

const (
	ProviderAnthropic Provider = "anthropic"
	ProviderOpenAI    Provider = "openai"
	ProviderGroq      Provider = "groq"
)

type Config struct {
	Provider   Provider
	Model      string // empty = provider default
	APIKey     string // empty = resolved from the provider's env var
	BaseURL    string // empty = provider default; set for self-hosted OpenAI-compatible servers
	MaxTokens  int    // default per-request output cap; 0 = 8192
	HTTPClient *http.Client
}

const defaultMaxTokens = 8192

// New builds a Client for the configured provider.
func New(cfg Config) (Client, error) {
	switch cfg.Provider {
	case ProviderAnthropic, "":
		return NewAnthropicClient(cfg), nil
	case ProviderOpenAI, ProviderGroq:
		return NewOpenAICompatClient(cfg), nil
	default:
		// Unknown names are treated as OpenAI-compatible endpoints as long as
		// a BaseURL says where to send them.
		if cfg.BaseURL == "" {
			return nil, fmt.Errorf("llm: unknown provider %q and no BaseURL to fall back to", cfg.Provider)
		}
		return NewOpenAICompatClient(cfg), nil
	}
}

// NewFromEnv picks a provider from the environment: ANTHROPIC_API_KEY wins,
// then OPENAI_API_KEY, then GROQ_API_KEY.
func NewFromEnv() (Client, error) {
	switch {
	case os.Getenv("ANTHROPIC_API_KEY") != "":
		return New(Config{Provider: ProviderAnthropic})
	case os.Getenv("OPENAI_API_KEY") != "":
		return New(Config{Provider: ProviderOpenAI})
	case os.Getenv("GROQ_API_KEY") != "":
		return New(Config{Provider: ProviderGroq})
	default:
		return nil, fmt.Errorf("llm: no API key found; set ANTHROPIC_API_KEY, OPENAI_API_KEY or GROQ_API_KEY")
	}
}
