package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/planner"
)

// Handler executes one tool call. Input is the decoded JSON arguments; the
// returned string is handed back to the caller (for LLM-driven execution it
// becomes the tool_result content). Errors are reported, not fatal.
type Handler func(ctx context.Context, input map[string]any) (string, error)

// Registration couples a tool schema with the planning-relevant metadata and
// the runtime implementation.
type Registration struct {
	Schema         Schema
	Risk           planner.RiskLevel
	CostPerCallUSD float64
	SideEffects    bool
	Available      bool
	Handler        Handler // nil for catalog-only tools the runtime executes elsewhere
}

// Registry is an in-memory tool catalog. Register tools at startup (or when
// an MCP server connects), project Capabilities() into the PlanningContext,
// and flip availability as tools come and go — pairing that flip with a
// resource.tool_unavailable event lets the planner reassign work.
type Registry struct {
	mu     sync.RWMutex
	order  []string
	byName map[string]Registration
}

func NewRegistry() *Registry {
	return &Registry{byName: make(map[string]Registration)}
}

func (r *Registry) Register(reg Registration) error {
	if reg.Schema.Name == "" {
		return fmt.Errorf("tools: registration requires a name")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.byName[reg.Schema.Name]; !exists {
		r.order = append(r.order, reg.Schema.Name)
	}
	r.byName[reg.Schema.Name] = reg
	return nil
}

func (r *Registry) Get(name string) (Registration, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	reg, ok := r.byName[name]
	return reg, ok
}

// SetAvailable flips a tool's availability; returns false if unknown.
func (r *Registry) SetAvailable(name string, available bool) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	reg, ok := r.byName[name]
	if !ok {
		return false
	}
	reg.Available = available
	r.byName[name] = reg
	return true
}

// Execute runs the named tool's handler. Unknown, unavailable and
// handler-less tools return errors rather than panicking so an LLM caller
// can see what went wrong and adjust.
func (r *Registry) Execute(ctx context.Context, name string, input map[string]any) (string, error) {
	r.mu.RLock()
	reg, ok := r.byName[name]
	r.mu.RUnlock()
	if !ok {
		return "", fmt.Errorf("tools: unknown tool %q", name)
	}
	if !reg.Available {
		return "", fmt.Errorf("tools: tool %q is currently unavailable", name)
	}
	if reg.Handler == nil {
		return "", fmt.Errorf("tools: tool %q has no handler registered", name)
	}
	return reg.Handler(ctx, input)
}

// AgentTools projects the executable catalog into llm.AgentTool bindings so
// an llm.Agent can call the registry directly. Only available tools with
// handlers are included; pass names to restrict the set (empty = all).
func (r *Registry) AgentTools(names ...string) []llm.AgentTool {
	want := make(map[string]bool, len(names))
	for _, n := range names {
		want[n] = true
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]llm.AgentTool, 0, len(r.order))
	for _, name := range r.order {
		reg := r.byName[name]
		if reg.Handler == nil || !reg.Available {
			continue
		}
		if len(want) > 0 && !want[name] {
			continue
		}
		name := name
		out = append(out, llm.AgentTool{
			Def: llm.ToolDef{
				Name:        reg.Schema.Name,
				Description: reg.Schema.Description,
				InputSchema: reg.Schema.JSONSchema(),
			},
			Run: func(ctx context.Context, raw json.RawMessage) (string, error) {
				input := map[string]any{}
				if len(raw) > 0 {
					if err := json.Unmarshal(raw, &input); err != nil {
						return "", fmt.Errorf("tools: invalid arguments for %q: %w", name, err)
					}
				}
				return r.Execute(ctx, name, input)
			},
		})
	}
	return out
}

// Capabilities projects the catalog into the shape the planner consumes.
func (r *Registry) Capabilities() []planner.ToolCapability {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]planner.ToolCapability, 0, len(r.order))
	for _, name := range r.order {
		reg := r.byName[name]
		out = append(out, planner.ToolCapability{
			Name:           reg.Schema.Name,
			Description:    reg.Schema.Description,
			Capabilities:   append([]string(nil), reg.Schema.Capabilities...),
			Risk:           reg.Risk,
			CostPerCallUSD: reg.CostPerCallUSD,
			SideEffects:    reg.SideEffects,
			Available:      reg.Available,
		})
	}
	return out
}
