// Package tools hosts the tool catalog the orchestrator projects into
// planner.PlanningContext. The planner only consumes capability tags, risk
// and cost; the full schema exists for the runtime, which needs the I/O
// contract when it actually invokes a tool.
package tools

import "sort"

// Schema describes a tool's invocation contract.
type Schema struct {
	Name         string
	Description  string
	Capabilities []string // capability tags the planner matches nodes against
	Parameters   map[string]ParamSpec
	Returns      string
}

type ParamSpec struct {
	Type        string // "string", "number", "boolean", "object", "array"
	Description string
	Required    bool
}

// JSONSchema projects the parameter specs into a standard JSON-schema object
// ({"type":"object","properties":{...},"required":[...]}), the shape LLM tool
// definitions expect.
func (s Schema) JSONSchema() map[string]any {
	props := make(map[string]any, len(s.Parameters))
	var required []string
	for name, p := range s.Parameters {
		props[name] = map[string]any{
			"type":        p.Type,
			"description": p.Description,
		}
		if p.Required {
			required = append(required, name)
		}
	}
	sort.Strings(required)
	schema := map[string]any{
		"type":       "object",
		"properties": props,
	}
	if len(required) > 0 {
		schema["required"] = required
	}
	return schema
}
