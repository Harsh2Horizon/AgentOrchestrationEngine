package llm

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ExtractJSON pulls the first well-formed JSON value (object or array) out of
// model output, tolerating markdown fences and surrounding prose. Use it when
// parsing structured replies: models occasionally wrap JSON despite
// instructions not to.
func ExtractJSON(text string) (json.RawMessage, error) {
	s := strings.TrimSpace(text)
	if fenced := extractFenced(s); fenced != "" {
		s = fenced
	}
	start := strings.IndexAny(s, "{[")
	if start < 0 {
		return nil, fmt.Errorf("llm: no JSON found in output")
	}
	dec := json.NewDecoder(strings.NewReader(s[start:]))
	var raw json.RawMessage
	if err := dec.Decode(&raw); err != nil {
		return nil, fmt.Errorf("llm: invalid JSON in output: %w", err)
	}
	return raw, nil
}

// UnmarshalOutput extracts JSON from model output and decodes it into v.
func UnmarshalOutput(text string, v any) error {
	raw, err := ExtractJSON(text)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, v); err != nil {
		return fmt.Errorf("llm: decoding output JSON: %w", err)
	}
	return nil
}

func extractFenced(s string) string {
	open := strings.Index(s, "```")
	if open < 0 {
		return ""
	}
	rest := s[open+3:]
	if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
		rest = rest[nl+1:] // drop the language tag line
	}
	close := strings.Index(rest, "```")
	if close < 0 {
		return ""
	}
	return strings.TrimSpace(rest[:close])
}
