package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"agentorchestra/internal/llm"
)

// Manager is the mem0-style orchestration layer over a Store: LLM-driven
// fact extraction on write, LLM-driven consolidation against similar
// memories, vector recall on read. With a nil LLM client it degrades to
// storing raw observations verbatim (extraction and consolidation skipped),
// which keeps the pipeline usable offline and in tests.
type Manager struct {
	store    Store
	embedder Embedder
	client   llm.Client // nil = degraded mode

	// TopKConsolidate is how many similar memories the consolidation step
	// sees per extracted fact. Default 5.
	TopKConsolidate int
}

func NewManager(store Store, embedder Embedder, client llm.Client) *Manager {
	if store == nil {
		store = NewInMemoryStore()
	}
	if embedder == nil {
		embedder = HashingEmbedder{}
	}
	return &Manager{store: store, embedder: embedder, client: client, TopKConsolidate: 5}
}

func (m *Manager) Store() Store { return m.store }

// Recall returns the memories most relevant to the query, best first.
func (m *Manager) Recall(ctx context.Context, query string, k int, f Filter) ([]Scored, error) {
	vec, err := m.embedder.Embed(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("memory: embedding query: %w", err)
	}
	return m.store.Search(ctx, vec, k, f)
}

// Remember ingests one observation (a conversation excerpt, a node outcome, a
// discovered fact) through the extract -> consolidate pipeline. It returns
// the memories that were added or updated.
func (m *Manager) Remember(ctx context.Context, observation string, memType Type, scope Scope) ([]Memory, error) {
	observation = strings.TrimSpace(observation)
	if observation == "" {
		return nil, nil
	}

	facts, err := m.extract(ctx, observation)
	if err != nil {
		return nil, err
	}

	var touched []Memory
	for _, fact := range facts {
		mem, err := m.consolidate(ctx, fact, memType, scope)
		if err != nil {
			return touched, err
		}
		if mem != nil {
			touched = append(touched, *mem)
		}
	}
	return touched, nil
}

// Forget removes a memory by ID.
func (m *Manager) Forget(ctx context.Context, id string) error {
	return m.store.Delete(ctx, id)
}

// --- extraction --------------------------------------------------------------

const extractSystem = `You distill raw agent-interaction text into durable memories.
Extract the facts worth remembering for future tasks: stable facts about the codebase or environment, decisions and their reasons, procedures that worked, failures and their causes, user preferences.
Skip transient details (timestamps, IDs, one-off values) and anything with no future value.
Respond with a JSON object: {"facts": ["...", "..."]}. Each fact must be one short, self-contained sentence. Return {"facts": []} if nothing is worth keeping.`

func (m *Manager) extract(ctx context.Context, observation string) ([]string, error) {
	if m.client == nil {
		return []string{observation}, nil
	}
	resp, err := m.client.Complete(ctx, llm.Request{
		System:   extractSystem,
		Messages: []llm.Message{llm.UserMessage(llm.Text(observation))},
		JSONOnly: true,
	})
	if err != nil {
		return nil, fmt.Errorf("memory: extraction: %w", err)
	}
	var out struct {
		Facts []string `json:"facts"`
	}
	if err := llm.UnmarshalOutput(resp.Text(), &out); err != nil {
		return nil, fmt.Errorf("memory: extraction produced unparseable output: %w", err)
	}
	var facts []string
	for _, f := range out.Facts {
		if s := strings.TrimSpace(f); s != "" {
			facts = append(facts, s)
		}
	}
	return facts, nil
}

// --- consolidation -----------------------------------------------------------

const consolidateSystem = `You maintain an agent's long-term memory. Given a new fact and the most similar existing memories, decide ONE operation:
- ADD: the fact is new information -> {"op":"ADD"}
- UPDATE: it refines or supersedes one existing memory -> {"op":"UPDATE","id":"<memory id>","content":"<merged, corrected memory>"}
- DELETE: it contradicts an existing memory that is now wrong -> {"op":"DELETE","id":"<memory id>"}
- NONE: it duplicates what is already stored -> {"op":"NONE"}
Respond with that single JSON object only.`

type consolidationDecision struct {
	Op      string `json:"op"`
	ID      string `json:"id"`
	Content string `json:"content"`
}

func (m *Manager) consolidate(ctx context.Context, fact string, memType Type, scope Scope) (*Memory, error) {
	vec, err := m.embedder.Embed(ctx, fact)
	if err != nil {
		return nil, fmt.Errorf("memory: embedding fact: %w", err)
	}

	decision := consolidationDecision{Op: "ADD"}
	if m.client != nil {
		similar, err := m.store.Search(ctx, vec, m.TopKConsolidate, Filter{Scope: scope})
		if err != nil {
			return nil, err
		}
		if len(similar) > 0 {
			decision, err = m.decide(ctx, fact, similar)
			if err != nil {
				return nil, err
			}
		}
	}

	switch strings.ToUpper(decision.Op) {
	case "NONE":
		return nil, nil

	case "DELETE":
		if decision.ID != "" {
			if err := m.store.Delete(ctx, decision.ID); err != nil {
				return nil, err
			}
		}
		return nil, nil

	case "UPDATE":
		existing, ok, err := m.store.Get(ctx, decision.ID)
		if err != nil || !ok {
			break // fall through to ADD on a dangling ID
		}
		content := decision.Content
		if content == "" {
			content = fact
		}
		newVec, err := m.embedder.Embed(ctx, content)
		if err != nil {
			return nil, err
		}
		existing.Content = content
		existing.Embedding = newVec
		if err := m.store.Update(ctx, existing); err != nil {
			return nil, err
		}
		return &existing, nil
	}

	added, err := m.store.Add(ctx, Memory{
		Type:      memType,
		Scope:     scope,
		Content:   fact,
		Embedding: vec,
	})
	if err != nil {
		return nil, err
	}
	return &added, nil
}

func (m *Manager) decide(ctx context.Context, fact string, similar []Scored) (consolidationDecision, error) {
	type candidate struct {
		ID      string `json:"id"`
		Content string `json:"content"`
	}
	payload := struct {
		NewFact  string      `json:"new_fact"`
		Existing []candidate `json:"existing_memories"`
	}{NewFact: fact}
	for _, s := range similar {
		payload.Existing = append(payload.Existing, candidate{ID: s.ID, Content: s.Content})
	}
	body, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return consolidationDecision{}, err
	}

	resp, err := m.client.Complete(ctx, llm.Request{
		System:   consolidateSystem,
		Messages: []llm.Message{llm.UserMessage(llm.Text(string(body)))},
		JSONOnly: true,
	})
	if err != nil {
		return consolidationDecision{}, fmt.Errorf("memory: consolidation: %w", err)
	}
	var dec consolidationDecision
	if err := llm.UnmarshalOutput(resp.Text(), &dec); err != nil {
		// An unparseable decision must not lose the fact: default to ADD.
		return consolidationDecision{Op: "ADD"}, nil
	}
	return dec, nil
}
