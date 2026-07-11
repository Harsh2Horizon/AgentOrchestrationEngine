package memory_test

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/memory"
)

// fakeLLM answers extraction and consolidation prompts with scripted JSON.
type fakeLLM struct {
	extractFacts []string
	decision     string // consolidation reply; empty = ADD
}

func (f *fakeLLM) Complete(_ context.Context, req llm.Request) (*llm.Response, error) {
	text := ""
	switch {
	case strings.Contains(req.System, "distill"):
		quoted := make([]string, len(f.extractFacts))
		for i, fact := range f.extractFacts {
			quoted[i] = fmt.Sprintf("%q", fact)
		}
		text = fmt.Sprintf(`{"facts": [%s]}`, strings.Join(quoted, ","))
	case strings.Contains(req.System, "long-term memory"):
		text = f.decision
		if text == "" {
			text = `{"op":"ADD"}`
		}
	default:
		return nil, fmt.Errorf("fakeLLM: unexpected system prompt %q", req.System)
	}
	return &llm.Response{Content: []llm.Content{llm.Text(text)}, StopReason: llm.StopEndTurn}, nil
}

func (f *fakeLLM) Model() string          { return "fake" }
func (f *fakeLLM) Provider() llm.Provider { return "fake" }

func TestDegradedModeStoresRawObservation(t *testing.T) {
	m := memory.NewManager(nil, nil, nil) // no LLM
	ctx := context.Background()

	added, err := m.Remember(ctx, "the build uses make test", memory.TypeSemantic, memory.Scope{TaskID: "t1"})
	if err != nil {
		t.Fatalf("Remember: %v", err)
	}
	if len(added) != 1 || added[0].Content != "the build uses make test" {
		t.Fatalf("added = %+v", added)
	}

	got, err := m.Recall(ctx, "how do I run the tests for the build", 3, memory.Filter{})
	if err != nil {
		t.Fatalf("Recall: %v", err)
	}
	if len(got) == 0 || got[0].Content != "the build uses make test" {
		t.Fatalf("recall = %+v", got)
	}
}

func TestExtractionSplitsFacts(t *testing.T) {
	client := &fakeLLM{extractFacts: []string{"fact one", "fact two"}}
	m := memory.NewManager(nil, nil, client)

	added, err := m.Remember(context.Background(), "long transcript ...", memory.TypeEpisodic, memory.Scope{})
	if err != nil {
		t.Fatalf("Remember: %v", err)
	}
	if len(added) != 2 {
		t.Fatalf("added %d memories, want 2", len(added))
	}
}

func TestConsolidationUpdateReplacesExisting(t *testing.T) {
	ctx := context.Background()
	store := memory.NewInMemoryStore()
	client := &fakeLLM{extractFacts: []string{"tests run with go test ./... -race"}}
	m := memory.NewManager(store, nil, client)

	seed, err := store.Add(ctx, memory.Memory{Content: "tests run with go test"})
	if err != nil {
		t.Fatal(err)
	}
	// embed the seed so search can find it
	emb := memory.HashingEmbedder{}
	vec, _ := emb.Embed(ctx, seed.Content)
	seed.Embedding = vec
	if err := store.Update(ctx, seed); err != nil {
		t.Fatal(err)
	}

	client.decision = fmt.Sprintf(`{"op":"UPDATE","id":%q,"content":"tests run with go test ./... -race"}`, seed.ID)
	touched, err := m.Remember(ctx, "observed test command", memory.TypeProcedural, memory.Scope{})
	if err != nil {
		t.Fatalf("Remember: %v", err)
	}
	if len(touched) != 1 || touched[0].ID != seed.ID {
		t.Fatalf("touched = %+v, want update of %s", touched, seed.ID)
	}
	all, _ := store.List(ctx, memory.Filter{})
	if len(all) != 1 {
		t.Fatalf("store has %d memories, want 1 (updated in place)", len(all))
	}
	if all[0].Content != "tests run with go test ./... -race" {
		t.Errorf("content = %q", all[0].Content)
	}
}

func TestConsolidationNoneIsDropped(t *testing.T) {
	ctx := context.Background()
	store := memory.NewInMemoryStore()
	client := &fakeLLM{extractFacts: []string{"duplicate fact"}}
	m := memory.NewManager(store, nil, client)

	emb := memory.HashingEmbedder{}
	vec, _ := emb.Embed(ctx, "duplicate fact")
	if _, err := store.Add(ctx, memory.Memory{Content: "duplicate fact", Embedding: vec}); err != nil {
		t.Fatal(err)
	}

	client.decision = `{"op":"NONE"}`
	touched, err := m.Remember(ctx, "same thing again", memory.TypeSemantic, memory.Scope{})
	if err != nil {
		t.Fatalf("Remember: %v", err)
	}
	if len(touched) != 0 {
		t.Errorf("touched = %+v, want none", touched)
	}
	all, _ := store.List(ctx, memory.Filter{})
	if len(all) != 1 {
		t.Errorf("store has %d memories, want 1", len(all))
	}
}

func TestScopeFiltering(t *testing.T) {
	ctx := context.Background()
	m := memory.NewManager(nil, nil, nil)
	if _, err := m.Remember(ctx, "task A learned this pattern", memory.TypeSemantic, memory.Scope{TaskID: "A"}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Remember(ctx, "task B learned this pattern", memory.TypeSemantic, memory.Scope{TaskID: "B"}); err != nil {
		t.Fatal(err)
	}

	got, err := m.Recall(ctx, "learned pattern", 10, memory.Filter{Scope: memory.Scope{TaskID: "A"}})
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range got {
		if g.Scope.TaskID == "B" {
			t.Errorf("recall for task A returned task B memory: %+v", g.Memory)
		}
	}
	if len(got) == 0 {
		t.Error("recall for task A returned nothing")
	}
}
