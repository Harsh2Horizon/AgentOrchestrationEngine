// Package memory is a mem0-style memory architecture for agents. The core
// loop mirrors mem0's two phases:
//
//  1. Extraction — an LLM distills raw interaction text (conversation turns,
//     node outcomes) into small standalone facts.
//  2. Consolidation — for each fact, the most similar existing memories are
//     retrieved and an LLM decides ADD / UPDATE / DELETE / NONE, so the store
//     converges to a compact, deduplicated set instead of an append-only log.
//
// Retrieval is vector search (Embedder + Store) with recency-aware scoring.
// The Manager (manager.go) orchestrates both phases; the Store and Embedder
// are swappable for persistent/vector-DB backends.
package memory

import (
	"context"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"
)

// Type follows mem0's memory taxonomy.
type Type string

const (
	TypeWorking    Type = "working"    // scratch state for the current task
	TypeEpisodic   Type = "episodic"   // what happened (events, outcomes)
	TypeSemantic   Type = "semantic"   // facts about the world/codebase/user
	TypeProcedural Type = "procedural" // how to do things (recipes, fixes)
)

// Scope says who a memory belongs to. Empty fields mean "shared".
type Scope struct {
	AgentID string
	TaskID  string
	UserID  string
}

// Memory is one stored fact.
type Memory struct {
	ID        string
	Type      Type
	Scope     Scope
	Content   string
	Embedding []float32
	Metadata  map[string]string
	CreatedAt time.Time
	UpdatedAt time.Time
}

// Scored pairs a memory with its retrieval score (higher is better).
type Scored struct {
	Memory
	Score float64
}

// Filter narrows searches. Zero values match everything; scope fields match
// exact value or shared (empty) memories.
type Filter struct {
	Type  Type
	Scope Scope
}

func (f Filter) matches(m Memory) bool {
	if f.Type != "" && m.Type != f.Type {
		return false
	}
	match := func(want, have string) bool { return want == "" || have == "" || want == have }
	return match(f.Scope.AgentID, m.Scope.AgentID) &&
		match(f.Scope.TaskID, m.Scope.TaskID) &&
		match(f.Scope.UserID, m.Scope.UserID)
}

// Store persists memories and answers similarity queries.
type Store interface {
	Add(ctx context.Context, m Memory) (Memory, error)
	Get(ctx context.Context, id string) (Memory, bool, error)
	Update(ctx context.Context, m Memory) error
	Delete(ctx context.Context, id string) error
	// Search returns the top-k memories by similarity to the query vector,
	// filtered, best first.
	Search(ctx context.Context, query []float32, k int, f Filter) ([]Scored, error)
	List(ctx context.Context, f Filter) ([]Memory, error)
}

// ---------------------------------------------------------------------------
// In-memory vector store
// ---------------------------------------------------------------------------

// InMemoryStore is the default Store: brute-force cosine similarity with a
// mild recency boost. Suitable for single-process use; swap for a vector DB
// behind the same interface in production.
type InMemoryStore struct {
	mu   sync.RWMutex
	seq  int
	byID map[string]Memory
	now  func() time.Time

	// HalfLife controls the recency boost: a memory this old contributes
	// half its recency bonus. Default 7 days.
	HalfLife time.Duration
}

var _ Store = (*InMemoryStore)(nil)

func NewInMemoryStore() *InMemoryStore {
	return &InMemoryStore{byID: make(map[string]Memory), now: time.Now, HalfLife: 7 * 24 * time.Hour}
}

func (s *InMemoryStore) Add(_ context.Context, m Memory) (Memory, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if m.ID == "" {
		s.seq++
		m.ID = fmt.Sprintf("mem-%d", s.seq)
	}
	if m.CreatedAt.IsZero() {
		m.CreatedAt = s.now()
	}
	m.UpdatedAt = m.CreatedAt
	s.byID[m.ID] = m
	return m, nil
}

func (s *InMemoryStore) Get(_ context.Context, id string) (Memory, bool, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	m, ok := s.byID[id]
	return m, ok, nil
}

func (s *InMemoryStore) Update(_ context.Context, m Memory) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	old, ok := s.byID[m.ID]
	if !ok {
		return fmt.Errorf("memory: unknown id %q", m.ID)
	}
	m.CreatedAt = old.CreatedAt
	m.UpdatedAt = s.now()
	s.byID[m.ID] = m
	return nil
}

func (s *InMemoryStore) Delete(_ context.Context, id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.byID, id)
	return nil
}

func (s *InMemoryStore) Search(_ context.Context, query []float32, k int, f Filter) ([]Scored, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	now := s.now()
	var out []Scored
	for _, m := range s.byID {
		if !f.matches(m) {
			continue
		}
		sim := cosine(query, m.Embedding)
		age := now.Sub(m.UpdatedAt)
		recency := math.Exp2(-age.Hours() / s.HalfLife.Hours()) // 1.0 fresh -> 0 old
		out = append(out, Scored{Memory: m, Score: 0.85*sim + 0.15*recency})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].ID < out[j].ID
	})
	if k > 0 && len(out) > k {
		out = out[:k]
	}
	return out, nil
}

func (s *InMemoryStore) List(_ context.Context, f Filter) ([]Memory, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var out []Memory
	for _, m := range s.byID {
		if f.matches(m) {
			out = append(out, m)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt.Before(out[j].CreatedAt) })
	return out, nil
}

func cosine(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// PromptSection formats recalled memories as a block to inject into an agent
// prompt. Empty input yields an empty string.
func PromptSection(memories []Scored) string {
	if len(memories) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("Relevant memories from previous work:\n")
	for _, m := range memories {
		fmt.Fprintf(&b, "- [%s] %s\n", m.Type, m.Content)
	}
	return b.String()
}
