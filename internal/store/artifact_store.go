package store

import (
	"sync"

	"agentorchestra/internal/planner"
)

// InMemoryArtifactStore keeps artifact references produced during execution,
// keyed by task. The runtime writes here; the orchestrator reads it back into
// PlanningContext.Artifacts when it asks the planner to replan.
type InMemoryArtifactStore struct {
	mu     sync.RWMutex
	byTask map[string][]planner.ArtifactRef
}

func NewInMemoryArtifactStore() *InMemoryArtifactStore {
	return &InMemoryArtifactStore{byTask: make(map[string][]planner.ArtifactRef)}
}

func (s *InMemoryArtifactStore) Put(taskID string, ref planner.ArtifactRef) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.byTask[taskID] = append(s.byTask[taskID], ref)
}

func (s *InMemoryArtifactStore) List(taskID string) []planner.ArtifactRef {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return append([]planner.ArtifactRef(nil), s.byTask[taskID]...)
}
