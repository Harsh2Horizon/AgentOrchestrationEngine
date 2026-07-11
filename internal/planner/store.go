package planner

import (
	"context"
	"fmt"
	"sort"
	"sync"
)

// PlanStore persists plan versions, plan patches and the event history.
// Implementations must be safe for concurrent use and must not let callers
// alias stored state (deep-copy on the way in and out).
type PlanStore interface {
	SavePlan(ctx context.Context, p *Plan) error
	GetPlan(ctx context.Context, planID string) (*Plan, error)
	// LatestPlan returns the highest-version plan for the task, regardless of
	// status, or ErrPlanNotFound.
	LatestPlan(ctx context.Context, taskID string) (*Plan, error)
	// ListPlans returns every stored version for the task, ascending.
	ListPlans(ctx context.Context, taskID string) ([]*Plan, error)

	SavePatch(ctx context.Context, patch *PlanPatch) error
	ListPatches(ctx context.Context, planID string) ([]*PlanPatch, error)

	AppendEvent(ctx context.Context, ev Event) error
	ListEvents(ctx context.Context, taskID string) ([]Event, error)
}

// InMemoryPlanStore is the default PlanStore. It lives in this package (not
// internal/store) so the engine has a dependency-free default; persistent
// backends belong in internal/store and implement the same interface.
type InMemoryPlanStore struct {
	mu      sync.RWMutex
	plans   map[string]*Plan        // plan ID -> plan
	byTask  map[string][]string     // task ID -> plan IDs in save order
	patches map[string][]*PlanPatch // plan ID -> patches in save order
	events  map[string][]Event      // task ID -> events in append order
}

var _ PlanStore = (*InMemoryPlanStore)(nil)

func NewInMemoryPlanStore() *InMemoryPlanStore {
	return &InMemoryPlanStore{
		plans:   make(map[string]*Plan),
		byTask:  make(map[string][]string),
		patches: make(map[string][]*PlanPatch),
		events:  make(map[string][]Event),
	}
}

func (s *InMemoryPlanStore) SavePlan(_ context.Context, p *Plan) error {
	if p == nil || p.ID == "" {
		return fmt.Errorf("planner: cannot save a plan without an id")
	}
	clone := p.Clone()
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.plans[p.ID]; !exists {
		s.byTask[p.TaskID] = append(s.byTask[p.TaskID], p.ID)
	}
	s.plans[p.ID] = clone
	return nil
}

func (s *InMemoryPlanStore) GetPlan(_ context.Context, planID string) (*Plan, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	p, ok := s.plans[planID]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrPlanNotFound, planID)
	}
	return p.Clone(), nil
}

func (s *InMemoryPlanStore) LatestPlan(_ context.Context, taskID string) (*Plan, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var latest *Plan
	for _, id := range s.byTask[taskID] {
		p := s.plans[id]
		if latest == nil || p.Version > latest.Version {
			latest = p
		}
	}
	if latest == nil {
		return nil, fmt.Errorf("%w: no plans for task %s", ErrPlanNotFound, taskID)
	}
	return latest.Clone(), nil
}

func (s *InMemoryPlanStore) ListPlans(_ context.Context, taskID string) ([]*Plan, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]*Plan, 0, len(s.byTask[taskID]))
	for _, id := range s.byTask[taskID] {
		out = append(out, s.plans[id].Clone())
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Version < out[j].Version })
	return out, nil
}

func (s *InMemoryPlanStore) SavePatch(_ context.Context, patch *PlanPatch) error {
	if patch == nil || patch.PlanID == "" {
		return fmt.Errorf("planner: cannot save a patch without a plan id")
	}
	clone := patch.Clone()
	s.mu.Lock()
	defer s.mu.Unlock()
	list := s.patches[patch.PlanID]
	for i, existing := range list {
		if existing.ID != "" && existing.ID == patch.ID {
			list[i] = clone // idempotent re-save by ID
			return nil
		}
	}
	s.patches[patch.PlanID] = append(list, clone)
	return nil
}

func (s *InMemoryPlanStore) ListPatches(_ context.Context, planID string) ([]*PlanPatch, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	list := s.patches[planID]
	out := make([]*PlanPatch, 0, len(list))
	for _, p := range list {
		out = append(out, p.Clone())
	}
	return out, nil
}

func (s *InMemoryPlanStore) AppendEvent(_ context.Context, ev Event) error {
	if ev.TaskID == "" {
		return fmt.Errorf("planner: cannot append an event without a task id")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events[ev.TaskID] = append(s.events[ev.TaskID], cloneEvent(ev))
	return nil
}

func (s *InMemoryPlanStore) ListEvents(_ context.Context, taskID string) ([]Event, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	list := s.events[taskID]
	out := make([]Event, 0, len(list))
	for _, ev := range list {
		out = append(out, cloneEvent(ev))
	}
	return out, nil
}
