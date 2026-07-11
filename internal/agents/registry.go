package agents

import (
	"fmt"
	"sync"
)

// Registry is an in-memory agent catalog. Register agents at startup,
// project List() into PlanningContext.Agents, and flip availability as
// agents come and go — pairing that with a resource.agent_unavailable event
// lets the planner reassign their work.
type Registry struct {
	mu    sync.RWMutex
	order []string
	byID  map[string]Capability
}

func NewRegistry() *Registry {
	return &Registry{byID: make(map[string]Capability)}
}

func (r *Registry) Register(c Capability) error {
	if c.ID == "" {
		return fmt.Errorf("agents: registration requires an id")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.byID[c.ID]; !exists {
		r.order = append(r.order, c.ID)
	}
	r.byID[c.ID] = c
	return nil
}

func (r *Registry) Get(id string) (Capability, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	c, ok := r.byID[id]
	return c, ok
}

// SetAvailable flips an agent's availability; returns false if unknown.
func (r *Registry) SetAvailable(id string, available bool) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	c, ok := r.byID[id]
	if !ok {
		return false
	}
	c.Available = available
	r.byID[id] = c
	return true
}

// List returns the catalog in registration order.
func (r *Registry) List() []Capability {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]Capability, 0, len(r.order))
	for _, id := range r.order {
		out = append(out, r.byID[id])
	}
	return out
}
