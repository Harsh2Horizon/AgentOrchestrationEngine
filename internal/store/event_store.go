package store

import (
	"sync"

	"agentorchestra/internal/planner"
)

// EventBus fans planner events out to in-process subscribers (metrics,
// loggers, the replanning loop) in addition to their durable append into the
// PlanStore. Wire it up via planner.Hooks{OnEvent: bus.Publish}.
type EventBus struct {
	mu   sync.RWMutex
	subs []func(planner.Event)
}

func NewEventBus() *EventBus { return &EventBus{} }

// Subscribe registers fn for every future event. Subscribers must be fast or
// hand off to their own goroutine; Publish calls them synchronously.
func (b *EventBus) Subscribe(fn func(planner.Event)) {
	if fn == nil {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.subs = append(b.subs, fn)
}

func (b *EventBus) Publish(ev planner.Event) {
	b.mu.RLock()
	subs := make([]func(planner.Event), len(b.subs))
	copy(subs, b.subs)
	b.mu.RUnlock()
	for _, fn := range subs {
		fn(ev)
	}
}
