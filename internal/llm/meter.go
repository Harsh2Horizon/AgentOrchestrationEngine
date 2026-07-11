package llm

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

// ErrTokenBudget is returned (wrapped) by a metered client when the
// configured token limit has been reached. Callers should treat it as a
// hard stop for LLM work, not a retryable failure.
var ErrTokenBudget = errors.New("llm: token budget exhausted")

// Meter tracks token consumption across every client that goes through
// Wrap, and optionally enforces a total-token limit (input + output). One
// meter typically spans a whole session — planner, executors and memory all
// draw from the same budget. Safe for concurrent use.
type Meter struct {
	mu       sync.Mutex
	used     Usage
	requests int64
	limit    int64 // total tokens; 0 = unlimited
}

func NewMeter(limit int64) *Meter { return &Meter{limit: limit} }

// Wrap returns a Client that records every completion's usage into the
// meter and refuses new requests once the limit is exceeded.
func (m *Meter) Wrap(c Client) Client { return &meteredClient{inner: c, meter: m} }

// SetLimit changes the total-token limit. 0 disables the limit. Lowering the
// limit below current usage stops subsequent requests but never aborts one
// already in flight.
func (m *Meter) SetLimit(limit int64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.limit = limit
}

// Limit returns the current total-token limit (0 = unlimited).
func (m *Meter) Limit() int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.limit
}

// Used returns the tokens consumed so far and the number of model requests.
func (m *Meter) Used() (Usage, int64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.used, m.requests
}

// Remaining returns the tokens left under the limit; ok is false when no
// limit is set.
func (m *Meter) Remaining() (remaining int64, ok bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.limit <= 0 {
		return 0, false
	}
	r := m.limit - (m.used.InputTokens + m.used.OutputTokens)
	if r < 0 {
		r = 0
	}
	return r, true
}

// Exceeded reports whether the limit has been reached.
func (m *Meter) Exceeded() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.exceededLocked()
}

func (m *Meter) exceededLocked() bool {
	return m.limit > 0 && m.used.InputTokens+m.used.OutputTokens >= m.limit
}

func (m *Meter) add(u Usage) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.used.Add(u)
	m.requests++
}

func (m *Meter) check() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.exceededLocked() {
		total := m.used.InputTokens + m.used.OutputTokens
		return fmt.Errorf("%w: %d of %d tokens used", ErrTokenBudget, total, m.limit)
	}
	return nil
}

type meteredClient struct {
	inner Client
	meter *Meter
}

var _ Client = (*meteredClient)(nil)

func (c *meteredClient) Complete(ctx context.Context, req Request) (*Response, error) {
	if err := c.meter.check(); err != nil {
		return nil, err
	}
	resp, err := c.inner.Complete(ctx, req)
	if resp != nil {
		c.meter.add(resp.Usage)
	}
	return resp, err
}

func (c *meteredClient) Model() string      { return c.inner.Model() }
func (c *meteredClient) Provider() Provider { return c.inner.Provider() }
