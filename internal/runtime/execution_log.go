package runtime

import (
	"fmt"
	"strings"
	"sync"
	"time"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/planner"
)

// ToolCallRecord is one tool invocation made while executing a node.
type ToolCallRecord struct {
	Name     string
	Input    string // compact JSON of the arguments (truncated)
	Result   string // truncated result or error text
	IsError  bool
	At       time.Time
	Duration time.Duration
}

// TransitionRecord is one node status change.
type TransitionRecord struct {
	From   planner.NodeStatus
	To     planner.NodeStatus
	At     time.Time
	Reason string
}

// NodeExecution is the full execution trace of one node: its status
// timeline, every tool call the executing agent made, attempts, cost and
// final output.
type NodeExecution struct {
	NodeID      string
	Name        string
	Attempts    int
	Transitions []TransitionRecord
	ToolCalls   []ToolCallRecord
	Usage       llm.Usage
	Output      string
	Error       string
	StartedAt   time.Time
	FinishedAt  time.Time
	Status      planner.NodeStatus
}

// ExecutionLog tracks the execution of every node in a run. It is safe for
// concurrent use (nodes in one layer run in parallel) and doubles as the
// runtime's structured logger: everything the scheduler and executor do to a
// node lands here, and an optional planner.Logger mirrors it as text.
type ExecutionLog struct {
	mu     sync.Mutex
	order  []string
	byNode map[string]*NodeExecution
	logger planner.Logger
	now    func() time.Time
}

func NewExecutionLog(logger planner.Logger) *ExecutionLog {
	if logger == nil {
		logger = planner.NopLogger()
	}
	return &ExecutionLog{byNode: make(map[string]*NodeExecution), logger: logger, now: time.Now}
}

func (l *ExecutionLog) entry(nodeID string) *NodeExecution {
	e, ok := l.byNode[nodeID]
	if !ok {
		e = &NodeExecution{NodeID: nodeID, Status: planner.NodeStatusPending}
		l.byNode[nodeID] = e
		l.order = append(l.order, nodeID)
	}
	return e
}

// NodeStarted records the beginning of an attempt.
func (l *ExecutionLog) NodeStarted(nodeID, name string, attempt int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	e := l.entry(nodeID)
	e.Name = name
	e.Attempts = attempt
	if e.StartedAt.IsZero() {
		e.StartedAt = l.now()
	}
	l.logger.Infof("runtime: node %s (%s) attempt %d started", nodeID, name, attempt)
}

// Transition records a status change on a node.
func (l *ExecutionLog) Transition(nodeID string, from, to planner.NodeStatus, reason string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	e := l.entry(nodeID)
	e.Transitions = append(e.Transitions, TransitionRecord{From: from, To: to, At: l.now(), Reason: reason})
	e.Status = to
	l.logger.Debugf("runtime: node %s %s -> %s (%s)", nodeID, from, to, reason)
}

// ToolCall records one tool invocation made on behalf of a node.
func (l *ExecutionLog) ToolCall(nodeID string, rec ToolCallRecord) {
	l.mu.Lock()
	defer l.mu.Unlock()
	e := l.entry(nodeID)
	rec.Input = truncate(rec.Input, 400)
	rec.Result = truncate(rec.Result, 400)
	e.ToolCalls = append(e.ToolCalls, rec)
	status := "ok"
	if rec.IsError {
		status = "error"
	}
	l.logger.Debugf("runtime: node %s tool %s (%s, %s)", nodeID, rec.Name, status, rec.Duration.Round(time.Millisecond))
}

// NodeFinished records the terminal outcome of a node.
func (l *ExecutionLog) NodeFinished(nodeID string, status planner.NodeStatus, output, errText string, usage llm.Usage) {
	l.mu.Lock()
	defer l.mu.Unlock()
	e := l.entry(nodeID)
	e.Status = status
	e.Output = truncate(output, 2000)
	e.Error = errText
	e.Usage.Add(usage)
	e.FinishedAt = l.now()
	if errText != "" {
		l.logger.Warnf("runtime: node %s finished %s: %s", nodeID, status, errText)
	} else {
		l.logger.Infof("runtime: node %s finished %s (%d tool call(s), %s)",
			nodeID, status, len(e.ToolCalls), e.FinishedAt.Sub(e.StartedAt).Round(time.Millisecond))
	}
}

// Snapshot returns a deep copy of all node executions in start order.
func (l *ExecutionLog) Snapshot() []NodeExecution {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]NodeExecution, 0, len(l.order))
	for _, id := range l.order {
		e := *l.byNode[id]
		e.Transitions = append([]TransitionRecord(nil), e.Transitions...)
		e.ToolCalls = append([]ToolCallRecord(nil), e.ToolCalls...)
		out = append(out, e)
	}
	return out
}

// Summary renders a human-readable run report.
func (l *ExecutionLog) Summary() string {
	var b strings.Builder
	for _, e := range l.Snapshot() {
		dur := ""
		if !e.StartedAt.IsZero() && !e.FinishedAt.IsZero() {
			dur = e.FinishedAt.Sub(e.StartedAt).Round(time.Millisecond).String()
		}
		fmt.Fprintf(&b, "%-6s %-30s status=%-9s attempts=%d tools=%d tokens=%d/%d %s\n",
			e.NodeID, truncate(e.Name, 30), e.Status, e.Attempts, len(e.ToolCalls),
			e.Usage.InputTokens, e.Usage.OutputTokens, dur)
		for _, tc := range e.ToolCalls {
			mark := "·"
			if tc.IsError {
				mark = "✗"
			}
			fmt.Fprintf(&b, "  %s %-12s %s\n", mark, tc.Name, truncate(tc.Input, 80))
		}
		if e.Error != "" {
			fmt.Fprintf(&b, "  ! %s\n", truncate(e.Error, 200))
		}
	}
	return b.String()
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
