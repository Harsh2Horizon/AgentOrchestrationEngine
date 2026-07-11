package planner

import "time"

// EventType namespaces: "plan.*" are emitted by the engine itself, "node.*"
// and "resource.*" by the runtime, "user.*" by the conversation layer. The
// engine both emits and consumes events, which is what keeps it responsive
// while a plan is executing (see Engine.HandleEvent).
type EventType string

const (
	EventPlanCreated      EventType = "plan.created"
	EventPlanSuperseded   EventType = "plan.superseded"
	EventPatchProposed    EventType = "plan.patch_proposed"
	EventPatchApplied     EventType = "plan.patch_applied"
	EventValidationFailed EventType = "plan.validation_failed"

	EventNodeStarted     EventType = "node.started"
	EventNodeSucceeded   EventType = "node.succeeded"
	EventNodeFailed      EventType = "node.failed"
	EventNodeBlocked     EventType = "node.blocked"
	EventApprovalGranted EventType = "node.approval_granted"

	EventToolUnavailable  EventType = "resource.tool_unavailable"
	EventAgentUnavailable EventType = "resource.agent_unavailable"

	EventUserMessage EventType = "user.message"
	EventGoalChanged EventType = "user.goal_changed"
)

// Event is one fact about task execution or planning. Payload keys used by
// the engine: "attempts" (node.failed), "tool" (tool_unavailable), "agent"
// (agent_unavailable), "goal" (goal_changed), "new_goal" (user.message).
type Event struct {
	ID        string
	Type      EventType
	TaskID    string
	PlanID    string
	NodeID    string
	Message   string
	Payload   map[string]string
	Timestamp time.Time
}

func cloneEvent(ev Event) Event {
	c := ev
	if ev.Payload != nil {
		c.Payload = make(map[string]string, len(ev.Payload))
		for k, v := range ev.Payload {
			c.Payload[k] = v
		}
	}
	return c
}

// ---------------------------------------------------------------------------
// Observability: logging and monitoring hooks
// ---------------------------------------------------------------------------

// Logger is the minimal logging surface the engine needs. Adapt zap/slog/etc.
// behind it.
type Logger interface {
	Debugf(format string, args ...any)
	Infof(format string, args ...any)
	Warnf(format string, args ...any)
	Errorf(format string, args ...any)
}

type nopLogger struct{}

func (nopLogger) Debugf(string, ...any) {}
func (nopLogger) Infof(string, ...any)  {}
func (nopLogger) Warnf(string, ...any)  {}
func (nopLogger) Errorf(string, ...any) {}

// NopLogger returns a Logger that discards everything.
func NopLogger() Logger { return nopLogger{} }

// Hooks are optional monitoring points. All fields may be nil. Hooks are
// called synchronously after the corresponding state change has been
// committed to the store; they must not mutate their arguments. Wire metrics,
// tracing or an event bus here.
type Hooks struct {
	OnPlanCreated      func(p *Plan)
	OnValidationFailed func(planID string, err error)
	OnPatchProposed    func(patch *PlanPatch)
	OnPatchApplied     func(p *Plan, patch *PlanPatch)
	OnEvent            func(ev Event)
}

func (h Hooks) planCreated(p *Plan) {
	if h.OnPlanCreated != nil {
		h.OnPlanCreated(p)
	}
}

func (h Hooks) validationFailed(planID string, err error) {
	if h.OnValidationFailed != nil {
		h.OnValidationFailed(planID, err)
	}
}

func (h Hooks) patchProposed(patch *PlanPatch) {
	if h.OnPatchProposed != nil {
		h.OnPatchProposed(patch)
	}
}

func (h Hooks) patchApplied(p *Plan, patch *PlanPatch) {
	if h.OnPatchApplied != nil {
		h.OnPatchApplied(p, patch)
	}
}

func (h Hooks) event(ev Event) {
	if h.OnEvent != nil {
		h.OnEvent(ev)
	}
}
