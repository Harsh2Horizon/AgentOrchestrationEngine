package runtime

import (
	"context"

	"agentorchestra/internal/planner"
)

// EventSink receives every node/plan transition the scheduler produces.
// Point it at planner.Engine.HandleEvent (plus any monitoring fan-out) to
// close the plan -> execute -> observe -> replan loop.
type EventSink func(planner.Event)

// Scheduler drives an ExecutablePlan: dispatches nodes whose dependencies
// have succeeded, honors RetryPolicy before reporting node.failed, pauses at
// approval gates, and stops cleanly when asked to swap in a new plan version.
type Scheduler interface {
	Run(ctx context.Context, plan *planner.ExecutablePlan, exec Executor, sink EventSink) error
}
