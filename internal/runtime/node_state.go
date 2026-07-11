package runtime

import "agentorchestra/internal/planner"

// Transitions is the node-status state machine a Scheduler must enforce.
// The planner's compiler assumes these semantics when it emits approval
// gates, and the engine's replanner assumes "blocked" and "failed" are the
// states that warrant a patch.
var Transitions = map[planner.NodeStatus][]planner.NodeStatus{
	planner.NodeStatusPending:          {planner.NodeStatusReady, planner.NodeStatusSkipped, planner.NodeStatusBlocked},
	planner.NodeStatusReady:            {planner.NodeStatusAwaitingApproval, planner.NodeStatusRunning, planner.NodeStatusSkipped, planner.NodeStatusBlocked},
	planner.NodeStatusAwaitingApproval: {planner.NodeStatusRunning, planner.NodeStatusSkipped, planner.NodeStatusBlocked},
	planner.NodeStatusRunning:          {planner.NodeStatusSucceeded, planner.NodeStatusFailed},
	planner.NodeStatusFailed:           {planner.NodeStatusReady, planner.NodeStatusBlocked}, // retry or give up
	planner.NodeStatusBlocked:          {planner.NodeStatusReady, planner.NodeStatusSkipped}, // unblocked by replan/user
}

// CanTransition reports whether from -> to is a legal node status move.
func CanTransition(from, to planner.NodeStatus) bool {
	for _, next := range Transitions[from] {
		if next == to {
			return true
		}
	}
	return false
}
