package runtime

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"time"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/planner"
)

// ApprovalFunc answers an approval gate. Returning false blocks the node
// (and everything downstream of it). Wire this to a human-in-the-loop UI; the
// default denies nothing.
type ApprovalFunc func(node planner.ExecutableNode) bool

// RunReport is what one scheduler pass over a compiled plan produced.
type RunReport struct {
	Statuses  map[string]planner.NodeStatus
	Results   map[string]NodeResult
	Artifacts []planner.ArtifactRef
	// Failed lists nodes that exhausted their retries; if non-empty the
	// caller should feed the node.failed events into the planner and apply
	// the patch it proposes.
	Failed []string
}

// Completed reports whether every node reached a success state.
func (r RunReport) Completed() bool {
	for _, st := range r.Statuses {
		if st != planner.NodeStatusSucceeded && st != planner.NodeStatusSkipped {
			return false
		}
	}
	return true
}

// LayeredScheduler drives an ExecutablePlan layer by layer: nodes within a
// layer run in parallel (bounded by Concurrency), retries honor each node's
// RetryPolicy, approval gates pause via Approval, and every state change is
// reported as a planner.Event through the sink and tracked in the
// ExecutionLog. Nodes whose dependencies did not succeed are blocked, not
// run — a failure poisons only its own downstream cone, parallel branches
// keep going.
type LayeredScheduler struct {
	Approval    ApprovalFunc
	Log         *ExecutionLog
	Concurrency int // parallel nodes per layer; default 4
	// Skip lists node IDs to treat as already succeeded — used when resuming
	// a patched plan so finished work is not redone.
	Skip map[string]bool
}

var _ Scheduler = (*LayeredScheduler)(nil)

func (s *LayeredScheduler) Run(ctx context.Context, plan *planner.ExecutablePlan, exec Executor, sink EventSink) error {
	report, err := s.RunWithReport(ctx, plan, exec, sink)
	if err != nil {
		return err
	}
	if len(report.Failed) > 0 {
		return fmt.Errorf("runtime: %d node(s) failed: %v", len(report.Failed), report.Failed)
	}
	return nil
}

// RunWithReport is Run plus the per-node outcome report the orchestration
// loop needs for replanning.
func (s *LayeredScheduler) RunWithReport(ctx context.Context, plan *planner.ExecutablePlan, exec Executor, sink EventSink) (RunReport, error) {
	if sink == nil {
		sink = func(planner.Event) {}
	}
	log := s.Log
	if log == nil {
		log = NewExecutionLog(nil)
	}
	concurrency := s.Concurrency
	if concurrency <= 0 {
		concurrency = 4
	}

	report := RunReport{
		Statuses: make(map[string]planner.NodeStatus, len(plan.Nodes)),
		Results:  make(map[string]NodeResult),
	}
	var mu sync.Mutex // guards report + artifact list

	for id := range plan.Nodes {
		if s.Skip[id] {
			report.Statuses[id] = planner.NodeStatusSucceeded
		} else {
			report.Statuses[id] = planner.NodeStatusPending
		}
	}

	for _, layer := range plan.Layers {
		if err := ctx.Err(); err != nil {
			return report, err
		}
		sem := make(chan struct{}, concurrency)
		var wg sync.WaitGroup
		for _, nodeID := range layer {
			if s.Skip[nodeID] {
				continue
			}
			node := plan.Nodes[nodeID]

			// A node only runs when everything it depends on succeeded.
			mu.Lock()
			ready := true
			for _, dep := range node.DependsOn {
				if report.Statuses[dep] != planner.NodeStatusSucceeded {
					ready = false
					break
				}
			}
			if !ready {
				report.Statuses[nodeID] = planner.NodeStatusBlocked
				mu.Unlock()
				log.Transition(nodeID, planner.NodeStatusPending, planner.NodeStatusBlocked, "upstream dependency did not succeed")
				sink(planner.Event{Type: planner.EventNodeBlocked, TaskID: plan.TaskID, PlanID: plan.PlanID, NodeID: nodeID,
					Message: "upstream dependency did not succeed"})
				continue
			}
			report.Statuses[nodeID] = planner.NodeStatusReady
			mu.Unlock()
			log.Transition(nodeID, planner.NodeStatusPending, planner.NodeStatusReady, "dependencies satisfied")

			// Approval gates pause before dispatch.
			if node.ApprovalGate {
				log.Transition(nodeID, planner.NodeStatusReady, planner.NodeStatusAwaitingApproval, "approval gate")
				granted := s.Approval != nil && s.Approval(node)
				if !granted {
					mu.Lock()
					report.Statuses[nodeID] = planner.NodeStatusBlocked
					mu.Unlock()
					log.Transition(nodeID, planner.NodeStatusAwaitingApproval, planner.NodeStatusBlocked, "approval denied or no approver wired")
					sink(planner.Event{Type: planner.EventNodeBlocked, TaskID: plan.TaskID, PlanID: plan.PlanID, NodeID: nodeID,
						Message: "approval not granted"})
					continue
				}
				log.Transition(nodeID, planner.NodeStatusAwaitingApproval, planner.NodeStatusRunning, "approval granted")
				sink(planner.Event{Type: planner.EventApprovalGranted, TaskID: plan.TaskID, PlanID: plan.PlanID, NodeID: nodeID})
			}

			wg.Add(1)
			sem <- struct{}{}
			go func(node planner.ExecutableNode) {
				defer wg.Done()
				defer func() { <-sem }()

				mu.Lock()
				inputs := inputArtifacts(node, report.Results, plan)
				mu.Unlock()

				result := s.runWithRetries(ctx, plan, node, exec, sink, log, inputs)

				mu.Lock()
				report.Statuses[node.ID] = result.Status
				report.Results[node.ID] = result
				if result.Status == planner.NodeStatusSucceeded {
					report.Artifacts = append(report.Artifacts, result.Artifacts...)
				} else {
					report.Failed = append(report.Failed, node.ID)
				}
				mu.Unlock()
			}(node)
		}
		wg.Wait()
	}
	return report, ctx.Err()
}

// runWithRetries executes one node under its RetryPolicy, emitting the full
// event trail.
func (s *LayeredScheduler) runWithRetries(ctx context.Context, plan *planner.ExecutablePlan, node planner.ExecutableNode,
	exec Executor, sink EventSink, log *ExecutionLog, inputs []planner.ArtifactRef) NodeResult {

	maxAttempts := node.Retry.MaxAttempts
	if maxAttempts <= 0 {
		maxAttempts = 1
	}
	backoff := node.Retry.InitialBackoff

	var last NodeResult
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		if err := ctx.Err(); err != nil {
			last = NodeResult{NodeID: node.ID, Status: planner.NodeStatusFailed, Message: err.Error()}
			return last
		}

		log.NodeStarted(node.ID, node.Name, attempt)
		log.Transition(node.ID, planner.NodeStatusReady, planner.NodeStatusRunning, fmt.Sprintf("attempt %d/%d", attempt, maxAttempts))
		sink(planner.Event{Type: planner.EventNodeStarted, TaskID: plan.TaskID, PlanID: plan.PlanID, NodeID: node.ID,
			Payload: map[string]string{"attempts": strconv.Itoa(attempt)}})

		result, err := exec.Execute(ctx, node, inputs)
		result.NodeID = node.ID
		last = result

		if err == nil && result.Status == planner.NodeStatusSucceeded {
			log.Transition(node.ID, planner.NodeStatusRunning, planner.NodeStatusSucceeded, "executor reported success")
			log.NodeFinished(node.ID, planner.NodeStatusSucceeded, result.Message, "", result.Usage)
			sink(planner.Event{Type: planner.EventNodeSucceeded, TaskID: plan.TaskID, PlanID: plan.PlanID, NodeID: node.ID,
				Message: firstLine(result.Message)})
			return result
		}

		errText := result.Message
		if err != nil {
			errText = err.Error()
		}
		last.Status = planner.NodeStatusFailed
		log.Transition(node.ID, planner.NodeStatusRunning, planner.NodeStatusFailed, errText)
		sink(planner.Event{Type: planner.EventNodeFailed, TaskID: plan.TaskID, PlanID: plan.PlanID, NodeID: node.ID,
			Message: errText, Payload: map[string]string{"attempts": strconv.Itoa(attempt)}})

		// A blown token budget fails every retry identically — stop burning
		// backoff time and report immediately.
		if errors.Is(err, llm.ErrTokenBudget) {
			break
		}

		if attempt < maxAttempts {
			log.Transition(node.ID, planner.NodeStatusFailed, planner.NodeStatusReady, "retrying")
			if backoff > 0 {
				select {
				case <-ctx.Done():
					return last
				case <-time.After(backoff):
				}
				backoff = nextBackoff(backoff, node.Retry)
			}
		}
	}
	log.NodeFinished(node.ID, planner.NodeStatusFailed, last.Message, "retries exhausted", last.Usage)
	return last
}

func nextBackoff(current time.Duration, policy planner.RetryPolicy) time.Duration {
	mult := policy.BackoffMultiplier
	if mult <= 0 {
		mult = 2
	}
	next := time.Duration(float64(current) * mult)
	if policy.MaxBackoff > 0 && next > policy.MaxBackoff {
		next = policy.MaxBackoff
	}
	return next
}

// inputArtifacts collects the artifacts produced by the node's dependencies,
// preferring ones whose names the node declares as inputs.
func inputArtifacts(node planner.ExecutableNode, results map[string]NodeResult, plan *planner.ExecutablePlan) []planner.ArtifactRef {
	declared := make(map[string]bool, len(node.Inputs))
	for _, in := range node.Inputs {
		declared[in] = true
	}
	var out []planner.ArtifactRef
	for _, dep := range node.DependsOn {
		res, ok := results[dep]
		if !ok {
			continue
		}
		for _, art := range res.Artifacts {
			if len(declared) == 0 || declared[art.Name] {
				out = append(out, art)
			}
		}
	}
	return out
}

func firstLine(s string) string {
	for i, r := range s {
		if r == '\n' {
			return s[:i]
		}
	}
	return s
}
