// Command examples runs the orchestrator end-to-end as a coding agent, the
// way Claude Code or Codex would attack a task:
//
//  1. an LLM planner (no heuristics) turns the goal into a validated DAG
//  2. the DAG is compiled and scheduled layer by layer
//  3. each node is executed by an LLM agent with real coding tools
//     (read/write/edit files, grep, glob, run_command) jailed to a workspace
//  4. every node execution is tracked in an ExecutionLog
//  5. failures flow back into the planner, which patches the DAG (dynamic
//     replanning); succeeded nodes are never redone
//  6. a mem0-style memory manager extracts and consolidates memories from
//     node outcomes and recalls them into later prompts
//
// Requires an API key: ANTHROPIC_API_KEY, OPENAI_API_KEY or GROQ_API_KEY.
//
//	go run ./examples "write a Go CLI that prints fibonacci numbers, with tests"
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/memory"
	"agentorchestra/internal/planner"
	"agentorchestra/internal/runtime"
	"agentorchestra/internal/tools"
)

const maxReplanRounds = 3

func main() {
	ctx := context.Background()

	goal := strings.Join(os.Args[1:], " ")
	if strings.TrimSpace(goal) == "" {
		goal = "Write a small Go program in this workspace that prints the first 10 Fibonacci numbers, add a unit test for the sequence, and make sure `go test ./...` passes."
	}

	client, err := llm.NewFromEnv()
	if err != nil {
		fmt.Println("This example needs a model API key.")
		fmt.Println("Set ANTHROPIC_API_KEY (or OPENAI_API_KEY / GROQ_API_KEY) and rerun:")
		fmt.Println(`  go run ./examples "your coding task"`)
		os.Exit(1)
	}
	fmt.Printf("model: %s via %s\n", client.Model(), client.Provider())

	// --- workspace + coding tools ------------------------------------------
	workspace := os.Getenv("AGENT_WORKSPACE")
	if workspace == "" {
		workspace = filepath.Join(".", "workspace")
	}
	if err := os.MkdirAll(workspace, 0o755); err != nil {
		log.Fatalf("creating workspace: %v", err)
	}
	fmt.Printf("workspace: %s\n\n", workspace)

	registry := tools.NewRegistry()
	if err := tools.RegisterCodingTools(registry, tools.Workspace{Root: workspace}); err != nil {
		log.Fatalf("registering coding tools: %v", err)
	}

	logger := consoleLogger{}

	// --- agentic planner (LLM-driven, no heuristics) ------------------------
	engine := planner.NewEngine(
		planner.WithAgent(planner.NewLLMPlannerAgent(client, planner.WithPlannerLogger(logger))),
		planner.WithLogger(logger),
	)

	taskID := "task-coding-demo"
	pc := planner.PlanningContext{
		TaskID:   taskID,
		UserGoal: goal,
		Agents: []planner.AgentCapability{{
			ID: "agent-coder", Name: "Coding agent",
			Description: "LLM agent with filesystem, search and shell tools",
			Skills:      []string{"*"}, MaxRisk: planner.RiskCritical, Available: true,
		}},
		Tools:  registry.Capabilities(),
		Budget: planner.Budget{MaxNodes: 12},
	}

	fmt.Println("== planning ==")
	plan, err := engine.CreatePlan(ctx, pc)
	var clarify *planner.ClarificationNeededError
	if errors.As(err, &clarify) {
		fmt.Println("the planner needs answers before it can proceed:")
		for _, q := range clarify.Questions {
			fmt.Printf("  - %s\n", q)
		}
		return
	}
	if err != nil {
		log.Fatalf("CreatePlan: %v", err)
	}
	printPlan(plan)

	// --- runtime: agentic executor + layered scheduler + execution log ------
	memMgr := memory.NewManager(nil, nil, client)
	execLog := runtime.NewExecutionLog(logger)
	executor := &runtime.AgentExecutor{
		LLM: client, Tools: registry, Memory: memMgr, Log: execLog, TaskID: taskID,
	}
	sink := func(ev planner.Event) {
		fmt.Printf("  [event] %-16s node=%-4s %s\n", ev.Type, ev.NodeID, ev.Message)
	}

	completed := map[string]bool{}
	for round := 1; round <= maxReplanRounds; round++ {
		execPlan, err := engine.CompilePlan(ctx, plan)
		if err != nil {
			log.Fatalf("CompilePlan: %v", err)
		}

		fmt.Printf("\n== executing %s (round %d) ==\n", execPlan.PlanID, round)
		scheduler := &runtime.LayeredScheduler{
			Log:  execLog,
			Skip: completed,
			Approval: func(n planner.ExecutableNode) bool {
				fmt.Printf("  [approval] auto-approving %s (%s, risk=%s)\n", n.ID, n.Name, n.Risk)
				return true
			},
		}
		report, err := scheduler.RunWithReport(ctx, execPlan, executor, sink)
		if err != nil {
			log.Fatalf("scheduler: %v", err)
		}
		for id, st := range report.Statuses {
			if st == planner.NodeStatusSucceeded {
				completed[id] = true
			}
		}
		if report.Completed() {
			fmt.Println("\nall nodes succeeded")
			break
		}
		if round == maxReplanRounds {
			fmt.Printf("\ngiving up after %d rounds; failed nodes: %v\n", round, report.Failed)
			break
		}

		// --- dynamic replanning: feed failures back into the planner --------
		fmt.Println("\n== replanning after failure ==")
		pc.CurrentState = stateFromReport(plan.ID, report)
		pc.Artifacts = append(pc.Artifacts, report.Artifacts...)

		patched := false
		for _, nodeID := range report.Failed {
			res := report.Results[nodeID]
			patch, err := engine.HandleEvent(ctx, pc, planner.Event{
				Type: planner.EventNodeFailed, NodeID: nodeID, Message: res.Message,
				Payload: map[string]string{"attempts": strconv.Itoa(maxAttempts(plan, nodeID))},
			})
			if err != nil {
				log.Fatalf("HandleEvent: %v", err)
			}
			if patch == nil {
				continue
			}
			fmt.Printf("patch %s: %s (%d op(s))\n", patch.ID, patch.Reason, len(patch.Ops))
			plan, err = engine.ApplyPatch(ctx, patch.PlanID, *patch)
			if err != nil {
				log.Fatalf("ApplyPatch: %v", err)
			}
			patched = true
			break // one patch per round; the next compile picks it up
		}
		if !patched {
			fmt.Println("planner proposed no patch; stopping")
			break
		}
	}

	// --- run report ----------------------------------------------------------
	fmt.Println("\n== execution log ==")
	fmt.Print(execLog.Summary())

	fmt.Println("== memories ==")
	memories, _ := memMgr.Store().List(ctx, memory.Filter{})
	if len(memories) == 0 {
		fmt.Println("(none recorded)")
	}
	for _, m := range memories {
		fmt.Printf("  [%s] %s\n", m.Type, m.Content)
	}
}

func stateFromReport(planID string, report runtime.RunReport) planner.TaskState {
	state := planner.TaskState{
		Status:       planner.TaskStatusRunning,
		ActivePlanID: planID,
		NodeStatuses: report.Statuses,
		NodeAttempts: map[string]int{},
		Artifacts:    report.Artifacts,
	}
	for _, id := range report.Failed {
		state.NodeAttempts[id] = 1 << 30 // retries exhausted at the runtime level
	}
	return state
}

func maxAttempts(plan *planner.Plan, nodeID string) int {
	if n := plan.NodeByID(nodeID); n != nil && n.Retry.MaxAttempts > 0 {
		return n.Retry.MaxAttempts
	}
	return planner.DefaultRetryPolicy().MaxAttempts
}

func printPlan(p *planner.Plan) {
	fmt.Printf("plan %s  version=%d  status=%s\n", p.ID, p.Version, p.Status)
	fmt.Printf("goal: %s\n", p.Goal)
	for _, a := range p.Assumptions {
		fmt.Printf("assumption: %s\n", a)
	}
	fmt.Println("nodes:")
	for _, n := range p.Nodes {
		approval := ""
		if n.RequiresApproval {
			approval = "  [approval required]"
		}
		fmt.Printf("  %-4s %-45s cap=%-11s risk=%-8s tool=%-14s%s\n",
			n.ID, truncate(n.Name, 45), n.Capability, n.Risk, n.AssignedTool, approval)
	}
	fmt.Println("edges:")
	for _, e := range p.Edges {
		fmt.Printf("  %s -> %s  (%s: %s)\n", e.From, e.To, e.Kind, e.Reason)
	}
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

// consoleLogger adapts stdout to planner.Logger.
type consoleLogger struct{}

func (consoleLogger) Debugf(format string, args ...any) {
	fmt.Printf("  [debug] "+format+"\n", args...)
}
func (consoleLogger) Infof(format string, args ...any) { fmt.Printf("  [info]  "+format+"\n", args...) }
func (consoleLogger) Warnf(format string, args ...any) { fmt.Printf("  [warn]  "+format+"\n", args...) }
func (consoleLogger) Errorf(format string, args ...any) {
	fmt.Printf("  [error] "+format+"\n", args...)
}
