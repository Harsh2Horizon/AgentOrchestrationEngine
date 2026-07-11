# agent_orchetra — Planner module

A production-grade planner for a generic agent-orchestration framework. It
converts **user goal + task state + tool/agent capabilities + policies + past
events** into a **clean, validated, versioned, executable DAG** — and keeps
that DAG current while the runtime executes it.

```
User Goal
  └─▶ TaskSpecifier ──▶ ClarificationGate ──▶ Decomposer ──▶ DependencyBuilder   (reasoning layer)
                                                                    │
      CapabilityResolver ◀──────────────────────────────────────────┘
  └─▶ PolicyChecker ──▶ PlanValidator ──▶ versioned Plan ──▶ PlanCompiler ──▶ ExecutablePlan
                                                                    │
      Runtime executes ──▶ Events ──▶ Engine.HandleEvent ──▶ Replanner ──▶ PlanPatch ──▶ ApplyPatch ──▶ next version
```

## The one architectural rule

**PlannerAgent and Engine are separate.**

| | `PlannerAgent` (reasoning) | `Engine` (deterministic) |
|---|---|---|
| Role | *proposes* specs, decompositions, replans | *decides* what is valid and commits it |
| May be | LLM-backed or heuristic | always deterministic |
| Executes tools? | never | never (it emits DAGs for a runtime) |
| Trust model | output is untrusted input | normalizes, resolves, policy-checks, validates everything |

An LLM-backed agent implements the three-method `PlannerAgent` interface
(`ProposeSpec`, `ProposePlan`, `ProposeReplan`) by prompting for structured
output. The shipped `HeuristicPlannerAgent` is fully deterministic, so the
whole pipeline works — and is testable — without any model.

## Package layout

```
internal/planner    the module itself
  types.go            all domain types (PlanningContext, Plan, Node, Edge, PlanPatch, …)
  agent.go            PlannerAgent interface + HeuristicPlannerAgent (reasoning layer)
  engine.go           Engine: public API, versioning, patch application, event handling
  specifier.go        TaskSpecifier      — goal ➜ structured TaskSpec
  clarification.go    ClarificationGate  — ask the user vs. proceed with assumptions
  decomposer.go       Decomposer         — spec ➜ plan nodes (keyword ➜ capability rules)
  dependency_builder.go DependencyBuilder — data-flow edges + sequential fallback
  capability_resolver.go CapabilityResolver — cheapest capable tool + agent per node
  policy_checker.go   PolicyChecker      — deny / require-approval / budget rules
  validator.go        PlanValidator      — structural + catalog-aware validation
  compiler.go         PlanCompiler       — plan ➜ ExecutablePlan (topo order + layers)
  replanner.go        Replanner          — failure/resource/goal-change patches
  store.go            PlanStore interface + InMemoryPlanStore (default)
  events.go           event types, Logger, monitoring Hooks
  errors.go           sentinel errors, ValidationError (issue codes), typed errors
internal/graph      generic string-ID DAG: insertion-ordered, TopoSort, Layers, FindCycle
internal/store      mount point for persistent PlanStores; EventBus; artifact store
internal/tools      tool schema/registry ➜ []ToolCapability; policy builders
internal/agents     agent capability registry ➜ []AgentCapability
internal/runtime    interface sketches only: the planner⇄executor contract
examples/           end-to-end walkthrough (go run ./examples)
```

## Public API (on `planner.Engine`)

```go
CreatePlan(ctx, PlanningContext) (*Plan, error)            // full pipeline ➜ stored version N+1
Replan(ctx, PlanningContext, ReplanRequest) (*PlanPatch, error) // validated patch proposal (not applied)
ApplyPatch(ctx, planID string, patch PlanPatch) (*Plan, error)  // patch ➜ stored version N+1
CompilePlan(ctx, *Plan) (*ExecutablePlan, error)           // validated plan ➜ runtime DAG
ValidatePlan(ctx, *Plan) error                             // structural invariants
ValidatePlanInContext(ctx, PlanningContext, *Plan) error   // + catalog/budget/policy checks
HandleEvent(ctx, PlanningContext, Event) (*PlanPatch, error) // runtime/user feedback ➜ maybe a patch
```

Typed failure modes: `*ClarificationNeededError` (gate wants user input),
`*PolicyViolationError` (deny policy or budget), `*ValidationError` (issue
codes like `cycle`, `missing_dependency`, `missing_executor`,
`approval_missing`), `ErrVersionConflict` (stale patch).

## Design decisions worth knowing

- **Versioning is copy-on-write.** Plans are immutable once stored; a patch
  produces version N+1 and marks N `superseded`. `PlanPatch.BaseVersion` makes
  stale patches fail with `ErrVersionConflict` instead of clobbering.
- **Replan proposes, ApplyPatch commits.** `Replan` dry-run-applies the
  proposal, re-resolves capabilities, re-applies policies, validates the
  result, and *enriches the patch* with that deterministic resolution so the
  stored patch is self-contained. The caller (orchestrator/user) decides when
  to apply — the planner never swaps a plan under a running executor.
- **Approvals are gates, not blockers.** The policy checker flags risky nodes
  (`RequiresApproval`); the validator refuses plans where a high-risk node
  lacks the flag; the compiler emits `ApprovalGate: true` so the *runtime*
  pauses there. The planner itself never waits.
- **Validation collects, not fail-fast.** One `ValidationError` carries every
  issue found, so an LLM (or human) can repair all of them in one round trip.
- **Everything is deterministic** given the same inputs: stable node IDs,
  insertion-ordered graph traversal, cost-then-name tie-breaking in the
  resolver, injectable clock (`WithClock`) for tests.
- **Generic by construction.** Nodes carry capability *tags* ("research",
  "execution", …) matched against tool/agent catalogs; the keyword ➜ tag rules
  in the decomposer are data (`DefaultCapabilityRules`) you can swap per
  deployment. Nothing assumes coding tasks.

## Usage

```go
engine := planner.NewEngine()                       // deterministic defaults
// or: planner.NewEngine(planner.WithAgent(myLLMAgent), planner.WithStore(pgStore),
//                        planner.WithHooks(planner.Hooks{OnEvent: bus.Publish}))

plan, err := engine.CreatePlan(ctx, pc)             // pc: goal, catalogs, budget, policies
exec, err := engine.CompilePlan(ctx, plan)          // hand exec to the runtime

// runtime reports back:
patch, err := engine.HandleEvent(ctx, pc, planner.Event{Type: planner.EventNodeFailed, NodeID: "n3"})
if patch != nil {
    plan, err = engine.ApplyPatch(ctx, plan.ID, *patch)  // version N+1
    exec, err = engine.CompilePlan(ctx, plan)            // swap in at the next layer boundary
}
```

Run the full walkthrough: `go run ./examples` · Tests: `go test ./...`

## Connecting a runtime executor later

The contract is sketched in `internal/runtime` (interfaces only, one-way
dependency runtime ➜ planner):

1. **Scheduler** walks `ExecutablePlan.Layers`; nodes within a layer can run
   in parallel; a node runs when all `DependsOn` have succeeded. Nodes with
   `ApprovalGate` park in `awaiting_approval` until an approval event arrives.
2. **Executor** dispatches one node via its compiled `AgentID`/`ToolName`
   binding and returns artifacts + cost.
3. The scheduler enforces each node's `RetryPolicy` locally. Only when the
   retry budget is exhausted does it emit `node.failed` — attempts before
   that are invisible to the planner by design.
4. Every transition becomes a `planner.Event` fed into `Engine.HandleEvent`.
   That call is also how *user* input stays live mid-execution: a
   `user.goal_changed` event yields a goal-change patch that preserves
   already-succeeded nodes.
5. When `HandleEvent` returns a patch, the orchestrator applies it at a safe
   point (typically a layer boundary), recompiles, and resumes with plan
   version N+1. `TaskState` (node statuses/attempts) travels in the
   `PlanningContext` snapshot, so the planner stays free of live runtime
   state.

Persistence follows the same seam: implement `planner.PlanStore` over SQL/KV
in `internal/store` and inject it with `planner.WithStore`.
