// Package store collects storage backends for the orchestrator.
//
// The canonical in-memory PlanStore lives with the planner
// (planner.NewInMemoryPlanStore) so the engine has a dependency-free default.
// This package is the mount point for persistent implementations (SQL, KV,
// object storage, ...): implement planner.PlanStore here and inject it with
// planner.WithStore.
package store

import "agentorchestra/internal/planner"

// PlanStore re-exports the planner's storage contract so backends implemented
// in this package can be referenced without importing the planner for the
// interface name alone.
type PlanStore = planner.PlanStore

// NewInMemoryPlanStore returns the default in-memory implementation. Suitable
// for tests, examples and single-process deployments; plans do not survive a
// restart.
func NewInMemoryPlanStore() PlanStore { return planner.NewInMemoryPlanStore() }
