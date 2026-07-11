package planner

import (
	"context"
	"fmt"
)

// ClarificationGate decides whether planning may proceed with recorded
// assumptions or must stop and ask the user. Deterministic engine stage: the
// spec (from the reasoning layer) surfaces open questions; the gate applies
// policy about which of them are tolerable to assume away.
type ClarificationGate interface {
	Evaluate(ctx context.Context, pc PlanningContext, spec *TaskSpec) (ClarificationDecision, error)
}

type ClarificationDecision struct {
	NeedsClarification bool
	Questions          []string // what to ask the user
	Assumptions        []string // assumptions adopted in order to proceed
}

// ThresholdClarificationGate proceeds when the open questions are few enough
// to cover with explicit assumptions. A ConstraintNoAssumptions constraint in
// the planning context makes it always ask.
type ThresholdClarificationGate struct {
	MaxOpenQuestions int
}

var _ ClarificationGate = (*ThresholdClarificationGate)(nil)

func NewThresholdClarificationGate() *ThresholdClarificationGate {
	return &ThresholdClarificationGate{MaxOpenQuestions: 2}
}

func (g *ThresholdClarificationGate) Evaluate(_ context.Context, pc PlanningContext, spec *TaskSpec) (ClarificationDecision, error) {
	questions := spec.ClarificationQuestions
	if len(questions) == 0 {
		return ClarificationDecision{}, nil
	}
	if hasConstraint(pc.Constraints, ConstraintNoAssumptions) || len(questions) > g.MaxOpenQuestions {
		return ClarificationDecision{
			NeedsClarification: true,
			Questions:          append([]string(nil), questions...),
		}, nil
	}
	dec := ClarificationDecision{}
	for _, q := range questions {
		dec.Assumptions = append(dec.Assumptions,
			fmt.Sprintf("Proceeding despite open question %q with a reasonable default; flag for user review.", q))
	}
	return dec, nil
}
