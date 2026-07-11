// Package graph provides a minimal directed-graph toolkit used by the planner
// to validate and compile plans. It is deliberately generic: nodes are opaque
// string IDs, so any layer can use it without importing planner types.
//
// Acyclicity is not enforced on insertion; callers run FindCycle, TopoSort or
// Layers to check it. All iteration is deterministic (insertion order), which
// keeps plan compilation reproducible.
package graph

import (
	"errors"
	"fmt"
)

var (
	ErrDuplicateNode = errors.New("graph: duplicate node")
	ErrUnknownNode   = errors.New("graph: unknown node")
	ErrSelfLoop      = errors.New("graph: self loop")
	ErrCycle         = errors.New("graph: cycle detected")
)

// DAG is a mutable directed graph with deterministic iteration order.
type DAG struct {
	order []string            // node IDs in insertion order
	index map[string]int      // node ID -> insertion index
	out   map[string][]string // adjacency: from -> to
	in    map[string][]string // reverse adjacency: to -> from
	edges map[string]struct{} // dedupe key "from\x00to"
}

func New() *DAG {
	return &DAG{
		index: make(map[string]int),
		out:   make(map[string][]string),
		in:    make(map[string][]string),
		edges: make(map[string]struct{}),
	}
}

func (d *DAG) AddNode(id string) error {
	if _, ok := d.index[id]; ok {
		return fmt.Errorf("%w: %q", ErrDuplicateNode, id)
	}
	d.index[id] = len(d.order)
	d.order = append(d.order, id)
	return nil
}

func (d *DAG) HasNode(id string) bool {
	_, ok := d.index[id]
	return ok
}

// AddEdge adds from -> to. Both endpoints must exist. Duplicate edges are
// ignored so callers can wire edges from multiple heuristics safely.
func (d *DAG) AddEdge(from, to string) error {
	if from == to {
		return fmt.Errorf("%w: %q", ErrSelfLoop, from)
	}
	if !d.HasNode(from) {
		return fmt.Errorf("%w: %q", ErrUnknownNode, from)
	}
	if !d.HasNode(to) {
		return fmt.Errorf("%w: %q", ErrUnknownNode, to)
	}
	key := from + "\x00" + to
	if _, ok := d.edges[key]; ok {
		return nil
	}
	d.edges[key] = struct{}{}
	d.out[from] = append(d.out[from], to)
	d.in[to] = append(d.in[to], from)
	return nil
}

// Nodes returns node IDs in insertion order.
func (d *DAG) Nodes() []string { return append([]string(nil), d.order...) }

// Out returns the direct successors of id.
func (d *DAG) Out(id string) []string { return append([]string(nil), d.out[id]...) }

// In returns the direct predecessors of id.
func (d *DAG) In(id string) []string { return append([]string(nil), d.in[id]...) }

func (d *DAG) InDegree(id string) int { return len(d.in[id]) }

func (d *DAG) Len() int { return len(d.order) }
