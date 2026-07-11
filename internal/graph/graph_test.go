package graph

import (
	"errors"
	"reflect"
	"testing"
)

func buildDAG(t *testing.T, nodes []string, edges [][2]string) *DAG {
	t.Helper()
	d := New()
	for _, n := range nodes {
		if err := d.AddNode(n); err != nil {
			t.Fatalf("AddNode(%q): %v", n, err)
		}
	}
	for _, e := range edges {
		if err := d.AddEdge(e[0], e[1]); err != nil {
			t.Fatalf("AddEdge(%q, %q): %v", e[0], e[1], err)
		}
	}
	return d
}

func TestTopoSortDiamond(t *testing.T) {
	d := buildDAG(t,
		[]string{"a", "b", "c", "d"},
		[][2]string{{"a", "b"}, {"a", "c"}, {"b", "d"}, {"c", "d"}},
	)

	order, err := TopoSort(d)
	if err != nil {
		t.Fatalf("TopoSort: %v", err)
	}
	want := []string{"a", "b", "c", "d"}
	if !reflect.DeepEqual(order, want) {
		t.Errorf("order = %v, want %v", order, want)
	}

	layers, err := Layers(d)
	if err != nil {
		t.Fatalf("Layers: %v", err)
	}
	wantLayers := [][]string{{"a"}, {"b", "c"}, {"d"}}
	if !reflect.DeepEqual(layers, wantLayers) {
		t.Errorf("layers = %v, want %v", layers, wantLayers)
	}
}

func TestCycleDetection(t *testing.T) {
	d := buildDAG(t,
		[]string{"a", "b", "c"},
		[][2]string{{"a", "b"}, {"b", "c"}, {"c", "a"}},
	)

	if _, err := TopoSort(d); !errors.Is(err, ErrCycle) {
		t.Errorf("TopoSort error = %v, want ErrCycle", err)
	}

	cycle := FindCycle(d)
	if cycle == nil {
		t.Fatal("FindCycle returned nil for a cyclic graph")
	}
	if cycle[0] != cycle[len(cycle)-1] {
		t.Errorf("cycle %v does not close (first != last)", cycle)
	}
	if len(cycle) != 4 { // a -> b -> c -> a is 4 entries with the closure
		t.Errorf("cycle %v has length %d, want 4", cycle, len(cycle))
	}
}

func TestFindCycleAcyclic(t *testing.T) {
	d := buildDAG(t, []string{"a", "b"}, [][2]string{{"a", "b"}})
	if cycle := FindCycle(d); cycle != nil {
		t.Errorf("FindCycle = %v, want nil", cycle)
	}
}

func TestAddEdgeErrors(t *testing.T) {
	d := buildDAG(t, []string{"a"}, nil)

	if err := d.AddEdge("a", "a"); !errors.Is(err, ErrSelfLoop) {
		t.Errorf("self loop error = %v, want ErrSelfLoop", err)
	}
	if err := d.AddEdge("a", "ghost"); !errors.Is(err, ErrUnknownNode) {
		t.Errorf("unknown node error = %v, want ErrUnknownNode", err)
	}
	if err := d.AddNode("a"); !errors.Is(err, ErrDuplicateNode) {
		t.Errorf("duplicate node error = %v, want ErrDuplicateNode", err)
	}
}

func TestDuplicateEdgeIgnored(t *testing.T) {
	d := buildDAG(t, []string{"a", "b"}, [][2]string{{"a", "b"}, {"a", "b"}})
	if got := d.Out("a"); len(got) != 1 {
		t.Errorf("Out(a) = %v, want exactly one edge", got)
	}
}
