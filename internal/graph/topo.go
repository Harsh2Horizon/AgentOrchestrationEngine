package graph

// TopoSort returns a deterministic topological order (Kahn's algorithm, ties
// broken by node insertion order). It returns ErrCycle if no order exists.
func TopoSort(d *DAG) ([]string, error) {
	layers, err := Layers(d)
	if err != nil {
		return nil, err
	}
	order := make([]string, 0, d.Len())
	for _, layer := range layers {
		order = append(order, layer...)
	}
	return order, nil
}

// Layers groups nodes into topological levels: every node in layer i depends
// only on nodes in layers < i. Nodes within a layer are mutually independent
// and may run in parallel. Output is deterministic (insertion order within
// each layer). It returns ErrCycle if the graph is not a DAG.
func Layers(d *DAG) ([][]string, error) {
	indeg := make(map[string]int, d.Len())
	for _, id := range d.order {
		indeg[id] = len(d.in[id])
	}

	var frontier []string
	for _, id := range d.order {
		if indeg[id] == 0 {
			frontier = append(frontier, id)
		}
	}

	var layers [][]string
	seen := 0
	for len(frontier) > 0 {
		layers = append(layers, frontier)
		seen += len(frontier)

		ready := make(map[string]bool)
		for _, id := range frontier {
			for _, succ := range d.out[id] {
				indeg[succ]--
				if indeg[succ] == 0 {
					ready[succ] = true
				}
			}
		}
		var next []string
		for _, id := range d.order { // scan in insertion order to stay deterministic
			if ready[id] {
				next = append(next, id)
			}
		}
		frontier = next
	}

	if seen != d.Len() {
		return nil, ErrCycle
	}
	return layers, nil
}
