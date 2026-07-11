package graph

// FindCycle returns one cycle as a node path whose first and last elements
// are equal, or nil if the graph is acyclic. Deterministic: DFS in insertion
// order.
func FindCycle(d *DAG) []string {
	const (
		white = iota // unvisited
		grey         // on the current DFS stack
		black        // fully explored
	)
	color := make(map[string]int, d.Len())
	parent := make(map[string]string, d.Len())

	var cycle []string
	var dfs func(id string) bool
	dfs = func(id string) bool {
		color[id] = grey
		for _, succ := range d.out[id] {
			switch color[succ] {
			case white:
				parent[succ] = id
				if dfs(succ) {
					return true
				}
			case grey:
				// Back edge id -> succ closes the cycle succ -> ... -> id -> succ.
				path := []string{succ}
				for cur := id; ; cur = parent[cur] {
					path = append(path, cur)
					if cur == succ {
						break
					}
				}
				for i, j := 0, len(path)-1; i < j; i, j = i+1, j-1 {
					path[i], path[j] = path[j], path[i]
				}
				cycle = path
				return true
			}
		}
		color[id] = black
		return false
	}

	for _, id := range d.order {
		if color[id] == white && dfs(id) {
			return cycle
		}
	}
	return nil
}
