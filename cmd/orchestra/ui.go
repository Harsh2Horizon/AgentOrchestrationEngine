package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"agentorchestra/internal/orchestrator"
	"agentorchestra/internal/planner"
)

// ---------------------------------------------------------------------------
// ANSI styling
// ---------------------------------------------------------------------------

var colorEnabled = func() bool {
	if os.Getenv("NO_COLOR") != "" {
		return false
	}
	info, err := os.Stdout.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}()

func paint(code, s string) string {
	if !colorEnabled || s == "" {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

func dim(s string) string     { return paint("2", s) }
func red(s string) string     { return paint("31", s) }
func green(s string) string   { return paint("32", s) }
func yellow(s string) string  { return paint("33", s) }
func magenta(s string) string { return paint("35", s) }
func cyan(s string) string    { return paint("36", s) }
func bold(s string) string    { return paint("1", s) }

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------

type uiOptions struct {
	Workspace string
	Model     string
	Provider  string
	Debug     bool
}

type ui struct {
	session *orchestrator.Session
	opts    uiOptions

	printMu   sync.Mutex
	approvals []*orchestrator.ApprovalRequest // FIFO of pending decisions
	apprMu    sync.Mutex

	quit chan struct{}
	once sync.Once
}

func newUI(session *orchestrator.Session, opts uiOptions) *ui {
	return &ui{session: session, opts: opts, quit: make(chan struct{})}
}

func (u *ui) submitInitial(goal string) {
	if err := u.session.Submit(goal); err != nil {
		u.println(red("error: " + err.Error()))
	}
}

func (u *ui) run() {
	u.banner()
	go u.renderLoop()
	u.inputLoop()
}

func (u *ui) close() { u.once.Do(func() { close(u.quit) }) }

func (u *ui) banner() {
	fmt.Println(bold("orchestra") + dim(" — agentic coding orchestrator"))
	fmt.Printf("%s %s  %s %s\n", dim("model:"), u.opts.Model+dim(" via "+u.opts.Provider), dim("workspace:"), u.opts.Workspace)
	if _, _, limit := u.session.TokenUsage(); limit > 0 {
		fmt.Printf("%s %s tokens\n", dim("budget:"), formatInt(limit))
	}
	fmt.Println(dim("type a goal to start · keep typing while it runs to steer · /help for commands"))
	fmt.Println()
}

// ---------------------------------------------------------------------------
// Rendering (session updates -> terminal)
// ---------------------------------------------------------------------------

func (u *ui) renderLoop() {
	for {
		select {
		case <-u.quit:
			return
		case up := <-u.session.Updates():
			u.render(up)
		}
	}
}

func (u *ui) render(up orchestrator.Update) {
	stamp := dim(up.Time.Format("15:04:05"))
	switch up.Kind {
	case orchestrator.UpdateDebug:
		if u.opts.Debug {
			u.println(stamp + " " + dim(up.Text))
		}
	case orchestrator.UpdateInfo:
		u.println(stamp + " " + up.Text)
	case orchestrator.UpdateWarn:
		u.println(stamp + " " + yellow(up.Text))
	case orchestrator.UpdateError:
		u.println(stamp + " " + red(up.Text))

	case orchestrator.UpdatePlan:
		u.println(stamp + " " + magenta(up.Text))
	case orchestrator.UpdatePatch:
		u.println(stamp + " " + magenta("⟳ "+up.Text))

	case orchestrator.UpdateQuestion:
		u.println(stamp + " " + yellow(bold("the planner has questions — answer on the prompt line:")))
		for _, q := range up.Questions {
			u.println("    " + yellow("? "+q))
		}

	case orchestrator.UpdateNodeStarted:
		u.println(stamp + " " + cyan("▶ "+up.NodeID+" started") + dim(" — "+up.Text))
	case orchestrator.UpdateNodeSucceeded:
		u.println(stamp + " " + green("✔ "+up.NodeID+" succeeded") + dim(oneLine(up.Text)))
	case orchestrator.UpdateNodeFailed:
		u.println(stamp + " " + red("✖ "+up.NodeID+" failed") + dim(oneLine(up.Text)))
	case orchestrator.UpdateNodeBlocked:
		u.println(stamp + " " + red("⊘ "+up.NodeID+" blocked") + dim(oneLine(up.Text)))

	case orchestrator.UpdateApproval:
		u.apprMu.Lock()
		u.approvals = append(u.approvals, up.Approval)
		queued := len(u.approvals)
		u.apprMu.Unlock()
		u.println(stamp + " " + yellow(bold("⏸ approval needed: ")) + yellow(up.Text))
		if queued == 1 {
			u.println("    " + yellow("approve? type y or n"))
		} else {
			u.println("    " + yellow(fmt.Sprintf("(%d approvals queued — answered in order)", queued)))
		}

	case orchestrator.UpdateRunFinished:
		verdict := green(bold("run finished ✔"))
		if !up.Ok {
			verdict = red(bold("run finished ✖"))
		}
		u.println(stamp + " " + verdict + "  " + dim(up.Text))
		u.println(dim("type a new goal, or /log /dag /tokens to inspect"))
	}
}

// println writes a full line, clearing the prompt line first and redrawing
// the prompt after, so live output and typing coexist.
func (u *ui) println(line string) {
	u.printMu.Lock()
	defer u.printMu.Unlock()
	if colorEnabled {
		fmt.Print("\r\x1b[2K")
	}
	fmt.Println(line)
	u.drawPromptLocked()
}

func (u *ui) drawPromptLocked() {
	if !colorEnabled {
		return
	}
	fmt.Print(u.prompt())
}

func (u *ui) prompt() string {
	u.apprMu.Lock()
	pending := len(u.approvals)
	u.apprMu.Unlock()
	if pending > 0 {
		return yellow("approve? (y/n) ❯ ")
	}
	switch u.session.Phase() {
	case orchestrator.PhaseIdle:
		return green("❯ ")
	case orchestrator.PhaseAwaitingAnswer:
		return yellow("answer ❯ ")
	default:
		return cyan("❯ ")
	}
}

// ---------------------------------------------------------------------------
// Input handling
// ---------------------------------------------------------------------------

func (u *ui) inputLoop() {
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	u.printMu.Lock()
	u.drawPromptLocked()
	u.printMu.Unlock()

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			u.printMu.Lock()
			u.drawPromptLocked()
			u.printMu.Unlock()
			continue
		}
		if u.handle(line) {
			break
		}
		u.printMu.Lock()
		u.drawPromptLocked()
		u.printMu.Unlock()
	}
	u.close()
	u.session.Stop()
}

// handle processes one input line; returns true to exit the CLI.
func (u *ui) handle(line string) bool {
	// Pending approvals capture y/n first.
	if u.answerApproval(line) {
		return false
	}
	if strings.HasPrefix(line, "/") {
		return u.command(line)
	}

	switch u.session.Phase() {
	case orchestrator.PhaseIdle:
		if err := u.session.Submit(line); err != nil {
			u.println(red("error: " + err.Error()))
		}
	default:
		if err := u.session.Steer(line); err != nil {
			u.println(red("error: " + err.Error()))
		}
	}
	return false
}

func (u *ui) answerApproval(line string) bool {
	var verdict, ok bool
	switch strings.ToLower(line) {
	case "y", "yes", "approve":
		verdict, ok = true, true
	case "n", "no", "deny":
		verdict, ok = false, true
	}
	if !ok {
		return false
	}
	u.apprMu.Lock()
	if len(u.approvals) == 0 {
		u.apprMu.Unlock()
		u.println(dim("nothing awaiting approval"))
		return true
	}
	req := u.approvals[0]
	u.approvals = u.approvals[1:]
	remaining := len(u.approvals)
	u.apprMu.Unlock()

	req.Respond(verdict)
	if verdict {
		u.println(green("approved " + req.Node.ID))
	} else {
		u.println(red("denied " + req.Node.ID))
	}
	if remaining > 0 {
		u.println(yellow(fmt.Sprintf("%d approval(s) still pending — next: answer y or n", remaining)))
	}
	return true
}

func (u *ui) command(line string) bool {
	fields := strings.Fields(line)
	cmd, args := fields[0], fields[1:]
	switch cmd {
	case "/help", "/h":
		u.help()
	case "/status", "/st":
		u.status()
	case "/dag", "/plan":
		u.dag()
	case "/log":
		u.printBlock(u.session.ExecutionSummary())
	case "/tokens", "/t":
		u.tokens()
	case "/limit":
		u.limit(args)
	case "/replan":
		reason := strings.TrimSpace(strings.TrimPrefix(line, "/replan"))
		if err := u.session.RequestReplan(reason); err != nil {
			u.println(red("error: " + err.Error()))
		}
	case "/auto":
		u.autoApprove(args)
	case "/memories", "/mem":
		u.memories()
	case "/stop":
		u.session.Stop()
		u.println(yellow("stopping the current run"))
	case "/quit", "/q", "/exit":
		u.println(dim("bye"))
		return true
	default:
		u.println(red("unknown command " + cmd + " — /help lists commands"))
	}
	return false
}

func (u *ui) help() {
	u.printBlock(strings.Join([]string{
		bold("input"),
		"  <text>            new goal when idle · steering instruction while running · answer when the planner asks",
		"  y / n             approve or deny the pending sensitive action",
		bold("inspection"),
		"  /status           phase, plan version, tokens, pending approvals",
		"  /dag              the execution DAG with live node statuses",
		"  /log              full per-node execution log (tools, attempts, durations)",
		"  /tokens           tokens used so far, per node, and the budget",
		"  /memories         what the agent remembers so far",
		bold("control"),
		"  /replan [reason]  revise the remaining DAG at the next round boundary",
		"  /limit <n|off>    set or clear the max-token budget",
		"  /auto [on|off]    toggle auto-approval of sensitive actions",
		"  /stop             cancel the current run (session stays alive)",
		"  /quit             exit",
	}, "\n"))
}

func (u *ui) status() {
	used, requests, limit := u.session.TokenUsage()
	var b strings.Builder
	fmt.Fprintf(&b, "phase: %s\n", bold(u.session.Phase().String()))
	if goal := u.session.Goal(); goal != "" {
		fmt.Fprintf(&b, "goal:  %s\n", goal)
	}
	if plan := u.session.Plan(); plan != nil {
		fmt.Fprintf(&b, "plan:  %s (v%d, %d nodes)\n", plan.ID, plan.Version, len(plan.Nodes))
	}
	fmt.Fprintf(&b, "tokens: %s used over %d requests", formatInt(used.InputTokens+used.OutputTokens), requests)
	if limit > 0 {
		fmt.Fprintf(&b, " · limit %s", formatInt(limit))
	}
	b.WriteString("\n")
	if n := u.session.PendingApprovals(); n > 0 {
		fmt.Fprintf(&b, "%s\n", yellow(fmt.Sprintf("pending approvals: %d", n)))
	}
	fmt.Fprintf(&b, "auto-approve: %v", u.session.AutoApprove())
	u.printBlock(b.String())
}

func (u *ui) dag() {
	view, ok := u.session.DAG()
	if !ok {
		u.println(dim("no plan compiled yet"))
		return
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s\n", bold(view.PlanID), dim(fmt.Sprintf("(v%d)", view.Version)))
	fmt.Fprintf(&b, "%s %s\n", dim("goal:"), view.Goal)
	for i, layer := range view.Layers {
		fmt.Fprintf(&b, "%s\n", dim(fmt.Sprintf("layer %d (parallel):", i)))
		ids := append([]string(nil), layer...)
		sort.Strings(ids)
		for _, id := range ids {
			n := view.Nodes[id]
			gate := ""
			if n.ApprovalGate {
				gate = yellow(" [gate]")
			}
			deps := ""
			if len(n.DependsOn) > 0 {
				deps = dim(" ⇐ " + strings.Join(n.DependsOn, ","))
			}
			fmt.Fprintf(&b, "  %s %-6s %-38s %s%s%s\n",
				statusGlyph(n.Status), n.ID, clip(n.Name, 38),
				dim(fmt.Sprintf("cap=%s risk=%s", n.Capability, n.Risk)), gate, deps)
		}
	}
	if len(view.Edges) > 0 {
		b.WriteString(dim("edges:") + "\n")
		for _, e := range view.Edges {
			fmt.Fprintf(&b, "  %s → %s %s\n", e.From, e.To, dim("("+string(e.Kind)+")"))
		}
	}
	u.printBlock(strings.TrimRight(b.String(), "\n"))
}

func (u *ui) tokens() {
	used, requests, limit := u.session.TokenUsage()
	total := used.InputTokens + used.OutputTokens
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s in / %s out (%s total) over %d model request(s)\n",
		bold("tokens:"), formatInt(used.InputTokens), formatInt(used.OutputTokens), formatInt(total), requests)
	if limit > 0 {
		remaining := limit - total
		if remaining < 0 {
			remaining = 0
		}
		bar := progressBar(float64(total)/float64(limit), 24)
		fmt.Fprintf(&b, "%s %s of %s (%s remaining) %s\n", bold("budget:"), formatInt(total), formatInt(limit), formatInt(remaining), bar)
	} else {
		b.WriteString(dim("no budget set — /limit <n> to cap the session") + "\n")
	}
	execs := u.session.NodeExecutions()
	if len(execs) > 0 {
		b.WriteString(dim("per node:") + "\n")
		for _, e := range execs {
			fmt.Fprintf(&b, "  %-6s %-30s %s\n", e.NodeID, clip(e.Name, 30),
				dim(fmt.Sprintf("%s in / %s out · %d tool call(s)", formatInt(e.Usage.InputTokens), formatInt(e.Usage.OutputTokens), len(e.ToolCalls))))
		}
	}
	u.printBlock(strings.TrimRight(b.String(), "\n"))
}

func (u *ui) limit(args []string) {
	if len(args) == 0 {
		_, _, limit := u.session.TokenUsage()
		if limit > 0 {
			u.println(fmt.Sprintf("current limit: %s tokens — /limit <n> to change, /limit off to remove", formatInt(limit)))
		} else {
			u.println("no limit set — /limit <n> to cap total tokens")
		}
		return
	}
	if strings.EqualFold(args[0], "off") || args[0] == "0" {
		u.session.SetTokenLimit(0)
		u.println("token limit removed")
		return
	}
	n, err := strconv.ParseInt(strings.ReplaceAll(args[0], ",", ""), 10, 64)
	if err != nil || n < 0 {
		u.println(red("usage: /limit <tokens> or /limit off"))
		return
	}
	u.session.SetTokenLimit(n)
	used, _, _ := u.session.TokenUsage()
	total := used.InputTokens + used.OutputTokens
	msg := fmt.Sprintf("token limit set to %s (%s already used)", formatInt(n), formatInt(total))
	if total >= n {
		msg += yellow(" — already exceeded; new model calls will be refused until raised")
	}
	u.println(msg)
}

func (u *ui) autoApprove(args []string) {
	if len(args) > 0 {
		switch strings.ToLower(args[0]) {
		case "on", "true", "yes":
			u.session.SetAutoApprove(true)
		case "off", "false", "no":
			u.session.SetAutoApprove(false)
		default:
			u.println(red("usage: /auto on|off"))
			return
		}
	} else {
		u.session.SetAutoApprove(!u.session.AutoApprove())
	}
	if u.session.AutoApprove() {
		u.println(yellow("auto-approve ON — sensitive actions run without asking"))
	} else {
		u.println("auto-approve off — sensitive actions prompt for y/n")
	}
}

func (u *ui) memories() {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	memories, err := u.session.Memories(ctx)
	if err != nil {
		u.println(red("error: " + err.Error()))
		return
	}
	if len(memories) == 0 {
		u.println(dim("no memories recorded yet"))
		return
	}
	var b strings.Builder
	for _, m := range memories {
		fmt.Fprintf(&b, "  %s %s\n", dim("["+string(m.Type)+"]"), m.Content)
	}
	u.printBlock(strings.TrimRight(b.String(), "\n"))
}

func (u *ui) printBlock(block string) {
	u.printMu.Lock()
	defer u.printMu.Unlock()
	if colorEnabled {
		fmt.Print("\r\x1b[2K")
	}
	fmt.Println(block)
	u.drawPromptLocked()
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

func statusGlyph(s planner.NodeStatus) string {
	switch s {
	case planner.NodeStatusSucceeded:
		return green("✔")
	case planner.NodeStatusFailed:
		return red("✖")
	case planner.NodeStatusRunning:
		return cyan("▶")
	case planner.NodeStatusAwaitingApproval:
		return yellow("⏸")
	case planner.NodeStatusBlocked:
		return red("⊘")
	case planner.NodeStatusSkipped:
		return dim("↷")
	default:
		return dim("○")
	}
}

func progressBar(frac float64, width int) string {
	if frac < 0 {
		frac = 0
	}
	if frac > 1 {
		frac = 1
	}
	filled := int(frac * float64(width))
	bar := strings.Repeat("█", filled) + strings.Repeat("░", width-filled)
	if frac >= 0.9 {
		return red(bar)
	}
	if frac >= 0.7 {
		return yellow(bar)
	}
	return dim(bar)
}

func formatInt(n int64) string {
	s := strconv.FormatInt(n, 10)
	if len(s) <= 3 {
		return s
	}
	var b strings.Builder
	lead := len(s) % 3
	if lead > 0 {
		b.WriteString(s[:lead])
	}
	for i := lead; i < len(s); i += 3 {
		if b.Len() > 0 {
			b.WriteString(",")
		}
		b.WriteString(s[i : i+3])
	}
	return b.String()
}

func oneLine(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i] + "…"
	}
	return " — " + clip(s, 100)
}

func clip(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}
