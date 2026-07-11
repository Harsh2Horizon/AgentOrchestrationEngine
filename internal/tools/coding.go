package tools

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"agentorchestra/internal/planner"
)

// Workspace scopes the coding tools to one directory tree. Every path a
// model supplies is resolved inside Root and rejected if it escapes; shell
// commands run with Root as the working directory.
type Workspace struct {
	Root           string
	CommandTimeout time.Duration // per run_command cap; default 2m
	MaxFileBytes   int64         // read cap; default 256 KiB
	MaxOutputBytes int           // command/grep output cap; default 48 KiB
}

func (w Workspace) commandTimeout() time.Duration {
	if w.CommandTimeout <= 0 {
		return 2 * time.Minute
	}
	return w.CommandTimeout
}

func (w Workspace) maxFileBytes() int64 {
	if w.MaxFileBytes <= 0 {
		return 256 << 10
	}
	return w.MaxFileBytes
}

func (w Workspace) maxOutputBytes() int {
	if w.MaxOutputBytes <= 0 {
		return 48 << 10
	}
	return w.MaxOutputBytes
}

// resolve jails a model-supplied path inside the workspace root. The path is
// untrusted input: relative segments are cleaned and the result must stay
// under Root.
func (w Workspace) resolve(p string) (string, error) {
	root, err := filepath.Abs(w.Root)
	if err != nil {
		return "", err
	}
	if p == "" || p == "." {
		return root, nil
	}
	candidate := p
	if !filepath.IsAbs(candidate) {
		candidate = filepath.Join(root, candidate)
	}
	candidate = filepath.Clean(candidate)
	rel, err := filepath.Rel(root, candidate)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path %q escapes the workspace root", p)
	}
	return candidate, nil
}

// RegisterCodingTools populates the registry with the toolset a coding agent
// needs: read/write/edit files, explore the tree, search, and run shell
// commands (tests, builds, git). Everything is scoped to the workspace.
func RegisterCodingTools(r *Registry, ws Workspace) error {
	regs := []Registration{
		{
			Schema: Schema{
				Name:         "read_file",
				Description:  "Read a file from the workspace. Returns the content with 1-based line numbers. Use offset/limit for large files.",
				Capabilities: []string{"coding", "read", "general"},
				Parameters: map[string]ParamSpec{
					"path":   {Type: "string", Description: "File path relative to the workspace root", Required: true},
					"offset": {Type: "number", Description: "1-based line to start from (default 1)"},
					"limit":  {Type: "number", Description: "Maximum number of lines to return (default 500)"},
				},
				Returns: "file content with line numbers",
			},
			Risk: planner.RiskLow, Available: true,
			Handler: func(_ context.Context, in map[string]any) (string, error) { return ws.readFile(in) },
		},
		{
			Schema: Schema{
				Name:         "write_file",
				Description:  "Create or overwrite a file in the workspace with the given content. Parent directories are created.",
				Capabilities: []string{"coding", "edit"},
				Parameters: map[string]ParamSpec{
					"path":    {Type: "string", Description: "File path relative to the workspace root", Required: true},
					"content": {Type: "string", Description: "Full file content to write", Required: true},
				},
				Returns: "confirmation with byte count",
			},
			Risk: planner.RiskMedium, SideEffects: true, Available: true,
			Handler: func(_ context.Context, in map[string]any) (string, error) { return ws.writeFile(in) },
		},
		{
			Schema: Schema{
				Name:         "edit_file",
				Description:  "Replace an exact string in a file. old_string must match exactly once unless replace_all is true. Read the file first.",
				Capabilities: []string{"coding", "edit"},
				Parameters: map[string]ParamSpec{
					"path":        {Type: "string", Description: "File path relative to the workspace root", Required: true},
					"old_string":  {Type: "string", Description: "Exact text to replace", Required: true},
					"new_string":  {Type: "string", Description: "Replacement text", Required: true},
					"replace_all": {Type: "boolean", Description: "Replace every occurrence (default false)"},
				},
				Returns: "confirmation with replacement count",
			},
			Risk: planner.RiskMedium, SideEffects: true, Available: true,
			Handler: func(_ context.Context, in map[string]any) (string, error) { return ws.editFile(in) },
		},
		{
			Schema: Schema{
				Name:         "list_dir",
				Description:  "List a directory in the workspace. Directories are suffixed with '/'.",
				Capabilities: []string{"coding", "explore", "general"},
				Parameters: map[string]ParamSpec{
					"path": {Type: "string", Description: "Directory path relative to the workspace root (default: root)"},
				},
				Returns: "one entry per line",
			},
			Risk: planner.RiskLow, Available: true,
			Handler: func(_ context.Context, in map[string]any) (string, error) { return ws.listDir(in) },
		},
		{
			Schema: Schema{
				Name:         "glob",
				Description:  "Find files matching a glob pattern (e.g. '**/*.go', 'src/*.ts') under the workspace root.",
				Capabilities: []string{"coding", "explore"},
				Parameters: map[string]ParamSpec{
					"pattern": {Type: "string", Description: "Glob pattern; '**' matches across directories", Required: true},
				},
				Returns: "matching paths, one per line",
			},
			Risk: planner.RiskLow, Available: true,
			Handler: func(_ context.Context, in map[string]any) (string, error) { return ws.glob(in) },
		},
		{
			Schema: Schema{
				Name:         "grep",
				Description:  "Search file contents with a Go regular expression. Returns path:line:text matches.",
				Capabilities: []string{"coding", "search"},
				Parameters: map[string]ParamSpec{
					"pattern": {Type: "string", Description: "Regular expression to search for", Required: true},
					"path":    {Type: "string", Description: "Directory to search under (default: workspace root)"},
					"glob":    {Type: "string", Description: "Only search files whose base name matches this glob (e.g. '*.go')"},
				},
				Returns: "matches as path:line:text, one per line",
			},
			Risk: planner.RiskLow, Available: true,
			Handler: func(_ context.Context, in map[string]any) (string, error) { return ws.grep(in) },
		},
		{
			Schema: Schema{
				Name:         "run_command",
				Description:  "Run a shell command in the workspace root (bash -c). Use for builds, tests, git, and package managers. Returns combined stdout/stderr and the exit code.",
				Capabilities: []string{"coding", "execution", "test", "general"},
				Parameters: map[string]ParamSpec{
					"command":         {Type: "string", Description: "The shell command to run", Required: true},
					"timeout_seconds": {Type: "number", Description: "Override the default timeout"},
				},
				Returns: "combined output plus exit status",
			},
			Risk: planner.RiskHigh, SideEffects: true, Available: true,
			Handler: func(ctx context.Context, in map[string]any) (string, error) { return ws.runCommand(ctx, in) },
		},
	}
	for _, reg := range regs {
		if err := r.Register(reg); err != nil {
			return err
		}
	}
	return nil
}

// --- handlers ---------------------------------------------------------------

func strArg(in map[string]any, key string) string {
	s, _ := in[key].(string)
	return s
}

func intArg(in map[string]any, key string, def int) int {
	switch v := in[key].(type) {
	case float64:
		return int(v)
	case int:
		return v
	default:
		return def
	}
}

func boolArg(in map[string]any, key string) bool {
	b, _ := in[key].(bool)
	return b
}

func (w Workspace) readFile(in map[string]any) (string, error) {
	path, err := w.resolve(strArg(in, "path"))
	if err != nil {
		return "", err
	}
	info, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if info.Size() > w.maxFileBytes() {
		return "", fmt.Errorf("file is %d bytes, over the %d byte read cap; use offset/limit or grep", info.Size(), w.maxFileBytes())
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	lines := strings.Split(string(raw), "\n")
	offset := intArg(in, "offset", 1)
	if offset < 1 {
		offset = 1
	}
	limit := intArg(in, "limit", 500)
	if offset > len(lines) {
		return "", fmt.Errorf("offset %d is past the end of the file (%d lines)", offset, len(lines))
	}
	end := offset - 1 + limit
	if end > len(lines) {
		end = len(lines)
	}
	var b strings.Builder
	for i := offset - 1; i < end; i++ {
		fmt.Fprintf(&b, "%d\t%s\n", i+1, lines[i])
	}
	if end < len(lines) {
		fmt.Fprintf(&b, "... (%d more lines)", len(lines)-end)
	}
	return b.String(), nil
}

func (w Workspace) writeFile(in map[string]any) (string, error) {
	path, err := w.resolve(strArg(in, "path"))
	if err != nil {
		return "", err
	}
	content := strArg(in, "content")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		return "", err
	}
	return fmt.Sprintf("wrote %d bytes to %s", len(content), strArg(in, "path")), nil
}

func (w Workspace) editFile(in map[string]any) (string, error) {
	path, err := w.resolve(strArg(in, "path"))
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	oldS, newS := strArg(in, "old_string"), strArg(in, "new_string")
	if oldS == "" {
		return "", fmt.Errorf("old_string must not be empty")
	}
	content := string(raw)
	count := strings.Count(content, oldS)
	switch {
	case count == 0:
		return "", fmt.Errorf("old_string not found in %s", strArg(in, "path"))
	case count > 1 && !boolArg(in, "replace_all"):
		return "", fmt.Errorf("old_string matches %d times; make it unique or set replace_all", count)
	}
	replaced := count
	if !boolArg(in, "replace_all") {
		replaced = 1
		content = strings.Replace(content, oldS, newS, 1)
	} else {
		content = strings.ReplaceAll(content, oldS, newS)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		return "", err
	}
	return fmt.Sprintf("replaced %d occurrence(s) in %s", replaced, strArg(in, "path")), nil
}

func (w Workspace) listDir(in map[string]any) (string, error) {
	path, err := w.resolve(strArg(in, "path"))
	if err != nil {
		return "", err
	}
	entries, err := os.ReadDir(path)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() {
			name += "/"
		}
		b.WriteString(name + "\n")
	}
	if b.Len() == 0 {
		return "(empty directory)", nil
	}
	return b.String(), nil
}

func (w Workspace) glob(in map[string]any) (string, error) {
	root, err := w.resolve("")
	if err != nil {
		return "", err
	}
	pattern := strArg(in, "pattern")
	if pattern == "" {
		return "", fmt.Errorf("pattern is required")
	}
	var matches []string
	err = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return nil // unreadable entries are skipped, not fatal
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "node_modules" {
				return filepath.SkipDir
			}
			return nil
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return nil
		}
		if globMatch(pattern, rel) {
			matches = append(matches, rel)
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	sort.Strings(matches)
	if len(matches) == 0 {
		return "(no matches)", nil
	}
	if len(matches) > 500 {
		matches = append(matches[:500], fmt.Sprintf("... (%d more)", len(matches)-500))
	}
	return strings.Join(matches, "\n"), nil
}

// globMatch supports '**' across separators on top of path.Match semantics.
func globMatch(pattern, rel string) bool {
	rel = filepath.ToSlash(rel)
	pattern = filepath.ToSlash(pattern)
	if !strings.Contains(pattern, "**") {
		ok, _ := filepath.Match(pattern, rel)
		if ok {
			return true
		}
		// Bare file patterns like "*.go" also match in subdirectories.
		ok, _ = filepath.Match(pattern, filepath.Base(rel))
		return ok && !strings.Contains(pattern, "/")
	}
	// Translate the glob into a regexp: ** -> .*, * -> [^/]*, ? -> [^/]
	var b strings.Builder
	b.WriteString("^")
	for i := 0; i < len(pattern); i++ {
		switch {
		case strings.HasPrefix(pattern[i:], "**/"):
			b.WriteString("(.*/)?")
			i += 2
		case strings.HasPrefix(pattern[i:], "**"):
			b.WriteString(".*")
			i++
		case pattern[i] == '*':
			b.WriteString("[^/]*")
		case pattern[i] == '?':
			b.WriteString("[^/]")
		default:
			b.WriteString(regexp.QuoteMeta(string(pattern[i])))
		}
	}
	b.WriteString("$")
	re, err := regexp.Compile(b.String())
	return err == nil && re.MatchString(rel)
}

func (w Workspace) grep(in map[string]any) (string, error) {
	root, err := w.resolve(strArg(in, "path"))
	if err != nil {
		return "", err
	}
	re, err := regexp.Compile(strArg(in, "pattern"))
	if err != nil {
		return "", fmt.Errorf("invalid pattern: %w", err)
	}
	nameGlob := strArg(in, "glob")
	wsRoot, _ := w.resolve("")

	var b strings.Builder
	matches := 0
	err = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || matches >= 200 {
			if matches >= 200 {
				return filepath.SkipAll
			}
			return nil
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "node_modules" {
				return filepath.SkipDir
			}
			return nil
		}
		if nameGlob != "" {
			if ok, _ := filepath.Match(nameGlob, d.Name()); !ok {
				return nil
			}
		}
		info, err := d.Info()
		if err != nil || info.Size() > w.maxFileBytes() {
			return nil
		}
		raw, err := os.ReadFile(p)
		if err != nil || !utf8Like(raw) {
			return nil
		}
		rel, _ := filepath.Rel(wsRoot, p)
		for i, line := range strings.Split(string(raw), "\n") {
			if re.MatchString(line) {
				fmt.Fprintf(&b, "%s:%d:%s\n", rel, i+1, strings.TrimRight(line, "\r"))
				matches++
				if matches >= 200 || b.Len() > w.maxOutputBytes() {
					return filepath.SkipAll
				}
			}
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	if matches == 0 {
		return "(no matches)", nil
	}
	return b.String(), nil
}

// utf8Like reports whether content looks like text (no NUL in the first KB).
func utf8Like(raw []byte) bool {
	probe := raw
	if len(probe) > 1024 {
		probe = probe[:1024]
	}
	for _, c := range probe {
		if c == 0 {
			return false
		}
	}
	return true
}

func (w Workspace) runCommand(ctx context.Context, in map[string]any) (string, error) {
	command := strArg(in, "command")
	if strings.TrimSpace(command) == "" {
		return "", fmt.Errorf("command is required")
	}
	root, err := w.resolve("")
	if err != nil {
		return "", err
	}
	timeout := w.commandTimeout()
	if s := intArg(in, "timeout_seconds", 0); s > 0 {
		timeout = time.Duration(s) * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := exec.CommandContext(ctx, "bash", "-c", command)
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	if len(out) > w.maxOutputBytes() {
		out = append(out[:w.maxOutputBytes()], []byte("\n... (output truncated)")...)
	}
	switch {
	case ctx.Err() == context.DeadlineExceeded:
		return "", fmt.Errorf("command timed out after %s; partial output:\n%s", timeout, out)
	case err != nil:
		// Non-zero exits go back as content: the model decides what to do.
		return fmt.Sprintf("%s\n(exit error: %v)", out, err), nil
	default:
		if len(out) == 0 {
			return "(no output, exit 0)", nil
		}
		return string(out), nil
	}
}
