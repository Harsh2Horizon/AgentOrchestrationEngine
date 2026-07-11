package tools_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"agentorchestra/internal/tools"
)

func newWorkspaceRegistry(t *testing.T) (*tools.Registry, string) {
	t.Helper()
	root := t.TempDir()
	r := tools.NewRegistry()
	if err := tools.RegisterCodingTools(r, tools.Workspace{Root: root}); err != nil {
		t.Fatalf("RegisterCodingTools: %v", err)
	}
	return r, root
}

func TestCodingToolsRoundTrip(t *testing.T) {
	r, root := newWorkspaceRegistry(t)
	ctx := context.Background()

	if _, err := r.Execute(ctx, "write_file", map[string]any{"path": "pkg/hello.txt", "content": "hello\nworld\n"}); err != nil {
		t.Fatalf("write_file: %v", err)
	}
	out, err := r.Execute(ctx, "read_file", map[string]any{"path": "pkg/hello.txt"})
	if err != nil {
		t.Fatalf("read_file: %v", err)
	}
	if !strings.Contains(out, "1\thello") || !strings.Contains(out, "2\tworld") {
		t.Errorf("read_file output = %q", out)
	}

	if _, err := r.Execute(ctx, "edit_file", map[string]any{"path": "pkg/hello.txt", "old_string": "world", "new_string": "there"}); err != nil {
		t.Fatalf("edit_file: %v", err)
	}
	raw, _ := os.ReadFile(filepath.Join(root, "pkg", "hello.txt"))
	if string(raw) != "hello\nthere\n" {
		t.Errorf("file after edit = %q", raw)
	}

	out, err = r.Execute(ctx, "glob", map[string]any{"pattern": "**/*.txt"})
	if err != nil || !strings.Contains(out, "pkg/hello.txt") {
		t.Errorf("glob = %q, err %v", out, err)
	}

	out, err = r.Execute(ctx, "grep", map[string]any{"pattern": "the..", "glob": "*.txt"})
	if err != nil || !strings.Contains(out, "pkg/hello.txt:2:there") {
		t.Errorf("grep = %q, err %v", out, err)
	}

	out, err = r.Execute(ctx, "run_command", map[string]any{"command": "cat pkg/hello.txt"})
	if err != nil || !strings.Contains(out, "hello") {
		t.Errorf("run_command = %q, err %v", out, err)
	}
}

func TestWorkspaceJailRejectsEscapes(t *testing.T) {
	r, root := newWorkspaceRegistry(t)
	ctx := context.Background()

	// Plant a file outside the root that must stay unreachable.
	outside := filepath.Join(filepath.Dir(root), "secret.txt")
	if err := os.WriteFile(outside, []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, path := range []string{"../secret.txt", "a/../../secret.txt", outside} {
		if _, err := r.Execute(ctx, "read_file", map[string]any{"path": path}); err == nil {
			t.Errorf("read_file(%q) escaped the workspace", path)
		}
		if _, err := r.Execute(ctx, "write_file", map[string]any{"path": path, "content": "x"}); err == nil {
			t.Errorf("write_file(%q) escaped the workspace", path)
		}
	}
}

func TestEditFileRequiresUniqueMatch(t *testing.T) {
	r, _ := newWorkspaceRegistry(t)
	ctx := context.Background()
	if _, err := r.Execute(ctx, "write_file", map[string]any{"path": "f.txt", "content": "aa aa"}); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Execute(ctx, "edit_file", map[string]any{"path": "f.txt", "old_string": "aa", "new_string": "b"}); err == nil {
		t.Error("ambiguous edit was not rejected")
	}
	if _, err := r.Execute(ctx, "edit_file", map[string]any{"path": "f.txt", "old_string": "aa", "new_string": "b", "replace_all": true}); err != nil {
		t.Errorf("replace_all edit failed: %v", err)
	}
}

func TestAgentToolsBindHandlers(t *testing.T) {
	r, _ := newWorkspaceRegistry(t)
	agentTools := r.AgentTools()
	if len(agentTools) == 0 {
		t.Fatal("no agent tools projected")
	}
	for _, at := range agentTools {
		if at.Def.InputSchema["type"] != "object" {
			t.Errorf("tool %s schema type = %v", at.Def.Name, at.Def.InputSchema["type"])
		}
	}
	// Execute through the llm binding path.
	for _, at := range agentTools {
		if at.Def.Name != "list_dir" {
			continue
		}
		out, err := at.Run(context.Background(), json.RawMessage(`{}`))
		if err != nil {
			t.Fatalf("list_dir via AgentTools: %v", err)
		}
		if out == "" {
			t.Error("empty list_dir output")
		}
	}
}
