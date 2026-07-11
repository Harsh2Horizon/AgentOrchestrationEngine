// Command orchestra is the interactive CLI for the agentic coding
// orchestrator — a Claude Code / Codex-style terminal experience:
//
//	orchestra                          # interactive session in ./workspace
//	orchestra -workspace ~/proj -max-tokens 500000
//	orchestra -provider groq -model llama-3.3-70b-versatile
//
// Type a goal to start. While it runs you can keep typing: plain text
// steers the agents mid-flight, y/n answers approval prompts, and slash
// commands inspect or control the run (/dag, /tokens, /limit, /replan, ...).
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"agentorchestra/internal/llm"
	"agentorchestra/internal/orchestrator"
)

func main() {
	var (
		workspace = flag.String("workspace", "./workspace", "directory the coding tools are jailed to")
		provider  = flag.String("provider", "", "llm provider: anthropic, openai or groq (default: auto-detect from env keys)")
		model     = flag.String("model", "", "model id override")
		baseURL   = flag.String("base-url", "", "custom endpoint for OpenAI-compatible servers")
		maxTokens = flag.Int64("max-tokens", 0, "total token budget for the session (0 = unlimited)")
		auto      = flag.Bool("auto", false, "auto-approve sensitive actions (no y/n prompts)")
		debug     = flag.Bool("debug", false, "show engine/runtime debug lines")
	)
	flag.Parse()

	client, err := buildClient(*provider, *model, *baseURL)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		fmt.Fprintln(os.Stderr, "\nset ANTHROPIC_API_KEY, OPENAI_API_KEY or GROQ_API_KEY (or pass -provider), then rerun")
		os.Exit(1)
	}

	ws, err := filepath.Abs(*workspace)
	if err != nil {
		fmt.Fprintf(os.Stderr, "resolving workspace: %v\n", err)
		os.Exit(1)
	}
	if err := os.MkdirAll(ws, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "creating workspace: %v\n", err)
		os.Exit(1)
	}

	session, err := orchestrator.New(orchestrator.Config{
		Client:      client,
		Workspace:   ws,
		MaxTokens:   *maxTokens,
		AutoApprove: *auto,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "starting session: %v\n", err)
		os.Exit(1)
	}
	defer session.Close()

	ui := newUI(session, uiOptions{
		Workspace: ws,
		Model:     client.Model(),
		Provider:  string(client.Provider()),
		Debug:     *debug,
	})
	if goal := flag.Arg(0); goal != "" {
		ui.submitInitial(goal)
	}
	ui.run()
}

func buildClient(provider, model, baseURL string) (llm.Client, error) {
	if provider == "" && model == "" && baseURL == "" {
		return llm.NewFromEnv()
	}
	cfg := llm.Config{Provider: llm.Provider(provider), Model: model, BaseURL: baseURL}
	if provider == "" {
		// A model/base-url override without a provider still auto-detects.
		detected, err := llm.NewFromEnv()
		if err != nil {
			return nil, err
		}
		cfg.Provider = detected.Provider()
	}
	return llm.New(cfg)
}
