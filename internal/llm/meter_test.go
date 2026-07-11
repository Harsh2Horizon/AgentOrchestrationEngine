package llm_test

import (
	"context"
	"errors"
	"testing"

	"agentorchestra/internal/llm"
)

// usageClient returns a fixed usage per call.
type usageClient struct {
	per   llm.Usage
	calls int
}

func (u *usageClient) Complete(context.Context, llm.Request) (*llm.Response, error) {
	u.calls++
	return &llm.Response{
		Content:    []llm.Content{llm.Text("ok")},
		StopReason: llm.StopEndTurn,
		Usage:      u.per,
	}, nil
}
func (u *usageClient) Model() string          { return "fake" }
func (u *usageClient) Provider() llm.Provider { return "fake" }

func TestMeterTracksUsage(t *testing.T) {
	meter := llm.NewMeter(0)
	client := meter.Wrap(&usageClient{per: llm.Usage{InputTokens: 100, OutputTokens: 50}})

	for range 3 {
		if _, err := client.Complete(context.Background(), llm.Request{}); err != nil {
			t.Fatalf("Complete: %v", err)
		}
	}
	used, requests := meter.Used()
	if used.InputTokens != 300 || used.OutputTokens != 150 || requests != 3 {
		t.Errorf("used = %+v over %d requests, want 300/150 over 3", used, requests)
	}
	if _, ok := meter.Remaining(); ok {
		t.Error("Remaining reported a limit when none is set")
	}
}

func TestMeterEnforcesLimit(t *testing.T) {
	inner := &usageClient{per: llm.Usage{InputTokens: 100, OutputTokens: 50}}
	meter := llm.NewMeter(200)
	client := meter.Wrap(inner)
	ctx := context.Background()

	// First call fits (0 used < 200); its usage lands at 150.
	if _, err := client.Complete(ctx, llm.Request{}); err != nil {
		t.Fatalf("call 1: %v", err)
	}
	// Second call still allowed (150 < 200); pushes to 300.
	if _, err := client.Complete(ctx, llm.Request{}); err != nil {
		t.Fatalf("call 2: %v", err)
	}
	// Third call must be refused before hitting the provider.
	_, err := client.Complete(ctx, llm.Request{})
	if !errors.Is(err, llm.ErrTokenBudget) {
		t.Fatalf("call 3 err = %v, want ErrTokenBudget", err)
	}
	if inner.calls != 2 {
		t.Errorf("provider saw %d calls, want 2 (third blocked)", inner.calls)
	}
	if !meter.Exceeded() {
		t.Error("Exceeded() = false after budget blown")
	}
	if remaining, ok := meter.Remaining(); !ok || remaining != 0 {
		t.Errorf("Remaining = %d/%v, want 0/true", remaining, ok)
	}

	// Raising the limit unblocks new requests.
	meter.SetLimit(1000)
	if _, err := client.Complete(ctx, llm.Request{}); err != nil {
		t.Fatalf("call after raise: %v", err)
	}
}
