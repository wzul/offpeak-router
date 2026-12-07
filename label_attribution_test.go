package main

// Attribution is the whole point of the key table: a render path that calls
// record() instead of recordFor(label, …) silently files real traffic under
// "anonymous", so /v1/usage answers "somebody used this much" instead of
// "dentaluna used this much". These tests pin the label down at the render
// functions themselves, because that is where the request (and its label) is
// no longer in scope.

import (
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func withUsageStore(t *testing.T) *UsageStore {
	t.Helper()
	prev := usageStore
	prevLed := led
	s := NewUsageStore(filepath.Join(t.TempDir(), "usage.json"), 60)
	usageStore = s
	led = NewLedger(filepath.Join(t.TempDir(), "spend.json"))
	t.Cleanup(func() {
		usageStore = prev
		led = prevLed
	})
	return s
}

func labelsSeen(t *testing.T, s *UsageStore, now time.Time) map[string]int64 {
	t.Helper()
	out := map[string]int64{}
	for _, row := range s.Snapshot(now) {
		out[row.Label] = row.Today.Requests
	}
	return out
}

func TestRenderAnthropicOnceFilesUnderKeyLabel(t *testing.T) {
	s := withUsageStore(t)
	now := time.Date(2026, 12, 7, 9, 0, 0, 0, time.UTC)
	body := `{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],
		"usage":{"prompt_tokens":11,"completion_tokens":4}}`

	if err := renderAnthropicOnce(httptest.NewRecorder(), strings.NewReader(body),
		"nous", "kimi-k3.1-pro", "claude-kimi", "dentaluna", now); err != nil {
		t.Fatalf("renderAnthropicOnce: %v", err)
	}
	got := labelsSeen(t, s, now)
	if got["dentaluna"] != 1 {
		t.Fatalf("dentaluna requests = %d; want 1 (labels: %+v)", got["dentaluna"], got)
	}
	if _, bad := got["anonymous"]; bad {
		t.Fatalf("traffic filed under anonymous: %+v", got)
	}
}

func TestRenderAnthropicStreamFilesUnderKeyLabel(t *testing.T) {
	s := withUsageStore(t)
	now := time.Date(2026, 12, 7, 9, 0, 0, 0, time.UTC)
	body := strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}`,
		`data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":4}}`,
		`data: [DONE]`,
		``,
	}, "\n")

	if err := renderAnthropicStream(httptest.NewRecorder(), strings.NewReader(body),
		"nous", "kimi-k3.1-pro", "claude-kimi", "embayu-gallery", now); err != nil {
		t.Fatalf("renderAnthropicStream: %v", err)
	}
	got := labelsSeen(t, s, now)
	if got["embayu-gallery"] != 1 {
		t.Fatalf("embayu-gallery requests = %d; want 1 (labels: %+v)", got["embayu-gallery"], got)
	}
	if _, bad := got["anonymous"]; bad {
		t.Fatalf("traffic filed under anonymous: %+v", got)
	}
}

func TestRenderOllamaOnceFilesUnderKeyLabel(t *testing.T) {
	s := withUsageStore(t)
	now := time.Date(2026, 12, 7, 9, 0, 0, 0, time.UTC)
	body := `{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],
		"usage":{"prompt_tokens":7,"completion_tokens":3}}`

	if err := renderOllamaOnce(httptest.NewRecorder(), strings.NewReader(body),
		"nous", "kimi-k3.1-pro", "kimi-k3.1-pro", "chat", "dentaluna", now); err != nil {
		t.Fatalf("renderOllamaOnce: %v", err)
	}
	got := labelsSeen(t, s, now)
	if got["dentaluna"] != 1 {
		t.Fatalf("dentaluna requests = %d; want 1 (labels: %+v)", got["dentaluna"], got)
	}
	if _, bad := got["anonymous"]; bad {
		t.Fatalf("traffic filed under anonymous: %+v", got)
	}
}
