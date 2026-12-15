package main

// The catalog resolver replaces a pinned snapshot id with the newest one a
// provider actually serves. These tests fix the two properties that make it safe:
// it only ever chooses within the same model family, and a catalog that cannot be
// read leaves the table's id in charge.

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestPickNewestStaysInsideTheFamily(t *testing.T) {
	// ollama.com's shape: revisions are ":" + four digits, and the catalog also
	// carries the older bare build plus cloud/batch products.
	ollama := []catalogEntry{
		{ID: "deepseek-v4.1-flash", Created: 1789009200},      // 2026-09-10 base build
		{ID: "deepseek-v4.1-flash:1017", Created: 1792231200}, // 2026-10-17
		{ID: "deepseek-v4.1-flash:1214", Created: 1797300000}, // 2026-12-14, newest
		{ID: "deepseek-v4.1-flash:1214:batch", Created: 1797400000},
		{ID: "deepseek-v4.1-flash:US", Created: 1797500000},
		{ID: "gemma4:31b", Created: 1797600000},
		{ID: "kimi-k3.1-pro", Created: 1797700000},
	}
	got, ok := pickNewest(ollama, "deepseek-v4.1-flash:1017")
	if !ok {
		t.Fatal("no snapshot chosen")
	}
	if got.ID != "deepseek-v4.1-flash:1214" {
		t.Fatalf("chose %q; want the newest same-family snapshot", got.ID)
	}

	// Nous' shape: revisions are "-" + four digits, beside batch/tee/US SKUs and
	// a different model generation that ends in -latest.
	nous := []catalogEntry{
		{ID: "deepseek/deepseek-v4.1-flash", Created: 1789019014},
		{ID: "deepseek/deepseek-v4.1-flash-1017", Created: 1792195200},
		{ID: "deepseek/deepseek-v4.1-flash-1214", Created: 1797290000},
		{ID: "deepseek/deepseek-v4.1-flash-1017:batch", Created: 1797600000},
		{ID: "deepseek/deepseek-v4.1-flash-1214:tee", Created: 1797700000},
		{ID: "deepseek/deepseek-v4.1-flash:US", Created: 1797800000},
		{ID: "~deepseek/deepseek-v4-flash-latest", Created: 1797900000},
	}
	got, ok = pickNewest(nous, "deepseek/deepseek-v4.1-flash-1017")
	if !ok {
		t.Fatal("no Nous snapshot chosen")
	}
	if got.ID != "deepseek/deepseek-v4.1-flash-1214" {
		t.Fatalf("chose %q; want the newest same-family Nous snapshot", got.ID)
	}
}

func TestPickNewestNeedsDates(t *testing.T) {
	// A catalog that omits created gives nothing to compare: keep the table id
	// rather than picking arbitrarily.
	entries := []catalogEntry{
		{ID: "deepseek-v4.1-flash:1214"},
		{ID: "deepseek-v4.1-flash:1017", Created: 0},
	}
	if got, ok := pickNewest(entries, "deepseek-v4.1-flash:1017"); ok {
		t.Fatalf("chose %q without a created timestamp", got.ID)
	}
}

func resetResolved(t *testing.T) {
	t.Helper()
	resolvedMu.Lock()
	prev := resolved
	resolved = map[string]resolvedModel{}
	resolvedMu.Unlock()
	t.Cleanup(func() {
		resolvedMu.Lock()
		resolved = prev
		resolvedMu.Unlock()
	})
}

func catalogServer(t *testing.T, status int, models []catalogEntry) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models" {
			http.NotFound(w, r)
			return
		}
		if status != 200 {
			http.Error(w, "catalog down", status)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": models})
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestResolveModelIDPicksUpNewSnapshot(t *testing.T) {
	resetResolved(t)
	t.Setenv("TEST_CATALOG_KEY", "k")
	srv := catalogServer(t, 200, []catalogEntry{
		{ID: "deepseek-v4.1-flash", Created: 1789009200},
		{ID: "deepseek-v4.1-flash:1017", Created: 1792231200},
		{ID: "deepseek-v4.1-flash:1214", Created: 1797300000},
	})

	p := &Provider{
		Base:   srv.URL,
		KeyEnv: "TEST_CATALOG_KEY",
		Models: map[string]ModelRoute{canonicalModel: {ID: "deepseek-v4.1-flash:1017"}},
	}
	prev := provs
	t.Cleanup(func() { provs = prev })
	provs = map[string]*Provider{"fake": p}

	if err := resolveModelID(context.Background(), "fake", p, canonicalModel); err != nil {
		t.Fatalf("resolveModelID: %v", err)
	}
	if got := upstreamModel("fake", canonicalModel); got != "deepseek-v4.1-flash:1214" {
		t.Fatalf("upstreamModel = %q; want the catalog's %q", got, "deepseek-v4.1-flash:1214")
	}
	if got, ok := resolvedID("fake", canonicalModel); !ok || got != "deepseek-v4.1-flash:1214" {
		t.Fatalf("resolvedID = %q, %v", got, ok)
	}
}

func TestResolveModelIDKeepsTableOnFailure(t *testing.T) {
	resetResolved(t)
	t.Setenv("TEST_CATALOG_KEY", "k")
	srv := catalogServer(t, 503, nil)

	p := &Provider{
		Base:   srv.URL,
		KeyEnv: "TEST_CATALOG_KEY",
		Models: map[string]ModelRoute{canonicalModel: {ID: "deepseek-v4.1-flash:1017"}},
	}
	prev := provs
	t.Cleanup(func() { provs = prev })
	provs = map[string]*Provider{"fake": p}

	if err := resolveModelID(context.Background(), "fake", p, canonicalModel); err == nil {
		t.Fatal("expected an error from a 503 catalog")
	}
	if _, ok := resolvedID("fake", canonicalModel); ok {
		t.Fatal("a failed lookup must not record an id")
	}
	if got := upstreamModel("fake", canonicalModel); got != "deepseek-v4.1-flash:1017" {
		t.Fatalf("upstreamModel = %q; want the table's pinned id", got)
	}
}

// A provider whose route id carries no revision has nothing to follow and must
// not be looked up at all — that is what keeps a pointless catalog request for
// gemma4:31b or clef:27b off the wire.
func TestSnapshotPrefixSkipsNonSnapshotIds(t *testing.T) {
	cases := map[string]struct{ prefix, sep string }{
		"deepseek-v4.1-flash:1017":          {"deepseek-v4.1-flash", ":"},
		"deepseek/deepseek-v4.1-flash-1017": {"deepseek/deepseek-v4.1-flash", "-"},
		"gemma4:31b":                        {"gemma4:31b", ""},
		"clef:27b":                          {"clef:27b", ""},
	}
	for id, want := range cases {
		prefix, sep := snapshotPrefix(id)
		if prefix != want.prefix || sep != want.sep {
			t.Fatalf("snapshotPrefix(%q) = (%q,%q); want (%q,%q)", id, prefix, sep, want.prefix, want.sep)
		}
	}
}

// The status view is what an operator reads to see which snapshot is live; it
// must carry the id and the moment it was confirmed.
func TestResolvedSnapshotReportsIDAndTime(t *testing.T) {
	resetResolved(t)
	setResolved("ollama", canonicalModel, catalogEntry{
		ID: "deepseek-v4.1-flash:1214", Created: 1797300000,
	})
	got := resolvedSnapshot()["ollama"]
	if got["id"] != "deepseek-v4.1-flash:1214" {
		t.Fatalf("status id = %v", got["id"])
	}
	if got["created"] != time.Unix(1797300000, 0).UTC().Format("2006-01-02") {
		t.Fatalf("status created = %v", got["created"])
	}
}
