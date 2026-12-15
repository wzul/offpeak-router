package main

// Model ids drift.
//
// Both providers this fleet uses publish a new DeepSeek V4.1 Flash snapshot as a
// NEW id and leave the bare id on the older base build:
//
//	ollama.com  deepseek-v4.1-flash 2026-09-10   deepseek-v4.1-flash:1017 2026-10-17
//	Nous        deepseek/deepseek-v4.1-flash      deepseek/deepseek-v4.1-flash-1017
//	                                             deepseek/deepseek-v4.1-flash-1214
//
// The table in defaultProviders is therefore a *fallback*, not the truth: the
// router asks each provider's /v1/models which snapshot is newest and sends that
// id, so a new revision is picked up without a release. Reading the catalog is
// best-effort — a provider that is down, unauthenticated or slow keeps the id in
// the table, because a wrong id fails every request while a stale one only serves
// an older build.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"time"
)

// catalogRefreshInterval is how often a snapshot id is looked up again. Six
// hours is far faster than snapshots appear (weeks apart) and far slower than
// anything a provider would call abusive.
const catalogRefreshInterval = 6 * time.Hour

// catalogTimeout bounds one provider lookup. A catalog must never hold up a
// refresh cycle behind a hung upstream.
const catalogTimeout = 20 * time.Second

type catalogEntry struct {
	ID      string `json:"id"`
	Created int64  `json:"created"`
}

type resolvedModel struct {
	ID         string
	Created    time.Time
	ResolvedAt time.Time
}

var (
	resolvedMu sync.Mutex
	// resolved is keyed by provider+"\x00"+canonical model.
	resolved = map[string]resolvedModel{}
)

func catalogKey(provider, canonical string) string { return provider + "\x00" + canonical }

// resolvedID returns the id the catalog named for this provider, if a lookup has
// succeeded at least once.
func resolvedID(provider, canonical string) (string, bool) {
	resolvedMu.Lock()
	defer resolvedMu.Unlock()
	r, ok := resolved[catalogKey(provider, canonical)]
	if !ok || r.ID == "" {
		return "", false
	}
	return r.ID, true
}

// resolvedSnapshot is what /status reports: the id in use and when it was
// confirmed, per provider, so an operator can see drift instead of guessing.
func resolvedSnapshot() map[string]map[string]any {
	resolvedMu.Lock()
	defer resolvedMu.Unlock()
	out := make(map[string]map[string]any, len(resolved))
	for k, v := range resolved {
		provider, canonical, _ := strings.Cut(k, "\x00")
		out[provider] = map[string]any{
			"model":       canonical,
			"id":          v.ID,
			"created":     v.Created.Format("2006-01-02"),
			"resolved_at": v.ResolvedAt.Format(time.RFC3339),
		}
	}
	return out
}

func setResolved(provider, canonical string, e catalogEntry) {
	created := time.Unix(e.Created, 0).UTC()
	resolvedMu.Lock()
	prev, had := resolved[catalogKey(provider, canonical)]
	resolved[catalogKey(provider, canonical)] = resolvedModel{
		ID: e.ID, Created: created, ResolvedAt: time.Now().UTC(),
	}
	resolvedMu.Unlock()
	if !had || prev.ID != e.ID {
		log.Printf("models: %s %s -> %s (catalog created %s)",
			provider, canonical, e.ID, created.Format("2006-01-02"))
	}
}

// revisionSuffix matches the tail of a snapshot id: ":1017" or "-1214". Only a
// four digit revision is a snapshot; ":batch", ":US" and ":tee" are different
// products at different prices, not newer snapshots.
var revisionSuffix = regexp.MustCompile(`([:\-])(\d{4})$`)

// snapshotPrefix splits a configured id into the family prefix and the separator
// its provider uses: "deepseek-v4.1-flash:1017" -> ("deepseek-v4.1-flash", ":"),
// "deepseek/deepseek-v4.1-flash-1017" -> ("deepseek/deepseek-v4.1-flash", "-").
func snapshotPrefix(id string) (string, string) {
	if m := revisionSuffix.FindStringSubmatch(id); m != nil {
		return strings.TrimSuffix(id, m[0]), m[1]
	}
	return id, ""
}

// sameFamily reports whether id names the same model family: the prefix itself,
// or prefix + separator + a four digit revision. Everything else in a catalog is
// a different model or a different product.
func sameFamily(id, prefix, sep string) bool {
	if id == prefix {
		return true
	}
	if sep == "" {
		return false
	}
	suffix, ok := strings.CutPrefix(id, prefix+sep)
	if !ok || len(suffix) != 4 {
		return false
	}
	for _, c := range suffix {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

// pickNewest chooses the newest snapshot of the configured model. Entries with no
// created timestamp are skipped: without a date there is nothing to compare, and
// guessing would make the choice arbitrary.
func pickNewest(entries []catalogEntry, configured string) (catalogEntry, bool) {
	prefix, sep := snapshotPrefix(configured)
	var best catalogEntry
	found := false
	for _, e := range entries {
		if e.Created <= 0 || !sameFamily(e.ID, prefix, sep) {
			continue
		}
		if !found || e.Created > best.Created ||
			(e.Created == best.Created && e.ID > best.ID) {
			best, found = e, true
		}
	}
	return best, found
}

// fetchCatalog reads a provider's OpenAI-shaped model list with the provider's
// own credential, so an OAuth provider works the same as a keyed one.
func fetchCatalog(ctx context.Context, name string, p *Provider) ([]catalogEntry, error) {
	key, err := providerKey(ctx, name, p)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet,
		strings.TrimRight(p.Base, "/")+"/models", nil)
	if err != nil {
		return nil, fmt.Errorf("build catalog request: %w", err)
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Accept", "application/json")

	resp, err := httpc.Do(req)
	if err != nil {
		return nil, fmt.Errorf("catalog transport: %w", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode != 200 {
		detail := strings.TrimSpace(string(body))
		if len(detail) > 160 {
			detail = detail[:160]
		}
		return nil, fmt.Errorf("catalog HTTP %d: %s", resp.StatusCode, detail)
	}
	var out struct {
		Data []catalogEntry `json:"data"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, fmt.Errorf("catalog decode: %w", err)
	}
	return out.Data, nil
}

// resolveModelID looks up one provider's newest snapshot for one canonical model.
func resolveModelID(ctx context.Context, name string, p *Provider, canonical string) error {
	route, ok := p.Models[canonical]
	if !ok || route.ID == "" {
		return nil
	}
	entries, err := fetchCatalog(ctx, name, p)
	if err != nil {
		return err
	}
	newest, ok := pickNewest(entries, route.ID)
	if !ok {
		return fmt.Errorf("catalog lists no snapshot of %s", route.ID)
	}
	setResolved(name, canonical, newest)
	return nil
}

// refreshCatalogs runs one pass over every provider that pins a snapshot id.
// Providers whose route id carries no revision (a single-build provider, or a
// model whose tag is part of its name) are skipped: there is nothing to follow.
func refreshCatalogs(ctx context.Context) {
	for name, p := range provs {
		for canonical, route := range p.Models {
			if _, sep := snapshotPrefix(route.ID); sep == "" {
				continue
			}
			callCtx, cancel := context.WithTimeout(ctx, catalogTimeout)
			err := resolveModelID(callCtx, name, p, canonical)
			cancel()
			if err != nil {
				log.Printf("models: %s catalog unavailable (%v) — keeping %s",
					name, err, route.ID)
			}
		}
	}
}

// startCatalogRefresh refreshes once immediately and then on a ticker, so a
// restart picks up the current snapshot without waiting a full interval.
func startCatalogRefresh(ctx context.Context, every time.Duration) {
	refreshCatalogs(ctx)
	if every <= 0 {
		return
	}
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			refreshCatalogs(ctx)
		}
	}
}
