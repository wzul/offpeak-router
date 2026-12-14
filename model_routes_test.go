package main

// The canonical deepseek-v4.1-flash must reach each provider under an *unpinned*
// id. Pinning a revision (ollama `:1017`, Nous `-1017`) silently freezes the
// fleet on an old snapshot: ollama.com had `:1214` published while the router
// kept asking for `:1017`, and nothing in the answer says which revision served
// it. Providers that only publish a tagged model (gemma4:31b, clef:27b) are a
// different case — those tags are the model, not a revision.

import "testing"

func TestDefaultProvidersDoNotPinFlashRevision(t *testing.T) {
	provs := defaultProviders()

	cases := []struct{ provider, want string }{
		{"ollama", "deepseek-v4.1-flash"},
		{"ollama-lenjan", "deepseek-v4.1-flash"},
		{"nous", "deepseek/deepseek-v4.1-flash"},
		{"go", "deepseek-v4.1-flash"},
	}
	for _, c := range cases {
		p, ok := provs[c.provider]
		if !ok {
			t.Fatalf("provider %s missing from the built-in table", c.provider)
		}
		route, ok := p.Models[canonicalModel]
		if !ok {
			t.Fatalf("%s does not serve %s", c.provider, canonicalModel)
		}
		if route.ID != c.want {
			t.Fatalf("%s sends %q upstream; want the unpinned %q", c.provider, route.ID, c.want)
		}
	}
}

// upstreamModel is the single place that translates canonical -> provider id, so
// a route entry with an empty ID must fall through to the canonical name rather
// than sending an empty model upstream.
func TestUpstreamModelFallsBackToCanonical(t *testing.T) {
	prev := provs
	t.Cleanup(func() { provs = prev })
	provs = map[string]*Provider{
		"blank": {Models: map[string]ModelRoute{canonicalModel: {}}},
	}
	if got := upstreamModel("blank", canonicalModel); got != canonicalModel {
		t.Fatalf("upstreamModel with empty ID = %q; want %q", got, canonicalModel)
	}
}
