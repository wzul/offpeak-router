package main

// Which upstream id each provider is asked for, and why it is a specific
// snapshot.
//
// Both OpenAI-compatible catalogs publish DeepSeek V4.1 Flash snapshots as
// *separate model ids*, not as revisions of one id, and the bare id is the
// older base build:
//
//	ollama  /v1/models created:  deepseek-v4.1-flash 1789009200 (2026-09-10)
//	                             deepseek-v4.1-flash:1017 1792231200 (2026-10-17)
//	Nous    /v1/models created:  deepseek/deepseek-v4.1-flash 1789019014
//	                             deepseek/deepseek-v4.1-flash-1017 1792195200
//	                             deepseek/deepseek-v4.1-flash-1214 (2026-12-14)
//
// So "drop the suffix and follow latest" is wrong here: it serves the September
// build. The table therefore pins the newest snapshot each provider serves, and
// these expectations make a change to that deliberate rather than silent.

import "testing"

func TestDefaultProviderFlashIDs(t *testing.T) {
	provs := defaultProviders()

	cases := []struct{ provider, want string }{
		{"ollama", "deepseek-v4.1-flash:1017"},
		{"ollama-lenjan", "deepseek-v4.1-flash:1017"},
		{"nous", "deepseek/deepseek-v4.1-flash-1017"},
		{"go", "deepseek-v4.1-flash"}, // opencode serves one build under the bare id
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
			t.Fatalf("%s sends %q upstream; want %q", c.provider, route.ID, c.want)
		}
	}
}

// The canonical name a client asks for must resolve through the same mapping the
// request path uses, so a client cannot pin itself to a snapshot by accident.
func TestUpstreamModelMapsCanonicalForEachProvider(t *testing.T) {
	prev := provs
	t.Cleanup(func() { provs = prev })
	provs = defaultProviders()

	for _, name := range []string{"ollama", "ollama-lenjan", "nous", "go"} {
		want := provs[name].Models[canonicalModel].ID
		if got := upstreamModel(name, canonicalModel); got != want {
			t.Fatalf("upstreamModel(%s) = %q; want %q", name, got, want)
		}
	}
}

// A route entry with an empty ID must fall through to the canonical name rather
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
