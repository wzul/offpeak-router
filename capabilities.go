package main

// Model capabilities, so discovery can answer "can this thing see images?"
//
// It could not before: /v1/models reported an id, a provider list and the API
// family, and nothing about modality. An agent looking for a vision model found
// no evidence of one and reasonably concluded the router had none - while the
// model behind it answered "Red" for a red PNG on two different upstreams.
//
// A capability is listed only after a live request proved it, and the providers
// it was proved against are published alongside: an unverified upstream is not
// the same as a capable one, and a client that routes to it deserves to know.

// modelCapabilities holds the verified capability set per canonical model id.
var modelCapabilities = map[string][]string{
	"deepseek-v4.1-flash": {"completion", "vision", "thinking", "tools"},
	// gemma4:31b answered "Red" for a red PNG on ollama, and called a tool with the
	// right arguments on both ollama accounts; go does not serve it at all.
	"gemma4": {"completion", "vision", "tools"},
	// Clef answers one decision schema behind /v1/systemone; tool calling is not part
	// of that shape, so it is not claimed here.
	"clef": {"completion"},
	// kimi-k3.1-pro answered "Red" for a red PNG, called a tool with
	// {"city":"Kuala Lumpur"}, and emitted reasoning on ollama; nothing else serves it.
	"kimi-k3.1-pro": {"completion", "vision", "thinking", "tools"},
	// The four add-ons below were probed on every upstream that serves them:
	// all answered "Red" for a red PNG, called get_weather({"city":"Kuala Lumpur"})
	// and emitted reasoning, except beam, which reports the image omitted and is
	// therefore text-only.
	"minimax-m3.1-flash": {"completion", "vision", "thinking", "tools"},
	"glm-5.3-flash":      {"completion", "vision", "thinking", "tools"},
	"beam":               {"completion", "thinking", "tools"},
	"nemotron-3.5-super": {"completion", "vision", "thinking", "tools"},
	// ergo called the tool and emitted reasoning on both accounts but reports the
	// image omitted (answered "Unknown"), so it is text-only like beam.
	"ergo": {"completion", "thinking", "tools"},
}

// capabilityProviders records which upstream each capability was verified on.
// A provider absent from a capability's list is unverified, not proven unable.
var capabilityProviders = map[string]map[string][]string{
	"deepseek-v4.1-flash": {
		"vision":   {"go", "ollama"},
		"thinking": {"go", "ollama"},
		// Every upstream was asked, each on the host that holds its credential, and each
		// answered with tool_calls carrying {"city": "Kuala Lumpur"}. nous was verified last,
		// through the router with the other providers' keys unusable, so the request would
		// reach it - a second process minting from the same refresh token would have tripped
		// the portal's reuse detection and revoked the family.
		"tools": {"go", "nous", "ollama", "ollama-lenjan"},
	},
	"gemma4": {
		"vision": {"ollama"},
		"tools":  {"ollama", "ollama-lenjan"},
	},
	// Measured on both ollama accounts, so both are named: lenjan is tried first, and a
	// capability published for one account only would under-report what the pinned path can do.
	"kimi-k3.1-pro": {
		"vision":   {"ollama", "ollama-lenjan"},
		"thinking": {"ollama", "ollama-lenjan"},
		"tools":    {"ollama", "ollama-lenjan"},
	},
	"minimax-m3.1-flash": {
		"vision":   {"go", "ollama", "ollama-lenjan"},
		"thinking": {"go", "ollama", "ollama-lenjan"},
		"tools":    {"go", "ollama", "ollama-lenjan"},
	},
	"glm-5.3-flash": {
		"vision":   {"go", "ollama", "ollama-lenjan"},
		"thinking": {"go", "ollama", "ollama-lenjan"},
		"tools":    {"go", "ollama", "ollama-lenjan"},
	},
	// beam omits images on both accounts, so vision is not claimed.
	"beam": {
		"thinking": {"ollama", "ollama-lenjan"},
		"tools":    {"ollama", "ollama-lenjan"},
	},
	"nemotron-3.5-super": {
		"vision":   {"ollama", "ollama-lenjan"},
		"thinking": {"ollama", "ollama-lenjan"},
		"tools":    {"ollama", "ollama-lenjan"},
	},
	"ergo": {
		"thinking": {"ollama", "ollama-lenjan"},
		"tools":    {"ollama", "ollama-lenjan"},
	},
}

// inputModalities derives the modality list from the capabilities, since clients
// that follow the OpenAI style ask for that field rather than named capabilities.
func inputModalities(model string) []string {
	mods := []string{"text"}
	for _, c := range capabilitiesFor(model) {
		if c == "vision" {
			mods = append(mods, "image")
			break
		}
	}
	return mods
}

func capabilitiesFor(model string) []string {
	if caps, ok := modelCapabilities[model]; ok {
		return caps
	}
	return []string{"completion"}
}

// capabilityProvidersFor narrows the per-capability provider map to the model.
func capabilityProvidersFor(model string) map[string][]string {
	if m, ok := capabilityProviders[model]; ok {
		return m
	}
	return map[string][]string{}
}

// hasVision reports whether any verified upstream can take images for this model.
func hasVision(model string) bool {
	for _, c := range capabilitiesFor(model) {
		if c == "vision" {
			return true
		}
	}
	return false
}
