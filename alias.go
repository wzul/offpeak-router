package main

// Claude model ids.
//
// A Claude Code session sends model names this router does not serve: the top-level
// model it was configured with, and - more importantly - the small model it uses
// internally for summaries, titles and fetch digests. Those requests arrive before any
// search, so an unknown-model 400 makes the whole session fail for a reason that has
// nothing to do with the answer.
//
// Every Claude id therefore lands on the canonical chat model. The mapping is a prefix
// rule, not a table: new dated ids (claude-sonnet-4-5-20250929, claude-opus-5-5, ...)
// keep working without a code change, and no request is silently rerouted to something
// expensive. Ids that are not Claude-shaped still fail loudly, so a typo stays a typo.

import "strings"

// isClaudeModelID reports whether a requested id names a Claude model.
func isClaudeModelID(requested string) bool {
	id := strings.ToLower(strings.TrimSpace(requested))
	if id == "" {
		return false
	}
	if id == "claude" {
		return true
	}
	// "claude-...", "claude...." and "claude_..." all appear in the wild: the API ids
	// use dashes, some SDK wrappers use dots, and provider proxies use underscores.
	for _, sep := range []string{"-", ".", "_", " ", "/"} {
		if strings.HasPrefix(id, "claude"+sep) {
			return true
		}
	}
	return false
}

// claudeAliasTarget is the model a Claude id resolves to, or "" when this router does
// not serve a chat model to alias onto.
func claudeAliasTarget() string {
	return chatAliasTarget()
}

// OpenAI model ids.
//
// Chatwoot is the reason this exists. Its reply-suggestion, summary, improve and
// tone-rewrite features send OpenAI ids straight out of its own constants and
// feature registry: gpt-6-luna, gpt-5.2, gpt-4o-mini, o3-mini, and whatever the
// next release invents. This router serves none of them, and the failure is the
// same shape as the Claude one - a 400 on the first call, so the feature looks
// broken for a reason that has nothing to do with the question being asked.
//
// The rule is deliberately narrow: only ids that are shaped like an OpenAI chat
// model are aliased. Embedding, audio and image ids (text-embedding-3-small,
// whisper-1, tts-1, dall-e-3) are NOT aliased - pointing an embedding call at a
// chat model produces vectors that silently corrupt a knowledge base instead of
// failing - so they keep failing loudly, as do typos like "gptx-1".

// isOpenAIModelID reports whether a requested id names an OpenAI chat model.
func isOpenAIModelID(requested string) bool {
	id := strings.ToLower(strings.TrimSpace(requested))
	if id == "" {
		return false
	}
	// Image *generation* ids start with "gpt-" too, and they are not chat models: they
	// belong to /v1/images/generations, which this router does not expose at all. Aliasing
	// one would replace an honest 404 with a chat answer the caller cannot use.
	// Image *input* is a different matter and needs no exception: deepseek-v4.1-flash
	// carries the verified `vision` capability, so an image_url inside a chat message
	// works once the id is aliased.
	for _, deny := range []string{"gpt-image-", "gpt-image.", "gpt-image_"} {
		if strings.HasPrefix(id, deny) {
			return false
		}
	}
	switch id {
	case "gpt", "chatgpt", "o1", "o3", "o4":
		return true
	}
	// "gpt-...", "gpt...." and "gpt_..." all appear in the wild; the reasoning
	// families (o1/o3/o4) are sent with a dash and a size suffix, e.g. "o3-mini".
	for _, prefix := range []string{"gpt-", "gpt.", "gpt_", "chatgpt-", "chatgpt.", "chatgpt_"} {
		if strings.HasPrefix(id, prefix) {
			return true
		}
	}
	for _, prefix := range []string{"o1-", "o1.", "o3-", "o3.", "o4-", "o4."} {
		if strings.HasPrefix(id, prefix) {
			return true
		}
	}
	return false
}

// openAIAliasTarget is the model an OpenAI id resolves to: the canonical chat
// model, which is also where Claude ids land, so one switch moves both.
func openAIAliasTarget() string {
	return chatAliasTarget()
}

// chatAliasTarget is the model every recognised-but-unserved client id resolves
// to, or "" when this router does not serve a chat model to alias onto.
func chatAliasTarget() string {
	if _, ok := resolveModel(canonicalModel); !ok {
		return ""
	}
	if api := modelAPI(canonicalModel); api != APIChat {
		return ""
	}
	return canonicalModel
}
