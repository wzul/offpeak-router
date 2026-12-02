package main

import (
	"net/http/httptest"
	"testing"
)

// Chatwoot sends OpenAI ids out of its own constants and feature registry, and
// this router serves none of them. The alias has to recognise the whole family a
// client may send, and to leave embedding/audio ids alone so they keep failing
// loudly instead of returning a chat answer as if it were a vector.
func TestIsOpenAIModelID(t *testing.T) {
	yes := []string{
		"gpt-6-luna", "gpt-5.2", "gpt-4o-mini", "gpt-4", "GPT-4O", " gpt-4.1 ",
		"gpt.4", "gpt_4", "chatgpt-4o-latest", "o1", "o3", "o4", "o3-mini", "o1-mini-2024-09-12",
		"gpt", "chatgpt",
	}
	no := []string{
		"", "text-embedding-3-small", "text-embedding-ada-002", "whisper-1", "tts-1",
		"dall-e-3", "gptx-1", "claude-sonnet-4-5", "deepseek-v4.1-flash", "gemma4", "o2",
		"gpt4",
		// Image generation, not chat: /v1/images/generations is not even a route here.
		"gpt-image-1", "gpt-image.1", "gpt-image_1",
	}
	for _, id := range yes {
		if !isOpenAIModelID(id) {
			t.Errorf("isOpenAIModelID(%q) = false, want true", id)
		}
	}
	for _, id := range no {
		if isOpenAIModelID(id) {
			t.Errorf("isOpenAIModelID(%q) = true, want false", id)
		}
	}
}

// An OpenAI id must route to the canonical model, and the canonical model here is
// deepseek-v4.1-flash — so a Chatwoot feature that asks for gpt-6-luna is served
// by the same model as everything else instead of a 400.
func TestResolveModelAliasesOpenAIIDs(t *testing.T) {
	up := httptest.NewServer(nil)
	defer up.Close()
	setupModels(t, up)

	for _, id := range []string{"gpt-6-luna", "gpt-5.2", "o3-mini", "chatgpt-4o-latest"} {
		got, ok := resolveModel(id)
		if !ok || got != canonicalModel {
			t.Errorf("resolveModel(%q) = %q, %v; want %q, true", id, got, ok, canonicalModel)
		}
	}

	// Embedding ids are not chat ids: they must not be aliased onto a chat model.
	if got, ok := resolveModel("text-embedding-3-small"); ok {
		t.Errorf("resolveModel(text-embedding-3-small) = %q, true; want refused", got)
	}

	// A served id still resolves to itself, alias rules notwithstanding.
	if got, ok := resolveModel("alpha"); !ok || got != "alpha" {
		t.Errorf("resolveModel(alpha) = %q, %v; want alpha, true", got, ok)
	}
}
