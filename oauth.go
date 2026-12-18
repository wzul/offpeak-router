package main

// OAuth-capable providers.
//
// Nous Portal does not issue long-lived inference keys: it issues a one-hour
// access token minted from a refresh token. A copy of that access token in the
// environment therefore dies within the hour, which is exactly how the nous
// fallback sat dead with a 401 while the account still had credit. Minting from
// the refresh token keeps the provider alive without a human, a cron, or a copy
// of anyone else's credentials.
//
// Verified against the live portal: POST {portal}/api/oauth/token with the
// refresh token in x-nous-refresh-token and grant_type=refresh_token returns a
// new access token, a rotated refresh token, and expires_in=3600. The rotated
// token is used from then on; the previous one stays valid, so a restart that
// falls back to the configured value still works.

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"
)

// OAuthConfig describes how to mint an access token for one provider.
type OAuthConfig struct {
	// PortalBase is the origin serving /api/oauth/token.
	PortalBase string
	// ClientID is the public client the refresh token was issued to.
	ClientID string
	// RefreshEnv names the environment variable holding the refresh token.
	RefreshEnv string
}

type tokenState struct {
	access     string
	refresh    string
	expiresAt  time.Time
	lastErr    error
	refreshing bool
}

// oauthSources holds one token source per provider name.
var (
	oauthMu      sync.Mutex
	oauthSources = map[string]*tokenSource{}
)

type tokenSource struct {
	name string
	cfg  OAuthConfig
	net  *http.Client

	mu sync.Mutex
	st tokenState
}

func oauthSourceFor(name string, cfg *OAuthConfig) *tokenSource {
	oauthMu.Lock()
	defer oauthMu.Unlock()
	if ts, ok := oauthSources[name]; ok {
		return ts
	}
	ts := &tokenSource{name: name, cfg: *cfg, net: &http.Client{Timeout: 30 * time.Second}}
	oauthSources[name] = ts
	return ts
}

// defaultOAuthStatePath is deliberately absolute and not relative to the working
// directory. The portal rotates the refresh token on every mint, so the value on
// disk is the only live one: a preflight run in a temp directory that minted with
// it would rotate the production token and then delete the new value with the
// temp dir. Sharing one absolute path means a preflight cannot orphan the service.
const defaultOAuthStatePath = "/opt/offpeak-router/oauth-state.json"

func oauthStatePath() string {
	if v := strings.TrimSpace(os.Getenv("ROUTER_OAUTH_STATE")); v != "" {
		return v
	}
	return defaultOAuthStatePath
}

type oauthStateEntry struct {
	Refresh   string    `json:"refresh"`
	UpdatedAt time.Time `json:"updated_at"`
}

type oauthState struct {
	Providers map[string]oauthStateEntry `json:"providers"`
}

// loadOAuthRefresh returns the rotated refresh token saved for a provider, or ""
// when there is none yet (first run, or the file was removed).
func loadOAuthRefresh(path, provider string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	var st oauthState
	if json.Unmarshal(b, &st) != nil {
		return ""
	}
	return strings.TrimSpace(st.Providers[provider].Refresh)
}

// saveOAuthRefresh writes one provider's rotated refresh token, keeping the other
// providers' entries. Atomic (temp file + rename) and 0600: a half-written or
// world-readable credential file would be worse than no file.
func saveOAuthRefresh(path, provider, token string) error {
	if token == "" {
		return nil
	}
	st := oauthState{}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st)
	}
	if st.Providers == nil {
		st.Providers = map[string]oauthStateEntry{}
	}
	if cur, ok := st.Providers[provider]; ok && cur.Refresh == token {
		return nil
	}
	st.Providers[provider] = oauthStateEntry{Refresh: token, UpdatedAt: time.Now().UTC()}

	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	_ = os.Chmod(tmp, 0o600)
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// oauthRefreshMargin renews slightly before expiry: a token that expires mid
// request fails the request, and the upstream treats that as a provider outage.
const oauthRefreshMargin = 5 * time.Minute

// Token returns a usable access token, minting a new one when the cached value is
// missing or about to expire.
func (t *tokenSource) Token(ctx context.Context) (string, error) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if t.st.access != "" && time.Now().Before(t.st.expiresAt.Add(-oauthRefreshMargin)) {
		return t.st.access, nil
	}
	if err := t.mint(ctx); err != nil {
		t.st.lastErr = err
		return "", err
	}
	return t.st.access, nil
}

// refreshCandidates lists the refresh tokens to try, newest first: the token
// saved after the last rotation, then the one seeded in the environment. The
// portal rotates on every mint, so the file is normally the live value and the
// environment copy is only the way back if the state file is lost — or if it
// holds a token the portal has since rejected.
func (t *tokenSource) refreshCandidates() []string {
	var out []string
	seen := map[string]bool{}
	add := func(v string) {
		v = strings.TrimSpace(v)
		if v != "" && !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	add(loadOAuthRefresh(oauthStatePath(), t.name))
	add(t.st.refresh)
	add(os.Getenv(t.cfg.RefreshEnv))
	return out
}

// mint exchanges one refresh token for an access token, adopting and persisting
// the rotated refresh token the portal hands back.
func (t *tokenSource) mint(ctx context.Context) error {
	cands := t.refreshCandidates()
	if len(cands) == 0 {
		return fmt.Errorf("no refresh token: set %s (or %s)", t.cfg.RefreshEnv, oauthStatePath())
	}
	var lastErr error
	for _, tok := range cands {
		out, err := t.exchange(ctx, tok)
		if err != nil {
			lastErr = err
			continue
		}
		next := tok
		if out.RefreshToken != "" && out.RefreshToken != tok {
			next = out.RefreshToken
			// Losing this write means the next restart falls back to a token the
			// portal may already have retired, so a failure here is loud.
			if err := saveOAuthRefresh(oauthStatePath(), t.name, next); err != nil {
				log.Printf("oauth: %s could not persist rotated refresh token to %s: %v",
					t.name, oauthStatePath(), err)
			}
		}
		t.st.refresh = next
		t.st.access = out.AccessToken
		ttl := time.Duration(out.ExpiresIn) * time.Second
		if ttl <= 0 {
			ttl = time.Hour
		}
		t.st.expiresAt = time.Now().Add(ttl)
		t.st.lastErr = nil
		return nil
	}
	return lastErr
}

type tokenReply struct {
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	ExpiresIn    int    `json:"expires_in"`
	TokenType    string `json:"token_type"`
}

func (t *tokenSource) exchange(ctx context.Context, refresh string) (tokenReply, error) {
	var out tokenReply
	form := url.Values{
		"grant_type": {"refresh_token"},
		"client_id":  {t.cfg.ClientID},
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimRight(t.cfg.PortalBase, "/")+"/api/oauth/token",
		strings.NewReader(form.Encode()))
	if err != nil {
		return out, fmt.Errorf("build token request: %w", err)
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	// The refresh token travels in its own header, not the body: that is the
	// contract the portal accepts, and it keeps it out of any body logging.
	req.Header.Set("x-nous-refresh-token", refresh)

	resp, err := t.net.Do(req)
	if err != nil {
		return out, fmt.Errorf("token transport: %w", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != 200 {
		detail := strings.TrimSpace(string(body))
		if len(detail) > 200 {
			detail = detail[:200]
		}
		return out, fmt.Errorf("token endpoint HTTP %d: %s", resp.StatusCode, detail)
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return out, fmt.Errorf("token decode: %w", err)
	}
	if out.AccessToken == "" {
		return out, fmt.Errorf("token endpoint returned no access_token")
	}
	return out, nil
}

// providerKey returns the bearer token to use for a provider, minting an OAuth
// access token when the provider is configured that way. Every route calls this
// rather than reading the environment directly, so a refreshed credential reaches
// chat, streaming and decision routes alike.
func providerKey(ctx context.Context, name string, p *Provider) (string, error) {
	if p.OAuth != nil {
		return oauthSourceFor(name, p.OAuth).Token(ctx)
	}
	key := os.Getenv(p.KeyEnv)
	if key == "" {
		return "", fmt.Errorf("no api key: set %s", p.KeyEnv)
	}
	return key, nil
}

// providerKeyPresent reports whether a provider has what it needs to authenticate,
// without minting anything: /health must stay cheap and side-effect free.
func providerKeyPresent(name string, p *Provider) bool {
	if p.OAuth != nil {
		if strings.TrimSpace(os.Getenv(p.OAuth.RefreshEnv)) != "" {
			return true
		}
		// A rotated token saved on disk counts too: after the first mint the
		// environment copy may be the one the portal has already retired.
		if loadOAuthRefresh(oauthStatePath(), name) != "" {
			return true
		}
		oauthMu.Lock()
		ts, ok := oauthSources[name]
		oauthMu.Unlock()
		if !ok {
			return false
		}
		ts.mu.Lock()
		defer ts.mu.Unlock()
		return ts.st.access != ""
	}
	return os.Getenv(p.KeyEnv) != ""
}
