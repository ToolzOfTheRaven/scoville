//! GitHub credential discovery and the Copilot token exchange.
//!
//! Copilot never accepts a GitHub token directly: the long-lived credential is
//! swapped for a short-lived Copilot bearer token at
//! `/copilot_internal/v2/token`. This module owns both halves — finding a GitHub
//! token wherever the CLI, the environment, a config file or the OS keychain
//! might have left one, and exchanging it.

use std::path::PathBuf;

use super::CopilotProvider;
use super::wire::{COPILOT_EDITOR_PLUGIN_VERSION, COPILOT_EDITOR_VERSION, COPILOT_USER_AGENT};
use crate::cli_auth::{
    CliCredential, env_var, first_string_in_map, first_string_in_objects, home_dir,
    keychain_secret, probe_secret, read_json_file,
};
use crate::error::{Error, Result};
use crate::providers::http;

/// Copilot tokens are short-lived; refresh this long before they actually lapse.
const COPILOT_EXPIRY_SKEW_SECS: u64 = 300;

/// Environment variables checked for a GitHub token, in precedence order.
const GITHUB_TOKEN_VARS: [&str; 3] = ["COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"];

/// Cached Copilot session state, shared with the provider by `Arc`.
#[derive(Debug, Default)]
pub(super) struct CopilotRuntime {
    /// Long-lived GitHub OAuth/PAT token discovered from the CLI or environment.
    github_token: Option<CliCredential>,
    /// Short-lived Copilot bearer token exchanged from the GitHub token.
    copilot_token: Option<CliCredential>,
}

impl CopilotRuntime {
    fn github_token(&self) -> Option<CliCredential> {
        self.github_token.clone()
    }

    fn usable_copilot_token(&self) -> Option<CliCredential> {
        self.copilot_token
            .as_ref()
            .filter(|cred| !cred.is_expired())
            .cloned()
    }

    /// Store a GitHub token, discarding any session derived from the old one.
    pub(super) fn store(&mut self, github: CliCredential) {
        // A fresh GitHub token invalidates any session derived from the old one.
        self.github_token = Some(github);
        self.copilot_token = None;
    }

    fn store_session(&mut self, github: CliCredential, copilot: CliCredential) {
        self.github_token = Some(github);
        self.copilot_token = Some(copilot);
    }
}

/// Discover a GitHub token from env vars, CLI config files, keychain, or `gh`.
pub(super) async fn discover_github_token(provider: &CopilotProvider) -> Option<CliCredential> {
    for name in GITHUB_TOKEN_VARS {
        if let Some(token) = env_var(name) {
            return Some(CliCredential::new(token, name));
        }
    }
    if let Some(cred) = provider.runtime.read().ok().and_then(|g| g.github_token()) {
        return Some(cred);
    }

    if let Some(token) = token_from_copilot_home().or_else(token_from_legacy_configs) {
        return Some(token);
    }
    if let Some(token) = keychain_github_token().await {
        return Some(token);
    }
    probe_secret("gh", &["auth", "token"])
        .await
        .map(|token| CliCredential::new(token, "gh auth token"))
}

/// Read `~/.copilot/config.json`, honouring `COPILOT_HOME`.
fn token_from_copilot_home() -> Option<CliCredential> {
    let dir = env_var("COPILOT_HOME")
        .map(PathBuf::from)
        .or_else(|| home_dir().map(|h| h.join(".copilot")))?;
    let path = dir.join("config.json");
    let value = read_json_file(&path)?;
    let token = github_token_from_copilot_config(&value)?;
    Some(CliCredential::new(
        token,
        format!("file:{}", path.display()),
    ))
}

/// Read the legacy `~/.config/github-copilot/{apps,hosts}.json` pair.
fn token_from_legacy_configs() -> Option<CliCredential> {
    let dir = home_dir()?.join(".config").join("github-copilot");
    for file in ["apps.json", "hosts.json"] {
        let path = dir.join(file);
        // A missing file is not a dead end: the other one may still hold a token.
        let Some(value) = read_json_file(&path) else {
            continue;
        };
        if let Some(token) = github_token_from_legacy_config(&value) {
            return Some(CliCredential::new(
                token,
                format!("file:{}", path.display()),
            ));
        }
    }
    None
}

/// Pull a token out of the CLI's own config shape (`copilot_tokens` / `copilotTokens`).
pub(super) fn github_token_from_copilot_config(value: &serde_json::Value) -> Option<String> {
    for key in ["copilot_tokens", "copilotTokens"] {
        let Some(map) = value.get(key).and_then(|v| v.as_object()) else {
            continue;
        };
        for key in ["github.com", "github", "token", "oauth_token"] {
            if let Some(token) = non_empty_str(map.get(key)) {
                return Some(token);
            }
        }
        // Fall back to the first string value in the token map.
        if let Some(token) = map.values().find_map(|v| non_empty_str(Some(v))) {
            return Some(token);
        }
    }
    first_string_in_map(
        value,
        &["oauth_token", "oauthToken", "github_token", "token"],
    )
}

/// Pull a token out of the legacy flat or host-nested config shape.
pub(super) fn github_token_from_legacy_config(value: &serde_json::Value) -> Option<String> {
    let keys = &["oauth_token", "oauthToken", "accessToken", "token"];
    if let Some(token) = first_string_in_map(value, keys) {
        return Some(token);
    }
    if let Some(token) = first_string_in_objects(value, keys) {
        return Some(token);
    }
    // hosts.json / apps.json can nest tokens under host or app ids.
    value
        .as_object()?
        .values()
        .filter_map(|v| first_string_in_map(v, keys).or_else(|| first_string_in_objects(v, keys)))
        .find(|s| !s.is_empty())
}

/// Trim a JSON string value, rejecting blanks so they are never mistaken for tokens.
fn non_empty_str(value: Option<&serde_json::Value>) -> Option<String> {
    value
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Read the token from the OS credential store.
async fn keychain_github_token() -> Option<CliCredential> {
    // Off macOS there is no `security` binary, so the probe degrades to
    // `None` and the Linux secret-tool branch below takes over.
    if let Some(blob) = keychain_secret("copilot-cli").await {
        let source = "macOS Keychain";
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(&blob)
            && let Some(token) = github_token_from_copilot_config(&value)
        {
            return Some(CliCredential::new(token, source));
        }
        return Some(CliCredential::new(blob, source));
    }
    #[cfg(target_os = "linux")]
    if let Some(token) = probe_secret("secret-tool", &["lookup", "service", "copilot-cli"]).await {
        return Some(CliCredential::new(token, "secret-tool"));
    }
    None
}

/// Exchange a GitHub OAuth token for a short-lived Copilot API token.
///
/// GitHub rejects this endpoint unless the request looks like it comes from an
/// editor, so the `Editor-*` headers are not decoration. The body is read as
/// text before parsing: on a rejected exchange GitHub answers with a non-JSON
/// body, and parsing it eagerly turned every 401 into an opaque "error
/// decoding response body" that hid the real status.
pub(super) async fn exchange_copilot_token(
    provider: &CopilotProvider,
    gh: &CliCredential,
) -> Result<CliCredential> {
    let url = http::join_url(
        &provider.config.github_api_url,
        "/copilot_internal/v2/token",
    )?;
    let resp = provider
        .http
        .get(url)
        .header("Authorization", http::bearer(&gh.token)?)
        .header("Accept", "application/json")
        .header("User-Agent", COPILOT_USER_AGENT)
        .header("Editor-Version", COPILOT_EDITOR_VERSION)
        .header("Editor-Plugin-Version", COPILOT_EDITOR_PLUGIN_VERSION)
        .header("Copilot-Integration-Id", "vscode-chat")
        .send()
        .await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    let body: serde_json::Value =
        serde_json::from_str(text.trim()).unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        return Err(Error::Auth(format!(
            "GitHub Copilot token exchange failed ({status}): {}",
            exchange_error_message(&body, &text)
        )));
    }
    session_credential(&body, gh)
}

/// Build the session credential from a successful exchange response.
fn session_credential(body: &serde_json::Value, gh: &CliCredential) -> Result<CliCredential> {
    let token = body
        .get("token")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::Auth("Copilot token exchange response missing 'token'".to_owned()))?;
    let mut cred = CliCredential::new(token, format!("{} -> token exchange", gh.source));
    if let Some(expires_at) = body.get("expires_at").and_then(|v| v.as_u64()) {
        cred = cred.with_expiry_secs(expires_at.saturating_sub(COPILOT_EXPIRY_SKEW_SECS));
    }
    // Honor proxy-ep: rewrite proxy.* -> api.* and use it as the API base.
    if let Some(endpoint) = body
        .get("proxy-ep")
        .and_then(|v| v.as_str())
        .and_then(api_url_from_proxy_ep)
    {
        cred = cred.with_endpoint(endpoint);
    }
    Ok(cred)
}

/// Derive the Copilot API base URL from a token exchange `proxy-ep` hostname.
///
/// The token exchange returns e.g. `proxy.individual.githubcopilot.com`, while
/// chat completions go to `https://api.individual.githubcopilot.com`.
pub(super) fn api_url_from_proxy_ep(proxy_ep: &str) -> Option<String> {
    let host = proxy_ep.trim().trim_end_matches('/');
    if host.is_empty() {
        return None;
    }
    // Accept both a bare host and a full URL, so an endpoint override remains usable.
    let host = host
        .strip_prefix("https://")
        .or_else(|| host.strip_prefix("http://"))
        .unwrap_or(host);
    let api_host = if let Some(rest) = host.strip_prefix("proxy.") {
        format!("api.{rest}")
    } else if host.starts_with("api.") {
        host.to_owned()
    } else {
        return None;
    };
    Some(format!("https://{api_host}"))
}

/// Describe a failed token exchange, preferring GitHub's own message over the raw body.
pub(super) fn exchange_error_message(body: &serde_json::Value, text: &str) -> String {
    crate::error::json_message(body, &["message", "error", "error_description"]).unwrap_or_else(
        || {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                "empty response body".to_owned()
            } else {
                crate::error::truncate_str(trimmed, 200)
            }
        },
    )
}

/// Return a valid Copilot bearer token, refreshing it when necessary.
pub(super) async fn copilot_credential(provider: &CopilotProvider) -> Result<CliCredential> {
    if let Some(cred) = provider
        .runtime
        .read()
        .ok()
        .and_then(|g| g.usable_copilot_token())
    {
        return Ok(cred);
    }
    let gh = discover_github_token(provider).await.ok_or_else(|| {
        Error::Auth(
            "no GitHub Copilot credentials found (run `copilot login` or call client.login(\"copilot\", LoginOptions { interactive: true, .. }))".to_owned(),
        )
    })?;
    let copilot = exchange_copilot_token(provider, &gh).await?;
    if let Ok(mut guard) = provider.runtime.write() {
        guard.store_session(gh, copilot.clone());
    }
    Ok(copilot)
}

/// Store a freshly imported GitHub token, discarding the stale session.
pub(super) fn store_github_token(provider: &CopilotProvider, credential: CliCredential) {
    if let Ok(mut guard) = provider.runtime.write() {
        guard.store(credential);
    }
}

/// Drop the cached session, as logout does.
pub(super) fn clear_runtime(provider: &CopilotProvider) {
    if let Ok(mut guard) = provider.runtime.write() {
        *guard = CopilotRuntime::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn copilot_config_reads_token_map() {
        let value = json!({"copilotTokens": {"github.com": " gho_camel "}});
        assert_eq!(
            github_token_from_copilot_config(&value),
            Some("gho_camel".to_owned())
        );

        let snake = json!({"copilot_tokens": {"github.com": "gho_snake"}});
        assert_eq!(
            github_token_from_copilot_config(&snake),
            Some("gho_snake".to_owned())
        );
    }

    #[test]
    fn copilot_config_falls_back_to_first_token_in_map() {
        // An unknown host key should still yield the token rather than nothing.
        let value = json!({"copilotTokens": {"github.enterprise.com": "gho_ent"}});
        assert_eq!(
            github_token_from_copilot_config(&value),
            Some("gho_ent".to_owned())
        );
    }

    #[test]
    fn copilot_config_reads_flat_token_fields() {
        for key in ["oauth_token", "oauthToken", "github_token", "token"] {
            let value = json!({ key: "gho_flat" });
            assert_eq!(
                github_token_from_copilot_config(&value),
                Some("gho_flat".to_owned()),
                "key {key} should be recognised"
            );
        }
    }

    #[test]
    fn copilot_config_rejects_blank_and_missing_tokens() {
        let blank = json!({"copilotTokens": {"github.com": "   "}});
        assert_eq!(github_token_from_copilot_config(&blank), None);
        assert_eq!(
            github_token_from_copilot_config(&json!({"version": 2})),
            None
        );
        // Non-string values must not be mistaken for tokens.
        assert_eq!(
            github_token_from_copilot_config(&json!({"token": 42})),
            None
        );
    }

    #[test]
    fn legacy_config_reads_flat_and_host_nested_tokens() {
        let flat = json!({"oauth_token": "gho_flat"});
        assert_eq!(
            github_token_from_legacy_config(&flat),
            Some("gho_flat".to_owned())
        );

        // hosts.json nests the token under the host id.
        let hosts = json!({"github.com": {"oauth_token": "gho_host", "scopes": "repo"}});
        assert_eq!(
            github_token_from_legacy_config(&hosts),
            Some("gho_host".to_owned())
        );
    }

    #[test]
    fn legacy_config_reads_array_shaped_apps_json() {
        let apps = json!([{"id": "github.com", "oauth_token": "gho_app"}]);
        assert_eq!(
            github_token_from_legacy_config(&apps),
            Some("gho_app".to_owned())
        );
        assert_eq!(github_token_from_legacy_config(&json!([])), None);
    }

    #[test]
    fn legacy_config_skips_entries_without_tokens() {
        let value =
            json!({"github.com": {"scopes": "repo"}, "other": {"oauth_token": "gho_second"}});
        assert_eq!(
            github_token_from_legacy_config(&value),
            Some("gho_second".to_owned())
        );
    }

    #[test]
    fn proxy_ep_becomes_the_api_base() {
        assert_eq!(
            api_url_from_proxy_ep("proxy.individual.githubcopilot.com").as_deref(),
            Some("https://api.individual.githubcopilot.com")
        );
        // A full URL (or a trailing slash) still maps to the api host.
        assert_eq!(
            api_url_from_proxy_ep("https://proxy.individual.githubcopilot.com/").as_deref(),
            Some("https://api.individual.githubcopilot.com")
        );
        // An api. host passes straight through.
        assert_eq!(
            api_url_from_proxy_ep("api.business.githubcopilot.com").as_deref(),
            Some("https://api.business.githubcopilot.com")
        );
        // Anything else is rejected rather than guessed.
        assert_eq!(api_url_from_proxy_ep("example.com"), None);
        assert_eq!(api_url_from_proxy_ep("   "), None);
    }
}
