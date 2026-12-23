use super::http;
use crate::oauth::{self, CALLBACK_HOST, CALLBACK_PATH, CALLBACK_PORT, OAuthTokens, Pkce};
use crate::redact::redacted_debug;
use crate::{
    cli_auth::{
        CliCredential, CliLoginOutcome, CliLoginSettings, CliSpawn, env_var, find_executable,
        home_dir, keychain_secret, nested_string, read_json_file, run_cli_command, run_cli_login,
        spawn_login_task, write_private_json_file,
    },
    error::{Error, Result},
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    types::{
        ChatRequest, ChatResponse, Content, ContentPart, FinishReason, MIN_THINKING_BUDGET,
        Message, ModelInfo, Role, Usage,
    },
};
use async_trait::async_trait;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, RwLock},
    time::Duration,
};
use url::Url;

/// Default Claude Code OAuth token refresh endpoint.
const CLAUDE_OAUTH_TOKEN_URL: &str = "https://platform.claude.com/v1/oauth/token";
/// Public Anthropic OAuth client id used by Claude Code CLI logins.
const CLAUDE_OAUTH_CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
/// Beta headers required when using a Claude subscription OAuth token.
const CLAUDE_OAUTH_BETAS: &str = "claude-code-20250219,oauth-2025-04-20";
const DEFAULT_CLAUDE_CLI_VERSION: &str = "2.1.0";
/// `max_tokens` used when the caller did not set one.
const DEFAULT_MAX_TOKENS: u32 = 1024;
/// Answer headroom placed above a thinking budget when the caller left
/// `max_tokens` unset.
///
/// Thinking tokens are billed against the same ceiling as the answer, so the
/// ceiling has to sit above the budget or Anthropic rejects the request.
const THINKING_MAX_TOKENS_HEADROOM: u32 = 4096;

/// Configuration for the Anthropic Messages API.
#[derive(Clone, Serialize, Deserialize)]
pub struct AnthropicConfig {
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    pub base_url: String,
    pub default_model: String,
    pub api_version: String,
    pub auth_hint: Option<String>,
    /// Path to the `claude` CLI binary used for CLI-driven login.
    #[serde(default)]
    pub cli_path: Option<PathBuf>,
    /// Override path for Claude Code's `.credentials.json` file.
    #[serde(default)]
    pub credentials_path: Option<PathBuf>,
    /// Claude CLI version reported in the `user-agent` header on OAuth requests.
    ///
    /// `None` uses the built-in default, which can go stale as Claude Code
    /// evolves; set this to match your installed CLI.
    #[serde(default)]
    pub claude_cli_version: Option<String>,
    /// Whether [`AuthProvider::logout`] also runs `claude auth logout`.
    ///
    /// Defaults to `false`: as a library, scoville clears only its own in-memory
    /// credentials, never the user's global Claude Code CLI login. Opt in
    /// explicitly when the host application owns the CLI installation.
    #[serde(default)]
    pub logout_cli: bool,
}

redacted_debug!(AnthropicConfig {
    api_key = optional,
    base_url,
    default_model,
    api_version,
    auth_hint,
    cli_path,
    credentials_path,
    claude_cli_version,
    logout_cli,
});

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
            base_url: "https://api.anthropic.com".to_owned(),
            default_model: "claude-sonnet-4-5".to_owned(),
            api_version: "2023-06-01".to_owned(),
            auth_hint: Some(
                "Set ANTHROPIC_API_KEY, or sign in with `claude auth login` / client.login(\"anthropic\", LoginOptions { interactive: true, .. })".to_owned(),
            ),
            cli_path: std::env::var_os("CLAUDE_CLI_PATH").map(PathBuf::from),
            credentials_path: None,
            claude_cli_version: None,
            logout_cli: false,
        }
    }
}

impl AnthropicConfig {
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }
    pub fn with_cli_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.cli_path = Some(path.into());
        self
    }
    pub fn with_credentials_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.credentials_path = Some(path.into());
        self
    }
    pub fn with_claude_cli_version(mut self, version: impl Into<String>) -> Self {
        self.claude_cli_version = Some(version.into());
        self
    }
    /// Allow [`AuthProvider::logout`] to also sign out of the global Claude CLI.
    pub fn with_logout_cli(mut self, logout_cli: bool) -> Self {
        self.logout_cli = logout_cli;
        self
    }
}

/// Anthropic provider (Messages API).
///
/// Supports both API keys (`ANTHROPIC_API_KEY`) and Claude subscription OAuth
/// credentials imported from the Claude Code CLI (`claude auth login`,
/// `~/.claude/.credentials.json`, `CLAUDE_CODE_OAUTH_TOKEN`).
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    config: AnthropicConfig,
    http: reqwest::Client,
    /// Credentials imported by [`AuthProvider::login`] (shared across clones).
    runtime: Arc<RwLock<Option<CliCredential>>>,
    /// Last background login failure, surfaced by `auth_status` instead of vanishing.
    login_error: Arc<RwLock<Option<String>>>,
}

#[derive(Clone)]
enum AnthropicAuth {
    ApiKey(String),
    GatewayToken(String),
    OAuth(CliCredential),
}

impl std::fmt::Debug for AnthropicAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ApiKey(_) => f.write_str("ApiKey(<redacted>)"),
            Self::GatewayToken(_) => f.write_str("GatewayToken(<redacted>)"),
            Self::OAuth(cred) => f.debug_tuple("OAuth").field(cred).finish(),
        }
    }
}

impl AnthropicProvider {
    pub fn new(config: AnthropicConfig) -> Result<Self> {
        let http = http::http_client(None)?;
        Ok(Self {
            config,
            http,
            runtime: Arc::new(RwLock::new(None)),
            login_error: Arc::new(RwLock::new(None)),
        })
    }

    pub fn from_env() -> Result<Self> {
        Self::new(AnthropicConfig::default())
    }

    pub fn config(&self) -> &AnthropicConfig {
        &self.config
    }

    fn endpoint(&self, path: &str) -> Result<Url> {
        http::join_url(&self.config.base_url, path)
    }

    fn last_login_error(&self) -> Option<String> {
        self.login_error.read().ok().and_then(|guard| guard.clone())
    }

    fn clear_login_error(&self) {
        if let Ok(mut guard) = self.login_error.write() {
            *guard = None;
        }
    }

    fn cached_credential(&self) -> Option<CliCredential> {
        let guard = self.runtime.read().ok()?;
        let cred = guard.clone()?;
        (!cred.is_expired()).then_some(cred)
    }

    fn set_runtime_credential(&self, cred: Option<CliCredential>) {
        if let Ok(mut guard) = self.runtime.write() {
            *guard = cred;
        }
    }

    fn resolve_auth(&self) -> Result<AnthropicAuth> {
        if let Some(key) = self
            .config
            .api_key
            .as_ref()
            .filter(|k| !k.trim().is_empty())
        {
            return Ok(AnthropicAuth::ApiKey(key.clone()));
        }
        if let Some(token) = env_var("ANTHROPIC_AUTH_TOKEN") {
            return Ok(AnthropicAuth::GatewayToken(token));
        }
        if let Some(cred) = self.cached_credential() {
            return Ok(AnthropicAuth::OAuth(cred));
        }
        if let Some(token) = env_var("CLAUDE_CODE_OAUTH_TOKEN") {
            return Ok(AnthropicAuth::OAuth(CliCredential::new(
                token,
                "CLAUDE_CODE_OAUTH_TOKEN",
            )));
        }
        if let Some(cred) = self.discover_file_credential() {
            if cred.is_expired() {
                return Err(Error::Auth(format!(
                    "Claude Code OAuth credentials from '{}' are expired; run `claude auth login` or call client.login(\"anthropic\", ...)",
                    cred.source
                )));
            }
            self.set_runtime_credential(Some(cred.clone()));
            return Ok(AnthropicAuth::OAuth(cred));
        }
        Err(Error::Auth(
            "no Anthropic credentials found (set ANTHROPIC_API_KEY or sign in via `claude auth login` / client.login(\"anthropic\", ...))".to_owned(),
        ))
    }

    /// Ensure a valid credential is available for HTTP requests (including refresh).
    async fn ensure_auth(&self) -> Result<()> {
        match self.resolve_auth() {
            Ok(AnthropicAuth::OAuth(_)) => {
                if self.cached_credential().is_none()
                    && let Some(cred) = self.discover_credential().await
                {
                    self.set_runtime_credential(Some(cred));
                }
                let _ = self.resolve_auth()?;
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(err) => {
                if let Some(cred) = self.discover_credential().await {
                    if cred.is_expired() {
                        return Err(Error::Auth(format!(
                            "Claude Code OAuth credentials from '{}' are expired; run `claude auth login`",
                            cred.source
                        )));
                    }
                    self.set_runtime_credential(Some(cred));
                    Ok(())
                } else {
                    Err(err)
                }
            }
        }
    }

    fn credential_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        if let Some(path) = &self.config.credentials_path {
            paths.push(path.clone());
        }
        if let Some(path) = env_var("CLAUDE_CODE_CREDENTIALS_PATH") {
            paths.push(PathBuf::from(path));
        }
        let base = env_var("CLAUDE_CONFIG_DIR")
            .map(PathBuf::from)
            .or_else(|| home_dir().map(|h| h.join(".claude")));
        if let Some(dir) = base {
            paths.push(dir.join(".credentials.json"));
        }
        paths
    }

    fn parse_claude_credentials(value: &serde_json::Value, source: &str) -> Option<CliCredential> {
        let oauth = value.get("claudeAiOauth")?.as_object()?;
        let token = oauth
            .get("accessToken")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        let mut cred = CliCredential::new(token, source);
        if let Some(refresh) = oauth
            .get("refreshToken")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            cred = cred.with_refresh_token(refresh);
        }
        if let Some(expires) = oauth.get("expiresAt").and_then(|v| v.as_u64()) {
            cred = cred.with_expiry_ms(expires);
        }
        if let Some(user) = oauth
            .get("subscriptionType")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            cred = cred.with_user(user);
        } else if let Some(email) = nested_string(value, &["oauthAccount", "emailAddress"]) {
            cred = cred.with_user(email);
        }
        Some(cred)
    }

    /// Best-effort synchronous discovery from env vars and the credentials file.
    fn discover_file_credential(&self) -> Option<CliCredential> {
        if let Some(token) = env_var("CLAUDE_CODE_OAUTH_TOKEN") {
            return Some(CliCredential::new(token, "CLAUDE_CODE_OAUTH_TOKEN"));
        }
        for path in self.credential_paths() {
            if let Some(value) = read_json_file(&path)
                && let Some(cred) =
                    Self::parse_claude_credentials(&value, &format!("file:{}", path.display()))
            {
                return Some(cred);
            }
        }
        None
    }

    /// Discover OAuth credentials from env, credentials file, or macOS Keychain.
    async fn discover_credential(&self) -> Option<CliCredential> {
        if let Some(cred) = self.cached_credential() {
            return Some(cred);
        }
        let mut cred = self.discover_file_credential();
        if cred.is_none() && cfg!(target_os = "macos") {
            cred = self.keychain_credential().await;
        }
        let mut cred = cred?;

        if cred.is_expired() {
            if let Some(refreshed) = self.refresh_oauth_credential(&cred).await {
                cred = refreshed;
            } else if let Some(keychain_cred) = self.keychain_credential().await {
                // macOS keychain may hold a fresher token than the plaintext file.
                cred = keychain_cred;
            }
        }
        Some(cred)
    }

    async fn keychain_credential(&self) -> Option<CliCredential> {
        let blob = keychain_secret("Claude Code-credentials")
            .await
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())?;
        Self::parse_claude_credentials(&blob, "macOS Keychain")
    }

    async fn refresh_oauth_credential(&self, cred: &CliCredential) -> Option<CliCredential> {
        let refresh_token = cred.refresh_token.as_ref()?;
        let url = env_var("SCOVILLE_CLAUDE_TOKEN_URL")
            .unwrap_or_else(|| CLAUDE_OAUTH_TOKEN_URL.to_owned());
        let resp = self
            .http
            .post(url)
            .header("anthropic-beta", CLAUDE_OAUTH_BETAS)
            .json(&serde_json::json!({
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": CLAUDE_OAUTH_CLIENT_ID,
            }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: serde_json::Value = resp.json().await.ok()?;
        let token = body.get("access_token")?.as_str()?.to_owned();
        // Keep the original source: a rotated refresh token must be written
        // back to the same credentials file that supplied it.
        let mut refreshed = CliCredential::new(token, cred.source.clone())
            .with_user(cred.user.clone().unwrap_or_default());
        if refreshed.user.as_deref() == Some("") {
            refreshed.user = None;
        }
        if let Some(refresh) = body.get("refresh_token").and_then(|v| v.as_str()) {
            refreshed = refreshed.with_refresh_token(refresh);
        }
        if let Some(expires_in) = body.get("expires_in").and_then(|v| v.as_u64()) {
            refreshed = refreshed.with_expiry_secs(crate::cli_auth::now_ms() / 1000 + expires_in);
        }
        Self::persist_refreshed_credential(cred, &refreshed);
        Some(refreshed)
    }

    /// Write refreshed OAuth tokens back to the CLI credentials file with
    /// owner-only permissions, so the next process does not reuse a rotated
    /// (already consumed) refresh token.
    fn persist_refreshed_credential(original: &CliCredential, refreshed: &CliCredential) {
        let Some(path) = original.source.strip_prefix("file:") else {
            return;
        };
        let path = PathBuf::from(path);
        if let Some(mut value) = read_json_file(&path)
            && let Some(oauth) = value
                .get_mut("claudeAiOauth")
                .and_then(|v| v.as_object_mut())
        {
            oauth.insert("accessToken".to_owned(), serde_json::json!(refreshed.token));
            if let Some(refresh) = &refreshed.refresh_token {
                oauth.insert("refreshToken".to_owned(), serde_json::json!(refresh));
            }
            if let Some(expires) = refreshed.expires_at_ms {
                oauth.insert("expiresAt".to_owned(), serde_json::json!(expires));
            }
            let _ = write_private_json_file(&path, &value);
        }
    }

    /// Sign in without the `claude` CLI: PKCE in the browser, the redirect
    /// caught on a loopback port, the code traded for tokens in the background.
    ///
    /// Returns as soon as the URL is known, the way Copilot's device flow does:
    /// the harness displays [`LoginAction::DeviceCode::verification_url`], and
    /// the credential appears in [`AuthProvider::auth_status`] once the human
    /// finishes. Nothing is written to stderr — presenting the URL is the
    /// harness's job, not this library's.
    async fn browser_login(&self, timeout: Duration) -> Result<LoginAction> {
        let pkce = Pkce::generate()?;
        let server = oauth::CallbackServer::bind(CALLBACK_HOST, CALLBACK_PORT, CALLBACK_PATH)
            .await?
            .with_state(pkce.verifier.clone());
        let redirect_uri = server.redirect_uri().to_owned();
        let url = oauth::authorize_url(&redirect_uri, &pkce)
            .map_err(|e| Error::Config(format!("could not build the authorize URL: {e}")))?;

        let http = self.http.clone();
        let runtime = self.runtime.clone();
        let login_error = self.login_error.clone();
        // The verifier travels with the task: it is both the `state` that
        // proves the redirect is ours and the `code_verifier` the token endpoint
        // checks against the challenge.
        let verifier = pkce.verifier.clone();
        spawn_login_task(
            login_error,
            move |credential| match runtime.write() {
                Ok(mut guard) => {
                    *guard = Some(credential);
                    None
                }
                Err(_) => {
                    Some("failed to store imported credential: state lock poisoned".to_owned())
                }
            },
            move || async move {
                let code = server.wait_for_code(timeout).await?;
                let tokens =
                    oauth::exchange_code(&http, &code, &verifier, &verifier, &redirect_uri).await?;
                Ok(Self::credential_from_tokens(&tokens))
            },
        );

        Ok(LoginAction::DeviceCode {
            message: "Sign in to Anthropic: open the URL and approve the request. \
                      Credentials are imported automatically once you do."
                .to_owned(),
            verification_url: url,
            user_code: None,
            details: BTreeMap::new(),
        })
    }

    /// Convert exchanged tokens into the credential the rest of the provider
    /// consumes, so a browser login and a CLI import are interchangeable.
    fn credential_from_tokens(tokens: &OAuthTokens) -> CliCredential {
        let mut cred = CliCredential::new(tokens.access_token.clone(), "anthropic browser login")
            .with_expiry_ms(tokens.expires_at_ms);
        if let Some(refresh) = tokens
            .refresh_token
            .as_deref()
            .map(str::trim)
            .filter(|refresh| !refresh.is_empty())
        {
            cred = cred.with_refresh_token(refresh);
        }
        cred
    }

    fn headers(&self) -> Result<HeaderMap> {
        let mut headers = http::json_headers();
        headers.insert(
            "anthropic-version",
            http::header_value("anthropic-version header", &self.config.api_version)?,
        );
        match self.resolve_auth()? {
            AnthropicAuth::ApiKey(key) => {
                headers.insert("x-api-key", http::header_value("Anthropic API key", &key)?);
            }
            AnthropicAuth::GatewayToken(token) => {
                headers.insert(AUTHORIZATION, http::bearer(&token)?);
            }
            AnthropicAuth::OAuth(cred) => {
                headers.insert(AUTHORIZATION, http::bearer(&cred.token)?);
                headers.insert(
                    "anthropic-beta",
                    HeaderValue::from_static(CLAUDE_OAUTH_BETAS),
                );
                // Anthropic requires Claude Code client identity headers on OAuth requests.
                let version = self
                    .config
                    .claude_cli_version
                    .as_deref()
                    .unwrap_or(DEFAULT_CLAUDE_CLI_VERSION);
                let user_agent =
                    HeaderValue::from_str(&format!("claude-cli/{version} (external, cli)"))
                        .map_err(|e| Error::Config(format!("invalid Claude CLI version: {e}")))?;
                headers.insert("user-agent", user_agent);
                headers.insert("x-app", HeaderValue::from_static("cli"));
            }
        }
        Ok(headers)
    }

    fn resolve_model(&self, request: &ChatRequest) -> String {
        request
            .model
            .clone()
            .unwrap_or_else(|| self.config.default_model.clone())
    }

    /// Build the Anthropic request body along with any non-breaking adjustments
    /// made to satisfy Anthropic's constraints, so responses can report them.
    fn build_chat_body_with_warnings(
        &self,
        request: &ChatRequest,
    ) -> Result<(serde_json::Value, Vec<String>)> {
        let mut warnings = Vec::new();
        let model = self.resolve_model(request);
        let (system, messages) = split_system_messages(&request.messages);
        let requested_budget = request.reasoning.as_ref().and_then(|r| r.budget_for());
        let (max_tokens, thinking_budget) = match requested_budget {
            Some(budget) => {
                let (mt, b) = resolve_thinking_limits(request.max_tokens, budget)?;
                if b < budget {
                    warnings.push(format!(
                        "thinking budget clamped from {budget} to {b} to fit max_tokens {mt}"
                    ));
                } else if request.max_tokens.is_none() {
                    warnings.push(format!(
                        "max_tokens raised to {mt} to clear thinking budget {budget}"
                    ));
                }
                (mt, Some(b))
            }
            None => (request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS), None),
        };
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
        });
        // Extended thinking is opt-in: without this block Anthropic emits no
        // `thinking_delta` at all, so the stream side would never fire.
        let thinking_enabled = thinking_budget.is_some();
        if let Some(budget) = thinking_budget {
            body["thinking"] = serde_json::json!({
                "type": "enabled",
                "budget_tokens": budget,
            });
        }
        if let Some(system) = system {
            body["system"] = serde_json::json!(system);
        }
        // Temperature is incompatible with extended thinking on Anthropic.
        if let Some(t) = request.temperature {
            if thinking_enabled {
                warnings
                    .push("temperature omitted: incompatible with extended thinking".to_owned());
            } else {
                body["temperature"] = serde_json::json!(t);
            }
        }
        if let Some(p) = request.top_p {
            body["top_p"] = serde_json::json!(p);
        }
        if !request.stop.is_empty() {
            // Anthropic accepts at most 4 stop sequences.
            let stop: Vec<String> = request.stop.iter().take(4).cloned().collect();
            if stop.len() < request.stop.len() {
                warnings.push(format!(
                    "stop_sequences truncated from {} to Anthropic's limit of 4",
                    request.stop.len()
                ));
            }
            body["stop_sequences"] = serde_json::json!(stop);
        }
        if !request.tools.is_empty() {
            body["tools"] = serde_json::json!(
                request
                    .tools
                    .iter()
                    .map(|t| {
                        serde_json::json!({
                            "name": t.name,
                            "description": t.description,
                            "input_schema": t.parameters,
                        })
                    })
                    .collect::<Vec<_>>()
            );
        }
        if let Some(tc) = &request.tool_choice {
            body["tool_choice"] = tool_choice_to_anthropic(tc);
        }
        if let Some(obj) = body.as_object_mut() {
            for (k, v) in &request.extra {
                obj.entry(k.clone()).or_insert(v.clone());
            }
        }
        Ok((body, warnings))
    }

    #[cfg(feature = "streaming")]
    async fn stream_response(
        &self,
        body: serde_json::Value,
        warnings: Vec<String>,
    ) -> Result<crate::streaming::EventStream> {
        let url = self.endpoint("/v1/messages")?;
        let headers = self.headers()?;
        let fallback_model = self.config.default_model.clone();
        let events = http::post_sse(
            &self.http,
            url,
            headers,
            &body,
            "anthropic",
            anthropic_error_message,
        )
        .await?;

        Ok(Box::pin(async_stream::try_stream! {
            use futures_util::StreamExt;

            let mut events = events;
            let mut state = AnthropicStreamState::new(fallback_model);

            while let Some(event) = events.next().await {
                let event = event?;
                if event.data.trim().is_empty() {
                    continue;
                }
                let payload: serde_json::Value = match serde_json::from_str(&event.data) {
                    Ok(v) => v,
                    Err(e) => {
                        yield crate::types::StreamEvent::Error {
                            message: format!("invalid SSE payload: {e}"),
                        };
                        return;
                    }
                };
                state.record_raw(&payload);

                let event_type = event
                    .event
                    .as_deref()
                    .or_else(|| payload.get("type").and_then(|v| v.as_str()))
                    .unwrap_or("");

                if let Some(message) = stream_error_message(event_type, &payload) {
                    yield crate::types::StreamEvent::Error { message };
                    return;
                }
                if let Some(stream_event) = state.apply(event_type, &payload) {
                    yield stream_event;
                }
            }

            yield crate::types::StreamEvent::Done {
                response: state.into_response(warnings),
            };
        }))
    }
}

/// Anthropic's stop vocabulary, shared by the streaming and non-streaming
/// paths so a new reason cannot be taught to one and forgotten in the other.
fn finish_reason_for_stop(reason: &str) -> FinishReason {
    match reason {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "max_tokens" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        _ => FinishReason::Unknown,
    }
}

/// Field accessors for the SSE payloads, so a handler reads as the wire
/// concept rather than a chain of `and_then(|v| v.as_*)`.
#[cfg(feature = "streaming")]
fn string_field(value: &serde_json::Value, key: &str) -> String {
    value
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_owned()
}

#[cfg(feature = "streaming")]
fn u32_field(value: &serde_json::Value, key: &str) -> Option<u32> {
    value.get(key).and_then(|v| v.as_u64()).map(|v| v as u32)
}

#[cfg(feature = "streaming")]
fn block_index(payload: &serde_json::Value) -> usize {
    payload.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize
}

/// An `error` event, or any payload carrying an `error` object, ends the stream.
#[cfg(feature = "streaming")]
fn stream_error_message(event_type: &str, payload: &serde_json::Value) -> Option<String> {
    if event_type != "error" && payload.get("error").is_none() {
        return None;
    }
    Some(
        crate::error::json_message(payload, &["error"])
            .unwrap_or_else(|| "unknown Anthropic stream error".to_owned()),
    )
}

/// State carried across one Anthropic SSE stream.
///
/// Extracted from `stream_response` so every wire event has a small named
/// handler instead of one long `match` sharing a dozen mutable locals.
#[cfg(feature = "streaming")]
#[derive(Default)]
struct AnthropicStreamState {
    acc: crate::streaming::StreamAccumulator,
    thinking_blocks: Vec<crate::types::ThinkingBlock>,
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
}

#[cfg(feature = "streaming")]
impl AnthropicStreamState {
    fn new(fallback_model: String) -> Self {
        let mut state = Self::default();
        state.acc.model = Some(fallback_model);
        state
    }

    fn record_raw(&mut self, payload: &serde_json::Value) {
        self.acc.raw = Some(payload.clone());
    }

    /// Fold one SSE event in, returning the event to emit (if any).
    fn apply(
        &mut self,
        event_type: &str,
        payload: &serde_json::Value,
    ) -> Option<crate::types::StreamEvent> {
        match event_type {
            "message_start" => self.message_start(payload),
            "content_block_start" => self.content_block_start(payload),
            "content_block_delta" => self.content_block_delta(payload),
            "message_delta" => self.message_delta(payload),
            _ => None,
        }
    }

    fn message_start(&mut self, payload: &serde_json::Value) -> Option<crate::types::StreamEvent> {
        let message = payload.get("message")?;
        if let Some(model) = message.get("model").and_then(|v| v.as_str()) {
            self.acc.model = Some(model.to_owned());
        }
        let usage = message.get("usage")?;
        self.input_tokens = u32_field(usage, "input_tokens");
        self.output_tokens = u32_field(usage, "output_tokens");
        Some(crate::types::StreamEvent::Metadata {
            value: usage.clone(),
        })
    }

    fn content_block_start(
        &mut self,
        payload: &serde_json::Value,
    ) -> Option<crate::types::StreamEvent> {
        let block = payload.get("content_block")?;
        match block.get("type").and_then(|v| v.as_str()) {
            Some("tool_use") => {
                let index = block_index(payload);
                let id = string_field(block, "id");
                let name = string_field(block, "name");
                self.acc.push_tool_call(index, Some(&id), Some(&name), "");
                Some(crate::types::StreamEvent::ToolCallDelta {
                    index,
                    id: Some(id),
                    name: Some(name),
                    arguments_delta: String::new(),
                })
            }
            Some("thinking") => {
                let thinking = string_field(block, "thinking");
                if !thinking.is_empty() {
                    self.acc.push_reasoning(&thinking);
                }
                self.thinking_blocks.push(crate::types::ThinkingBlock {
                    text: thinking,
                    signature: block
                        .get("signature")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned),
                });
                None
            }
            _ => None,
        }
    }

    fn content_block_delta(
        &mut self,
        payload: &serde_json::Value,
    ) -> Option<crate::types::StreamEvent> {
        let delta = payload.get("delta")?;
        match delta.get("type").and_then(|v| v.as_str()) {
            Some("text_delta") => {
                let text = string_field(delta, "text");
                if text.is_empty() {
                    return None;
                }
                self.acc.push_text(&text);
                Some(crate::types::StreamEvent::TextDelta { delta: text })
            }
            Some("thinking_delta") => {
                let text = string_field(delta, "thinking");
                if text.is_empty() {
                    return None;
                }
                self.acc.push_reasoning(&text);
                if let Some(block) = self.thinking_blocks.last_mut() {
                    block.text.push_str(&text);
                }
                Some(crate::types::StreamEvent::ReasoningDelta { delta: text })
            }
            Some("signature_delta") => {
                self.append_signature(delta);
                None
            }
            Some("input_json_delta") => {
                let partial = string_field(delta, "partial_json");
                if partial.is_empty() {
                    return None;
                }
                let index = block_index(payload);
                self.acc.push_tool_call(index, None, None, &partial);
                Some(crate::types::StreamEvent::ToolCallDelta {
                    index,
                    id: None,
                    name: None,
                    arguments_delta: partial,
                })
            }
            _ => None,
        }
    }

    /// A signature arrives in pieces and belongs to the block just opened.
    fn append_signature(&mut self, delta: &serde_json::Value) {
        let signature = string_field(delta, "signature");
        if signature.is_empty() {
            return;
        }
        if let Some(block) = self.thinking_blocks.last_mut() {
            match &mut block.signature {
                Some(existing) => existing.push_str(&signature),
                None => block.signature = Some(signature),
            }
        }
    }

    fn message_delta(&mut self, payload: &serde_json::Value) -> Option<crate::types::StreamEvent> {
        if let Some(delta) = payload.get("delta")
            && let Some(reason) = delta.get("stop_reason").and_then(|v| v.as_str())
        {
            self.acc.finish_reason = Some(finish_reason_for_stop(reason));
        }
        let usage = payload.get("usage")?;
        if let Some(tokens) = u32_field(usage, "output_tokens") {
            self.output_tokens = Some(tokens);
        }
        Some(crate::types::StreamEvent::Metadata {
            value: usage.clone(),
        })
    }

    /// Close the stream into the response the caller receives.
    fn into_response(self, warnings: Vec<String>) -> ChatResponse {
        let usage = Usage {
            prompt_tokens: self.input_tokens,
            completion_tokens: self.output_tokens,
            total_tokens: match (self.input_tokens, self.output_tokens) {
                (Some(input), Some(output)) => Some(input + output),
                _ => None,
            },
            cache_read_tokens: None,
            cache_write_tokens: None,
        };
        let mut response = self.acc.finish("anthropic", usage);
        if !self.thinking_blocks.is_empty() {
            response.message.reasoning = crate::types::join_thinking_text(&self.thinking_blocks);
            response.message.thinking_blocks = self.thinking_blocks;
        }
        response.with_warnings(warnings)
    }
}

#[async_trait]
impl InferenceProvider for AnthropicProvider {
    fn id(&self) -> &str {
        "anthropic"
    }
    fn display_name(&self) -> &str {
        "Anthropic"
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            id: self.id().to_owned(),
            display_name: self.display_name().to_owned(),
            capabilities: vec![
                "chat".into(),
                "tools".into(),
                "streaming".into(),
                "cli_login".into(),
            ],
            requires_auth: true,
            auth_hint: self.config.auth_hint.clone(),
            base_url: Some(self.config.base_url.clone()),
            metadata: BTreeMap::new(),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        // Anthropic has a models API; fall back to configured default if unavailable.
        let model = &self.config.default_model;
        let fallback = |warning: &dyn std::fmt::Display| fallback_models(model, warning);
        let url = match self.endpoint("/v1/models") {
            Ok(u) => u,
            Err(e) => return Ok(fallback(&e)),
        };
        let headers = match self.ensure_auth().await.and_then(|_| self.headers()) {
            Ok(h) => h,
            Err(e) => return Ok(fallback(&e)),
        };
        let resp = match self.http.get(url).headers(headers).send().await {
            Ok(r) => r,
            Err(e) => return Ok(fallback(&e)),
        };
        if !resp.status().is_success() {
            let err =
                crate::error::error_from_response("anthropic", resp, anthropic_error_message).await;
            return Ok(fallback(&err));
        }
        let body: serde_json::Value = match resp.json().await {
            Ok(b) => b,
            Err(e) => return Ok(fallback(&e)),
        };
        let models = body
            .get("data")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(ModelInfo::from_list_entry)
            .collect::<Vec<_>>();
        if models.is_empty() {
            Ok(vec![ModelInfo::fallback(
                &self.config.default_model,
                Some("anthropic"),
            )])
        } else {
            Ok(models)
        }
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        self.ensure_auth().await?;
        let (body, warnings) = self.build_chat_body_with_warnings(&request)?;
        let url = self.endpoint("/v1/messages")?;
        let resp = self
            .http
            .post(url)
            .headers(self.headers()?)
            .json(&body)
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(crate::error::error_from_response(
                "anthropic",
                resp,
                anthropic_error_message,
            )
            .await);
        }
        let raw: serde_json::Value = resp.json().await?;
        let response = parse_anthropic_response(raw)?;
        Ok(response.with_warnings(warnings))
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        self.ensure_auth().await?;
        let (mut body, warnings) = self.build_chat_body_with_warnings(&request)?;
        body["stream"] = serde_json::json!(true);
        self.stream_response(body, warnings).await
    }
}

#[async_trait]
impl AuthProvider for AnthropicProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let mut details = BTreeMap::new();
        let cli = find_executable(
            self.config.cli_path.clone(),
            Some("CLAUDE_CLI_PATH"),
            &["claude"],
        );
        details.insert("cli_available".to_owned(), serde_json::json!(cli.is_some()));

        let (state, message, user) = if self
            .config
            .api_key
            .as_ref()
            .is_some_and(|k| !k.trim().is_empty())
        {
            details.insert("auth_method".to_owned(), serde_json::json!("api_key"));
            (
                AuthState::LoggedIn,
                Some("ANTHROPIC_API_KEY is configured".to_owned()),
                None,
            )
        } else if env_var("ANTHROPIC_AUTH_TOKEN").is_some() {
            details.insert("auth_method".to_owned(), serde_json::json!("gateway_token"));
            details.insert(
                "credential_source".to_owned(),
                serde_json::json!("ANTHROPIC_AUTH_TOKEN"),
            );
            (
                AuthState::LoggedIn,
                Some("ANTHROPIC_AUTH_TOKEN is configured".to_owned()),
                None,
            )
        } else {
            let cred = match self.resolve_auth() {
                Ok(AnthropicAuth::OAuth(cred)) => Some(cred),
                _ => None,
            };
            let cred = match cred {
                Some(cred) if !cred.is_expired() => Some(cred),
                _ => self.discover_credential().await,
            };
            match cred {
                Some(cred) if !cred.is_expired() => {
                    details.insert("auth_method".to_owned(), serde_json::json!("oauth"));
                    details.insert(
                        "credential_source".to_owned(),
                        serde_json::json!(cred.source.clone()),
                    );
                    self.set_runtime_credential(Some(cred.clone()));
                    (
                        AuthState::LoggedIn,
                        Some(format!("Claude subscription OAuth credentials imported from {}", cred.source)),
                        cred.user,
                    )
                }
                Some(cred) => {
                    details.insert("auth_method".to_owned(), serde_json::json!("oauth"));
                    details.insert(
                        "credential_source".to_owned(),
                        serde_json::json!(cred.source.clone()),
                    );
                    (
                        AuthState::Expired,
                        Some(format!(
                            "Claude Code OAuth credentials from {} expired; run `claude auth login` or call client.login(\"anthropic\", LoginOptions {{ interactive: true, .. }})",
                            cred.source
                        )),
                        cred.user,
                    )
                }
                None => (
                    AuthState::LoggedOut,
                    Some("No Anthropic credentials. Set ANTHROPIC_API_KEY or sign in via `claude auth login` / client.login(\"anthropic\", LoginOptions { interactive: true, .. })".to_owned()),
                    None,
                ),
            }
        };

        // A background browser login can fail long after `login()` returned a
        // DeviceCode action. Surface that failure instead of dropping it.
        if let Some(error) = self.last_login_error() {
            details.insert("login_error".to_owned(), serde_json::json!(error));
            if state != AuthState::LoggedIn {
                let message = message.map_or_else(
                    || format!("Browser login failed: {error}"),
                    |m| format!("{m} (last browser login failed: {error})"),
                );
                return Ok(AuthStatus {
                    provider: "anthropic".to_owned(),
                    state,
                    user,
                    message: Some(message),
                    details,
                });
            }
        }

        Ok(AuthStatus {
            provider: "anthropic".to_owned(),
            state,
            user,
            message,
            details,
        })
    }

    async fn login(&self, options: LoginOptions) -> Result<LoginAction> {
        let settings = CliLoginSettings::from_options(&options, Duration::from_secs(180));

        let spawn = if settings.spawn {
            let Some(bin) = find_executable(
                self.config.cli_path.clone(),
                Some("CLAUDE_CLI_PATH"),
                &["claude"],
            ) else {
                // No Claude Code on this machine. Telling the user to install a
                // CLI just to obtain a subscription token is a worse answer
                // than running the OAuth flow ourselves — but only worth doing
                // when a human is there to open the URL.
                if settings.interactive {
                    return self.browser_login(settings.login_timeout).await;
                }
                return Ok(LoginAction::Instruction {
                    message: "Install Claude Code CLI (`claude`), run `claude auth login`, then call client.login(\"anthropic\", ...) to import credentials. Alternatively set ANTHROPIC_API_KEY.".to_owned(),
                });
            };
            let mut args = vec!["auth".to_owned(), "login".to_owned()];
            args.extend(settings.extra_args.iter().cloned());
            Some(CliSpawn {
                binary: bin,
                args,
                label: "claude auth login".to_owned(),
            })
        } else {
            None
        };

        match run_cli_login(&settings, spawn, || async {
            self.discover_credential().await
        })
        .await?
        {
            CliLoginOutcome::Found(cred) => {
                let source = cred.source.clone();
                let account = cred.user.clone();
                self.set_runtime_credential(Some(cred));
                self.clear_login_error();
                let as_user = account
                    .map(|user| format!(" as {user}"))
                    .unwrap_or_default();
                Ok(LoginAction::External {
                    message: format!(
                        "Signed in via Claude Code CLI{as_user}; credentials imported from {source}."
                    ),
                })
            }
            CliLoginOutcome::Expired => Ok(LoginAction::Instruction {
                message: "CLI login finished but credentials were not found; verify `claude auth status` and try again.".to_owned(),
            }),
            CliLoginOutcome::TimedOut => Ok(LoginAction::Instruction {
                message: "CLI login did not produce credentials before the timeout; check `claude auth status` or set ANTHROPIC_API_KEY.".to_owned(),
            }),
        }
    }

    /// Clear scoville's in-memory credentials.
    ///
    /// The global Claude Code CLI login is untouched unless
    /// [`AnthropicConfig::logout_cli`] was explicitly enabled.
    async fn logout(&self) -> Result<()> {
        self.set_runtime_credential(None);
        self.clear_login_error();
        if !self.config.logout_cli {
            return Ok(());
        }
        if let Some(bin) = find_executable(
            self.config.cli_path.clone(),
            Some("CLAUDE_CLI_PATH"),
            &["claude"],
        ) {
            let output = run_cli_command(
                &bin,
                &["auth".to_owned(), "logout".to_owned()],
                false,
                Duration::from_secs(15),
            )
            .await?;
            if !output.success() {
                return Err(Error::Auth(format!(
                    "`claude auth logout` failed: {}",
                    output.combined()
                )));
            }
            Ok(())
        } else {
            Err(Error::Unsupported(
                "logout_cli is enabled but Claude Code CLI not found; clear ~/.claude/.credentials.json or ANTHROPIC_API_KEY manually".to_owned(),
            ))
        }
    }
}

/// Anthropic error bodies carry the diagnosis under `error` (a message or a
/// bare string); a miss or a blank falls through to the raw-body dump that
/// `error_from_response` and `post_sse` apply when the extractor returns
/// `None`.
fn anthropic_error_message(raw: &serde_json::Value) -> Option<String> {
    crate::error::json_message(raw, &["error"])
}

/// Anthropic's tool-choice vocabulary — `auto`/`none`/`any`/`tool` — unlike
/// the OpenAI-compatible wire's `auto`/`none`/`required`/`{"type":"function"}`.
fn tool_choice_to_anthropic(tc: &crate::types::ToolChoice) -> serde_json::Value {
    match tc {
        crate::types::ToolChoice::Auto => serde_json::json!({"type":"auto"}),
        crate::types::ToolChoice::None => serde_json::json!({"type":"none"}),
        crate::types::ToolChoice::Required => serde_json::json!({"type":"any"}),
        crate::types::ToolChoice::Named(name) => {
            serde_json::json!({"type":"tool","name":name})
        }
    }
}

/// Single-model fallback with the failure recorded in `raw`, so callers can
/// tell a broken key/endpoint from a working one that exposes one model.
fn fallback_models(id: &str, warning: &dyn std::fmt::Display) -> Vec<ModelInfo> {
    let mut info = ModelInfo::fallback(id, Some("anthropic"));
    info.raw = Some(serde_json::json!({"warning": warning.to_string()}));
    vec![info]
}

/// Resolve `(max_tokens, budget)` for a request carrying a thinking budget.
///
/// Anthropic rejects the whole request when `max_tokens` does not exceed
/// `budget_tokens`. When the caller left `max_tokens` unset, we raise the
/// ceiling above the budget. When the caller set `max_tokens`, we clamp the
/// budget down to fit (`max_tokens - headroom`) so we never silently inflate
/// spend. An impossible ceiling is reported as [`Error::InvalidRequest`]
/// rather than sent to the API.
fn resolve_thinking_limits(requested: Option<u32>, budget: u32) -> Result<(u32, u32)> {
    match requested {
        None => {
            let floor = budget.saturating_add(THINKING_MAX_TOKENS_HEADROOM);
            Ok((floor, budget))
        }
        Some(max) => {
            if max <= MIN_THINKING_BUDGET {
                return Err(Error::InvalidRequest(format!(
                    "max_tokens ({max}) is too small for extended thinking (budget >= {MIN_THINKING_BUDGET}, and max_tokens must exceed budget)"
                )));
            }
            let headroom = THINKING_MAX_TOKENS_HEADROOM.min(max.saturating_sub(1));
            let clamped = max
                .saturating_sub(headroom)
                .max(MIN_THINKING_BUDGET)
                .min(max.saturating_sub(1))
                .min(budget);
            Ok((max, clamped))
        }
    }
}

/// Convert unified content to the Anthropic wire shape.
///
/// `Content::Text` stays a plain string. `Content::Parts` becomes a block
/// array, so an image survives the round trip instead of being flattened into
/// its URL text — Anthropic would otherwise read a `data:` URL as prose rather
/// than see the picture.
fn content_to_anthropic(content: &Content) -> serde_json::Value {
    match content {
        Content::Text(text) => serde_json::json!(text),
        Content::Parts(parts) => {
            let mut blocks: Vec<serde_json::Value> = Vec::new();
            for part in parts {
                match part {
                    ContentPart::Text { text } => {
                        if !text.is_empty() {
                            blocks.push(serde_json::json!({"type": "text", "text": text}));
                        }
                    }
                    ContentPart::ImageUrl { url } => {
                        if let Some(source) = image_source(url) {
                            blocks.push(serde_json::json!({"type": "image", "source": source}));
                        }
                    }
                    ContentPart::Json { value } => blocks.push(serde_json::json!({
                        "type": "text",
                        "text": value.to_string(),
                    })),
                }
            }
            serde_json::Value::Array(blocks)
        }
    }
}

/// Anthropic `image.source` for one URL: a `data:` URL becomes a base64
/// source, anything else a `url` source. Non-base64 data URLs are dropped —
/// Anthropic only accepts raw base64 there.
fn image_source(url: &str) -> Option<serde_json::Value> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',')?;
        let mut media_type = "image/png";
        let mut is_base64 = false;
        for param in meta.split(';') {
            if param.is_empty() {
                continue;
            }
            if param == "base64" {
                is_base64 = true;
            } else {
                media_type = param;
            }
        }
        return is_base64.then(
            || serde_json::json!({"type": "base64", "media_type": media_type, "data": data}),
        );
    }
    Some(serde_json::json!({"type": "url", "url": url}))
}

fn split_system_messages(messages: &[Message]) -> (Option<String>, Vec<serde_json::Value>) {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out: Vec<serde_json::Value> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        match msg.role {
            Role::System => {
                system_parts.push(msg.content.text());
                i += 1;
            }
            Role::User => {
                out.push(serde_json::json!({
                    "role": "user",
                    "content": content_to_anthropic(&msg.content),
                }));
                i += 1;
            }
            Role::Assistant => {
                let has_thinking = !msg.thinking_blocks.is_empty()
                    || msg.reasoning.as_ref().is_some_and(|s| !s.is_empty());
                // Plain-text turns keep the string form every server accepts;
                // Parts, tool calls, or thinking blocks need the block array.
                if !has_thinking
                    && msg.tool_calls.is_empty()
                    && matches!(msg.content, Content::Text(_))
                {
                    out.push(serde_json::json!({"role":"assistant","content": msg.content.text()}));
                } else {
                    let mut blocks: Vec<serde_json::Value> = Vec::new();
                    // Thinking blocks must be replayed with signatures.
                    if !msg.thinking_blocks.is_empty() {
                        for b in &msg.thinking_blocks {
                            let mut block =
                                serde_json::json!({"type":"thinking","thinking": b.text});
                            if let Some(sig) = &b.signature {
                                block["signature"] = serde_json::json!(sig);
                            }
                            blocks.push(block);
                        }
                    } else if let Some(reasoning) = &msg.reasoning
                        && !reasoning.is_empty()
                    {
                        blocks.push(serde_json::json!({"type":"thinking","thinking": reasoning}));
                    }
                    match content_to_anthropic(&msg.content) {
                        serde_json::Value::Array(items) => blocks.extend(items),
                        other => {
                            // preserve non-empty text string as a text block
                            if let Some(s) = other.as_str() {
                                if !s.is_empty() {
                                    blocks.push(serde_json::json!({"type":"text","text":s}));
                                }
                            } else {
                                blocks.push(other);
                            }
                        }
                    }
                    for tc in &msg.tool_calls {
                        let input = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                            .unwrap_or_else(|_| serde_json::json!({"_raw": tc.arguments}));
                        blocks.push(serde_json::json!({"type":"tool_use","id": tc.id, "name": tc.name, "input": input}));
                    }
                    if blocks.is_empty() {
                        blocks.push(serde_json::json!({"type":"text","text":""}));
                    }
                    out.push(serde_json::json!({"role":"assistant","content": blocks}));
                }
                i += 1;
            }
            Role::Tool => {
                // Anthropic expects tool results as a user message with tool_result blocks.
                // Consecutive tool results must be coalesced into one user message; a
                // system message interleaved between them is hoisted rather than
                // allowed to split the run, since tool_result blocks must immediately
                // follow their tool_use.
                let mut tool_results: Vec<serde_json::Value> = Vec::new();
                while i < messages.len() {
                    match messages[i].role {
                        Role::Tool => {
                            let t = &messages[i];
                            tool_results.push(serde_json::json!({
                                "type":"tool_result",
                                "tool_use_id": t.tool_call_id.clone().unwrap_or_default(),
                                "content": t.content.text()
                            }));
                        }
                        Role::System => {
                            system_parts.push(messages[i].content.text());
                        }
                        _ => break,
                    }
                    i += 1;
                }
                out.push(serde_json::json!({"role":"user","content": tool_results}));
            }
        }
    }
    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };
    (system, out)
}

fn parse_anthropic_response(raw: serde_json::Value) -> Result<ChatResponse> {
    let model = raw
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_owned();
    let mut text = String::new();
    let mut thinking_blocks: Vec<crate::types::ThinkingBlock> = Vec::new();
    let mut tool_calls = Vec::new();
    if let Some(content) = raw.get("content").and_then(|v| v.as_array()) {
        for block in content {
            match block.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                        text.push_str(t);
                    }
                }
                Some("thinking") => {
                    let t = block.get("thinking").and_then(|v| v.as_str()).unwrap_or("");
                    let signature = block
                        .get("signature")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_owned());
                    if !t.is_empty() || signature.is_some() {
                        thinking_blocks.push(crate::types::ThinkingBlock {
                            text: t.to_owned(),
                            signature,
                        });
                    }
                }
                Some("tool_use") => {
                    let id = block
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_owned();
                    let name = block
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_owned();
                    let arguments = block
                        .get("input")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}))
                        .to_string();
                    tool_calls.push(crate::types::ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
                _ => {}
            }
        }
    }
    let mut message = Message::assistant(text);
    message.tool_calls = tool_calls;
    if !thinking_blocks.is_empty() {
        message.reasoning = crate::types::join_thinking_text(&thinking_blocks);
        message.thinking_blocks = thinking_blocks;
    }

    let finish_reason = raw
        .get("stop_reason")
        .and_then(|v| v.as_str())
        .map(finish_reason_for_stop);
    let usage = raw
        .get("usage")
        .map(|u| Usage {
            prompt_tokens: u
                .get("input_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            completion_tokens: u
                .get("output_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            total_tokens: None,
            // Anthropic bills cache reads/writes separately from `input_tokens`,
            // which already excludes them — the buckets map straight through.
            cache_read_tokens: u
                .get("cache_read_input_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            cache_write_tokens: u
                .get("cache_creation_input_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
        })
        .unwrap_or_default();
    let total = match (usage.prompt_tokens, usage.completion_tokens) {
        (Some(a), Some(b)) => Some(a + b),
        _ => None,
    };

    Ok(ChatResponse {
        provider: "anthropic".to_owned(),
        model,
        message,
        finish_reason,
        usage: Usage {
            total_tokens: total,
            ..usage
        },
        raw: Some(raw),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli_auth::now_ms;
    use crate::types::{MIN_THINKING_BUDGET, Reasoning};
    use serde_json::json;

    fn provider() -> AnthropicProvider {
        AnthropicProvider::new(AnthropicConfig::default().with_api_key("test-key"))
            .expect("provider")
    }

    fn body(request: &ChatRequest) -> Result<serde_json::Value> {
        provider()
            .build_chat_body_with_warnings(request)
            .map(|(body, _)| body)
    }

    #[cfg(feature = "streaming")]
    fn stream_state() -> AnthropicStreamState {
        AnthropicStreamState::new("claude-sonnet-4-5".to_owned())
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn text_deltas_accumulate_into_one_answer() {
        let mut state = stream_state();
        let first = state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "text_delta", "text": "hel"}}),
        );
        assert!(
            matches!(first, Some(crate::types::StreamEvent::TextDelta { delta }) if delta == "hel")
        );
        state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "text_delta", "text": "lo"}}),
        );
        assert_eq!(state.into_response(vec![]).message.content.text(), "hello");
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn an_empty_text_delta_emits_nothing() {
        let mut state = stream_state();
        let event = state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "text_delta", "text": ""}}),
        );
        assert!(event.is_none());
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn thinking_text_and_signature_land_on_the_same_block() {
        let mut state = stream_state();
        let opened = state.apply(
            "content_block_start",
            &json!({"index": 0, "content_block": {"type": "thinking", "thinking": "u"}}),
        );
        assert!(opened.is_none(), "opening a block emits no event");
        state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "thinking_delta", "thinking": "mbrella"}}),
        );
        state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "signature_delta", "signature": "sig"}}),
        );
        let response = state.into_response(vec![]);
        assert_eq!(response.message.reasoning.as_deref(), Some("umbrella"));
        let blocks = &response.message.thinking_blocks;
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].text, "umbrella");
        assert_eq!(blocks[0].signature.as_deref(), Some("sig"));
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn tool_arguments_arrive_in_fragments_under_one_index() {
        let mut state = stream_state();
        state.apply(
            "content_block_start",
            &json!({
                "index": 1,
                "content_block": {"type": "tool_use", "id": "tu_1", "name": "get_weather"}
            }),
        );
        state.apply(
            "content_block_delta",
            &json!({"index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":"}}),
        );
        state.apply(
            "content_block_delta",
            &json!({"index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"Rome\"}"}}),
        );
        let response = state.into_response(vec![]);
        assert_eq!(response.message.tool_calls.len(), 1);
        let call = &response.message.tool_calls[0];
        assert_eq!(call.id, "tu_1");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments, "{\"city\":\"Rome\"}");
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn usage_from_both_events_becomes_one_total() {
        let mut state = stream_state();
        state.apply(
            "message_start",
            &json!({"message": {"model": "claude-sonnet-4-5", "usage": {"input_tokens": 12, "output_tokens": 1}}}),
        );
        state.apply(
            "message_delta",
            &json!({"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 40}}),
        );
        let response = state.into_response(vec![]);
        assert_eq!(response.usage.prompt_tokens, Some(12));
        assert_eq!(response.usage.completion_tokens, Some(40));
        assert_eq!(response.usage.total_tokens, Some(52));
        assert_eq!(response.finish_reason, Some(FinishReason::Stop));
        assert_eq!(response.model, "claude-sonnet-4-5");
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn an_unseen_model_falls_back_to_the_configured_default() {
        let state = stream_state();
        assert_eq!(state.into_response(vec![]).model, "claude-sonnet-4-5");
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn an_error_event_reports_its_message_or_a_fallback() {
        let described = json!({"type": "error", "error": {"message": "overloaded"}});
        assert_eq!(
            stream_error_message("error", &described).as_deref(),
            Some("overloaded")
        );

        // An error object without a message still ends the stream, just
        // without a diagnosis to offer.
        let bare = json!({"type": "error", "error": {"type": "overloaded_error"}});
        assert_eq!(
            stream_error_message("error", &bare).as_deref(),
            Some("unknown Anthropic stream error")
        );

        // A normal event carrying no `error` is not an error at all.
        assert!(stream_error_message("message_start", &json!({})).is_none());
    }

    /// The wire vocabulary is Anthropic's own — `any` where OpenAI says
    /// `required`; the wire test pins it end-to-end, this pins the mapping
    /// itself so a typo cannot ride through unnoticed.
    #[test]
    fn tool_choice_maps_to_the_anthropic_wire_format() {
        use crate::types::ToolChoice;
        assert_eq!(
            tool_choice_to_anthropic(&ToolChoice::Auto),
            json!({"type": "auto"})
        );
        assert_eq!(
            tool_choice_to_anthropic(&ToolChoice::None),
            json!({"type": "none"})
        );
        assert_eq!(
            tool_choice_to_anthropic(&ToolChoice::Required),
            json!({"type": "any"})
        );
        assert_eq!(
            tool_choice_to_anthropic(&ToolChoice::Named("search".to_owned())),
            json!({"type": "tool", "name": "search"})
        );
    }

    /// A browser login has to yield the same credential shape a CLI import
    /// does, or `headers()` and the refresh path would not see it.
    #[test]
    fn browser_login_tokens_become_a_usable_credential() {
        let tokens = crate::oauth::OAuthTokens::from_response(
            &json!({
                "access_token": "sk-ant-oat01-token",
                "refresh_token": "sk-ant-ort01-token",
                "expires_in": 3600,
            }),
            now_ms(),
        )
        .expect("tokens");

        let cred = AnthropicProvider::credential_from_tokens(&tokens);
        assert_eq!(cred.token, "sk-ant-oat01-token");
        assert_eq!(cred.refresh_token.as_deref(), Some("sk-ant-ort01-token"));
        // Expiry must survive: a credential that looks unexpired forever would
        // never be refreshed, and a credential that looks expired would be
        // refreshed on every single request.
        assert!(!cred.is_expired());
        assert_eq!(cred.expires_at_ms, Some(tokens.expires_at_ms));
    }

    /// A blank refresh token is dropped rather than stored, because the refresh
    /// path keys off `refresh_token` being present and would otherwise attempt
    /// a refresh with an empty string on every request.
    #[test]
    fn a_blank_refresh_token_is_not_stored() {
        let tokens = crate::oauth::OAuthTokens::from_response(
            &json!({"access_token": "at", "refresh_token": "   ", "expires_in": 60}),
            now_ms(),
        )
        .expect("tokens");
        assert_eq!(
            AnthropicProvider::credential_from_tokens(&tokens).refresh_token,
            None
        );
    }

    /// Thinking is opt-in on Anthropic: no `reasoning` means no `thinking` key,
    /// so requests that never asked for it stay byte-identical.
    #[test]
    fn anthropic_omits_thinking_when_not_requested() {
        let body = body(&ChatRequest::new(vec![Message::user("hi")])).expect("body");
        assert!(body.get("thinking").is_none());
        assert_eq!(body["max_tokens"], json!(DEFAULT_MAX_TOKENS));
    }

    /// The wire shape Anthropic accepts for extended thinking.
    #[test]
    fn anthropic_sends_an_enabled_thinking_block() {
        let body =
            body(&ChatRequest::new(vec![Message::user("hi")]).reasoning(Reasoning::budget(4096)))
                .expect("body");
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 4096})
        );
    }

    /// Anthropic has no effort knob, so an effort-only request is mapped onto a
    /// budget. Without that mapping it would silently ask for nothing.
    #[test]
    fn anthropic_maps_effort_onto_a_budget() {
        let body = body(&ChatRequest::new(vec![Message::user("hi")]).reasoning(Reasoning::low()))
            .expect("body");
        assert_eq!(
            body["thinking"]["budget_tokens"],
            json!(MIN_THINKING_BUDGET)
        );
    }

    /// The 400 this prevents: Anthropic rejects the request when `max_tokens`
    /// does not exceed `budget_tokens`. When the caller set a ceiling, we clamp
    /// the budget down to fit rather than secretly inflating their spend.
    #[test]
    fn anthropic_clamps_thinking_budget_to_caller_max_tokens() {
        let clamped = body(
            &ChatRequest::new(vec![Message::user("hi")])
                .max_tokens(2048)
                .reasoning(Reasoning::budget(4096)),
        )
        .expect("body");
        assert_eq!(clamped["max_tokens"], json!(2048));
        let budget = clamped["thinking"]["budget_tokens"]
            .as_u64()
            .expect("number");
        assert!(budget < 2048, "ceiling must clear the budget");
        assert!(budget >= MIN_THINKING_BUDGET as u64);
        // A ceiling that can already fit the budget leaves both untouched.
        let kept = body(
            &ChatRequest::new(vec![Message::user("hi")])
                .max_tokens(16_384)
                .reasoning(Reasoning::budget(4096)),
        )
        .expect("body");
        assert_eq!(kept["max_tokens"], json!(16_384));
        assert_eq!(kept["thinking"]["budget_tokens"], json!(4096));
        // When max_tokens was unset, the ceiling rises above the budget.
        let raised =
            body(&ChatRequest::new(vec![Message::user("hi")]).reasoning(Reasoning::budget(4096)))
                .expect("body");
        assert!(raised["max_tokens"].as_u64().expect("number") > 4096);
        // An impossible ceiling is rejected locally.
        assert!(
            body(
                &ChatRequest::new(vec![Message::user("hi")])
                    .max_tokens(512)
                    .reasoning(Reasoning::budget(4096)),
            )
            .is_err()
        );
    }

    /// An explicit `extra` passthrough still wins over the derived thinking
    /// block, so callers can reach shapes Scoville does not model yet.
    #[test]
    fn anthropic_extra_cannot_clobber_a_known_field() {
        let body = body(
            &ChatRequest::new(vec![Message::user("hi")])
                .extra("model", json!("sneaky"))
                .extra("thinking", json!({"type": "disabled"})),
        )
        .expect("body");
        assert_eq!(
            body["model"],
            json!(AnthropicConfig::default().default_model)
        );
    }

    /// Plain text keeps the string form; only Parts need blocks.
    #[test]
    fn anthropic_text_content_stays_a_plain_string() {
        assert_eq!(
            content_to_anthropic(&Content::Text("hi".into())),
            json!("hi")
        );
    }

    /// The regression this fixes: Parts were flattened with `content.text()`,
    /// so an image reached Anthropic as a base64 string instead of an image
    /// block — the model read the payload instead of seeing the picture.
    #[test]
    fn anthropic_parts_content_becomes_blocks() {
        let content = Content::Parts(vec![
            ContentPart::Text {
                text: "look".into(),
            },
            ContentPart::ImageUrl {
                url: "data:image/png;base64,QUJD".into(),
            },
        ]);
        assert_eq!(
            content_to_anthropic(&content),
            json!([
                {"type": "text", "text": "look"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "QUJD"
                }},
            ])
        );
    }

    /// Empty text parts are skipped so the block array never carries an empty
    /// text block, which Anthropic rejects.
    #[test]
    fn anthropic_skips_empty_text_parts() {
        let content = Content::Parts(vec![ContentPart::Text {
            text: String::new(),
        }]);
        assert_eq!(content_to_anthropic(&content), json!([]));
    }

    /// Remote URLs use Anthropic's `url` source; only base64 data URLs become
    /// `base64` sources, and a non-base64 data URL is dropped rather than sent
    /// in a shape the API rejects.
    #[test]
    fn anthropic_image_source_covers_data_and_remote_urls() {
        assert_eq!(
            image_source("data:image/jpeg;base64,/9j/"),
            Some(json!({"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}))
        );
        assert_eq!(
            image_source("https://example.com/a.png"),
            Some(json!({"type": "url", "url": "https://example.com/a.png"}))
        );
        assert_eq!(image_source("data:image/png,notbase64"), None);
    }

    /// Thinking blocks are reasoning, not answer text — the bug this fixes was
    /// them being discarded entirely.
    #[test]
    fn anthropic_response_collects_thinking_blocks() {
        let raw = json!({
            "model": "claude-stream",
            "content": [
                {"type": "thinking", "thinking": "ponder"},
                {"type": "text", "text": "answer"},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2},
        });
        let response = parse_anthropic_response(raw).expect("response");
        assert_eq!(response.text(), "answer");
        assert_eq!(response.message.reasoning.as_deref(), Some("ponder"));
    }

    /// Anthropic reports cache reads/writes separately from `input_tokens`,
    /// which already excludes them — the buckets map straight through, and
    /// total_tokens stays prompt+completion, not cache-inflated.
    #[test]
    fn anthropic_response_maps_cache_buckets_through() {
        let raw = json!({
            "model": "claude-cache",
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_input_tokens": 800,
                "cache_creation_input_tokens": 200,
            },
        });
        let response = parse_anthropic_response(raw).expect("response");
        assert_eq!(response.usage.prompt_tokens, Some(100));
        assert_eq!(response.usage.cache_read_tokens, Some(800));
        assert_eq!(response.usage.cache_write_tokens, Some(200));
        assert_eq!(response.usage.total_tokens, Some(150));
    }

    /// No thinking block means `None`, never an empty string.
    #[test]
    fn anthropic_response_without_thinking_leaves_it_none() {
        let raw = json!({
            "model": "claude-stream",
            "content": [{"type": "text", "text": "hi"}],
        });
        let response = parse_anthropic_response(raw).expect("response");
        assert_eq!(response.message.reasoning, None);
    }

    #[test]
    fn parses_full_claude_credentials_file() {
        let value = json!({
            "claudeAiOauth": {
                "accessToken": "sk-ant-oat01-token",
                "refreshToken": "sk-ant-ort01-refresh",
                "expiresAt": 4_102_444_800_000_u64,
                "scopes": ["user:inference"],
                "subscriptionType": "max"
            }
        });
        let cred =
            AnthropicProvider::parse_claude_credentials(&value, "file:test").expect("credential");
        assert_eq!(cred.token, "sk-ant-oat01-token");
        assert_eq!(cred.refresh_token.as_deref(), Some("sk-ant-ort01-refresh"));
        assert_eq!(cred.expires_at_ms, Some(4_102_444_800_000));
        assert_eq!(cred.user.as_deref(), Some("max"));
        assert!(!cred.is_expired());
    }

    #[test]
    fn falls_back_to_oauth_account_email_for_user() {
        let value = json!({
            "claudeAiOauth": {"accessToken": "sk-ant-oat01-token"},
            "oauthAccount": {"emailAddress": "mike@example.com"}
        });
        let cred =
            AnthropicProvider::parse_claude_credentials(&value, "file:test").expect("credential");
        assert_eq!(cred.user.as_deref(), Some("mike@example.com"));
        assert!(cred.refresh_token.is_none());
        assert!(cred.expires_at_ms.is_none());
    }

    #[test]
    fn subscription_type_wins_over_account_email() {
        let value = json!({
            "claudeAiOauth": {"accessToken": "t", "subscriptionType": "pro"},
            "oauthAccount": {"emailAddress": "mike@example.com"}
        });
        let cred =
            AnthropicProvider::parse_claude_credentials(&value, "file:test").expect("credential");
        assert_eq!(cred.user.as_deref(), Some("pro"));
    }

    #[test]
    fn rejects_credentials_without_a_usable_access_token() {
        // Missing block entirely.
        assert!(AnthropicProvider::parse_claude_credentials(&json!({}), "file:test").is_none());
        // Block present but no token.
        assert!(
            AnthropicProvider::parse_claude_credentials(
                &json!({"claudeAiOauth": {"refreshToken": "r"}}),
                "file:test"
            )
            .is_none()
        );
        // Blank token must not be accepted.
        assert!(
            AnthropicProvider::parse_claude_credentials(
                &json!({"claudeAiOauth": {"accessToken": "   "}}),
                "file:test"
            )
            .is_none()
        );
        // Non-string token must not be accepted.
        assert!(
            AnthropicProvider::parse_claude_credentials(
                &json!({"claudeAiOauth": {"accessToken": 42}}),
                "file:test"
            )
            .is_none()
        );
    }

    #[test]
    fn trims_whitespace_around_access_token() {
        let value = json!({"claudeAiOauth": {"accessToken": "  sk-ant-oat01-token  "}});
        let cred =
            AnthropicProvider::parse_claude_credentials(&value, "file:test").expect("credential");
        assert_eq!(cred.token, "sk-ant-oat01-token");
    }

    #[test]
    fn expired_credentials_are_detected_with_skew() {
        let past = CliCredential::new("t", "file:test").with_expiry_ms(now_ms().saturating_sub(1));
        assert!(past.is_expired());
        // A token expiring in 30s is already treated as expired (60s skew).
        let soon = CliCredential::new("t", "file:test").with_expiry_secs(now_ms() / 1000 + 30);
        assert!(soon.is_expired());
        let later = CliCredential::new("t", "file:test").with_expiry_secs(now_ms() / 1000 + 3600);
        assert!(!later.is_expired());
    }

    #[test]
    fn credentials_path_prefers_explicit_override() {
        let provider = AnthropicProvider::new(
            AnthropicConfig::default().with_credentials_path("/tmp/explicit-creds.json"),
        )
        .expect("provider");
        let paths = provider.credential_paths();
        assert_eq!(
            paths.first().map(|p| p.display().to_string()),
            Some("/tmp/explicit-creds.json".to_owned())
        );
    }

    #[test]
    fn api_key_takes_precedence_over_other_credentials() {
        let provider =
            AnthropicProvider::new(AnthropicConfig::default().with_api_key("sk-ant-api01-key"))
                .expect("provider");
        match provider.resolve_auth().expect("auth") {
            AnthropicAuth::ApiKey(key) => assert_eq!(key, "sk-ant-api01-key"),
            other => panic!("expected api key, got {other:?}"),
        }
    }

    #[test]
    fn oauth_headers_carry_claude_code_identity() {
        let provider = AnthropicProvider::new(AnthropicConfig::default()).expect("provider");
        provider.set_runtime_credential(Some(
            CliCredential::new("sk-ant-oat01-token", "file:test").with_user("max"),
        ));
        let headers = provider.headers().expect("headers");
        assert_eq!(
            headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()),
            Some("Bearer sk-ant-oat01-token")
        );
        assert_eq!(
            headers.get("anthropic-beta").and_then(|v| v.to_str().ok()),
            Some(CLAUDE_OAUTH_BETAS)
        );
        assert_eq!(
            headers.get("x-app").and_then(|v| v.to_str().ok()),
            Some("cli")
        );
        // OAuth requests must not carry the x-api-key header.
        assert!(headers.get("x-api-key").is_none());
    }

    #[test]
    fn api_key_headers_use_x_api_key_only() {
        let provider =
            AnthropicProvider::new(AnthropicConfig::default().with_api_key("sk-ant-api01-key"))
                .expect("provider");
        let headers = provider.headers().expect("headers");
        assert_eq!(
            headers.get("x-api-key").and_then(|v| v.to_str().ok()),
            Some("sk-ant-api01-key")
        );
        assert!(headers.get(AUTHORIZATION).is_none());
        assert!(headers.get("anthropic-beta").is_none());
    }

    /// A system message wedged between parallel tool results must not split
    /// them into separate user messages: Anthropic requires all tool_result
    /// blocks to follow their tool_use together.
    #[test]
    fn interleaved_system_messages_do_not_split_tool_results() {
        let first = Message::tool("a", "one");
        let second = Message::tool("b", "two");
        let (system, messages) = split_system_messages(&[
            Message::system("rules"),
            first,
            Message::system("note"),
            second,
        ]);
        assert_eq!(system.as_deref(), Some("rules\n\nnote"));
        assert_eq!(messages.len(), 1, "one user message for both results");
        assert_eq!(messages[0]["role"], "user");
        let blocks = messages[0]["content"].as_array().expect("blocks");
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["tool_use_id"], "a");
        assert_eq!(blocks[1]["tool_use_id"], "b");
    }
}
