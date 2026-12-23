use super::http;
#[cfg(feature = "streaming")]
use crate::types::rebrand_event;
use crate::{
    cli_auth::{
        CliCredential, CliLoginOutcome, CliLoginSettings, CliSpawn, env_var, find_executable,
        first_string_in_map, first_string_in_objects, home_dir, keychain_secret, probe_secret,
        read_json_file, run_cli_command, run_cli_login, spawn_login_task,
    },
    error::{Error, Result},
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    providers::openai_compatible::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, ChatResponse, ModelInfo, rebrand_response},
};
use async_trait::async_trait;
#[cfg(feature = "streaming")]
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, RwLock},
    time::Duration,
};

mod device_flow;
use device_flow::{DeviceFlowPoll, poll_device_flow, start_device_flow};

/// Default GitHub API base used for Copilot token exchange.
const DEFAULT_GITHUB_API_URL: &str = "https://api.github.com";
/// Default Copilot OpenAI-compatible API base.
const DEFAULT_COPILOT_API_URL: &str = "https://api.githubcopilot.com";
/// Headers GitHub requires on Copilot API calls; requests without them are rejected.
pub(super) const COPILOT_USER_AGENT: &str = "GitHubCopilotChat/0.24.0";
const COPILOT_EDITOR_VERSION: &str = "vscode/1.104.0";
const COPILOT_EDITOR_PLUGIN_VERSION: &str = "copilot-chat/0.24.0";
/// Copilot tokens are short-lived; refresh this long before they actually lapse.
const COPILOT_EXPIRY_SKEW_SECS: u64 = 300;
/// Default model used when CLI credentials are imported and no model is specified.
const DEFAULT_COPILOT_MODEL: &str = "gpt-4o";

/// How to connect to GitHub Copilot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CopilotMode {
    /// Authenticate via the GitHub Copilot CLI (`copilot login`) and call
    /// Copilot's OpenAI-compatible HTTP API using exchanged session tokens.
    Cli,
    /// Use an OpenAI-compatible endpoint that fronts Copilot.
    OpenAiCompatible(OpenAiCompatibleConfig),
    /// Copilot is managed externally by a dedicated SDK/runtime.
    External,
}

/// Configuration for Copilot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopilotConfig {
    pub mode: CopilotMode,
    /// Path to Copilot CLI binary (used for status/login).
    pub cli_path: Option<PathBuf>,
    /// Optional default model.
    pub default_model: Option<String>,
    pub auth_hint: Option<String>,
    /// GitHub API base for the Copilot token exchange (override for GitHub Enterprise/tests).
    #[serde(default = "default_github_api_url")]
    pub github_api_url: String,
    /// Copilot API base for chat completions (override for GitHub Enterprise/tests).
    #[serde(default = "default_copilot_api_url")]
    pub copilot_api_url: String,
}

fn default_github_api_url() -> String {
    DEFAULT_GITHUB_API_URL.to_owned()
}

fn default_copilot_api_url() -> String {
    DEFAULT_COPILOT_API_URL.to_owned()
}

impl Default for CopilotConfig {
    fn default() -> Self {
        Self {
            mode: CopilotMode::Cli,
            cli_path: std::env::var_os("COPILOT_CLI_PATH").map(PathBuf::from),
            default_model: None,
            auth_hint: Some(
                "Run `copilot login` (or call client.login(\"copilot\", LoginOptions { interactive: true, .. })) to import GitHub Copilot CLI credentials. Alternatively configure an OpenAI-compatible proxy with CopilotConfig::openai_compatible(...).".to_owned(),
            ),
            github_api_url: default_github_api_url(),
            copilot_api_url: default_copilot_api_url(),
        }
    }
}

impl CopilotConfig {
    /// Use an OpenAI-compatible proxy endpoint for Copilot.
    pub fn openai_compatible(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let mut cfg = OpenAiCompatibleConfig::new("copilot", "GitHub Copilot", base_url);
        cfg.api_key = api_key;
        cfg.auth_hint = Some("Configure the Copilot proxy endpoint and credentials.".to_owned());
        Self {
            mode: CopilotMode::OpenAiCompatible(cfg),
            cli_path: std::env::var_os("COPILOT_CLI_PATH").map(PathBuf::from),
            default_model: None,
            auth_hint: Some("Using OpenAI-compatible Copilot proxy.".to_owned()),
            github_api_url: default_github_api_url(),
            copilot_api_url: default_copilot_api_url(),
        }
    }

    /// Defer Copilot session management to an external SDK/adapter.
    ///
    /// Use this when your harness owns the Copilot lifecycle via `copilot-sdk`
    /// and registers a `CopilotSessionAdapter` with the client. The trait lives
    /// behind the `copilot` feature, so it is not linked from here.
    pub fn external() -> Self {
        Self {
            mode: CopilotMode::External,
            cli_path: std::env::var_os("COPILOT_CLI_PATH").map(PathBuf::from),
            default_model: None,
            auth_hint: Some(
                "Implement CopilotSessionAdapter and call register_copilot_adapter(...), or use CopilotConfig::default() for CLI-driven login.".to_owned(),
            ),
            github_api_url: default_github_api_url(),
            copilot_api_url: default_copilot_api_url(),
        }
    }

    /// Set the model used when a request names none.
    ///
    /// In [`CopilotMode::OpenAiCompatible`] this is also pushed into the inner
    /// proxy config, so the two cannot drift apart.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        if let CopilotMode::OpenAiCompatible(cfg) = &mut self.mode {
            cfg.default_model = self.default_model.clone();
        }
        self
    }

    /// Override where the Copilot CLI is found, bypassing `PATH`.
    pub fn with_cli_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.cli_path = Some(path.into());
        self
    }

    /// Override GitHub/Copilot API endpoints (useful for GitHub Enterprise or tests).
    pub fn with_endpoints(
        mut self,
        github_api_url: impl Into<String>,
        copilot_api_url: impl Into<String>,
    ) -> Self {
        self.github_api_url = github_api_url.into();
        self.copilot_api_url = copilot_api_url.into();
        self
    }
}

#[derive(Debug, Default)]
struct CopilotRuntime {
    /// Long-lived GitHub OAuth/PAT token discovered from the CLI or environment.
    github_token: Option<CliCredential>,
    /// Short-lived Copilot bearer token exchanged from the GitHub token.
    copilot_token: Option<CliCredential>,
}

/// GitHub Copilot provider.
///
/// By default ([`CopilotMode::Cli`]) it imports credentials from the GitHub
/// Copilot CLI (`copilot login`, `~/.copilot/config.json`, OS keychain, `gh auth token`)
/// and exchanges them for Copilot API tokens automatically. Proxy and external
/// SDK adapter modes are also supported.
#[derive(Debug, Clone)]
pub struct CopilotProvider {
    config: CopilotConfig,
    inner: Option<OpenAiCompatibleProvider>,
    http: reqwest::Client,
    runtime: Arc<RwLock<CopilotRuntime>>,
    /// Last background login failure, surfaced by `auth_status` instead of
    /// vanishing into the spawned task.
    login_error: Arc<RwLock<Option<String>>>,
}

impl CopilotProvider {
    /// Build the provider, standing up the inner proxy provider only in
    /// [`CopilotMode::OpenAiCompatible`]. Fails if the HTTP client or that inner
    /// provider cannot be constructed.
    pub fn new(config: CopilotConfig) -> Result<Self> {
        let http = http::http_client(None)?;
        let inner = match &config.mode {
            CopilotMode::OpenAiCompatible(cfg) => Some(OpenAiCompatibleProvider::new(cfg.clone())?),
            CopilotMode::Cli | CopilotMode::External => None,
        };
        Ok(Self {
            config,
            inner,
            http,
            runtime: Arc::new(RwLock::new(CopilotRuntime::default())),
            login_error: Arc::new(RwLock::new(None)),
        })
    }

    /// Build from the environment, using CLI-discovery defaults.
    pub fn from_env() -> Result<Self> {
        Self::new(CopilotConfig::default())
    }

    /// The config this provider was built from.
    pub fn config(&self) -> &CopilotConfig {
        &self.config
    }

    fn last_login_error(&self) -> Option<String> {
        self.login_error.read().ok().and_then(|guard| guard.clone())
    }

    fn clear_login_error(&self) {
        if let Ok(mut guard) = self.login_error.write() {
            *guard = None;
        }
    }

    fn external_error() -> Error {
        Error::Unsupported(
            "CopilotProvider is configured as External. Use CopilotConfig::default() for CLI-driven login, CopilotConfig::openai_compatible(...) for a proxy endpoint, or implement InferenceProvider using the `copilot-sdk` crate for native JSON-RPC Copilot sessions.".to_owned(),
        )
    }

    fn cli_available(&self) -> bool {
        find_executable(
            self.config.cli_path.clone(),
            Some("COPILOT_CLI_PATH"),
            &["copilot"],
        )
        .is_some()
    }

    /// Discover a GitHub token from env vars, CLI config files, keychain, or `gh`.
    async fn discover_github_token(&self) -> Option<CliCredential> {
        for name in ["COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"] {
            if let Some(token) = env_var(name) {
                return Some(CliCredential::new(token, name));
            }
        }
        if let Ok(guard) = self.runtime.read()
            && let Some(cred) = &guard.github_token
        {
            return Some(cred.clone());
        }

        let copilot_home = env_var("COPILOT_HOME")
            .map(PathBuf::from)
            .or_else(|| home_dir().map(|h| h.join(".copilot")));
        if let Some(dir) = copilot_home {
            let path = dir.join("config.json");
            if let Some(value) = read_json_file(&path) {
                let source = format!("file:{}", path.display());
                if let Some(token) = Self::github_token_from_copilot_config(&value) {
                    return Some(CliCredential::new(token, source));
                }
            }
        }

        if let Some(home) = home_dir() {
            let dir = home.join(".config").join("github-copilot");
            for file in ["apps.json", "hosts.json"] {
                let path = dir.join(file);
                if let Some(value) = read_json_file(&path)
                    && let Some(token) = Self::github_token_from_legacy_config(&value)
                {
                    return Some(CliCredential::new(
                        token,
                        format!("file:{}", path.display()),
                    ));
                }
            }
        }

        if let Some(token) = self.keychain_github_token().await {
            return Some(token);
        }
        probe_secret("gh", &["auth", "token"])
            .await
            .map(|token| CliCredential::new(token, "gh auth token"))
    }

    fn github_token_from_copilot_config(value: &serde_json::Value) -> Option<String> {
        for key in ["copilot_tokens", "copilotTokens"] {
            if let Some(map) = value.get(key).and_then(|v| v.as_object()) {
                for key in ["github.com", "github", "token", "oauth_token"] {
                    if let Some(token) = map
                        .get(key)
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        return Some(token.to_owned());
                    }
                }
                // Fall back to the first string value in the token map.
                if let Some(token) = map.values().find_map(|v| {
                    v.as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                }) {
                    return Some(token);
                }
            }
        }
        first_string_in_map(
            value,
            &["oauth_token", "oauthToken", "github_token", "token"],
        )
    }

    fn github_token_from_legacy_config(value: &serde_json::Value) -> Option<String> {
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
            .filter_map(|v| {
                first_string_in_map(v, keys).or_else(|| first_string_in_objects(v, keys))
            })
            .find(|s| !s.is_empty())
    }

    async fn keychain_github_token(&self) -> Option<CliCredential> {
        // Off macOS there is no `security` binary, so the probe degrades to
        // `None` and the Linux secret-tool branch below takes over.
        if let Some(blob) = keychain_secret("copilot-cli").await {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&blob)
                && let Some(token) = Self::github_token_from_copilot_config(&value)
            {
                return Some(CliCredential::new(token, "macOS Keychain"));
            }
            return Some(CliCredential::new(blob, "macOS Keychain"));
        }
        #[cfg(target_os = "linux")]
        if let Some(token) =
            probe_secret("secret-tool", &["lookup", "service", "copilot-cli"]).await
        {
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
    async fn exchange_copilot_token(&self, gh: &CliCredential) -> Result<CliCredential> {
        let url = http::join_url(&self.config.github_api_url, "/copilot_internal/v2/token")?;
        let resp = self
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
        let token = body
            .get("token")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::Auth("Copilot token exchange response missing \'token'".to_owned())
            })?;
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

    /// Return a valid Copilot bearer token, refreshing it when necessary.
    async fn copilot_credential(&self) -> Result<CliCredential> {
        if let Ok(guard) = self.runtime.read()
            && let Some(cred) = &guard.copilot_token
            && !cred.is_expired()
        {
            return Ok(cred.clone());
        }
        let gh = self.discover_github_token().await.ok_or_else(|| {
            Error::Auth(
                "no GitHub Copilot credentials found (run `copilot login` or call client.login(\"copilot\", LoginOptions { interactive: true, .. }))".to_owned(),
            )
        })?;
        let copilot = self.exchange_copilot_token(&gh).await?;
        if let Ok(mut guard) = self.runtime.write() {
            guard.github_token = Some(gh);
            guard.copilot_token = Some(copilot.clone());
        }
        Ok(copilot)
    }

    /// Build the OpenAI-compatible config for an exchanged Copilot credential,
    /// shared by `list_models`, `chat` and `chat_stream`.
    fn copilot_http_config(
        &self,
        token: &CliCredential,
        request: Option<&ChatRequest>,
    ) -> OpenAiCompatibleConfig {
        let base_url = token
            .endpoint
            .clone()
            .unwrap_or_else(|| self.config.copilot_api_url.clone());
        let mut cfg = OpenAiCompatibleConfig::new("copilot", "GitHub Copilot", base_url)
            .with_api_key(token.token.clone())
            .with_default_model(
                self.config
                    .default_model
                    .clone()
                    .unwrap_or_else(|| DEFAULT_COPILOT_MODEL.to_owned()),
            )
            .with_header("Copilot-Integration-Id", "vscode-chat")
            .with_header("Editor-Version", COPILOT_EDITOR_VERSION)
            .with_header("Editor-Plugin-Version", COPILOT_EDITOR_PLUGIN_VERSION)
            .with_header("User-Agent", COPILOT_USER_AGENT)
            .with_auth_hint("Authenticated via GitHub Copilot CLI credentials");
        if let Some(request) = request {
            cfg = cfg
                .with_header("Openai-Intent", "conversation-edits")
                .with_header("X-Initiator", infer_initiator(&request.messages));
            if has_image_content(&request.messages) {
                cfg = cfg.with_header("Copilot-Vision-Request", "true");
            }
        }
        cfg
    }

    /// Build an OpenAI-compatible provider backed by exchanged Copilot credentials.
    async fn cli_http_provider(&self, request: &ChatRequest) -> Result<OpenAiCompatibleProvider> {
        let token = self.copilot_credential().await?;
        OpenAiCompatibleProvider::new(self.copilot_http_config(&token, Some(request)))
    }
}

/// Derive the Copilot API base URL from a token exchange `proxy-ep` hostname.
///
/// The token exchange returns e.g. `proxy.individual.githubcopilot.com`, while
/// chat completions go to `https://api.individual.githubcopilot.com`.
pub(crate) fn api_url_from_proxy_ep(proxy_ep: &str) -> Option<String> {
    let host = proxy_ep.trim().trim_end_matches('/');
    if host.is_empty() {
        return None;
    }
    // Accept both a bare host and a full URL, so an endpoint override remains usable.
    let host = host
        .strip_prefix("https://")
        .or_else(|| host.strip_prefix("http://"))
        .unwrap_or(host);
    let (scheme, api_host) = if host.starts_with("proxy.") {
        ("https", host.replacen("proxy.", "api.", 1))
    } else if host.starts_with("api.") {
        ("https", host.to_owned())
    } else {
        return None;
    };
    Some(format!("{scheme}://{api_host}"))
}

/// Copilot distinguishes human turns from agent/tool follow-ups via `X-Initiator`.
pub(crate) fn infer_initiator(messages: &[crate::types::Message]) -> &'static str {
    match messages.last() {
        Some(msg) if msg.role != crate::types::Role::User => "agent",
        _ => "user",
    }
}

/// Whether any message carries an image part, requiring `Copilot-Vision-Request`.
pub(crate) fn has_image_content(messages: &[crate::types::Message]) -> bool {
    messages.iter().any(|m| {
        matches!(&m.content, crate::types::Content::Parts(parts) if parts.iter().any(|p| matches!(p, crate::types::ContentPart::ImageUrl { .. })))
    })
}

#[async_trait]
impl InferenceProvider for CopilotProvider {
    fn id(&self) -> &str {
        "copilot"
    }
    fn display_name(&self) -> &str {
        "GitHub Copilot"
    }

    fn info(&self) -> ProviderInfo {
        let mut capabilities = vec!["chat".into(), "copilot".into()];
        match &self.config.mode {
            CopilotMode::Cli => {
                capabilities.push("cli_login".into());
                capabilities.push("cli_token_exchange".into());
                capabilities.push("device_flow".into());
            }
            CopilotMode::OpenAiCompatible(_) => capabilities.push("openai_compatible_proxy".into()),
            CopilotMode::External => capabilities.push("external_sdk_required".into()),
        }
        ProviderInfo {
            id: "copilot".to_owned(),
            display_name: "GitHub Copilot".to_owned(),
            capabilities,
            requires_auth: true,
            auth_hint: self.config.auth_hint.clone(),
            base_url: match &self.config.mode {
                CopilotMode::Cli => Some(self.config.copilot_api_url.clone()),
                CopilotMode::OpenAiCompatible(cfg) => Some(cfg.base_url.clone()),
                CopilotMode::External => None,
            },
            metadata: BTreeMap::new(),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        if let Some(inner) = &self.inner {
            return inner.list_models().await;
        }
        match &self.config.mode {
            CopilotMode::Cli => {
                let token = self.copilot_credential().await?;
                let cfg = self.copilot_http_config(&token, None);
                OpenAiCompatibleProvider::new(cfg)?.list_models().await
            }
            CopilotMode::OpenAiCompatible(_) | CopilotMode::External => Ok(Vec::new()),
        }
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        if let Some(inner) = &self.inner {
            let mut resp = inner.chat(request).await?;
            rebrand_response(&mut resp, "copilot");
            return Ok(resp);
        }
        match &self.config.mode {
            CopilotMode::Cli => {
                let mut resp = self
                    .cli_http_provider(&request)
                    .await?
                    .chat(request)
                    .await?;
                rebrand_response(&mut resp, "copilot");
                Ok(resp)
            }
            CopilotMode::OpenAiCompatible(_) | CopilotMode::External => Err(Self::external_error()),
        }
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        let inner = if let Some(inner) = &self.inner {
            inner.clone()
        } else if matches!(self.config.mode, CopilotMode::Cli) {
            self.cli_http_provider(&request).await?
        } else {
            return Err(Self::external_error());
        };
        let stream = inner.chat_stream(request).await?;
        Ok(Box::pin(stream.map(|event| {
            event.map(|mut event| {
                rebrand_event(&mut event, "copilot");
                event
            })
        })))
    }
}

#[async_trait]
impl AuthProvider for CopilotProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let mut details = BTreeMap::new();
        details.insert(
            "cli_available".to_owned(),
            serde_json::json!(self.cli_available()),
        );
        #[cfg(feature = "copilot")]
        {
            let cli =
                crate::providers::copilot_native::copilot_cli_version(self.config.cli_path.clone())
                    .await;
            details.insert("cli_version".to_owned(), serde_json::json!(cli.version));
            details.insert(
                "native_adapter_available".to_owned(),
                serde_json::json!(true),
            );
        }

        let (state, message, user) = match &self.config.mode {
            CopilotMode::OpenAiCompatible(cfg) => {
                details.insert(
                    "mode".to_owned(),
                    serde_json::json!("openai_compatible_proxy"),
                );
                if cfg.api_key.is_some() {
                    (
                        AuthState::LoggedIn,
                        Some("Copilot proxy API key is configured".to_owned()),
                        None,
                    )
                } else {
                    (
                        AuthState::Unknown,
                        Some("Copilot proxy configured but no API key set".to_owned()),
                        None,
                    )
                }
            }
            CopilotMode::External => {
                details.insert("mode".to_owned(), serde_json::json!("external"));
                if self.cli_available() {
                    (AuthState::Unknown, Some("Copilot CLI found. Use CopilotConfig::default() for CLI-driven login, or wire a native adapter with register_copilot_adapter(...).".to_owned()), None)
                } else {
                    (
                        AuthState::LoggedOut,
                        Some("Copilot CLI not found in PATH and no proxy configured.".to_owned()),
                        None,
                    )
                }
            }
            CopilotMode::Cli => {
                details.insert("mode".to_owned(), serde_json::json!("cli"));
                details.insert(
                    "default_model".to_owned(),
                    serde_json::json!(
                        self.config
                            .default_model
                            .clone()
                            .unwrap_or_else(|| DEFAULT_COPILOT_MODEL.to_owned())
                    ),
                );
                match self.discover_github_token().await {
                    Some(gh) => {
                        details.insert(
                            "credential_source".to_owned(),
                            serde_json::json!(gh.source.clone()),
                        );
                        match self.copilot_credential().await {
                            Ok(_) => (
                                AuthState::LoggedIn,
                                Some(format!(
                                    "GitHub Copilot credentials from {} imported and exchanged for a Copilot session token",
                                    gh.source
                                )),
                                gh.user,
                            ),
                            Err(err) => (
                                AuthState::Unknown,
                                Some(format!(
                                    "GitHub token found in {} but Copilot token exchange failed: {err}",
                                    gh.source
                                )),
                                gh.user,
                            ),
                        }
                    }
                    None => (
                        AuthState::LoggedOut,
                        Some("GitHub Copilot CLI is not signed in. Run `copilot login` (or call client.login(\"copilot\", LoginOptions { interactive: true, .. })) to import credentials.".to_owned()),
                        None,
                    ),
                }
            }
        };

        // A background device/CLI login that failed must not vanish into the
        // spawned task: surface it next to the state the human is actually in.
        if let Some(error) = self.last_login_error() {
            details.insert("login_error".to_owned(), serde_json::json!(error));
            if state != AuthState::LoggedIn {
                let message = message.map_or_else(
                    || format!("Device login failed: {error}"),
                    |existing| format!("{existing} (last device login failed: {error})"),
                );
                return Ok(AuthStatus {
                    provider: "copilot".to_owned(),
                    state,
                    user,
                    message: Some(message),
                    details,
                });
            }
        }

        Ok(AuthStatus {
            provider: "copilot".to_owned(),
            state,
            user,
            message,
            details,
        })
    }

    async fn login(&self, options: LoginOptions) -> Result<LoginAction> {
        match &self.config.mode {
            CopilotMode::OpenAiCompatible(_) => Ok(LoginAction::Instruction {
                message: "Configure your Copilot proxy credentials, or use `copilot login` with CopilotConfig::default() for CLI-driven auth.".to_owned(),
            }),
            CopilotMode::External => Ok(LoginAction::Instruction {
                message: if cfg!(feature = "copilot") {
                    "For native Copilot: run `copilot login` with CopilotConfig::default() (CLI mode), or implement CopilotSessionAdapter and call register_copilot_adapter(...) to wire a native SDK. For a drop-in HTTP proxy, configure CopilotConfig::openai_compatible(base_url, api_key).".to_owned()
                } else {
                    "For native Copilot: run `copilot login` with CopilotConfig::default() (CLI mode), or authenticate via the Copilot CLI/SDK flow. For a harness-friendly drop-in, configure CopilotConfig::openai_compatible(base_url, api_key).".to_owned()
                },
            }),
            CopilotMode::Cli => {
                // With no CLI on PATH and no token anywhere there is nothing to
                // shell out to, but GitHub still has a way in: hand the human a
                // code, let them approve it in a browser, import the token later.
                let forced = options
                    .extra
                    .get("device_flow")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if forced
                    || (self.discover_github_token().await.is_none() && !self.cli_available())
                {
                    device_login(
                        self.http.clone(),
                        self.runtime.clone(),
                        self.login_error.clone(),
                        self.config.github_api_url.clone(),
                    )
                    .await
                } else {
                    self.cli_login(options).await
                }
            }
        }
    }

    async fn logout(&self) -> Result<()> {
        if !matches!(self.config.mode, CopilotMode::Cli) {
            return Err(Error::Unsupported(
                "logout is only available in Copilot CLI mode".to_owned(),
            ));
        }
        if let Ok(mut guard) = self.runtime.write() {
            *guard = CopilotRuntime::default();
        }
        self.clear_login_error();
        if let Some(bin) = find_executable(
            self.config.cli_path.clone(),
            Some("COPILOT_CLI_PATH"),
            &["copilot"],
        ) {
            let output =
                run_cli_command(&bin, &["logout".to_owned()], false, Duration::from_secs(15))
                    .await?;
            if !output.success() {
                return Err(Error::Auth(format!(
                    "`copilot logout` failed: {}",
                    output.combined()
                )));
            }
            Ok(())
        } else {
            Err(Error::Unsupported(
                "Copilot CLI not found; remove your local Copilot credentials manually".to_owned(),
            ))
        }
    }
}

impl CopilotProvider {
    async fn cli_login(&self, options: LoginOptions) -> Result<LoginAction> {
        let settings = CliLoginSettings::from_options(&options, Duration::from_secs(180));
        // No CLI on PATH is not a dead end. A GitHub token from `gh auth token`,
        // the environment or a config file is already enough to exchange for a
        // Copilot session, so only send the user off to install something when
        // there is genuinely no credential to work with.
        let spawn = if settings.spawn {
            if let Some(bin) = find_executable(
                self.config.cli_path.clone(),
                Some("COPILOT_CLI_PATH"),
                &["copilot"],
            ) {
                let mut args = vec!["login".to_owned()];
                if let Some(host) = &settings.host {
                    args.push("--host".to_owned());
                    args.push(host.clone());
                }
                args.extend(settings.extra_args.iter().cloned());
                Some(CliSpawn {
                    binary: bin,
                    args,
                    label: "copilot login".to_owned(),
                })
            } else if self.discover_github_token().await.is_none() {
                return Ok(LoginAction::Instruction {
                    message: "Install GitHub Copilot CLI (`copilot`), run `copilot login`, then call client.login(\"copilot\", ...) to import credentials. Alternatively set COPILOT_GITHUB_TOKEN / GH_TOKEN.".to_owned(),
                });
            } else {
                None
            }
        } else {
            None
        };

        match run_cli_login(&settings, spawn, || async {
            self.discover_github_token().await
        })
        .await?
        {
            CliLoginOutcome::Found(gh) => {
                self.clear_login_error();
                let source = gh.source.clone();
                if let Ok(mut guard) = self.runtime.write() {
                    guard.github_token = Some(gh);
                    guard.copilot_token = None;
                }
                let message = match self.copilot_credential().await {
                    Ok(_) => format!(
                        "Signed in via GitHub Copilot CLI; credentials imported from {source} and exchanged for a Copilot session token."
                    ),
                    Err(err) => format!(
                        "Signed in via GitHub Copilot CLI (imported from {source}), but Copilot token exchange failed: {err}"
                    ),
                };
                Ok(LoginAction::External { message })
            }
            CliLoginOutcome::Expired => Ok(LoginAction::Instruction {
                message: "CLI login finished but credentials were not found; verify `copilot auth status` and try again.".to_owned(),
            }),
            CliLoginOutcome::TimedOut => Ok(LoginAction::Instruction {
                message: "CLI login did not produce credentials before the timeout; check `copilot login --web-flow` or set COPILOT_GITHUB_TOKEN / GH_TOKEN.".to_owned(),
            }),
        }
    }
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

/// Hard ceiling on a device flow, even if GitHub says it lives longer.
const DEVICE_FLOW_TIMEOUT: Duration = Duration::from_secs(900);

/// Start a device flow and keep polling after this call returns.
///
/// The harness has to put the URL and the code on screen *while* the human
/// types them, so this cannot block on approval: it hands back the codes and
/// leaves a task behind that drops the token into the runtime whenever it
/// lands. Failures are recorded for `auth_status` to surface, not swallowed.
async fn device_login(
    http: reqwest::Client,
    runtime: Arc<RwLock<CopilotRuntime>>,
    login_error: Arc<RwLock<Option<String>>>,
    github_api_url: String,
) -> Result<LoginAction> {
    let flow = start_device_flow(&http, &github_api_url).await?;
    let (verification_url, user_code, device_code) = (
        flow.verification_uri.clone(),
        flow.user_code.clone(),
        flow.device_code.clone(),
    );
    let interval = flow.interval;
    let budget = flow.expires_in.min(DEVICE_FLOW_TIMEOUT);

    spawn_login_task(
        login_error,
        move |credential| match runtime.write() {
            Ok(mut guard) => {
                guard.github_token = Some(credential);
                guard.copilot_token = None;
                None
            }
            Err(_) => Some("failed to store imported credential: state lock poisoned".to_owned()),
        },
        move || async move {
            let deadline = tokio::time::Instant::now() + budget;
            let mut wait = interval;
            loop {
                if tokio::time::Instant::now() >= deadline {
                    return Err(Error::Timeout(
                        "the device code expired before the sign-in completed".to_owned(),
                    ));
                }
                tokio::time::sleep(wait).await;
                match poll_device_flow(&http, &github_api_url, &device_code).await {
                    Ok(DeviceFlowPoll::Authorized(token)) => {
                        return Ok(CliCredential::new(token, "github device flow"));
                    }
                    Ok(DeviceFlowPoll::SlowDown(extra)) => wait += extra,
                    Ok(DeviceFlowPoll::Pending(next)) => wait = next.max(interval),
                    Ok(DeviceFlowPoll::Failed(message)) => return Err(Error::Auth(message)),
                    Err(error) => return Err(error),
                }
            }
        },
    );

    Ok(LoginAction::DeviceCode {
        message: "Sign in to GitHub Copilot: open the URL and enter the code.".to_owned(),
        verification_url,
        user_code: Some(user_code),
        details: BTreeMap::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn copilot_config_reads_token_map() {
        let value = json!({"copilotTokens": {"github.com": " gho_camel "}});
        assert_eq!(
            CopilotProvider::github_token_from_copilot_config(&value),
            Some("gho_camel".to_owned())
        );

        let snake = json!({"copilot_tokens": {"github.com": "gho_snake"}});
        assert_eq!(
            CopilotProvider::github_token_from_copilot_config(&snake),
            Some("gho_snake".to_owned())
        );
    }

    #[test]
    fn copilot_config_falls_back_to_first_token_in_map() {
        // An unknown host key should still yield the token rather than nothing.
        let value = json!({"copilotTokens": {"github.enterprise.com": "gho_ent"}});
        assert_eq!(
            CopilotProvider::github_token_from_copilot_config(&value),
            Some("gho_ent".to_owned())
        );
    }

    #[test]
    fn copilot_config_reads_flat_token_fields() {
        for key in ["oauth_token", "oauthToken", "github_token", "token"] {
            let value = json!({ key: "gho_flat" });
            assert_eq!(
                CopilotProvider::github_token_from_copilot_config(&value),
                Some("gho_flat".to_owned()),
                "key {key} should be recognised"
            );
        }
    }

    #[test]
    fn copilot_config_rejects_blank_and_missing_tokens() {
        let blank = json!({"copilotTokens": {"github.com": "   "}});
        assert_eq!(
            CopilotProvider::github_token_from_copilot_config(&blank),
            None
        );
        assert_eq!(
            CopilotProvider::github_token_from_copilot_config(&json!({"version": 2})),
            None
        );
        // Non-string values must not be mistaken for tokens.
        assert_eq!(
            CopilotProvider::github_token_from_copilot_config(&json!({"token": 42})),
            None
        );
    }

    #[test]
    fn legacy_config_reads_flat_and_host_nested_tokens() {
        let flat = json!({"oauth_token": "gho_flat"});
        assert_eq!(
            CopilotProvider::github_token_from_legacy_config(&flat),
            Some("gho_flat".to_owned())
        );

        // hosts.json nests the token under the host id.
        let hosts = json!({"github.com": {"oauth_token": "gho_host", "scopes": "repo"}});
        assert_eq!(
            CopilotProvider::github_token_from_legacy_config(&hosts),
            Some("gho_host".to_owned())
        );
    }

    #[test]
    fn legacy_config_reads_array_shaped_apps_json() {
        let apps = json!([{"id": "github.com", "oauth_token": "gho_app"}]);
        assert_eq!(
            CopilotProvider::github_token_from_legacy_config(&apps),
            Some("gho_app".to_owned())
        );
        assert_eq!(
            CopilotProvider::github_token_from_legacy_config(&json!([])),
            None
        );
    }

    #[test]
    fn legacy_config_skips_entries_without_tokens() {
        let value =
            json!({"github.com": {"scopes": "repo"}, "other": {"oauth_token": "gho_second"}});
        assert_eq!(
            CopilotProvider::github_token_from_legacy_config(&value),
            Some("gho_second".to_owned())
        );
    }

    #[test]
    fn cli_mode_is_the_default_and_reports_cli_capabilities() {
        let provider = CopilotProvider::new(CopilotConfig::default()).expect("provider");
        assert!(matches!(provider.config().mode, CopilotMode::Cli));
        let info = provider.info();
        assert!(info.capabilities.iter().any(|c| c == "cli_login"));
        assert!(info.capabilities.iter().any(|c| c == "cli_token_exchange"));
        assert_eq!(info.base_url.as_deref(), Some(DEFAULT_COPILOT_API_URL));
    }

    #[test]
    fn external_mode_still_reports_sdk_requirement() {
        let provider = CopilotProvider::new(CopilotConfig::external()).expect("provider");
        let info = provider.info();
        assert!(
            info.capabilities
                .iter()
                .any(|c| c == "external_sdk_required")
        );
        assert!(info.base_url.is_none());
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

    #[test]
    fn initiator_follows_the_last_message_role() {
        use crate::types::Message;
        assert_eq!(infer_initiator(&[Message::user("hi")]), "user");
        assert_eq!(infer_initiator(&[]), "user");
        assert_eq!(infer_initiator(&[Message::assistant("working")]), "agent");
        assert_eq!(infer_initiator(&[Message::tool("t1", "done")]), "agent");
    }

    #[test]
    fn vision_header_only_for_image_parts() {
        use crate::types::{Content, ContentPart, Message};
        assert!(!has_image_content(&[Message::user("text only")]));
        let mut with_image = Message::user("look");
        with_image.content = Content::Parts(vec![
            ContentPart::Text {
                text: "see".to_owned(),
            },
            ContentPart::ImageUrl {
                url: "data:image/png;base64,aaa".to_owned(),
            },
        ]);
        assert!(has_image_content(&[with_image]));
    }
}
