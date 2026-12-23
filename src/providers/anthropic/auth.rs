//! Credential resolution for the Anthropic provider.
//!
//! Three ways in, in the order the provider prefers them: an explicit API key,
//! a gateway token from `ANTHROPIC_AUTH_TOKEN`, or Claude subscription OAuth
//! imported from the Claude Code CLI, the credentials file, the macOS Keychain,
//! or scoville's own browser PKCE flow.

use super::config::{
    CLAUDE_OAUTH_BETAS, CLAUDE_OAUTH_CLIENT_ID, CLAUDE_OAUTH_TOKEN_URL, DEFAULT_CLAUDE_CLI_VERSION,
};
use super::{AnthropicAuth, AnthropicProvider};
use crate::cli_auth::{
    CliCredential, CliLoginOutcome, CliLoginSettings, CliSpawn, env_var, find_executable, home_dir,
    keychain_secret, nested_string, read_json_file, run_cli_command, run_cli_login,
    spawn_login_task, write_private_json_file,
};
use crate::error::{Error, Result};
use crate::oauth::{self, CALLBACK_HOST, CALLBACK_PATH, CALLBACK_PORT, OAuthTokens, Pkce};
use crate::provider::{
    AuthCheck, AuthProvider, AuthState, AuthStatus, BackgroundLoginError, LoginAction,
    LoginOptions, details_map,
};
use crate::providers::http;
use async_trait::async_trait;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde::Serialize;
use std::{collections::BTreeMap, path::PathBuf, time::Duration};

impl AnthropicProvider {
    pub(super) fn last_login_error(&self) -> Option<String> {
        self.login_error.read().ok().and_then(|guard| guard.clone())
    }

    pub(super) fn clear_login_error(&self) {
        if let Ok(mut guard) = self.login_error.write() {
            *guard = None;
        }
    }

    pub(super) fn cached_credential(&self) -> Option<CliCredential> {
        let guard = self.runtime.read().ok()?;
        let cred = guard.clone()?;
        (!cred.is_expired()).then_some(cred)
    }

    pub(super) fn set_runtime_credential(&self, cred: Option<CliCredential>) {
        if let Ok(mut guard) = self.runtime.write() {
            *guard = cred;
        }
    }

    pub(super) fn resolve_auth(&self) -> Result<AnthropicAuth> {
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
    pub(super) async fn ensure_auth(&self) -> Result<()> {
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

    pub(super) fn headers(&self) -> Result<HeaderMap> {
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
    pub(super) async fn discover_credential(&self) -> Option<CliCredential> {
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

    /// Decide the auth state from whichever credential source is present, in the
    /// order the provider itself prefers: an explicit key, then a gateway token,
    /// then Claude subscription OAuth.
    async fn credential_check(&self, details: &mut AuthDetails) -> AuthCheck {
        if self
            .config
            .api_key
            .as_ref()
            .is_some_and(|k| !k.trim().is_empty())
        {
            details.auth_method = Some("api_key");
            return AuthCheck::new(AuthState::LoggedIn)
                .with_message("ANTHROPIC_API_KEY is configured");
        }
        if env_var("ANTHROPIC_AUTH_TOKEN").is_some() {
            details.auth_method = Some("gateway_token");
            details.credential_source = Some("ANTHROPIC_AUTH_TOKEN".to_owned());
            return AuthCheck::new(AuthState::LoggedIn)
                .with_message("ANTHROPIC_AUTH_TOKEN is configured");
        }
        self.oauth_check(details).await
    }

    /// Claude subscription OAuth: a cached credential while it is still valid,
    /// otherwise a fresh discovery from the CLI.
    async fn oauth_check(&self, details: &mut AuthDetails) -> AuthCheck {
        let cred = match self.resolve_auth() {
            Ok(AnthropicAuth::OAuth(cred)) if !cred.is_expired() => Some(cred),
            _ => self.discover_credential().await,
        };
        let Some(cred) = cred else {
            return AuthCheck::new(AuthState::LoggedOut).with_message(
                "No Anthropic credentials. Set ANTHROPIC_API_KEY or sign in via `claude auth login` / client.login(\"anthropic\", LoginOptions { interactive: true, .. })",
            );
        };
        details.auth_method = Some("oauth");
        details.credential_source = Some(cred.source.clone());
        if cred.is_expired() {
            return AuthCheck::new(AuthState::Expired)
                .with_message(format!(
                    "Claude Code OAuth credentials from {} expired; run `claude auth login` or call client.login(\"anthropic\", LoginOptions {{ interactive: true, .. }})",
                    cred.source
                ))
                .with_user(cred.user);
        }
        self.set_runtime_credential(Some(cred.clone()));
        AuthCheck::new(AuthState::LoggedIn)
            .with_message(format!(
                "Claude subscription OAuth credentials imported from {}",
                cred.source
            ))
            .with_user(cred.user)
    }
}

/// Diagnostics Anthropic reports alongside its auth state.
///
/// `login_error` is deliberately absent: [`AuthCheck::finish`] owns that key so
/// it is written in exactly one place.
#[derive(Default, Serialize)]
struct AuthDetails {
    cli_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    auth_method: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    credential_source: Option<String>,
}

#[async_trait]
impl AuthProvider for AnthropicProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let cli = find_executable(
            self.config.cli_path.clone(),
            Some("CLAUDE_CLI_PATH"),
            &["claude"],
        );
        let mut details = AuthDetails {
            cli_available: cli.is_some(),
            ..Default::default()
        };
        let check = self
            .credential_check(&mut details)
            .await
            .with_details(details_map(&details));
        Ok(check.finish(
            "anthropic",
            self.last_login_error().map(|message| BackgroundLoginError {
                flow: "Browser",
                message,
            }),
        ))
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
                // when a human is there to open the URL. The flow spawns no
                // child, so `interactive` is not what decides this.
                if settings.human_present {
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
    /// [`crate::providers::AnthropicConfig::logout_cli`] was explicitly enabled.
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

#[cfg(test)]
mod tests {
    use super::super::AnthropicAuth;
    use super::super::config::AnthropicConfig;
    use super::*;
    use crate::cli_auth::now_ms;
    use reqwest::header::AUTHORIZATION;
    use serde_json::json;

    /// Without the `claude` CLI the flow must not dead-end on an instruction
    /// when someone is watching: that is the case where a URL is the only thing
    /// that can actually sign the user in.
    #[tokio::test]
    async fn no_cli_offers_a_url_when_a_human_is_present() {
        let provider = AnthropicProvider::new(
            AnthropicConfig::default().with_cli_path("/nonexistent/claude"),
        )
        .expect("provider");

        let human = LoginOptions {
            interactive: false,
            human_present: true,
            extra: [("timeout_ms".to_owned(), serde_json::json!(200u64))].into(),
        };
        match provider.login(human).await.expect("browser login") {
            LoginAction::DeviceCode { verification_url, .. } => {
                assert!(verification_url.starts_with("https://"), "{verification_url}");
            }
            other => panic!("expected a verification URL, got {other:?}"),
        }

        // No human means nobody can act on a URL, so the instruction is right.
        let headless = LoginOptions {
            interactive: false,
            human_present: false,
            extra: BTreeMap::new(),
        };
        assert!(matches!(
            provider.login(headless).await.expect("instruction"),
            LoginAction::Instruction { .. }
        ));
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
}
