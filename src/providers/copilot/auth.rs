//! Copilot authentication: status checks, CLI login, device flow and logout.
//!
//! CLI mode is the interesting one. There is no username or password: a GitHub
//! token is imported from the CLI, the environment, a config file or the
//! keychain, then exchanged for a Copilot session. When no CLI is installed and
//! no token is anywhere, a GitHub device flow stands in so the human can still
//! approve a sign-in from a browser.

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use serde::Serialize;

use super::CopilotProvider;
use super::config::CopilotMode;
use super::credentials::{
    clear_runtime, copilot_credential, discover_github_token, store_github_token,
};
use super::device_flow::{DeviceFlowPoll, poll_device_flow, start_device_flow};
use crate::cli_auth::{
    CliCredential, CliLoginOutcome, CliLoginSettings, CliSpawn, run_cli_command, run_cli_login,
    spawn_login_task,
};
use crate::error::{Error, Result};
use crate::provider::{
    AuthCheck, AuthProvider, AuthState, AuthStatus, BackgroundLoginError, LoginAction,
    LoginOptions, details_map,
};
use crate::providers::openai_compatible::OpenAiCompatibleConfig;

/// Diagnostics Copilot reports alongside its auth state.
///
/// `login_error` is deliberately absent: [`AuthCheck::finish`] owns that key so
/// it is written in exactly one place.
#[derive(Default, Serialize)]
struct AuthDetails {
    cli_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    cli_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    native_adapter_available: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    credential_source: Option<String>,
}

/// Hard ceiling on a device flow, even if GitHub says it lives longer.
const DEVICE_FLOW_TIMEOUT: Duration = Duration::from_secs(900);

/// How long to wait for `copilot logout` to finish.
const LOGOUT_TIMEOUT: Duration = Duration::from_secs(15);

/// How long an interactive `copilot login` may take before giving up.
const CLI_LOGIN_TIMEOUT: Duration = Duration::from_secs(180);

#[async_trait]
impl AuthProvider for CopilotProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let mut details = AuthDetails {
            cli_available: self.cli_available(),
            ..Default::default()
        };
        #[cfg(feature = "copilot")]
        {
            let cli =
                crate::providers::copilot_native::copilot_cli_version(self.config.cli_path.clone())
                    .await;
            details.cli_version = cli.version;
            details.native_adapter_available = Some(true);
        }

        let check = self
            .mode_check(&mut details)
            .await
            .with_details(details_map(&details));
        Ok(check.finish(
            "copilot",
            self.last_login_error().map(|message| BackgroundLoginError {
                flow: "Device",
                message,
            }),
        ))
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
                    || (discover_github_token(self).await.is_none() && !self.cli_available())
                {
                    device_login(self).await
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
        clear_runtime(self);
        self.clear_login_error();
        let Some(bin) = self.copilot_binary() else {
            return Err(Error::Unsupported(
                "Copilot CLI not found; remove your local Copilot credentials manually".to_owned(),
            ));
        };
        let output = run_cli_command(&bin, &["logout".to_owned()], false, LOGOUT_TIMEOUT).await?;
        if !output.success() {
            return Err(Error::Auth(format!(
                "`copilot logout` failed: {}",
                output.combined()
            )));
        }
        Ok(())
    }
}

impl CopilotProvider {
    /// Decide the auth state for the configured mode, recording what the check
    /// found in `details` on the way.
    async fn mode_check(&self, details: &mut AuthDetails) -> AuthCheck {
        match &self.config.mode {
            CopilotMode::OpenAiCompatible(cfg) => self.proxy_check(cfg, details),
            CopilotMode::External => self.external_check(details),
            CopilotMode::Cli => self.cli_check(details).await,
        }
    }

    /// The proxy mode only knows whether its API key is set.
    fn proxy_check(&self, cfg: &OpenAiCompatibleConfig, details: &mut AuthDetails) -> AuthCheck {
        details.mode = Some("openai_compatible_proxy");
        if cfg.api_key.is_some() {
            AuthCheck::new(AuthState::LoggedIn).with_message("Copilot proxy API key is configured")
        } else {
            AuthCheck::new(AuthState::Unknown)
                .with_message("Copilot proxy configured but no API key set")
        }
    }

    /// External mode leaves credentials to an adapter Scoville does not own.
    fn external_check(&self, details: &mut AuthDetails) -> AuthCheck {
        details.mode = Some("external");
        if self.cli_available() {
            AuthCheck::new(AuthState::Unknown).with_message(
                "Copilot CLI found. Use CopilotConfig::default() for CLI-driven login, or wire a native adapter with register_copilot_adapter(...).",
            )
        } else {
            AuthCheck::new(AuthState::LoggedOut)
                .with_message("Copilot CLI not found in PATH and no proxy configured.")
        }
    }

    /// CLI mode imports a GitHub token, then exchanges it for a Copilot session.
    async fn cli_check(&self, details: &mut AuthDetails) -> AuthCheck {
        details.mode = Some("cli");
        details.default_model = Some(self.default_model());
        let Some(gh) = discover_github_token(self).await else {
            return AuthCheck::new(AuthState::LoggedOut).with_message(
                "GitHub Copilot CLI is not signed in. Run `copilot login` (or call client.login(\"copilot\", LoginOptions { interactive: true, .. })) to import credentials.",
            );
        };
        details.credential_source = Some(gh.source.clone());
        match copilot_credential(self).await {
            Ok(_) => AuthCheck::new(AuthState::LoggedIn)
                .with_message(format!(
                    "GitHub Copilot credentials from {} imported and exchanged for a Copilot session token",
                    gh.source
                ))
                .with_user(gh.user),
            Err(err) => AuthCheck::new(AuthState::Unknown)
                .with_message(format!(
                    "GitHub token found in {} but Copilot token exchange failed: {err}",
                    gh.source
                ))
                .with_user(gh.user),
        }
    }

    /// Run `copilot login`, then import whatever credential it left behind.
    async fn cli_login(&self, options: LoginOptions) -> Result<LoginAction> {
        let settings = CliLoginSettings::from_options(&options, CLI_LOGIN_TIMEOUT);
        // No CLI on PATH is not a dead end. A GitHub token from `gh auth token`,
        // the environment or a config file is already enough to exchange for a
        // Copilot session, so only send the user off to install something when
        // there is genuinely no credential to work with.
        let spawn = self.cli_spawn(&settings)?;
        if spawn.is_none() && settings.spawn && discover_github_token(self).await.is_none() {
            return Ok(LoginAction::Instruction {
                message: "Install GitHub Copilot CLI (`copilot`), run `copilot login`, then call client.login(\"copilot\", ...) to import credentials. Alternatively set COPILOT_GITHUB_TOKEN / GH_TOKEN.".to_owned(),
            });
        }

        match run_cli_login(&settings, spawn, || async {
            discover_github_token(self).await
        })
        .await?
        {
            CliLoginOutcome::Found(gh) => self.import_github_token(gh).await,
            CliLoginOutcome::Expired => Ok(LoginAction::Instruction {
                message: "CLI login finished but credentials were not found; verify `copilot auth status` and try again.".to_owned(),
            }),
            CliLoginOutcome::TimedOut => Ok(LoginAction::Instruction {
                message: "CLI login did not produce credentials before the timeout; check `copilot login --web-flow` or set COPILOT_GITHUB_TOKEN / GH_TOKEN.".to_owned(),
            }),
        }
    }

    /// Build the `copilot login` spawn spec, or `None` when there is nothing to run.
    fn cli_spawn(&self, settings: &CliLoginSettings) -> Result<Option<CliSpawn>> {
        if !settings.spawn {
            return Ok(None);
        }
        let Some(bin) = self.copilot_binary() else {
            return Ok(None);
        };
        let mut args = vec!["login".to_owned()];
        if let Some(host) = &settings.host {
            args.push("--host".to_owned());
            args.push(host.clone());
        }
        args.extend(settings.extra_args.iter().cloned());
        Ok(Some(CliSpawn {
            binary: bin,
            args,
            label: "copilot login".to_owned(),
        }))
    }

    /// Store an imported GitHub token and report what the exchange made of it.
    async fn import_github_token(&self, gh: CliCredential) -> Result<LoginAction> {
        self.clear_login_error();
        let source = gh.source.clone();
        store_github_token(self, gh);
        let message = match copilot_credential(self).await {
            Ok(_) => format!(
                "Signed in via GitHub Copilot CLI; credentials imported from {source} and exchanged for a Copilot session token."
            ),
            Err(err) => format!(
                "Signed in via GitHub Copilot CLI (imported from {source}), but Copilot token exchange failed: {err}"
            ),
        };
        Ok(LoginAction::External { message })
    }
}

/// Start a device flow and keep polling after this call returns.
///
/// The harness has to put the URL and the code on screen *while* the human
/// types them, so this cannot block on approval: it hands back the codes and
/// leaves a task behind that drops the token into the runtime whenever it
/// lands. Failures are recorded for `auth_status` to surface, not swallowed.
async fn device_login(provider: &CopilotProvider) -> Result<LoginAction> {
    let flow = start_device_flow(&provider.http, &provider.config.github_api_url).await?;
    let (verification_url, user_code, device_code) = (
        flow.verification_uri.clone(),
        flow.user_code.clone(),
        flow.device_code.clone(),
    );
    let interval = flow.interval;
    let budget = flow.expires_in.min(DEVICE_FLOW_TIMEOUT);
    let http = provider.http.clone();
    let runtime = provider.runtime.clone();
    let login_error = provider.login_error.clone();
    let github_api_url = provider.config.github_api_url.clone();

    spawn_login_task(
        login_error,
        move |credential| match runtime.write() {
            Ok(mut guard) => {
                guard.store(credential);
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
