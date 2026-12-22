//! Native Copilot SDK/CLI integration wiring (enabled by the `copilot` feature).
//!
//! GitHub Copilot's native runtime speaks a JSON-RPC protocol over stdio/TCP.
//! This module keeps `scoville` free of a hard dependency on any specific
//! `copilot-sdk` crate while giving harnesses a first-class way to plug a native
//! Copilot session into the unified [`crate::Client`]: implement
//! [`CopilotSessionAdapter`] around your SDK session and register it with
//! [`register_copilot_adapter`].
//!
//! It also provides best-effort Copilot CLI detection and version probing so
//! harness UIs can show meaningful login/status information.

use crate::{
    Client, Error, Result,
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    types::{ChatRequest, ChatResponse, ModelInfo},
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc, time::Duration};

/// Best-effort detection of the GitHub Copilot CLI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotCliStatus {
    pub available: bool,
    pub path: Option<PathBuf>,
    pub version: Option<String>,
}

/// Locate the Copilot CLI binary using an explicit path or `COPILOT_CLI_PATH`,
/// falling back to searching `PATH` for `copilot` / `copilot.exe`.
pub fn detect_copilot_cli(cli_path: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(path) = cli_path {
        if path.components().count() > 1 {
            return path.exists().then_some(path);
        }
        return find_in_path(&path);
    }
    if let Some(from_env) = std::env::var_os("COPILOT_CLI_PATH") {
        let path = PathBuf::from(from_env);
        if path.components().count() > 1 {
            return path.exists().then_some(path);
        }
        if let Some(found) = find_in_path(&path) {
            return Some(found);
        }
    }
    find_in_path(&PathBuf::from("copilot")).or_else(|| find_in_path(&PathBuf::from("copilot.exe")))
}

fn find_in_path(bin: &PathBuf) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(bin))
            .find(|candidate| candidate.is_file())
    })
}

/// Detect the Copilot CLI and try `copilot --version` with a short timeout.
///
/// A missing CLI or failed version command is not an error; the returned
/// [`CopilotCliStatus`] describes what was found.
pub async fn copilot_cli_version(cli_path: Option<PathBuf>) -> CopilotCliStatus {
    let Some(path) = detect_copilot_cli(cli_path) else {
        return CopilotCliStatus {
            available: false,
            path: None,
            version: None,
        };
    };

    let version = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::process::Command::new(&path)
            .arg("--version")
            .output()
            .await
    })
    .await
    .ok()
    .and_then(|res| res.ok())
    .filter(|out| out.status.success())
    .map(|out| {
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_owned()
    })
    .filter(|s| !s.is_empty());

    CopilotCliStatus {
        available: true,
        path: Some(path),
        version,
    }
}

/// Bridge implemented by a harness around its native Copilot SDK session.
///
/// Only [`chat`](Self::chat) is required; status/login instructions have
/// sensible defaults so integrations can adopt the trait incrementally.
#[async_trait]
pub trait CopilotSessionAdapter: Send + Sync {
    fn id(&self) -> &str {
        "copilot"
    }

    fn display_name(&self) -> &str {
        "GitHub Copilot"
    }

    fn supports_streaming(&self) -> bool {
        false
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(Vec::new())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse>;

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, _request: ChatRequest) -> Result<crate::streaming::EventStream> {
        Err(Error::Unsupported(format!(
            "Copilot adapter '{}' does not support streaming",
            self.id()
        )))
    }

    async fn auth_status(&self) -> Result<AuthStatus> {
        Ok(AuthStatus {
            provider: self.id().to_owned(),
            state: AuthState::Unknown,
            user: None,
            message: Some("Auth status is managed by the native Copilot SDK session".to_owned()),
            details: BTreeMap::new(),
        })
    }

    async fn login(&self, _options: LoginOptions) -> Result<LoginAction> {
        Ok(LoginAction::Instruction {
            message: "Authenticate via GitHub Copilot CLI (`copilot auth`) or your Copilot SDK login flow.".to_owned(),
        })
    }

    async fn logout(&self) -> Result<()> {
        Err(Error::Unsupported(
            "logout not implemented by this Copilot session adapter".to_owned(),
        ))
    }
}

/// [`InferenceProvider`] + [`AuthProvider`] wrapper around a native
/// [`CopilotSessionAdapter`].
#[derive(Clone)]
pub struct CopilotNativeProvider {
    adapter: Arc<dyn CopilotSessionAdapter>,
}

impl std::fmt::Debug for CopilotNativeProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CopilotNativeProvider")
            .field("id", &self.adapter.id())
            .finish()
    }
}

impl CopilotNativeProvider {
    pub fn new<A>(adapter: A) -> Self
    where
        A: CopilotSessionAdapter + 'static,
    {
        Self {
            adapter: Arc::new(adapter),
        }
    }

    pub fn from_arc(adapter: Arc<dyn CopilotSessionAdapter>) -> Self {
        Self { adapter }
    }

    pub fn adapter(&self) -> &dyn CopilotSessionAdapter {
        self.adapter.as_ref()
    }
}

#[async_trait]
impl InferenceProvider for CopilotNativeProvider {
    fn id(&self) -> &str {
        self.adapter.id()
    }

    fn display_name(&self) -> &str {
        self.adapter.display_name()
    }

    fn info(&self) -> ProviderInfo {
        let mut capabilities = vec!["chat".into(), "copilot".into(), "native_sdk".into()];
        if self.adapter.supports_streaming() {
            capabilities.push("streaming".into());
        }
        ProviderInfo {
            id: self.id().to_owned(),
            display_name: self.display_name().to_owned(),
            capabilities,
            requires_auth: true,
            auth_hint: Some(
                "Authenticate via GitHub Copilot CLI or your copilot-sdk session".to_owned(),
            ),
            base_url: None,
            metadata: BTreeMap::new(),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        self.adapter.list_models().await
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let mut response = self.adapter.chat(request).await?;
        if response.provider.is_empty() {
            response.provider = self.id().to_owned();
        }
        Ok(response)
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        self.adapter.chat_stream(request).await
    }
}

#[async_trait]
impl AuthProvider for CopilotNativeProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        self.adapter.auth_status().await
    }

    async fn login(&self, options: LoginOptions) -> Result<LoginAction> {
        self.adapter.login(options).await
    }

    async fn logout(&self) -> Result<()> {
        self.adapter.logout().await
    }
}

/// Register a native Copilot session adapter (e.g. backed by `copilot-sdk`)
/// with a [`Client`].
pub fn register_copilot_adapter<A>(client: &mut Client, adapter: A) -> &mut Client
where
    A: CopilotSessionAdapter + 'static,
{
    client.register_auth_provider(CopilotNativeProvider::new(adapter));
    client
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FinishReason, Message, Usage};

    struct EchoAdapter;

    #[async_trait]
    impl CopilotSessionAdapter for EchoAdapter {
        async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
            let text = request
                .messages
                .last()
                .map(|m| m.content.text())
                .unwrap_or_default();
            Ok(ChatResponse {
                provider: String::new(),
                model: request.model.unwrap_or_else(|| "copilot-native".to_owned()),
                message: Message::assistant(format!("native: {text}")),
                finish_reason: Some(FinishReason::Stop),
                usage: Usage::default(),
                raw: None,
            })
        }
    }

    #[tokio::test]
    async fn native_adapter_registers_with_client() {
        let mut client = Client::new();
        register_copilot_adapter(&mut client, EchoAdapter);
        let resp = client
            .chat(Some("copilot"), ChatRequest::new(vec![Message::user("hi")]))
            .await
            .expect("chat");
        assert_eq!(resp.provider, "copilot");
        assert_eq!(resp.text(), "native: hi");
        let status = client.auth_status("copilot").await.expect("auth status");
        assert_eq!(status.provider, "copilot");
    }
}
