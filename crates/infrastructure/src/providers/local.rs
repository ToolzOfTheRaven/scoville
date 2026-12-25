//! Local inference server profiles, health checks, readiness waiting, and discovery.
//!
//! Enabled by the `local` feature. Every profile produces a standard
//! [`OpenAiCompatibleProvider`], so local backends work seamlessly with the
//! unified client chat/streaming API.

use super::{OpenAiCompatibleConfig, OpenAiCompatibleProvider};
use crate::redact::redacted_debug;
use scoville_domain::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use url::Url;

const DEFAULT_PROBE_TIMEOUT_MS: u64 = 750;
const DEFAULT_POLL_INTERVAL_MS: u64 = 200;

/// Well-known local OpenAI-compatible inference backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalBackend {
    LlamaCpp,
    Strata,
    Ollama,
    LmStudio,
    Vllm,
}

impl LocalBackend {
    /// All known local backends, in discovery order.
    pub fn all() -> &'static [Self] {
        &[
            Self::LlamaCpp,
            Self::Strata,
            Self::Ollama,
            Self::LmStudio,
            Self::Vllm,
        ]
    }

    /// Stable identifier used in config files and discovery output.
    pub fn id(&self) -> &'static str {
        match self {
            Self::LlamaCpp => "llamacpp",
            Self::Strata => "strata",
            Self::Ollama => "ollama",
            Self::LmStudio => "lmstudio",
            Self::Vllm => "vllm",
        }
    }

    /// Name as the project spells it, for user-facing output.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Strata => "Strata",
            Self::Ollama => "Ollama",
            Self::LmStudio => "LM Studio",
            Self::Vllm => "vLLM",
        }
    }

    /// Port the backend listens on out of the box.
    ///
    /// Strata stays on 8090 even though a live instance may run on 8080 via
    /// `--port 8080`: 8080 is llama.cpp's port, and `discover_local_backends`
    /// health-checks one backend per default port — two backends sharing a
    /// port would both report healthy when only one is running, which is a
    /// worse bug than a wrong default. Users who launch Strata on 8080 set
    /// the base URL explicitly.
    pub fn default_port(&self) -> u16 {
        match self {
            Self::LlamaCpp => 8080,
            Self::Strata => 8090,
            Self::Ollama => 11434,
            Self::LmStudio => 1234,
            Self::Vllm => 8000,
        }
    }

    /// Default OpenAI-compatible base URL for this backend.
    pub fn default_base_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.default_port())
    }

    /// Endpoint used for lightweight health checks.
    pub fn health_path(&self) -> &'static str {
        match self {
            Self::LlamaCpp | Self::Vllm => "/health",
            Self::Ollama => "/api/tags",
            Self::Strata | Self::LmStudio => "/v1/models",
        }
    }

    /// Advice shown when this backend needs credentials.
    pub fn default_auth_hint(&self) -> &'static str {
        match self {
            Self::LlamaCpp => "No auth required for local llama.cpp by default.",
            Self::Strata => "Set STRATA_API_KEY if your Strata server requires auth.",
            Self::Ollama => "No auth required for local Ollama by default.",
            Self::LmStudio => "No auth required for local LM Studio by default.",
            Self::Vllm => "Set VLLM_API_KEY only if your vLLM server enforces auth.",
        }
    }
}

/// Configured local server profile.
#[derive(Clone, Serialize, Deserialize)]
pub struct LocalProfile {
    /// Which backend this profile describes.
    pub backend: LocalBackend,
    /// OpenAI-compatible base URL, typically the backend's default localhost one.
    pub base_url: String,
    /// Model used when a request names none.
    #[serde(default)]
    pub default_model: Option<String>,
    /// Credential for servers that enforce auth.
    ///
    /// Never serialized: a profile saved to disk comes back without it, so
    /// callers must supply the key again rather than expecting it to persist.
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    /// Per-probe HTTP timeout in milliseconds.
    #[serde(default = "default_probe_timeout_ms")]
    pub probe_timeout_ms: u64,
}

fn default_probe_timeout_ms() -> u64 {
    DEFAULT_PROBE_TIMEOUT_MS
}

redacted_debug!(LocalProfile {
    backend,
    base_url,
    default_model,
    api_key = optional,
    probe_timeout_ms,
});

impl LocalProfile {
    /// Create a profile with the backend's default localhost URL.
    pub fn new(backend: LocalBackend) -> Self {
        Self {
            backend,
            base_url: backend.default_base_url(),
            default_model: None,
            api_key: None,
            probe_timeout_ms: default_probe_timeout_ms(),
        }
    }

    /// Point the profile at a server other than the backend default.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Set the model used when a request names none.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    /// Set the credential for servers that enforce auth. Not persisted.
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set the per-probe HTTP timeout, stored in whole milliseconds.
    pub fn with_probe_timeout(mut self, timeout: Duration) -> Self {
        self.probe_timeout_ms = timeout.as_millis() as u64;
        self
    }

    /// Full URL of the backend's health endpoint.
    pub fn health_url(&self) -> Result<String> {
        let mut url =
            Url::parse(&self.base_url).map_err(|e| Error::Config(format!("url error: {e}")))?;
        url.set_path(self.backend.health_path());
        url.set_query(None);
        Ok(url.to_string())
    }

    /// Convert this profile into an OpenAI-compatible provider configuration.
    pub fn into_config(&self) -> OpenAiCompatibleConfig {
        let mut config = OpenAiCompatibleConfig::new(
            self.backend.id(),
            self.backend.display_name(),
            &self.base_url,
        )
        .with_auth_hint(self.backend.default_auth_hint());
        config.api_key = self.api_key.clone();
        config.default_model = self.default_model.clone();
        config
    }

    /// Construct the unified provider for this profile.
    pub fn into_provider(&self) -> Result<OpenAiCompatibleProvider> {
        OpenAiCompatibleProvider::new(self.into_config())
    }

    /// Probe the server's health endpoint once.
    ///
    /// Transport failures are reported as `reachable: false` in [`LocalHealth`]
    /// rather than as an error, which makes discovery straightforward.
    pub async fn health_check(&self) -> Result<LocalHealth> {
        let health_url = self.health_url()?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(self.probe_timeout_ms))
            .build()
            .map_err(super::http::map_reqwest)?;
        let response = match http.get(&health_url).send().await {
            Ok(resp) => resp,
            Err(err) => {
                return Ok(LocalHealth {
                    backend: self.backend,
                    base_url: self.base_url.clone(),
                    health_url,
                    reachable: false,
                    healthy: false,
                    status_code: None,
                    message: err.to_string(),
                });
            }
        };

        let status_code = response.status().as_u16();
        let healthy = response.status().is_success();
        let body = response.text().await.unwrap_or_default();
        let message = if healthy {
            "healthy".to_owned()
        } else {
            let text = body.trim();
            let preview = crate::error::truncate_str(text, 200);
            if preview.is_empty() {
                format!("HTTP {status_code}")
            } else {
                preview
            }
        };

        Ok(LocalHealth {
            backend: self.backend,
            base_url: self.base_url.clone(),
            health_url,
            reachable: true,
            healthy,
            status_code: Some(status_code),
            message,
        })
    }

    /// Poll the health endpoint until the backend is ready or `timeout` elapses.
    pub async fn wait_until_ready(&self, timeout: Duration) -> Result<LocalHealth> {
        self.wait_until_ready_with(timeout, Duration::from_millis(DEFAULT_POLL_INTERVAL_MS))
            .await
    }

    /// Poll the health endpoint with an explicit poll interval.
    pub async fn wait_until_ready_with(
        &self,
        timeout: Duration,
        interval: Duration,
    ) -> Result<LocalHealth> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut last = self.health_check().await?;
        loop {
            if last.healthy {
                return Ok(last);
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(Error::Timeout(format!(
                    "{} at {} did not become ready within {:?}: {}",
                    self.backend.display_name(),
                    self.base_url,
                    timeout,
                    last.message
                )));
            }
            tokio::time::sleep(interval.min(timeout)).await;
            last = self.health_check().await?;
        }
    }
}

/// Result of a local backend health probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalHealth {
    pub backend: LocalBackend,
    pub base_url: String,
    pub health_url: String,
    pub reachable: bool,
    pub healthy: bool,
    pub status_code: Option<u16>,
    pub message: String,
}

/// Probe all known local backends on their default localhost ports concurrently.
pub async fn discover_local_backends() -> Vec<LocalHealth> {
    let handles: Vec<_> = LocalBackend::all()
        .iter()
        .map(|backend| {
            let profile = LocalProfile::new(*backend);
            tokio::spawn(async move { profile.health_check().await })
        })
        .collect();

    let mut health = Vec::with_capacity(handles.len());
    for handle in handles {
        if let Ok(Ok(result)) = handle.await {
            health.push(result);
        }
    }
    health
}

/// Return profiles for all known local backends that are currently healthy.
pub async fn discover_local_ready() -> Vec<LocalProfile> {
    discover_local_backends()
        .await
        .into_iter()
        .filter(|h| h.healthy)
        .map(|h| LocalProfile::new(h.backend).with_base_url(h.base_url))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_url_uses_origin_and_backend_path() {
        let profile = LocalProfile::new(LocalBackend::LlamaCpp)
            .with_base_url("http://localhost:8080/v1?foo=bar");
        assert_eq!(
            profile.health_url().unwrap(),
            "http://localhost:8080/health"
        );
    }

    #[test]
    fn profile_converts_to_openai_config() {
        let profile = LocalProfile::new(LocalBackend::Ollama)
            .with_base_url("http://127.0.0.1:11435/v1")
            .with_default_model("llama3")
            .with_api_key("secret");
        let config = profile.into_config();
        assert_eq!(config.id, "ollama");
        assert_eq!(config.base_url, "http://127.0.0.1:11435/v1");
        assert_eq!(config.default_model.as_deref(), Some("llama3"));
        assert_eq!(config.api_key.as_deref(), Some("secret"));
    }
}
