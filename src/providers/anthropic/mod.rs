//! Anthropic Messages API provider.
//!
//! Split by concern rather than by size: `config` holds the settings, `auth`
//! resolves credentials (API key, gateway token, or Claude subscription OAuth)
//! and builds the request headers, `stream` folds one SSE stream into a
//! response, and `wire` is the request/response translation. What is left here
//! is the provider itself: construction, endpoint plumbing, the request body, and
//! the [`InferenceProvider`] implementation.

mod auth;
mod config;
#[cfg(feature = "streaming")]
mod stream;
mod wire;

use crate::cli_auth::CliCredential;
use crate::error::Result;
use crate::provider::{InferenceProvider, ProviderInfo};
use crate::types::{ChatRequest, ChatResponse, ModelInfo};
use async_trait::async_trait;
use config::DEFAULT_MAX_TOKENS;
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use url::Url;
use wire::{
    anthropic_error_message, fallback_models, parse_anthropic_response, resolve_thinking_limits,
    split_system_messages, tool_choice_to_anthropic,
};

pub use config::AnthropicConfig;

/// Anthropic provider (Messages API).
///
/// Supports both API keys (`ANTHROPIC_API_KEY`) and Claude subscription OAuth
/// credentials imported from the Claude Code CLI (`claude auth login`,
/// `~/.claude/.credentials.json`, `CLAUDE_CODE_OAUTH_TOKEN`).
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    config: AnthropicConfig,
    http: reqwest::Client,
    /// Credentials imported by [`crate::provider::AuthProvider::login`] (shared across clones).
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
    /// Build the provider from a config. Fails only if the HTTP client cannot be
    /// constructed.
    pub fn new(config: AnthropicConfig) -> Result<Self> {
        let http = super::http::http_client(None)?;
        Ok(Self {
            config,
            http,
            runtime: Arc::new(RwLock::new(None)),
            login_error: Arc::new(RwLock::new(None)),
        })
    }

    /// Build from the environment: `ANTHROPIC_API_KEY` and `CLAUDE_CLI_PATH`.
    pub fn from_env() -> Result<Self> {
        Self::new(AnthropicConfig::default())
    }

    /// The config this provider was built from.
    pub fn config(&self) -> &AnthropicConfig {
        &self.config
    }

    pub(super) fn endpoint(&self, path: &str) -> Result<Url> {
        super::http::join_url(&self.config.base_url, path)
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
        let events = super::http::post_sse(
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
            let mut state = stream::AnthropicStreamState::new(fallback_model);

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

                if let Some(message) = wire::stream_error_message(event_type, &payload) {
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

#[cfg(test)]
mod tests {
    use super::config::{AnthropicConfig, DEFAULT_MAX_TOKENS};
    use super::wire::{
        content_to_anthropic, image_source, parse_anthropic_response, split_system_messages,
        tool_choice_to_anthropic,
    };
    use super::*;
    use crate::types::{Content, ContentPart, MIN_THINKING_BUDGET, Message, Reasoning};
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
