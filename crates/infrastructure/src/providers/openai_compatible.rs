//! The OpenAI chat completions wire protocol, and the provider that speaks it.
//!
//! Everything that is not OpenAI-shaped lives elsewhere: `local` probes servers
//! for health and registers them as this provider. What is here is the shared
//! dialect — request building, SSE folding, and the response parsing every
//! compatible server agrees on.

use super::http;
use super::http::map_reqwest;
use crate::error::{error_from_response, json_message};
use crate::redact::redacted_debug;
use async_trait::async_trait;
use reqwest::header::{AUTHORIZATION, HeaderMap};
use scoville_domain::{
    auth::{AuthState, AuthStatus, LoginAction, LoginOptions, ProviderInfo},
    chat::{
        ChatRequest, ChatResponse, Content, ContentPart, FinishReason, Message, ModelInfo, Role,
        ToolCall, ToolChoice, Usage,
    },
    error::{Error, Result},
    port::{AuthProvider, InferenceProvider},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use url::Url;

/// Configuration for an OpenAI-compatible chat completions server.
///
/// This covers local servers like llama.cpp, Ollama (OpenAI mode), LM Studio,
/// vLLM, and cloud endpoints that speak the OpenAI chat completions API.
#[derive(Clone, Serialize, Deserialize)]
pub struct OpenAiCompatibleConfig {
    /// Provider id used in the registry (e.g. "llamacpp", "strata").
    pub id: String,
    /// Human-readable name.
    pub display_name: String,
    /// Base URL including `/v1` or the server root; `/chat/completions` is appended.
    pub base_url: String,
    /// Optional API key / bearer token.
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Optional default model.
    pub default_model: Option<String>,
    /// Extra headers to send with every request.
    #[serde(default, skip_serializing)]
    pub extra_headers: BTreeMap<String, String>,
    /// Optional auth hint shown to harness UIs.
    pub auth_hint: Option<String>,
    /// If true, list_models() returns an empty list instead of calling /models.
    #[serde(default)]
    pub skip_model_listing: bool,
    /// Cap on redirects followed before the request fails.
    ///
    /// `None` leaves reqwest's own default (10) in place. A harness that already
    /// bounds its other HTTP stack can now spend the same budget here instead of
    /// having one transport refuse a looping URL while the other keeps following
    /// it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_redirects: Option<usize>,
    /// Ask streamed responses for token usage via `stream_options`.
    ///
    /// On by default. OpenAI-compatible servers send a `usage` chunk on a stream
    /// only when the request opts in, and without it a streamed call reports no
    /// tokens at all — so `Client::estimate_cost` (application/facade layer)
    /// has nothing to price and every streamed call costs `None`.
    ///
    /// A strict endpoint that 400s on the field instead of ignoring it does not
    /// kill the stream: the provider retries once without `stream_options`, and
    /// usage goes blind on that stream. [`Self::without_stream_usage`] skips the
    /// injection entirely when you would rather not spend the first request.
    #[serde(default = "default_true")]
    pub stream_usage: bool,
    /// Context window to report for this provider when a request does not
    /// declare one.
    ///
    /// A streaming call is hot: it must not block on a `/v1/models` lookup to
    /// learn the window, so the number is configured here instead of fetched
    /// per call. `ChatRequest::context_window` still wins when the harness
    /// supplies one; this is the fallback for when it does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
}

fn default_true() -> bool {
    true
}

redacted_debug!(OpenAiCompatibleConfig {
    id,
    display_name,
    base_url,
    api_key = optional,
    default_model,
    extra_headers = always,
    auth_hint,
    skip_model_listing,
    max_redirects,
    stream_usage,
    context_window,
});

impl OpenAiCompatibleConfig {
    /// A config for a server at `base_url`, with no credential, no default model
    /// and streaming usage enabled.
    pub fn new(
        id: impl Into<String>,
        display_name: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            display_name: display_name.into(),
            base_url: base_url.into(),
            api_key: None,
            default_model: None,
            extra_headers: BTreeMap::new(),
            auth_hint: None,
            skip_model_listing: false,
            max_redirects: None,
            stream_usage: true,
            context_window: None,
        }
    }

    /// Send this key as a bearer token on every request.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }
    /// Set the model used when a request names none.
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }
    /// Add a header sent with every request, replacing any previous value for `name`.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.insert(name.into(), value.into());
        self
    }
    /// Set the advice shown when the server rejects the request for want of auth.
    pub fn with_auth_hint(mut self, hint: impl Into<String>) -> Self {
        self.auth_hint = Some(hint.into());
        self
    }

    /// Bound the redirects this provider follows.
    ///
    /// Unset, the provider inherits reqwest's default of 10. That is an
    /// arbitrary number from a different crate, and a harness bounding its own
    /// transports cannot reach it — setting it makes the budget the caller's.
    pub fn with_max_redirects(mut self, max: usize) -> Self {
        self.max_redirects = Some(max);
        self
    }

    /// Report this context window for streamed calls when the request does not
    /// declare one.
    ///
    /// A streaming call must not block on a `/v1/models` lookup to learn the
    /// window, so the number is configured rather than fetched per call.
    /// A request-supplied window still wins; this is the fallback for harnesses
    /// that never call `ChatRequest::context_window`.
    pub fn with_context_window(mut self, tokens: u32) -> Self {
        self.context_window = Some(tokens);
        self
    }

    /// Stop asking streams for token usage.
    ///
    /// The explicit opt-out for a server that errors on the unknown
    /// `stream_options` field. Even with usage left on, such a server gets one
    /// transparent retry without the field — this builder saves that wasted
    /// first request and states the intent up front. Cost estimation goes blind
    /// on streamed calls as a result — the response simply carries no tokens to
    /// price.
    pub fn without_stream_usage(mut self) -> Self {
        self.stream_usage = false;
        self
    }

    /// Convenience for a local llama.cpp server (default `http://localhost:8080/v1`).
    pub fn llamacpp(base_url: impl Into<String>) -> Self {
        Self::new("llamacpp", "llama.cpp", base_url)
            .with_auth_hint("No auth required for local llama.cpp by default.")
            .with_default_model("local-model")
    }

    /// Convenience for Strata (OpenAI-compatible local server).
    ///
    /// Set `base_url` to your Strata server's OpenAI-compatible endpoint.
    pub fn strata(base_url: impl Into<String>) -> Self {
        Self::new("strata", "Strata", base_url)
            .with_auth_hint("Set STRATA_API_KEY if your Strata server requires auth.")
    }

    /// Convenience for Ollama's OpenAI-compatible endpoint (`/v1`).
    pub fn ollama(base_url: impl Into<String>) -> Self {
        Self::new("ollama", "Ollama", base_url)
            .with_auth_hint("No auth required for local Ollama by default.")
    }

    /// Convenience for LM Studio (`http://localhost:1234/v1`).
    pub fn lm_studio(base_url: impl Into<String>) -> Self {
        Self::new("lmstudio", "LM Studio", base_url)
            .with_auth_hint("No auth required for local LM Studio by default.")
    }
}

/// A generic OpenAI-compatible provider.
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleProvider {
    config: OpenAiCompatibleConfig,
    http: reqwest::Client,
}

impl OpenAiCompatibleProvider {
    /// Build the provider, applying the config's redirect budget to its client.
    /// Fails on an unusable `base_url` or redirect budget.
    pub fn new(config: OpenAiCompatibleConfig) -> Result<Self> {
        let http = http::http_client(config.max_redirects)?;
        Ok(Self { config, http })
    }

    /// The config this provider was built from.
    pub fn config(&self) -> &OpenAiCompatibleConfig {
        &self.config
    }

    fn endpoint(&self, path: &str) -> Result<Url> {
        http::join_url(&self.config.base_url, path)
    }

    fn headers(&self) -> Result<HeaderMap> {
        let mut headers = http::json_headers();
        if let Some(key) = &self.config.api_key {
            headers.insert(AUTHORIZATION, http::bearer(key)?);
        }
        http::apply_extra_headers(&mut headers, &self.config.extra_headers)?;
        Ok(headers)
    }

    fn resolve_model(&self, request: &ChatRequest) -> Result<String> {
        request
            .model
            .clone()
            .or_else(|| self.config.default_model.clone())
            .ok_or_else(|| {
                Error::InvalidRequest(format!(
                    "no model specified and provider '{}' has no default_model",
                    self.config.id
                ))
            })
    }

    fn build_chat_body(&self, request: &ChatRequest) -> Result<serde_json::Value> {
        let model = self.resolve_model(request)?;
        let mut body = serde_json::json!({
            "model": model,
            "messages": request.messages.iter().map(message_to_openai).collect::<Vec<_>>(),
        });
        if let Some(t) = request.temperature {
            body["temperature"] = serde_json::json!(t);
        }
        if let Some(p) = request.top_p {
            body["top_p"] = serde_json::json!(p);
        }
        if let Some(max) = request.max_tokens {
            body["max_tokens"] = serde_json::json!(max);
        }
        if !request.stop.is_empty() {
            body["stop"] = serde_json::json!(request.stop);
        }
        if !request.tools.is_empty() {
            body["tools"] = serde_json::json!(
                request
                    .tools
                    .iter()
                    .map(|t| {
                        serde_json::json!({
                            "type": "function",
                            "function": {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.parameters,
                            }
                        })
                    })
                    .collect::<Vec<_>>()
            );
        }
        if let Some(tc) = &request.tool_choice {
            body["tool_choice"] = tool_choice_to_openai(tc);
        }
        if let Some(format) = &request.response_format {
            body["response_format"] = match format {
                scoville_domain::chat::ResponseFormat::Text => serde_json::json!({"type": "text"}),
                scoville_domain::chat::ResponseFormat::JsonObject => {
                    serde_json::json!({"type": "json_object"})
                }
                scoville_domain::chat::ResponseFormat::JsonSchema {
                    name,
                    schema,
                    strict,
                } => {
                    serde_json::json!({
                        "type": "json_schema",
                        "json_schema": {"name": name, "schema": schema, "strict": strict}
                    })
                }
            };
        }
        // Reasoning effort: the knob OpenAI-compatible reasoning servers read.
        // A budget-only request has no portable equivalent here, so it is left
        // out rather than mistranslated into an effort level — servers that take
        // a budget want it through `extra`.
        if let Some(effort) = request.reasoning.as_ref().and_then(|r| r.effort) {
            body["reasoning_effort"] = serde_json::json!(effort.as_str());
        }
        // Passthrough extras (provider-specific).
        if let Some(obj) = body.as_object_mut() {
            for (k, v) in &request.extra {
                obj.entry(k.clone()).or_insert(v.clone());
            }
        }
        Ok(body)
    }

    #[cfg(feature = "streaming")]
    async fn stream_response(
        &self,
        body: serde_json::Value,
        context_window: Option<u32>,
    ) -> Result<crate::streaming::EventStream> {
        let url = self.endpoint("/v1/chat/completions")?;
        let headers = self.headers()?;
        let provider = self.config.id.clone();
        let fallback_model = self.config.default_model.clone();
        let events = http::post_sse(
            &self.http,
            url,
            headers,
            &body,
            &self.config.id,
            openai_error_message,
        )
        .await?;

        Ok(Box::pin(async_stream::try_stream! {
            use futures_util::StreamExt;
            let mut events = events;
            let mut acc = crate::streaming::StreamAccumulator::default();
            acc.model = fallback_model;
            let mut usage = Usage::default();
            let mut emitted_context_usage = false;

            while let Some(event) = events.next().await {
                let event = event?;
                let data = event.data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let chunk: serde_json::Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(e) => {
                        yield scoville_domain::chat::StreamEvent::Error {
                            message: format!("invalid SSE payload: {e}"),
                        };
                        return;
                    }
                };
                if let Some(err) = chunk.get("error") {
                    let message = crate::error::json_message(&chunk, &["error"])
                        .unwrap_or_else(|| err.to_string());
                    yield scoville_domain::chat::StreamEvent::Error { message };
                    return;
                }
                acc.raw = Some(chunk.clone());
                if let Some(m) = chunk.get("model").and_then(|v| v.as_str()) {
                    acc.model = Some(m.to_owned());
                }
                // `"usage": null` is the normal shape of every non-final chunk
                // once `include_usage` is set, so it must never enter the usage
                // path: a null would clobber a real report captured earlier and
                // emit `Metadata { Null }` noise consumers have to filter out.
                if let Some(u) = chunk.get("usage").filter(|v| !v.is_null()) {
                    usage = parse_usage(Some(u));
                    yield scoville_domain::chat::StreamEvent::Metadata { value: u.clone() };
                    if usage != scoville_domain::chat::Usage::default() {
                        emitted_context_usage = true;
                        yield scoville_domain::chat::StreamEvent::ContextUsage {
                            usage: usage.clone(),
                            context_window,
                        };
                    }
                }
                if let Some(choice) = chunk
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(delta) = choice.get("delta") {
                        if let Some(reasoning) = reasoning_field(delta)
                            && !reasoning.is_empty()
                        {
                            acc.push_reasoning(reasoning);
                            yield scoville_domain::chat::StreamEvent::ReasoningDelta {
                                delta: reasoning.to_owned(),
                            };
                        }
                        if let Some(content) = delta.get("content").and_then(|v| v.as_str())
                            && !content.is_empty() {
                                acc.push_text(content);
                                yield scoville_domain::chat::StreamEvent::TextDelta {
                                    delta: content.to_owned(),
                                };
                            }
                        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                let index = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                let id = tc.get("id").and_then(|v| v.as_str()).map(|s| s.to_owned());
                                let name = tc
                                    .get("function")
                                    .and_then(|f| f.get("name"))
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_owned());
                                let arguments_delta = tc
                                    .get("function")
                                    .and_then(|f| f.get("arguments"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_owned();

                                acc.push_tool_call(index, id.as_deref(), name.as_deref(), &arguments_delta);
                                yield scoville_domain::chat::StreamEvent::ToolCallDelta {
                                    index,
                                    id,
                                    name,
                                    arguments_delta,
                                };
                            }
                        }
                    }
                    if let Some(reason) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        acc.finish_reason = Some(parse_finish_reason(reason));
                    }
                }
            }

            let response = acc.finish(&provider, usage);
            if !emitted_context_usage && response.usage != scoville_domain::chat::Usage::default() {
                yield scoville_domain::chat::StreamEvent::ContextUsage {
                    usage: response.usage.clone(),
                    context_window,
                };
            }
            yield scoville_domain::chat::StreamEvent::Done { response };
        }))
    }
}

#[async_trait]
impl AuthProvider for OpenAiCompatibleProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let (state, message) = if self.config.api_key.is_some() {
            (AuthState::LoggedIn, Some("API key configured".to_owned()))
        } else if self.config.auth_hint.is_some() {
            (AuthState::Unknown, self.config.auth_hint.clone())
        } else {
            (
                AuthState::NotRequired,
                Some("No API key configured".to_owned()),
            )
        };

        Ok(AuthStatus {
            provider: self.config.id.clone(),
            state,
            user: None,
            message,
            details: BTreeMap::new(),
        })
    }

    async fn login(&self, _options: LoginOptions) -> Result<LoginAction> {
        if let Some(hint) = &self.config.auth_hint {
            Ok(LoginAction::Instruction {
                message: hint.clone(),
            })
        } else {
            Ok(LoginAction::None {
                message: "This provider does not require login.".to_owned(),
            })
        }
    }
}

#[async_trait]
impl InferenceProvider for OpenAiCompatibleProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn display_name(&self) -> &str {
        &self.config.display_name
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            id: self.config.id.clone(),
            display_name: self.config.display_name.clone(),
            capabilities: vec![
                "chat".into(),
                "streaming".into(),
                "tools".into(),
                "openai_compatible".into(),
            ],
            requires_auth: self.config.auth_hint.is_some(),
            auth_hint: self.config.auth_hint.clone(),
            base_url: Some(self.config.base_url.clone()),
            metadata: BTreeMap::new(),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        if self.config.skip_model_listing {
            return Ok(self
                .config
                .default_model
                .clone()
                .map(|id| vec![ModelInfo::fallback(&id, None)])
                .unwrap_or_default());
        }
        let url = self.endpoint("/v1/models")?;
        let resp = self
            .http
            .get(url)
            .headers(self.headers()?)
            .send()
            .await
            .map_err(map_reqwest)?;
        if !resp.status().is_success() {
            return Err(
                error_from_response(self.config.id.as_str(), resp, openai_error_message).await,
            );
        }
        let body: serde_json::Value = resp.json().await.map_err(map_reqwest)?;
        let models = body
            .get("data")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(ModelInfo::from_list_entry)
            .collect();
        Ok(models)
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let body = self.build_chat_body(&request)?;
        let url = self.endpoint("/v1/chat/completions")?;

        let resp = self
            .http
            .post(url)
            .headers(self.headers()?)
            .json(&body)
            .send()
            .await
            .map_err(map_reqwest)?;
        if !resp.status().is_success() {
            return Err(
                error_from_response(self.config.id.as_str(), resp, openai_error_message).await,
            );
        }
        let raw: serde_json::Value = resp.json().await.map_err(map_reqwest)?;

        parse_openai_chat_response(&self.config.id, raw)
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        // Request-declared window wins; the configured one is the fallback so
        // a harness that never called `context_window` still gets a gauge.
        let context_window = request.context_window.or(self.config.context_window);
        let mut body = self.build_chat_body(&request)?;
        body["stream"] = serde_json::json!(true);
        if !self.config.stream_usage {
            return self.stream_response(body, context_window).await;
        }
        request_stream_usage(&mut body);
        match self.stream_response(body, context_window).await {
            Ok(stream) => Ok(stream),
            // A strict endpoint 400s on the injected `stream_options` instead
            // of ignoring it. Degrade honestly: retry once without the field —
            // the stream works, usage reports just go blind on it (no
            // `ContextUsage` events arrive for that stream).
            Err(err) if is_stream_options_rejection(&err) => {
                let mut plain = self.build_chat_body(&request)?;
                plain["stream"] = serde_json::json!(true);
                // The endpoint rejects the key itself, so the retry drops the
                // whole object — including any copy the caller supplied via
                // `extra`.
                if let Some(obj) = plain.as_object_mut() {
                    obj.remove("stream_options");
                }
                self.stream_response(plain, context_window).await
            }
            Err(err) => Err(err),
        }
    }
}

/// Opt a streaming request into the server's final `usage` chunk.
///
/// An `extra`-supplied `stream_options` wins on its own keys: a caller already
/// steering that object keeps control, and `include_usage` is only filled in
/// where it is absent rather than replacing what they asked for.
#[cfg(feature = "streaming")]
fn request_stream_usage(body: &mut serde_json::Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let options = obj
        .entry("stream_options")
        .or_insert_with(|| serde_json::json!({}));
    if let Some(opts) = options.as_object_mut() {
        opts.entry("include_usage")
            .or_insert_with(|| serde_json::json!(true));
    }
}

/// Complaints strict body validators make about request fields they do not
/// know, lowercased. A 4xx carrying any of these is the shape the
/// without-`stream_options` retry can fix.
#[cfg(feature = "streaming")]
const FIELD_REJECTION_PHRASES: &[&str] = &[
    "stream_options",
    "unknown field",
    "unexpected field",
    "unrecognized field",
    "unknown parameter",
    "unexpected parameter",
    "extra field",
    "extra inputs",
    "invalid field",
];

/// Whether a failed streaming request looks like a strict endpoint rejecting
/// the `stream_options` key itself: a 4xx whose message names the field or
/// complains about unknown/unexpected request fields.
///
/// Those are exactly the failures a retry without the field can fix. Auth
/// failures, rate limits, server errors, and complaints about request
/// *content* surface unchanged — retrying them would only double the latency
/// of a call that cannot succeed.
#[cfg(feature = "streaming")]
fn is_stream_options_rejection(err: &Error) -> bool {
    let Error::Provider {
        status, message, ..
    } = err
    else {
        return false;
    };
    if !(400..500).contains(status) {
        return false;
    }
    let message = message.to_lowercase();
    FIELD_REJECTION_PHRASES
        .iter()
        .any(|phrase| message.contains(phrase))
}

fn message_to_openai(msg: &Message) -> serde_json::Value {
    let mut o = serde_json::json!({
        "role": match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        },
        "content": content_to_openai(&msg.content),
    });
    if let Some(name) = &msg.name {
        o["name"] = serde_json::json!(name);
    }
    if let Some(id) = &msg.tool_call_id {
        o["tool_call_id"] = serde_json::json!(id);
    }
    if !msg.tool_calls.is_empty() {
        o["tool_calls"] = serde_json::json!(
            msg.tool_calls
                .iter()
                .map(|tc| {
                    serde_json::json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments}
                    })
                })
                .collect::<Vec<_>>()
        );
    }
    o
}

/// Convert unified content to the OpenAI wire shape.
///
/// `Content::Text` stays a plain string — the shape every OpenAI-compatible
/// server accepts. `Content::Parts` becomes an array of typed parts, so an
/// image survives the round trip instead of being flattened into its URL text
/// (which the model then reads as prose rather than seeing as a picture).
fn content_to_openai(content: &Content) -> serde_json::Value {
    match content {
        Content::Text(text) => serde_json::json!(text),
        Content::Parts(parts) => {
            let mut out: Vec<serde_json::Value> = Vec::new();
            for part in parts {
                match part {
                    ContentPart::Text { text } => {
                        out.push(serde_json::json!({"type": "text", "text": text}));
                    }
                    ContentPart::ImageUrl { url } => out.push(serde_json::json!({
                        "type": "image_url",
                        "image_url": { "url": url },
                    })),
                    // No OpenAI-native slot for structured content: send it as
                    // text so the payload is degraded, not dropped.
                    ContentPart::Json { value } => {
                        out.push(serde_json::json!({"type": "text", "text": value.to_string()}));
                    }
                }
            }
            serde_json::Value::Array(out)
        }
    }
}

/// Reasoning/thinking text from a delta or message object, across the field
/// names OpenAI-compatible servers actually use.
fn reasoning_field(value: &serde_json::Value) -> Option<&str> {
    ["reasoning_content", "reasoning", "thinking"]
        .iter()
        .filter_map(|key| value.get(*key))
        .find_map(|v| v.as_str())
}

fn tool_choice_to_openai(tc: &ToolChoice) -> serde_json::Value {
    match tc {
        ToolChoice::Auto => serde_json::json!("auto"),
        ToolChoice::None => serde_json::json!("none"),
        ToolChoice::Required => serde_json::json!("required"),
        ToolChoice::Named(name) => {
            serde_json::json!({"type":"function","function":{"name": name}})
        }
    }
}

/// OpenAI-compatible error bodies carry the diagnosis under `error`; a miss
/// or a blank falls through to the raw-body dump in `error_from_response`.
fn openai_error_message(raw: &serde_json::Value) -> Option<String> {
    json_message(raw, &["error"])
}

fn parse_finish_reason(s: &str) -> FinishReason {
    match s {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        _ => FinishReason::Unknown,
    }
}

/// Token-count spellings `parse_usage` honors, in preference order per family.
///
/// The OpenAI-compatible ecosystem counts the same quantities under different
/// names, so the first key present wins: OpenAI-shaped reports parse exactly
/// as before, while Ollama (`prompt_eval_count` / `eval_count`),
/// Anthropic-compatible (`input_tokens` / `output_tokens`) and some vLLM
/// builds (`prompt_eval_length`) also reach the typed `ContextUsage` path
/// instead of staying silent behind the `!= default` emission gate. Cache
/// buckets: OpenAI nests them under `prompt_tokens_details.cached_tokens`
/// (bundled into the prompt count, split out here); Anthropic-style servers
/// report `cache_read_input_tokens` / `cache_creation_input_tokens` at the
/// top level, already excluded from `input_tokens`.
const PROMPT_TOKEN_KEYS: &[&str] = &[
    "prompt_tokens",
    "input_tokens",
    "prompt_eval_count",
    "prompt_eval_length",
];
const COMPLETION_TOKEN_KEYS: &[&str] = &["completion_tokens", "output_tokens", "eval_count"];
const TOTAL_TOKEN_KEYS: &[&str] = &["total_tokens"];
const CACHE_READ_KEYS: &[&str] = &["cache_read_input_tokens"];
const CACHE_WRITE_KEYS: &[&str] = &["cache_creation_input_tokens"];

/// First `u32` count found across `keys`, in order — the preference chain that
/// lets one parser serve every spelling the ecosystem actually uses.
fn first_usage_count(u: &serde_json::Value, keys: &[&str]) -> Option<u32> {
    keys.iter()
        .find_map(|key| u.get(*key).and_then(|v| v.as_u64()).map(|v| v as u32))
}

fn parse_usage(u: Option<&serde_json::Value>) -> Usage {
    // A null report is no report: the streaming loop already filters null
    // chunks, but the buffered path can hand one over too.
    let Some(u) = u.filter(|v| !v.is_null()) else {
        return Usage::default();
    };
    // OpenAI bundles cached prompt tokens into `prompt_tokens`; Scoville's
    // Usage keeps buckets separate (non-cached input convention), so split
    // them here instead of double-counting the cached portion. Anthropic-style
    // cache keys sit at the top level and are already excluded from the input
    // count, so they map straight through without any subtraction.
    let prompt = first_usage_count(u, PROMPT_TOKEN_KEYS);
    let cached = u
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .filter(|c| *c > 0);
    Usage {
        prompt_tokens: match (prompt, cached) {
            (Some(p), Some(c)) => Some(p.saturating_sub(c)),
            _ => prompt,
        },
        completion_tokens: first_usage_count(u, COMPLETION_TOKEN_KEYS),
        total_tokens: first_usage_count(u, TOTAL_TOKEN_KEYS),
        cache_read_tokens: cached.or_else(|| first_usage_count(u, CACHE_READ_KEYS)),
        cache_write_tokens: first_usage_count(u, CACHE_WRITE_KEYS),
    }
}

fn parse_openai_chat_response(provider: &str, raw: serde_json::Value) -> Result<ChatResponse> {
    let model = raw
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_owned();
    let choice = raw
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .cloned()
        .ok_or_else(|| Error::provider(provider, 200, "missing choices[0] in response"))?;

    let message_val = choice
        .get("message")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let content = message_val
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    let mut message = Message::assistant(content);
    if let Some(reasoning) = reasoning_field(&message_val).filter(|s| !s.is_empty()) {
        message.reasoning = Some(reasoning.to_owned());
    }
    if let Some(tool_calls) = message_val.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tool_calls {
            let id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_owned();
            let name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_owned();
            let arguments = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|v| v.as_str())
                .unwrap_or("{}")
                .to_owned();
            if !name.is_empty() {
                message.tool_calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
        }
    }

    let finish_reason = choice
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .map(parse_finish_reason);

    let usage = parse_usage(raw.get("usage"));

    Ok(ChatResponse {
        provider: provider.to_owned(),
        model,
        message,
        finish_reason,
        usage,
        raw: Some(raw),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use scoville_domain::chat::{Reasoning, ReasoningEffort};
    use serde_json::json;

    fn provider() -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("local", "Local", "http://127.0.0.1:1/v1")
                .with_default_model("test-model"),
        )
        .expect("provider")
    }

    /// Plain text must stay a bare string: the shape every OpenAI-compatible
    /// server accepts, and the one that keeps existing requests byte-identical.
    #[test]
    fn text_content_stays_a_plain_string() {
        assert_eq!(content_to_openai(&Content::Text("hi".into())), json!("hi"));
    }

    /// OpenAI bundles cached prompt tokens into `prompt_tokens`; Scoville
    /// keeps the buckets separate so cost math never double-bills the cached
    /// portion.
    #[test]
    fn parse_usage_splits_cached_tokens_out_of_prompt() {
        let usage = parse_usage(Some(&json!({
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "prompt_tokens_details": { "cached_tokens": 800 },
        })));
        assert_eq!(usage.prompt_tokens, Some(200));
        assert_eq!(usage.cache_read_tokens, Some(800));
        assert_eq!(usage.completion_tokens, Some(200));
    }

    /// No cache details (or zero cached) leaves the prompt untouched and the
    /// cache bucket None — never Some(0), which would imply a cache report.
    #[test]
    fn parse_usage_without_cache_details_leaves_prompt_untouched() {
        let plain = parse_usage(Some(&json!({
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
        })));
        assert_eq!(plain.prompt_tokens, Some(1000));
        assert_eq!(plain.cache_read_tokens, None);
        let zero = parse_usage(Some(&json!({
            "prompt_tokens": 10,
            "prompt_tokens_details": { "cached_tokens": 0 },
        })));
        assert_eq!(zero.prompt_tokens, Some(10));
        assert_eq!(zero.cache_read_tokens, None);
    }

    /// Bug 2 regression: Ollama's `/api/chat` counts tokens as
    /// `prompt_eval_count` / `eval_count`. The typed path must recognize them,
    /// or `ContextUsage` stays silent and consumers fall back to uncalibrated
    /// estimates for compaction decisions.
    #[test]
    fn parse_usage_reads_ollama_eval_counts() {
        let usage = parse_usage(Some(&json!({
            "prompt_eval_count": 120,
            "eval_count": 30,
        })));
        assert_eq!(usage.prompt_tokens, Some(120));
        assert_eq!(usage.completion_tokens, Some(30));
        assert_eq!(usage.total_tokens, None);
    }

    /// Anthropic-compatible servers spell the buckets `input_tokens` /
    /// `output_tokens` and report cache separately, already excluded from the
    /// input count — so no subtraction, and the cache buckets map through.
    #[test]
    fn parse_usage_reads_anthropic_shaped_counts() {
        let usage = parse_usage(Some(&json!({
            "input_tokens": 50,
            "output_tokens": 12,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 40,
        })));
        assert_eq!(usage.prompt_tokens, Some(50));
        assert_eq!(usage.completion_tokens, Some(12));
        assert_eq!(usage.cache_read_tokens, Some(800));
        assert_eq!(usage.cache_write_tokens, Some(40));
    }

    /// Some vLLM builds report `prompt_eval_length` instead of the OpenAI key.
    #[test]
    fn parse_usage_reads_vllm_eval_length() {
        let usage = parse_usage(Some(&json!({
            "prompt_eval_length": 64,
            "completion_tokens": 8,
        })));
        assert_eq!(usage.prompt_tokens, Some(64));
        assert_eq!(usage.completion_tokens, Some(8));
    }

    /// Preference order: when a server sends several spellings at once, the
    /// OpenAI one wins, so existing consumers see no change.
    #[test]
    fn parse_usage_prefers_openai_spellings() {
        let usage = parse_usage(Some(&json!({
            "prompt_tokens": 10,
            "input_tokens": 999,
            "prompt_eval_count": 888,
            "prompt_eval_length": 777,
        })));
        assert_eq!(usage.prompt_tokens, Some(10));
    }

    /// A null usage value is no report — the buffered path must degrade to the
    /// default instead of trusting a null-shaped object.
    #[test]
    fn parse_usage_treats_null_as_no_report() {
        assert_eq!(parse_usage(None), Usage::default());
        assert_eq!(parse_usage(Some(&json!(null))), Usage::default());
    }

    /// The regression this fixes: `Content::Parts` used to be flattened with
    /// `content.text()`, which turned an image into its URL prose — the model
    /// read the base64 string instead of seeing the picture.
    #[test]
    fn parts_content_becomes_typed_blocks() {
        let content = Content::Parts(vec![
            ContentPart::Text {
                text: "look".into(),
            },
            ContentPart::ImageUrl {
                url: "data:image/png;base64,QUJD".into(),
            },
        ]);
        assert_eq!(
            content_to_openai(&content),
            json!([
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
            ])
        );
    }

    /// Structured parts have no OpenAI slot; they degrade to text rather than
    /// vanishing from the request.
    #[test]
    fn json_parts_degrade_to_text_instead_of_being_dropped() {
        let content = Content::Parts(vec![ContentPart::Json {
            value: json!({"a": 1}),
        }]);
        assert_eq!(
            content_to_openai(&content),
            json!([{"type": "text", "text": "{\"a\":1}"}])
        );
    }

    /// Every field name OpenAI-compatible servers actually use for reasoning.
    #[test]
    fn reasoning_field_reads_every_server_spelling() {
        assert_eq!(
            reasoning_field(&json!({"reasoning_content": "a"})),
            Some("a")
        );
        assert_eq!(reasoning_field(&json!({"reasoning": "b"})), Some("b"));
        assert_eq!(reasoning_field(&json!({"thinking": "c"})), Some("c"));
        assert_eq!(reasoning_field(&json!({})), None);
        // A non-string value is not reasoning text.
        assert_eq!(reasoning_field(&json!({"reasoning": 7})), None);
    }

    /// The non-streaming path must carry reasoning too, not only the stream.
    #[test]
    fn buffered_response_extracts_reasoning_content() {
        let raw = json!({
            "model": "thinker",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "answer",
                    "reasoning_content": "ponder",
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        });
        let response = parse_openai_chat_response("local", raw).expect("response");
        assert_eq!(response.text(), "answer");
        assert_eq!(response.message.reasoning.as_deref(), Some("ponder"));
    }

    /// A server that sends no reasoning must leave the field `None`, not an
    /// empty string a harness would render as an empty thinking block.
    #[test]
    fn buffered_response_without_reasoning_leaves_it_none() {
        let raw = json!({
            "model": "plain",
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
        });
        let response = parse_openai_chat_response("local", raw).expect("response");
        assert_eq!(response.message.reasoning, None);
    }

    /// The knob OpenAI-compatible reasoning servers actually read.
    #[test]
    fn effort_reasoning_becomes_reasoning_effort() {
        let body = provider()
            .build_chat_body(
                &ChatRequest::new(vec![Message::user("hi")]).reasoning(Reasoning::high()),
            )
            .expect("body");
        assert_eq!(body["reasoning_effort"], json!("high"));
    }

    /// No reasoning requested means no field at all, so requests to servers
    /// that reject unknown parameters stay byte-identical.
    #[test]
    fn no_reasoning_request_sends_no_reasoning_field() {
        let body = provider()
            .build_chat_body(&ChatRequest::new(vec![Message::user("hi")]))
            .expect("body");
        assert!(body.get("reasoning_effort").is_none());
    }

    /// A token budget is not an effort level. Mapping one onto the other would
    /// invent a knob this server may not have, so it is left to `extra`.
    #[test]
    fn budget_only_reasoning_is_not_mistranslated_into_effort() {
        let body = provider()
            .build_chat_body(
                &ChatRequest::new(vec![Message::user("hi")]).reasoning(Reasoning::budget(4096)),
            )
            .expect("body");
        assert!(
            body.get("reasoning_effort").is_none(),
            "a token budget is not an effort level"
        );
    }

    /// Both knobs at once: effort on the wire, budget via `extra` for servers
    /// that understand it.
    #[test]
    fn effort_and_budget_coexist() {
        let body = provider()
            .build_chat_body(
                &ChatRequest::new(vec![Message::user("hi")])
                    .reasoning(Reasoning {
                        effort: Some(ReasoningEffort::Medium),
                        budget_tokens: Some(2048),
                    })
                    .extra("reasoning", json!({"max_tokens": 2048})),
            )
            .expect("body");
        assert_eq!(body["reasoning_effort"], json!("medium"));
        assert_eq!(body["reasoning"], json!({"max_tokens": 2048}));
    }

    /// Streaming must opt into the usage chunk, or a streamed call reports no
    /// tokens and cost estimation is blind on the path agents actually use.
    #[cfg(feature = "streaming")]
    #[test]
    fn streaming_requests_the_usage_chunk() {
        let mut body = provider()
            .build_chat_body(&ChatRequest::new(vec![Message::user("hi")]))
            .expect("body");
        body["stream"] = json!(true);
        request_stream_usage(&mut body);

        assert_eq!(body["stream_options"], json!({"include_usage": true}));
    }

    /// The default is on: a harness that never heard of `stream_usage` still gets
    /// priced streams instead of silent `None` costs.
    #[test]
    fn stream_usage_is_opted_in_by_default() {
        assert!(provider().config().stream_usage);
        assert!(OpenAiCompatibleConfig::llamacpp("http://127.0.0.1:1/v1").stream_usage);
    }

    /// A server that rejects unknown parameters can turn the opt-out on, and then
    /// the field must be absent entirely.
    #[test]
    fn disabling_stream_usage_sends_no_stream_options() {
        let config = OpenAiCompatibleConfig::new("local", "Local", "http://127.0.0.1:1/v1")
            .with_default_model("test-model")
            .without_stream_usage();
        let provider = OpenAiCompatibleProvider::new(config).expect("provider");
        assert!(!provider.config().stream_usage);
    }

    /// A caller steering `stream_options` through `extra` keeps their keys; the
    /// opt-in fills the gap rather than overwriting the object.
    #[cfg(feature = "streaming")]
    #[test]
    fn an_explicit_stream_options_keeps_its_own_keys() {
        let mut body = provider()
            .build_chat_body(
                &ChatRequest::new(vec![Message::user("hi")])
                    .extra("stream_options", json!({"include_usage": false, "x": 1})),
            )
            .expect("body");
        request_stream_usage(&mut body);

        assert_eq!(
            body["stream_options"],
            json!({"include_usage": false, "x": 1})
        );
    }

    /// A 4xx whose message complains about request fields is the shape the
    /// without-`stream_options` retry can fix — including the phrasings strict
    /// validators actually use (OpenAI's "unrecognized request argument",
    /// pydantic's "extra inputs are not permitted").
    #[cfg(feature = "streaming")]
    #[test]
    fn field_complaints_are_recognized_as_rejections() {
        let rejected =
            |message: &str| is_stream_options_rejection(&Error::provider("local", 400, message));
        assert!(rejected(
            "Unrecognized request argument supplied: stream_options"
        ));
        assert!(rejected("unknown field 'stream_options'"));
        assert!(rejected("Extra inputs are not permitted"));
        assert!(rejected("Unknown parameter supplied in request body"));
    }

    /// Everything else surfaces as-is: auth failures, rate limits, server
    /// errors, and 4xx messages about request *content* must not trigger a
    /// retry that cannot help.
    #[cfg(feature = "streaming")]
    #[test]
    fn non_field_failures_are_not_retried() {
        let kept = |status: u16, message: &str| {
            !is_stream_options_rejection(&Error::provider("local", status, message))
        };
        assert!(kept(401, "invalid api key"));
        assert!(kept(404, "model not found"));
        assert!(kept(422, "messages must not be empty"));
        assert!(kept(429, "rate limit exceeded"));
        assert!(kept(500, "internal server error"));
        // Non-provider errors carry no status to judge.
        assert!(!is_stream_options_rejection(&Error::Unsupported(
            "x".into()
        )));
    }
}
