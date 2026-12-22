use crate::{
    error::{Error, Result},
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    types::{
        ChatRequest, ChatResponse, Content, ContentPart, FinishReason, Message, ModelInfo, Role,
        Usage,
    },
};
use async_trait::async_trait;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use url::Url;

/// Configuration for an OpenAI-compatible chat completions server.
///
/// This covers local servers like llama.cpp, Ollama (OpenAI mode), LM Studio,
/// vLLM, and cloud endpoints that speak the OpenAI chat completions API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiCompatibleConfig {
    /// Provider id used in the registry (e.g. "llamacpp", "strata").
    pub id: String,
    /// Human-readable name.
    pub display_name: String,
    /// Base URL including `/v1` or the server root; `/chat/completions` is appended.
    pub base_url: String,
    /// Optional API key / bearer token.
    pub api_key: Option<String>,
    /// Optional default model.
    pub default_model: Option<String>,
    /// Extra headers to send (e.g. OpenRouter referer headers).
    #[serde(default)]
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
}

impl OpenAiCompatibleConfig {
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
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }
    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = Some(model.into());
        self
    }
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.insert(name.into(), value.into());
        self
    }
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
    pub fn new(config: OpenAiCompatibleConfig) -> Result<Self> {
        let mut builder = reqwest::Client::builder()
            .user_agent("scoville/0.1")
            // Bound the connect phase. Without it an unreachable host hangs on
            // TCP SYN for the OS default (minutes), and the caller's own
            // deadline is the only thing that would ever notice.
            .connect_timeout(std::time::Duration::from_secs(10));
        if let Some(max) = config.max_redirects {
            builder = builder.redirect(reqwest::redirect::Policy::limited(max));
        }
        let http = builder.build()?;
        Ok(Self { config, http })
    }

    pub fn config(&self) -> &OpenAiCompatibleConfig {
        &self.config
    }

    fn endpoint(&self, path: &str) -> Result<Url> {
        let base = self.config.base_url.trim_end_matches('/');
        let path = if path.starts_with('/') {
            path
        } else {
            &format!("/{path}")
        };
        // Avoid double `/v1` when base already includes `/v1` and path also starts with `/v1`.
        let full = if base.ends_with("/v1") && path.starts_with("/v1/") {
            format!("{}{}", &base[..base.len() - 3], path)
        } else {
            format!("{base}{path}")
        };
        Ok(Url::parse(&full)?)
    }

    fn headers(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(key) = &self.config.api_key {
            let value = HeaderValue::from_str(&format!("Bearer {}", key))
                .map_err(|e| Error::Config(format!("invalid api key header: {e}")))?;
            headers.insert(AUTHORIZATION, value);
        }
        for (k, v) in &self.config.extra_headers {
            let name = HeaderName::from_bytes(k.as_bytes())
                .map_err(|e| Error::Config(format!("invalid header name '{k}': {e}")))?;
            let value = HeaderValue::from_str(v)
                .map_err(|e| Error::Config(format!("invalid header value for '{k}': {e}")))?;
            headers.insert(name, value);
        }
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
    ) -> Result<crate::streaming::EventStream> {
        let url = self.endpoint("/v1/chat/completions")?;
        let mut headers = self.headers()?;
        headers.insert(
            reqwest::header::ACCEPT,
            reqwest::header::HeaderValue::from_static("text/event-stream"),
        );

        let resp = self
            .http
            .post(url)
            .headers(headers)
            .json(&body)
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(error_from_response(&self.config.id, resp).await);
        }

        let provider = self.config.id.clone();
        let fallback_model = self.config.default_model.clone();
        let events = crate::streaming::sse_events(resp.bytes_stream());

        Ok(Box::pin(async_stream::try_stream! {
            use futures_util::StreamExt;
            let mut events = Box::pin(events);
            let mut text = String::new();
            let mut reasoning_text = String::new();
            let mut tool_calls: Vec<crate::types::ToolCall> = Vec::new();
            let mut usage = Usage::default();
            let mut finish_reason = None;
            let mut model = fallback_model.unwrap_or_else(|| "unknown".to_owned());
            let mut last_raw: Option<serde_json::Value> = None;

            while let Some(event) = events.next().await {
                let event = event?;
                let data = event.data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let chunk: serde_json::Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(e) => {
                        yield crate::types::StreamEvent::Error {
                            message: format!("invalid SSE payload: {e}"),
                        };
                        return;
                    }
                };
                if let Some(err) = chunk.get("error") {
                    let message = err
                        .get("message")
                        .and_then(|m| m.as_str())
                        .or_else(|| err.as_str())
                        .map(str::to_owned)
                        .unwrap_or_else(|| err.to_string());
                    yield crate::types::StreamEvent::Error { message };
                    return;
                }
                last_raw = Some(chunk.clone());
                if let Some(m) = chunk.get("model").and_then(|v| v.as_str()) {
                    model = m.to_owned();
                }
                if let Some(u) = chunk.get("usage") {
                    usage = parse_usage(Some(u));
                    yield crate::types::StreamEvent::Metadata { value: u.clone() };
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
                            reasoning_text.push_str(reasoning);
                            yield crate::types::StreamEvent::ReasoningDelta {
                                delta: reasoning.to_owned(),
                            };
                        }
                        if let Some(content) = delta.get("content").and_then(|v| v.as_str())
                            && !content.is_empty() {
                                text.push_str(content);
                                yield crate::types::StreamEvent::TextDelta {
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

                                if let (Some(id), Some(name)) = (&id, &name) {
                                    if tool_calls.len() <= index {
                                        tool_calls.resize_with(index + 1, || crate::types::ToolCall {
                                            id: String::new(),
                                            name: String::new(),
                                            arguments: String::new(),
                                        });
                                    }
                                    tool_calls[index].id = id.clone();
                                    tool_calls[index].name = name.clone();
                                }
                                if !arguments_delta.is_empty() {
                                    if tool_calls.len() <= index {
                                        tool_calls.resize_with(index + 1, || crate::types::ToolCall {
                                            id: String::new(),
                                            name: String::new(),
                                            arguments: String::new(),
                                        });
                                    }
                                    tool_calls[index].arguments.push_str(&arguments_delta);
                                }
                                yield crate::types::StreamEvent::ToolCallDelta {
                                    index,
                                    id,
                                    name,
                                    arguments_delta,
                                };
                            }
                        }
                    }
                    if let Some(reason) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        finish_reason = Some(parse_finish_reason(reason));
                    }
                }
            }

            let mut message = Message::assistant(text);
            message.tool_calls = tool_calls;
            if !reasoning_text.is_empty() {
                message.reasoning = Some(reasoning_text);
            }
            yield crate::types::StreamEvent::Done {
                response: ChatResponse {
                    provider: provider.clone(),
                    model,
                    message,
                    finish_reason,
                    usage,
                    raw: last_raw,
                },
            };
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
            requires_auth: self.config.api_key.is_none() && self.config.auth_hint.is_some(),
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
                .map(|id| {
                    vec![ModelInfo {
                        id,
                        display_name: None,
                        context_window: None,
                        capabilities: vec![],
                        owned_by: None,
                        raw: None,
                    }]
                })
                .unwrap_or_default());
        }
        let url = self.endpoint("/v1/models")?;
        let resp = self.http.get(url).headers(self.headers()?).send().await?;
        if !resp.status().is_success() {
            return Err(error_from_response(&self.config.id, resp).await);
        }
        let body: serde_json::Value = resp.json().await?;
        let models = body
            .get("data")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|m| {
                let id = m.get("id").and_then(|v| v.as_str())?.to_owned();
                Some(ModelInfo {
                    display_name: Some(id.clone()),
                    owned_by: m
                        .get("owned_by")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_owned()),
                    id,
                    context_window: None,
                    capabilities: vec![],
                    raw: Some(m),
                })
            })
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
            .await?;
        if !resp.status().is_success() {
            return Err(error_from_response(&self.config.id, resp).await);
        }
        let raw: serde_json::Value = resp.json().await?;

        parse_openai_chat_response(&self.config.id, raw)
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        let mut body = self.build_chat_body(&request)?;
        body["stream"] = serde_json::json!(true);
        self.stream_response(body).await
    }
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

fn tool_choice_to_openai(tc: &crate::types::ToolChoice) -> serde_json::Value {
    match tc {
        crate::types::ToolChoice::Auto => serde_json::json!("auto"),
        crate::types::ToolChoice::None => serde_json::json!("none"),
        crate::types::ToolChoice::Required => serde_json::json!("required"),
        crate::types::ToolChoice::Named(name) => {
            serde_json::json!({"type":"function","function":{"name": name}})
        }
    }
}

/// Cap on an error body pulled into memory.
///
/// Some servers answer a 4xx/5xx with a multi-megabyte HTML page or a full
/// stack trace. The message is for a human, so anything past this is truncated
/// rather than pulled into the error.
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Read a response body, stopping at [`MAX_ERROR_BODY_BYTES`].
///
/// Uses `Response::chunk`, which is available with or without reqwest's `stream`
/// feature, so the cap holds in every feature combination rather than only the
/// ones that happen to enable streaming.
async fn read_body_capped(mut resp: reqwest::Response) -> Vec<u8> {
    let mut out = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        out.extend_from_slice(&chunk);
        if out.len() >= MAX_ERROR_BODY_BYTES {
            out.truncate(MAX_ERROR_BODY_BYTES);
            break;
        }
    }
    out
}

/// Cut a string on a character boundary so truncation cannot panic.
fn truncate_at_char_boundary(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{} \u{2026} [truncated]", &text[..end])
}

/// Turn a non-success response into an error, reading its body under a cap.
///
/// The status is always carried and the body is always readable: a proxy's HTML
/// page, a plain-text llama.cpp error and an OpenAI-shaped JSON error all
/// produce a message a human can act on. Checking the status *first* is the
/// point — parsing the body before it turns a 502 into an opaque JSON error and
/// throws the status away.
async fn error_from_response(provider: &str, resp: reqwest::Response) -> Error {
    let status = resp.status();
    let bytes = read_body_capped(resp).await;
    let capped = bytes.len() >= MAX_ERROR_BODY_BYTES;
    let text = String::from_utf8_lossy(&bytes).trim().to_owned();

    // A truncated body is no longer valid JSON, so it falls through to the raw
    // text below, which is exactly what we want.
    if !capped && let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
        return openai_error(provider, status.as_u16(), &value);
    }
    let message = if text.is_empty() {
        "empty error body".to_owned()
    } else if capped {
        // Leave room for the marker: the read stops exactly at the cap, so
        // trimming "to the cap" would cut nothing and silently drop the marker
        // that tells the reader the message is incomplete.
        truncate_at_char_boundary(&text, MAX_ERROR_BODY_BYTES.saturating_sub(16))
    } else {
        text
    };
    Error::provider(provider, status.as_u16(), message)
}

fn openai_error(provider: &str, status: u16, raw: &serde_json::Value) -> Error {
    let msg = raw
        .get("error")
        .and_then(|e| {
            e.get("message")
                .and_then(|m| m.as_str())
                .or_else(|| e.as_str())
        })
        .unwrap_or(&raw.to_string())
        .to_owned();
    Error::provider(provider, status, msg)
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

fn parse_usage(u: Option<&serde_json::Value>) -> Usage {
    u.map(|u| Usage {
        prompt_tokens: u
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32),
        completion_tokens: u
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32),
        total_tokens: u
            .get("total_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32),
    })
    .unwrap_or_default()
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
                message.tool_calls.push(crate::types::ToolCall {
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
    use crate::types::{Reasoning, ReasoningEffort};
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
}
