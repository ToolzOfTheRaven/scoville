use crate::{
    error::{Error, Result},
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    types::{ChatRequest, ChatResponse, FinishReason, Message, ModelInfo, Role, Usage},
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
        let http = reqwest::Client::builder()
            .user_agent("scoville/0.1")
            .build()?;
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
        let status = resp.status();
        if !status.is_success() {
            let raw: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
            return Err(openai_error(&self.config.id, status.as_u16(), &raw));
        }

        let provider = self.config.id.clone();
        let fallback_model = self.config.default_model.clone();
        let events = crate::streaming::sse_events(resp.bytes_stream());

        Ok(Box::pin(async_stream::try_stream! {
            use futures_util::StreamExt;
            let mut events = Box::pin(events);
            let mut text = String::new();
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
        let status = resp.status();
        let body: serde_json::Value = resp.json().await?;
        if !status.is_success() {
            return Err(Error::provider(
                &self.config.id,
                status.as_u16(),
                body.to_string(),
            ));
        }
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
        let status = resp.status();
        let raw: serde_json::Value = resp.json().await?;
        if !status.is_success() {
            return Err(openai_error(&self.config.id, status.as_u16(), &raw));
        }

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
        "content": msg.content.text(),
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
