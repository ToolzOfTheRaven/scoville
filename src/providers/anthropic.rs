use crate::{
    error::{Error, Result},
    provider::{
        AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions,
        ProviderInfo,
    },
    types::{ChatRequest, ChatResponse, FinishReason, Message, ModelInfo, Role, Usage},
};
use async_trait::async_trait;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use url::Url;

/// Configuration for the Anthropic Messages API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicConfig {
    pub api_key: Option<String>,
    pub base_url: String,
    pub default_model: String,
    pub api_version: String,
    pub auth_hint: Option<String>,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_key: std::env::var("ANTHROPIC_API_KEY").ok(),
            base_url: "https://api.anthropic.com".to_owned(),
            default_model: "claude-sonnet-4-5".to_owned(),
            api_version: "2023-06-01".to_owned(),
            auth_hint: Some(
                "Set ANTHROPIC_API_KEY or pass AnthropicConfig::with_api_key(...)".to_owned(),
            ),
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
}

/// Anthropic provider (Messages API).
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    config: AnthropicConfig,
    http: reqwest::Client,
}

impl AnthropicProvider {
    pub fn new(config: AnthropicConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent("scoville/0.1")
            .build()?;
        Ok(Self { config, http })
    }

    pub fn from_env() -> Result<Self> {
        Self::new(AnthropicConfig::default())
    }

    fn endpoint(&self, path: &str) -> Result<Url> {
        let base = self.config.base_url.trim_end_matches('/');
        Ok(Url::parse(&format!("{base}{path}"))?)
    }

    fn headers(&self) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let key = self.config.api_key.as_ref().ok_or_else(|| {
            Error::Auth("missing Anthropic API key (set ANTHROPIC_API_KEY)".to_owned())
        })?;
        headers.insert(
            "x-api-key",
            HeaderValue::from_str(key)
                .map_err(|e| Error::Config(format!("invalid Anthropic API key: {e}")))?,
        );
        headers.insert(
            "anthropic-version",
            HeaderValue::from_str(&self.config.api_version)
                .map_err(|e| Error::Config(format!("invalid anthropic-version header: {e}")))?,
        );
        Ok(headers)
    }

    fn resolve_model(&self, request: &ChatRequest) -> String {
        request
            .model
            .clone()
            .unwrap_or_else(|| self.config.default_model.clone())
    }

    fn build_chat_body(&self, request: &ChatRequest) -> serde_json::Value {
        let model = self.resolve_model(request);
        let (system, messages) = split_system_messages(&request.messages);
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "max_tokens": request.max_tokens.unwrap_or(1024),
        });
        if let Some(system) = system {
            body["system"] = serde_json::json!(system);
        }
        if let Some(t) = request.temperature {
            body["temperature"] = serde_json::json!(t);
        }
        if let Some(p) = request.top_p {
            body["top_p"] = serde_json::json!(p);
        }
        if !request.stop.is_empty() {
            body["stop_sequences"] = serde_json::json!(request.stop);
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
            body["tool_choice"] = match tc {
                crate::types::ToolChoice::Auto => serde_json::json!({"type":"auto"}),
                crate::types::ToolChoice::None => serde_json::json!({"type":"none"}),
                crate::types::ToolChoice::Required => serde_json::json!({"type":"any"}),
                crate::types::ToolChoice::Named(name) => {
                    serde_json::json!({"type":"tool","name":name})
                }
            };
        }
        if let Some(obj) = body.as_object_mut() {
            for (k, v) in &request.extra {
                obj.entry(k.clone()).or_insert(v.clone());
            }
        }
        body
    }

    #[cfg(feature = "streaming")]
    async fn stream_response(
        &self,
        body: serde_json::Value,
    ) -> Result<crate::streaming::EventStream> {
        let url = self.endpoint("/v1/messages")?;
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
            return Err(anthropic_error(status.as_u16(), &raw));
        }

        let fallback_model = self.config.default_model.clone();
        let events = crate::streaming::sse_events(resp.bytes_stream());

        Ok(Box::pin(async_stream::try_stream! {
            use futures_util::StreamExt;
            use std::collections::BTreeMap;

            let mut events = Box::pin(events);
            let mut model = Some(fallback_model);
            let mut text = String::new();
            let mut tool_calls: BTreeMap<usize, crate::types::ToolCall> = BTreeMap::new();
            let mut input_tokens: Option<u32> = None;
            let mut output_tokens: Option<u32> = None;
            let mut finish_reason = None;
            let mut last_raw: Option<serde_json::Value> = None;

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
                last_raw = Some(payload.clone());

                let event_type = event
                    .event
                    .as_deref()
                    .or_else(|| payload.get("type").and_then(|v| v.as_str()))
                    .unwrap_or("");

                if event_type == "error" || payload.get("error").is_some() {
                    let message = error_message(&payload)
                        .unwrap_or("unknown Anthropic stream error")
                        .to_owned();
                    yield crate::types::StreamEvent::Error { message };
                    return;
                }

                match event_type {
                    "message_start" => {
                        if let Some(msg) = payload.get("message") {
                            if let Some(m) = msg.get("model").and_then(|v| v.as_str()) {
                                model = Some(m.to_owned());
                            }
                            if let Some(u) = msg.get("usage") {
                                input_tokens = u.get("input_tokens").and_then(|v| v.as_u64()).map(|v| v as u32);
                                output_tokens = u.get("output_tokens").and_then(|v| v.as_u64()).map(|v| v as u32);
                                yield crate::types::StreamEvent::Metadata { value: u.clone() };
                            }
                        }
                    }
                    "content_block_start" => {
                        let index = payload.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        if let Some(block) = payload.get("content_block")
                            && block.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                                let id = block.get("id").and_then(|v| v.as_str()).unwrap_or("").to_owned();
                                let name = block.get("name").and_then(|v| v.as_str()).unwrap_or("").to_owned();
                                tool_calls.insert(index, crate::types::ToolCall {
                                    id: id.clone(),
                                    name: name.clone(),
                                    arguments: String::new(),
                                });
                                yield crate::types::StreamEvent::ToolCallDelta {
                                    index,
                                    id: Some(id),
                                    name: Some(name),
                                    arguments_delta: String::new(),
                                };
                            }
                    }
                    "content_block_delta" => {
                        if let Some(delta) = payload.get("delta") {
                            match delta.get("type").and_then(|v| v.as_str()) {
                                Some("text_delta") => {
                                    if let Some(s) = delta.get("text").and_then(|v| v.as_str())
                                        && !s.is_empty() {
                                            text.push_str(s);
                                            yield crate::types::StreamEvent::TextDelta { delta: s.to_owned() };
                                        }
                                }
                                Some("input_json_delta") => {
                                    let index = payload.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                    if let Some(partial) = delta.get("partial_json").and_then(|v| v.as_str())
                                        && !partial.is_empty() {
                                            tool_calls
                                                .entry(index)
                                                .or_insert_with(|| crate::types::ToolCall {
                                                    id: String::new(),
                                                    name: String::new(),
                                                    arguments: String::new(),
                                                })
                                                .arguments
                                                .push_str(partial);
                                            yield crate::types::StreamEvent::ToolCallDelta {
                                                index,
                                                id: None,
                                                name: None,
                                                arguments_delta: partial.to_owned(),
                                            };
                                        }
                                }
                                _ => {}
                            }
                        }
                    }
                    "message_delta" => {
                        if let Some(d) = payload.get("delta")
                            && let Some(reason) = d.get("stop_reason").and_then(|v| v.as_str()) {
                                finish_reason = Some(match reason {
                                    "end_turn" | "stop_sequence" => crate::types::FinishReason::Stop,
                                    "max_tokens" => crate::types::FinishReason::Length,
                                    "tool_use" => crate::types::FinishReason::ToolCalls,
                                    _ => crate::types::FinishReason::Unknown,
                                });
                            }
                        if let Some(u) = payload.get("usage") {
                            if let Some(v) = u.get("output_tokens").and_then(|v| v.as_u64()) {
                                output_tokens = Some(v as u32);
                            }
                            yield crate::types::StreamEvent::Metadata { value: u.clone() };
                        }
                    }
                    _ => {}
                }
            }

            let usage = Usage {
                prompt_tokens: input_tokens,
                completion_tokens: output_tokens,
                total_tokens: match (input_tokens, output_tokens) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                },
            };
            let mut message = Message::assistant(text);
            message.tool_calls = tool_calls.into_values().collect();
            yield crate::types::StreamEvent::Done {
                response: ChatResponse {
                    provider: "anthropic".to_owned(),
                    model: model.unwrap_or_else(|| "unknown".to_owned()),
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
            capabilities: vec!["chat".into(), "tools".into(), "streaming".into()],
            requires_auth: true,
            auth_hint: self.config.auth_hint.clone(),
            base_url: Some(self.config.base_url.clone()),
            metadata: BTreeMap::new(),
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        // Anthropic has a models API; fall back to configured default if unavailable.
        let url = match self.endpoint("/v1/models") {
            Ok(u) => u,
            Err(_) => return Ok(vec![default_model_info(&self.config.default_model)]),
        };
        let resp = match self.http.get(url).headers(self.headers()?).send().await {
            Ok(r) => r,
            Err(_) => return Ok(vec![default_model_info(&self.config.default_model)]),
        };
        let status = resp.status();
        let body: serde_json::Value = match resp.json().await {
            Ok(b) => b,
            Err(_) => return Ok(vec![default_model_info(&self.config.default_model)]),
        };
        if !status.is_success() {
            return Ok(vec![default_model_info(&self.config.default_model)]);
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
                    display_name: m
                        .get("display_name")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_owned())
                        .or_else(|| Some(id.clone())),
                    id,
                    context_window: None,
                    capabilities: vec![],
                    owned_by: None,
                    raw: Some(m),
                })
            })
            .collect::<Vec<_>>();
        if models.is_empty() {
            Ok(vec![default_model_info(&self.config.default_model)])
        } else {
            Ok(models)
        }
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let body = self.build_chat_body(&request);
        let url = self.endpoint("/v1/messages")?;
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
            return Err(anthropic_error(status.as_u16(), &raw));
        }
        parse_anthropic_response(raw)
    }

    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, request: ChatRequest) -> Result<crate::streaming::EventStream> {
        let mut body = self.build_chat_body(&request);
        body["stream"] = serde_json::json!(true);
        self.stream_response(body).await
    }
}

#[async_trait]
impl AuthProvider for AnthropicProvider {
    async fn auth_status(&self) -> Result<AuthStatus> {
        let (state, message) = if self.config.api_key.is_some() {
            (
                AuthState::LoggedIn,
                Some("ANTHROPIC_API_KEY is configured".to_owned()),
            )
        } else {
            (
                AuthState::LoggedOut,
                Some("ANTHROPIC_API_KEY is not set".to_owned()),
            )
        };
        Ok(AuthStatus {
            provider: "anthropic".to_owned(),
            state,
            user: None,
            message,
            details: BTreeMap::new(),
        })
    }

    async fn login(&self, _options: LoginOptions) -> Result<LoginAction> {
        Ok(LoginAction::Instruction {
            message: "Set the ANTHROPIC_API_KEY environment variable, or construct AnthropicProvider with AnthropicConfig::default().with_api_key(...).".to_owned(),
        })
    }
}

fn error_message(raw: &serde_json::Value) -> Option<&str> {
    raw.get("error").and_then(|e| {
        e.get("message")
            .and_then(|m| m.as_str())
            .or_else(|| e.as_str())
    })
}

fn anthropic_error(status: u16, raw: &serde_json::Value) -> Error {
    let msg = error_message(raw)
        .map(str::to_owned)
        .unwrap_or_else(|| raw.to_string());
    Error::provider("anthropic", status, msg)
}

fn default_model_info(id: &str) -> ModelInfo {
    ModelInfo {
        id: id.to_owned(),
        display_name: Some(id.to_owned()),
        context_window: None,
        capabilities: vec![],
        owned_by: Some("anthropic".to_owned()),
        raw: None,
    }
}

fn split_system_messages(messages: &[Message]) -> (Option<String>, Vec<serde_json::Value>) {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out: Vec<serde_json::Value> = Vec::new();
    for msg in messages {
        match msg.role {
            Role::System => system_parts.push(msg.content.text()),
            Role::User => {
                out.push(serde_json::json!({"role":"user","content": msg.content.text()}))
            }
            Role::Assistant => {
                if msg.tool_calls.is_empty() {
                    out.push(serde_json::json!({"role":"assistant","content": msg.content.text()}));
                } else {
                    let mut blocks: Vec<serde_json::Value> = Vec::new();
                    let text = msg.content.text();
                    if !text.is_empty() {
                        blocks.push(serde_json::json!({"type":"text","text": text}));
                    }
                    for tc in &msg.tool_calls {
                        let input = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                            .unwrap_or_else(|_| serde_json::json!({"_raw": tc.arguments}));
                        blocks.push(serde_json::json!({"type":"tool_use","id": tc.id, "name": tc.name, "input": input}));
                    }
                    out.push(serde_json::json!({"role":"assistant","content": blocks}));
                }
            }
            Role::Tool => {
                // Anthropic expects tool results as a user message with tool_result blocks.
                out.push(serde_json::json!({
                    "role":"user",
                    "content":[{"type":"tool_result","tool_use_id": msg.tool_call_id.clone().unwrap_or_default(), "content": msg.content.text()}]
                }));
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
    let mut tool_calls = Vec::new();
    if let Some(content) = raw.get("content").and_then(|v| v.as_array()) {
        for block in content {
            match block.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(t);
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

    let finish_reason = raw
        .get("stop_reason")
        .and_then(|v| v.as_str())
        .map(|s| match s {
            "end_turn" | "stop_sequence" => FinishReason::Stop,
            "max_tokens" => FinishReason::Length,
            "tool_use" => FinishReason::ToolCalls,
            _ => FinishReason::Unknown,
        });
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
