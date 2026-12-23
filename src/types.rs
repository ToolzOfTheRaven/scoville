//! The unified data model every provider speaks.
//!
//! A harness builds a [`ChatRequest`] from these types and reads a
//! [`ChatResponse`] back, whatever backend is behind it. The point of the
//! model is the overlap between providers: roles, tool calls, reasoning and
//! usage all have a shape here that Anthropic, OpenRouter, Copilot and the
//! OpenAI-compatible servers can each map onto without losing meaning.
//!
//! Where providers genuinely differ, the difference is kept rather than
//! flattened away — `Content` can stay structured instead of collapsing to a
//! string, and `ChatResponse::raw` keeps the provider's own JSON so nothing is
//! unrecoverable.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Role of a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// Text or structured message content.
///
/// Providers that only support plain text will receive/emit `Text`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Content {
    /// The text of this content, with everything that is not text discarded.
    ///
    /// `Parts` are flattened by joining their `Text` parts with newlines; image
    /// parts and anything else are dropped, not rendered as a placeholder. This
    /// is the right call for a provider that accepts only plain text, but it is
    /// lossy: reaching for `.text()` on content carrying an image yields the
    /// prose around it and nothing of the picture.
    pub fn text(&self) -> String {
        match self {
            Content::Text(s) => s.clone(),
            Content::Parts(parts) => parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

impl From<&str> for Content {
    fn from(value: &str) -> Self {
        Content::Text(value.to_owned())
    }
}
impl From<String> for Content {
    fn from(value: String) -> Self {
        Content::Text(value)
    }
}

/// A content part (minimal multimodal/tool-friendly representation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { url: String },
    Json { value: serde_json::Value },
}

/// A structured thinking/reasoning block.
///
/// Anthropic signs thinking blocks; the signature must be echoed back on
/// subsequent requests or the API rejects the turn. Other providers may leave
/// `signature` empty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThinkingBlock {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

/// A chat message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Content,
    /// Reasoning/thinking text, kept separate from `content`.
    ///
    /// Providers that expose chain-of-thought (OpenAI-compatible
    /// `reasoning_content`, Anthropic `thinking` blocks) deliver it here, so a
    /// harness can render it distinctly — or drop it before re-sending the
    /// conversation — without parsing it back out of the visible reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Structured thinking blocks (preserves signatures for round-tripping).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thinking_blocks: Vec<ThinkingBlock>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// For [`Role::Tool`] messages: the call this result answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool calls the model requested in this turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Pass-through fields a provider may echo back on a later turn.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl Message {
    /// A message with an explicit role; everything else starts unset.
    pub fn new(role: Role, content: impl Into<Content>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning: None,
            thinking_blocks: Vec::new(),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    /// Attach structured thinking blocks and keep the flat `reasoning` view in sync.
    pub fn with_thinking_blocks(mut self, blocks: Vec<ThinkingBlock>) -> Self {
        self.reasoning = join_thinking_text(&blocks);
        self.thinking_blocks = blocks;
        self
    }
    /// A system instruction.
    pub fn system(content: impl Into<Content>) -> Self {
        Self::new(Role::System, content)
    }
    /// A message from the user.
    pub fn user(content: impl Into<Content>) -> Self {
        Self::new(Role::User, content)
    }
    /// A message from the model.
    pub fn assistant(content: impl Into<Content>) -> Self {
        Self::new(Role::Assistant, content)
    }
    /// A tool result, tagged with the [`ToolCall::id`] it answers.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<Content>) -> Self {
        let mut msg = Self::new(Role::Tool, content);
        msg.tool_call_id = Some(tool_call_id.into());
        msg
    }
}

/// Tool definition exposed to the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Name the model uses when calling this tool.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema for arguments.
    pub parameters: serde_json::Value,
}

/// Join thinking block texts into the flat `reasoning` view.
pub fn join_thinking_text(blocks: &[ThinkingBlock]) -> Option<String> {
    let text = blocks
        .iter()
        .map(|b| b.text.as_str())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("");
    if text.is_empty() { None } else { Some(text) }
}

/// A tool call requested by the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Server-assigned id, echoed back as `tool_call_id` on the result.
    pub id: String,
    /// Tool to invoke.
    pub name: String,
    /// JSON-encoded arguments (string for OpenAI-style compatibility).
    pub arguments: String,
}

/// How the model should choose tools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

/// How much chain-of-thought a reasoning model should spend.
///
/// OpenAI-compatible servers expose this as `reasoning_effort`. Providers with
/// no effort knob (Anthropic) map it onto a token budget via
/// [`Reasoning::budget_for`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    /// Minimal deliberation; cheapest and fastest.
    Low,
    /// Balanced deliberation.
    Medium,
    /// Maximum deliberation; slowest and most expensive.
    High,
}

impl ReasoningEffort {
    /// Wire spelling used by OpenAI-compatible servers.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Smallest `budget_tokens` Anthropic accepts for extended thinking.
pub const MIN_THINKING_BUDGET: u32 = 1024;

/// Thinking budget Scoville picks when a caller asks for an effort level on a
/// provider that only speaks in token budgets.
///
/// Anthropic has no effort knob, so an effort-only request would otherwise be
/// dropped on the floor. These are Scoville's defaults, not Anthropic's —
/// callers who care should set [`Reasoning::budget_tokens`] explicitly.
fn effort_budget(effort: ReasoningEffort) -> u32 {
    match effort {
        ReasoningEffort::Low => MIN_THINKING_BUDGET,
        ReasoningEffort::Medium => 4 * MIN_THINKING_BUDGET,
        ReasoningEffort::High => 16 * MIN_THINKING_BUDGET,
    }
}

/// Requested chain-of-thought behavior.
///
/// Both fields are optional because providers expose different knobs:
/// OpenAI-compatible servers take `reasoning_effort`, Anthropic takes
/// `thinking.budget_tokens`. Each provider uses the one it understands and
/// ignores the other rather than failing the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Reasoning {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
    /// Token budget for the thinking phase.
    ///
    /// Clamped up to [`MIN_THINKING_BUDGET`], and it must stay below the
    /// request's `max_tokens` or the provider rejects the whole request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
}

impl Reasoning {
    /// Reasoning at an effort level, leaving the budget to the provider.
    pub fn low() -> Self {
        Self::with_effort(ReasoningEffort::Low)
    }
    /// Reasoning at medium effort, leaving the budget to the provider.
    pub fn medium() -> Self {
        Self::with_effort(ReasoningEffort::Medium)
    }
    /// Reasoning at high effort, leaving the budget to the provider.
    pub fn high() -> Self {
        Self::with_effort(ReasoningEffort::High)
    }
    /// Reasoning at an explicit effort, leaving the budget to the provider.
    pub fn with_effort(effort: ReasoningEffort) -> Self {
        Self {
            effort: Some(effort),
            budget_tokens: None,
        }
    }
    /// An explicit thinking-token budget.
    pub fn budget(tokens: u32) -> Self {
        Self {
            effort: None,
            budget_tokens: Some(tokens),
        }
    }
    /// Whether nothing was actually requested.
    pub fn is_empty(&self) -> bool {
        self.effort.is_none() && self.budget_tokens.is_none()
    }
    /// The budget this request implies, clamped to the provider minimum.
    ///
    /// Falls back to a per-effort default when only an effort was given, so an
    /// effort-only request still asks for thinking instead of vanishing.
    pub fn budget_for(&self) -> Option<u32> {
        self.budget_tokens
            .or_else(|| self.effort.map(effort_budget))
            .map(|tokens| tokens.max(MIN_THINKING_BUDGET))
    }
}

/// Unified chat/completion request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Provider-specific model id/name. Providers may also have a default model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Conversation so far, oldest first.
    pub messages: Vec<Message>,
    /// Sampling temperature; unset means the provider default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus sampling; unset means the provider default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Cap on generated tokens, thinking tokens included where the provider counts them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Sequences that stop generation before the model finishes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    /// Tools the model may call on this turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    /// How the model should choose among [`Self::tools`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Constraint on the output shape (e.g. JSON object).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// Requested chain-of-thought behavior. `None` leaves it to the provider's
    /// default, which for most models means no thinking at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
    /// Provider-specific passthrough options.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl ChatRequest {
    /// A request with only messages set; every knob falls back to the provider default.
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            model: None,
            messages,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            tool_choice: None,
            response_format: None,
            reasoning: None,
            extra: BTreeMap::new(),
        }
    }

    /// Select a model by provider-specific id.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
    /// Set the sampling temperature.
    pub fn temperature(mut self, value: f32) -> Self {
        self.temperature = Some(value);
        self
    }
    /// Cap generated tokens.
    pub fn max_tokens(mut self, value: u32) -> Self {
        self.max_tokens = Some(value);
        self
    }
    /// Offer one more tool to the model.
    pub fn tool(mut self, tool: ToolDefinition) -> Self {
        self.tools.push(tool);
        self
    }
    /// Set a provider-specific passthrough option, replacing any previous value.
    pub fn extra(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }
    /// Ask the model to think before answering.
    pub fn reasoning(mut self, reasoning: Reasoning) -> Self {
        self.reasoning = Some(reasoning);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_text_extracts() {
        let msg = Message::assistant("hello");
        assert_eq!(msg.content.text(), "hello");
    }

    #[test]
    fn usage_serde_is_backward_compatible() {
        // Old wire shape without cache buckets still deserializes.
        let old = r#"{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}"#;
        let usage: Usage = serde_json::from_str(old).expect("parse old");
        assert_eq!(usage.cache_read_tokens, None);
        assert_eq!(usage.cache_write_tokens, None);
        // New buckets round-trip; unset ones stay off the wire.
        let full = Usage {
            prompt_tokens: Some(10),
            completion_tokens: Some(5),
            total_tokens: Some(15),
            cache_read_tokens: Some(8),
            cache_write_tokens: None,
        };
        let json = serde_json::to_string(&full).expect("json");
        assert!(json.contains("cache_read_tokens"));
        assert!(!json.contains("cache_write"));
        assert_eq!(
            serde_json::from_str::<Usage>(&json).expect("round trip"),
            full
        );
    }

    #[test]
    fn reasoning_builder_sets_the_field() {
        let req = ChatRequest::new(vec![Message::user("hi")]).reasoning(Reasoning::high());
        assert_eq!(req.reasoning, Some(Reasoning::high()));
        // Omitted from the wire when unset, so old payloads stay byte-identical.
        let plain = ChatRequest::new(vec![Message::user("hi")]);
        assert!(
            serde_json::to_string(&plain)
                .expect("json")
                .strip_prefix('{')
                .is_some()
        );
        assert!(
            !serde_json::to_string(&plain)
                .expect("json")
                .contains("reasoning")
        );
    }

    #[test]
    fn budget_for_clamps_to_the_provider_minimum() {
        // Anthropic rejects anything under 1024, so a small ask is raised
        // rather than sent and rejected server-side.
        assert_eq!(Reasoning::budget(7).budget_for(), Some(MIN_THINKING_BUDGET));
        assert_eq!(Reasoning::budget(4096).budget_for(), Some(4096));
    }

    #[test]
    fn effort_only_request_still_implies_a_budget() {
        // The bug this prevents: an effort-only request on Anthropic used to
        // ask for nothing, because Anthropic has no effort knob.
        assert_eq!(Reasoning::low().budget_for(), Some(MIN_THINKING_BUDGET));
        let low = Reasoning::low().budget_for().expect("budget");
        let medium = Reasoning::medium().budget_for().expect("budget");
        let high = Reasoning::high().budget_for().expect("budget");
        assert!(
            medium > low && high > medium,
            "effort must scale the budget"
        );
        assert!(Reasoning::default().is_empty());
        assert_eq!(Reasoning::default().budget_for(), None);
    }

    #[test]
    fn chat_response_reasoning_is_none_when_absent() {
        let mut response = ChatResponse {
            provider: "p".to_owned(),
            model: "m".to_owned(),
            message: Message::assistant("hi"),
            finish_reason: None,
            usage: Usage::default(),
            raw: None,
        };
        assert_eq!(response.reasoning(), None);
        response.message.reasoning = Some("ponder".to_owned());
        assert_eq!(response.reasoning(), Some("ponder"));
    }

    #[test]
    fn chat_request_builders() {
        let req = ChatRequest::new(vec![Message::user("hi")])
            .model("gpt-test")
            .temperature(0.2)
            .max_tokens(128)
            .extra("foo", serde_json::json!(true));
        assert_eq!(req.model.as_deref(), Some("gpt-test"));
        assert_eq!(req.max_tokens, Some(128));
        assert_eq!(req.extra.get("foo"), Some(&serde_json::json!(true)));
    }

    #[test]
    fn input_tokens_adds_the_cache_buckets_back() {
        // The buckets are kept separate by convention, so the window occupancy is
        // their sum — a gauge built from `prompt_tokens` alone would understate a
        // mostly-cached prompt by most of its size.
        let usage = Usage {
            prompt_tokens: Some(200),
            completion_tokens: Some(50),
            total_tokens: Some(250),
            cache_read_tokens: Some(800),
            cache_write_tokens: Some(1_000),
        };
        assert_eq!(usage.input_tokens(), 2_000);
        assert_eq!(Usage::default().input_tokens(), 0);
    }

    #[test]
    fn gauge_reports_what_is_left_of_the_window() {
        let usage = Usage {
            prompt_tokens: Some(250),
            cache_read_tokens: Some(750),
            ..Usage::default()
        };
        let gauge = ContextGauge::new(1_000, &usage).expect("gauge");
        assert_eq!(gauge.window(), 1_000);
        assert_eq!(gauge.used(), 1_000);
        assert_eq!(gauge.remaining(), 0);
        assert!((gauge.fraction() - 1.0).abs() < 1e-12);
        assert!(!gauge.fits(1));

        let half = ContextGauge::new(
            1_000,
            &Usage {
                prompt_tokens: Some(500),
                ..Usage::default()
            },
        )
        .expect("gauge");
        assert_eq!(half.remaining(), 500);
        assert!(half.fits(500));
        assert!(!half.fits(501));
        assert_eq!(half.room_for(200), 300);
    }

    #[test]
    fn gauge_degrades_instead_of_panicking() {
        let usage = Usage {
            prompt_tokens: Some(10),
            ..Usage::default()
        };
        // A zero window has no fraction, and a silent report has nothing to
        // measure: both are `None`, never a divide-by-zero or a fake 0%.
        assert_eq!(ContextGauge::new(0, &usage), None);
        assert_eq!(ContextGauge::new(1_000, &Usage::default()), None);

        // Overshooting the published window clamps rather than reading 140%.
        let over = ContextGauge::new(
            100,
            &Usage {
                prompt_tokens: Some(500),
                ..Usage::default()
            },
        )
        .expect("gauge");
        assert_eq!(over.remaining(), 0);
        assert!((over.fraction() - 1.0).abs() < 1e-12);
        assert_eq!(over.room_for(50), 0);
    }

    /// A listing keeps what the provider said and takes the catalog only where
    /// it was blank — the rule is per field, not per model.
    #[test]
    fn filling_limits_never_overrides_what_the_provider_reported() {
        let limits = ModelLimits {
            context_window: Some(200_000),
            max_output_tokens: Some(64_000),
        };

        let mut blank = ModelInfo {
            id: "m".into(),
            ..model_info_defaults()
        };
        blank.fill_limits_from(&limits);
        assert_eq!(blank.context_window, Some(200_000));
        assert_eq!(blank.max_output_tokens, Some(64_000));

        // A window the backend published survives a catalog that disagrees.
        let mut reported = ModelInfo {
            context_window: Some(123_456),
            ..model_info_defaults()
        };
        reported.fill_limits_from(&limits);
        assert_eq!(reported.context_window, Some(123_456));
        // The ceiling was still blank, so it is still filled.
        assert_eq!(reported.max_output_tokens, Some(64_000));

        // An empty catalog entry changes nothing at all.
        let mut untouched = ModelInfo {
            id: "m".into(),
            ..model_info_defaults()
        };
        let before = untouched.clone();
        untouched.fill_limits_from(&ModelLimits::default());
        assert_eq!(untouched, before);
    }

    /// A snapshot written before `max_output_tokens` existed still loads.
    #[test]
    fn an_older_model_info_without_the_ceiling_still_deserializes() {
        let legacy = r#"{"id":"claude-fable-5","context_window":1000000}"#;
        let info: ModelInfo = serde_json::from_str(legacy).expect("legacy snapshot");
        assert_eq!(info.context_window, Some(1_000_000));
        assert_eq!(info.max_output_tokens, None);

        // And the absent ceiling is not written back out as `null`.
        let json = serde_json::to_string(&info).expect("serialize");
        assert!(!json.contains("max_output_tokens"), "{json}");
    }

    fn model_info_defaults() -> ModelInfo {
        ModelInfo {
            id: String::new(),
            display_name: None,
            context_window: None,
            max_output_tokens: None,
            capabilities: Vec::new(),
            owned_by: None,
            raw: None,
        }
    }
}

/// Requested response format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: serde_json::Value,
        strict: bool,
    },
}

/// Why generation stopped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Error,
    Unknown,
}

/// Token usage.
///
/// Bucket semantics follow the "non-cached input" convention: `prompt_tokens`
/// counts fresh input tokens, and cache hits/writes are reported separately in
/// [`Self::cache_read_tokens`] / [`Self::cache_write_tokens`]. Providers whose
/// wire format bundles cached tokens into `prompt_tokens` (OpenAI-compatible
/// `prompt_tokens_details.cached_tokens`) split them at parse time, so the
/// buckets never double-count.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u32>,
    /// Input tokens served from the provider's prompt cache (cheaper rate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u32>,
    /// Input tokens written into the provider's prompt cache (usually dearer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,
}

impl Usage {
    /// Input tokens the provider read to answer this call, cache hits included.
    ///
    /// This is the number that occupies the context window, not
    /// [`Self::prompt_tokens`] alone: the buckets above are kept separate by
    /// convention, so the cached portion has to be added back to see what the
    /// model actually took in. Saturating, because a provider reporting
    /// overlapping buckets must not wrap around into a tiny number.
    pub fn input_tokens(&self) -> u32 {
        self.prompt_tokens
            .unwrap_or(0)
            .saturating_add(self.cache_read_tokens.unwrap_or(0))
            .saturating_add(self.cache_write_tokens.unwrap_or(0))
    }
}

/// Context limits a model publishes: how much it can take in, and how much it
/// may answer with.
///
/// Both optional. A source that lists a window without an output ceiling — or
/// the reverse — keeps the gap rather than inventing a number, and
/// [`Self::is_empty`] says when there is nothing here to report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelLimits {
    /// Tokens the model accepts in one request, prompt included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    /// Tokens the model may generate in one response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
}

impl ModelLimits {
    /// Whether the source published neither limit.
    pub const fn is_empty(&self) -> bool {
        self.context_window.is_none() && self.max_output_tokens.is_none()
    }
}

/// How much of a model's context window one call occupies.
///
/// Built from a [`Usage`] report and the window the catalog (or the harness)
/// knows for that model. It answers the question a harness asks between turns —
/// "how full is this conversation" — without re-deriving the arithmetic.
///
/// `used` is [`Usage::input_tokens`]: the whole prompt the provider read, cache
/// hits included. The reply is *not* counted, because it has not been sent yet;
/// [`Self::room_for`] is how a caller reserves space for the answer it wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextGauge {
    window: u32,
    used: u32,
}

impl ContextGauge {
    /// A gauge for `window` tokens of which `usage` occupies `used`.
    ///
    /// `None` when the window is zero — a window of nothing has no fraction to
    /// report, and dividing by it would panic rather than degrade — or when the
    /// report carries no input tokens, which means the provider stayed quiet
    /// rather than that the call was empty. A gauge reading 0% after a silent
    /// response would be a number nobody measured.
    pub fn new(window: u32, usage: &Usage) -> Option<Self> {
        ((window > 0) && usage.input_tokens() > 0).then_some(Self {
            window,
            used: usage.input_tokens(),
        })
    }

    /// Tokens the model accepts in one request.
    pub fn window(&self) -> u32 {
        self.window
    }

    /// Input tokens this call occupied.
    pub fn used(&self) -> u32 {
        self.used
    }

    /// Tokens still free, saturating at zero once a call overshoots its window.
    pub fn remaining(&self) -> u32 {
        self.window.saturating_sub(self.used)
    }

    /// Share of the window in use, `0.0`..=`1.0`.
    ///
    /// Clamped: a provider that counts more than the published window is an
    /// over-limit call, and a gauge reading 140% would be a bug in the gauge.
    pub fn fraction(&self) -> f64 {
        (self.used as f64 / self.window as f64).min(1.0)
    }

    /// Whether `tokens` more input still fits alongside what this call used.
    pub fn fits(&self, tokens: u32) -> bool {
        self.remaining() >= tokens
    }

    /// How many tokens of reply fit in what is left, after `reserve` is held
    /// back for overhead such as tool schemas.
    pub fn room_for(&self, reserve: u32) -> u32 {
        self.remaining().saturating_sub(reserve)
    }
}

/// Unified non-streaming response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    pub provider: String,
    pub model: String,
    pub message: Message,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
    #[serde(default)]
    pub usage: Usage,
    /// Raw provider payload for debugging / provider-specific fields.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

/// Key under which non-breaking request adjustments are recorded in
/// [`ChatResponse::raw`].
pub const RESPONSE_WARNINGS_KEY: &str = "_scoville_warnings";

impl ChatResponse {
    /// The reply's prose.
    ///
    /// Lossy, following [`Content::text`]: a reply that carried images yields
    /// the text around them and nothing of the pictures.
    pub fn text(&self) -> String {
        self.message.content.text()
    }

    /// Attach non-breaking diagnostics about how the request was adapted for
    /// this provider (e.g. a thinking budget clamped to `max_tokens`).
    ///
    /// Stored in `raw` so adding notes never breaks downstream struct literals
    /// or serialized shapes.
    pub fn with_warnings(mut self, warnings: Vec<String>) -> Self {
        if warnings.is_empty() {
            return self;
        }
        let raw = self.raw.get_or_insert_with(|| serde_json::json!({}));
        if let Some(obj) = raw.as_object_mut() {
            let existing = obj
                .entry(RESPONSE_WARNINGS_KEY.to_owned())
                .or_insert_with(|| serde_json::json!([]));
            if let Some(list) = existing.as_array_mut() {
                for warning in warnings {
                    list.push(serde_json::json!(warning));
                }
            }
        }
        self
    }

    /// Non-breaking request adjustments reported by the provider, if any.
    pub fn warnings(&self) -> Vec<String> {
        self.raw
            .as_ref()
            .and_then(|raw| raw.get(RESPONSE_WARNINGS_KEY))
            .and_then(|v| v.as_array())
            .map(|list| {
                list.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Chain-of-thought text, if the provider exposed any.
    ///
    /// `None` — never an empty string — when the model did not think, so a
    /// harness can tell "no reasoning" apart from "empty reasoning".
    pub fn reasoning(&self) -> Option<&str> {
        self.message.reasoning.as_deref()
    }
}

/// Reattribute a response from a delegating provider so the harness sees the
/// wrapper's id rather than the inner provider's.
#[cfg(feature = "native-providers")]
pub(crate) fn rebrand_response(response: &mut ChatResponse, id: &str) {
    response.provider = id.to_owned();
}

/// Reattribute a delegated stream event in place; only the terminal `Done`
/// event carries a response to rebrand.
#[cfg(feature = "streaming")]
pub(crate) fn rebrand_event(event: &mut StreamEvent, id: &str) {
    if let StreamEvent::Done { response } = event {
        response.provider = id.to_owned();
    }
}

/// A streaming event.
///
/// `Done` carries `ChatResponse` by value as part of the public API; boxing it
/// would break every downstream match arm, so the size difference is intentional.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Incremental text.
    TextDelta { delta: String },
    /// Incremental reasoning/thinking text, emitted ahead of the `TextDelta`s
    /// it belongs to.
    ///
    /// Its own variant so a harness can render chain-of-thought separately
    /// from the answer. Providers that do not expose reasoning never emit it.
    ReasoningDelta { delta: String },
    /// Incremental tool call data.
    ToolCallDelta {
        index: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        arguments_delta: String,
    },
    /// Provider reported usage/metadata during stream.
    Metadata { value: serde_json::Value },
    /// Final response.
    Done { response: ChatResponse },
    /// Error emitted by the provider/stream adapter.
    Error { message: String },
}

/// Model information surfaced to harnesses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    /// Tokens the model may generate in one response, when the source publishes one.
    ///
    /// `default` matters here as much as on the other optional fields: a snapshot
    /// written before this field existed still has to deserialize.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<ModelCapability>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    /// Provider-specific raw metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

impl ModelInfo {
    /// Construct from an entry in a `/models`-style `data` array.
    ///
    /// Entries without an `id` are skipped. `display_name` prefers the
    /// entry's own field and falls back to the id, matching what every list
    /// path shows; the original object is preserved in `raw` so
    /// provider-specific metadata is never silently dropped.
    #[cfg(feature = "native-providers")]
    pub(crate) fn from_list_entry(entry: serde_json::Value) -> Option<Self> {
        let id = entry.get("id").and_then(|v| v.as_str())?.to_owned();
        let display_name = entry
            .get("display_name")
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .or_else(|| Some(id.clone()));
        let owned_by = entry
            .get("owned_by")
            .and_then(|v| v.as_str())
            .map(str::to_owned);
        Some(Self {
            id,
            display_name,
            context_window: None,
            max_output_tokens: None,
            capabilities: Vec::new(),
            owned_by,
            raw: Some(entry),
        })
    }

    /// Listing for a configured default when no model list is available.
    /// `owned_by` names the provider when known; `display_name` mirrors the
    /// id, the convention every list path uses.
    #[cfg(feature = "native-providers")]
    pub(crate) fn fallback(id: &str, owned_by: Option<&str>) -> Self {
        Self {
            id: id.to_owned(),
            display_name: Some(id.to_owned()),
            context_window: None,
            max_output_tokens: None,
            capabilities: Vec::new(),
            owned_by: owned_by.map(str::to_owned),
            raw: None,
        }
    }

    /// Fill in limits the listing left blank from a catalog entry.
    ///
    /// The provider's own value always wins: this only fills gaps, so a backend
    /// that reports a window is never overridden by a catalog that disagrees.
    /// Both fields go through the same rule, which is the point of keeping it
    /// here rather than in whichever caller happened to fill one of them.
    pub(crate) fn fill_limits_from(&mut self, limits: &ModelLimits) {
        fill_gap(&mut self.context_window, limits.context_window);
        fill_gap(&mut self.max_output_tokens, limits.max_output_tokens);
    }
}

/// Take `from` when `slot` is still empty, and leave `slot` alone otherwise.
fn fill_gap(slot: &mut Option<u32>, from: Option<u32>) {
    if slot.is_none() {
        *slot = from;
    }
}

/// Capabilities a model/provider may support.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCapability {
    Chat,
    Streaming,
    Tools,
    Vision,
    JsonSchema,
    Embeddings,
    Local,
}
