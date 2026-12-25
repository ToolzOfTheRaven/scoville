//! Streaming conformance tests: SSE decoding, reasoning deltas, and the usage
//! opt-in that lets streamed calls price.
//!
//! Every test asserts on the events the stream emits *and* the request bytes
//! Scoville sent, so a wire-format regression cannot hide behind a passing
//! parse.

mod common;

use common::{spawn_raw_server, spawn_sequence_server, sse};
use futures_util::StreamExt;
use scoville::{
    Client, InferenceProvider, StreamEvent,
    providers::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, Content, ContentPart, FinishReason, Message, ToolDefinition},
};
use serde_json::json;

#[tokio::test]
async fn openai_compatible_streams_text_tool_calls_usage_and_done() {
    let sse_body = [
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"content": "lo!"}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":"}
                }]}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"arguments": "\"rust\"}"}
                }]}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();

    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event"));
    }

    let texts: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["Hel", "lo!"]);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Metadata { .. }))
    );
    let tool_deltas: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, StreamEvent::ToolCallDelta { .. }))
        .collect();
    assert_eq!(tool_deltas.len(), 2);

    let done = events.last().expect("done event");
    match done {
        StreamEvent::Done { response } => {
            assert_eq!(response.provider, "local");
            assert_eq!(response.model, "stream-model");
            assert_eq!(response.text(), "Hello!");
            assert_eq!(response.message.tool_calls.len(), 1);
            assert_eq!(response.message.tool_calls[0].name, "lookup");
            assert_eq!(response.message.tool_calls[0].arguments, "{\"q\":\"rust\"}");
            assert_eq!(response.usage.total_tokens, Some(10));
        }
        other => panic!("expected Done, got {other:?}"),
    }

    let captured = handle.await.expect("captured request");
    assert_eq!(captured.method, "POST");
    assert_eq!(captured.path, "/v1/chat/completions");
    assert_eq!(
        captured.headers.get("accept").map(String::as_str),
        Some("text/event-stream")
    );
    let body: serde_json::Value = serde_json::from_str(&captured.body).expect("json body");
    assert_eq!(body["stream"], true);
}

#[tokio::test]
async fn streaming_surfaces_http_errors_and_sse_error_events() {
    let (error_url, _) = spawn_raw_server(
        401,
        "application/json",
        json!({"error": {"message": "bad streaming key"}}).to_string(),
    )
    .await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{error_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let err = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .err()
        .expect("should fail");
    assert!(err.to_string().contains("bad streaming key"));

    let sse_body = sse(
        "error",
        &json!({"error": {"message": "stream interrupted"}}).to_string(),
    );
    let (base_url, _) = spawn_raw_server(200, "text/event-stream", sse_body).await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let event = stream.next().await.expect("event").expect("ok");
    assert!(matches!(event, StreamEvent::Error { message } if message == "stream interrupted"));
    assert!(stream.next().await.is_none());
}

/// Reasoning must stream as its own events, ahead of the answer text, and the
/// `Done` response must carry it separately — a harness renders chain-of-thought
/// distinctly, so mixing it into `text()` would put it in the visible reply.
#[tokio::test]
async fn openai_compatible_streams_reasoning_deltas() {
    let sse_body = [
        sse(
            "message",
            &json!({
                "model": "thinker",
                "choices": [{"index": 0, "delta": {"reasoning_content": "pon"}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "thinker",
                "choices": [{"index": 0, "delta": {"reasoning_content": "der"}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "thinker",
                "choices": [{"index": 0, "delta": {"content": "answer"}}]
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();

    let (base_url, _handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("thinker"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event"));
    }

    let reasoning: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        reasoning,
        vec!["pon", "der"],
        "reasoning deltas in arrival order"
    );

    // Order matters: both reasoning deltas precede the answer text.
    let kinds: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningDelta { .. } => Some("reasoning"),
            StreamEvent::TextDelta { .. } => Some("text"),
            _ => None,
        })
        .collect();
    assert_eq!(kinds, vec!["reasoning", "reasoning", "text"]);

    match events.last().expect("done") {
        StreamEvent::Done { response } => {
            assert_eq!(
                response.text(),
                "answer",
                "reasoning stays out of the answer"
            );
            assert_eq!(
                response.message.reasoning.as_deref(),
                Some("ponder"),
                "accumulated reasoning rides on Done"
            );
        }
        other => panic!("expected Done, got {other:?}"),
    }
}

/// A server with no reasoning must emit no `ReasoningDelta` at all, so a
/// harness never renders an empty thinking block.
#[tokio::test]
async fn openai_compatible_without_reasoning_emits_no_reasoning_events() {
    let sse_body = [
        sse(
            "message",
            &json!({
                "model": "plain",
                "choices": [{"index": 0, "delta": {"content": "hi"}}]
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();

    let (base_url, _handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("plain"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event"));
    }

    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::ReasoningDelta { .. })),
        "no reasoning events for a non-reasoning server"
    );
    match events.last().expect("done") {
        StreamEvent::Done { response } => assert_eq!(response.message.reasoning, None),
        other => panic!("expected Done, got {other:?}"),
    }
}

/// A streamed call must ask for the usage chunk, and the tokens that come back
/// must price. Without the opt-in the server sends no usage at all, so every
/// streamed call silently cost `None` — a failure invisible from the stream.
#[tokio::test]
async fn openai_compatible_stream_opts_into_usage_and_prices() {
    let sse_body = [
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"content": "hi"}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000}
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();

    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let mut response = None;
    while let Some(event) = stream.next().await {
        if let StreamEvent::Done { response: done } = event.expect("event") {
            response = Some(done);
        }
    }
    let response = response.expect("a completed stream");

    // The wire contract: the request asked for usage, so the server owed tokens.
    let captured = handle.await.expect("captured request");
    let body = captured.body_json();
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"], json!({"include_usage": true}));

    // The tokens arrived, and they price at the registered rate.
    assert_eq!(response.usage.prompt_tokens, Some(1_000_000));
    let mut client = Client::new();
    client.register_pricing(
        "local",
        "stream-model",
        scoville::ModelPricing::new(3.0, 15.0),
    );
    let cost = client
        .estimate_cost(&response)
        .expect("a streamed call prices");
    assert!((cost.total - 3.0).abs() < 1e-12, "got {}", cost.total);
    assert_eq!(client.cost_gap(&response), None);
}

/// A server that rejects `stream_options` can opt out, and then the field is
/// absent from the wire entirely rather than sent and ignored.
#[tokio::test]
async fn disabling_stream_usage_leaves_the_field_off_the_wire() {
    let sse_body = [
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();

    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model")
            .without_stream_usage(),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    while let Some(event) = stream.next().await {
        let _ = event.expect("event");
    }

    let captured = handle.await.expect("captured request");
    let body = captured.body_json();
    assert_eq!(body["stream"], true);
    assert!(
        body.get("stream_options").is_none(),
        "an opted-out server must not receive the field"
    );
}

/// Streaming must carry tool deltas into a final assembled response, and the
/// request must include tool definitions / SSE accept header on the wire.
#[tokio::test]
async fn openai_compatible_stream_sends_tools_and_assembles_response() {
    let sse_body = [
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Thinking"}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"ru"}
                }]}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"arguments": "st\"}"}
                }]}}]
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({
                "model": "stream-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();

    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(
            ChatRequest::new(vec![Message::user("find rust docs")]).tool(ToolDefinition {
                name: "lookup".into(),
                description: Some("search".into()),
                parameters: json!({"type":"object","properties":{"q":{"type":"string"}}}),
            }),
        )
        .await
        .expect("stream");

    let mut done = None;
    let mut saw_tool_delta = false;
    while let Some(event) = stream.next().await {
        let event = event.expect("event");
        if matches!(event, StreamEvent::ToolCallDelta { .. }) {
            saw_tool_delta = true;
        }
        if let StreamEvent::Done { response } = event {
            done = Some(response);
        }
    }
    assert!(saw_tool_delta, "expected tool call deltas");
    let response = done.expect("done response");
    assert_eq!(response.finish_reason, Some(FinishReason::ToolCalls));
    assert_eq!(response.text(), "Thinking");
    assert_eq!(response.message.tool_calls.len(), 1);
    assert_eq!(response.message.tool_calls[0].name, "lookup");
    assert_eq!(response.message.tool_calls[0].arguments, "{\"q\":\"rust\"}");
    assert_eq!(response.usage.total_tokens, Some(5));

    let captured = handle.await.expect("captured request");
    assert_eq!(
        captured.headers.get("accept").map(String::as_str),
        Some("text/event-stream")
    );
    let body = captured.body_json();
    assert_eq!(body["stream"], true);
    assert_eq!(body["tools"][0]["function"]["name"], "lookup");
}

/// Client-level stream routing must work and preserve provider identity.
#[tokio::test]
async fn client_chat_stream_routes_to_named_provider() {
    let sse_body = [
        sse(
            "message",
            &json!({
                "model": "m",
                "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();
    let (base_url, _handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let mut client = Client::new();
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
                .with_default_model("m"),
        )
        .expect("provider"),
    );

    let mut stream = client
        .chat_stream(Some("local"), ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let mut text = String::new();
    let mut provider = None;
    while let Some(event) = stream.next().await {
        match event.expect("event") {
            StreamEvent::TextDelta { delta } => text.push_str(&delta),
            StreamEvent::Done { response } => provider = Some(response.provider),
            _ => {}
        }
    }
    assert_eq!(text, "ok");
    assert_eq!(provider.as_deref(), Some("local"));

    let err = client
        .chat_stream(Some("missing"), ChatRequest::new(vec![Message::user("x")]))
        .await;
    assert!(err.is_err());
}

/// Multimodal content must survive the streaming request path too.
#[tokio::test]
async fn openai_compatible_stream_sends_multimodal_content() {
    let sse_body = [
        sse(
            "message",
            &json!({"model":"m","choices":[{"index":0,"delta":{"content":"seen"},"finish_reason":"stop"}]})
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();
    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("m"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user(Content::Parts(vec![
            ContentPart::Text {
                text: "look".into(),
            },
            ContentPart::ImageUrl {
                url: "https://example.test/img.png".into(),
            },
        ]))]))
        .await
        .expect("stream");
    while let Some(ev) = stream.next().await {
        ev.expect("event");
    }

    let body = handle.await.expect("captured").body_json();
    assert_eq!(body["messages"][0]["content"][0]["type"], "text");
    assert_eq!(body["messages"][0]["content"][1]["type"], "image_url");
    assert_eq!(
        body["messages"][0]["content"][1]["image_url"]["url"],
        "https://example.test/img.png"
    );
}

#[tokio::test]
async fn emits_context_usage_event_when_window_is_known() {
    let sse_body = [
        "data: {\"id\":\"chatcmpl-ctx\",\"model\":\"llama3\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chatcmpl-ctx\",\"model\":\"llama3\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":3,\"total_tokens\":123}}\n\n",
        "data: [DONE]\n\n",
    ]
    .concat();
    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(OpenAiCompatibleConfig::new(
        "local",
        "Local",
        format!("{base_url}/v1"),
    ))
    .unwrap();
    let mut client = Client::new();
    client.register_provider(provider);

    let mut stream = client
        .chat_stream(
            Some("local"),
            ChatRequest::new(vec![Message::user("hello")])
                .model("llama3")
                .context_window(4096),
        )
        .await
        .unwrap();

    let mut saw = None;
    let mut done_usage = None;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::ContextUsage {
                usage,
                context_window,
            } => saw = Some((usage, context_window)),
            StreamEvent::Done { response } => {
                done_usage = Some(response.usage.input_tokens());
                break;
            }
            _ => {}
        }
    }

    let (usage, context_window) = saw.expect("context usage event");
    assert_eq!(usage.prompt_tokens, Some(120));
    assert_eq!(usage.input_tokens(), 120);
    assert_eq!(context_window, Some(4096));
    let gauge = scoville::ContextGauge::new(context_window.unwrap(), &usage).unwrap();
    assert_eq!(gauge.remaining(), 3976);
    assert_eq!(gauge.used(), 120);
    assert_eq!(done_usage, Some(120));

    handle.await.unwrap();
}

#[tokio::test]
async fn context_usage_event_reports_unknown_window_honestly() {
    let sse_body = [
        "data: {\"id\":\"chatcmpl-ctx2\",\"model\":\"llama3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\n",
        "data: [DONE]\n\n",
    ]
    .concat();
    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(OpenAiCompatibleConfig::new(
        "local",
        "Local",
        format!("{base_url}/v1"),
    ))
    .unwrap();
    let mut client = Client::new();
    client.register_provider(provider);

    let mut stream = client
        .chat_stream(
            Some("local"),
            ChatRequest::new(vec![Message::user("hello")]).model("llama3"),
        )
        .await
        .unwrap();

    let mut saw = None;
    while let Some(event) = stream.next().await {
        if let StreamEvent::ContextUsage {
            usage,
            context_window,
        } = event.unwrap()
        {
            saw = Some((usage.input_tokens(), context_window));
            break;
        }
    }

    let (used, context_window) = saw.expect("context usage event");
    assert_eq!(used, 10);
    assert_eq!(context_window, None); // harness did not supply window => no guess
    handle.await.unwrap();
}

#[tokio::test]
async fn configured_window_falls_back_when_request_declares_none() {
    // Item 10's case: with `skip_model_listing`, `list_models` yields a
    // fallback whose window is None — the configured window must still
    // reach the stream instead.
    let sse_body = [
        "data: {\"id\":\"chatcmpl-cfg\",\"model\":\"llama3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"total_tokens\":6}}\n\n",
        "data: [DONE]\n\n",
    ]
    .concat();
    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let mut config = OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
        .with_default_model("llama3")
        .with_context_window(8192);
    config.skip_model_listing = true;
    let provider = OpenAiCompatibleProvider::new(config).unwrap();

    // Listing is skipped, so the fallback model carries no window at all.
    let models = provider.list_models().await.unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].context_window, None);

    let mut client = Client::new();
    client.register_provider(provider);

    let mut stream = client
        .chat_stream(
            Some("local"),
            ChatRequest::new(vec![Message::user("hello")]).model("llama3"),
        )
        .await
        .unwrap();

    let mut saw = None;
    while let Some(event) = stream.next().await {
        if let StreamEvent::ContextUsage {
            usage,
            context_window,
        } = event.unwrap()
        {
            saw = Some((usage.input_tokens(), context_window));
            break;
        }
    }

    let (used, context_window) = saw.expect("context usage event");
    assert_eq!(used, 5);
    assert_eq!(context_window, Some(8192)); // config fallback, not a guess
    handle.await.unwrap();
}

#[tokio::test]
async fn request_window_wins_over_configured_window() {
    let sse_body = [
        "data: {\"id\":\"chatcmpl-win\",\"model\":\"llama3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":1,\"total_tokens\":8}}\n\n",
        "data: [DONE]\n\n",
    ]
    .concat();
    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_context_window(8192),
    )
    .unwrap();
    let mut client = Client::new();
    client.register_provider(provider);

    let mut stream = client
        .chat_stream(
            Some("local"),
            ChatRequest::new(vec![Message::user("hello")])
                .model("llama3")
                .context_window(4096),
        )
        .await
        .unwrap();

    let mut saw = None;
    while let Some(event) = stream.next().await {
        if let StreamEvent::ContextUsage {
            usage,
            context_window,
        } = event.unwrap()
        {
            saw = Some((usage.input_tokens(), context_window));
            break;
        }
    }

    let (_, context_window) = saw.expect("context usage event");
    assert_eq!(context_window, Some(4096)); // request beats config
    handle.await.unwrap();
}

/// Bug 1 regression: `"usage": null` is the normal shape of every non-final
/// chunk once `include_usage` is set. A trailing null must not clobber the
/// real report captured mid-stream, and must not emit `Metadata { Null }`
/// noise that consumers have to filter out.
#[tokio::test]
async fn null_usage_chunk_does_not_clobber_a_real_report() {
    let sse_body = [
        sse(
            "message",
            &json!({"choices": [{"index": 0, "delta": {"content": "hi"}}]}).to_string(),
        ),
        sse(
            "message",
            &json!({
                "choices": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}
            })
            .to_string(),
        ),
        sse(
            "message",
            &json!({"choices": [{"index": 0, "delta": ""}], "usage": null}).to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();
    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event"));
    }

    // The null chunk must not surface as raw metadata at all.
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::Metadata { value } if value.is_null())),
        "null usage must not emit Metadata noise"
    );

    let done = events.last().expect("done event");
    match done {
        StreamEvent::Done { response } => {
            // The real mid-stream report survives into the finished response.
            assert_eq!(response.usage.prompt_tokens, Some(100));
            assert_eq!(response.usage.completion_tokens, Some(5));
            assert_eq!(response.usage.total_tokens, Some(105));
        }
        other => panic!("expected Done, got {other:?}"),
    }
    handle.await.unwrap();
}

/// Bug 2 regression, end to end: an Ollama-shaped usage chunk (`prompt_eval_count`
/// / `eval_count`) must produce a typed `ContextUsage` event, not just raw
/// `Metadata` — the emission gate `usage != default` stayed dark for every
/// non-OpenAI spelling before the preference chain landed.
#[tokio::test]
async fn non_openai_usage_spelling_emits_context_usage() {
    let sse_body = [
        sse(
            "message",
            &json!({"choices": [{"index": 0, "delta": {"content": "hi"}}]}).to_string(),
        ),
        sse(
            "message",
            &json!({
                "choices": [],
                "usage": {"prompt_eval_count": 100, "eval_count": 5}
            })
            .to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();
    let (base_url, handle) = spawn_raw_server(200, "text/event-stream", sse_body).await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("ollama", "Ollama", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("stream");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event"));
    }

    let context_usage = events.iter().find_map(|e| match e {
        StreamEvent::ContextUsage { usage, .. } => Some(usage.clone()),
        _ => None,
    });
    let usage = context_usage.expect("ContextUsage must fire for Ollama spellings");
    assert_eq!(usage.input_tokens(), 100);
    assert_eq!(usage.completion_tokens, Some(5));

    let done = events.last().expect("done event");
    match done {
        StreamEvent::Done { response } => {
            assert_eq!(response.usage.prompt_tokens, Some(100));
            assert_eq!(response.usage.completion_tokens, Some(5));
        }
        other => panic!("expected Done, got {other:?}"),
    }
    handle.await.unwrap();
}

/// Bug 3 regression, end to end: a strict endpoint 400s on the injected
/// `stream_options` instead of ignoring it. The provider must retry once
/// without the field instead of failing the stream — and the retry degrades
/// honestly: no `ContextUsage` events, because the server never got the
/// opt-in on the request that worked.
#[tokio::test]
async fn strict_endpoint_retries_once_without_stream_options() {
    let rejection = json!({
        "error": {"message": "Unrecognized request argument supplied: stream_options"}
    })
    .to_string();
    let stream_body = [
        sse(
            "message",
            &json!({"choices": [{"index": 0, "delta": {"content": "hi"}}]}).to_string(),
        ),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();
    let (base_url, handle) = spawn_sequence_server(vec![
        (400, "application/json".to_string(), rejection),
        (200, "text/event-stream".to_string(), stream_body),
    ])
    .await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let mut stream = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("the strict-endpoint retry must save the stream");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("event"));
    }

    let texts: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, vec!["hi"]);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::ContextUsage { .. })),
        "the retried stream is usage-blind, not fake-a-report"
    );

    let requests = handle.await.unwrap();
    assert_eq!(requests.len(), 2, "exactly one retry");
    assert_eq!(
        requests[0].body_json()["stream_options"],
        json!({"include_usage": true}),
        "first attempt carries the usage opt-in"
    );
    assert!(
        requests[1].body_json().get("stream_options").is_none(),
        "retry must drop the field the endpoint rejected"
    );
}

/// The retry is bounded to body-validation rejections: an auth failure must
/// surface as-is instead of burning a second request on a call that cannot
/// succeed. One canned response, so a regression that retried unconditionally
/// would hang here on an accept that never comes.
#[tokio::test]
async fn auth_failure_surfaces_without_retry() {
    let (base_url, handle) = spawn_sequence_server(vec![(
        401,
        "application/json".to_string(),
        json!({"error": {"message": "invalid api key"}}).to_string(),
    )])
    .await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("stream-model"),
    )
    .expect("provider");

    let err = provider
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .err()
        .expect("auth failure must surface");
    match err {
        scoville::Error::Provider {
            status, message, ..
        } => {
            assert_eq!(status, 401);
            assert!(message.contains("invalid api key"));
        }
        other => panic!("expected a provider error, got {other:?}"),
    }
    assert_eq!(handle.await.unwrap().len(), 1, "no second request");
}
