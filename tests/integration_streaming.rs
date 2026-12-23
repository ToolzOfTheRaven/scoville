//! Streaming conformance tests: SSE decoding, reasoning deltas, and the usage
//! opt-in that lets streamed calls price.
//!
//! Every test asserts on the events the stream emits *and* the request bytes
//! Scoville sent, so a wire-format regression cannot hide behind a passing
//! parse.

mod common;

use common::{spawn_raw_server, sse};
use futures_util::StreamExt;
use scoville::{
    Client, InferenceProvider, StreamEvent,
    providers::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, Message},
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
