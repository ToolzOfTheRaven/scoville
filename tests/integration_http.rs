mod common;

use common::{spawn_json_server, spawn_raw_server, spawn_sequence_server};
use scoville::{
    AuthProvider, AuthState, Client, InferenceProvider, LoginOptions, RESPONSE_WARNINGS_KEY,
    providers::{
        OpenAiCompatibleConfig, OpenAiCompatibleProvider, OpenRouterConfig, OpenRouterProvider,
    },
    types::{ChatRequest, Message, Reasoning, ThinkingBlock, ToolCall, ToolChoice, ToolDefinition},
};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[tokio::test]
async fn openai_compatible_chat_maps_request_and_response() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({
            "model": "llama-test",
            "choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello from local model"}
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}
        }),
    )
    .await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("llama-test"),
    )
    .expect("provider should build");

    let response = provider
        .chat(
            ChatRequest::new(vec![Message::system("be brief"), Message::user("hi")])
                .temperature(0.2)
                .max_tokens(32),
        )
        .await
        .expect("chat should succeed");

    assert_eq!(response.provider, "local");
    assert_eq!(response.model, "llama-test");
    assert_eq!(response.text(), "hello from local model");
    assert_eq!(response.usage.total_tokens, Some(8));

    let captured = handle.await.expect("captured request");
    assert_eq!(captured.method, "POST");
    assert_eq!(captured.path, "/v1/chat/completions");

    let body: serde_json::Value = serde_json::from_str(&captured.body).expect("json body");
    assert_eq!(body["model"], "llama-test");
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][1]["content"], "hi");
    let temperature = body["temperature"].as_f64().expect("temperature");
    assert!((temperature - 0.2).abs() < 1e-6);
    assert_eq!(body["max_tokens"], 32);
}

#[tokio::test]
async fn openai_compatible_lists_models_and_surfaces_provider_errors() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({"data": [{"id": "model-a", "owned_by": "local"}, {"id": "model-b"}]}),
    )
    .await;
    let provider = OpenAiCompatibleProvider::new(OpenAiCompatibleConfig::new(
        "local",
        "Local",
        format!("{base_url}/v1"),
    ))
    .expect("provider");

    let models = provider.list_models().await.expect("models");
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "model-a");
    assert_eq!(models[0].owned_by.as_deref(), Some("local"));

    let captured = handle.await.expect("captured request");
    assert_eq!(captured.method, "GET");
    assert_eq!(captured.path, "/v1/models");

    let (error_url, _) = spawn_json_server(401, json!({"error": {"message": "bad key"}})).await;
    let failing = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{error_url}/v1"))
            .with_default_model("llama-test"),
    )
    .expect("provider");

    let err = failing
        .chat(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect_err("should fail");
    let msg = err.to_string();
    assert!(msg.contains("local"));
    assert!(msg.contains("bad key"));
}

#[tokio::test]
async fn anthropic_provider_maps_headers_messages_and_tool_calls() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({
            "model": "claude-test",
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 11, "output_tokens": 7},
            "content": [
                {"type": "text", "text": "I will call a tool."},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "rust"}}
            ]
        }),
    )
    .await;

    let provider = common::anthropic_provider(&base_url, "claude-test");

    let tool = ToolDefinition {
        name: "lookup".to_string(),
        description: Some("Lookup information".to_string()),
        parameters: json!({"type":"object","properties":{"q":{"type":"string"}}}),
    };
    let mut request = ChatRequest::new(vec![
        Message::system("system rules"),
        Message::user("find rust"),
    ])
    .tool(tool)
    .max_tokens(99);
    request.tool_choice = Some(ToolChoice::Required);

    let response = provider.chat(request).await.expect("chat response");

    assert_eq!(response.provider, "anthropic");
    assert_eq!(response.text(), "I will call a tool.");
    assert_eq!(response.message.tool_calls.len(), 1);
    assert_eq!(response.message.tool_calls[0].name, "lookup");
    assert_eq!(response.usage.total_tokens, Some(18));

    let captured = handle.await.expect("captured request");
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(
        captured.headers.get("x-api-key").map(String::as_str),
        Some("test-key")
    );
    assert_eq!(
        captured
            .headers
            .get("anthropic-version")
            .map(String::as_str),
        Some("2023-06-01")
    );

    let body: serde_json::Value = serde_json::from_str(&captured.body).expect("json body");
    assert_eq!(body["system"], "system rules");
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"], "find rust");
    assert_eq!(body["tool_choice"]["type"], "any");
    assert_eq!(body["tools"][0]["name"], "lookup");
}

#[tokio::test]
async fn openrouter_provider_sends_attribution_and_auth() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({
            "model": "openai/gpt-test",
            "choices": [{"finish_reason": "stop", "message": {"role":"assistant","content":"ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }),
    )
    .await;

    let provider = OpenRouterProvider::new(
        OpenRouterConfig::default()
            .with_api_key("or-key")
            .with_base_url(format!("{base_url}/v1"))
            .with_http_referer("https://example.test")
            .with_x_title("Scoville Tests")
            .with_default_model("openai/gpt-test"),
    )
    .expect("provider");

    let status = provider.auth_status().await.expect("status");
    assert_eq!(status.state, AuthState::LoggedIn);

    let response = provider
        .chat(ChatRequest::new(vec![Message::user("ping")]))
        .await
        .expect("response");
    assert_eq!(response.provider, "openrouter");
    assert_eq!(response.text(), "ok");

    let captured = handle.await.expect("captured request");
    assert_eq!(captured.path, "/v1/chat/completions");
    assert_eq!(
        captured.headers.get("authorization").map(String::as_str),
        Some("Bearer or-key")
    );
    assert_eq!(
        captured.headers.get("http-referer").map(String::as_str),
        Some("https://example.test")
    );
    assert_eq!(
        captured.headers.get("x-title").map(String::as_str),
        Some("Scoville Tests")
    );
}

#[tokio::test]
async fn client_routes_requests_and_builds_harness_snapshot() {
    let (base_url, _handle) = spawn_json_server(
        200,
        json!({
            "model": "local-model",
            "choices": [{"finish_reason": "stop", "message": {"role":"assistant","content":"routed"}}],
            "usage": {"total_tokens": 3}
        }),
    )
    .await;

    let mut client = Client::new();
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::llamacpp(format!("{base_url}/v1"))
                .with_default_model("local-model"),
        )
        .expect("provider"),
    );

    let response = client
        .chat(
            Some("llamacpp"),
            ChatRequest::new(vec![Message::user("hello")]),
        )
        .await
        .expect("chat");
    assert_eq!(response.text(), "routed");

    let snapshot = client.harness_snapshot().await;
    assert_eq!(snapshot.default_provider.as_deref(), Some("llamacpp"));
    assert!(snapshot.providers.iter().any(|p| p.id == "llamacpp"));

    let missing = client
        .chat(Some("missing"), ChatRequest::new(vec![Message::user("x")]))
        .await;
    assert!(missing.is_err());
}

#[tokio::test]
async fn openai_compatible_auth_reports_hint() {
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", "http://localhost:8080/v1")
            .with_auth_hint("No auth required"),
    )
    .expect("provider");

    let status = provider.auth_status().await.expect("status");
    assert_eq!(status.state, AuthState::Unknown);

    let action = provider
        .login(LoginOptions::default())
        .await
        .expect("login");
    let json = serde_json::to_string(&action).expect("json");
    assert!(json.contains("No auth required"));
}

/// A 500 whose body is not JSON must still name its status.
///
/// `list_models` used to parse the body as JSON *before* checking the status, so
/// a proxy's HTML page or a plain-text llama.cpp error surfaced as an opaque
/// parse error and the status code was thrown away — the exact case where the
/// status *is* the diagnosis.
#[tokio::test]
async fn a_non_json_error_body_keeps_its_status() {
    let html = "<html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>";
    let (base_url, _handle) = spawn_raw_server(502, "text/html", html.to_string()).await;
    let provider = OpenAiCompatibleProvider::new(OpenAiCompatibleConfig::new(
        "local",
        "Local",
        format!("{base_url}/v1"),
    ))
    .expect("provider");

    let error = provider.list_models().await.expect_err("a 502 is an error");
    let text = error.to_string();
    assert!(text.contains("502"), "the status is named: {text}");
    assert!(text.contains("nginx"), "the body is kept: {text}");
}

/// An error body is read under a cap, not pulled into memory whole.
///
/// Some servers answer a 5xx with a multi-megabyte HTML page or a full stack
/// trace; the message is for a human, so the rest is dropped.
#[tokio::test]
async fn an_oversized_error_body_is_capped() {
    let (base_url, _handle) = spawn_raw_server(500, "text/plain", "x".repeat(512 * 1024)).await;
    let provider = OpenAiCompatibleProvider::new(OpenAiCompatibleConfig::new(
        "local",
        "Local",
        format!("{base_url}/v1"),
    ))
    .expect("provider");

    let error = provider.list_models().await.expect_err("a 500 is an error");
    let text = error.to_string();
    assert!(text.contains("500"), "the status is named: {text}");
    assert!(
        text.contains("[truncated]"),
        "a capped body is marked: {} chars",
        text.chars().count()
    );
    assert!(
        text.len() < 80 * 1024,
        "the message stays near the cap, got {} chars",
        text.len()
    );
}

/// A server that answers every request with a redirect back to itself, and
/// counts how many it served.
///
/// The loop never ends on its own: only a client-side budget stops it. Counting
/// the hops is the point — a client that ignored the configured cap would keep
/// going to reqwest's default instead, and the two look identical from the
/// error alone.
async fn spawn_redirect_loop() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let base = format!("http://{addr}");
    let seen = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&seen);
    let redirect_to = base.clone();

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 1024];
            let _ = socket.read(&mut buf).await;
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: {redirect_to}/v1/models\r\nContent-Length: 0\r\n\r\n"
            );
            if socket.write_all(response.as_bytes()).await.is_err() {
                break;
            }
        }
    });

    (base, seen)
}

/// The cap the caller configures is the cap that is enforced.
///
/// reqwest's default of 10 is an arbitrary number from another crate, and a
/// harness bounding its own transports cannot reach it. If the setting were
/// ignored the loop would run to eleven hops; four proves the caller's number
/// is the one in force.
#[tokio::test]
async fn a_configured_redirect_cap_is_the_one_enforced() {
    let (base, seen) = spawn_redirect_loop().await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base}/v1")).with_max_redirects(3),
    )
    .expect("provider");

    let error = provider
        .list_models()
        .await
        .expect_err("the loop must not finish");
    let text = error.to_string();
    assert!(
        text.contains("redirect"),
        "the failure names the cause: {text}"
    );

    // One request plus three redirects.
    let hops = seen.load(Ordering::SeqCst);
    assert_eq!(hops, 4, "the cap stopped the loop after three redirects");
}

/// The cap is optional, and unset means "leave the transport alone".
///
/// Serializing `None` away keeps existing configs byte-identical, so adding the
/// field is not a wire-format change for anyone who does not set it.
#[test]
fn max_redirects_is_omitted_unless_it_is_set() {
    let plain = OpenAiCompatibleConfig::new("local", "Local", "http://x/v1");
    let json = serde_json::to_string(&plain).expect("serialize");
    assert!(
        !json.contains("max_redirects"),
        "unset is not on the wire: {json}"
    );

    let capped = plain.clone().with_max_redirects(5);
    let json = serde_json::to_string(&capped).expect("serialize");
    assert!(
        json.contains("\"max_redirects\":5"),
        "set is on the wire: {json}"
    );

    // A config that predates the field still deserializes.
    let back: OpenAiCompatibleConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back.max_redirects, Some(5));
}

/// B1: extended thinking and temperature are mutually exclusive on Anthropic.
/// The outgoing body must drop temperature, and the response must carry a
/// warning so the harness knows the knob was ignored.
#[tokio::test]
async fn anthropic_thinking_suppresses_temperature_and_warns() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({"model": "claude-test", "content": [{"type": "text", "text": "ok"}]}),
    )
    .await;

    let provider = common::anthropic_provider(&base_url, "claude-test");

    let request = ChatRequest::new(vec![Message::user("think hard")])
        .temperature(0.7)
        .reasoning(Reasoning::budget(2048));

    let response = provider.chat(request).await.expect("chat");

    let captured = handle.await.expect("captured request");
    let body = captured.body_json();
    assert!(
        body.get("temperature").is_none(),
        "temperature must not ride along with thinking: {body}"
    );
    assert_eq!(body["thinking"]["type"], "enabled");
    assert_eq!(body["thinking"]["budget_tokens"], 2048);
    // max_tokens was unset, so Scoville raises it above the budget.
    assert!(body["max_tokens"].as_u64().expect("max_tokens") > 2048);

    let warnings = response.warnings();
    assert!(
        warnings.iter().any(|w| w.contains("temperature omitted")),
        "expected temperature warning, got {warnings:?}"
    );
    assert!(
        response
            .raw
            .as_ref()
            .and_then(|raw| raw.get(RESPONSE_WARNINGS_KEY))
            .is_some(),
        "warnings must survive in raw under {RESPONSE_WARNINGS_KEY}"
    );
}

/// B2: parallel tool results must land in ONE user message, and a system
/// message interleaved between them is hoisted instead of splitting the run.
#[tokio::test]
async fn anthropic_coalesces_parallel_tool_results_on_the_wire() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({"model": "claude-test", "content": [{"type": "text", "text": "ok"}]}),
    )
    .await;

    let provider = common::anthropic_provider(&base_url, "claude-test");

    let mut assistant = Message::assistant("calling both");
    assistant.tool_calls = vec![
        ToolCall {
            id: "tu_1".to_owned(),
            name: "lookup".to_owned(),
            arguments: r#"{"q":"a"}"#.to_owned(),
        },
        ToolCall {
            id: "tu_2".to_owned(),
            name: "lookup".to_owned(),
            arguments: r#"{"q":"b"}"#.to_owned(),
        },
    ];

    let request = ChatRequest::new(vec![
        Message::system("rules"),
        Message::user("do both"),
        assistant,
        Message::tool("tu_1", "result a"),
        Message::system("mid-run note"),
        Message::tool("tu_2", "result b"),
        Message::user("thanks"),
    ]);

    let response = provider.chat(request).await.expect("chat");
    assert_eq!(response.text(), "ok");

    let body = handle.await.expect("captured request").body_json();
    assert_eq!(body["system"], "rules\n\nmid-run note");

    let messages = body["messages"].as_array().expect("messages array");
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0]["role"], "user");

    // The assistant turn carries both tool_use blocks.
    let blocks = messages[1]["content"].as_array().expect("assistant blocks");
    let tool_uses: Vec<_> = blocks.iter().filter(|b| b["type"] == "tool_use").collect();
    assert_eq!(tool_uses.len(), 2);
    assert_eq!(tool_uses[0]["id"], "tu_1");
    assert_eq!(tool_uses[1]["id"], "tu_2");

    // ONE user message carries both tool_results, in order.
    let results = messages[2]["content"]
        .as_array()
        .expect("tool results array");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["type"], "tool_result");
    assert_eq!(results[0]["tool_use_id"], "tu_1");
    assert_eq!(results[1]["tool_use_id"], "tu_2");

    assert_eq!(messages[3]["role"], "user");
    assert_eq!(messages[3]["content"], "thanks");
}

/// B3: a signed thinking block must be replayed on the wire with its
/// signature, or Anthropic rejects the follow-up turn.
#[tokio::test]
async fn anthropic_replays_signed_thinking_blocks() {
    let (base_url, handle) = spawn_sequence_server(vec![
        (
            200,
            "application/json".to_owned(),
            json!({
                "model": "claude-test",
                "content": [
                    {"type": "thinking", "thinking": "pondering", "signature": "sig-1"},
                    {"type": "text", "text": "ok"}
                ]
            })
            .to_string(),
        ),
        (
            200,
            "application/json".to_owned(),
            json!({
                "model": "claude-test",
                "content": [{"type": "text", "text": "again"}]
            })
            .to_string(),
        ),
    ])
    .await;

    let provider = common::anthropic_provider(&base_url, "claude-test");

    let first = provider
        .chat(ChatRequest::new(vec![Message::user("think")]))
        .await
        .expect("first chat");
    assert_eq!(first.message.thinking_blocks.len(), 1);
    assert_eq!(
        first.message.thinking_blocks[0].signature.as_deref(),
        Some("sig-1")
    );

    let mut signed_turn = Message::assistant("done");
    signed_turn.thinking_blocks = vec![ThinkingBlock {
        text: "pondering".to_owned(),
        signature: Some("sig-1".to_owned()),
    }];

    let follow_up = ChatRequest::new(vec![
        Message::user("think"),
        signed_turn,
        Message::user("again"),
    ]);
    let _second = provider.chat(follow_up).await.expect("second chat");

    let captured = handle.await.expect("captured requests");
    assert_eq!(captured.len(), 2);
    let body = captured[1].body_json();
    let blocks = body["messages"][1]["content"]
        .as_array()
        .expect("assistant blocks");
    assert_eq!(
        blocks[0],
        json!({"type": "thinking", "thinking": "pondering", "signature": "sig-1"})
    );
    assert_eq!(blocks[1], json!({"type": "text", "text": "done"}));
}

/// M15: Anthropic accepts at most 4 stop sequences; extras are trimmed with a
/// warning instead of a server-side 400.
#[tokio::test]
async fn anthropic_caps_stop_sequences_and_warns() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({"model": "claude-test", "content": [{"type": "text", "text": "ok"}]}),
    )
    .await;

    let provider = common::anthropic_provider(&base_url, "claude-test");

    let mut request = ChatRequest::new(vec![Message::user("stop soon")]);
    request.stop = vec![
        "a".to_owned(),
        "b".to_owned(),
        "c".to_owned(),
        "d".to_owned(),
        "e".to_owned(),
    ];

    let response = provider.chat(request).await.expect("chat");

    let body = handle.await.expect("captured request").body_json();
    assert_eq!(body["stop_sequences"], json!(["a", "b", "c", "d"]));
    assert!(
        response
            .warnings()
            .iter()
            .any(|w| w.contains("stop_sequences truncated")),
        "trimming must be announced, not silent"
    );
}
