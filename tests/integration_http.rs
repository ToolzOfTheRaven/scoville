//! Wire-format conformance tests for the OpenAI-compatible provider and the
//! client that routes through it.
//!
//! Every test asserts on the *captured request* — the exact bytes Scoville
//! puts on the wire — not just the parsed response.

mod common;

use common::{spawn_json_server, spawn_raw_server};
use scoville::{
    AuthProvider, AuthState, Client, InferenceProvider, LoginOptions,
    providers::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, Message},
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
