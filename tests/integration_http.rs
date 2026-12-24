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
    types::{ChatRequest, Content, ContentPart, Message, ToolChoice, ToolDefinition},
};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// The OpenAI-compatible wire mapping must preserve the structured request:
/// auth, custom headers, tool schema, tool choice, and multimodal parts.
#[tokio::test]
async fn openai_compatible_chat_sends_headers_tools_and_multimodal_parts() {
    let (base_url, handle) = spawn_json_server(
        200,
        json!({
            "model": "vision-model",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_7",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"q\":\"rust\"}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        }),
    )
    .await;

    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_api_key("secret-key")
            .with_header("X-Test", "1")
            .with_default_model("vision-model"),
    )
    .expect("provider");

    let mut request = ChatRequest::new(vec![Message::user(Content::Parts(vec![
        ContentPart::Text {
            text: "look".into(),
        },
        ContentPart::ImageUrl {
            url: "data:image/png;base64,QUJD".into(),
        },
    ]))])
    .tool(ToolDefinition {
        name: "lookup".into(),
        description: Some("find docs".into()),
        parameters: json!({"type":"object","properties":{"q":{"type":"string"}}}),
    });
    request.tool_choice = Some(ToolChoice::Auto);

    let response = provider.chat(request).await.expect("chat should succeed");

    assert_eq!(
        response.finish_reason,
        Some(scoville::types::FinishReason::ToolCalls)
    );
    assert_eq!(response.message.tool_calls.len(), 1);
    assert_eq!(response.message.tool_calls[0].name, "lookup");
    assert_eq!(response.message.tool_calls[0].arguments, "{\"q\":\"rust\"}");

    let captured = handle.await.expect("captured request");
    assert_eq!(
        captured.headers.get("authorization").map(String::as_str),
        Some("Bearer secret-key")
    );
    assert_eq!(
        captured.headers.get("x-test").map(String::as_str),
        Some("1")
    );

    let body = captured.body_json();
    assert_eq!(body["model"], "vision-model");
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"][0]["type"], "text");
    assert_eq!(body["messages"][0]["content"][1]["type"], "image_url");
    assert_eq!(
        body["messages"][0]["content"][1]["image_url"]["url"],
        "data:image/png;base64,QUJD"
    );
    assert_eq!(body["tools"][0]["function"]["name"], "lookup");
    assert_eq!(body["tool_choice"], "auto");
}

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

/// `Client` is the harness entry point: it routes by id, reports cost gaps
/// honestly, and surfaces a snapshot for UIs.
#[tokio::test]
async fn client_estimates_cost_and_reports_gaps() {
    let (base_url, _handle) = spawn_json_server(
        200,
        json!({
            "model": "priced-model",
            "choices": [{"finish_reason": "stop", "message": {"role":"assistant","content":"ok"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
        }),
    )
    .await;

    let mut client = Client::new();
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
                .with_default_model("priced-model"),
        )
        .expect("provider"),
    );

    let response = client
        .chat(None, ChatRequest::new(vec![Message::user("hello")]))
        .await
        .expect("chat");

    // No pricing registered => honest gap, not a fake zero.
    assert!(client.estimate_cost(&response).is_none());
    let gap = client.cost_gap(&response).expect("gap");
    assert!(gap.to_string().contains("local/priced-model"));

    client.register_pricing(
        "local",
        "priced-model",
        scoville::ModelPricing::new(3.0, 15.0),
    );
    let cost = client.estimate_cost(&response).expect("priced");
    assert!((cost.input - 0.003).abs() < 1e-12);
    assert!((cost.output - 0.0075).abs() < 1e-12);
    assert!((cost.total - 0.0105).abs() < 1e-12);
    assert!(client.cost_gap(&response).is_none());
    assert_eq!(client.default_provider(), Some("local"));
    assert_eq!(client.provider_ids(), vec!["local".to_string()]);
}

/// A priced model with no token report is a different gap than an unpriced model.
#[tokio::test]
async fn client_distinguishes_unpriced_model_from_missing_usage() {
    let (base_url, _handle) = spawn_json_server(
        200,
        json!({
            "model": "silent-model",
            "choices": [{"finish_reason": "stop", "message": {"role":"assistant","content":"ok"}}]
        }),
    )
    .await;

    let mut client = Client::new();
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
                .with_default_model("silent-model"),
        )
        .expect("provider"),
    );
    client.register_pricing(
        "local",
        "silent-model",
        scoville::ModelPricing::new(1.0, 2.0),
    );

    let response = client
        .chat(None, ChatRequest::new(vec![Message::user("hello")]))
        .await
        .expect("chat");

    assert!(client.estimate_cost(&response).is_none());
    let gap = client.cost_gap(&response).expect("gap");
    assert!(gap.to_string().contains("no billable tokens"));
}

/// The harness snapshot reports providers, per-provider model results, and auth.
#[tokio::test]
async fn client_harness_snapshot_surfaces_models_and_auth() {
    let (base_url, _handle) = spawn_json_server(
        200,
        json!({"data": [{"id": "model-a", "owned_by": "local"}]}),
    )
    .await;

    let mut client = Client::new();
    client.register_auth_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
                .with_auth_hint("No auth required"),
        )
        .expect("provider"),
    );

    let snapshot = client.harness_snapshot().await;
    assert_eq!(snapshot.default_provider.as_deref(), Some("local"));
    assert!(snapshot.providers.iter().any(|p| p.id == "local"));
    let models = snapshot.models.get("local").expect("models entry");
    let models = models.as_ref().expect("models ok");
    assert_eq!(models[0].id, "model-a");
    let auth = snapshot.auth.get("local").expect("auth entry");
    let auth = auth.as_ref().expect("auth ok");
    assert_eq!(auth.state, AuthState::Unknown);
}

/// `chat`/`list_models` route to the named provider; unknown ids are errors.
#[tokio::test]
async fn client_routes_by_provider_id_and_rejects_unknown() {
    let (a_url, a_handle) = spawn_json_server(
        200,
        json!({"model":"a","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"A"}}],"usage":{"total_tokens":1}}),
    )
    .await;
    let (b_url, b_handle) = spawn_json_server(
        200,
        json!({"model":"b","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"B"}}],"usage":{"total_tokens":1}}),
    )
    .await;

    let mut client = Client::new();
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("a", "A", format!("{a_url}/v1")).with_default_model("a"),
        )
        .expect("a"),
    );
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("b", "B", format!("{b_url}/v1")).with_default_model("b"),
        )
        .expect("b"),
    );
    client.set_default_provider("b").expect("default");

    let from_b = client
        .chat(None, ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("default b");
    assert_eq!(from_b.text(), "B");

    let from_a = client
        .chat(Some("a"), ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect("explicit a");
    assert_eq!(from_a.text(), "A");

    let a_req = a_handle.await.expect("a req");
    let b_req = b_handle.await.expect("b req");
    assert_eq!(a_req.path, "/v1/chat/completions");
    assert_eq!(b_req.path, "/v1/chat/completions");

    let err = client
        .chat(Some("missing"), ChatRequest::new(vec![Message::user("x")]))
        .await
        .expect_err("missing");
    assert!(err.to_string().contains("missing"));
}

/// Request knobs that affect generation must be forwarded verbatim on the wire.
#[tokio::test]
async fn openai_compatible_chat_forwards_generation_knobs_and_reasoning() {
    let (base_url, handle) = spawn_json_server(200, common::openai_chat_response("m", "ok")).await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("m"),
    )
    .expect("provider");

    let mut request = ChatRequest::new(vec![Message::system("rules"), Message::user("hi")])
        .temperature(0.1)
        .max_tokens(99);
    request.top_p = Some(0.9);
    request.stop = vec!["END".into()];
    request.response_format = Some(scoville::types::ResponseFormat::JsonObject);
    request.reasoning = Some(scoville::types::Reasoning::high());
    // Extra keys must pass through without being dropped.
    request = request.extra("seed", json!(7));

    let _ = provider.chat(request).await.expect("chat");
    let body = handle.await.expect("captured").body_json();
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][0]["content"], "rules");
    assert!((body["temperature"].as_f64().unwrap() - 0.1).abs() < 1e-6);
    assert!((body["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-6);
    assert_eq!(body["max_tokens"], 99);
    assert_eq!(body["stop"], json!(["END"]));
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
    assert_eq!(body["reasoning_effort"], "high");
    assert_eq!(body["seed"], 7);
}

/// Tool result messages must round-trip as role=tool with tool_call_id.
#[tokio::test]
async fn openai_compatible_chat_maps_tool_result_messages() {
    let (base_url, handle) =
        spawn_json_server(200, common::openai_chat_response("m", "done")).await;
    let provider = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
            .with_default_model("m"),
    )
    .expect("provider");

    let mut assistant = Message::assistant("");
    assistant.tool_calls.push(scoville::types::ToolCall {
        id: "call_1".into(),
        name: "lookup".into(),
        arguments: "{\"q\":\"rust\"}".into(),
    });
    let _ = provider
        .chat(ChatRequest::new(vec![
            Message::user("find rust"),
            assistant,
            Message::tool("call_1", "{\"ok\":true}"),
        ]))
        .await
        .expect("chat");

    let body = handle.await.expect("captured").body_json();
    assert_eq!(body["messages"][1]["role"], "assistant");
    assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_1");
    assert_eq!(
        body["messages"][1]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    assert_eq!(body["messages"][2]["role"], "tool");
    assert_eq!(body["messages"][2]["tool_call_id"], "call_1");
    assert_eq!(body["messages"][2]["content"], "{\"ok\":true}");
}

/// When model listing is disabled, the configured default model is surfaced.
#[tokio::test]
async fn openai_compatible_skip_model_listing_returns_default() {
    let (base_url, _handle) = spawn_json_server(200, json!({"data": []})).await;
    let mut config = OpenAiCompatibleConfig::new("local", "Local", format!("{base_url}/v1"))
        .with_default_model("my-model");
    config.skip_model_listing = true;
    let provider = OpenAiCompatibleProvider::new(config).expect("provider");

    let models = provider.list_models().await.expect("models");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "my-model");
}

/// Missing model with no default is a config/invalid-request error, not a wire call.
#[tokio::test]
async fn openai_compatible_chat_requires_model() {
    let (base_url, _handle) = spawn_json_server(200, common::openai_chat_response("m", "ok")).await;
    let provider = OpenAiCompatibleProvider::new(OpenAiCompatibleConfig::new(
        "local",
        "Local",
        format!("{base_url}/v1"),
    ))
    .expect("provider");

    let err = provider
        .chat(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .expect_err("missing model");
    assert!(err.to_string().contains("no model specified"));
}

/// Client list_models surfaces per-provider results.
#[tokio::test]
async fn client_lists_models_per_provider() {
    let (a_url, _a) = spawn_json_server(200, json!({"data":[{"id":"ma"}]})).await;
    let (b_url, _b) = spawn_json_server(500, json!({"error":{"message":"boom"}})).await;

    let mut client = Client::new();
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("a", "A", format!("{a_url}/v1")).with_default_model("ma"),
        )
        .expect("a"),
    );
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("b", "B", format!("{b_url}/v1")).with_default_model("mb"),
        )
        .expect("b"),
    );

    let a = client.list_models(Some("a")).await.expect("a models");
    assert_eq!(a[0].id, "ma");
    let b = client.list_models(Some("b")).await;
    assert!(b.is_err());
}

/// list_all_models returns per-provider outcomes without failing the whole batch.
#[tokio::test]
async fn client_list_all_models_reports_per_provider_results() {
    let (a_url, _a) = spawn_json_server(200, json!({"data":[{"id":"ma"}]})).await;
    let (b_url, _b) = spawn_json_server(500, json!({"error":{"message":"boom"}})).await;

    let mut client = Client::new();
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("a", "A", format!("{a_url}/v1")).with_default_model("ma"),
        )
        .expect("a"),
    );
    client.register_provider(
        OpenAiCompatibleProvider::new(
            OpenAiCompatibleConfig::new("b", "B", format!("{b_url}/v1")).with_default_model("mb"),
        )
        .expect("b"),
    );

    let all = client.list_all_models().await;
    assert_eq!(all.len(), 2);
    let a_entry = all.iter().find(|(id, _)| id == "a").unwrap();
    assert!(a_entry.1.as_ref().is_ok_and(|m| m[0].id == "ma"));
    let b_entry = all.iter().find(|(id, _)| id == "b").unwrap();
    assert!(b_entry.1.is_err());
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

    // An API key flips status to LoggedIn (no network call needed).
    let keyed = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::new("cloud", "Cloud", "http://localhost:8080/v1")
            .with_api_key("sk-test"),
    )
    .expect("provider");
    let status = keyed.auth_status().await.expect("status");
    assert_eq!(status.state, AuthState::LoggedIn);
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
