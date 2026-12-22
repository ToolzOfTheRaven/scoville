//! Proof that the Copilot token exchange speaks GitHub's actual protocol.
//!
//! The exchange is the one call that decides whether a signed-in GitHub account
//! becomes a usable Copilot session, and it failed in two ways that were both
//! quiet: the wrong `Authorization` scheme, and a body parsed as JSON before the
//! status was checked — which turned every GitHub rejection into the opaque
//! "error decoding response body". These tests pin both halves against a real
//! socket, because a header name is exactly the kind of thing a mock that
//! accepts anything would never catch.

use scoville::{
    AuthProvider, AuthState,
    providers::{CopilotConfig, CopilotMode, CopilotProvider},
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
struct Captured {
    path: String,
    headers: BTreeMap<String, String>,
}

/// Serve one request and hand back what was actually sent.
async fn spawn_exchange_server(
    status: u16,
    content_type: &'static str,
    body: String,
) -> (String, Arc<Mutex<Option<Captured>>>) {
    let captured: Arc<Mutex<Option<Captured>>> = Arc::new(Mutex::new(None));
    let sink = Arc::clone(&captured);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut header_end = None;
        while header_end.is_none() {
            match socket.read(&mut chunk).await {
                Ok(0) => break,
                Ok(n) => {
                    buf.extend_from_slice(&chunk[..n]);
                    header_end = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
                }
                Err(_) => break,
            }
        }
        let head = match header_end {
            Some(end) => String::from_utf8_lossy(&buf[..end]).to_string(),
            None => String::new(),
        };
        let mut lines = head.lines();
        let path = lines
            .next()
            .and_then(|request| request.split_whitespace().nth(1).map(str::to_owned))
            .unwrap_or_default();
        let mut headers = BTreeMap::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                headers.insert(name.trim().to_lowercase(), value.trim().to_owned());
            }
        }
        *sink.lock().unwrap() = Some(Captured { path, headers });

        let response = format!(
            "HTTP/1.1 {status} Reply\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = socket.write_all(response.as_bytes()).await;
        let _ = socket.flush().await;
        let _ = socket.shutdown().await;
    });
    (format!("http://{addr}"), captured)
}

/// A CLI-mode provider pointed at the mock, with a token to exchange.
fn provider_at(base_url: String) -> CopilotProvider {
    #[allow(unused_unsafe)]
    unsafe {
        std::env::set_var("COPILOT_GITHUB_TOKEN", "gho_test_token");
    }
    CopilotProvider::new(CopilotConfig {
        mode: CopilotMode::Cli,
        cli_path: None,
        default_model: None,
        auth_hint: None,
        github_api_url: base_url,
        copilot_api_url: "http://127.0.0.1:1".to_owned(),
    })
    .expect("provider")
}

#[tokio::test]
async fn the_exchange_uses_bearer_and_the_editor_headers_github_requires() {
    let (base_url, captured) = spawn_exchange_server(
        200,
        "application/json",
        r#"{"token":"copilot_session","expires_at":4102444800}"#.to_owned(),
    )
    .await;

    let status = provider_at(base_url).auth_status().await.expect("status");
    assert_eq!(status.state, AuthState::LoggedIn, "{:#?}", status.message);

    let captured = captured.lock().unwrap().clone().expect("captured");
    assert_eq!(captured.path, "/copilot_internal/v2/token");
    assert_eq!(
        captured.headers.get("authorization").map(String::as_str),
        Some("Bearer gho_test_token"),
        "GitHub rejects the `Token` scheme here"
    );
    assert!(
        captured.headers.contains_key("editor-version"),
        "missing Editor-Version: {:#?}",
        captured.headers
    );
    assert!(captured.headers.contains_key("editor-plugin-version"));
}

#[tokio::test]
async fn a_rejection_with_a_non_json_body_names_the_status_instead_of_hiding_it() {
    let (base_url, _captured) = spawn_exchange_server(
        401,
        "text/html",
        "<html><body>bad token</body></html>".to_owned(),
    )
    .await;

    let status = provider_at(base_url).auth_status().await.expect("status");
    assert_ne!(status.state, AuthState::LoggedIn);

    let message = status.message.unwrap_or_default();
    assert!(message.contains("401"), "status is lost: {message}");
    assert!(message.contains("bad token"), "body is lost: {message}");
    assert!(
        !message.contains("error decoding response body"),
        "the decode error is still masking the real failure: {message}"
    );
}
