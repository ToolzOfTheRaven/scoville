//! Shared hand-rolled TCP test servers for conformance tests.
//!
//! Each server captures the exact request (method, path, headers, body) so tests
//! can assert on what Scoville *emits*, not just how it parses responses.

#![allow(dead_code)]

use serde_json::json;
use std::collections::BTreeMap;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug)]
pub struct CapturedRequest {
    pub method: String,
    pub path: String,
    pub headers: BTreeMap<String, String>,
    pub body: String,
}

impl CapturedRequest {
    pub fn body_json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).expect("json request body")
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

/// Serve one fixed response and return the request that produced it.
pub async fn spawn_raw_server(
    status: u16,
    content_type: &str,
    response_body: String,
) -> (String, tokio::task::JoinHandle<CapturedRequest>) {
    let (base, handle) =
        spawn_sequence_server(vec![(status, content_type.to_owned(), response_body)]).await;
    let handle = tokio::spawn(async move {
        let mut requests = handle.await.expect("server task");
        requests.pop().expect("one captured request")
    });
    (base, handle)
}

/// Serve one fixed JSON response and return the request that produced it.
pub async fn spawn_json_server(
    status: u16,
    response_body: serde_json::Value,
) -> (String, tokio::task::JoinHandle<CapturedRequest>) {
    spawn_raw_server(status, "application/json", response_body.to_string()).await
}

/// Serve responses in order across sequential connections, returning every
/// captured request. Useful for multi-step flows (token exchange, then chat)
/// and for round-trip tests that check a second request against a first reply.
pub async fn spawn_sequence_server(
    responses: Vec<(u16, String, String)>,
) -> (String, tokio::task::JoinHandle<Vec<CapturedRequest>>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test server");
    let addr = listener.local_addr().expect("local addr");

    let handle = tokio::spawn(async move {
        let mut captured = Vec::new();
        for (status, content_type, response_body) in responses {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let request = read_request(&mut socket).await;
            let reason = match status {
                200 => "OK",
                400 => "Bad Request",
                401 => "Unauthorized",
                500 => "Internal Server Error",
                502 => "Bad Gateway",
                _ => "Status",
            };
            let response = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write response");
            socket.shutdown().await.ok();
            captured.push(request);
        }
        captured
    });

    (format!("http://{addr}"), handle)
}

async fn read_request(socket: &mut tokio::net::TcpStream) -> CapturedRequest {
    let mut buf = Vec::new();
    let mut header_end = None;
    let mut content_length = 0usize;

    loop {
        let mut chunk = [0u8; 1024];
        let n = socket.read(&mut chunk).await.expect("read");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);

        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n")
        {
            header_end = Some(pos);
            let headers_text = String::from_utf8_lossy(&buf[..pos]);
            for line in headers_text.lines() {
                if let Some((name, value)) = line.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    content_length = value.trim().parse().unwrap_or(0);
                }
            }
        }

        if let Some(pos) = header_end
            && buf.len().saturating_sub(pos + 4) >= content_length
        {
            break;
        }
    }

    let header_end = header_end.unwrap_or(buf.len());
    let headers_text = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = headers_text.lines();
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let body = String::from_utf8_lossy(&buf[(header_end + 4).min(buf.len())..]).to_string();
    CapturedRequest {
        method,
        path,
        headers,
        body,
    }
}

/// One SSE frame, using the minimal line ending servers commonly send.
pub fn sse(event: &str, data: &str) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

/// An anthropic provider pointed at a test server, with a fixed test key and
/// default model. Every anthropic wire test starts from here.
pub fn anthropic_provider(
    base_url: &str,
    default_model: &str,
) -> scoville::providers::AnthropicProvider {
    scoville::providers::AnthropicProvider::new(
        scoville::providers::AnthropicConfig::default()
            .with_api_key("test-key")
            .with_base_url(base_url.to_owned())
            .with_default_model(default_model.to_owned()),
    )
    .expect("provider")
}

/// A canned minimal OpenAI-compatible chat response.
pub fn openai_chat_response(model: &str, text: &str) -> serde_json::Value {
    json!({
        "model": model,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    })
}
