use scoville::{
    Client,
    providers::{LocalBackend, LocalProfile, discover_local_backends},
    types::{ChatRequest, Message},
};
use serde_json::json;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
struct CapturedRequest {
    path: String,
    method: String,
}

/// Multi-request test server with a configurable number of failing `/health` probes.
async fn spawn_local_server(
    failing_health_probes: usize,
    chat_body: String,
) -> (
    String,
    Arc<AtomicUsize>,
    Arc<std::sync::Mutex<Vec<CapturedRequest>>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test server");
    let addr = listener.local_addr().expect("local addr");
    let health_probes = Arc::new(AtomicUsize::new(0));
    let captured = Arc::new(std::sync::Mutex::new(Vec::new()));

    let health_probes_clone = health_probes.clone();
    let captured_clone = captured.clone();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let health_probes = health_probes_clone.clone();
            let captured = captured_clone.clone();
            let chat_body = chat_body.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut header_end = None;
                let mut content_length = 0usize;
                loop {
                    let mut chunk = [0u8; 1024];
                    let Ok(n) = socket.read(&mut chunk).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if header_end.is_none()
                        && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos);
                        let headers_text = String::from_utf8_lossy(&buf[..pos]).to_string();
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
                let mut parts = lines.next().unwrap_or_default().split_whitespace();
                let method = parts.next().unwrap_or_default().to_string();
                let path = parts.next().unwrap_or_default().to_string();
                captured.lock().unwrap().push(CapturedRequest {
                    method,
                    path: path.clone(),
                });

                let (status, reason, content_type, body) = if path == "/health" {
                    let probe = health_probes.fetch_add(1, Ordering::SeqCst);
                    if probe < failing_health_probes {
                        (
                            503,
                            "Service Unavailable",
                            "text/plain",
                            "starting".to_string(),
                        )
                    } else {
                        (200, "OK", "text/plain", "ok".to_string())
                    }
                } else if path == "/v1/models" {
                    (
                        200,
                        "OK",
                        "application/json",
                        json!({"data": [{"id": "local-model"}]}).to_string(),
                    )
                } else {
                    (200, "OK", "application/json", chat_body.clone())
                };
                let response = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.ok();
                socket.shutdown().await.ok();
            });
        }
    });

    (format!("http://{addr}"), health_probes, captured, handle)
}

#[tokio::test]
async fn local_profile_health_check_and_ready_wait() {
    let chat_body = json!({
        "model": "local-model",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ready"}}]
    })
    .to_string();
    let (base_url, probes, captured, server) = spawn_local_server(2, chat_body).await;

    let profile = LocalProfile::new(LocalBackend::LlamaCpp)
        .with_base_url(format!("{base_url}/v1"))
        .with_default_model("local-model")
        .with_probe_timeout(std::time::Duration::from_millis(200));

    assert_eq!(profile.health_url().unwrap(), format!("{base_url}/health"));

    let first = profile.health_check().await.expect("first probe");
    assert!(first.reachable);
    assert!(!first.healthy);
    assert_eq!(first.status_code, Some(503));
    assert_eq!(first.message, "starting");

    let ready = profile
        .wait_until_ready_with(
            std::time::Duration::from_secs(2),
            std::time::Duration::from_millis(20),
        )
        .await
        .expect("becomes ready");
    assert!(ready.healthy);
    assert_eq!(ready.status_code, Some(200));
    assert!(probes.load(Ordering::SeqCst) >= 3);

    // Register with Client and use unified chat API.
    let mut client = Client::new();
    client.register_local(profile).expect("register local");
    let response = client
        .chat(
            Some("llamacpp"),
            ChatRequest::new(vec![Message::user("ping")]),
        )
        .await
        .expect("chat");
    assert_eq!(response.provider, "llamacpp");
    assert_eq!(response.text(), "ready");

    let requests = captured.lock().unwrap().clone();
    assert!(
        requests
            .iter()
            .any(|r| r.method == "POST" && r.path == "/v1/chat/completions")
    );
    server.abort();
}

#[tokio::test]
async fn local_profile_wait_until_ready_times_out() {
    let (base_url, _, _, server) = spawn_local_server(usize::MAX, "{}".to_string()).await;
    let profile = LocalProfile::new(LocalBackend::LlamaCpp)
        .with_base_url(format!("{base_url}/v1"))
        .with_probe_timeout(std::time::Duration::from_millis(100));

    let err = profile
        .wait_until_ready_with(
            std::time::Duration::from_millis(120),
            std::time::Duration::from_millis(20),
        )
        .await
        .expect_err("should time out");
    assert!(err.to_string().contains("did not become ready"));
    server.abort();
}

#[tokio::test]
async fn local_profile_reports_unreachable_server() {
    // Port 1 on loopback is not expected to be listening.
    let profile = LocalProfile::new(LocalBackend::Vllm)
        .with_base_url("http://127.0.0.1:1/v1")
        .with_probe_timeout(std::time::Duration::from_millis(100));
    let health = profile.health_check().await.expect("probe returns health");
    assert!(!health.reachable);
    assert!(!health.healthy);
    assert_eq!(health.status_code, None);
    assert_eq!(health.backend, LocalBackend::Vllm);
}

#[tokio::test]
async fn discover_local_backends_probes_all_known_profiles() {
    let health = discover_local_backends().await;
    assert_eq!(health.len(), LocalBackend::all().len());
    for (found, backend) in health.iter().zip(LocalBackend::all()) {
        assert_eq!(found.backend, *backend);
        assert_eq!(found.base_url, backend.default_base_url());
        assert_eq!(
            found.health_url,
            format!(
                "http://127.0.0.1:{}{}",
                backend.default_port(),
                backend.health_path()
            )
        );
    }
}
