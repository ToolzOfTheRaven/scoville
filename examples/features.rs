//! Demonstrates the optional `streaming`, `local`, and `copilot` features.
//!
//! Run with: `cargo run --features full --example features`

use async_trait::async_trait;
use futures_util::StreamExt;
use scoville::{
    Client, Reasoning, Result, StreamEvent,
    providers::{LocalBackend, LocalProfile, detect_copilot_cli, register_copilot_adapter},
    types::{ChatRequest, ChatResponse, FinishReason, Message, Usage},
};
use std::time::Duration;

struct HarnessCopilotSession;

#[async_trait]
impl scoville::providers::CopilotSessionAdapter for HarnessCopilotSession {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let prompt = request
            .messages
            .last()
            .map(|m| m.content.text())
            .unwrap_or_default();
        Ok(ChatResponse {
            provider: "copilot".to_owned(),
            model: "copilot-native".to_owned(),
            message: Message::assistant(format!("native adapter echo: {prompt}")),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage::default(),
            raw: None,
        })
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut client = Client::new();

    // `local`: configure and probe a local llama.cpp server.
    let profile = LocalProfile::new(LocalBackend::LlamaCpp)
        .with_base_url("http://127.0.0.1:8080/v1")
        .with_default_model("local-model")
        .with_probe_timeout(Duration::from_millis(200));
    let health = profile.health_check().await?;
    println!(
        "local backend {} healthy={} ({}): {}",
        profile.backend.display_name(),
        health.healthy,
        health.health_url,
        health.message
    );
    client.register_local(profile)?;

    // `copilot`: CLI detection + native adapter wiring.
    println!("copilot cli: {:?}", detect_copilot_cli(None));
    register_copilot_adapter(&mut client, HarnessCopilotSession);

    // `streaming`: stream from whichever provider is available. We ask for
    // chain-of-thought so reasoning-capable providers emit `ReasoningDelta`
    // ahead of the answer; providers without a reasoning knob ignore it.
    let request =
        ChatRequest::new(vec![Message::user("Say hello briefly")]).reasoning(Reasoning::low());
    match client.chat_stream(Some("copilot"), request.clone()).await {
        Ok(mut stream) => {
            while let Some(event) = stream.next().await {
                match event? {
                    StreamEvent::ReasoningDelta { delta } => print!("\x1b[2m{delta}\x1b[0m"),
                    StreamEvent::TextDelta { delta } => print!("{delta}"),
                    StreamEvent::Done { response } => {
                        println!("\n[done: {}]", response.provider);
                        if let Some(reasoning) = response.reasoning() {
                            println!("[thought: {reasoning}]");
                        }
                    }
                    StreamEvent::Error { message } => eprintln!("stream error: {message}"),
                    _ => {}
                }
            }
        }
        Err(e) => println!("streaming unavailable: {e}"),
    }

    println!("registered providers: {:?}", client.provider_ids());
    Ok(())
}
