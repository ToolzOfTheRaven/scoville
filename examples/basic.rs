use scoville::{
    Client, LoginOptions,
    providers::{
        AnthropicProvider, CopilotConfig, CopilotProvider, OpenAiCompatibleConfig,
        OpenAiCompatibleProvider, OpenRouterProvider,
    },
    types::{ChatRequest, Message},
};

#[tokio::main]
async fn main() -> scoville::Result<()> {
    // Build a client and register providers you want.
    let mut client = Client::new();

    // Local llama.cpp server (OpenAI-compatible).
    let llamacpp = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::llamacpp("http://localhost:8080/v1")
            .with_default_model("local-model"),
    )?;
    client.register_provider(llamacpp);

    // Local Strata server example (adjust URL/model to your setup).
    // let strata = OpenAiCompatibleProvider::new(
    //     OpenAiCompatibleConfig::strata("http://localhost:11435/v1").with_default_model("strata-model"),
    // )?;
    // client.register_provider(strata);

    // Cloud providers (read keys from env).
    if std::env::var("ANTHROPIC_API_KEY").is_ok() {
        client.register_auth_provider(AnthropicProvider::from_env()?);
    }
    if std::env::var("OPENROUTER_API_KEY").is_ok() {
        client.register_auth_provider(OpenRouterProvider::from_env()?);
    }

    // Copilot: default is external/native-adapter mode with status/login hints.
    // For a proxy, use: CopilotProvider::new(CopilotConfig::openai_compatible("http://localhost:3000/v1", None))?
    client.register_auth_provider(CopilotProvider::new(CopilotConfig::default())?);

    // Show harness-facing info.
    println!("Providers: {:?}", client.provider_ids());
    for info in client.provider_infos() {
        println!(
            "- {} ({}) auth_required={}",
            info.display_name, info.id, info.requires_auth
        );
        if let Some(hint) = info.auth_hint {
            println!("  hint: {hint}");
        }
    }

    // Ask a provider how to log in.
    if client.provider_ids().iter().any(|id| id == "openrouter") {
        let status = client.auth_status("openrouter").await?;
        println!("openrouter auth: {:?} ({:?})", status.state, status.message);
        let action = client.login("openrouter", LoginOptions::default()).await?;
        println!(
            "openrouter login action: {}",
            serde_json::to_string_pretty(&action)?
        );
    }

    // Send the same request shape to any selected provider.
    let request = ChatRequest::new(vec![
        Message::system("You are a concise assistant."),
        Message::user("Say hello in one short sentence."),
    ])
    .max_tokens(64);

    // Pick a provider that is likely available locally.
    if client.provider_ids().iter().any(|id| id == "llamacpp") {
        match client
            .chat(Some("llamacpp"), request.clone().model("local-model"))
            .await
        {
            Ok(resp) => println!("[{}:{}] {}", resp.provider, resp.model, resp.text()),
            Err(e) => println!("llamacpp chat failed (is server running?): {e}"),
        }
    }

    // Full snapshot for a harness settings screen.
    let snapshot = client.harness_snapshot().await;
    println!("snapshot providers: {}", snapshot.providers.len());

    Ok(())
}
