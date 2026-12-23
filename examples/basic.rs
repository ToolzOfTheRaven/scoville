use scoville::{
    Client, LoginOptions,
    providers::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, Message},
};

#[tokio::main]
async fn main() -> scoville::Result<()> {
    // Build a client and register the providers you want.
    let mut client = Client::new();

    // Local llama.cpp server (OpenAI-compatible).
    let llamacpp = OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::llamacpp("http://localhost:8080/v1")
            .with_default_model("local-model"),
    )?;
    client.register_auth_provider(llamacpp);

    // Any other OpenAI-compatible server (LM Studio, Ollama, vLLM, Strata, …)
    // is the same story: a config with a base URL, a default model, and an
    // optional API key for servers that want one.
    // let strata = OpenAiCompatibleProvider::new(
    //     OpenAiCompatibleConfig::strata("http://localhost:11435/v1").with_default_model("strata-model"),
    // )?;
    // client.register_auth_provider(strata);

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

    // Local servers usually need no credentials; ask one how to log in and
    // print the hint it reports.
    if client.provider_ids().iter().any(|id| id == "llamacpp") {
        let status = client.auth_status("llamacpp").await?;
        println!("llamacpp auth: {:?} ({:?})", status.state, status.message);
        let action = client.login("llamacpp", LoginOptions::default()).await?;
        println!(
            "llamacpp login action: {}",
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
