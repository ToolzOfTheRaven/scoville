# Scoville

**Scoville** is a Rust library that gives your application one common interface for AI inference across cloud and local providers.

It is designed for harnesses, agents, desktop apps, and backend services that need to support multiple model backends without wiring each provider SDK separately.

> One API. Multiple providers. Minimal integration friction.

---

## Why Scoville

Most AI integrations start with one provider and quickly grow into a tangle of provider-specific clients, request formats, auth flows, and model-listing code.

Scoville provides a stable, harness-friendly abstraction:

- **One request/response model** for chat completions
- **Provider registry** with selectable default provider
- **Model discovery** per provider
- **Auth status/login hooks** for providers that need credentials
- **Built-in adapters** for common cloud and local inference backends
- **Extensible traits** for custom or SDK-backed providers

## Features

- **Unified chat API** — send the same `ChatRequest` to different providers
- **Built-in providers**
  - **OpenAI-compatible** (llama.cpp, Strata, Ollama, LM Studio, vLLM, proxies)
  - **Anthropic** (Messages API)
  - **OpenRouter** (chat + model listing + attribution headers)
  - **GitHub Copilot** (OpenAI-compatible proxy mode, plus an adapter hook for native SDK integration)
- **Harness snapshot** — one serializable snapshot containing providers, models, and auth states
- **Auth primitives** — `auth_status`, `login`, `logout` where supported
- **Provider metadata** — capabilities, auth hints, base URL, display name
- **Typed errors** — configuration, auth, provider, HTTP, and unsupported-capability errors
- **Rust-first design** — async traits, `serde`-friendly types, `reqwest` + `rustls` for built-in HTTP providers

## Supported Providers

| Provider | Built-in | Auth | Notes |
|---|---:|---:|---|
| OpenAI-compatible | ✅ | Optional | Works with local/remote servers exposing `/v1/chat/completions` (e.g. llama.cpp, Strata, Ollama, LM Studio, vLLM). |
| Anthropic | ✅ | API key | Uses `ANTHROPIC_API_KEY` or explicit config. |
| OpenRouter | ✅ | API key | Uses `OPENROUTER_API_KEY`; supports optional attribution headers (`HTTP-Referer`, `X-Title`). |
| GitHub Copilot | ✅ (proxy/hook) | Provider-specific | Proxy mode via OpenAI-compatible endpoint. Native Copilot runtime is JSON-RPC; integrate native SDKs by implementing `InferenceProvider`. |

## Installation

Add Scoville to your `Cargo.toml`:

```toml
[dependencies]
scoville = "0.1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

For local development in this repository:

```toml
[dependencies]
scoville = { path = "../OpenInferenceAPI" }
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
```

### Feature Flags

| Feature | Default | Description |
|---|---:|---|
| `native-providers` | ✅ | Built-in HTTP providers (OpenAI-compatible, Anthropic, OpenRouter, Copilot config helpers). |
| `streaming` | ❌ | Enables streaming-related dependencies/types plumbing for future/provider-specific stream implementations. |
| `local` | ❌ | Convenience feature for local OpenAI-compatible setups. |
| `copilot` | ❌ | Placeholder feature for Copilot integration wiring. |
| `full` | ❌ | Enables available feature set (`native-providers`, `streaming`, `copilot`). |

## Quick Start

```rust,no_run
use scoville::{
    providers::{AnthropicProvider, OpenAiCompatibleConfig, OpenAiCompatibleProvider, OpenRouterProvider},
    types::{ChatRequest, Message},
    Client,
};

#[tokio::main]
async fn main() -> scoville::Result<()> {
    let mut client = Client::new();

    // Local llama.cpp server (OpenAI-compatible)
    client.register_provider(OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::llamacpp("http://localhost:8080/v1")
            .with_default_model("local-model"),
    )?);

    // Cloud providers (read credentials from environment)
    client.register_auth_provider(AnthropicProvider::from_env()?);   // ANTHROPIC_API_KEY
    client.register_auth_provider(OpenRouterProvider::from_env()?); // OPENROUTER_API_KEY

    let request = ChatRequest::new(vec![
        Message::system("You are a concise assistant."),
        Message::user("Explain Rust ownership in one sentence."),
    ])
    .model("claude-sonnet-4-5")
    .max_tokens(128);

    let response = client.chat(Some("anthropic"), request).await?;
    println!("[{}:{}] {}", response.provider, response.model, response.text());

    Ok(())
}
```

## Usage Examples

### Local Inference (llama.cpp / Strata / Ollama / LM Studio)

```rust,no_run
use scoville::{
    providers::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, Message},
    Client,
};

# async fn example() -> scoville::Result<()> {
let mut client = Client::new();

let llamacpp = OpenAiCompatibleProvider::new(
    OpenAiCompatibleConfig::llamacpp("http://localhost:8080/v1")
        .with_default_model("local-model"),
)?;
client.register_provider(llamacpp);

// Strata (or any OpenAI-compatible local server)
// let strata = OpenAiCompatibleProvider::new(
//     OpenAiCompatibleConfig::strata("http://localhost:8090/v1")
//         .with_default_model("strata-model"),
// )?;
// client.register_provider(strata);

let response = client
    .chat(
        Some("llamacpp"),
        ChatRequest::new(vec![Message::user("Hello from local inference!")]),
    )
    .await?;

println!("{}", response.text());
# Ok(()) }
```

### OpenRouter

```rust,no_run
use scoville::{
    providers::{OpenRouterConfig, OpenRouterProvider},
    types::{ChatRequest, Message},
    Client,
};

# async fn example() -> scoville::Result<()> {
let mut client = Client::new();

let openrouter = OpenRouterProvider::new(
    OpenRouterConfig::default()
        .with_api_key(std::env::var("OPENROUTER_API_KEY").unwrap())
        .with_http_referer("https://your-app.example")
        .with_x_title("My Harness"),
)?;
client.register_auth_provider(openrouter);

let response = client
    .chat(
        Some("openrouter"),
        ChatRequest::new(vec![Message::user("Give me a short haiku about Rust.")])
            .model("openai/gpt-4o-mini"),
    )
    .await?;

println!("{}", response.text());
# Ok(()) }
```

### GitHub Copilot (Proxy or Adapter Hook)

```rust,no_run
use scoville::{
    providers::{CopilotConfig, CopilotProvider},
    Client,
};

# fn example() -> scoville::Result<()> {
let mut client = Client::new();

// Option A: OpenAI-compatible Copilot proxy
let copilot_proxy = CopilotProvider::new(CopilotConfig::openai_compatible(
    "http://localhost:3000/v1",
    Some("proxy-token".to_string()),
))?;
client.register_auth_provider(copilot_proxy);

// Option B: External/native mode (status + hints; native calls via your adapter)
// let copilot = CopilotProvider::new(CopilotConfig::default())?;
// client.register_auth_provider(copilot);
# Ok(()) }
```

> **Note:** Native GitHub Copilot integrations typically use a JSON-RPC runtime/SDK. Scoville keeps the common API stable and lets you plug in a native adapter by implementing `InferenceProvider`.

## Auth & Login Flow

Scoville exposes auth information in a provider-agnostic way so harnesses can render settings/login UI consistently.

```rust,no_run
use scoville::{Client, LoginOptions};

# async fn example(client: Client) -> scoville::Result<()> {
let status = client.auth_status("openrouter").await?;
println!("state: {:?}, message: {:?}", status.state, status.message);

let action = client.login("openrouter", LoginOptions::default()).await?;
println!("{}", serde_json::to_string_pretty(&action)?);
# Ok(()) }
```

Possible login actions include:
- `instruction` (e.g. set an environment variable)
- `device_code` (URL/code style login)
- `external` (provider/SDK handles auth)
- `none` (no login required)

## Harness Snapshot

For settings screens or diagnostics, Scoville can produce a single serializable snapshot.

```rust,no_run
# async fn example(client: scoville::Client) -> scoville::Result<()> {
let snapshot = client.harness_snapshot().await;
let json = serde_json::to_string_pretty(&snapshot)?;
println!("{json}");
# Ok(()) }
```

The snapshot includes:
- default provider
- registered provider metadata
- model lists per provider (or per-provider error)
- auth status per auth-capable provider (or per-provider error)

## Custom Provider / SDK Adapter

Implement `InferenceProvider` (and optionally `AuthProvider`) to integrate any backend or official SDK.

```rust
use async_trait::async_trait;
use scoville::{
    types::{ChatRequest, ChatResponse, FinishReason, Message, ModelInfo, Usage},
    InferenceProvider, Result,
};

struct MyProvider;

#[async_trait]
impl InferenceProvider for MyProvider {
    fn id(&self) -> &str {
        "my-provider"
    }

    fn display_name(&self) -> &str {
        "My Provider"
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(vec![ModelInfo {
            id: "my-model".to_string(),
            display_name: Some("My Model".to_string()),
            context_window: None,
            capabilities: vec![],
            owned_by: None,
            raw: None,
        }])
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        let prompt = request
            .messages
            .last()
            .map(|m| m.content.text())
            .unwrap_or_default();

        Ok(ChatResponse {
            provider: self.id().to_string(),
            model: request.model.unwrap_or_else(|| "my-model".to_string()),
            message: Message::assistant(format!("Echo: {prompt}")),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage::default(),
            raw: None,
        })
    }
}
```

Register it like any built-in provider:

```rust,ignore
let mut client = scoville::Client::new();
client.register_provider(MyProvider);
```

## Architecture

Scoville is intentionally small and modular:

- `types` — unified request/response/model/auth data structures
- `provider` — core traits (`InferenceProvider`, `AuthProvider`)
- `providers::*` — built-in provider adapters and request/response mapping
- `client` — provider registry, routing, and harness snapshot helpers
- `error` — typed error surface

This keeps the core API stable while allowing provider-specific implementations (including SDK-based adapters) to evolve independently.

## Design Notes

- **HTTP-first built-ins:** built-in providers use direct HTTP APIs for predictable behavior and low dependency overhead.
- **Provider-specific passthrough:** use `ChatRequest.extra` for backend-specific fields when needed.
- **Copilot native mode:** exposed as an adapter/proxy path because the native runtime is JSON-RPC-oriented.
- **Streaming:** stream event types are defined; built-in streaming transport implementations can be added incrementally per provider.

## Development

### Run tests

```bash
cargo test
```

### Format

```bash
cargo fmt
```

### Run the example

```bash
cargo run --example basic
```

## Project Status

Scoville currently focuses on a clean, practical core:

- unified chat requests/responses
- provider registry and routing
- model listing
- auth status/login primitives
- local + cloud provider adapters

Contributions and adapters for additional providers/SDKs are welcome.

## License

MIT
