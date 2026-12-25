<p align="center">
  <img src="assets/logo.png" alt="Scoville logo" width="128" height="128">
</p>

<h1 align="center">Scoville</h1>

<p align="center">
  One Rust API for OpenAI-compatible local AI inference.
</p>

<p align="center">
  <a href="https://crates.io/crates/scoville"><img src="https://img.shields.io/crates/v/scoville.svg" alt="crates.io"></a>
  <a href="https://docs.rs/scoville"><img src="https://docs.rs/scoville/badge.svg" alt="docs.rs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>

---

**Scoville** is a Rust library that provides a single, typed interface for chat inference against OpenAI-compatible servers. It is designed for harnesses, agents, desktop apps, and backend services that need to integrate local or self-hosted model servers without coupling application code to provider-specific quirks.

It is a **library, not a CLI**: you register providers, send `ChatRequest`s, and consume normalized responses/events.

<p align="center">
  <img src="assets/social-preview.png" alt="Scoville preview" width="900">
</p>

## Highlights

- **Unified chat API** — send the same `ChatRequest` to any registered provider.
- **OpenAI-compatible built-in provider** — works with llama.cpp, Ollama (OpenAI mode), LM Studio, vLLM, Strata, and compatible proxies.
- **Streaming (SSE)** — normalized `StreamEvent`s for text, reasoning, tool calls, metadata, context usage, and completion.
- **Reasoning / chain-of-thought** — request thinking with `Reasoning` and consume `ReasoningDelta` separately from answer text.
- **Context-window accounting** — `Usage::input_tokens()` and `ContextGauge` compute how much of a known window a call occupies.
- **Cost estimation** — register per-model pricing and estimate response cost honestly (`None` when pricing/tokens are missing).
- **Auth primitives** — provider-agnostic `auth_status`, `login`, and `logout` where supported.
- **Harness snapshot** — serializable snapshot of providers, models, and auth states for UI/diagnostics.
- **Rust-first** — async traits, `serde`-friendly types, `BTreeMap`-based deterministic structures, `reqwest` + `rustls`.

## Supported backends

| Backend | Integration | Notes |
|---|---|---|
| OpenAI-compatible `/v1/chat/completions` | Built-in | llama.cpp, Strata, Ollama, LM Studio, vLLM, proxies |
| Custom backend / SDK | `InferenceProvider` (+ optional `AuthProvider`) | Register your own adapter alongside built-ins |

## Installation

```bash
cargo add scoville
```

### Feature flags

| Feature | Default | Description |
|---|:---:|---|
| `native-providers` | Yes | Built-in reqwest-based OpenAI-compatible provider. |
| `streaming` | No | SSE streaming (`Client::chat_stream`, SSE decoder/utilities). |
| `local` | No | Local backend profiles, health checks, readiness wait, discovery. |
| `full` | No | Enables `native-providers`, `streaming`, and `local`. |

```toml
[dependencies]
scoville = { version = "0.2.2", features = ["full"] }
```

> `scoville = "0.2"` resolves to the latest compatible `0.2.x` release.

## Quick start

```rust,no_run
use scoville::{
    providers::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
    types::{ChatRequest, Message},
    Client,
};

#[tokio::main]
async fn main() -> scoville::Result<()> {
    let mut client = Client::new();

    // Local llama.cpp server (OpenAI-compatible).
    client.register_provider(OpenAiCompatibleProvider::new(
        OpenAiCompatibleConfig::llamacpp("http://localhost:8080/v1")
            .with_default_model("local-model"),
    )?);

    let request = ChatRequest::new(vec![
        Message::system("You are a concise assistant."),
        Message::user("Explain Rust ownership in one sentence."),
    ])
    .model("local-model")
    .max_tokens(128);

    let response = client.chat(Some("llamacpp"), request).await?;
    println!("[{}:{}] {}", response.provider, response.model, response.text());

    Ok(())
}
```

## Streaming

Enable the `streaming` feature to consume SSE responses as normalized events. Built-in providers emit the same `StreamEvent` vocabulary:

- `TextDelta` — incremental answer text
- `ReasoningDelta` — incremental chain-of-thought (when exposed)
- `ToolCallDelta` — incremental tool call data
- `Metadata` — raw provider metadata/usage chunks
- `ContextUsage` — normalized usage for the call (and known context window)
- `Done` — final `ChatResponse`
- `Error` — stream/provider error

```rust,no_run
use futures_util::StreamExt;
use scoville::{Client, StreamEvent, types::{ChatRequest, Message}};

# async fn example(client: Client) -> scoville::Result<()> {
let mut stream = client
    .chat_stream(Some("llamacpp"), ChatRequest::new(vec![Message::user("Hi")]))
    .await?;

while let Some(event) = stream.next().await {
    match event? {
        StreamEvent::TextDelta { delta } => print!("{delta}"),
        StreamEvent::Done { response } => {
            println!("\n[tokens: {}]", response.usage.total_tokens.unwrap_or(0));
        }
        StreamEvent::Error { message } => eprintln!("stream error: {message}"),
        _ => {}
    }
}
# Ok(()) }
```

The `streaming` module also exports `SseDecoder`, `SseEvent`, and `sse_events` for lower-level SSE handling.

## Context window / token usage

Scoville does not guess model context windows (especially for local servers, the real window depends on your server configuration). Instead, it gives you honest building blocks:

- `Usage` reports token buckets (`prompt_tokens`, cache read/write, completion, total).
- Usage parsing honors the common wire spellings, not just OpenAI's: `input_tokens`/`output_tokens` (Anthropic-style), `prompt_eval_count`/`eval_count` (Ollama), `prompt_eval_length` (some vLLM builds), plus top-level `cache_read_input_tokens`/`cache_creation_input_tokens`. A trailing `"usage": null` chunk never clobbers an earlier report.
- `Usage::input_tokens()` returns the tokens occupying the context window for the call (prompt + cache read/write).
- `ContextGauge` computes occupancy when **you** provide the known window.
- `ChatRequest::context_window(...)` lets a harness declare the known window for a request.
- `OpenAiCompatibleConfig::with_context_window(...)` sets a server-level fallback window, used when a request declares none — for servers that don't publish the window in their `/v1/models` entries. A request-level window always wins.
- During streaming, `StreamEvent::ContextUsage { usage, context_window }` reports per-call usage and includes the known window when available.
- Streaming usage is opt-in on the wire: `OpenAiCompatibleConfig` sends `stream_options: { include_usage: true }` by default so streamed calls report tokens. A strict endpoint that 400s on the field gets one transparent retry without it (the stream works; usage goes blind on that stream). `OpenAiCompatibleConfig::without_stream_usage()` skips the injection entirely.

```rust,no_run
use futures_util::StreamExt;
use scoville::{Client, ContextGauge, StreamEvent, types::{ChatRequest, Message}};

# async fn example(client: Client) -> scoville::Result<()> {
let request = ChatRequest::new(vec![Message::user("Summarize this session.")])
    .model("local-model")
    .context_window(4096); // harness-configured window; never guessed

let mut stream = client.chat_stream(Some("llamacpp"), request).await?;

while let Some(event) = stream.next().await {
    match event? {
        StreamEvent::ContextUsage { usage, context_window } => {
            let used = usage.input_tokens();
            if let Some(window) = context_window {
                if let Some(gauge) = ContextGauge::new(window, &usage) {
                    println!(
                        "context: {used}/{window} ({}% used, {} left)",
                        (gauge.fraction() * 100.0) as u32,
                        gauge.remaining()
                    );
                }
            } else {
                println!("context used: {used} tokens (window unknown)");
            }
        }
        StreamEvent::Done { response } => {
            // Final response also carries usage.
            println!("done, total tokens: {:?}", response.usage.total_tokens);
        }
        _ => {}
    }
}
# Ok(()) }
```

> Note: `ContextUsage` is per-call usage reported by the provider. Scoville does not maintain session state; your harness owns conversation history and policy (trim/summarize/retry).

## Reasoning / chain-of-thought

For models that expose reasoning, attach a `Reasoning` policy to the request. Scoville keeps reasoning separate from visible answer text.

```rust,no_run
use futures_util::StreamExt;
use scoville::{Client, Reasoning, StreamEvent, types::{ChatRequest, Message}};

# async fn example(client: Client) -> scoville::Result<()> {
let request = ChatRequest::new(vec![Message::user("Prove that sqrt(2) is irrational.")])
    .reasoning(Reasoning::high()); // or Reasoning::budget(n)

let mut stream = client.chat_stream(Some("llamacpp"), request).await?;
while let Some(event) = stream.next().await {
    match event? {
        StreamEvent::ReasoningDelta { delta } => eprint!("{delta}"),
        StreamEvent::TextDelta { delta } => print!("{delta}"),
        StreamEvent::Done { response } => {
            if let Some(thought) = response.reasoning() {
                eprintln!("\n[reasoning chars: {}]", thought.len());
            }
        }
        _ => {}
    }
}
# Ok(()) }
```

Providers that do not support a reasoning knob ignore the request.

## Local backends (`local` feature)

The `local` feature provides profiles for common local OpenAI-compatible servers, health checks, readiness waiting, and discovery.

```rust,no_run
use scoville::{
    providers::{discover_local_ready, LocalBackend, LocalProfile},
    types::{ChatRequest, Message},
    Client,
};
use std::time::Duration;

# async fn example() -> scoville::Result<()> {
let profile = LocalProfile::new(LocalBackend::LlamaCpp)
    .with_base_url("http://127.0.0.1:8080/v1")
    .with_default_model("local-model");

// Wait until the server is healthy (or call `health_check()` for a single probe).
profile.wait_until_ready(Duration::from_secs(10)).await?;

let mut client = Client::new();
client.register_local(profile)?;

let response = client
    .chat(
        Some("llamacpp"),
        ChatRequest::new(vec![Message::user("Hello")]),
    )
    .await?;
println!("{}", response.text());

// Discover currently healthy local backends.
let ready = discover_local_ready().await;
println!("ready local backends: {}", ready.len());
# Ok(()) }
```

## Auth & login flow

Scoville exposes auth in a provider-agnostic way so harnesses can render consistent settings/login UI.

```rust,no_run
use scoville::{Client, LoginOptions};

# async fn example(client: Client) -> scoville::Result<()> {
let status = client.auth_status("llamacpp").await?;
println!("state: {:?}, message: {:?}", status.state, status.message);

let action = client.login("llamacpp", LoginOptions::default()).await?;
println!("{}", serde_json::to_string_pretty(&action)?);
# Ok(()) }
```

Possible login actions include `instruction`, `device_code`, `external`, and `none`.

## Harness snapshot

Use a snapshot for settings screens or diagnostics.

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

## Cost estimation

Scoville does not guess prices. Register rates for a `(provider, model)` pair; then `estimate_cost` prices responses from reported usage. If pricing is missing or usage was not reported, it returns `None`.

```rust,no_run
# async fn example(client: &mut scoville::Client) -> scoville::Result<()> {
use scoville::ModelPricing;

client.register_pricing(
    "llamacpp",
    "local-model",
    ModelPricing::new(0.30, 3.75), // USD per million input/output tokens
);
# Ok(()) }
```

```rust,no_run
# async fn example(client: &scoville::Client) -> scoville::Result<()> {
use scoville::types::{ChatRequest, Message};

let resp = client
    .chat(Some("llamacpp"), ChatRequest::new(vec![Message::user("Hello")]))
    .await?;

if let Some(cost) = client.estimate_cost(&resp) {
    println!("total {cost} (input ${:.4}, output ${:.4})", cost.input, cost.output);
}
# Ok(()) }
```

Use `cost_gap()` to distinguish an unpriced model from missing token usage:

```rust,no_run
# fn report(client: &scoville::Client, resp: &scoville::ChatResponse) {
use scoville::CostGap;

match client.estimate_cost(resp) {
    Some(cost) => println!("{cost}"),
    None => match client.cost_gap(resp) {
        Some(CostGap::UnpricedModel { provider, model }) => {
            println!("no price registered for {provider}/{model}");
        }
        Some(CostGap::NoTokensReported) => println!("provider reported no token usage"),
        None => {}
    },
}
# }
```

For running totals:

```rust,no_run
# fn session(client: &scoville::Client, responses: &[scoville::ChatResponse]) -> String {
use scoville::CostLedger;

let mut ledger = CostLedger::default();
for resp in responses {
    ledger.record(client.estimate_cost(resp));
}
format!(
    "${:.4} over {} priced calls ({} unpriced)",
    ledger.total(),
    ledger.priced_calls(),
    ledger.unpriced_calls()
)
# }
```

## Custom provider / SDK adapter

Implement `InferenceProvider` (and optionally `AuthProvider`) to integrate any backend or SDK.

```rust
use async_trait::async_trait;
use scoville::{
    types::{ChatRequest, ChatResponse, FinishReason, Message, ModelInfo, Usage},
    Client, InferenceProvider, Result,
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
            max_output_tokens: None,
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

let mut client = Client::new();
client.register_provider(MyProvider);
```

## Architecture

Scoville is a small Cargo workspace. The published crate is **`scoville`** (`crates/api`), a stable facade over internal layers:

```text
crates/api             -> public facade (`scoville`)
crates/application     -> client/registry/use-case orchestration
crates/domain          -> pure types, ports, errors, cost/context rules
crates/infrastructure  -> HTTP/SSE/local adapters (OpenAI-compatible, local profiles)
```

Design principles:
- **Ports at the domain boundary** (`InferenceProvider`, `AuthProvider`).
- **Honest degradation** — unsupported capabilities return `Unsupported`; unknown cost/window is `None`, not a guess.
- **Deterministic public data** — `BTreeMap`, explicit serde behavior, preserved raw payloads where useful.
- **No runtime ownership** — the library uses async traits; the consumer owns the Tokio runtime.

## Development

```bash
cargo fmt --check
cargo clippy --all-features --all-targets
cargo test                 # default features
cargo test --all-features  # includes README doctests + feature-gated tests
```

Run the example:

```bash
cargo run --example basic
```

## Project status

Scoville intentionally keeps a small core: unified chat, streaming, provider registry, local backend profiles, and an OpenAI-compatible adapter. The API may evolve between `0.x` releases.

## Disclaimer

**Experimental, independent, and at your own risk.** Scoville is not an official product of, and is not affiliated with, endorsed by, or certified by any company or project mentioned here (including OpenAI, Meta, Mistral, and the projects behind llama.cpp, Ollama, LM Studio, and vLLM). Brand names belong to their owners.

Provided **"as is"**, without warranty of any kind. See [LICENSE](LICENSE) for full MIT terms.

- **Model output may be wrong or unsafe** — verify important output.
- **You are responsible for compliance** — provider terms, data handling, quotas, costs, and applicable laws.
- **Keys and endpoints are your responsibility** — do not commit or leak secrets.
- **Local health checks are reachability checks**, not trust or safety guarantees.

Do not use Scoville for high-risk decisions without independent human review and appropriate safeguards.

## License

MIT License. See [LICENSE](LICENSE).

```text
Copyright (c) 2026 0xRavenBlack
```
