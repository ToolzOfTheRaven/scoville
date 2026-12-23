<p align="center">
  <img src="assets/logo.png" alt="Scoville" width="128" height="128">
</p>

<h1 align="center">Scoville</h1>

<p align="center">
  <strong>One API. Any OpenAI-compatible backend. Minimal integration friction.</strong>
</p>

---

**Scoville** is a Rust library that gives your application one common interface for AI inference against local and remote OpenAI-compatible servers.

It is designed for harnesses, agents, desktop apps, and backend services that need to support local model backends without wiring each server's quirks separately.

---

## Why Scoville

Most AI integrations start with one server and quickly grow into a tangle of request formats, auth quirks, and model-listing code.

Scoville provides a stable, harness-friendly abstraction:

- **One request/response model** for chat completions
- **Provider registry** with selectable default provider
- **Model discovery** per provider
- **Auth status/login hooks** for servers that need credentials
- **Built-in adapter** for any OpenAI-compatible server, plus local backend profiles
- **Extensible traits** for custom or SDK-backed providers

## Features

- **Unified chat API** — send the same `ChatRequest` to any registered provider
- **Reasoning / chain-of-thought** — ask for a model's thinking with one `Reasoning` knob and stream it separately via `StreamEvent::ReasoningDelta` (`reasoning_content` / `reasoning_effort` on OpenAI-compatible servers); providers without a reasoning knob ignore the request
- **Built-in provider**
  - **OpenAI-compatible** (llama.cpp, Strata, Ollama, LM Studio, vLLM, proxies)
- **Honest degradation** — when a provider has to adapt a request, it says so through `ChatResponse::warnings()` instead of quietly doing something different from what was asked
- **Harness snapshot** — one serializable snapshot containing providers, models, and auth states
- **Cost estimation** — `Client::register_pricing` is the whole setup (local servers have no per-token price to report), and `Client::estimate_cost` prices each response from those rates: the response already carries its provider and model. Cache rates are applied when the provider reports them, `None` when nothing is registered for the pair
- **Context accounting** — `ContextGauge` takes the window your harness knows — it configured the local server — and the response's usage report, so no lookup table stands between a gauge and a measurement. Neither side invents a number: `None` when there is nothing measured
- **Auth primitives** — `auth_status`, `login`, `logout` where supported
- **Provider metadata** — capabilities, auth hints, base URL, display name
- **Typed errors** — configuration, auth, provider, HTTP, and unsupported-capability errors
- **Rust-first design** — async traits, `serde`-friendly types, `reqwest` + `rustls` for built-in HTTP

## Supported Providers

| Provider | Built-in | Auth | Notes |
|---|---:|---:|---|
| OpenAI-compatible | ✅ | Optional | Works with local/remote servers exposing `/v1/chat/completions` (e.g. llama.cpp, Strata, Ollama, LM Studio, vLLM). |

## Installation

Available on [crates.io](https://crates.io/crates/scoville). Run the following Cargo command in your project directory:

```bash
cargo add scoville
```

### Feature Flags

All features below are implemented; the second column indicates whether a feature is enabled by default or must be opted into.

| Feature | Enabled by default | Description |
|---|---|---|
| `native-providers` | Yes | Built-in HTTP provider (OpenAI-compatible). |
| `streaming` | Opt-in | SSE streaming (`Client::chat_stream`, SSE decoder). |
| `local` | Opt-in | Local backend profiles, health checks, readiness waiting, and localhost discovery (`LocalProfile`, `LocalBackend`, `discover_local_backends`). |
| `full` | Opt-in | Enables everything (`native-providers`, `streaming`, `local`). |

```toml
[dependencies]
scoville = { version = "0.1.8", features = ["full"] }
```

> **Version note:** `0.1.8` is a plain semver release. `scoville = "0.1"` matches any
> `0.1.x` (`^0.1` semantics), so the minor pin is enough — the exact pin above just
> names the version this README was written against.

## Quick Start

```rust,no_run
use scoville::{
    providers::{OpenAiCompatibleConfig, OpenAiCompatibleProvider},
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

// Strata (or any OpenAI-compatible server)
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

## Streaming (`streaming`)

Enable the `streaming` feature for SSE streaming from any OpenAI-compatible server. All providers emit the same [`StreamEvent`] enum: `ReasoningDelta`, `TextDelta`, `ToolCallDelta`, `Metadata`, `Done`, and `Error`.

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
        StreamEvent::Done { response } => println!("\n[{}]", response.usage.total_tokens.unwrap_or(0)),
        StreamEvent::Error { message } => eprintln!("stream error: {message}"),
        _ => {}
    }
}
# Ok(()) }
```

### Reasoning / chain-of-thought

Reasoning-capable models think before they answer. Scoville models that as a first-class
concept: attach a `Reasoning` request to ask for thinking, and the provider streams it as
`ReasoningDelta` events *ahead of* the answer, then reports the accumulated thought on
`ChatResponse::reasoning()`. Models without a reasoning knob simply ignore the request.

```rust,no_run
use futures_util::StreamExt;
use scoville::{Client, Reasoning, StreamEvent, types::{ChatRequest, Message}};

# async fn example(client: Client) -> scoville::Result<()> {
let request = ChatRequest::new(vec![Message::user("Prove √2 is irrational.")])
    // Effort levels map to `reasoning_effort` on OpenAI-compatible servers.
    // Use `Reasoning::budget(n)` to set an explicit token budget.
    .reasoning(Reasoning::high());

let mut stream = client.chat_stream(Some("llamacpp"), request).await?;
while let Some(event) = stream.next().await {
    match event? {
        // Chain-of-thought, rendered distinctly from the answer.
        StreamEvent::ReasoningDelta { delta } => print!("\x1b[2m{delta}\x1b[0m"),
        StreamEvent::TextDelta { delta } => print!("{delta}"),
        StreamEvent::Done { response } => {
            if let Some(thought) = response.reasoning() {
                eprintln!("\n[thought: {thought}]");
            }
        }
        _ => {}
    }
}
# Ok(()) }
```

The `streaming` module also exports `SseDecoder`, `SseEvent`, and `sse_events` if you need to consume SSE streams directly.

## Local Backends (`local`)

Enable the `local` feature for ready-to-use profiles for llama.cpp, Strata, Ollama, LM Studio, and vLLM, plus health checks and discovery.

```rust,no_run
use scoville::{
    Client,
    providers::{LocalBackend, LocalProfile, discover_local_ready},
    types::{ChatRequest, Message},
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
    .chat(Some("llamacpp"), ChatRequest::new(vec![Message::user("Hello")]))
    .await?;
println!("{}", response.text());

// Or discover which known local backends are currently healthy.
let ready = discover_local_ready().await;
println!("ready local backends: {}", ready.len());
# Ok(()) }
```

## Auth & Login Flow

Scoville exposes auth information in a provider-agnostic way so harnesses can render settings/login UI consistently. Servers that need an API key report how to supply one; servers that do not report `none`.

```rust,no_run
use scoville::{Client, LoginOptions};

# async fn example(client: Client) -> scoville::Result<()> {
let status = client.auth_status("llamacpp").await?;
println!("state: {:?}, message: {:?}", status.state, status.message);

let action = client.login("llamacpp", LoginOptions::default()).await?;
println!("{}", serde_json::to_string_pretty(&action)?);
# Ok(()) }
```

Possible login actions include:
- `instruction` (e.g. set an environment variable or an `Authorization` header)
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

## Cost estimation

`Client::estimate_cost` prices a response from rates you registered with
`Client::register_pricing` — the whole setup, because a local server has no
per-token price to report. A response already carries the provider and model it
came back from, so there is nothing to name at the call site. Rates are USD per
million tokens, including cache rates and long-context price tiers where your
registration carries them.

```rust,no_run
# async fn example(client: &mut scoville::Client) -> scoville::Result<()> {
use scoville::ModelPricing;

// Price a local model however you like — a proxy's negotiated rate, or the
// electricity cost of your GPU. Registered rates are the only source.
client.register_pricing(
    "llamacpp",
    "local-model",
    ModelPricing::new(0.30, 3.75),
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
    println!(
        "input ${:.4}  output ${:.4}  cache read ${:.4}  total {cost}",
        cost.input,
        cost.output,
        cost.cache_read,
    );
}
# Ok(()) }
```

`Client::resolve_pricing` reports the registered rates for a provider/model
pair, so a UI can show what a call would cost before it spends anything.

Responses carry cache buckets when the provider reports them (OpenAI-compatible
`prompt_tokens_details.cached_tokens` — split out of `prompt_tokens` so the
buckets never double-count). Models with no registered pricing, and tokenless
responses, yield `None`, never a guessed number. For offline math,
`scoville::calculate_cost` works on any `ModelPricing` + `Usage` pair.

Streaming requests ask for the final `usage` chunk (`stream_options.include_usage`),
so a streamed call carries tokens and prices like any other. A server that
rejects the field can opt out with `OpenAiCompatibleConfig::without_stream_usage`;
streamed calls then report no tokens and cost `None`.

### When there is no number

`None` covers two different situations, and `Client::cost_gap` tells them apart —
one is a registration gap worth filing, the other is a provider staying quiet:

```rust,no_run
# fn report(client: &scoville::Client, resp: &scoville::ChatResponse) {
use scoville::CostGap;

match client.estimate_cost(resp) {
    Some(cost) => println!("{cost}"),
    None => match client.cost_gap(resp) {
        Some(CostGap::UnpricedModel { provider, model }) =>
            println!("no price for {provider}/{model}"),
        Some(CostGap::NoTokensReported) => println!("provider reported no tokens"),
        None => {}
    },
}
# }
```

### Running total

`UsageCost` adds bucket by bucket, and `CostLedger` keeps a session sum beside
the count of calls it could *not* price — a total that quietly skips half a
session is worse than no total:

```rust,no_run
# fn session(client: &scoville::Client, responses: &[scoville::ChatResponse]) -> String {
use scoville::CostLedger;

let mut ledger = CostLedger::default();
for resp in responses {
    ledger.record(client.estimate_cost(resp));
}
format!("${:.4} over {} calls ({} unpriced)", ledger.total(), ledger.priced_calls(), ledger.unpriced_calls())
# }
```

### Context window

Scoville ships no table of context windows, and it should not: a local server's
window is whatever you configured it to be. `ContextGauge` takes that window
from you and the response's usage report, and answers how full the conversation
is:

```rust,no_run
# fn between_turns(window: u32, resp: &scoville::ChatResponse) -> Option<String> {
use scoville::types::ContextGauge;
let gauge = ContextGauge::new(window, &resp.usage)?;
if !gauge.fits(4_000) {
    return Some(format!("{}% full, {} left", (gauge.fraction() * 100.0) as u32, gauge.remaining()));
}
None
# }
```

`used` is the whole prompt the provider read, cache hits included — `Usage` keeps
the buckets separate by convention, so `Usage::input_tokens` adds them back. A
gauge built from `prompt_tokens` alone would understate a mostly-cached prompt by
most of its size, which is exactly the prompt you were worried about running out
of room. The reply is *not* counted, since it has not been sent yet;
`room_for(reserve)` is how a caller holds space back for the answer it wants.

Degradation matches the cost side: `None` for a zero window, and `None` for a
response that reported no input tokens. A gauge reading 0% after a silent report
would be a number nobody measured. Overshooting the window clamps to 100% rather
than reading 140%.

`list_models` passes each backend's listing through untouched — a model listed
without a window keeps it blank, because filling it in would only be guessing.

## Custom Provider / SDK Adapter

Implement `InferenceProvider` (and optionally `AuthProvider`) to integrate any backend or official SDK, then register it like any built-in provider.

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

// Register it like any built-in provider:
let mut client = Client::new();
client.register_provider(MyProvider);
```

## Architecture

Scoville is intentionally small and modular:

- `types` — unified request/response/model/auth/stream-event data structures
- `provider` — core traits (`InferenceProvider`, `AuthProvider`)
- `providers::*` — built-in provider adapters, shared HTTP plumbing, and local profiles
- `streaming` — SSE decoder and shared streaming primitives (`streaming` feature)
- `client` — provider registry, routing, streaming, and harness snapshot helpers
- `error` — typed error surface

This keeps the core API stable while allowing provider-specific implementations (including SDK-based adapters) to evolve independently.

## Design Notes

- **HTTP-first built-ins:** the built-in provider uses a direct HTTP API for predictable behavior and low dependency overhead.
- **Provider-specific passthrough:** use `ChatRequest.extra` for backend-specific fields when needed.
- **Streaming:** SSE streaming is implemented for the built-in HTTP provider (`streaming` feature) and unified through `StreamEvent`; custom providers can implement `InferenceProvider::chat_stream`.

## Development

### Run tests

```bash
cargo test                 # default features
cargo test --all-features  # streaming and local integration tests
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

- unified chat requests/responses and SSE streaming
- provider registry and routing
- model listing
- auth status/login primitives
- local backend profiles, health checks, and discovery
- an OpenAI-compatible provider adapter for local and remote servers

Contributions and adapters for additional providers/SDKs are welcome.

## Disclaimer

### Experimental, independent, and at your own risk

Scoville is an **experimental**, **independent** project. It is not an official
product of, and is not affiliated with, endorsed by, or certified by any company
or project mentioned anywhere in this repository or its documentation —
including OpenAI, Meta, Mistral, and the projects behind llama.cpp, Ollama,
LM Studio, and vLLM. All product and brand names are the property of their
respective owners and appear for identification purposes only.

Scoville is provided **"as is", without warranty of any kind, express or
implied** — see the [LICENSE](LICENSE) file for the full MIT terms.

- **No guarantees.** I make no guarantee that anything in this library works,
  works correctly, works reliably, or works at all. Features may be incomplete,
  change without notice, or be removed entirely. The API may break between any
  two versions, including patch releases.
- **No liability.** I am not liable for any damages, losses, or claims arising
  from, or resulting from, the use of this library — including direct, indirect,
  incidental, special, consequential, or punitive damages, loss of data, loss of
  profits, provider charges, or business interruption — whether in an action of
  contract, tort, or otherwise.
- **Use at your own risk.** You use Scoville entirely at your own risk, and you
  assume the whole of any resulting cost, damage, or loss.

Scoville is a client library. It forwards requests to third-party AI providers
and local inference servers, and it returns whatever those services return.

- **Model output is not guaranteed to be accurate, safe, or appropriate.**
  Language models hallucinate, misquote, and produce confidently wrong answers.
  Verify anything important against a primary source.
- **Not professional advice.** Output from Scoville is not medical, legal,
  financial, security, or any other professional advice, and must not be used
  as a substitute for a qualified professional.
- **You own your compliance.** You are responsible for the terms of service, use
  policies, rate limits, and data-handling rules of every server you connect
  to, and for the laws and regulations that apply where you use this software.
- **Credentials are yours to protect.** Any API keys you configure for a server
  are yours to protect. Do not commit them, log them, or forward them to
  untrusted endpoints.
- **Local backends are unverified by default.** Profiles for llama.cpp, Strata,
  Ollama, LM Studio, and vLLM probe services you run yourself. Health checks and
  discovery confirm reachability, not correctness, safety, or trustworthiness of
  a model or its weights.
- **Costs are yours.** Requests you send may be billed by the provider. Review
  your own quotas and spending limits.

Do not use Scoville in high-risk contexts — including medical diagnosis,
legal determinations, financial or employment decisions, critical
infrastructure, or any situation where a failure could cause harm — without
independent human review and appropriate safeguards.

## License

Licensed under the MIT License. See [LICENSE](LICENSE) for details.

```text
Copyright (c) 2026 0xRavenBlack
```

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND.
