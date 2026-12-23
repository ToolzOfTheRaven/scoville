<p align="center">
  <img src="assets/logo.png" alt="Scoville" width="128" height="128">
</p>

<h1 align="center">Scoville</h1>

<p align="center">
  <strong>One API. Multiple providers. Minimal integration friction.</strong>
</p>

---

**Scoville** is a Rust library that gives your application one common interface for AI inference across cloud and local providers.

It is designed for harnesses, agents, desktop apps, and backend services that need to support multiple model backends without wiring each provider SDK separately.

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
- **Reasoning / chain-of-thought** — ask for a model's thinking with one `Reasoning` knob and stream it separately via `StreamEvent::ReasoningDelta` (Anthropic extended thinking + OpenAI-compatible `reasoning_content`/`reasoning_effort`); signed `ThinkingBlock`s can be captured and replayed across turns via `Message::with_thinking_blocks`
- **Built-in providers**
  - **OpenAI-compatible** (llama.cpp, Strata, Ollama, LM Studio, vLLM, proxies)
  - **Anthropic** (Messages API — API key or Claude Code CLI OAuth)
  - **OpenRouter** (chat + model listing + attribution headers)
  - **GitHub Copilot** (CLI login with token exchange, OpenAI-compatible proxy mode, plus an adapter hook for native SDK integration)
- **CLI-driven login** — import credentials from `claude auth login` / `copilot login` instead of pasting tokens by hand
- **Browser OAuth (PKCE)** — sign in to Anthropic without the `claude` CLI, or use Copilot's GitHub device flow: Scoville hands you the verification URL to display and completes the token exchange in the background
- **Honest degradation** — when a provider has to adapt a request (drop `temperature` under extended thinking, clamp a thinking budget, truncate stop sequences), it says so through `ChatResponse::warnings()` instead of quietly doing something different from what was asked
- **Harness snapshot** — one serializable snapshot containing providers, models, and auth states
- **Cost estimation** — a built-in price catalog for the built-in providers (512 models across Anthropic, OpenRouter, Copilot, OpenAI) means `Client::estimate_cost` works with no setup: the response already carries its provider and model. Cache rates and long-context tiers are applied when known, `None` when nothing covers the pair
- **Context accounting** — the same catalog publishes context limits, so `Client::context_gauge` reports how full a conversation is and `list_models` fills in windows a backend left blank. Neither invents a number: `None` when the source publishes nothing
- **Auth primitives** — `auth_status`, `login`, `logout` where supported
- **Provider metadata** — capabilities, auth hints, base URL, display name
- **Typed errors** — configuration, auth, provider, HTTP, and unsupported-capability errors
- **Rust-first design** — async traits, `serde`-friendly types, `reqwest` + `rustls` for built-in HTTP providers

## Supported Providers

| Provider | Built-in | Auth | Notes |
|---|---:|---:|---|
| OpenAI-compatible | ✅ | Optional | Works with local/remote servers exposing `/v1/chat/completions` (e.g. llama.cpp, Strata, Ollama, LM Studio, vLLM). |
| Anthropic | ✅ | API key, CLI, or browser | `ANTHROPIC_API_KEY`, OAuth credentials imported from the Claude Code CLI (`claude auth login`), or a PKCE browser login when no CLI is installed. |
| OpenRouter | ✅ | API key | Uses `OPENROUTER_API_KEY`; supports optional attribution headers (`HTTP-Referer`, `X-Title`). |
| GitHub Copilot | ✅ (CLI/proxy/hook) | CLI or proxy | Imports GitHub credentials from the Copilot CLI and exchanges them for Copilot session tokens. Proxy mode via an OpenAI-compatible endpoint; native JSON-RPC runtimes can be integrated by implementing `InferenceProvider`. |

## Installation

Available on [crates.io](https://crates.io/crates/scoville). Run the following Cargo command in your project directory:

```bash
cargo add scoville
```

### Feature Flags

All features below are implemented; the second column indicates whether a feature is enabled by default or must be opted into.

| Feature | Enabled by default | Description |
|---|---|---|
| `native-providers` | Yes | Built-in HTTP providers (OpenAI-compatible, Anthropic, OpenRouter, Copilot proxy). |
| `streaming` | Opt-in | SSE streaming (`Client::chat_stream`, SSE decoder, streaming for OpenAI-compatible + Anthropic + OpenRouter + Copilot proxy). |
| `local` | Opt-in | Local backend profiles, health checks, readiness waiting, and localhost discovery (`LocalProfile`, `LocalBackend`, `discover_local_backends`). |
| `copilot` | Opt-in | Native Copilot CLI detection and `CopilotSessionAdapter` wiring for `copilot-sdk` integrations. |
| `full` | Opt-in | Enables everything (`native-providers`, `streaming`, `local`, `copilot`). |

```toml
[dependencies]
scoville = { version = "0.1.0-alpha.6", features = ["full"] }
```

> **Alpha note:** `0.1.0-alpha.6` is a pre-release. Cargo never resolves pre-release
> versions implicitly, so `scoville = "0.1"` will **not** match it — you have to name
> the exact version as above (or pass `--precise` to `cargo add`). Once `0.1.0` lands,
> plain `"0.1"` works again.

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

### GitHub Copilot (CLI Login, Proxy, or Adapter Hook)

```rust,no_run
use scoville::{
    providers::{CopilotConfig, CopilotProvider},
    Client,
};

# fn example() -> scoville::Result<()> {
let mut client = Client::new();

// Option A: CLI mode (the default) — `copilot login`, then token exchange
let copilot_cli = CopilotProvider::new(CopilotConfig::default())?;
client.register_auth_provider(copilot_cli);

// Option B: OpenAI-compatible Copilot proxy
let copilot_proxy = CopilotProvider::new(CopilotConfig::openai_compatible(
    "http://localhost:3000/v1",
    Some("proxy-token".to_string()),
))?;
client.register_auth_provider(copilot_proxy);

// Option C: External/native mode (status + hints; native calls via your adapter)
// let copilot = CopilotProvider::new(CopilotConfig::external())?;
// client.register_auth_provider(copilot);
# Ok(()) }
```

> **Note:** Native GitHub Copilot integrations typically use a JSON-RPC runtime/SDK. Scoville keeps the common API stable and lets you plug in a native adapter by implementing `InferenceProvider`.

## Streaming (`streaming`)

Enable the `streaming` feature for SSE streaming across OpenAI-compatible providers (including local servers, OpenRouter, and Copilot proxy) and Anthropic's Messages API. All providers emit the same [`StreamEvent`] enum: `ReasoningDelta`, `TextDelta`, `ToolCallDelta`, `Metadata`, `Done`, and `Error`.

```rust,no_run
use futures_util::StreamExt;
use scoville::{Client, StreamEvent, types::{ChatRequest, Message}};

# async fn example(client: Client) -> scoville::Result<()> {
let mut stream = client
    .chat_stream(Some("anthropic"), ChatRequest::new(vec![Message::user("Hi")]))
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
`ChatResponse::reasoning()`. Providers without a reasoning knob simply ignore the request.

```rust,no_run
use futures_util::StreamExt;
use scoville::{Client, Reasoning, StreamEvent, types::{ChatRequest, Message}};

# async fn example(client: Client) -> scoville::Result<()> {
let request = ChatRequest::new(vec![Message::user("Prove √2 is irrational.")])
    // Effort levels map to `reasoning_effort` (OpenAI-compatible) or a token
    // budget (Anthropic). Use `Reasoning::budget(n)` to set an explicit budget.
    .reasoning(Reasoning::high());

let mut stream = client.chat_stream(Some("anthropic"), request).await?;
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

## Native Copilot Adapter (`copilot`)

Enable the `copilot` feature for Copilot CLI detection (`detect_copilot_cli`, `copilot_cli_version`) and a clean integration point for native JSON-RPC `copilot-sdk` sessions. Implement `CopilotSessionAdapter` around your SDK session and register it; Scoville handles the rest of the unified client surface.

```rust,no_run
use async_trait::async_trait;
use scoville::{
    Result,
    providers::{CopilotSessionAdapter, register_copilot_adapter},
    types::{ChatRequest, ChatResponse, FinishReason, Message, Usage},
};

struct MyCopilotSdkSession;

#[async_trait]
impl CopilotSessionAdapter for MyCopilotSdkSession {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        // Forward `request` to your copilot-sdk session here.
        Ok(ChatResponse {
            provider: "copilot".to_owned(),
            model: "copilot-native".to_owned(),
            message: Message::assistant("native copilot reply"),
            finish_reason: Some(FinishReason::Stop),
            usage: Usage::default(),
            raw: None,
        })
    }
}

# fn example(client: &mut scoville::Client) {
register_copilot_adapter(client, MyCopilotSdkSession);
# }
```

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

### CLI login (Claude Code and Copilot)

The Anthropic and Copilot providers can import credentials from their official CLIs, so users never paste a token by hand. `login` launches the CLI, waits for credentials to appear, and caches them for subsequent requests.

```rust,no_run
use scoville::{Client, LoginOptions};

# async fn example(client: Client) -> scoville::Result<()> {
let mut options = LoginOptions::default();
options.interactive = true; // inherit stdin so the user can answer CLI prompts
options.extra.insert("timeout_ms".into(), serde_json::json!(180_000));

// Spawns `claude auth login`, then imports ~/.claude/.credentials.json
client.login("anthropic", options.clone()).await?;
// Spawns `copilot login`, then exchanges the GitHub token for a Copilot session token
client.login("copilot", options).await?;
# Ok(()) }
```

Credential sources are checked in order; the first hit wins:

| Provider | Sources |
|---|---|
| Anthropic | configured API key → `ANTHROPIC_AUTH_TOKEN` → cached OAuth → `CLAUDE_CODE_OAUTH_TOKEN` → `~/.claude/.credentials.json` (or `CLAUDE_CONFIG_DIR` / `CLAUDE_CODE_CREDENTIALS_PATH`) → macOS Keychain |
| Copilot | `COPILOT_GITHUB_TOKEN` → `GH_TOKEN` → `GITHUB_TOKEN` → cached token → `~/.copilot/config.json` (or `COPILOT_HOME`) → `~/.config/github-copilot/{apps,hosts}.json` → macOS Keychain / `secret-tool` → `gh auth token` |

Set `spawn: false` in `LoginOptions::extra` to skip launching the CLI and import only credentials the user already has — useful for headless harnesses. Other supported keys: `login_args`, `email`, `sso`, `device_code`, `web_flow`, `console`, `host`, `poll_interval_ms`.

Expiry is handled for you: expired Claude OAuth tokens are refreshed automatically when a refresh token is available, and Anthropic reports `AuthState::Expired` (rather than failing silently) when they cannot be. Copilot session tokens are short-lived, so they are re-exchanged on demand instead of ever surfacing as expired.

`logout` clears the cached credential and signs the CLI out where a CLI is installed.

### Browser login (no CLI required)

Neither subscription provider needs its CLI installed. If `claude` is missing and the login is `interactive`, Anthropic's `login` runs a PKCE browser flow on its own: it returns a `LoginAction::DeviceCode` as soon as the verification URL is known — display that URL to the user — and the code is traded for tokens in a background task. The credential then appears in `auth_status`; a failed background login surfaces there as `login_error` instead of vanishing.

```rust,no_run
use scoville::{Client, LoginOptions};

# async fn example(client: Client) -> scoville::Result<()> {
let mut options = LoginOptions::default();
options.interactive = true; // required for the browser fallback
let action = client.login("anthropic", options).await?;
// Display the verification URL from `action`, then poll
// client.auth_status("anthropic") until the credential appears.
println!("{action:?}");
# Ok(()) }
```

Copilot's CLI login supports the GitHub device flow the same way — pass `web_flow: true` in `LoginOptions::extra` (the equivalent of `copilot login --web-flow`).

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

`Client::estimate_cost` needs no setup. A response already carries the provider
and model it came back from, so Scoville resolves the rates itself from a
built-in catalog covering the providers it implements — Anthropic, OpenRouter,
GitHub Copilot and OpenAI. Rates are USD per million tokens, including cache
rates and long-context price tiers where the source publishes them.

```rust,no_run
# async fn example(client: &scoville::Client) -> scoville::Result<()> {
use scoville::types::{ChatRequest, Message};

let resp = client
    .chat(
        Some("anthropic"),
        ChatRequest::new(vec![Message::user("Hello")]).model("claude-sonnet-4-5"),
    )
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

Register a price list to override a bundled rate — a negotiated price, a model
the catalog does not cover, or a local proxy. Registered pricing always wins.

```rust,no_run
# async fn example(client: &mut scoville::Client) -> scoville::Result<()> {
use scoville::ModelPricing;

client.register_pricing(
    "anthropic",
    "claude-sonnet-4-5",
    ModelPricing::new(3.0, 15.0).with_cache(0.30, 3.75),
);
# Ok(()) }
```

`Client::resolve_pricing` reports which supplied the rates (`registered` or
`catalog`), so a UI can be honest about where a number came from.

Responses carry cache buckets when the provider reports them (Anthropic
`cache_read_input_tokens` / `cache_creation_input_tokens`, OpenAI-compatible
`prompt_tokens_details.cached_tokens` — split out of `prompt_tokens` so the
buckets never double-count). Models no catalog covers, and tokenless responses,
yield `None`, never a guessed number. For offline math,
`scoville::calculate_cost` works on any `ModelPricing` + `Usage` pair.

Streaming requests ask for the final `usage` chunk (`stream_options.include_usage`),
so a streamed call carries tokens and prices like any other. A server that
rejects the field can opt out with `OpenAiCompatibleConfig::without_stream_usage`;
streamed calls then report no tokens and cost `None`.

### When there is no number

`None` covers two different situations, and `Client::cost_gap` tells them apart —
one is a catalog gap worth filing, the other is a provider staying quiet:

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

The catalog carries what the source publishes about a model beyond its rates: its
context window and output ceiling. `Client::model_limits` reads them for a pair,
and `Client::context_gauge` turns a response into a gauge — again with nothing to
name, because the response already carries its provider and model:

```rust,no_run
# fn between_turns(client: &scoville::Client, resp: &scoville::ChatResponse) -> Option<String> {
let gauge = client.context_gauge(resp)?;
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

Degradation matches the cost side: `None` for a model the catalog does not cover,
and `None` for a response that reported no input tokens. A gauge reading 0% after
a silent report would be a number nobody measured. Overshooting the published
window clamps to 100% rather than reading 140%.

`list_models` fills in `context_window` and `max_output_tokens` for models a
backend lists without them, so a picker has numbers to show. The provider's own
value always wins, and the rule is per field: a backend that publishes a window
but not a ceiling keeps its window and gets the catalog's ceiling.

### Where the prices come from

The rates in `src/prices.json` are derived from the pi-ai provider catalog, not
typed by hand — the file records its `source`, `pi_version` and `generated_at`,
so you can always tell how current it is. Context limits come from the same
snapshot.

Only chat models with a published cost are included. Image and classifier models
are skipped because Scoville does chat calls, and router aliases (`openrouter/auto`,
`openrouter/fusion`, …) are skipped because their price depends on the model they
dispatch to — a zero there would call a paid call free. Genuinely free models
keep their real zero. Local backends (llama.cpp, Ollama, vLLM, …) are absent for
the same reason: there is no per-token price to report.

Model ids are matched exactly first. Normalization (case, `~`, release dates) is
only a fallback, and only when every entry it matches agrees — dated snapshots do
not always share their base model's rate, and not always its window either.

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
- `providers::*` — built-in provider adapters, shared HTTP plumbing, local profiles, and native Copilot adapter wiring
- `streaming` — SSE decoder and shared streaming primitives (`streaming` feature)
- `client` — provider registry, routing, streaming, and harness snapshot helpers
- `cli_auth` — shared CLI/credential helpers: exec discovery, login polling, secret probing
- `oauth` — browser OAuth (PKCE) for subscription providers (`native-providers` feature)
- `error` — typed error surface

This keeps the core API stable while allowing provider-specific implementations (including SDK-based adapters) to evolve independently.

## Design Notes

- **HTTP-first built-ins:** built-in providers use direct HTTP APIs for predictable behavior and low dependency overhead.
- **Provider-specific passthrough:** use `ChatRequest.extra` for backend-specific fields when needed.
- **Copilot native mode:** exposed as a proxy path plus a `CopilotSessionAdapter` bridge (`copilot` feature) because the native runtime is JSON-RPC-oriented.
- **Streaming:** SSE streaming is implemented for built-in HTTP providers (`streaming` feature) and unified through `StreamEvent`; custom providers can implement `InferenceProvider::chat_stream`.

## Development

### Run tests

```bash
cargo test                 # default features
cargo test --all-features  # streaming, local, and copilot integration tests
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
- local + cloud provider adapters and native Copilot adapter wiring

Contributions and adapters for additional providers/SDKs are welcome.

## Disclaimer

### Experimental, independent, and at your own risk

Scoville is an **experimental**, **independent** project. It is not an official
product of, and is not affiliated with, endorsed by, or certified by any company
mentioned anywhere in this repository or its documentation — including
Anthropic, OpenAI, GitHub, OpenRouter, Meta, and Mistral. All product and brand
names are the property of their respective owners and appear for identification
purposes only.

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
  policies, rate limits, and data-handling rules of every provider you connect
  to, and for the laws and regulations that apply where you use this software.
- **Credentials are yours to protect.** Scoville reads API keys from the
  environment and credentials from local CLI config files. Do not commit them,
  log them, or forward them to untrusted endpoints.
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
