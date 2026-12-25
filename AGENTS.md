# AGENTS.md

Guidance for AI coding agents (and humans) working on **Scoville**.
Read this before touching anything. It describes what the code actually does,
not what it ideally should do.

---

## 1. What this crate is

`scoville` — a Rust library that exposes **one** chat API over local AI inference
backends (llama.cpp / Ollama / LM Studio / vLLM / Strata, and any
OpenAI-compatible endpoint).

It is a **library, not a binary**. There is no `main.rs`. The consumer is an
existing "harness" that registers providers and sends a `ChatRequest`.

- Edition **2024** (modern Rust — the toolchain must support edition 2024)
- Async runtime: **tokio**, but the crate never spawns a runtime itself. Only
  `#[cfg(test)]` / examples / integration tests do.
- TLS: **rustls**, never native-openssl. Do not change this.

---

## 2. Repo map

Workspace (Cargo resolver v2). The published crate is **`scoville`** (`crates/api`);
internal layers are separate crates.

```
Cargo.toml                 workspace manifest + shared deps/metadata
README.md                  user-facing docs; keep in sync when API changes
CHANGELOG.md               local-only session artifact (gitignored); release notes carry history
examples/basic.rs          required-features = ["native-providers"] (wired from crates/api)
examples/features.rs       required-features = ["full"]
crates/
  domain/                  pure value objects, ports, business rules (no HTTP/runtime)
    src/
      lib.rs
      auth.rs              AuthStatus/LoginAction/ProviderInfo
      chat.rs              ChatRequest/Response/Message/StreamEvent/ModelInfo/...
      context.rs           ContextGauge/ModelLimits (re-exported)
      cost.rs              ModelPricing/PriceTier/UsageCost/calculate_cost/CostGap/CostLedger
      error.rs             Error/Result
      port.rs              InferenceProvider/AuthProvider + EventStream alias
  application/             use-case orchestration over domain ports
    src/
      lib.rs
      client.rs            Client registry, routing, harness_snapshot, cost resolution
  infrastructure/          adapters implementing domain ports
    src/
      lib.rs
      error.rs             HTTP/body/error mapping -> domain::Error
      redact.rs            redacted_debug! macro for credential-bearing types (private)
      streaming.rs         SSE decoder + sse_events (feature = streaming)
      providers/
        mod.rs             re-exports, cfg gates
        http.rs            shared HTTP plumbing: client builder, URL joining (/v1 dedup), headers, SSE preamble
        openai_compatible.rs  the workhorse — OpenAI-compatible chat completions
        local.rs           feature = local; profiles, health checks, discovery
  api/                     stable public facade crate published as `scoville`
    src/
      lib.rs               crate docs + re-exports + backward-compatible module paths
      client_facade.rs     thin facade over application::Client (+ register_local convenience)
 tests/
  common/mod.rs            shared hand-rolled TCP servers (spawn_json_server/spawn_raw_server/spawn_sequence_server, sse)
  integration_http.rs      required-features = ["native-providers"]
  integration_streaming.rs required-features = ["streaming"]
  integration_local.rs     required-features = ["local"]
```

---

## 3. Commands

```bash
cargo fmt                      # MUST pass; CI-clean today
cargo fmt --check
cargo clippy --all-features --all-targets   # 0 warnings today — keep it that way
cargo doc --no-deps --all-features          # 0 rustdoc warnings (broken intra-doc links)
cargo test                     # default features
cargo test --all-features      # everything, including the README doctests
cargo run --example basic
```

The README's `rust` blocks are compiled as doctests: `crates/api/src/lib.rs` pulls
the repo-root README in with
`#[cfg(doctest)] #[doc = include_str!("../../../README.md")] pub struct ReadmeExamples;`,
gated on the features the examples reach for (`native-providers`, `streaming`,
`local`), so only `--all-features` checks them. Editing a README
example is therefore an API change — a snippet that stops compiling fails
`cargo test --all-features`. The item is `cfg(doctest)`, so it never reaches the
published docs.

### The feature matrix (do this before you claim something builds)

```bash
for f in "" "--no-default-features" \
         "--no-default-features --features streaming" \
         "--no-default-features --features local" \
         "--no-default-features --features native-providers,streaming" \
         "--all-features"; do
  cargo check $f --all-targets || echo "FAILED: $f"
done
```

**Why this matters:** a feature can compile only because a transitive dependency
happens to enable it. Declaring `--all-features` and `cargo test` alone will not
catch that. Always check `--no-default-features` combinations.

### Feature flags

Feature flags are defined on the published facade crate (`crates/api/Cargo.toml`)
and forwarded to internal crates as needed.

| Flag | Implies | Gates |
|---|---|---|
| `native-providers` | — (default) | reqwest-backed adapters: `crates/infrastructure/src/providers/{http,openai_compatible}.rs` |
| `streaming` | `native-providers` | SSE, `Client::chat_stream`, `InferenceProvider::chat_stream`, `crates/infrastructure/src/streaming.rs` |
| `local` | `native-providers` | `LocalProfile`, health checks, discovery (`crates/infrastructure/src/providers/local.rs`) |
| `full` | all of the above | convenience |

Rules when editing:

- Every provider module sits behind `native-providers` (or `full`) at the
  infrastructure layer and is re-exported through `crates/api` only when that
  feature is enabled.
- A new provider module must be wired in `crates/infrastructure/src/providers/mod.rs`,
  exported by `crates/infrastructure/src/lib.rs` as appropriate, and re-exported by
  `crates/api/src/lib.rs` (the stable facade) when it is part of the public API.
- New `[[example]]` / `[[test]]` targets need `required-features` set in
  `crates/api/Cargo.toml`, or they break the `--no-default-features` build. See §7.

---

## 4. The core contract

Everything hangs off two traits in `crates/domain/src/port.rs` (re-exported by
`crates/api` as `InferenceProvider` / `AuthProvider`).

```rust
#[async_trait]
pub trait InferenceProvider: Send + Sync {
    fn id(&self) -> &str;                       // stable, lowercase, e.g. "llamacpp"
    fn display_name(&self) -> &str;             // default: id()
    fn info(&self) -> ProviderInfo;             // default: empty metadata
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;
    async fn chat(&self, req: ChatRequest) -> Result<ChatResponse>;
    #[cfg(feature = "streaming")]
    async fn chat_stream(&self, _req: ChatRequest) -> Result<EventStream>; // default: Unsupported
}

#[async_trait]
pub trait AuthProvider: Send + Sync {
    async fn auth_status(&self) -> Result<AuthStatus>;
    async fn login(&self, _options: LoginOptions) -> Result<LoginAction>;
    async fn logout(&self) -> Result<()>;       // default: Unsupported
}
```

**Design principle: degrade honestly.** Optional capabilities have a default
implementation returning `Error::Unsupported(...)`. Never invent a capability a
provider does not have. A provider that cannot enumerate models returns an empty
`Vec`, not an error.

`Client` (application layer, re-exported by the facade) holds parallel maps
keyed by provider id: `providers: BTreeMap<String, Arc<dyn InferenceProvider>>`,
`auth: BTreeMap<String, Arc<dyn AuthProvider>>`, and
`pricing: BTreeMap<String, BTreeMap<String, ModelPricing>>`, plus an optional
`default_provider`. Register with `register_provider` (inference only) or
`register_auth_provider` (both), and register rates with `register_pricing`.
The **first registered provider becomes the default**; `set_default_provider`
overrides it and errors with `ProviderNotFound` on an unknown id.

**Context-window accounting (harness-driven).** `Usage::input_tokens()` is
`prompt + cache_read + cache_write` — the tokens occupying the context window
for one call. `ChatRequest::context_window(tokens)` lets a harness declare the
configured window; it is metadata only and is never sent to providers. When
streaming, `StreamEvent::ContextUsage { usage, context_window }` reports that
usage alongside the existing raw `StreamEvent::Metadata`; its `context_window`
is the request's declared window, falling back to the provider's configured
window (`OpenAiCompatibleConfig::context_window`), and is `None` only when
neither is set. Scoville never guesses window sizes — it reads advertised or
configured values — and keeps no session state; `ContextGauge::new(window,
&usage)` and conversation trimming belong to the harness.

---

## 5. Conventions (follow these or the crate gets ugly fast)

**Types**
- All public types derive `Debug, Clone, PartialEq, Serialize, Deserialize`.
- Enums: `#[serde(rename_all = "snake_case")]`, or `#[serde(tag = "type")]` for
  internally-tagged unions (`ContentPart`, `LoginAction`, `StreamEvent`,
  `ResponseFormat`).
- Optional fields: `#[serde(skip_serializing_if = "Option::is_none")]`.
- Collections: `#[serde(default, skip_serializing_if = "Vec::is_empty")]`.
- Maps are `BTreeMap`, never `HashMap` — deterministic output matters for tests
  and harness snapshots.
- Every struct that may carry provider-specific data gets a `raw:
  Option<serde_json::Value>` field so nothing is silently dropped.

**Builders**
- Config types use consuming builders: `pub fn with_api_key(mut self, ...) -> Self`.
- Request types use consuming builders too: `ChatRequest::new(msgs).model("x").temperature(0.2)`.
- `Client::register_*` returns `&mut Self` for chaining.

**Errors**
- Never `panic!`, never `unwrap()` in library code paths. `unwrap`/`expect` are
  fine in tests and examples only.
- Map HTTP failures into the typed enum: `Error::Provider{id, status, message}`
  via the `Error::provider(...)` helper, `Error::Auth`, `Error::Config`,
  `Error::Unsupported`, `Error::Timeout`.
- Provider-specific error JSON should be parsed into a readable message via
  the shared `error::error_from_response` (checks the status *first*, reads the
  body under `MAX_ERROR_BODY_BYTES`) plus a per-provider message extractor
  (a closure over the provider's error JSON keys) — do not surface a raw
  status code to the harness.
- New wire providers build on `providers::http` (client builder, URL joining
  with `/v1` dedup, validated headers, SSE post-and-stream preamble) instead of
  growing per-provider copies.
- Credential-bearing types redact through the `redacted_debug!` macro
  (`src/redact.rs`) — the secret/non-secret split is an explicit per-field
  marker, not a hand-maintained `Debug` impl.

**Async**
- `#[async_trait]` on trait impls; keep providers `Send + Sync`.
- Timeouts are explicit (`Duration` args, `tokio::time::timeout`). No unbounded
  waits. See `DEFAULT_PROBE_TIMEOUT_MS` / `DEFAULT_POLL_INTERVAL_MS` in `local.rs`.

**Docs**
- Public items get `///` docs. `crates/api/src/lib.rs` carries the crate-level docs
  and the README doctest hook — if you change the public API, update it, because
  `cargo test --all-features` compiles README doctests.

---

## 6. Adding a provider — checklist

1. New file `crates/infrastructure/src/providers/<name>.rs`.
2. `<Name>Config` with `Default` + `with_*` builders + `from_env()` if it reads env vars.
3. `<Name>Provider` struct; implement `InferenceProvider` (and `AuthProvider`
   when it has credentials) from `scoville_domain`.
4. `id()` returns a stable lowercase string — it is the registry key and shows up
   in `HarnessSnapshot`. Changing it is a breaking change.
5. Separate the wire format from the unified types: a `build_*_body()` that goes
   `ChatRequest -> serde_json::Value`, and a `parse_*_response()` that goes back.
   Keep them as free functions where possible so they are unit-testable.
6. Build on the shared `providers::http` plumbing (client builder, URL joining,
   validated headers, `error_from_response`) instead of per-provider copies, and
   redact any credential field with `redacted_debug!`.
7. Handle `Content::Text` **and** `Content::Parts` on the way in, and system
   messages separately if the API demands it.
8. Unknown/provider-specific request fields go through `ChatRequest.extra`, not a
   new field on `ChatRequest`.
9. Implement `chat_stream` only if the API streams; otherwise leave the default.
10. Gate/export the module in `crates/infrastructure/src/providers/mod.rs` and
    `crates/infrastructure/src/lib.rs`; re-export through `crates/api/src/lib.rs`
    when it is public API. Add a feature flag only when the capability needs one.
11. Add integration tests in `tests/` (reuse the shared servers in
    `tests/common/mod.rs`) and a row to the README provider table.

---

## 7. Testing conventions

- **Unit tests** live in `#[cfg(test)] mod tests` inside the source file. They
  test pure logic: pricing math, header construction, SSE decoding, JSON
  mapping, wire-format round-trips.
- **Integration tests** in `tests/` spin up a **hand-rolled TCP server** on
  `127.0.0.1:0` (the shared `spawn_json_server` / `spawn_raw_server` /
  `spawn_sequence_server` / `sse` helpers in `tests/common/mod.rs`) that
  captures the request and returns a canned response. This is deliberate: **no `wiremock`, no `mockall`, no mock crates.**
  Keep it that way — it keeps the dependency tree small and lets tests assert on
  the exact bytes/headers sent.
- Prefer asserting on the **captured request** (headers, path, body) — that is
  how provider wire-format regressions get caught.
- Tests that need a feature flag must be declared with `required-features` in
  `crates/api/Cargo.toml` (the facade crate owns example/test target wiring).

### Invariants (do not reintroduce)

- **Every `[[example]]` / `[[test]]` target touching feature-gated items declares
  its `required-features`.** Verify with the §3 matrix — it uses `--all-targets`,
  which is what compiles examples and tests at all; a bare
  `cargo build --no-default-features` will *not* catch this.
- **No dependency without a call site.** If instrumentation comes back, add
  `tracing` in the same commit as its first `tracing::` call — not before.
- **`SseDecoder` buffers `Vec<u8>`, not `String`.** Chunk boundaries fall where
  the TCP stack stopped, so per-chunk decoding turns one split multi-byte
  character into two `U+FFFD`. Newlines are ASCII, so a character never straddles
  a line: buffer bytes, decode complete lines. `push(&str)` still exists and
  forwards to `push_bytes` — do not remove it — but a byte stream must call
  `push_bytes`. Lone `\r` line endings are accepted.
- **Check the status *before* parsing the body.** Parsing first turns a 502 HTML
  page into an opaque JSON parse error and throws away the status — the exact
  case where the status is the diagnosis. All non-success paths go through
  `error::error_from_response`, which reads the body under
  `MAX_ERROR_BODY_BYTES` (64 KiB) using `Response::chunk`.
- **`Error::Http` carries a stable `String`, not a `reqwest::Error`** — the
  variant reads the same across every transport; domain has no reqwest
  dependency, so infrastructure maps reqwest errors through
  `providers::http::map_reqwest`.
- **Feature-gated code and dependencies stay feature-gated.** Tests behind
  `streaming` or `local` are invisible to a default `cargo test` — run
  `cargo test --all-features` before believing a change is verified. Deps used
  only by gated modules (e.g. `scoville-domain`, `serde`, `serde_json`,
  `async-trait` in `crates/infrastructure`) must be optional and enabled via
  `dep:` in the feature that compiles those modules, or cargo's
  `unused_dependencies` lint warns under `--no-default-features` combinations.
- **URL joining owns the `/v1` dedup** in `providers::http`; never
  string-concatenate provider base URLs by hand.
- **No placeholder tool calls on index gaps.** OpenAI-compatible streams key
  tool calls by index and skip holes.
- **The `stream_options` retry stays one-shot and usage-blind.** `chat_stream`
  retries exactly once, without `stream_options`, when a strict endpoint
  rejects the injected field (`is_stream_options_rejection`: 4xx +
  field-complaint phrase). The retry emits no `ContextUsage` — never invent
  usage. `parse_usage` reads the preference chains (`PROMPT_TOKEN_KEYS`,
  `COMPLETION_TOKEN_KEYS`, `TOTAL_TOKEN_KEYS`, `CACHE_READ_KEYS`,
  `CACHE_WRITE_KEYS`) so Anthropic/Ollama/vLLM spellings emit typed usage, and
  a `"usage": null` chunk never clobbers a captured report.
- **If credential persistence ever returns**, write refreshed credentials
  atomically at 0600 — a crash mid-write must not leave a half-written or
  world-readable file.
- **`CHANGELOG.md` is local-only** (gitignored). The GitHub release notes carry
  the history; do not commit it back, and do not assume it ships in the tarball
  (see §10).

---

## 8. Do not

- Do not add a `main.rs` or turn this into a CLI. It is a library.
- Do not swap rustls for openssl, or tokio for async-std.
- Do not add heavy dependencies (mock frameworks, full SDK crates). The whole
  point is HTTP-first, low-dependency built-ins. Third-party SDKs are integrated
  *by the user* through `InferenceProvider`.
- Do not collapse `Content::Parts` into text, or drop `raw` payloads.
- Do not rename provider `id()`s or public type names without calling it a
  breaking change.
- Do not decode SSE per HTTP chunk. The decoder owns a byte buffer for a reason
  (§7, alpha.3); per-chunk `String::from_utf8_lossy` corrupts split characters.
- Do not bypass `providers::http` with per-provider client builders, URL
  joining, or header construction — the shared plumbing exists so wire-format
  fixes land once.
- Do not hand-write `Debug` for credential-bearing types; use `redacted_debug!`
  so the secret/non-secret split stays an explicit per-field marker.
- Do not leave the feature matrix red.
- Do not price a model you have no rate for. An unregistered model must cost
  `None` (a `CostGap::UnpricedModel`), never `$0` — that is exactly why
  `resolve_pricing` returns `Option` and estimation degrades honestly.

---

## 9. Where to look first, by task

| Task | Start here |
|---|---|
| New provider | `crates/infrastructure/src/providers/openai_compatible.rs` (simplest full example) |
| Streaming behaviour | `crates/infrastructure/src/streaming.rs`, then `openai_compatible.rs::stream_response` |
| Auth / login flow | `crates/domain/src/port.rs` + `crates/domain/src/auth.rs`, then `openai_compatible.rs::auth_status` (the only impl) |
| Local server discovery | `crates/infrastructure/src/providers/local.rs` |
| Public API change | `crates/api/src/lib.rs` re-exports + README + doctest (README blocks are compiled — see §3) |
| Client/registry behavior | `crates/application/src/client.rs` (logic) and `crates/api/src/client_facade.rs` (facade) |
| Prices / cost estimation | `crates/domain/src/cost.rs` (math), `crates/application/src/client.rs::register_pricing` / `resolve_pricing` |
| Context limits / window gauge / usage events | `crates/domain/src/chat.rs` (`ModelLimits`, `ContextGauge::new`, `Usage::input_tokens`, `ChatRequest::context_window`, `StreamEvent::ContextUsage`, `ModelInfo::from_list_entry` + `CONTEXT_WINDOW_PATHS`), then `openai_compatible.rs::stream_response` — the request window wins; `OpenAiCompatibleConfig::context_window` is the provider-level fallback |
| Wire-format bug | the `build_*_body` / `parse_*_response` fns + `crates/infrastructure/src/providers/http.rs`, then `tests/common/mod.rs` |
| Feature-flag breakage | workspace `Cargo.toml`, `crates/api/Cargo.toml`, and the matrix in §3 |
| Cutting a release | §10 below |

---

## 10. Releasing

Run these in order. Skipping step 3 is how a release ships broken.

1. **Bump `version`** in the workspace `Cargo.toml` (`[workspace.package]`)
   and the workspace dependency entries, then update `Cargo.lock` and the
   README install snippet. Plain `X.Y.Z` — no pre-release suffixes. For `0.x`,
   `scoville = "0.2"` matches any `0.2.x`, so README snippets may pin the minor;
   name the exact patch only when demoing a fix that landed in it.
2. **Write the release notes** — `CHANGELOG.md` is a local-only drafting
   artifact (gitignored). Move entries into a dated section, then carry that
   section into the GitHub release notes — that is the history users see.
3. **Run the full gate set.** All four must be clean:
   ```bash
   cargo fmt --check
   cargo clippy --all-features --all-targets   # 0 warnings
   cargo test --all-features
   # plus the §3 feature matrix
   ```
4. **Inspect the tarball** — `cargo package --list --allow-dirty`. Confirm no
   stray files, no fixtures with credentials, and that the gitignored session
   artifacts (`CHANGELOG.md`, `REVIEW.md`, `PLAN.md`) are absent.
5. **Commit, tag, push:**
   ```bash
   git tag -a vX.Y.Z -m "Scoville X.Y.Z"
   git push origin main --tags
   ```
6. **GitHub release:** `gh release create vX.Y.Z --title "Scoville X.Y.Z" --notes-file ...`
7. **Publish:** `cargo publish`. Needs `CARGO_REGISTRY_TOKEN`, but prefer
   `cargo login` — it prompts, so the token never lands in shell history or in
   `ps` output. Never paste a token into a chat, issue, or CI log; if it does,
   revoke it on crates.io immediately.

Docs build automatically on publish via `[package.metadata.docs.rs]`
(`all-features = true`), so the rendered API covers `streaming` and `local`
rather than only the default feature set. Check https://docs.rs/scoville
a few minutes after publishing.
