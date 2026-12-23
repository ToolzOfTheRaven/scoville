# AGENTS.md

Guidance for AI coding agents (and humans) working on **Scoville**.
Read this before touching anything. It describes what the code actually does,
not what it ideally should do.

---

## 1. What this crate is

`scoville` — a Rust library that exposes **one** chat API over many AI inference
providers (Anthropic, OpenRouter, GitHub Copilot, and any OpenAI-compatible
endpoint such as llama.cpp / Ollama / LM Studio / vLLM / Strata).

It is a **library, not a binary**. There is no `main.rs`. The consumer is an
existing "harness" that registers providers and sends a `ChatRequest`.

- Edition **2024** (modern Rust — the toolchain must support edition 2024)
- Async runtime: **tokio**, but the crate never spawns a runtime itself. Only
  `#[cfg(test)]` / examples / integration tests do.
- TLS: **rustls**, never native-openssl. Do not change this.

---

## 2. Repo map

```
Cargo.toml            feature flags + [[example]]/[[test]] wiring  <-- read first
README.md             user-facing docs; keep in sync when API changes
CHANGELOG.md          local-only session artifact (gitignored); release notes carry history
examples/basic.rs     required-features = ["native-providers"]
examples/features.rs  required-features = ["full"]
src/
  lib.rs              crate docs + re-exports (the public surface)
  types.rs            unified ChatRequest/ChatResponse/Message/StreamEvent/ModelInfo/ThinkingBlock
  provider.rs         traits: InferenceProvider, AuthProvider + ProviderInfo/LoginAction/AuthStatus
  client.rs           Client registry, routing, harness_snapshot, cost resolution
  cost.rs             ModelPricing/PriceTier/UsageCost + calculate_cost (pure math),
                      CostGap (why a call went unpriced), CostLedger (session total)
  catalog.rs          built-in model catalog lookup: prices + context limits
  prices.json         derived data from the pi-ai provider catalog — not hand-tuned
  error.rs            Error enum (thiserror) + Result alias + error_from_response/json_message
  streaming.rs        SSE decoder (feature = streaming)
  cli_auth.rs         shared CLI/credential spine: exec discovery, run_cli_login, probe_secret/keychain_secret
  oauth.rs            browser OAuth (PKCE): authorize URLs, loopback callback server, token exchange
  redact.rs           redacted_debug! macro for credential-bearing types (private)
  providers/
    mod.rs            re-exports, cfg gates
    http.rs           shared HTTP plumbing: client builder, URL joining (/v1 dedup), headers, SSE preamble
    openai_compatible.rs  the workhorse — most local backends are this
    anthropic.rs      Messages API + CLI/browser OAuth credential lifecycle (largest file)
    openrouter.rs     OpenAI-compatible + attribution headers
    copilot.rs        proxy mode + CLI token import + GitHub device flow
    copilot_native.rs feature = copilot; CopilotSessionAdapter bridge
    local.rs          feature = local; profiles, health checks, discovery
 tests/
  common/mod.rs            shared hand-rolled TCP servers (spawn_json_server/spawn_raw_server/spawn_sequence_server, sse)
  integration_http.rs      required-features = ["native-providers"]
  integration_streaming.rs required-features = ["streaming"]
  integration_local.rs     required-features = ["local"]
  integration_copilot.rs   required-features = ["copilot", "native-providers"]
  integration_copilot_auth.rs required-features = ["copilot", "native-providers"]
```

---

## 3. Commands

```bash
cargo fmt                      # MUST pass; CI-clean today
cargo fmt --check
cargo clippy --all-features --all-targets   # 0 warnings today — keep it that way
cargo test                     # default features
cargo test --all-features      # everything, including the README doctests
cargo run --example basic
```

The README's `rust` blocks are compiled as doctests: `src/lib.rs` pulls it in with
`#[cfg(doctest)] #[doc = include_str!("../README.md")] pub struct ReadmeExamples;`,
gated on the features the examples reach for (`native-providers`, `streaming`,
`local`, `copilot`), so only `--all-features` checks them. Editing a README
example is therefore an API change — a snippet that stops compiling fails
`cargo test --all-features`. The item is `cfg(doctest)`, so it never reaches the
published docs.

### The feature matrix (do this before you claim something builds)

```bash
for f in "" "--no-default-features" \
         "--no-default-features --features streaming" \
         "--no-default-features --features local" \
         "--no-default-features --features copilot" \
         "--features copilot" "--all-features"; do
  cargo check $f --all-targets || echo "FAILED: $f"
done
```

**Why this matters:** a feature can compile only because a transitive dependency
happens to enable it. Declaring `--all-features` and `cargo test` alone will not
catch that. Always check `--no-default-features` combinations.

### Feature flags

| Flag | Implies | Gates |
|---|---|---|
| `native-providers` | — (default) | `reqwest`-based providers, `src/providers/*`, `src/oauth.rs`; also pulls the PKCE deps (`sha2`, `base64`, `getrandom`) for browser OAuth |
| `streaming` | `native-providers` | SSE, `Client::chat_stream`, `InferenceProvider::chat_stream` |
| `local` | `native-providers` | `LocalProfile`, health checks, discovery |
| `copilot` | — | `copilot_native.rs`, `CopilotSessionAdapter` |
| `full` | all of the above | convenience |

Rules when editing:

- `copilot` does **not** imply `native-providers`. If a file uses
  `scoville::providers::...`, it needs `native-providers` (or `full`) declared.
- Any new module gated behind a feature must be added to `src/lib.rs` **and**
  re-exported from `src/providers/mod.rs` if it is a provider.
- New `[[example]]` / `[[test]]` targets need `required-features` set, or they
  break the `--no-default-features` build. See §7.

---

## 4. The core contract

Everything hangs off two traits in `src/provider.rs`.

```rust
#[async_trait]
pub trait InferenceProvider: Send + Sync {
    fn id(&self) -> &str;                       // stable, lowercase, e.g. "anthropic"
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

`Client` holds two parallel maps keyed by provider id:
`providers: BTreeMap<String, Arc<dyn InferenceProvider>>` and
`auth: BTreeMap<String, Arc<dyn AuthProvider>>`. Register with
`register_provider` (inference only) or `register_auth_provider` (both).
The **first registered provider becomes the default**; `set_default_provider`
overrides it and errors with `ProviderNotFound` on an unknown id.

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
  body under `MAX_ERROR_BODY_BYTES`) plus a per-provider extractor
  (`anthropic_error_message`, `openai_error_message`, …) — do not surface a
  raw status code to the harness.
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
- Credentials may refresh; expiry checks include a skew allowance. Do not remove
  the skew — tokens expiring mid-flight is exactly what it prevents.

**Docs**
- Public items get `///` docs. `src/lib.rs` carries the crate-level docs and a
  `no_run` quick-start snippet — if you change the public API, update it, because
  `cargo test` compiles doctests.

---

## 6. Adding a provider — checklist

1. New file `src/providers/<name>.rs`.
2. `<Name>Config` with `Default` + `with_*` builders + `from_env()` if it reads env vars.
3. `<Name>Provider` struct; implement `InferenceProvider` (and `AuthProvider`
   when it has credentials).
4. `id()` returns a stable lowercase string — it is the registry key and shows up
   in `HarnessSnapshot`. Changing it is a breaking change.
5. Separate the wire format from the unified types: a `build_*_body()` that goes
   `ChatRequest -> serde_json::Value`, and a `parse_*_response()` that goes back.
   Keep them as free functions where possible so they are unit-testable.
6. Build on the shared `providers::http` plumbing (client builder, URL joining,
   validated headers, `error_from_response`) instead of per-provider copies, and
   redact any credential field with `redacted_debug!`.
7. Handle `Content::Text` **and** `Content::Parts` on the way in, and system
   messages separately if the API demands it (see `split_system_messages`).
8. Unknown/provider-specific request fields go through `ChatRequest.extra`, not a
   new field on `ChatRequest`.
9. Implement `chat_stream` only if the API streams; otherwise leave the default.
10. Gate the module in `src/providers/mod.rs` + re-export; gate in `src/lib.rs` if
   it needs a new feature flag.
11. Add integration tests in `tests/` (reuse the shared servers in
   `tests/common/mod.rs`) and a row to the README provider table.

---

## 7. Testing conventions

- **Unit tests** live in `#[cfg(test)] mod tests` inside the source file. They
  test pure logic: credential parsing, expiry skew, header construction, SSE
  decoding, JSON mapping.
- **Integration tests** in `tests/` spin up a **hand-rolled TCP server** on
  `127.0.0.1:0` (the shared `spawn_json_server` / `spawn_raw_server` /
  `spawn_sequence_server` / `sse` helpers in `tests/common/mod.rs`) that
  captures the request and returns a canned response. This is deliberate: **no `wiremock`, no `mockall`, no mock crates.**
  Keep it that way — it keeps the dependency tree small and lets tests assert on
  the exact bytes/headers sent.
- Prefer asserting on the **captured request** (headers, path, body) — that is
  how provider wire-format regressions get caught.
- Tests that need a feature flag must be declared with `required-features` in
  `Cargo.toml`.

### Resolved in 0.1.0-alpha.1 (do not reintroduce)

Two feature-gating defects were fixed before the first alpha:

- `examples/basic.rs` imported `scoville::providers::...` with no
  `required-features`, so `cargo build --no-default-features --example basic`
  failed with `unresolved import`. Its `[[example]]` entry now declares
  `required-features = ["native-providers"]`.
- `tracing` was declared in `Cargo.toml` with zero `tracing::` call sites in
  `src/`, emitting an `unused dependency` warning for every downstream user.
  It has been removed. If instrumentation comes back, re-add the dependency in
  the same commit as its first call site — not before.

`tests/integration_copilot.rs` was **never** affected; it already declared
`required-features = ["copilot"]`. An earlier revision of this file claimed
otherwise, which was simply wrong.

**Invariant to preserve:** every `[[example]]` and `[[test]]` target touching a
feature-gated item must declare the features it needs. Verify with the §3 matrix
— note it uses `--all-targets`, which is what compiles examples and tests at
all. A bare `cargo build --no-default-features` will *not* catch this, because
it does not build examples or tests.

### Resolved in 0.1.0-alpha.3 (do not reintroduce)

- **`SseDecoder` buffers `Vec<u8>`, not `String`.** HTTP chunk boundaries fall
  wherever the TCP stack stopped, so decoding each chunk on its own turns one
  multi-byte character split across two chunks into two `U+FFFD` — in the visible
  reply, the transcript and tool arguments. Newlines are ASCII, so a character can
  never straddle a *line* boundary: buffer bytes, decode only complete lines.
  `push(&str)` still exists and forwards to `push_bytes`, so do not remove it, but
  a byte stream must call `push_bytes`. `sse_events` feeds raw bytes.
- **Check the status *before* parsing the body.** Parsing first turns a 502 HTML
  page into an opaque JSON parse error and throws away the status — the exact case
  where the status is the diagnosis. All non-success paths go through
  `error_from_response`, which reads the body under `MAX_ERROR_BODY_BYTES` (64 KiB)
  using `Response::chunk`, so the cap holds even without reqwest's `stream` feature.
- **Feature-gated tests are invisible to a default `cargo test`.** The decoder
  lives behind `streaming`, so a green default run says nothing about it. Run
  `cargo test --all-features` before believing a streaming change is verified.

### Resolved in 0.1.0-alpha.5/6 (do not reintroduce)

- **`Error::Http` carries a stable `String`, not a `reqwest::Error`** — the
  variant reads the same across every transport. `From<reqwest::Error>` is kept;
  all non-success paths go through `error::error_from_response` with a
  per-provider message extractor, so a 502 HTML page never becomes an opaque
  parse error and the status is never thrown away.
- **URL joining owns the `/v1` dedup.** Joining a base that already ends in
  `/v1` used to produce `/v1/v1/messages`; `providers::http`'s joiner handles
  it. Do not string-concatenate provider base URLs by hand.
- **The SSE decoder accepts lone `\r` line endings**, not just `\n` or `\r\n`.
- **No placeholder tool calls on index gaps.** OpenAI-compatible streams key
  tool calls by index and skip holes; do not re-add gap-filling placeholders.
- **Refreshed credentials persist atomically at 0600**, so a crash mid-write
  cannot leave a half-written or world-readable credential file.
- **Feature-gated helpers stay `cfg`-gated.** The consolidation helpers
  (`rebrand_response`, `ModelInfo::from_list_entry`, the `providers::http`
  imports, …) are only reachable from feature-gated callers; ungated, they warn
  under `--no-default-features` combinations. The alpha.6 release exists solely
  to close that gap — keep the matrix warning-free.
- **`CHANGELOG.md` is local-only.** It left the repo tree in alpha.5 (now
  gitignored); the GitHub release notes carry the history. Do not commit it
  back, and do not assume it ships in the tarball (see §10).

---

## 8. Do not

- Do not add a `main.rs` or turn this into a CLI. It is a library.
- Do not swap rustls for openssl, or tokio for async-std.
- Do not add heavy dependencies (mock frameworks, full SDK crates). The whole
  point is HTTP-first, low-dependency built-ins. Third-party SDKs are integrated
  *by the user* through `InferenceProvider` / `CopilotSessionAdapter`.
- Do not collapse `Content::Parts` into text, or drop `raw` payloads.
- Do not "simplify" the Anthropic OAuth/CLI credential path — it encodes real
  behaviour (file credentials, keychain lookup, refresh, expiry skew) that is
  covered by unit tests.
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
- Do not hand-tune individual prices in `src/prices.json`. It is derived data
  from the pi-ai provider catalog (the file carries `source`, `pi_version` and
  `generated_at`), so a one-off edit is silently undone by the next refresh —
  fix it upstream or regenerate from the catalog. The generator lives at
  `scripts/gen_price_catalog.py` (reads the installed pi-ai catalog under
  `~/.pi/agent/install/releases/<v>/node_modules/@earendil-works/pi-ai/dist/providers/data`)
  and writes both `src/prices.json` and its `generated_at`. Commit it with any
  data refresh. It ships in the crate tarball because cargo includes every
  non-ignored file — `catalog.rs` only `include_str!`s the JSON, not the script,
  so check `cargo package --list` if you move or ignore it.
- Do not price a router alias (`openrouter/auto`, `openrouter/fusion`, …) at
  zero. Its cost depends on the model it dispatches to, so the honest answer is
  `None`, not `$0`. Genuinely free models (`:free`) keep their real zero.

---

## 9. Where to look first, by task

| Task | Start here |
|---|---|
| New provider | `src/providers/openai_compatible.rs` (simplest full example) |
| Streaming behaviour | `src/streaming.rs`, then `anthropic.rs::stream_response` |
| Auth / login flow | `src/provider.rs`, `src/cli_auth.rs`, `src/oauth.rs`, `anthropic.rs::auth_status` |
| Local server discovery | `src/providers/local.rs` |
| Public API change | `src/lib.rs` re-exports + README + doctest (README blocks are compiled — see §3) |
| Prices / cost estimation | `src/cost.rs` (math), `src/catalog.rs` (lookup), `src/prices.json` (data) |
| Context limits / window gauge | `src/types.rs` (`ModelLimits`, `ContextGauge`), `src/catalog.rs::limits`, `src/client.rs::context_gauge` |
| Refreshing catalog data | `scripts/gen_price_catalog.py` — regenerate, never hand-edit `prices.json` |
| Wire-format bug | the `build_*_body` / `parse_*_response` fns + `providers/http.rs`, then `tests/common/mod.rs` |
| Feature-flag breakage | `Cargo.toml` + the matrix in §3 |
| Cutting a release | §10 below |

---

## 10. Releasing

Run these in order. Skipping step 3 is how a release ships broken.

1. **Bump `version`** in `Cargo.toml`. Pre-releases use an `-alpha.N` / `-beta.N`
   suffix (`0.1.0-alpha.1`). Cargo never resolves pre-releases implicitly, so any
   README snippet must name the **exact** version — `scoville = "0.1"` will not
   match `0.1.0-alpha.1`.
2. **Write the release notes** — `CHANGELOG.md` is a local-only drafting
   artifact (gitignored since alpha.5; untracked files never ship in the
   tarball). Move entries out of `[Unreleased]` into a dated section, then
   carry that section into the GitHub release notes — that is the history
   users see.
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
(`all-features = true`), so the rendered API covers `streaming`, `local` and
`copilot` rather than only the default feature set. Check https://docs.rs/scoville
a few minutes after publishing.
