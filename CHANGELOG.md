# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-alpha.4] - 2026-12-22

Fourth alpha: one addition on top of `alpha.3`. No API break for existing
callers. The API is still **not** stable — pin the exact version if you depend
on it.

### Added

- **`OpenAiCompatibleConfig::max_redirects` bounds the redirects a provider
  follows.** The OpenAI-compatible client previously inherited reqwest's default
  of 10, a number from another crate that a caller bounding its own HTTP stacks
  could not reach. Two transports then disagreed: the same looping URL refused on
  one and followed on the other. `with_max_redirects(n)` applies
  `Policy::limited(n)`; unset, the previous behaviour is unchanged, and the field
  is skipped when serializing, so existing configs stay byte-identical. Covered
  by a test that counts the hops a redirect loop actually served — 4 with the cap
  set to 3, 11 without — so it fails if the setting is ignored rather than
  passing either way.

## [0.1.0-alpha.3] - 2026-12-22

Third alpha: correctness fixes for streaming and error handling on top of
`alpha.2`. No API break for existing callers. The API is still **not** stable —
pin the exact version if you depend on it.

### Fixed

- **Multi-byte characters split across SSE chunks are no longer corrupted.**
  `SseDecoder` buffered `String` and every HTTP chunk was decoded on its own, so
  a character straddling a chunk boundary became two `U+FFFD` — in the visible
  reply, the transcript and tool arguments alike. The decoder now buffers raw
  bytes (`SseDecoder::push_bytes`) and decodes only complete lines; newlines are
  ASCII, so a character can never straddle a *line* boundary. `push(&str)` is
  kept and forwards to it, so existing callers are unaffected. Covered by tests
  that split inside a character and by a byte-at-a-time delivery test.
- **Non-JSON error bodies keep their HTTP status.** `list_models`, the buffered
  chat call and the streaming path parsed the response body as JSON *before*
  checking the status, so a proxy's HTML page or a plain-text llama.cpp error
  surfaced as an opaque parse error and the status code was thrown away — the
  exact case where the status *is* the diagnosis. All non-success paths now go
  through `error_from_response`, which checks the status first and keeps the body
  whether it is JSON, HTML or plain text.
- **No connect timeout.** An unreachable host hung on TCP SYN for the OS default
  of minutes, with only the caller's own deadline to notice. The OpenAI-compatible
  client now bounds the connect phase at 10s.

### Added

- **Error bodies are read under a 64 KiB cap** (`MAX_ERROR_BODY_BYTES`), using
  `Response::chunk` so the cap holds in every feature combination rather than only
  the ones that enable `stream`. Oversized bodies are truncated on a character
  boundary and marked `[truncated]`, leaving room for the marker. A truncated
  body is no longer valid JSON and falls through to the raw text path, which is
  the intended behaviour.

### Verified

`cargo fmt --check` clean, `cargo clippy --all-features --all-targets` clean,
`cargo test --all-features` passing (59 unit + 3 + 8 + 4 + 7 + 2 integration and
doc tests).

## [0.1.0-alpha.2] - 2026-12-22

Second alpha. Adds reasoning / chain-of-thought streaming on top of `alpha.1`.
The API is still **not** stable — pin the exact version if you depend on it.

### Added

- **Reasoning / chain-of-thought streaming** — a unified `Reasoning` request knob
  (`Reasoning::low()/medium()/high()/budget(n)`) and a `StreamEvent::ReasoningDelta`
  variant, so a harness can render a model's thinking separately from its answer.
  Anthropic extended thinking (`thinking` blocks / `thinking_delta`) and
  OpenAI-compatible reasoning (`reasoning_content` / `reasoning_effort`) are wired
  end to end — both the streaming and buffered paths — and accumulated reasoning
  rides on `ChatResponse::reasoning()` / `Message.reasoning`. OpenRouter, Copilot
  and local profiles inherit it through the OpenAI-compatible provider.
- `[package.metadata.docs.rs]` so docs.rs builds the full feature surface instead of
  only the default `native-providers` set.

## [0.1.0-alpha.1] - 2026-12-22

First alpha. The API surface is **not** stable yet — expect breaking changes before
`0.1.0`. Pin the exact version if you depend on it.

### Added

- **Unified `Client`** — one `ChatRequest`/response shape across cloud and local
  providers, with provider registration, a selectable default, `provider_ids()`,
  `provider_infos()` and `harness_snapshot()` for harness settings screens.
- **`native-providers`** (default) — built-in HTTP providers via reqwest:
  OpenAI-compatible (llama.cpp, Strata, Ollama, LM Studio, vLLM, proxies),
  Anthropic Messages API, OpenRouter with attribution headers, and Copilot proxy mode.
- **`streaming`** — SSE streaming via `Client::chat_stream`, with an SSE decoder and
  streaming support for the OpenAI-compatible, Anthropic, OpenRouter and Copilot
  proxy providers.
- **`local`** — local backend profiles (`LocalProfile`, `LocalBackend`), health
  checks, readiness waiting and localhost discovery (`discover_local_backends`).
- **`copilot`** — native Copilot CLI detection (`detect_copilot_cli`,
  `copilot_cli_version`) and `CopilotSessionAdapter` wiring for `copilot-sdk`
  integrations.
- **`full`** — umbrella feature enabling all of the above.
- **CLI-driven login** — import credentials from `claude auth login` and
  `copilot login` instead of pasting tokens by hand, with `auth_status()` and
  `login()` surfaces per provider.
- **Extensible provider traits** for custom or SDK-backed providers.
- MIT `LICENSE`, README disclaimer, `AGENTS.md` contributor guide, and logo plus
  social preview assets.

### Fixed

- `examples/basic` is now gated on `required-features = ["native-providers"]`.
  It imported `scoville::providers`, which is feature-gated, so
  `cargo build --no-default-features --example basic` failed to compile.

### Removed

- Unused `tracing` dependency. It was declared with zero call sites in `src/`,
  which produced an `unused dependency` warning for every downstream user.

### Verified

All six feature combinations build with zero warnings, and `cargo clippy
--all-features --all-targets` is clean:

```
--no-default-features
--no-default-features --features streaming
--no-default-features --features local
--no-default-features --features copilot
--no-default-features --features full
--all-features
```

[Unreleased]: https://github.com/ToolzOfTheRaven/scoville/compare/v0.1.0-alpha.4...HEAD
[0.1.0-alpha.4]: https://github.com/ToolzOfTheRaven/scoville/releases/tag/v0.1.0-alpha.4
[0.1.0-alpha.3]: https://github.com/ToolzOfTheRaven/scoville/releases/tag/v0.1.0-alpha.3
[0.1.0-alpha.2]: https://github.com/ToolzOfTheRaven/scoville/releases/tag/v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/ToolzOfTheRaven/scoville/releases/tag/v0.1.0-alpha.1
