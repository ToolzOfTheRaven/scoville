# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/ToolzOfTheRaven/scoville/compare/v0.1.0-alpha.2...HEAD
[0.1.0-alpha.2]: https://github.com/ToolzOfTheRaven/scoville/releases/tag/v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/ToolzOfTheRaven/scoville/releases/tag/v0.1.0-alpha.1
