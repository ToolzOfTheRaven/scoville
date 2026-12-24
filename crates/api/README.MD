# scoville (facade crate)

This is the published `scoville` crate: a stable Rust facade over the internal
Scoville workspace layers.

It provides one chat API over local/remote OpenAI-compatible inference backends
(llama.cpp, Ollama, LM Studio, vLLM, Strata, proxies, and similar servers).

## What this crate does

- Re-exports the public API (types, traits, errors, client, providers)
- Preserves backward-compatible module paths (`scoville::types`, `::provider`,
  `::providers`, `::streaming`, `::client`, `::error`)
- Exposes the `Client` facade, including local-profile registration convenience
- Owns feature flags and the integration-test/example wiring for the workspace

## Features

| Feature | Default | Description |
|---|---:|---|
| `native-providers` | yes | Built-in OpenAI-compatible HTTP provider |
| `streaming` | no | SSE streaming (`Client::chat_stream`, SSE helpers) |
| `local` | no | Local backend profiles, health checks, discovery |
| `full` | no | Enables all of the above |

## Usage

See the repository root [`README.md`](../../README.md) for full examples and
feature documentation. The root README examples are compiled as doctests for
this crate.

## Internal layers

- [`scoville-domain`](../domain/README.md)
- [`scoville-application`](../application/README.md)
- [`scoville-infrastructure`](../infrastructure/README.md)
