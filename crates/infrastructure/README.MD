# scoville-infrastructure

Infrastructure/adapters layer for [Scoville](https://github.com/ToolzOfTheRaven/scoville).

This crate implements Scoville domain ports for real backends and wire formats.

## What lives here

- `providers::openai_compatible` — OpenAI-compatible chat completions adapter
  (llama.cpp, Ollama, LM Studio, vLLM, Strata, proxies, etc.)
- `providers::local` — local backend profiles, health checks, readiness wait,
  and localhost discovery (feature `local`)
- `providers::http` — shared HTTP plumbing (client builder, URL joining, headers,
  SSE POST preamble)
- `streaming` — SSE decoder / event stream helpers (feature `streaming`)
- `error` / `redact` — transport error mapping and credential redaction helpers

## Features

| Feature | Default | Description |
|---|---:|---|
| `native-providers` | no | Enables reqwest/url-based provider adapters |
| `streaming` | no | SSE streaming support (implies native provider HTTP stack) |
| `local` | no | Local backend profiles/health checks/discovery |

## Notes

- Uses `reqwest` with `rustls` (no native OpenSSL).
- This crate is an internal layer; most users should depend on the facade crate
  [`scoville`](../api/README.md).
