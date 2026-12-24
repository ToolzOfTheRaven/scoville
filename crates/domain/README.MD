# scoville-domain

Domain layer for [Scoville](https://github.com/ToolzOfTheRaven/scoville).

This crate contains pure value objects, port traits, and business rules used by
the Scoville workspace. It has no HTTP client, no runtime, and no filesystem
access.

## What lives here

- `chat` — unified request/response/message/tool/stream event/model types
- `auth` — provider/auth metadata and login flow types
- `port` — `InferenceProvider` and `AuthProvider` traits (plus `EventStream` alias behind `streaming`)
- `cost` — pricing model, cost calculation, cost gaps, and `CostLedger`
- `context` — `ModelLimits` / `ContextGauge` helpers
- `error` — domain `Error` / `Result`

## Features

| Feature | Default | Description |
|---|---:|---|
| `streaming` | no | Enables `futures-core`-backed stream type aliases used by streaming ports |

## Notes

- This crate is an internal layer. Most users should depend on the facade crate
  [`scoville`](../api/README.md) instead.
- Types are serde-friendly and designed for stable, deterministic serialization
  (`BTreeMap` for maps).
