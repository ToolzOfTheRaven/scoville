# scoville-application

Application/use-case layer for [Scoville](https://github.com/ToolzOfTheRaven/scoville).

This crate orchestrates domain ports into the `Client` registry used by the
Scoville facade. It contains no HTTP transport code.

## What lives here

- `client` — provider registry and routing
  - register inference/auth providers
  - select default provider
  - list models / auth status across providers
  - chat / chat streaming dispatch
  - pricing registration and cost estimation
  - `HarnessSnapshot` for UI/diagnostics

## Features

| Feature | Default | Description |
|---|---:|---|
| `streaming` | no | Enables `Client::chat_stream` forwarding |

## Notes

- Depends on `scoville-domain` only.
- This crate is an internal layer; most users should depend on the facade crate
  [`scoville`](../api/README.md).
