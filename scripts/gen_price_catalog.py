#!/usr/bin/env python3
"""Generate scoville's built-in model catalog from an installed pi-ai catalog.

Scoville ships no model data of its own; prices and context limits come from the
pi harness so they stay in sync with a catalog that is actually maintained. Point
this at the `providers/data` directory of an installed pi-ai release:

    python3 scripts/gen_price_catalog.py \
        ~/.pi/agent/install/releases/1.11.0/node_modules/@earendil-works/pi-ai/dist/providers/data \
        src/prices.json

Only chat models with a cost block are emitted. Image and classifier models are
skipped: scoville does chat calls, and pricing those would be a guess.
"""

import json
import sys
from pathlib import Path

# pi provider file -> scoville provider id. Scoville's `copilot` provider talks
# to GitHub Copilot, and its OpenAI-compatible provider takes a user-chosen id,
# so "openai" only matches when that id is set to "openai".
PROVIDER_FILES = {
    "anthropic": "anthropic",
    "openrouter": "openrouter",
    "github-copilot": "copilot",
    "openai": "openai",
}


# Router aliases, not models. Their cost depends on which model they dispatch
# to, so the source lists them at 0/0 — and pricing them at zero would report a
# paid call as a free one. Excluded rather than guessed; a harness that wants a
# number for these can register one. Genuinely free models (`:free`,
# `openrouter/free`) stay: their zero is real.
ROUTER_ALIASES = frozenset(
    {
        "auto",
        "openrouter/auto",
        "openrouter/auto-beta",
        "openrouter/auto-code",
        "openrouter/fusion",
        "openrouter/pareto-code",
        "typesafe/jev-router",
    }
)


def canonical_id(model_id: str) -> str:
    """Drop pi's leading `~` (its "latest alias" marker).

    Scoville passes plain provider model ids on the wire, so the canonical key
    must not carry the marker or lookups miss.
    """
    return model_id.lstrip("~")


def rates(source: dict) -> dict:
    """Rename pi's camelCase rate keys to scoville's snake_case ones."""
    out = {"input": source["input"], "output": source["output"]}
    for key, wire in (("cacheRead", "cache_read"), ("cacheWrite", "cache_write")):
        if key in source:
            out[wire] = source[key]
    return out


def convert(entry: dict) -> dict | None:
    """One catalog entry: its rates plus the context limits it publishes."""
    cost = entry.get("cost") or {}
    if "input" not in cost or "output" not in cost:
        return None

    record = {"pricing": rates(cost)}
    tiers = [
        {"input_tokens_above": tier["inputTokensAbove"], **rates(tier)}
        for tier in cost.get("tiers", [])
        if "input" in tier and "output" in tier
    ]
    if tiers:
        record["pricing"]["tiers"] = tiers

    # Limits are optional per model: some publish a window without an output
    # ceiling, and an absent one must stay absent rather than become a zero.
    for key, wire in (("contextWindow", "context_window"), ("maxTokens", "max_output_tokens")):
        value = entry.get(key)
        if value:
            record[wire] = value
    return record


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2

    data_dir = Path(argv[1])
    out_path = Path(argv[2])
    if not data_dir.is_dir():
        print(f"not a directory: {data_dir}", file=sys.stderr)
        return 1

    manifest = {}
    if (data_dir / ".manifest.json").is_file():
        manifest = json.loads((data_dir / ".manifest.json").read_text())

    providers: dict[str, dict] = {}
    conflicts: list[str] = []
    routers = 0
    without_window = 0

    for file_stem, provider_id in PROVIDER_FILES.items():
        path = data_dir / f"{file_stem}.json"
        if not path.is_file():
            print(f"warning: missing {path.name}", file=sys.stderr)
            continue

        payload = json.loads(path.read_text())
        bucket = providers.setdefault(provider_id, {})
        for models in payload.values():
            for key, entry in models.items():
                if not key.startswith("chat:"):
                    continue
                record = convert(entry)
                if record is None:
                    continue
                model_id = canonical_id(entry.get("id") or key.removeprefix("chat:"))
                if model_id in ROUTER_ALIASES:
                    routers += 1
                    continue
                previous = bucket.get(model_id)
                if previous is not None and previous != record:
                    conflicts.append(f"{provider_id}/{model_id}")
                    continue
                bucket[model_id] = record
                if "context_window" not in record:
                    without_window += 1

    catalog = {
        "source": "pi-ai provider catalog",
        "pi_version": manifest.get("schemaVersion"),
        "generated_at": manifest.get("generatedAt"),
        "unit": "USD per 1M tokens",
        "providers": {name: dict(sorted(models.items())) for name, models in sorted(providers.items())},
    }

    out_path.write_text(json.dumps(catalog, indent=1, sort_keys=False) + "\n")
    total = sum(len(models) for models in providers.values())
    print(f"{out_path}: {total} models across {len(providers)} providers")
    for name, models in sorted(providers.items()):
        print(f"  {name}: {len(models)}")
    if routers:
        print(f"skipped {routers} router aliases (cost depends on the dispatched model)")
    if without_window:
        print(f"note: {without_window} models publish no context window", file=sys.stderr)
    if conflicts:
        print(f"note: {len(conflicts)} ids seen with differing data, first kept", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))