"""Normalisation of LLM usage reports from all providers/harnesses, and pricing.

Normalised token fields never overlap:
  input_tokens         uncached prompt tokens
  cached_input_tokens  prompt tokens served from a provider cache (read)
  cache_write_tokens   prompt tokens written to a provider cache
  output_tokens        completion tokens (may INCLUDE reasoning, see reasoning_included)
  reasoning_tokens     reasoning tokens when reported separately (never added to totals twice)
Unavailable values are None, never 0. ``source`` documents provenance
(provider_reported | harness_reported | measured | estimated).
"""
from __future__ import annotations


def _int(value):
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None


def base(provider, model, **extra):
    record = {"provider": provider, "model": model, "input_tokens": None, "cached_input_tokens": None,
              "cache_write_tokens": None, "output_tokens": None, "reasoning_tokens": None,
              "reasoning_included_in_output": None, "provider_total_tokens": None, "latency_ms": None,
              "ttft_ms": None, "status": "ok", "retries": None, "images": None, "input_modalities": None,
              "purpose": None, "source": "provider_reported"}
    record.update(extra)
    return record


def normalize_dsh(payload):
    """DSH TokenUsage: inputTokens excludes cache reads (separate counters)."""
    usage = payload.get("usage") or {}
    record = base(payload.get("provider"), payload.get("model"), source="harness_reported")
    if payload.get("model_source"):
        record["model_source"] = payload["model_source"]
    if payload.get("scope"):
        record["scope"] = payload["scope"]
    record.update(input_tokens=_int(usage.get("inputTokens")), cached_input_tokens=_int(usage.get("cacheReadTokens")),
                  cache_write_tokens=_int(usage.get("cacheWriteTokens")), output_tokens=_int(usage.get("outputTokens")),
                  reasoning_tokens=_int(usage.get("reasoningTokens")),
                  reasoning_included_in_output=True if usage.get("reasoningTokens") is not None else None,
                  provider_total_tokens=_int(usage.get("totalTokens")),
                  latency_ms=payload.get("latency_ms"), ttft_ms=payload.get("ttft_ms"),
                  turn=payload.get("turn"), step=payload.get("step"), session_id=payload.get("session_id"),
                  status="ok" if not payload.get("interrupted") else "interrupted",
                  images=payload.get("images"), input_modalities=payload.get("input_modalities"),
                  retries=payload.get("attempts"), endpoint=payload.get("endpoint"),
                  context_window=payload.get("context_window"))
    if not usage:
        record["status"] = payload.get("status") or "usage_unavailable"
    return record


def price(pricing, record):
    """(cost, complete). cost None when no price entry or no token counts are available."""
    key = f"{record.get('provider')}/{record.get('model')}"
    entry = pricing.get(key) or pricing.get(record.get("model") or "") or pricing.get("*")
    if not entry:
        return None, False
    parts, complete = [], True
    for field, rate in (("input_tokens", "input_per_mtok"), ("cached_input_tokens", "cached_input_per_mtok"),
                        ("cache_write_tokens", "cache_write_per_mtok"), ("output_tokens", "output_per_mtok")):
        tokens = record.get(field)
        if tokens is None:
            if field in ("input_tokens", "output_tokens"):
                complete = False
            continue
        r = entry.get(rate)
        if r is None and field == "cached_input_tokens":
            r = entry.get("input_per_mtok")
        if r is None and field == "cache_write_tokens":
            r = entry.get("input_per_mtok")
        if r is None:
            complete = False
            continue
        parts.append(tokens * r / 1e6)
    if not parts:
        return None, False
    return round(sum(parts), 8), complete
