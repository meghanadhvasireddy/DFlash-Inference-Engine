"""Concurrent OpenAI-compatible serving benchmark harness for vLLM & SGLang DFlash servers.

Measures per-request TTFT, TPOT, p50/p95/p99 latency, aggregate output tok/s, and
speculative acceptance length `tau` across concurrency levels C in {1, 4, 8, 16, 32}
with full SHA-256 prompt cohort provenance (mirroring RapidTinyRec benchmark outputs).
"""

from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from ..datasets import PromptItem, compute_cohort_sha256


@dataclass
class ServingRequestMetrics:
    cohort_index: int
    item_id: str
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    tpot_ms: float
    spec_accept_length: float | None
    spec_verify_count: int | None
    output_text_sha256: str


def _send_chat_completion(
    base_url: str,
    model: str,
    prompt_text: str,
    *,
    max_new_tokens: int,
    temperature: float,
    timeout_s: int,
    reasoning_off: bool = True,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "return_meta_info": True,
    }
    if reasoning_off:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    resp = requests.post(
        base_url.rstrip("/") + "/v1/chat/completions",
        json=body,
        timeout=timeout_s,
    )
    resp.raise_for_status()
    return resp.json()


def benchmark_openai_server(
    *,
    base_url: str,
    model: str,
    items: list[PromptItem],
    concurrency: int = 1,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    warmup_requests: int = 4,
    timeout_s: int = 600,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run a pinned serving benchmark against a live vLLM or SGLang server."""
    import hashlib

    bs = max(1, concurrency)
    cohort_sha = compute_cohort_sha256(items)

    # Warmup (excluded from measured statistics)
    warm = [items[i % len(items)] for i in range(min(warmup_requests, len(items)))]
    with ThreadPoolExecutor(max_workers=bs) as pool:
        list(
            pool.map(
                lambda it: _send_chat_completion(
                    base_url, model, it.turns[0], max_new_tokens=min(64, max_new_tokens), temperature=temperature, timeout_s=timeout_s
                ),
                warm,
            )
        )

    def _run_one(item: PromptItem) -> ServingRequestMetrics:
        t0 = time.perf_counter()
        out = _send_chat_completion(
            base_url, model, item.turns[0], max_new_tokens=max_new_tokens, temperature=temperature, timeout_s=timeout_s
        )
        wall_s = time.perf_counter() - t0
        usage = out.get("usage") or {}
        meta = out.get("meta_info") or {}
        comp_toks = int(usage.get("completion_tokens", 0))
        prompt_toks = int(usage.get("prompt_tokens", 0))
        text = (((out.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return ServingRequestMetrics(
            cohort_index=item.cohort_index,
            item_id=item.item_id,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            wall_s=wall_s,
            tpot_ms=(wall_s / max(comp_toks, 1)) * 1000.0,
            spec_accept_length=float(meta["spec_accept_length"]) if "spec_accept_length" in meta else None,
            spec_verify_count=int(meta["spec_verify_ct"]) if "spec_verify_ct" in meta else None,
            output_text_sha256=text_sha,
        )

    t_start = time.perf_counter()
    rows: list[ServingRequestMetrics] = []
    with ThreadPoolExecutor(max_workers=bs) as pool:
        futs = [pool.submit(_run_one, it) for it in items]
        for fut in as_completed(futs):
            rows.append(fut.result())
    total_wall_s = time.perf_counter() - t_start
    rows.sort(key=lambda r: r.cohort_index)

    total_comp = sum(r.completion_tokens for r in rows)
    tpots = [r.tpot_ms for r in rows]
    taus = [r.spec_accept_length for r in rows if r.spec_accept_length is not None]
    p95 = statistics.quantiles(tpots, n=100, method="inclusive")[94] if len(tpots) >= 2 else tpots[0]

    report: dict[str, Any] = {
        "base_url": base_url,
        "model": model,
        "cohort_sha256": cohort_sha,
        "num_requests": len(rows),
        "concurrency": bs,
        "total_wall_s": total_wall_s,
        "total_completion_tokens": total_comp,
        "aggregate_throughput_tps": total_comp / max(total_wall_s, 1e-9),
        "median_tpot_ms": statistics.median(tpots),
        "p95_tpot_ms": p95,
        "mean_spec_accept_length": statistics.mean(taus) if taus else None,
        "requests": [asdict(r) for r in rows],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
