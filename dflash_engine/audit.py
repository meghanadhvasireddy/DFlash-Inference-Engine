"""Independent SHA-256 provenance and token-exactness auditor (mirrors rapidtinyrec/audit.py).

Every paired benchmark run writes:
  - `manifest.json`: pinned hardware/config metadata, prompt cohort SHA-256, and self SHA-256
  - `requests.json`: per-request outputs (`output_ids`, `tpot_ms`, `decode_s`, `acceptance_lengths`, `block_sizes_used`)
  - `summary.json`: recomputable summary statistics

`audit_run(root)` independently verifies all hashes, recomputes median & p95 latency to
`rel_tol=1e-12`, and checks 100% token-for-token greedy exactness between every variant
and the reference baseline (preventing silent drift such as vLLM #72991).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .stats import paired_bootstrap_latency


def canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_audited_run(
    root: Path,
    *,
    experiment: str,
    hardware: str,
    cohort_sha256: str,
    variants: list[str],
    requests: list[dict[str, Any]],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist manifest, per-request records, and summary in RapidTinyRec's auditable layout."""
    root.mkdir(parents=True, exist_ok=True)
    manifest_payload: dict[str, Any] = {
        "experiment": experiment,
        "hardware": hardware,
        "cohort_sha256": cohort_sha256,
        "variants": list(variants),
        "num_requests": len(requests),
        "extra_meta": extra_meta or {},
    }
    manifest_sha = canonical_sha256(manifest_payload)
    manifest = dict(manifest_payload, manifest_sha256=manifest_sha)

    summary_latency: dict[str, dict[str, float]] = {}
    for v in variants:
        tpots = [float(r["runs"][v]["tpot_ms"]) for r in requests]
        decs = [float(r["runs"][v]["decode_s"]) for r in requests]
        taus = [float(r["runs"][v]["mean_tau"]) for r in requests]
        p95_tpot = (
            statistics.quantiles(tpots, n=100, method="inclusive")[94]
            if len(tpots) >= 2
            else tpots[0]
        )
        summary_latency[v] = {
            "median_tpot_ms": statistics.median(tpots),
            "p95_tpot_ms": p95_tpot,
            "median_decode_s": statistics.median(decs),
            "mean_tau": statistics.mean(taus),
            "median_throughput_tps": 1000.0 / max(statistics.median(tpots), 1e-12),
        }

    summary = {
        "complete": True,
        "manifest_sha256": manifest_sha,
        "cohort_sha256": cohort_sha256,
        "num_requests": len(requests),
        "latency": summary_latency,
    }

    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def audit_run(root: Path, *, require_greedy_exact: bool = True) -> dict[str, Any]:
    """Independently verify manifest integrity, latency statistics, and token-exactness."""
    manifest = json.loads((root / "manifest.json").read_text())
    stored = json.loads((root / "summary.json").read_text())
    requests = json.loads((root / "requests.json").read_text())

    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed_manifest_sha = canonical_sha256(payload)
    if recomputed_manifest_sha != manifest["manifest_sha256"]:
        raise AssertionError("manifest_sha256 mismatch: run provenance tampered or corrupted.")

    if not stored.get("complete") or len(requests) != manifest["num_requests"]:
        raise AssertionError("Incomplete benchmark run.")
    if stored["manifest_sha256"] != manifest["manifest_sha256"]:
        raise AssertionError("summary.json manifest_sha256 mismatch.")

    variants: list[str] = list(manifest["variants"])
    for idx, row in enumerate(requests):
        if row["cohort_index"] != idx:
            raise AssertionError(f"Non-contiguous cohort_index at row {idx}")
        if set(row["runs"].keys()) != set(variants):
            raise AssertionError(f"Variant mismatch at row {idx}")
        for v in variants:
            run = row["runs"][v]
            if not (math.isfinite(run["tpot_ms"]) and run["tpot_ms"] > 0):
                raise AssertionError(f"Invalid tpot_ms for {v} at row {idx}")
            if not run["output_ids"]:
                raise AssertionError(f"Empty output_ids for {v} at row {idx}")

    recomputed_latency: dict[str, dict[str, float]] = {}
    for v in variants:
        tpots = [float(r["runs"][v]["tpot_ms"]) for r in requests]
        med = statistics.median(tpots)
        p95 = statistics.quantiles(tpots, n=100, method="inclusive")[94] if len(tpots) >= 2 else tpots[0]
        prior = stored["latency"][v]
        if not math.isclose(med, prior["median_tpot_ms"], rel_tol=1e-12):
            raise AssertionError(f"Median mismatch for {v}: {med} vs {prior['median_tpot_ms']}")
        if not math.isclose(p95, prior["p95_tpot_ms"], rel_tol=1e-12):
            raise AssertionError(f"p95 mismatch for {v}: {p95} vs {prior['p95_tpot_ms']}")
        recomputed_latency[v] = {"median_tpot_ms": med, "p95_tpot_ms": p95}

    comparisons: dict[str, dict[str, Any]] = {}
    all_exact = True
    for a, b in itertools.combinations(variants, 2):
        exact_seqs = 0
        exact_tokens = 0
        total_tokens = 0
        for row in requests:
            oa = row["runs"][a]["output_ids"]
            ob = row["runs"][b]["output_ids"]
            if oa == ob:
                exact_seqs += 1
            total_tokens += max(len(oa), len(ob))
            exact_tokens += sum(x == y for x, y in zip(oa, ob))
        if exact_seqs != len(requests):
            all_exact = False
        boot = paired_bootstrap_latency(
            [float(r["runs"][a]["tpot_ms"]) for r in requests],
            [float(r["runs"][b]["tpot_ms"]) for r in requests],
            num_resamples=2000,
        )
        comparisons[f"{a}_vs_{b}"] = {
            "exact_matching_requests": exact_seqs,
            "total_requests": len(requests),
            "exact_matching_tokens": exact_tokens,
            "total_tokens": total_tokens,
            "bootstrap": boot.to_dict(),
        }

    if require_greedy_exact and not all_exact:
        raise AssertionError("Greedy token-exactness check failed between variants!")

    return {
        "audit_passed": True,
        "all_variants_token_exact": all_exact,
        "num_requests": len(requests),
        "manifest_sha256": manifest["manifest_sha256"],
        "cohort_sha256": manifest["cohort_sha256"],
        "latency": recomputed_latency,
        "comparisons": comparisons,
    }
