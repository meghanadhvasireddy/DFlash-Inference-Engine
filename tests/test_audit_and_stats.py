"""Tests for RapidTinyRec-style SHA-256 provenance audit and paired bootstrap statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dflash_engine.audit import audit_run, write_audited_run
from dflash_engine.datasets import load_cohort
from dflash_engine.stats import geometric_mean, paired_bootstrap_latency


def test_audit_passes_and_catches_tampering_or_token_drift(tmp_path: Path):
    items, cohort_sha = load_cohort("math500", max_samples=4, offline=True)
    requests = []
    for i, item in enumerate(items):
        requests.append(
            {
                "cohort_index": i,
                "item_id": item.item_id,
                "runs": {
                    "r0_baseline": {"output_ids": [1, 2, 3, 4], "tpot_ms": 10.0 + i, "decode_s": 0.4, "mean_tau": 6.5},
                    "speedrun": {"output_ids": [1, 2, 3, 4], "tpot_ms": 5.0 + 0.5 * i, "decode_s": 0.2, "mean_tau": 6.5},
                },
            }
        )

    out_dir = tmp_path / "run_ok"
    write_audited_run(
        out_dir,
        experiment="unit_test",
        hardware="cpu",
        cohort_sha256=cohort_sha,
        variants=["r0_baseline", "speedrun"],
        requests=requests,
    )
    report = audit_run(out_dir, require_greedy_exact=True)
    assert report["audit_passed"] is True
    assert report["all_variants_token_exact"] is True
    assert report["comparisons"]["r0_baseline_vs_speedrun"]["bootstrap"]["median_speedup"] > 1.9

    # Tamper with a token ID -> auditor MUST fail immediately!
    req_data = json.loads((out_dir / "requests.json").read_text())
    req_data[0]["runs"]["speedrun"]["output_ids"][2] = 999
    (out_dir / "requests.json").write_text(json.dumps(req_data))
    with pytest.raises(AssertionError, match="token-exactness"):
        audit_run(out_dir, require_greedy_exact=True)


def test_paired_bootstrap_and_geomean():
    boot = paired_bootstrap_latency([20.0, 22.0, 21.0, 19.0, 23.0], [10.0, 11.0, 10.5, 9.5, 11.5])
    assert abs(boot.median_speedup - 2.0) < 1e-9
    assert boot.speedup_ci95_low > 1.95
    assert abs(geometric_mean([2.0, 8.0]) - 4.0) < 1e-9
