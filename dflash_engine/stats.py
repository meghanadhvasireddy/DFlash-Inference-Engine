"""Paired statistical analysis for DFlash Engine (mirrors RapidTinyRec's bootstrap discipline)."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class PairedBootstrapSummary:
    n: int
    control_median: float
    treatment_median: float
    control_p95: float
    treatment_p95: float
    median_speedup: float
    speedup_ci95_low: float
    speedup_ci95_high: float
    delta_ci95_low: float
    delta_ci95_high: float
    wilcoxon_p: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _p95(values: Sequence[float]) -> float:
    if len(values) == 1:
        return float(values[0])
    return float(statistics.quantiles(values, n=100, method="inclusive")[94])


def paired_bootstrap_latency(
    control_ms: Sequence[float],
    treatment_ms: Sequence[float],
    *,
    num_resamples: int = 10_000,
    seed: int = 42,
) -> PairedBootstrapSummary:
    """Compute paired bootstrap 95% CIs for speedup (control / treatment) and latency delta."""
    c = np.asarray(control_ms, dtype=np.float64)
    t = np.asarray(treatment_ms, dtype=np.float64)
    if c.shape != t.shape or c.ndim != 1 or c.size == 0:
        raise ValueError("control_ms and treatment_ms must be non-empty 1-D sequences of equal length.")

    n = int(c.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    c_meds = np.median(c[idx], axis=1)
    t_meds = np.median(t[idx], axis=1)
    speedups = c_meds / np.maximum(t_meds, 1e-12)
    deltas = t_meds - c_meds

    c_med = float(np.median(c))
    t_med = float(np.median(t))

    diff = c - t
    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_val = 1.0

    return PairedBootstrapSummary(
        n=n,
        control_median=c_med,
        treatment_median=t_med,
        control_p95=_p95(c.tolist()),
        treatment_p95=_p95(t.tolist()),
        median_speedup=c_med / max(t_med, 1e-12),
        speedup_ci95_low=float(np.percentile(speedups, 2.5)),
        speedup_ci95_high=float(np.percentile(speedups, 97.5)),
        delta_ci95_low=float(np.percentile(deltas, 2.5)),
        delta_ci95_high=float(np.percentile(deltas, 97.5)),
        wilcoxon_p=p_val,
    )


def geometric_mean(values: Sequence[float]) -> float:
    vals = [v for v in values if v > 0]
    if not vals:
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))
