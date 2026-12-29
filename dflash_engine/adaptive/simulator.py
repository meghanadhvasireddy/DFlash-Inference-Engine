"""Exact offline trace-driven simulator for DFlash adaptive block sizing (mirrors RapidTinyRec scripts/simulate.py).

Simulates full token-generation episodes across:
  - All 7 DFlash Table 1 tasks (calibrated to published Qwen3-8B acceptance lengths tau),
  - Multi-phase mixed workloads (alternating high-tau math/code + low-tau prose),
  - Serving concurrency sweep C in {1, 4, 8, 16, 32, 64},
  - Context length sweep L in {512, 2048, 8192, 16384, 32768},
  - Hardware profiles (H200, H100, A6000, M1 Pro).

Every simulated episode uses identical underlying per-position Bernoulli match streams across
policies (exact common-random-numbers paired comparison!) so speedup ratios have zero
Monte Carlo pairing bias.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from ..config import TABLE1_QWEN3_8B_TARGETS
from .controller import (
    AdaptiveBlockController,
    EntropyRooflineController,
    EwmaAcceptanceController,
    FixedBlockController,
    invert_tau_to_alpha,
)
from .cost_model import HARDWARE_PROFILES, RooflineCostModel


@dataclass
class SimulationResult:
    policy: str
    task: str
    hardware: str
    concurrency: int
    context_len: int
    mean_tpot_ms: float
    throughput_tps: float
    speedup_vs_ar: float
    speedup_vs_fixed16: float
    mean_tau: float
    mean_block_size: float
    wasted_draft_fraction: float
    k0_step_fraction: float


def _generate_coupled_match_stream(
    rng: random.Random,
    num_tokens: int,
    base_alpha: float,
    *,
    phase_shift: bool = False,
) -> list[list[float]]:
    """Pre-sample per-token uniform draws so every policy sees IDENTICAL target agreement events.

    At output position `t`, `draws[t][k]` determines whether draft offset `k+1` matches target.
    """
    streams: list[list[float]] = []
    for t in range(num_tokens):
        if phase_shift:
            # Alternates high-predictability structured reasoning & low-predictability creative prose
            local_alpha = 0.90 if ((t // 64) % 2 == 0) else 0.58
        else:
            # Mild local regime autocorrelation (realistic reasoning bursts)
            wave = 0.04 * math.sin(2.0 * math.pi * t / 96.0)
            local_alpha = max(0.35, min(0.95, base_alpha + wave))
        # Store acceptance threshold comparison as boolean match for offsets 1..15
        row = []
        for k in range(15):
            # Mild positional decay observed in DFlash training loss weighting (Eq. 4)
            pos_alpha = max(0.25, min(0.96, local_alpha * (0.992**k)))
            row.append(1.0 if rng.random() < pos_alpha else 0.0)
        streams.append(row)
    return streams


def simulate_policy_on_streams(
    controller: AdaptiveBlockController,
    cost_model: RooflineCostModel,
    streams_per_request: list[list[list[float]]],
    *,
    concurrency: int,
    context_len: int,
    max_block_size: int = 16,
) -> dict[str, float]:
    total_tokens = 0
    total_time_ms = 0.0
    total_steps = 0
    total_block_sum = 0
    total_drafted = 0
    total_accepted_draft = 0
    k0_steps = 0

    for req_stream in streams_per_request:
        controller.reset(max_block_size=max_block_size)
        pos = 0
        n_tok = len(req_stream)
        while pos < n_tok:
            cur_ctx = context_len + pos
            bs = max(1, min(controller.select_block_size(context_len=cur_ctx, concurrency=concurrency), max_block_size))
            bs = min(bs, n_tok - pos + 1)

            # Evaluate accepted draft tokens against pre-sampled coupled stream
            acc_draft = 0
            if bs > 1:
                row = req_stream[pos]
                for k in range(bs - 1):
                    if row[k] > 0.5:
                        acc_draft += 1
                    else:
                        break
            else:
                k0_steps += 1

            produced = min(acc_draft + 1, n_tok - pos)
            step_ms = cost_model.step_ms(bs, concurrency, cur_ctx)
            # In batched serving of `concurrency` requests, each request gets `produced` tokens per step.
            total_time_ms += step_ms / concurrency
            total_tokens += produced
            total_steps += 1
            total_block_sum += bs
            total_drafted += max(0, bs - 1)
            total_accepted_draft += acc_draft

            controller.observe(accepted_tokens=produced, block_size=bs, draft_confidences=None)
            pos += produced

    mean_tpot_ms = total_time_ms / max(total_tokens, 1)
    # System aggregate throughput (tok/s) = concurrency / (mean_tpot_ms_per_step_share / 1000)
    # Since total_time_ms accumulated step_ms / concurrency per request, total_tokens / (total_time_ms/1000)
    # IS the exact aggregate system throughput across all `concurrency` requests!
    throughput_tps = total_tokens / max(total_time_ms / 1000.0, 1e-9)
    wasted_frac = 1.0 - (total_accepted_draft / max(total_drafted, 1)) if total_drafted > 0 else 0.0
    return {
        "mean_tpot_ms": mean_tpot_ms,
        "throughput_tps": throughput_tps,
        "mean_tau": total_tokens / max(total_steps, 1),
        "mean_block_size": total_block_sum / max(total_steps, 1),
        "wasted_draft_fraction": wasted_frac,
        "k0_step_fraction": k0_steps / max(total_steps, 1),
    }


def run_adaptive_policy_sweep(
    *,
    hardware_key: str = "h200_sxm",
    tasks: tuple[str, ...] = ("math500", "humaneval", "mt-bench", "mixed_phase"),
    concurrencies: tuple[int, ...] = (1, 4, 8, 16, 32, 64),
    context_lens: tuple[int, ...] = (1024, 8192, 32768),
    num_requests: int = 24,
    tokens_per_request: int = 256,
    seed: int = 2026,
    speedrun_optimized: bool = True,
) -> list[dict[str, Any]]:
    """Run coupled common-random-numbers sweep comparing AR, Fixed-16, Fixed-8, EWMA, and Roofline-Adaptive."""
    hw = HARDWARE_PROFILES[hardware_key]
    cost_model = RooflineCostModel(hw, speedrun_optimized=speedrun_optimized)
    results: list[dict[str, Any]] = []

    for task in tasks:
        if task == "mixed_phase":
            base_alpha = 0.78
            phase_shift = True
        else:
            tau_pub = float(TABLE1_QWEN3_8B_TARGETS[task]["tau"])
            base_alpha = invert_tau_to_alpha(tau_pub, 16)
            phase_shift = False

        rng = random.Random(seed + hash(task) % 10000)
        streams = [
            _generate_coupled_match_stream(rng, tokens_per_request, base_alpha, phase_shift=phase_shift)
            for _ in range(num_requests)
        ]

        for ctx_len in context_lens:
            # Long-context acceptance degradation observed in DFlash Table 4 (base 4K-trained drafter)
            ctx_streams = streams
            if ctx_len >= 8192 and task != "mixed_phase":
                decay = 0.94 if ctx_len == 8192 else 0.86
                rng_ctx = random.Random(seed + ctx_len + hash(task) % 10000)
                ctx_streams = [
                    _generate_coupled_match_stream(rng_ctx, tokens_per_request, base_alpha * decay, phase_shift=False)
                    for _ in range(num_requests)
                ]

            for conc in concurrencies:
                ar_metrics = simulate_policy_on_streams(
                    FixedBlockController(1), cost_model, ctx_streams, concurrency=conc, context_len=ctx_len
                )
                f16_metrics = simulate_policy_on_streams(
                    FixedBlockController(16), cost_model, ctx_streams, concurrency=conc, context_len=ctx_len
                )
                policies: list[AdaptiveBlockController] = [
                    FixedBlockController(16),
                    FixedBlockController(8),
                    EwmaAcceptanceController(),
                    EntropyRooflineController(cost_model, allow_k0=True),
                ]
                for pol in policies:
                    m = simulate_policy_on_streams(
                        pol, cost_model, ctx_streams, concurrency=conc, context_len=ctx_len
                    )
                    res = SimulationResult(
                        policy=pol.name,
                        task=task,
                        hardware=hardware_key,
                        concurrency=conc,
                        context_len=ctx_len,
                        mean_tpot_ms=m["mean_tpot_ms"],
                        throughput_tps=m["throughput_tps"],
                        speedup_vs_ar=m["throughput_tps"] / max(ar_metrics["throughput_tps"], 1e-9),
                        speedup_vs_fixed16=m["throughput_tps"] / max(f16_metrics["throughput_tps"], 1e-9),
                        mean_tau=m["mean_tau"],
                        mean_block_size=m["mean_block_size"],
                        wasted_draft_fraction=m["wasted_draft_fraction"],
                        k0_step_fraction=m["k0_step_fraction"],
                    )
                    results.append(asdict(res))

    return results
