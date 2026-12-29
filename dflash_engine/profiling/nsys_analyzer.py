"""NVIDIA Nsight Systems (`nsys`) GPU kernel & synchronization-gap analyzer.

Parses `nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv` outputs (or
JSON event traces) into DFlash-specific bottleneck buckets:
  - `gemm`:           cuBLAS / CUTLASS / SplitK linear projections & LM head
  - `attention`:      FlashAttention / FlashInfer / SDPA / Triton block attention
  - `kv_memory`:      `cat`, `copy_`, `DynamicCache` slice/crop, scatter KV writes
  - `norm_rope`:      RMSNorm, RoPE `rotate_half`, elementwise SwiGLU/SiLU glue
  - `verify_sample`:  argmax, cumprod, multinomial, topk, isin
  - `host_sync_gap`:  cudaStreamSynchronize / cudaMemcpyDtoH (caused by `.item()`)
  - `other`:          uncategorized kernels

Also computes GPU active utilization vs launch/sync idle gap fraction — directly
matching RapidTinyRec's profiling discipline ("use trace kernel activities to
distinguish GPU work from launch gaps").
"""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_BUCKET_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gemm", ("gemm", "cutlass", "cublas", "nvjet", "ampere_bf16", "hopper_bf16", "wgmma", "sm90_xmma", "matmul")),
    ("attention", ("flash", "fmha", "sdpa", "attention", "dflash_block_attn", "paged_attn", "flashinfer")),
    ("kv_memory", ("catarray", "copy", "memcpy", "scatter", "kv_write", "kv_norm_rope", "reshape_and_cache", "index_put")),
    ("norm_rope", ("rmsnorm", "rms_norm", "rotary", "rope", "silu", "swiglu", "elementwise", "vectorized_elementwise", "add_")),
    ("verify_sample", ("argmax", "topk", "cumprod", "multinomial", "softmax", "reduce", "isin", "greedy_verify")),
)


def classify_kernel_name(kernel_name: str) -> str:
    low = kernel_name.lower()
    for bucket, keywords in _BUCKET_RULES:
        if any(kw in low for kw in keywords):
            return bucket
    return "other"


@dataclass
class KernelBreakdown:
    total_gpu_kernel_ms: float
    total_wall_ms: float
    gpu_busy_fraction: float
    launch_and_sync_gap_ms: float
    total_kernel_launches: int
    host_sync_calls: int
    host_sync_ms: float
    bucket_ms: dict[str, float]
    bucket_pct: dict[str, float]
    bucket_launches: dict[str, int]
    top_bottleneck: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_nsys_events(
    kernel_events: list[dict[str, Any]],
    *,
    api_events: list[dict[str, Any]] | None = None,
    wall_ms: float | None = None,
) -> KernelBreakdown:
    """Aggregate GPU kernel durations and CUDA API sync calls into a structured bottleneck report."""
    buckets = ("gemm", "attention", "kv_memory", "norm_rope", "verify_sample", "other")
    bucket_ms = {b: 0.0 for b in buckets}
    bucket_launches = {b: 0 for b in buckets}

    total_gpu_ms = 0.0
    total_launches = 0
    for ev in kernel_events:
        name = str(ev.get("name", ""))
        dur_ms = float(ev.get("duration_ms", 0.0))
        instances = int(ev.get("instances", 1))
        b = classify_kernel_name(name)
        bucket_ms[b] += dur_ms
        bucket_launches[b] += instances
        total_gpu_ms += dur_ms
        total_launches += instances

    host_sync_calls = 0
    host_sync_ms = 0.0
    for api in api_events or []:
        name = str(api.get("name", "")).lower()
        if "synchronize" in name or "memcpydtoh" in name:
            host_sync_calls += int(api.get("instances", 1))
            host_sync_ms += float(api.get("duration_ms", 0.0))

    effective_wall_ms = max(wall_ms if wall_ms is not None else (total_gpu_ms + host_sync_ms), total_gpu_ms, 1e-9)
    gap_ms = max(0.0, effective_wall_ms - total_gpu_ms)
    busy_frac = min(1.0, total_gpu_ms / effective_wall_ms)

    denom = max(total_gpu_ms, 1e-9)
    bucket_pct = {b: (bucket_ms[b] / denom) * 100.0 for b in buckets}
    top_bucket = max(buckets, key=lambda b: bucket_ms[b])
    if gap_ms > bucket_ms[top_bucket]:
        top_bottleneck = "host_sync_and_launch_gap"
    else:
        top_bottleneck = top_bucket

    return KernelBreakdown(
        total_gpu_kernel_ms=total_gpu_ms,
        total_wall_ms=effective_wall_ms,
        gpu_busy_fraction=busy_frac,
        launch_and_sync_gap_ms=gap_ms,
        total_kernel_launches=total_launches,
        host_sync_calls=host_sync_calls,
        host_sync_ms=host_sync_ms,
        bucket_ms=bucket_ms,
        bucket_pct=bucket_pct,
        bucket_launches=bucket_launches,
        top_bottleneck=top_bottleneck,
    )


def analyze_nsys_csv(
    kern_csv_text_or_path: str | Path,
    *,
    api_csv_text_or_path: str | Path | None = None,
    wall_ms: float | None = None,
) -> KernelBreakdown:
    """Parse standard `nsys stats --report cuda_gpu_kern_sum --format csv` output."""
    def _load_rows(src: str | Path) -> list[dict[str, Any]]:
        text = Path(src).read_text() if isinstance(src, Path) or (isinstance(src, str) and "\n" not in src and Path(src).exists()) else str(src)
        reader = csv.DictReader(io.StringIO(text.strip()))
        out = []
        for row in reader:
            name = row.get("Name") or row.get("name") or ""
            # nsys reports Total Time (ns) by default
            if "Total Time (ns)" in row:
                dur_ms = float(row["Total Time (ns)"]) / 1e6
            elif "Total Time (ms)" in row:
                dur_ms = float(row["Total Time (ms)"])
            else:
                dur_ms = float(row.get("duration_ms", 0.0))
            inst = int(float(row.get("Instances", row.get("instances", 1))))
            out.append({"name": name, "duration_ms": dur_ms, "instances": inst})
        return out

    kern_events = _load_rows(kern_csv_text_or_path)
    api_events = _load_rows(api_csv_text_or_path) if api_csv_text_or_path is not None else None
    return analyze_nsys_events(kern_events, api_events=api_events, wall_ms=wall_ms)
