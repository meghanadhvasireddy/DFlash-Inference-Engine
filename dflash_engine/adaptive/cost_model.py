"""2D GPU roofline cost model for DFlash speculative decoding: T_draft(B, C, L) + T_verify(B, C, L).

Explicitly separates the three hardware cost regimes conflated by 1D verification pricing:
  1. Weight-read HBM floor (memory-bandwidth bound at low C * B),
  2. Context KV-cache HBM traffic scaling as O(C * L_ctx),
  3. Tensor-Core FLOP compute scaling as O(C * B) once C * B crosses the ridge point.

Calibrated from published GPU specifications (H200, H100, RTX A6000, Apple M1 Pro)
and cross-checked against DFlash paper Table 1 / Table 3 / Table 12 scaling behavior.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import DFLASH_QWEN3_8B_SPEC, DFlashModelSpec


@dataclass(frozen=True)
class HardwareRoofline:
    name: str
    peak_bf16_tflops: float      # Effective dense BF16 Tensor Core TFLOP/s
    hbm_bandwidth_tb_s: float    # Effective sustained HBM/unified memory BW (TB/s)
    fixed_launch_overhead_ms: float  # Per-forward host/kernel launch floor (ms)
    draft_overhead_factor: float = 1.0  # Multiplier for eager vs CUDA-graph draft launch overhead
    kv_bytes_per_token_per_layer: int = 2 * 8 * 128 * 2  # K+V * 8 kv_heads * 128 head_dim * BF16(2B) = 4096 B

    @property
    def ridge_tokens(self) -> float:
        """Approximate token batch size C*B where BF16 linear layers cross from BW-bound to compute-bound."""
        # For BF16 GEMM: 2 FLOPs per MAC, 2 bytes per weight -> arithmetic intensity = T tokens.
        # Ridge = (peak_TFLOP/s * 1e12) / (BW_TB/s * 1e12) = peak_TFLOP/s / BW_TB/s.
        return self.peak_bf16_tflops / max(self.hbm_bandwidth_tb_s, 1e-6)


HARDWARE_PROFILES: dict[str, HardwareRoofline] = {
    "h200_sxm": HardwareRoofline(
        name="NVIDIA H200 SXM (141GB)",
        peak_bf16_tflops=790.0,     # ~80% achievable of 989 TFLOP/s dense BF16
        hbm_bandwidth_tb_s=4.0,     # ~83% achievable of 4.8 TB/s HBM3e
        fixed_launch_overhead_ms=0.22,
    ),
    "h100_sxm": HardwareRoofline(
        name="NVIDIA H100 SXM (80GB)",
        peak_bf16_tflops=760.0,
        hbm_bandwidth_tb_s=2.85,    # ~85% achievable of 3.35 TB/s HBM3
        fixed_launch_overhead_ms=0.25,
    ),
    "a6000": HardwareRoofline(
        name="NVIDIA RTX A6000 (48GB)",
        peak_bf16_tflops=125.0,
        hbm_bandwidth_tb_s=0.64,    # ~83% achievable of 768 GB/s GDDR6
        fixed_launch_overhead_ms=0.45,
    ),
    "m1_pro": HardwareRoofline(
        name="Apple M1 Pro (16GB Unified)",
        peak_bf16_tflops=5.2,
        hbm_bandwidth_tb_s=0.165,   # ~82% achievable of 200 GB/s unified memory
        fixed_launch_overhead_ms=0.35,
    ),
}


class RooflineCostModel:
    """Analytical 2D latency model for DFlash draft + verify cycle."""

    def __init__(
        self,
        hardware: HardwareRoofline,
        spec: DFlashModelSpec = DFLASH_QWEN3_8B_SPEC,
        *,
        speedrun_optimized: bool = True,
    ):
        self.hw = hardware
        self.spec = spec
        self.speedrun_optimized = speedrun_optimized

        self._target_weight_gb = spec.target_weight_bytes_bf16 / 1e9
        self._draft_weight_gb = spec.draft_weight_bytes_bf16 / 1e9
        # Approximate FLOPs per token for target & draft (2 * params_active).
        self._target_gflops_per_tok = (spec.target_weight_bytes_bf16 / 2.0) * 2.0 / 1e9
        self._draft_gflops_per_tok = (spec.draft_weight_bytes_bf16 / 2.0) * 2.0 / 1e9
        # KV read bytes per token of context across all layers (target: 36L, draft: 5L).
        self._target_kv_bytes_per_ctx_tok = spec.num_target_layers * 2 * spec.num_key_value_heads * spec.head_dim * 2
        self._draft_kv_bytes_per_ctx_tok = spec.num_draft_layers * 2 * spec.num_key_value_heads * spec.head_dim * 2

    def verify_ms(self, block_size: int, concurrency: int, context_len: int) -> float:
        """Predicted target verification forward time in milliseconds."""
        total_tokens = concurrency * block_size
        # 1. Weight + KV HBM traffic
        kv_gb = (concurrency * (context_len + block_size) * self._target_kv_bytes_per_ctx_tok) / 1e9
        mem_ms = (self._target_weight_gb + kv_gb) / (self.hw.hbm_bandwidth_tb_s * 1e3) * 1000.0

        # 2. Linear + attention FLOPs
        linear_gflops = total_tokens * self._target_gflops_per_tok
        # Attention FLOPs: 4 * L * H * D * C * B * context_len
        attn_gflops = (
            4.0
            * self.spec.num_target_layers
            * self.spec.num_attention_heads
            * self.spec.head_dim
            * concurrency
            * block_size
            * (context_len + block_size / 2.0)
            / 1e9
        )
        compute_ms = (linear_gflops + attn_gflops) / (self.hw.peak_bf16_tflops * 1e3) * 1000.0

        # Smooth roofline blend (accounts for partial overlap + non-GEMM ops)
        launch_ms = self.hw.fixed_launch_overhead_ms * (0.35 if self.speedrun_optimized else 1.45)
        return max(mem_ms, compute_ms) + 0.12 * min(mem_ms, compute_ms) + launch_ms

    def draft_ms(self, block_size: int, concurrency: int, context_len: int) -> float:
        """Predicted DFlash parallel drafting forward time in milliseconds (0 when B == 1)."""
        if block_size <= 1:
            return 0.0
        total_tokens = concurrency * block_size
        kv_gb = (concurrency * (context_len + block_size) * self._draft_kv_bytes_per_ctx_tok) / 1e9
        # Upstream eager DFlash reads K/V weights 2x (4 separate projections) & copies DynamicCache.
        weight_mult = 1.0 if self.speedrun_optimized else 1.38
        mem_ms = (self._draft_weight_gb * weight_mult + kv_gb) / (self.hw.hbm_bandwidth_tb_s * 1e3) * 1000.0

        linear_gflops = total_tokens * self._draft_gflops_per_tok
        # Shared lm_head over (B - 1) draft positions
        lm_head_gflops = (
            2.0 * concurrency * (block_size - 1) * self.spec.hidden_size * self.spec.vocab_size / 1e9
        )
        attn_gflops = (
            4.0
            * self.spec.num_draft_layers
            * self.spec.num_attention_heads
            * self.spec.head_dim
            * concurrency
            * block_size
            * (context_len + block_size)
            / 1e9
        )
        compute_ms = (linear_gflops + lm_head_gflops + attn_gflops) / (self.hw.peak_bf16_tflops * 1e3) * 1000.0

        # Eager DFlash incurs heavy kernel-launch + host-sync + DynamicCache crop overhead
        launch_ms = self.hw.fixed_launch_overhead_ms * (0.25 if self.speedrun_optimized else 1.80)
        return max(mem_ms, compute_ms) + 0.15 * min(mem_ms, compute_ms) + launch_ms

    def step_ms(self, block_size: int, concurrency: int, context_len: int) -> float:
        return self.draft_ms(block_size, concurrency, context_len) + self.verify_ms(
            block_size, concurrency, context_len
        )

    def expected_tpot_ms(
        self,
        block_size: int,
        expected_tau: float,
        concurrency: int,
        context_len: int,
    ) -> float:
        """Expected per-output-token latency (Eq. 1 of arXiv:2602.06036) normalized per request."""
        return self.step_ms(block_size, concurrency, context_len) / max(expected_tau, 1.0)

    def expected_throughput_tps(
        self,
        block_size: int,
        expected_tau: float,
        concurrency: int,
        context_len: int,
    ) -> float:
        """Aggregate system throughput (tokens/s) across `concurrency` simultaneous requests."""
        step_s = self.step_ms(block_size, concurrency, context_len) / 1000.0
        return (concurrency * expected_tau) / max(step_s, 1e-9)
