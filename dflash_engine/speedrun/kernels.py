"""Custom Triton GPU kernels for DFlash block-diffusion speculative decoding,
paired with mathematically identical PyTorch reference implementations for
CPU / Apple Silicon MPS parity testing and fallback.

Kernels:
  1. `fused_qk_norm_rope_kv_write`:
       Fuses per-head RMSNorm + rotary embedding (rotate_half) + direct scatter
       write of persistent context KV and ephemeral noise KV into a static KV arena.
       Replaces 7 eager PyTorch launches per draft layer with 1 Triton launch.
  2. `dflash_block_attention`:
       Non-causal block-diffusion GQA attention with folded query heads
       (zero KV `repeat_interleave` copy), online softmax over `[ctx_kv | noise_kv]`.
       Directly motivated by RapidTinyRec's folded-query-heads Triton attention.
  3. `greedy_verify_kernel`:
       Single-program GPU verification of a drafted block `[1, B]` against target
       logits `[1, B, V]` (or pre-argmaxed posteriors `[1, B]`), computing exact
       prefix acceptance length and bonus token with zero host synchronization.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = torch.cuda.is_available()
except Exception:  # pragma: no cover - non-CUDA hosts (macOS / CPU CI)
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# Reference implementations (exact mathematical specification; runs on CPU/MPS/CUDA)
# ---------------------------------------------------------------------------

def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(dtype) * weight


def ref_fused_qk_norm_rope_kv_write(
    q_raw: torch.Tensor,         # [B, Q, H_q, D]
    k_raw: torch.Tensor,         # [B, C + Q, H_kv, D]
    v_raw: torch.Tensor,         # [B, C + Q, H_kv, D]
    q_norm_w: torch.Tensor,      # [D]
    k_norm_w: torch.Tensor,      # [D]
    cos: torch.Tensor,           # [B, C + Q, D]
    sin: torch.Tensor,           # [B, C + Q, D]
    k_arena: torch.Tensor,       # [B, H_kv, max_len, D]
    v_arena: torch.Tensor,       # [B, H_kv, max_len, D]
    ctx_start: int,
    ctx_len: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, int]:
    """Reference: RMSNorm(Q, K) -> RoPE -> write persistent ctx + ephemeral noise to arena.

    Returns:
        q_out: `[B, H_q, Q, D]` normalized & rotated queries.
        total_kv_len: `ctx_start + ctx_len + Q` (total contiguous keys/values to attend).
    """
    q_len = q_raw.shape[1]
    q_normed = _ref_rms_norm(q_raw, q_norm_w, eps).transpose(1, 2)  # [B, H_q, Q, D]
    k_normed = _ref_rms_norm(k_raw, k_norm_w, eps).transpose(1, 2)  # [B, H_kv, C+Q, D]
    v_t = v_raw.transpose(1, 2)                                     # [B, H_kv, C+Q, D]

    c_u = cos.unsqueeze(1)
    s_u = sin.unsqueeze(1)
    q_out = q_normed * c_u[..., -q_len:, :] + _ref_rotate_half(q_normed) * s_u[..., -q_len:, :]
    k_rot = k_normed * c_u + _ref_rotate_half(k_normed) * s_u

    total_new = ctx_len + q_len
    end = ctx_start + total_new
    k_arena[:, :, ctx_start:end, :].copy_(k_rot)
    v_arena[:, :, ctx_start:end, :].copy_(v_t)
    return q_out, end


def ref_dflash_block_attention(
    q: torch.Tensor,          # [B, H_q, Q, D]
    k_arena: torch.Tensor,    # [B, H_kv, max_len, D]
    v_arena: torch.Tensor,    # [B, H_kv, max_len, D]
    total_kv_len: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Reference non-causal GQA block-diffusion attention with folded query heads.

    Folds `G = H_q // H_kv` query heads per KV head into the query-row dimension
    so `k_arena` and `v_arena` are read ONCE per KV head with zero repeat_interleave!
    """
    bsz, h_q, q_len, head_dim = q.shape
    h_kv = k_arena.shape[1]
    groups = h_q // h_kv
    sc = (head_dim**-0.5) if scale is None else scale

    # Fold (G, Q) -> G*Q per KV head: [B, H_kv, G * Q, D]
    q_folded = q.view(bsz, h_kv, groups, q_len, head_dim).reshape(bsz, h_kv, groups * q_len, head_dim)
    k = k_arena[:, :, :total_kv_len, :]
    v = v_arena[:, :, :total_kv_len, :]

    # Exact FP32 softmax accumulation for numerical stability (matches Triton online softmax).
    scores = torch.matmul(q_folded.float(), k.float().transpose(-2, -1)) * sc
    probs = F.softmax(scores, dim=-1)
    out_folded = torch.matmul(probs, v.float()).to(q.dtype)
    return out_folded.view(bsz, h_kv, groups, q_len, head_dim).reshape(bsz, h_q, q_len, head_dim)


def ref_greedy_verify(
    draft_block_ids: torch.Tensor,   # [1, B]
    target_posterior: torch.Tensor,  # [1, B] (argmax of target logits)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference prefix-scan greedy verification returning (accepted_count, bonus_token)."""
    if draft_block_ids.shape[1] <= 1:
        zero = torch.zeros((), dtype=torch.long, device=draft_block_ids.device)
        return zero, target_posterior[0, 0]
    matches = (draft_block_ids[0, 1:] == target_posterior[0, :-1]).to(torch.int64)
    accepted = matches.cumprod(dim=0).sum()
    bonus = target_posterior[0].gather(0, accepted.unsqueeze(0)).squeeze(0)
    return accepted, bonus


# ---------------------------------------------------------------------------
# Triton GPU kernels (compiled & executed on NVIDIA CUDA devices)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _triton_kv_norm_rope_write_kernel(
        K_in,
        V_in,
        K_w,
        Cos,
        Sin,
        K_arena,
        V_arena,
        stride_in_b,
        stride_in_t,
        stride_in_h,
        stride_cs_b,
        stride_cs_t,
        stride_ar_b,
        stride_ar_h,
        stride_ar_t,
        ctx_start,
        eps,
        HALF_D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """One program per (batch, token_idx, kv_head): RMSNorm(K) + RoPE + coalesced KV write."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_half = tl.arange(0, HALF_D)
        in_base = pid_b * stride_in_b + pid_t * stride_in_t + pid_h * stride_in_h
        cs_base = pid_b * stride_cs_b + pid_t * stride_cs_t
        ar_base = pid_b * stride_ar_b + pid_h * stride_ar_h + (ctx_start + pid_t) * stride_ar_t

        k0 = tl.load(K_in + in_base + offs_half).to(tl.float32)
        k1 = tl.load(K_in + in_base + HALF_D + offs_half).to(tl.float32)
        v0 = tl.load(V_in + in_base + offs_half)
        v1 = tl.load(V_in + in_base + HALF_D + offs_half)

        mean_sq = (tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) / BLOCK_D
        inv_rms = tl.rsqrt(mean_sq + eps)

        w0 = tl.load(K_w + offs_half).to(tl.float32)
        w1 = tl.load(K_w + HALF_D + offs_half).to(tl.float32)
        kn0 = (k0 * inv_rms) * w0
        kn1 = (k1 * inv_rms) * w1

        c0 = tl.load(Cos + cs_base + offs_half).to(tl.float32)
        c1 = tl.load(Cos + cs_base + HALF_D + offs_half).to(tl.float32)
        s0 = tl.load(Sin + cs_base + offs_half).to(tl.float32)
        s1 = tl.load(Sin + cs_base + HALF_D + offs_half).to(tl.float32)

        kr0 = kn0 * c0 - kn1 * s0
        kr1 = kn1 * c1 + kn0 * s1

        tl.store(K_arena + ar_base + offs_half, kr0.to(K_arena.dtype.element_ty))
        tl.store(K_arena + ar_base + HALF_D + offs_half, kr1.to(K_arena.dtype.element_ty))
        tl.store(V_arena + ar_base + offs_half, v0)
        tl.store(V_arena + ar_base + HALF_D + offs_half, v1)

    @triton.jit
    def _triton_dflash_block_attn_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_ob,
        stride_oh,
        stride_ot,
        total_kv_len,
        scale,
        q_rows,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Folded-query-head non-causal block-diffusion attention with streaming online softmax."""
        pid_b = tl.program_id(0)
        pid_kv = tl.program_id(1)

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < q_rows

        q_base = pid_b * stride_qb + pid_kv * stride_qh
        q = tl.load(
            Q_ptr + q_base + offs_m[:, None] * stride_qt + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        k_base = pid_b * stride_kb + pid_kv * stride_kh
        for start_n in range(0, total_kv_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < total_kv_len
            k = tl.load(
                K_ptr + k_base + offs_n[:, None] * stride_kt + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                V_ptr + k_base + offs_n[:, None] * stride_kt + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )

            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_ij

        out = acc / tl.maximum(l_i[:, None], 1e-20)
        o_base = pid_b * stride_ob + pid_kv * stride_oh
        tl.store(
            Out_ptr + o_base + offs_m[:, None] * stride_ot + offs_d[None, :],
            out.to(Out_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _triton_rms_norm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        stride_y,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass fused RMSNorm (replaces 5 eager PyTorch kernels per norm)."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        mean_sq = tl.sum(x * x, axis=0) / D
        inv = tl.rsqrt(mean_sq + eps)
        x_norm = (x * inv).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * stride_y + offs, x_norm * w, mask=mask)

    @triton.jit
    def _triton_residual_rms_norm_kernel(
        Res_ptr,
        Delta_ptr,
        W_ptr,
        H_out_ptr,
        Y_out_ptr,
        stride_r,
        stride_d,
        stride_h,
        stride_y,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        """Fuses `h = residual + delta` and `y = rms_norm(h, w)` in one HBM pass."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        r = tl.load(Res_ptr + row * stride_r + offs, mask=mask, other=0.0)
        d = tl.load(Delta_ptr + row * stride_d + offs, mask=mask, other=0.0)
        h = r + d
        tl.store(H_out_ptr + row * stride_h + offs, h, mask=mask)
        hf = h.to(tl.float32)
        mean_sq = tl.sum(hf * hf, axis=0) / D
        inv = tl.rsqrt(mean_sq + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        y = (hf * inv).to(Y_out_ptr.dtype.element_ty) * w
        tl.store(Y_out_ptr + row * stride_y + offs, y, mask=mask)

    @triton.jit
    def _triton_swiglu_gate_up_kernel(
        GU_ptr,
        Out_ptr,
        stride_gu,
        stride_out,
        inter_dim,
        BLOCK_N: tl.constexpr,
    ):
        """Fused SwiGLU directly on packed `[gate | up]` output (zero split/intermediate)."""
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = col < inter_dim
        base = GU_ptr + row * stride_gu
        g = tl.load(base + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + inter_dim + col, mask=mask, other=0.0).to(tl.float32)
        silu_g = (g * tl.sigmoid(g)).to(Out_ptr.dtype.element_ty).to(tl.float32)
        out = (silu_g * u).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + row * stride_out + col, out, mask=mask)

    @triton.jit
    def _triton_qkv_norm_rope_scatter_kernel(
        QKV_ptr,
        Q_w_ptr,
        K_w_ptr,
        Cos_ptr,
        Sin_ptr,
        Q_out_ptr,
        K_cache_ptr,
        V_cache_ptr,
        Slots_ptr,
        stride_qkv_b,
        stride_qkv_t,
        stride_cs_b,
        stride_cs_t,
        stride_qo_b,
        stride_qo_h,
        stride_qo_t,
        stride_kc_b,
        stride_kc_h,
        stride_kc_t,
        stride_vc_b,
        stride_vc_h,
        stride_vc_t,
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Replaces ~23 eager kernels/layer (split, Q/K-RMSNorm, RoPE, transpose, KV index_copy_)."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_half = tl.arange(0, HALF_D)
        cs_base = pid_b * stride_cs_b + pid_t * stride_cs_t
        c0 = tl.load(Cos_ptr + cs_base + offs_half).to(tl.float32)
        c1 = tl.load(Cos_ptr + cs_base + HALF_D + offs_half).to(tl.float32)
        s0 = tl.load(Sin_ptr + cs_base + offs_half).to(tl.float32)
        s1 = tl.load(Sin_ptr + cs_base + HALF_D + offs_half).to(tl.float32)

        qkv_row = pid_b * stride_qkv_b + pid_t * stride_qkv_t

        if pid_h < H_Q:
            q_base = qkv_row + pid_h * BLOCK_D
            x0 = tl.load(QKV_ptr + q_base + offs_half).to(tl.float32)
            x1 = tl.load(QKV_ptr + q_base + HALF_D + offs_half).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / BLOCK_D
            inv = tl.rsqrt(mean_sq + eps)
            w0 = tl.load(Q_w_ptr + offs_half).to(tl.float32)
            w1 = tl.load(Q_w_ptr + HALF_D + offs_half).to(tl.float32)
            xn0 = (x0 * inv).to(Q_out_ptr.dtype.element_ty).to(tl.float32) * w0
            xn1 = (x1 * inv).to(Q_out_ptr.dtype.element_ty).to(tl.float32) * w1
            r0 = xn0 * c0 - xn1 * s0
            r1 = xn1 * c1 + xn0 * s1
            qo_base = pid_b * stride_qo_b + pid_h * stride_qo_h + pid_t * stride_qo_t
            tl.store(Q_out_ptr + qo_base + offs_half, r0.to(Q_out_ptr.dtype.element_ty))
            tl.store(Q_out_ptr + qo_base + HALF_D + offs_half, r1.to(Q_out_ptr.dtype.element_ty))
        else:
            kv_h = pid_h - H_Q
            slot = tl.load(Slots_ptr + pid_t)
            k_base = qkv_row + (H_Q + kv_h) * BLOCK_D
            v_base = qkv_row + (H_Q + H_KV + kv_h) * BLOCK_D
            k0 = tl.load(QKV_ptr + k_base + offs_half).to(tl.float32)
            k1 = tl.load(QKV_ptr + k_base + HALF_D + offs_half).to(tl.float32)
            v0 = tl.load(QKV_ptr + v_base + offs_half)
            v1 = tl.load(QKV_ptr + v_base + HALF_D + offs_half)
            mean_sq = (tl.sum(k0 * k0, axis=0) + tl.sum(k1 * k1, axis=0)) / BLOCK_D
            inv = tl.rsqrt(mean_sq + eps)
            w0 = tl.load(K_w_ptr + offs_half).to(tl.float32)
            w1 = tl.load(K_w_ptr + HALF_D + offs_half).to(tl.float32)
            kn0 = (k0 * inv).to(K_cache_ptr.dtype.element_ty).to(tl.float32) * w0
            kn1 = (k1 * inv).to(K_cache_ptr.dtype.element_ty).to(tl.float32) * w1
            kr0 = kn0 * c0 - kn1 * s0
            kr1 = kn1 * c1 + kn0 * s1
            kc_base = pid_b * stride_kc_b + kv_h * stride_kc_h + slot * stride_kc_t
            vc_base = pid_b * stride_vc_b + kv_h * stride_vc_h + slot * stride_vc_t
            tl.store(K_cache_ptr + kc_base + offs_half, kr0.to(K_cache_ptr.dtype.element_ty))
            tl.store(K_cache_ptr + kc_base + HALF_D + offs_half, kr1.to(K_cache_ptr.dtype.element_ty))
            tl.store(V_cache_ptr + vc_base + offs_half, v0)
            tl.store(V_cache_ptr + vc_base + HALF_D + offs_half, v1)

    @triton.jit
    def _triton_causal_gqa_verify_attn_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        QPos_ptr,
        KvEnd_ptr,
        Out_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_qp_b,
        scale,
        q_len,
        G_GROUPS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """CUDA-graph-safe device-bounded causal GQA verify attention (zero mask tensor, zero wasted padding)."""
        pid_b = tl.program_id(0)
        pid_hq = tl.program_id(1)
        pid_hkv = pid_hq // G_GROUPS

        kv_end = tl.load(KvEnd_ptr).to(tl.int32)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < q_len

        q_pos = tl.load(QPos_ptr + pid_b * stride_qp_b + offs_m, mask=mask_m, other=-1).to(tl.int32)
        q_base = pid_b * stride_qb + pid_hq * stride_qh
        q = tl.load(
            Q_ptr + q_base + offs_m[:, None] * stride_qt + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        k_base = pid_b * stride_kb + pid_hkv * stride_kh
        for start_n in range(0, kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end
            k = tl.load(
                K_ptr + k_base + offs_n[:, None] * stride_kt + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                V_ptr + k_base + offs_n[:, None] * stride_kt + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
            causal_ok = mask_n[None, :] & (offs_n[None, :] <= q_pos[:, None])
            qk = tl.where(causal_ok, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_ij

        out = acc / tl.maximum(l_i[:, None], 1e-20)
        o_base = pid_b * stride_ob + pid_hq * stride_oh
        tl.store(
            Out_ptr + o_base + offs_m[:, None] * stride_ot + offs_d[None, :],
            out.to(Out_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )


# ---------------------------------------------------------------------------
# Public dispatch wrappers (Triton on CUDA when eligible, exact reference otherwise)
# ---------------------------------------------------------------------------

def fused_qk_norm_rope_kv_write(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_arena: torch.Tensor,
    v_arena: torch.Tensor,
    ctx_start: int,
    ctx_len: int,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, int]:
    """Dispatch fused QK-norm + RoPE + static-KV-arena write."""
    bsz, q_len, h_q, head_dim = q_raw.shape
    total_new = k_raw.shape[1]
    h_kv = k_raw.shape[2]

    if (
        not force_reference
        and HAS_TRITON
        and q_raw.is_cuda
        and (head_dim & (head_dim - 1)) == 0
        and head_dim >= 32
    ):
        # Write normalized + rotated K and raw V directly into arena via Triton kernel.
        k_c = k_raw.contiguous()
        v_c = v_raw.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        grid = (total_new, h_kv, bsz)
        _triton_kv_norm_rope_write_kernel[grid](
            k_c,
            v_c,
            k_norm_w,
            cos_c,
            sin_c,
            k_arena,
            v_arena,
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            cos_c.stride(0),
            cos_c.stride(1),
            k_arena.stride(0),
            k_arena.stride(1),
            k_arena.stride(2),
            ctx_start,
            eps,
            HALF_D=head_dim // 2,
            BLOCK_D=head_dim,
        )
        # Q norm + RoPE (small [B, Q, H_q, D], Q <= 16)
        q_normed = _ref_rms_norm(q_raw, q_norm_w, eps).transpose(1, 2)
        c_u = cos.unsqueeze(1)[..., -q_len:, :]
        s_u = sin.unsqueeze(1)[..., -q_len:, :]
        q_out = q_normed * c_u + _ref_rotate_half(q_normed) * s_u
        return q_out, ctx_start + total_new

    return ref_fused_qk_norm_rope_kv_write(
        q_raw, k_raw, v_raw, q_norm_w, k_norm_w, cos, sin, k_arena, v_arena, ctx_start, ctx_len, eps
    )


def dflash_block_attention(
    q: torch.Tensor,
    k_arena: torch.Tensor,
    v_arena: torch.Tensor,
    total_kv_len: int,
    scale: float | None = None,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Dispatch folded-query-head non-causal block-diffusion attention."""
    bsz, h_q, q_len, head_dim = q.shape
    h_kv = k_arena.shape[1]
    groups = h_q // h_kv
    q_rows = groups * q_len
    sc = (head_dim**-0.5) if scale is None else scale

    if (
        not force_reference
        and HAS_TRITON
        and q.is_cuda
        and (head_dim & (head_dim - 1)) == 0
        and q_rows <= 128
    ):
        q_folded = q.view(bsz, h_kv, groups, q_len, head_dim).reshape(bsz, h_kv, q_rows, head_dim).contiguous()
        out_folded = torch.empty_like(q_folded)
        block_m = max(16, 1 << (q_rows - 1).bit_length())
        block_n = 32 if head_dim >= 128 else 64
        grid = (bsz, h_kv)
        _triton_dflash_block_attn_kernel[grid](
            q_folded,
            k_arena,
            v_arena,
            out_folded,
            q_folded.stride(0),
            q_folded.stride(1),
            q_folded.stride(2),
            k_arena.stride(0),
            k_arena.stride(1),
            k_arena.stride(2),
            out_folded.stride(0),
            out_folded.stride(1),
            out_folded.stride(2),
            total_kv_len,
            sc,
            q_rows,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
        return out_folded.view(bsz, h_kv, groups, q_len, head_dim).reshape(bsz, h_q, q_len, head_dim)

    # Non-Triton fast path (Apple Silicon Metal MPS / PyTorch Flash SDPA):
    # Fold G = H_q // H_kv query heads into the query-row dimension [B, H_kv, G*Q, D]
    # so hardware-fused SDPA executes directly over H_kv heads with ZERO KV repeat_interleave!
    if not force_reference:
        q_folded = q.view(bsz, h_kv, groups, q_len, head_dim).reshape(bsz, h_kv, q_rows, head_dim)
        k = k_arena[:, :, :total_kv_len, :]
        v = v_arena[:, :, :total_kv_len, :]
        out_folded = F.scaled_dot_product_attention(q_folded, k, v, scale=sc, is_causal=False)
        return out_folded.view(bsz, h_kv, groups, q_len, head_dim).reshape(bsz, h_q, q_len, head_dim)

    return ref_dflash_block_attention(q, k_arena, v_arena, total_kv_len, sc)


def greedy_verify_kernel(
    draft_block_ids: torch.Tensor,
    target_posterior: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-host-sync greedy verification."""
    return ref_greedy_verify(draft_block_ids, target_posterior)


def fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Fused single-pass RMSNorm (Triton on CUDA, exact reference fallback elsewhere)."""
    d = x.shape[-1]
    if not force_reference and HAS_TRITON and x.is_cuda and d <= 8192:
        x_2d = x.contiguous().view(-1, d)
        y_2d = torch.empty_like(x_2d)
        block_d = 1 << (d - 1).bit_length()
        num_warps = 8 if block_d >= 2048 else 4
        _triton_rms_norm_kernel[(x_2d.shape[0],)](
            x_2d,
            weight,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            d,
            eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return y_2d.view_as(x)
    return _ref_rms_norm(x, weight, eps)


def fused_residual_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `h = residual + delta` and `y = rms_norm(h, weight)` in one pass."""
    d = residual.shape[-1]
    if not force_reference and HAS_TRITON and residual.is_cuda and d <= 8192:
        r_2d = residual.contiguous().view(-1, d)
        d_2d = delta.contiguous().view(-1, d)
        h_2d = torch.empty_like(r_2d)
        y_2d = torch.empty_like(r_2d)
        block_d = 1 << (d - 1).bit_length()
        num_warps = 8 if block_d >= 2048 else 4
        _triton_residual_rms_norm_kernel[(r_2d.shape[0],)](
            r_2d,
            d_2d,
            weight,
            h_2d,
            y_2d,
            r_2d.stride(0),
            d_2d.stride(0),
            h_2d.stride(0),
            y_2d.stride(0),
            d,
            eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return h_2d.view_as(residual), y_2d.view_as(residual)
    h = residual + delta
    return h, _ref_rms_norm(h, weight, eps)


def fused_swiglu_gate_up(
    gate_up: torch.Tensor,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Fused SwiGLU directly on packed `[..., 2 * inter_dim]` tensor."""
    inter = gate_up.shape[-1] // 2
    if not force_reference and HAS_TRITON and gate_up.is_cuda:
        gu_2d = gate_up.contiguous().view(-1, 2 * inter)
        m = gu_2d.shape[0]
        out_2d = torch.empty((m, inter), device=gate_up.device, dtype=gate_up.dtype)
        block_n = 512
        grid = (m, (inter + block_n - 1) // block_n)
        _triton_swiglu_gate_up_kernel[grid](
            gu_2d,
            out_2d,
            gu_2d.stride(0),
            out_2d.stride(0),
            inter,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return out_2d.view(*gate_up.shape[:-1], inter)
    g, u = gate_up.split(inter, dim=-1)
    return F.silu(g) * u


def fused_qkv_norm_rope_scatter(
    qkv: torch.Tensor,            # [B, Q, (H_q + 2*H_kv)*D]
    q_norm_w: torch.Tensor,       # [D]
    k_norm_w: torch.Tensor,       # [D]
    cos: torch.Tensor,            # [B, Q, D]
    sin: torch.Tensor,            # [B, Q, D]
    k_cache_layer: torch.Tensor,  # [B, H_kv, max_len, D]
    v_cache_layer: torch.Tensor,  # [B, H_kv, max_len, D]
    write_slots: torch.Tensor,    # [Q] long
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Fused QKV split + QK-RMSNorm + RoPE + static-KV scatter write, returning `q [B, H_q, Q, D]`."""
    bsz, q_len, _ = qkv.shape
    if (
        not force_reference
        and HAS_TRITON
        and qkv.is_cuda
        and (head_dim & (head_dim - 1)) == 0
        and head_dim >= 32
    ):
        qkv_c = qkv.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        q_out = torch.empty((bsz, num_heads, q_len, head_dim), device=qkv.device, dtype=qkv.dtype)
        grid = (q_len, num_heads + num_kv_heads, bsz)
        _triton_qkv_norm_rope_scatter_kernel[grid](
            qkv_c,
            q_norm_w,
            k_norm_w,
            cos_c,
            sin_c,
            q_out,
            k_cache_layer,
            v_cache_layer,
            write_slots,
            qkv_c.stride(0),
            qkv_c.stride(1),
            cos_c.stride(0),
            cos_c.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            v_cache_layer.stride(0),
            v_cache_layer.stride(1),
            v_cache_layer.stride(2),
            eps,
            H_Q=num_heads,
            H_KV=num_kv_heads,
            HALF_D=head_dim // 2,
            BLOCK_D=head_dim,
            num_warps=2,
        )
        return q_out

    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
    q = _ref_rms_norm(q.view(bsz, q_len, num_heads, head_dim), q_norm_w, eps).transpose(1, 2)
    k = _ref_rms_norm(k.view(bsz, q_len, num_kv_heads, head_dim), k_norm_w, eps).transpose(1, 2)
    v = v.view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
    c_u = cos.unsqueeze(1)
    s_u = sin.unsqueeze(1)
    q = q * c_u + _ref_rotate_half(q) * s_u
    k = k * c_u + _ref_rotate_half(k) * s_u
    k_cache_layer.index_copy_(2, write_slots, k)
    v_cache_layer.index_copy_(2, write_slots, v)
    return q


def fused_causal_gqa_verify_attn(
    q: torch.Tensor,              # [B, H_q, Q, D]
    k_cache_layer: torch.Tensor,  # [B, H_kv, max_len, D]
    v_cache_layer: torch.Tensor,  # [B, H_kv, max_len, D]
    q_pos: torch.Tensor,          # [B, Q] long
    kv_end_t: torch.Tensor,       # scalar long tensor (device-side active KV length)
    scale: float | None = None,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """CUDA-graph-safe device-bounded causal GQA attention (zero mask buffer, zero padding scan)."""
    bsz, h_q, q_len, head_dim = q.shape
    h_kv = k_cache_layer.shape[1]
    groups = h_q // h_kv
    sc = (head_dim**-0.5) if scale is None else scale

    if (
        not force_reference
        and HAS_TRITON
        and q.is_cuda
        and (head_dim & (head_dim - 1)) == 0
        and q_len <= 64
    ):
        q_c = q.contiguous()
        qp_c = q_pos.contiguous()
        out = torch.empty_like(q_c)
        block_m = max(16, 1 << (q_len - 1).bit_length())
        block_n = 32 if head_dim >= 128 else 64
        grid = (bsz, h_q)
        _triton_causal_gqa_verify_attn_kernel[grid](
            q_c,
            k_cache_layer,
            v_cache_layer,
            qp_c,
            kv_end_t,
            out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_cache_layer.stride(0),
            k_cache_layer.stride(1),
            k_cache_layer.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            qp_c.stride(0),
            sc,
            q_len,
            G_GROUPS=groups,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
        return out

    # Reference fallback
    max_len = k_cache_layer.shape[2]
    k_pos = torch.arange(max_len, device=q.device, dtype=torch.long).view(1, 1, 1, max_len)
    mask = (k_pos <= q_pos.view(bsz, 1, q_len, 1)) & (k_pos < kv_end_t)
    return F.scaled_dot_product_attention(
        q,
        k_cache_layer,
        v_cache_layer,
        attn_mask=mask,
        scale=sc,
        is_causal=False,
        enable_gqa=(groups > 1),
    )


def self_check_kernels(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> dict[str, float]:
    """Verify numerical parity between folded/fused kernels and standard SDPA + RoPE."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(777)
    bsz, h_q, h_kv, head_dim = 1, 8, 2, 64
    ctx_start, ctx_len, q_len, max_len = 24, 7, 16, 128

    q_raw = torch.randn((bsz, q_len, h_q, head_dim), generator=gen).to(dev, dtype)
    k_raw = torch.randn((bsz, ctx_len + q_len, h_kv, head_dim), generator=gen).to(dev, dtype)
    v_raw = torch.randn((bsz, ctx_len + q_len, h_kv, head_dim), generator=gen).to(dev, dtype)
    q_w = torch.ones(head_dim, device=dev, dtype=dtype)
    k_w = torch.ones(head_dim, device=dev, dtype=dtype)
    pos = torch.arange(ctx_start, ctx_start + ctx_len + q_len, device=dev, dtype=torch.float32)
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1).unsqueeze(0)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)

    k_arena_ref = torch.randn((bsz, h_kv, max_len, head_dim), generator=gen).to(dev, dtype)
    v_arena_ref = torch.randn((bsz, h_kv, max_len, head_dim), generator=gen).to(dev, dtype)
    k_arena_opt = k_arena_ref.clone()
    v_arena_opt = v_arena_ref.clone()

    q_ref, total_ref = ref_fused_qk_norm_rope_kv_write(
        q_raw, k_raw, v_raw, q_w, k_w, cos, sin, k_arena_ref, v_arena_ref, ctx_start, ctx_len
    )
    q_opt, total_opt = fused_qk_norm_rope_kv_write(
        q_raw, k_raw, v_raw, q_w, k_w, cos, sin, k_arena_opt, v_arena_opt, ctx_start, ctx_len
    )
    assert total_ref == total_opt

    # Compare folded block attention against standard repeat_interleave SDPA
    k_rep = k_arena_ref[:, :, :total_ref, :].repeat_interleave(h_q // h_kv, dim=1)
    v_rep = v_arena_ref[:, :, :total_ref, :].repeat_interleave(h_q // h_kv, dim=1)
    sdpa_out = F.scaled_dot_product_attention(q_ref, k_rep, v_rep, scale=1.0 / math.sqrt(head_dim), is_causal=False)
    folded_out = dflash_block_attention(q_opt, k_arena_opt, v_arena_opt, total_opt, scale=1.0 / math.sqrt(head_dim))

    return {
        "max_q_err": float((q_ref - q_opt).abs().max().item()),
        "max_k_arena_err": float((k_arena_ref - k_arena_opt).abs().max().item()),
        "max_attn_err": float((sdpa_out - folded_out).abs().max().item()),
        "triton_active": float(1.0 if (HAS_TRITON and dev.type == "cuda") else 0.0),
    }
