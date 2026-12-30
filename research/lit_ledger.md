# Speculative Decoding & Block-Diffusion Inference Optimization: Mechanism Ledger & Gaps

Survey date: **2026-12-23**. Scope: speculative decoding, diffusion-based parallel drafting,
adaptive verification/block sizing, and production serving optimizations (vLLM / SGLang), 2023–2026.

**Method.** Primary sources: arXiv papers (`2602.06036`, `2503.01840`, `2408.11049`, `2504.18583`,
`2510.02358`, `2511.00606`), direct code inspection of `z-lab/dflash` (`model.py`, `model_mlx.py`,
`benchmark.py`), and live GitHub API audits of `vllm-project/vllm` and `sgl-project/sglang`.

---

## 0. Summary & Positioning

- **Autoregressive drafting has hit a sequential wall.** EAGLE-3 (`arXiv:2503.01840`) caps at ~2.0–2.3×
  speedup on Qwen3-8B because drafting $\gamma$ tokens requires $\gamma$ sequential forward passes,
  forcing a 1-layer draft model whose acceptance length saturates around $\tau \approx 3.0\text{--}3.7$.
- **Block-diffusion drafting (DFlash, ICML 2026) shifts the Pareto frontier** to 4.86× average
  (6.08× MATH-500, $\tau = 7.87$) by generating all 15 draft tokens in one 5-layer parallel forward pass
  conditioned via KV injection of 5 target hidden layers.
- **Systems gap #1 (Reference implementation overhead):** In DFlash Table 1 (`Qwen3-8B`, H200),
  average $\tau = 6.49$ while average speedup is $4.86\times$ — leaving **33.5% pure systems overhead**
  (and **54.2% on MT-Bench** where $\tau=4.24$ yields only $2.75\times$). Direct inspection of
  `z-lab/dflash/dflash/model.py` reveals all-36-layer hidden-state retention, per-step `DynamicCache`
  concatenation and cropping, 4 separate draft K/V GEMMs per layer, per-step `.item()` host syncs,
  and zero CUDA-graph / Triton kernel fusion.
- **Systems gap #2 (Concurrency & long-context collapse with fixed $B=16$):** In DFlash Table 3
  (SGLang B200) and Table 12 (vLLM), speedup drops sharply as concurrency scales from $C=1$ to $C=32$
  (e.g., Qwen3.5-9B MT-Bench: $3.0\times \to 1.3\times$; Qwen3-8B MATH-500: $5.1\times \to 2.8\times$).
  Section 5.5.4 explicitly leaves **adaptive block-size scheduling** as future work.
- **Production vLLM gap #3 (Non-duplicative Dec 2026 audit):** While vLLM already has 362 merged
  DFlash PRs (including KV-aware adaptive verify pricing `#74608`) and open PRs for trained AdaFlash
  heads (`#63532`) and fused Qwen3 Triton kernels (`#70697`), **training-free 2D-roofline block narrowing**
  coupled with **tier-edge draft-KV eviction at $K=0$** (open issue `#65468`) and **mandatory token-exactness
  auditing** (open corruption bug `#72991`) remain genuinely open.

---

## 1. Mechanism Ledger

| Method / System | Year | Drafting Mechanism | Conditioning | Adaptive Budget | Serving / Kernel Stack | Exactness |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Speculative Decoding** (Leviathan et al.) | 2023 | Autoregressive small LLM | None | Fixed $\gamma$ | Reference | Lossless |
| **Medusa** (Cai et al.) | 2024 | Multi-head MLP + tree attn | Final target layer | Static tree | vLLM / TRT-LLM | Lossless (greedy/rej) |
| **EAGLE-1/2/3** (Li et al.) | 2024–25 | 1-layer AR + dynamic tree | Input fusion (top/multi layers) | Confidence tree (EAGLE-2) | vLLM / SGLang | Lossless |
| **MagicDec** (Sadhukhan et al.) | 2024–25 | AR draft + sparse KV | None | Batch/context roofline | Custom / FlashInfer | Lossless |
| **PARD** (An et al.) | 2025 | Parallel masked AR adapter | None | Fixed | Transformers | Lossless |
| **DiffuSpec / SpecDiff-2** | 2025 | Large 7B dLLM drafter | None / alignment | Fixed / search | Heavy (7B footprint) | Lossless |
| **DFlash** (Chen et al., ICML'26) | 2026 | 5-layer block diffusion ($B=16$) | **KV injection** (5 target layers) | Fixed $B=16$ (§5.5.4 future work) | Eager PyTorch / SGLang / vLLM / MLX | Lossless |
| **DFlash-2** (Inco AI) | 2026 | Block diffusion + dynamic causal conv + CandidateSelector | KV injection | Fixed | SGLang / vLLM / MLX | Lossless |
| **AdaFlash** (vLLM `#63532`, SGLang `#34171`) | 2026 | DFlash + **trained** length head | KV injection | Learned per-step length | Open PRs in vLLM / SGLang | Lossless (bug `#72991` open) |
| **DFlash Engine (Ours)** | 2026 | Packed 5-layer DFlash + static KV arena + Triton folded block attn | Selective 5-layer hooks + single-GEMM KV projection | **Training-free 2D-roofline** $B^*(C, L, \hat{\alpha})$ + **tier-edge KV eviction** (`#65468`) | Standalone CUDA-graph/Triton + MLX + vLLM patch | **100% SHA-256 audited greedy exact** |
