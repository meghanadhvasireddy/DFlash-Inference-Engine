# Live Upstream vLLM & SGLang DFlash Audit (2026-12-23)

Before committing engineering effort to production serving optimizations, we audited
`vllm-project/vllm` and `sgl-project/sglang` via the GitHub API on **2026-12-23** to avoid
duplicating merged or active community PRs.

## Ecosystem Snapshot
- **`vllm-project/vllm`**: **362 merged PRs** touching DFlash/DFlash2; **1,312 total issues/PRs**.
- **`sgl-project/sglang`**: **843 merged PRs** touching DFlash/DFlash2.

## Key Tracked Upstream PRs & Issues

| Repo | ID | Status | Title | Overlap with DFlash Engine |
| :--- | :--- | :--- | :--- | :--- |
| vLLM | `#74608` | **Merged** (2026-12-22) | Price adaptive verification KV reads separately from tokens | Validates our 2D KV+token roofline cost model. |
| vLLM | `#73223` | Open | Price adaptive verification with 2D live cost | Focuses on verify pricing; does not couple draft-block narrowing + KV eviction. |
| vLLM | `#63532` | Open | Support AdaFlash length heads with DFlash adaptive verification | Requires a **trained** length head; our controller is **100% training-free**. |
| vLLM | `#66612` | Open | Narrow the DFlash/DFlash2 draft block to the scheduled K under dynamic SD | Complementary plumbing; our 2D roofline controller supplies optimal `K` without training. |
| vLLM | `#70697` | Open | Fused Triton ops for DFlash/DFlash2 Qwen3 drafters | Covers vLLM-internal fused ops; our standalone speedrun engine addresses `z-lab/dflash` directly. |
| vLLM | `#72422` | Open | Batch native context KV writes for DFlash and DFlash2 | Batches context KV inserts across layers; orthogonal to our KV eviction & block narrowing. |
| vLLM | `#72991` | **Open Bug** | `enable_adaptive_verification` corrupts output tokens with MTP and DFlash | Direct motivation for our SHA-256 token-exactness audit suite (`dflash_engine audit`). |
| vLLM | `#65468` | **Open Bug** | DSD K=0: draft-KV retention cost under batch-size ladders + tier-edge release | **Primary non-duplicative upstream target**: implemented & tested in `vllm_integration/adaptive_scheduler_patch.py`. |
| vLLM | `#75894` | **Open Bug** | DFlash-2 disables sliding-window KV eviction (14.2x -> ~2x KV capacity at 1M) | Open long-context KV lifecycle gap. |
| SGLang | `#34171` | Open | Add AdaFlash adaptive verification for DFlash | Trained head approach in SGLang. |
| SGLang | `#55442` | Closed (unmerged) | dflash: Add opt-in training-free uniform adaptive verify widths | Demonstrates clear demand for clean training-free adaptive block widths. |

## Non-Duplicative Positioning of DFlash Engine

1. **Standalone Table 1 Speedrun Engine**: Upstream `z-lab/dflash/dflash/model.py` remains completely unoptimized eager PyTorch.
2. **Training-Free 2D-Roofline Adaptive Block Sizing**: Works on any released DFlash checkpoint without retraining AdaFlash length heads.
3. **Tier-Edge Draft-KV Eviction & Clean Re-Entry (vLLM `#65468`)**: Reclaims stranded draft-KV memory during compute-bound $K=0$ spikes.
4. **Mandatory Token-Exactness Auditing (addresses vLLM `#72991`)**: Catches silent token corruption automatically across all adaptive & fused paths.
