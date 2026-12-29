# Training-Free Adaptive Block Sizing (DFlash §5.5.4) & Draft-KV Retention

## 1. Motivation from DFlash Section 5.5.4

In Table 8 of *DFlash* (`arXiv:2602.06036`), Chen et al. demonstrate an asymmetric generalization property:
a DFlash drafter trained at block size $B_{\text{train}} = 16$ generalizes to smaller inference block sizes
($B \in \{2, 4, 8, 12, 16\}$) with minimal acceptance degradation, whereas $B_{\text{train}} = 8$ does not generalize upward.
The authors explicitly note:

> *"In practical serving scenarios, large blocks can increase verification cost under compute-bound settings (e.g., large batch sizes); reducing the block size in such cases can therefore yield better overall speedup. We leave adaptive block-size scheduling to future work."*

## 2. Analytical Formulation

Under Equation (1) of the paper, expected per-output-token latency at block size $B$, serving concurrency $C$,
and context length $L_{\text{ctx}}$ is:

$$L(B, C, L_{\text{ctx}}) = \frac{T_{\text{draft}}(B, C, L_{\text{ctx}}) + T_{\text{verify}}(B, C, L_{\text{ctx}})}{\mathbb{E}[\tau(B; \hat{\alpha})]}$$

where the expected accepted tokens (including the target bonus token) under effective per-position agreement
probability $\hat{\alpha} \in [0, 1)$ is:

$$\mathbb{E}[\tau(B; \hat{\alpha})] = 1 + \sum_{k=1}^{B-1} \hat{\alpha}^k = \frac{1 - \hat{\alpha}^B}{1 - \hat{\alpha}}$$

### Why 1D Pricing Fails (and Why 2D Roofline Matters)

Standard 1D verification cost tables conflate **weight bandwidth**, **KV-cache read bytes** ($\propto C \cdot L_{\text{ctx}}$),
and **Tensor Core FLOP compute** ($\propto C \cdot B$):
- When $C \cdot B < N^*_{\text{ridge}}$ (e.g., $C = 1$ on H200 where $N^*_{\text{ridge}} \approx 198$ tokens), target verification is
  memory-bandwidth bound: verifying $B=16$ costs nearly the same as $B=1$, so larger $B$ wins whenever $\tau(B)$ still grows.
- When $C \cdot B > N^*_{\text{ridge}}$ (e.g., $C = 16, 32, 64$ in production vLLM serving), verification enters the **compute-bound**
  regime where $T_{\text{verify}} \propto B$. On lower-$\tau$ workloads (MT-Bench $\tau=4.24$, or base-trained drafters at long context
  $L_{\text{ctx}} \ge 8\text{K}$ per Table 4), verifying 16 tokens wastes >70% of Tensor Core FLOPs on rejected draft tokens!

## 3. Training-Free Controller Design (`EntropyRooflineController`)

Unlike `AdaFlash` (vLLM `#63532`, SGLang `#34171`), which requires training an auxiliary length-prediction head,
`EntropyRooflineController` requires **zero training and zero checkpoint changes**:
1. **Right-censored EWMA acceptance estimation**: Tracks realized $\hat{\alpha}_t$ with right-censored MLE adjustment
   when an entire block is accepted ($\tau = B$) so the controller smoothly probes upward when predictability returns.
2. **Draft confidence blending**: Optionally incorporates mean draft max-probability confidence (zero extra forward passes).
3. **Discrete CUDA-graph bucket optimization**: Evaluates $L(B, C, L_{\text{ctx}})$ only over pre-captured CUDA-graph buckets
   $B \in \{1, 2, 4, 8, 12, 16\}$ with hysteresis ($\delta = 3\%$) to prevent graph switching churn.
4. **Periodic upward probe from $K=0$**: If high concurrency drops the scheduler to $B=1$ ($K=0$), a low-frequency probe
   re-checks predictability when concurrency eases or the generation phase shifts.

## 4. Solving Draft-KV Memory Stranding at $K=0$ (vLLM `#65468`)

When adaptive speculation enters the $K=0$ tier under heavy concurrency, stock vLLM leaves each request's draft-KV
blocks allocated until request completion—stranding ~9% of the KV pool. `DraftKVRetentionController` releases draft-KV
blocks after `evict_after_k0_steps` consecutive $K=0$ steps and tracks `resync_from_pos` so re-entry into $B \ge 2$
remains 100% lossless and contiguous.
