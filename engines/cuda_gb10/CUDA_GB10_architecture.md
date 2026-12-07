# NVIDIA DGX Spark (GB10 / `sm_121`) AR4JA LDPC Decoder Architecture

**Author:** Dr. Christopher R. Jones  
**Target Platform:** NVIDIA DGX Spark (`spark-0` / `GB10`, Blackwell `sm_121`, CUDA 13.0, 48 SMs / 6,144 CUDA Cores)  
**Target Code:** CCSDS AR4JA Rate-1/2 LDPC ($K = 1024, N = 2560, M = 1536, P = 512, N_{\mathrm{tx}} = 2048, Z = 128$)  
**Decoder Algorithm:** Row-Layered Gauss-Seidel Approximate-Min\* (MILCOM 2003) with Full Extrinsics & Damping ($\beta = 0.9375 = 15/16$)  
**Engine Location:** `engines/cuda_gb10/` (Branch: `dgx-spark-cuda`)

---

## 1. Executive Summary & Platform Comparison

The `cuda_gb10` engine is a **100% native NVIDIA CUDA 13.0 (`sm_121`)** port of the CCSDS AR4JA Rate-1/2 Monte Carlo LDPC decoder, engineered specifically for the **NVIDIA GB10 Blackwell** memory and register hierarchy on a single DGX Spark. It is completely isolated from Tenstorrent `tt-metal`/SFPI tooling while preserving exact algorithmic, scheduling, and CSV-output compatibility with the QuietBox 2 (QB2) 4-chip Blackhole mesh baseline.

### Key Verified Achievements (Single DGX Spark GB10)
- **Zero Register Spills (`0 bytes spill stores / 0 bytes spill loads`)** across all three decoder kernels (`bf16`, `fp32`, `fp16x2`) and the statistical noise validator (`ptxas -v`).
- **100% Bit-Exact Gatekeeper Verification (`--verify`):** `0` LLR mismatches in `bf16` (IEEE RNE) and `0.00e+00` max absolute error in `fp32` against the Golden CPU reference across `1.4 dB` and `2.0 dB` for `1`, `5`, and `200` iterations.
- **Deep-Tail AWGN Fidelity (`9.49σ` Ceiling):** Stateless counter-based **Philox-4x32-10** with 64-bit integer entropy mapped to normalized IEEE FP32 + exact IEEE `logf`/`sincosf`, validated across **1,000,000,000 samples** in `0.031 s` (`32.17 Gsamples/s`, `Variance = 1.000033`, `Max |Z| = 6.1442σ`).
- **Sustained Single-Chip Decoding Throughput:**
  - **`fp16x2` (2 CWs/blk, `__half2` SIMD, $\pm 512$ clamp, 64-bit AWGN):** **`22.65 Gsps`** at `2.00 dB` (up to **`28.57 Gsps`** at `2.20 dB`, `337M` blocks in `24.16 s`, `FER = 7.42e-08`).
  - **`fp32` (1 CW/blk, pure IEEE FP32):** **`14.86 Gsps`** at `2.00 dB`.
  - **`bf16` (1 CW/blk, bit-exact BF16-RNE):** **`9.25 Gsps`** at `2.00 dB`.

### Live Hardware Architecture Comparison: Blackhole Tensix vs. GB10 CUDA

| Architectural Dimension | Tenstorrent Blackhole (**1 Chip** / **4-Chip QB2 Mesh**) | NVIDIA GB10 (**1 DGX Spark**, `sm_121`) |
| :--- | :--- | :--- |
| **Compute Units** | 110 Tensix cores / chip (**440** across 2×2 QB2) | **48** Streaming Multiprocessors (SMs) |
| **Vector / Scalar ALU Lanes** | 32-lane SFPU/core → 3,520 (1 chip) / **14,080** (QB2) | 128 CUDA cores/SM → **6,144** CUDA cores |
| **Clock Rate** | 1.35 GHz nominal (1.40 GHz `FORCE_AICLK`) | **2.42 GHz** base/app, **3.00 GHz** max boost |
| **Execution Model** | Explicit MIMD (5 RV32 cores/Tensix: BRISC, NCRISC, TRISC0/1/2) | Hardware-scheduled SIMT (4 warp schedulers/SM, up to 48 warps/SM) |
| **Register File / Core (SM)** | 8 SFPU LRegs (**1 KB**) + 4 KB DEST (`64×32×16b`) | **65,536 × 32-bit regs/SM = 256 KB/SM** (**12 MB** chip-wide) |
| **On-Chip Scratchpad (SRAM)** | **1.5 MB explicit L1 SRAM/core** (660 MB QB2) | **100 KB Shared Memory/SM** (4.8 MB chip-wide) + **24 MB L2** |
| **Main Memory** | GDDR6 (bypassed during decode) | **128 GB unified LPDDR5X** (256-bit @ 8,533 MT/s ≈ 273 GB/s, bypassed during decode) |
| **LDPC Working-Set Mapping** | $L_v$ (20 KB) & $R_{m,d}$ (80 KB) in L1 SRAM; 512-bit DMA gather/scatter | **$L_v$ (5–10 KB) in Shared Memory**; **$R_{m,d}$ (60 edges/thread) 100% in Registers** |
| **Sustained AR4JA Throughput** | **4.91–5.48 Gsps** (4-chip QB2) / ~1.35 Gsps (1 chip) | **9.25–22.65 Gsps** (64b AWGN @ 2.0 dB) / **28.57 Gsps** (@ 2.2 dB) |

---

## 2. CCSDS AR4JA Rate-1/2 Protograph & Conflict-Free Layer Decomposition

The CCSDS AR4JA Rate-1/2 parity-check matrix ($1536 \times 2560$, $K=1024$, $P=512$ punctured variable nodes `2048..2559`) is constructed in `matrices/makeH_AR4JA.m` as a $3 \times 5$ block array of $512 \times 512$ matrices:

$$\mathbf{H} = \begin{bmatrix}
\mathbf{0} & \mathbf{0} & \mathbf{I} & \mathbf{0} & \mathbf{I} + \mathbf{\Pi}_1 \\
\mathbf{I} & \mathbf{I} & \mathbf{0} & \mathbf{I} & \mathbf{\Pi}_2 + \mathbf{\Pi}_3 + \mathbf{\Pi}_4 \\
\mathbf{I} & \mathbf{\Pi}_5 + \mathbf{\Pi}_6 & \mathbf{0} & \mathbf{\Pi}_7 + \mathbf{\Pi}_8 & \mathbf{I}
\end{bmatrix}$$

Each $\mathbf{\Pi}_k$ ($k \in \{1 \dots 8\}$) is itself a $4 \times 4$ array of $Z \times Z$ ($Z = 128$) circulant permutation matrices governed by block-column offset $\theta(k) \in \{0, 1, 2, 3\}$ and cyclic shift $\phi(k, q)$.

### Structural Proof of Zero Intra-Layer Conflicts
Because every multi-weight block sum in $\mathbf{H}$ uses **strictly distinct $\theta(k) \bmod 4$ values**:
- $\mathbf{I} + \mathbf{\Pi}_1$: $\theta \in \{0, 3\}$
- $\mathbf{\Pi}_2 + \mathbf{\Pi}_3 + \mathbf{\Pi}_4$: $\theta \in \{0, 1, 2\}$
- $\mathbf{\Pi}_5 + \mathbf{\Pi}_6$: $\theta \in \{2, 3\}$
- $\mathbf{\Pi}_7 + \mathbf{\Pi}_8$: $\theta \in \{0, 1\}$

every $Z = 128$-row sub-layer touches **strictly disjoint 128-node variable column blocks**. Consequently:
1. All **128 check nodes** in a layer can execute **simultaneously in 1 lockstep barrier (`__syncthreads()`)** with **zero Read-After-Write (RAW) or Write-After-Write (WAW) hazards**.
2. Each variable node index within a layer is computed analytically in 2 integer instructions:
   $$v(t) = \text{col\_base} + ((t + \text{shift}) \mathbin{\&} 127), \quad t \in \{0 \dots 127\}$$
3. The 1,536 check rows partition into **12 conflict-free layers**, ordered identically to QuietBox 2's Circulant DMA schedule (8 degree-6 layers first, 4 degree-3 layers last) and verified 100% edge-for-edge (7,680 edges) by `gen_ar4ja_layers.py` into `ar4ja_circulant_table.h`:

| Layer | Check Rows | Degree | `(col_base, shift)` Edges |
| :---: | :---: | :---: | :--- |
| **0** | `512..639` | 6 | `(0,0), (512,0), (1536,0), (2048,103), (2176,105), (2304,0)` |
| **1** | `640..767` | 6 | `(128,0), (640,0), (1664,0), (2176,53), (2304,74), (2432,45)` |
| **2** | `768..895` | 6 | `(256,0), (768,0), (1792,0), (2048,89), (2304,8), (2432,119)` |
| **3** | `896..1023` | 6 | `(384,0), (896,0), (1920,0), (2048,97), (2176,112), (2432,35)` |
| **4** | `1024..1151` | 6 | `(0,0), (768,50), (896,29), (1536,115), (1664,30), (2048,0)` |
| **5** | `1152..1279` | 6 | `(128,0), (512,0), (896,47), (1664,59), (1792,102), (2176,0)` |
| **6** | `1280..1407` | 6 | `(256,0), (512,31), (640,122), (1792,1), (1920,69), (2304,0)` |
| **7** | `1408..1535` | 6 | `(384,0), (640,64), (768,93), (1536,94), (1920,99), (2432,0)` |
| **8** | `0..127` | 3 | `(1024,0), (2048,0), (2432,16)` |
| **9** | `128..255` | 3 | `(1152,0), (2048,0), (2176,0)` |
| **10** | `256..383` | 3 | `(1280,0), (2176,0), (2304,0)` |
| **11** | `384..511` | 3 | `(1408,0), (2304,0), (2432,0)` |

---

## 3. GB10 Threadblock, Shared Memory & Register-File Mapping

On Tenstorrent Blackhole, 1.5 MB of L1 SRAM per core makes SRAM-resident check messages (`CB_R_MSG`) natural, while the 8-LReg SFPU register file is scarce. On NVIDIA GB10, the hierarchy is **inverted**: Shared Memory is 100 KB/SM, while the **Register File is 256 KB/SM**. The `cuda_gb10` engine exploits this inversion directly:

```text
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                    NVIDIA GB10 (48 SMs, 6,144 CUDA Cores @ 2.42–3.00 GHz)               │
│                 Persistent Work-Queue: 4–5 Active Blocks/SM (192–384 CWs)               │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│  PER THREADBLOCK (128 Threads = 4 Warps = 1 Codeword in bf16/fp32, 2 CWs in fp16x2)     │
│                                                                                         │
│  ┌───────────────────────────────────────────────────────────────────────────────────┐  │
│  │ SHARED MEMORY (5.12 KB in bf16 | 10.24 KB in fp32 / fp16x2)                       │  │
│  │   smem_L[0..2047]   : Transmitted Variable Node Posterior Beliefs (L_v)           │  │
│  │   smem_L[2048..2559]: Punctured Variable Nodes (initialized to 0.0)               │  │
│  │   Access Pattern    : col_base + ((tid + shift) & 127) -> Unit-stride, 0-conflict │  │
│  └───────────────────────────────▲──────────────────────────────┬────────────────────┘  │
│                                  │ STS (L_new)                  │ LDS (L_v)             │
│  ┌───────────────────────────────┴──────────────────────────────▼────────────────────┐  │
│  │ THREAD-LOCAL REGISTER FILE (128 Threads × 96–127 Regs, 0 Bytes Spill!)            │  │
│  │   Thread tid ∈ [0..127] permanently owns its 12 check nodes (60 edges total):     │  │
│  │     • R6[8][6] (48 edges: 24 regs packed bf16 | 48 regs fp32 | 48 regs half2)     │  │
│  │     • R3[4][3] (12 edges:  8 regs packed bf16 | 12 regs fp32 | 12 regs half2)     │  │
│  │   Compile-time #pragma unroll over all 12 layers -> 100% static register indexing │  │
│  │   Check-message traffic to SMEM / L2 / LPDDR5X = ZERO!                            │  │
│  └───────────────────────────────────────────────────────────────────────────────────┘  │
│                                                                                         │
│  ITERATION LOOP (12 __syncthreads() barriers/iter + 1 __syncthreads_or() syndrome):     │
│    1. Layers 0..7 (Deg-6): Q = L - R_old -> Pairwise AMin* + beta=0.9375 -> L_new, R_new│
│    2. Layers 8..11 (Deg-3): Q = L - R_old -> AMin* + beta=0.9375 -> L_new, R_new        │
│    3. Exact Syndrome Check: XOR hard-decision sign bits over all 12 checks/thread       │
│       -> __syncthreads_or(unsat != 0) == 0 -> Immediate Early Exit!                     │
│    4. Info Bit Error Count: Sum sign bits of smem_L[0..1023] via __shfl_down_sync       │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

### Why Zero Spills Are Achieved
In CUDA, indexing a thread-local array `R6[l][d]` with a runtime loop counter forces `nvcc` to place the array in local memory (spilling to L1/L2). Because `ar4ja_circulant_table.h` declares `DEG6_LAYERS` and `DEG3_LAYERS` as `__device__ __constant__ constexpr` and every layer loop uses `#pragma unroll`, every `R6[l][d]` and `R3[l][d]` access resolves to a **static compile-time register name**. Tuning `__launch_bounds__(128, N)` (`N=5` for `bf16`, `N=4` for `fp32`/`fp16x2`) guarantees `ptxas` allocates `96–127` registers per thread with **0 bytes spill stores and 0 bytes spill loads**.

---

## 4. Noise Generation Architecture (Philox-4x32-10 + 64-Bit Deep-Tail Box-Muller)

Ultra-deep error-floor campaigns ($10^{-8}\text{--}10^{-10}$ FER, $10^{10}$ codewords $\approx 2 \times 10^{13}$ noise draws) place strict requirements on AWGN generation: zero cross-lane correlation, zero lattice quantization, no $O(N)$ startup jump loops, instant deterministic replay of rare failing codewords, and **no tail truncation below $8\sigma$**.

### 4.1 Stateless Counter-Based Philox-4x32-10 PRNG
Instead of stateful `xoshiro128+` with sequential `jump()`/`long_jump()` chains, `ldpc_gb10.cu` implements the 10-round **Philox-4x32-10** bijection (Salmon et al., SC11; passes TestU01 BigCrush) inline as a `__host__ __device__` function:
- **64-bit Key:** `{seed_lo, seed_hi}` derived from `--seed` and incremented by the 64-bit golden-ratio constant `0x9E3779B97F4A7C15` per SNR point in waterfall mode.
- **128-bit Counter:** `{cw_id_lo, cw_id_hi, tid (0..127), pair_idx (0..7)}`.
- **Properties:**
  - **Zero persistent RNG state** in global or shared memory.
  - **$O(1)$ random access** to any 64-bit `cw_id` (zero startup lag at 10B+ blocks, and instantaneous deterministic replay of any trapping-set failure ID).
  - Each of the 128 threads executes 8 Philox calls (`b = 0..7`), generating 8 Box-Muller pairs = 16 transmitted LLRs (`16 × 128 = 2,048` nodes) in parallel directly into `smem_L[0..2047]`, and zeros `smem_L[2048..2559]` (512 punctured nodes).

### 4.2 64-Bit Entropy FP32-Normalized Deep-Tail Box-Muller ($9.49\sigma$ Ceiling)
A standard 24-bit FP32 uniform `u1 = (float(r0 >> 8) + 0.5f) * 2^-24` has minimum value $2^{-25}$, which truncates the Box-Muller radius at $\sqrt{-2 \ln(2^{-25})} = 5.89\sigma$ — truncating ~80,000 extreme outliers across a 10B-block run. Meanwhile, evaluating `log()`/`sincos()` in FP64 on GB10 incurs Blackwell's 1:64 FP64 throughput penalty.

`box_muller_pair_64bit` solves both simultaneously by exploiting IEEE FP32's **8-bit exponent (normalized down to $2^{-126}$)**:
1. Combine two 32-bit Philox words `{r0, r1}` into a 64-bit uniform integer `u64 = (uint64_t(r0) << 32) | r1`.
2. Convert to normalized IEEE FP32 in $[2^{-65},\ 1 - 2^{-24}]$:
   $$u_1 = \min\!\left((\mathrm{float}(u_{64}) + 0.5)\cdot 2^{-64},\ 1 - 2^{-24}\right)$$
   - Every dyadic octave $[2^{-k-1}, 2^{-k})$ for $k \in \{0 \dots 40\}$ receives exact uniform probability mass across all $2^{23}$ FP32 grid points.
   - Near zero (the deep Gaussian tail), `u64` maps cleanly to normalized FP32 values all the way down to $u_{1,\min} = 2^{-65} \approx 2.71 \times 10^{-20}$, yielding a maximum Box-Muller radius of:
     $$R_{\max} = \sqrt{-2 \ln(2^{-65})} = \mathbf{9.49\sigma} \quad \big(P(|Z| > 9.49) < 10^{-21}\big)$$
3. Construct open-interval angle uniform $u_2 = (\mathrm{float}(r_2 \gg 8) + 0.5)\cdot 2^{-24}$ ($\Delta\theta = 3.74 \times 10^{-7}\text{ rad} = 0.000021^\circ$).
4. Evaluate exact IEEE FP32 `rad = sqrtf(fmaxf(-2.0f * logf(u1), 0.0f))` and `sincosf(2π * u2, &s, &c)` → $g_0 = \mathrm{rad}\cdot c,\ g_1 = \mathrm{rad}\cdot s$.
5. Scale to BPSK AWGN channel LLRs (unclipped, matching QB2 `LDPC_ENABLE_CH_CLAMP = 0`):
   $$\mathrm{SNR}_{\mathrm{lin}} = 10^{(E_b/N_0)/10}, \quad \mu_{\mathrm{LLR}} = 4 R \cdot \mathrm{SNR}_{\mathrm{lin}} = 2\,\mathrm{SNR}_{\mathrm{lin}}, \quad \sigma_{\mathrm{LLR}} = \sqrt{8 R \cdot \mathrm{SNR}_{\mathrm{lin}}} = \sqrt{4\,\mathrm{SNR}_{\mathrm{lin}}}$$
   $$L_v^{\mathrm{ch}} = \mu_{\mathrm{LLR}} + \sigma_{\mathrm{LLR}}\cdot g_v \quad (v \in [0, 2047]), \qquad L_v^{\mathrm{ch}} = 0.0 \quad (v \in [2048, 2559])$$

### 4.3 Empirical 100M-Sample & 1B-Sample Noise Validation on GB10 (`--noise-stats`)
Measured directly on `spark-0` using the exact same `philox4x32_10` + `box_muller_pair_64bit` device code:

| Metric | 100M Samples (`0.0034 s`, 29.34 Gs/s) | 1B Samples (`0.0311 s`, 32.17 Gs/s) | Exact $\mathcal{N}(0, 1)$ Theory |
| :--- | :---: | :---: | :---: |
| **Mean** | `-4.169e-05` | `+1.990e-06` | `0.000000` |
| **Variance** | `1.000066` | `1.000033` | `1.000000` |
| **Skewness** | `+2.002e-04` | `+3.868e-06` | `0.000000` |
| **Excess Kurtosis** | `-1.022e-03` | `-2.293e-04` | `0.000000` |
| **Max $\|Z\|$ Observed** | `5.7676σ` | **`6.1442σ`** *(exceeds 24-bit 5.89σ limit)* | ceiling: **`9.49σ`** |
| **$P(\|Z\| \ge 3.00)$** | `2.690020e-03` (`269,002`) | `2.697541e-03` (`2,697,541`) | `2.699796e-03` |
| **$P(\|Z\| \ge 4.00)$** | `6.211000e-05` (`6,211`) | `6.307600e-05` (`63,076`) | `6.334248e-05` |
| **$P(\|Z\| \ge 5.00)$** | `6.100000e-07` (`61`) | `5.890000e-07` (`589`) | `5.733031e-07` |
| **$P(\|Z\| \ge 5.89)$** | `0` (`0`) | **`2.000000e-09` (`2`)** | `3.861956e-09` |

---

## 5. LDPC Check-Node Compute & Precision Modes

### 5.1 Branchless Approximate-Min\* with Full Extrinsics & Damping
Every check node evaluates Dr. Jones' 2-region piecewise linear Jacobi logarithm approximation:
$$\mathrm{amin}^*(a, b) = \max\!\Big(0,\ \min(a, b) - \max\big(0,\ 0.69315 - 0.40|a - b|,\ 0.65715 - 0.328|a - b|\big)\Big)$$
- **Degree-6 Vertical Pairwise Tree (identical to QB2 `compute_trisc.cpp`):**
  1. Prior subtraction (`iter > 0`): $q_d = L_{v_d} - R^{\mathrm{old}}_d$.
  2. Total sign parity via IEEE sign-bit XOR: $s_{\mathrm{tot}} = (q_0 \oplus q_3) \oplus (q_1 \oplus q_4) \oplus (q_2 \oplus q_5)$ (compiles to 3-input `LOP3` on GB10).
  3. Pairwise tree reductions: $m_{03} = \mathrm{amin}^*(|q_0|, |q_3|)$, $m_{14} = \mathrm{amin}^*(|q_1|, |q_4|)$, $m_{25} = \mathrm{amin}^*(|q_2|, |q_5|)$.
  4. Full extrinsics + intrinsic damping ($\beta = 0.9375 = 15/16$):
     - Pair $(0, 3)$: $m_{\mathrm{oth0}} = \mathrm{amin}^*(m_{14}, m_{25})$, $r_{\mathrm{mag0}} = \mathrm{amin}^*(m_{\mathrm{oth0}}, |q_3|)\cdot\beta$, $r_{\mathrm{mag3}} = \mathrm{amin}^*(m_{\mathrm{oth0}}, |q_0|)\cdot\beta$ (and symmetrically for pairs $(1,4)$ and $(2,5)$).
  5. Signed update & posterior writeback: $r_d = \mathrm{copysign}(r_{\mathrm{mag},d},\ s_{\mathrm{tot}} \oplus \mathrm{sgn}(q_d))$, $L^{\mathrm{new}}_{v_d} = q_d + r_d$.
- **Degree-3 Check Node:** Directly evaluates $r_{\mathrm{mag0}} = \mathrm{amin}^*(|q_1|, |q_2|)\cdot\beta$, etc.

### 5.2 Three Precision & SIMD Modes (`--mode`)
1. **`bf16` (1 CW/block, `5.12 KB` SMEM, 5 blocks/SM = 240 concurrent CWs):**
   - Stores $L_v$ in `uint16_t` BF16 and packs 60 $R_{m,d}$ values into 30 `uint32_t` registers.
   - Computes check-node math in FP32 and rounds $q_d$, $r_d$, and $L_{\mathrm{new}}$ with bit-exact IEEE Round-to-Nearest-Even (`f32_to_bf16_rne`), matching QB2's BF16-RNE numerical behavior.
2. **`fp32` (1 CW/block, `10.24 KB` SMEM, 4 blocks/SM = 192 concurrent CWs):**
   - Pure IEEE FP32 end-to-end (`smem_L[2560]` in `float`, 60 `float` $R_{m,d}$ registers). Zero quantization noise, zero 16-bit shared-memory bank serialization (`1.6×` faster than `bf16`).
3. **`fp16x2` (2 CWs/block, `10.24 KB` SMEM, 4 blocks/SM = 384 concurrent CWs):**
   - Packs **2 independent codewords** into every `__half2` (`smem_L[2560]` and 60 `__half2` $R_{m,d}$ registers).
   - Executes native Blackwell 2-ops/cycle `__half2` SIMD (`__habs2`, `__hmin2`, `__hmax2`, `__hsub2`, `__hadd2`, `__hmul2`, `__hfma2`) and single-instruction dual-lane sign XOR (`& 0x80008000u`).
   - **Per-Lane Convergence Latching:** Each lane (`bit 0` = CW0, `bit 1` = CW1) independently checks $H \cdot c^T = 0$ at each iteration boundary. The instant a lane converges, its iteration count and information bit error count (`smem_L[0..1023]`) are immediately latched and frozen while unconditional blind updates continue until the companion finishes (zero post-convergence error attribution).
   - **FP16 Overflow Guard:** Posterior writes to `smem_L` are clamped to `[-512.0, +512.0]` via `__hmax2(__hmin2(..., +512), -512)`, making FP16 `Inf/NaN` mathematically impossible even across 200 iterations on trapped codewords at high SNR.

### 5.3 Exact Syndrome Early Termination & Persistent Work-Queue
- **Exact Syndrome Check:** After Layer 11 commits, each thread XORs the posterior hard-decision sign bits across all 12 of its check nodes (60 Shared Memory reads) and reduces via `__syncthreads_or(unsat != 0)`. If `0`, all 1,536 parity checks are satisfied ($H \cdot c^T = 0$) and the codeword terminates immediately.
- **Undetected Error Detection:** Upon termination (whether converged or hitting `max_iter`), information bit errors are summed over `v in [0..1023]` via `__shfl_down_sync` warp reduction; a Frame Error is counted whenever `!converged || info_be > 0`.
- **Persistent Atomic Work-Queue:** Resident blocks (`num_sms * blocks_per_sm`) claim chunks of 16 (`bf16`/`fp32`) or 32 (`fp16x2`) codewords via `atomicAdd(&counters->blocks_claimed, CHUNK)` and exit GPU-wide as soon as `total_fe >= min_fe` or `blocks_claimed >= max_blocks`. Total global GPU memory footprint is `< 10 MB`, safely coexisting alongside live `vLLM` workloads on `spark-0`.

---

## 6. Metal-Level `sm_121` PTX & SASS Verification

Compiled with `/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121 --ptxas-options=-v -Xcompiler -Wall`:

| Kernel | Registers / Thread | Shared Mem / Block | Stack Frame | Spill Stores / Loads | Blocks / SM (GB10) | Active CWs (48 SMs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ldpc_ar4ja_bf16_kernel` | **96** | `5,152 B` | `0 B` | **`0 B / 0 B`** | 5 | 240 |
| `ldpc_ar4ja_fp32_kernel` | **120** | `10,272 B` | `32 B` *(libdevice `sincosf`)* | **`0 B / 0 B`** | 4 | 192 |
| `ldpc_ar4ja_fp16x2_kernel` | **127** | `10,320 B` | `32 B` *(libdevice `sincosf`)* | **`0 B / 0 B`** | 4 | **384** |
| `noise_stats_kernel` | **60** | `17,408 B` | `0 B` | **`0 B / 0 B`** | — | — |

`cuobjdump --dump-sass ldpc_gb10` confirms native Blackwell `sm_121` code generation across the binary: `2,046 LOP3` (3-input bitwise XOR/parity), `1,333 FFMA`, `1,146 FMNMX`, `541 HFMA2`, `168 HADD2`, `60 HMUL2`, `457 LDS`, `319 STS`, and `56 BAR.SYNC`.

---

## 7. Gatekeeper Verification & Empirical Benchmarks

### 7.1 Differential CPU-vs-GPU Gatekeeper (`./ldpc_gb10 --verify`)
Evaluated on 64 codewords at $E_b/N_0 \in \{1.4, 2.0\}\text{ dB}$ for `max_iter` $\in \{1, 5, 200\}$ ($\beta = 0.9375$) across **all 3 execution modes** (18 total gatekeeper tests):
- **`[BF16-RNE]`:** `0` LLR mismatches out of `163,840` nodes per test, `0` metadata mismatches → **PASS (100% BIT-EXACT)**.
- **`[FP32]`:** `max_abs_diff = 0.00e+00`, `0` metadata mismatches → **PASS (100% BIT-EXACT)**.
- **`[FP16x2]`:** `0` LLR mismatches out of `163,840` packed half values per test (including per-lane convergence latching and `±512` saturation clamp), `0` metadata mismatches → **PASS (100% BIT-EXACT)**.

### 7.2 Three-Mode Benchmark at $E_b/N_0 = 2.00\text{ dB}$ (`min_fe=25`, `max_iter=200`, 64-bit Deep-Tail AWGN)

| Mode | Active CWs | Blocks | FE | FER | BER | Mean Iter | Sustained Throughput | Wall Time |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bf16`** | 240 | 11,707,891 | 25 | `2.135e-06` | `2.643e-07` | `6.852` | **`9.25 Gsps`** | `2.59 s` |
| **`fp32`** | 192 | 8,586,359 | 25 | `2.912e-06` | `3.600e-07` | `6.852` | **`14.86 Gsps`** | `1.18 s` |
| **`fp16x2`** | 384 | 8,592,408 | 25 | `2.910e-06` | `3.405e-07` | `6.853` | **`22.65 Gsps`** | **`0.78 s`** |

### 7.3 Waterfall Sweep (`1.40–2.20 dB`, `fp16x2`) vs. QuietBox 2 (4-Chip, 440 Tensix)
Saved to `Results/results_cuda_gb10_ar4ja_r12_waterfall.csv`:

| $E_b/N_0$ (dB) | Blocks | FE | DGX Spark FER | QuietBox 2 FER | Mean Iter | DGX Spark Throughput | Wall Time |
| :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.40** | 9,796 | 108 | `1.102e-02` | `9.091e-03` | `13.793` | `10.55 Gsps` | `0.002 s` |
| **1.60** | 31,608 | 32 | `1.012e-03` | `9.233e-04` | `9.498` | `18.62 Gsps` | `0.003 s` |
| **1.80** | 475,804 | 26 | `5.464e-05` | `4.675e-05` | `7.859` | `24.57 Gsps` | `0.040 s` |
| **2.00** | 10,388,030 | 25 | `2.407e-06` | `1.929e-06`–`2.225e-06` | `6.852` | `26.28 Gsps` | `0.810 s` |
| **2.10** | 77,274,554 | 25 | `3.235e-07` | `4.454e-07`–`7.033e-07` | `6.458` | `27.45 Gsps` | `5.766 s` |
| **2.20** | **337,098,822** | 25 | **`7.416e-08`** | **`6.407e-08`** | `6.113` | **`28.57 Gsps`** | **`24.16 s`** |

### 7.4 Independent Throughput, Hardware Profiling (`nsys`), and Roofline Audit
To verify sustained throughput independently of internal timers and rule out counter inflation or skipped work:
1. **External OS Stopwatch & Statistical Audit (`100,000,000` fixed blocks @ `2.00 dB`, `fp16x2`):**
   - Linux `/usr/bin/time -p`: `real 9.46 s` (`user 9.18 s`, `sys 0.28 s` CUDA init) vs. host kernel timer **`9.172 s`** → **`22.33 Gsps`** (`21.65 Gsps` including process startup).
   - Live `nvidia-smi` telemetry during run: **`96%` GPU util**, **`2,275–2,281 MHz` SM clock**, **`60–63°C`**, **`99–100 W`**.
   - Statistical ground truth: **`218 FE`** (`FER = 2.180e-06` vs. QB2 certified `2.225e-06`, 2% agreement; `BER = 2.661e-07`, `125.0` bit errors/failing frame; `MeanIter = 6.852`).
2. **NVIDIA Nsight Systems (`nsys`) Hardware Kernel Audit (`20,000,000` fixed blocks @ `2.00 dB`, `fp16x2`):**
   - `cuda_gpu_kern_sum` GPU hardware duration: **`1,814,976,544 ns` (`1.81498 s`)** in **1 single kernel launch** (agrees with host `1.815 s` to `5 µs`), yielding **`22.57 Gsps`** (`54 FE`, `FER = 2.700e-06`).
   - `cuda_gpu_mem_size_sum`: **`0.000 MB`** host↔device traffic during decode (`1.7 µs` memset + `2.9 µs` 40-byte counter readback).
3. **First-Principles Roofline Physics (`48 SMs × 4 schedulers × 2.275 GHz = 436.8B warp-issue slots/s`):**
   - `fp16x2` (`22.33 Gsps` = `5.45M pairs/s × ~7.5 pair-iters × 4 warps = 163.5M warp-iters/s`) yields a `2,671`-cycle budget per warp-iteration against `~2,150` executed SASS instructions/iter → **`~0.80 IPC`** per warp scheduler (`fp32`: **`~0.77 IPC`**), well within the `1.0 IPC` hardware ceiling.

---

## 8. Build & CLI Quickstart (Native on `spark-0`)

```bash
ssh cjspark0@192.168.0.194
cd /home/cjspark0/LDPC_DGX_Spark/engines/cuda_gb10

# Regenerate & verify 12-layer circulant table and compile for GB10 (sm_121)
make clean all

# Gatekeeper 1: Bit-exact CPU vs. GPU differential check (BF16-RNE + FP32)
./ldpc_gb10 --verify

# Gatekeeper 2: 1B-sample AWGN moments & deep-tail check
./ldpc_gb10 --noise-stats 1000000000

# Single-point high-speed simulation (bf16 | fp32 | fp16x2)
./ldpc_gb10 --mode fp16x2 --ebn0 2.0 --min-fe 25 --max-blocks 20000000 --max-iter 200

# Multi-point waterfall sweep with QB2-compatible CSV output
./ldpc_gb10 --mode fp16x2 --waterfall 1.40:2.60:0.10 --min-fe 25 --max-blocks 10000000000 --max-iter 200 \
            --csv ../../Results/results_cuda_gb10_ar4ja_r12_waterfall.csv
```
