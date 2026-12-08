# NVIDIA DGX Spark Ring (GB10 / `sm_121`) AR4JA LDPC Decoder Architecture

**Author:** Dr. Christopher R. Jones  
**Target Platform:** 1–4× NVIDIA DGX Spark Ring (`spark-0..3` / `GB10`, Blackwell `sm_121`, CUDA 13.0, **48→192 SMs / 6,144→24,576 CUDA Cores**)  
**Target Code:** CCSDS AR4JA Rate-1/2 LDPC ($K = 1024, N = 2560, M = 1536, P = 512, N_{\mathrm{tx}} = 2048, Z = 128$)  
**Decoder Algorithm:** Row-Layered Gauss-Seidel Approximate-Min\* (MILCOM 2003) + 3-Piece / Min-Sum / Exact Log-MAP (WebApp default $\beta = 0.9000$; QB2 bit-exact match $\beta = 0.9375$)  
**Live Lab & Code:** `https://ldpc.kinara-ai.com` • `engines/cuda_gb10/` (Branch: `dgx-spark-cuda`)

**Contents:** [1. Executive Summary](#1-executive-summary--platform-comparison) · [2. AR4JA Layer Decomposition](#2-ccsds-ar4ja-rate-12-protograph--conflict-free-layer-decomposition) · [3. GB10 Memory & Register Mapping](#3-gb10-threadblock-shared-memory--register-file-mapping) · [4. Philox Deep-Tail AWGN](#4-noise-generation-architecture-philox-4x32-10--64-bit-deep-tail-box-muller) · [5. Check-Node Compute & Precision](#5-ldpc-check-node-compute--precision-modes) · [6. PTX/SASS Audit](#6-metal-level-sm_121-ptx--sass-verification) · [7. Single-Spark & 4× Ring Benchmarks](#7-gatekeeper-verification--empirical-benchmarks) · [8. Build & CLI](#8-build--cli-quickstart-native-on-spark-0) · [9. Interactive WebApp & Reference Tables](#9-interactive-webapp-tunable-simulation-options--4-spark-ring-guide)

---

## 1. Executive Summary & Platform Comparison

The `cuda_gb10` engine is a **100% native NVIDIA CUDA 13.0 (`sm_121`)** port of the CCSDS AR4JA Rate-1/2 Monte Carlo LDPC decoder, engineered for the **NVIDIA GB10 Blackwell** memory and register hierarchy and orchestrated in parallel across up to **4 NVIDIA DGX Spark units (`spark-0..3`)**. It is completely isolated from Tenstorrent `tt-metal`/SFPI tooling while preserving exact algorithmic, 12-layer circulant scheduling, and CSV-output compatibility with the QuietBox 2 (QB2) 4-chip Blackhole mesh baseline.

### Key Verified Achievements (Single GB10 & 4× DGX Spark Ring)
- **Zero Register Spills (`0 bytes spill stores / 0 bytes spill loads`)** across all three decoder kernels (`bf16`, `fp32`, `fp16x2`) and the statistical noise validator (`ptxas -v`).
- **100% Bit-Exact Gatekeeper Verification (`--verify`):** `0` LLR mismatches in `bf16` (IEEE RNE) and `0.00e+00` max absolute error in `fp32` against the Golden CPU reference across `1.4 dB` and `2.0 dB` for `1`, `5`, and `200` iterations.
- **Deep-Tail AWGN Fidelity (`9.49σ` Ceiling):** Stateless counter-based **Philox-4x32-10** with 64-bit integer entropy mapped to normalized IEEE FP32 + exact IEEE `logf`/`sincosf`, validated across **1,000,000,000 samples** in `0.031 s` (`32.17 Gsamples/s`, `Variance = 1.000033`, `Max |Z| = 6.1442σ`).
- **Sustained Single-Spark vs. 4× DGX Spark Ring Throughput (`2.0–2.6 dB`):**
  - **1× DGX Spark (`48 SMs`):** **`22.65 Gsps`** (`fp16x2` @ `2.00 dB`) up to **`28.57 Gsps`** (`2.20 dB`); `14.86 Gsps` (`fp32`); `9.25 Gsps` (`bf16`).
  - **4× DGX Spark Ring (`192 SMs`, `spark-0..3`):** **`100.48 Gsps`** @ `2.40 dB` (`19.45B` blocks), **`104.53 Gsps`** @ `2.50 dB` (`71.38B` blocks, `50 FE`, `FER = 7.005e-10`), and **`105.38 Gsps` peak sustained** @ `2.60 dB` (`100.00B` blocks, `11 FE`, `FER = 1.100e-10`, **`BER = 8.857e-12`** — **`19.2×`** faster than QuietBox 2's `5.48 Gsps`; **196.83B total codewords** across `1.00–2.60 dB` in `64.5 min`; see **Section 7.5** & **Section 9.8**).

### Live Hardware Architecture Comparison: Blackhole Tensix vs. 1× GB10 vs. 4× DGX Spark Ring

| Architectural Dimension | Tenstorrent Blackhole (**1 Chip** / **4-Chip QB2**) | NVIDIA GB10 (**1× DGX Spark**, `sm_121`) | **4× NVIDIA DGX Spark Ring** (`spark-0..3`) |
| :--- | :--- | :--- | :--- |
| **Compute Units** | 110 Tensix cores / chip (**440** across 2×2 QB2) | **48** Streaming Multiprocessors (SMs) | **192** SMs (`4 × 48`) |
| **Vector / Scalar ALU Lanes** | 32-lane SFPU/core → 3,520 (1 chip) / **14,080** (QB2) | 128 CUDA cores/SM → **6,144** CUDA cores | **24,576** CUDA cores |
| **Clock Rate** | 1.35 GHz nominal (1.40 GHz `FORCE_AICLK`) | **2.42 GHz** base/app, **3.00 GHz** max boost | **2.42–3.00 GHz** per node |
| **Execution Model** | Explicit MIMD (5 RV32 cores/Tensix: BRISC, NCRISC, TRISC0/1/2) | Hardware-scheduled SIMT (4 warp schedulers/SM) | Embarrassingly parallel SSH ring (zero decode-loop sync) |
| **Register File** | 8 SFPU LRegs (**1 KB**/core) + 4 KB DEST | **256 KB/SM** (**12 MB** chip-wide) | **48 MB** aggregate on-chip register file |
| **On-Chip Scratchpad (SRAM)** | **1.5 MB L1 SRAM/core** (660 MB QB2) | **100 KB SMEM/SM** (4.8 MB) + **24 MB L2** | **19.2 MB** SMEM + **96 MB** L2 |
| **Main Memory** | GDDR6 (bypassed during decode) | **128 GB** unified LPDDR5X (~273 GB/s, bypassed) | **512 GB** aggregate LPDDR5X (bypassed during decode) |
| **LDPC Working-Set Mapping** | $L_v$ (20 KB) & $R_{m,d}$ (80 KB) in L1; 512-bit DMA | **$L_v$ (5–10 KB) in SMEM**; **$R_{m,d}$ 100% in Regs** | **1,536** concurrent CWs (`fp16x2`), disjoint Philox streams |
| **Sustained AR4JA Throughput** | **4.91–5.48 Gsps** (4-chip QB2) / ~1.35 Gsps (1 chip) | **9.25–22.65 Gsps** (@ 2.0 dB) / **28.57 Gsps** (@ 2.2 dB) | **`92–105.38 Gsps`** (`fp16x2`), **`105.38 Gsps`** verified @ `2.6 dB` |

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
- **64-bit Key:** `{seed_lo, seed_hi}` derived from `--seed` via `SplitMix64` hashed with the quantized $E_b/N_0$ value (`std::llround(ebn0_db * 10000.0)`), ensuring each $E_b/N_0$ point gets a deterministic, start-point-independent Philox key. In 4× Spark Ring mode, each node rank $r \in \{0..3\}$ also receives a disjoint `SplitMix64` base key so all 4 GPUs are 100% non-overlapping.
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
- **Runtime-Selectable Algorithms & Damping/Offset:** All four check-node rules (`amin2`, `amin3`, `minsum`, `exact`) share this exact pairwise tree and final-output $(\beta, \gamma)$ placement; see **Section 9.1** for exact equations and recommended operating points.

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

### 7.3 Single-Spark Waterfall Sweep (`1.40–2.20 dB`, `fp16x2`) vs. QuietBox 2
Saved to `Results/results_cuda_gb10_ar4ja_r12_waterfall.csv` *(see **Section 9.6** for the complete 40B-certified QuietBox 2 Circulant DMA 4CW reference table across `0.00–2.60 dB`, and **Section 9.7** for the original 2005 JPL AR4JA dataset)*:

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

### 7.5 4× NVIDIA DGX Spark Ring Parallel Throughput & Scaling (`spark-0..3`)

When all four DGX Spark units (`spark-0` coordinator `192.168.0.194` + `spark-1..3` workers over passwordless SSH) run in parallel via the WebApp (`server.py`), each node receives a disjoint 64-bit `SplitMix64` Philox base seed (Section 9.4) and executes completely independently with **zero inter-node synchronization** during decode — streaming only lightweight JSON counters every `0.18 s` for coordinated early stopping.

#### Empirical 4× DGX Spark Ring Measurements (`fp16x2`, `amin2`, `max_iter = 200`)

| Run / Operating Point | Active Nodes | Blocks Simulated | FE | FER | BER | Mean Iter | Wall Time | **Aggregate Throughput** | Speedup vs. 4-Chip QB2 (`5.48 Gsps`) |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2.40 dB`** *($\beta=0.9000$)* | 4× GB10 (`192 SMs`) | **4,888,000,000** | 16 | `3.273e-9` | — | `5.633` | `100.78 s` | **`99.33 Gsps`** | **`18.1×`** |
| **`2.40 dB`** *(9-pt $\beta=0.9100$)* | 4× GB10 (`192 SMs`) | **19,454,000,000** | 50 | **`2.570e-9`** | `2.307e-10` | `5.601` | `396.52 s` (`6.6 m`) | **`100.48 Gsps`** | **`18.3×`** |
| **`2.50 dB`** *(9-pt $\beta=0.9000$)* | 4× GB10 (`192 SMs`) | **71,382,000,000** | 50 | **`7.005e-10`** | `7.445e-11` | `5.381` | `1,398.50 s` (`23.3 m`) | **`104.53 Gsps`** | **`19.1×`** |
| **`2.60 dB`** *(9-pt $\beta=0.8500$)* | 4× GB10 (`192 SMs`) | **100,000,000,000** | 11 | **`1.100e-10`** | **`8.857e-12`** | `5.332` | `1,943.49 s` (`32.4 m`) | **`105.38 Gsps`** | **`19.2×`** |

#### Per-Precision Scaling Summary (`1× Spark` vs. `4× Spark Ring`, `2.0–2.6 dB`)

| Precision Mode | 1× Spark Active CWs | 4× Ring Active CWs | 1× Spark Throughput | **4× Ring Throughput** | Parallel Efficiency | Time for `40B` Blocks @ `2.50 dB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bf16` (QB2 bit-exact)** | 240 | **960** | `9–11 Gsps` | **`36–44 Gsps`** | ~`3.9×` | ~`31–37 min` |
| **`fp32` (IEEE reference)** | 192 | **768** | `14–18 Gsps` | **`58–72 Gsps`** | ~`3.9×` | ~`19–23 min` |
| **`fp16x2` (SIMD flagship)** | 384 | **1,536** | `22–29 Gsps` | **`90–115+ Gsps`** | ~`3.95×` | **`~13 min`** *(vs. ~4.2 hr on QB2)* |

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

---

## 9. Interactive WebApp, Tunable Simulation Options & 4× Spark Ring Guide

The live web interface (`engines/cuda_gb10/webapp/`, port `8095` on `spark-0`) orchestrates real-time Monte Carlo waterfall sweeps and parameter auto-sweeps across 1 to 4 NVIDIA DGX Spark units (`spark-0`..`spark-3`, up to **192 SMs / 24,576 CUDA cores / ~95–115+ Gsps**).

### 9.1 Check-Node Algorithms & Belief Damping ($\beta$) / Offset ($\gamma$) Application

**Belief Damping ($\beta$) and Check-Node Offset ($\gamma$) are applied in the exact same way across all 4 check-node algorithms and all 3 precision modes:**
- **Intermediate tree reductions** (for degree-6 checks: `m03`, `m14`, `m25`, `m_oth0..2`) execute **undamped** ($\beta = 1.0, \gamma = 0.0$).
- **Final outgoing check-to-variable magnitude only** subtracts $\gamma$ once and then scales by $\beta$:
  $$|r_{m \to v}| = \beta \cdot \max\!\Big(\min(a, b) - g_{\mathrm{algo}}(|a - b|) - \gamma,\; 0\Big)$$
  $$r_{m \to v} = \operatorname{copysign}\!\left(|r_{m \to v}|,\; s_{\mathrm{tot}} \oplus \operatorname{sgn}(q_v)\right), \qquad L_v^{\mathrm{new}} = q_v + r_{m \to v}$$

Only the Jacobi correction term $g_{\mathrm{algo}}(\Delta)$ ($\Delta = |a - b|$) differs across the four algorithms:

| Algorithm (`--algo`) | Correction Term $g_{\mathrm{algo}}(\Delta)$ | Typical Optimal $\beta$ / $\gamma$ | Speed & Decoding Behavior |
| :--- | :--- | :--- | :--- |
| **`amin2` — AMin\* 2-Piece** *(Dr. Jones, MILCOM 2003)* | $\max(0,\; 0.69315 - 0.400\Delta,\; 0.65715 - 0.328\Delta)$ | $\beta \approx 0.90\text{--}0.95,\ \gamma = 0$ | **Default.** Fastest Jacobi-accurate rule (`22–29 Gsps`/Spark); matches Exact Log-MAP within `<0.01 dB`. |
| **`amin3` — AMin\* 3-Piece Hull** | $\max(0,\; 0.67862 - 0.39622\Delta,\; 0.48710 - 0.18297\Delta,\; 0.17614 - 0.04029\Delta)$ | $\beta \approx 0.90\text{--}0.95,\ \gamma = 0$ | Tighter 3-segment convex hull of $\ln(1 + e^{-\Delta})$; ~5–10% slower than `amin2`. |
| **`minsum` — Min-Sum** *(Normalized / Offset)* | $0$ | **Norm:** $\beta \approx 0.72\text{--}0.80,\ \gamma = 0$<br>**Offset:** $\beta = 1.0,\ \gamma \approx 0.25\text{--}0.35$ | Overestimates check magnitudes when $\beta = 1, \gamma = 0$; requires heavier damping or offset to prevent error-floor degradation. |
| **`exact` — Exact Jacobi Log-MAP** | $\ln(1 + e^{-\Delta})$ (`log1pf(__expf(-diff))`) | $\beta \approx 0.90\text{--}1.00,\ \gamma = 0$ | Exact transcendental reference; slower in `fp16x2` due to FP32 `exp`/`log1p` conversion. |

### 9.2 GPU Precision Modes (`--mode`) & Error-Floor Sensitivity

| Precision Mode | Format & Range | Per-Spark Speed (`2.0–2.6 dB`) | 4× Spark Ring Speed | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`fp16x2` (SIMD)** | IEEE FP16 (`10`-bit mantissa, `±512` clamp, 2 CWs/blk) | **22–29 Gsps** | **~90–115+ Gsps** | Fastest mode. 8× finer mantissa than BF16 + `±512` saturation clamp can help escape trapping sets at the $10^{-9}$ error floor. |
| **`fp32` (IEEE)** | IEEE FP32 (`23`-bit mantissa, unclamped, 1 CW/blk) | **14–18 Gsps** | **~56–72 Gsps** | Full floating-point reference with zero quantization noise. |
| **`bf16` (RNE)** | BF16-RNE (`7`-bit mantissa, unclamped, 1 CW/blk) | **9–11 Gsps** | **~36–44 Gsps** | 100% bit-exact match to Tenstorrent QuietBox 2 BF16-RNE arithmetic. |

### 9.3 Complete Simulation Controls & Stopping Budgets

> **Note on Slider Behavior:** All controls are snapshotted when you click **Run Simulation** so every point in a sweep uses a single clean decoder configuration (sliders are not live mid-run). To compare settings, click **Pin Run to Overlay**, adjust a parameter, and start a new run.

| Control | Range / Default | Purpose |
| :--- | :--- | :--- |
| **Compute Nodes (`spark-0..3`)** | Any subset (default: **All 4**) | Selects which DGX Spark GB10 units participate in Waterfall fan-out or parallel Auto-Sweep. |
| **Start / Stop / Step (dB)** | `-1.0` to `4.0 dB` (default **`1.0` – `2.6 dB`**, step `0.1`) | Defines the $E_b/N_0$ sweep grid (up to 41 points per sweep). |
| **Belief Damping ($\beta$)** | 3-Mode: **`Constant`** (`0.50–1.05`, default `0.9000`), **`Ramp`** (flat-high → linear → flat-low), or **`Points`** (arbitrary `(Eb/N0, β)` knots with `Linear`/`Step` interp + live SVG mini-preview) | Final multiplicative check-node scale (`r ← β·r`). Higher $\beta \approx 0.95\text{–}0.98$ maximizes waterfall gain at low SNR, while lower $\beta \approx 0.85\text{–}0.91$ suppresses high-SNR error-floor trapping sets (see **Section 9.8**). |
| **Check-Node Offset ($\gamma$)** | `0.00` – `0.50` (default `0.00`) | Final subtractive magnitude offset (`|r| ← max(|r| − γ, 0)`). Primarily used for Offset Min-Sum. |
| **Channel LLR Clamp ($L_{\max}$)** | `0` (Off) – `20` (default `Off`) | Clamps initial channel LLRs to $[-L_{\max}, +L_{\max}]$ before decoding to study ADC saturation/quantization effects. |
| **Max Iterations** | `5` – `200` (default `200`) | Iteration ceiling per codeword. Early syndrome exit stops converged frames immediately (typically 5–10 iters at 1.8–2.6 dB). |
| **Target FE** | `1` – `1,000` (default **`50`**) | Early-stop frame error target per $E_b/N_0$ point. |
| **Max Blocks** | `1,000` – `1e12` (**1T**, default **`100e9`**) | Codeword ceiling per $E_b/N_0$ point (accepts scientific notation like `100e9`, `2.5e8` or plain/comma-separated integers; 64-bit `uint64_t` counters throughout). |
| **Sec / Point** | `1` – `86,400 s` (default **`3600 s`**) | Wall-clock time cap per $E_b/N_0$ point. Each point advances as soon as **any** of Target FE, Max Blocks, or Sec / Point is reached first. |
| **Chart Toggles & Reference** | `FER`, `BER`, `95% Error Bars`, **`Mean Iters (ON)`**, `Ref: Spark 197B \| QB2 (40B) \| JPL 2005 \| None`, `Uncoded BPSK` | Per-decade log Y-axis with fine dotted decile minor gridlines (`2..9 × 10^k`), live 95% Garwood Poisson CIs, and selectable background reference curves (always interactive for all viewers). |
| **Save All Settings as Defaults / Pin / Export CSV** | Action buttons | `Save All Settings as Defaults` persists all controls & toggles server-side on `spark-0`; `Pin` freezes the current curve for multi-run overlays; `Export CSV` downloads the full table with `#` parameter metadata header and per-row `Beta`. |

### 9.4 PRNG Seeding (`Random` vs. `Fixed CRN`) & Multi-Node Disjointness
- **Within a run:** Every `(node_rank, ebn0_db, cw_id, tid, b)` maps to a strictly unique 128-bit Philox-4x32-10 input:
  1. Each Spark node rank ($r \in \{0, 1, 2, 3\}$) gets a disjoint 64-bit base key via `SplitMix64` (`spark-0` uses `base_seed`; `spark-1..3` use `SplitMix64(base_seed ^ (r * 0x9E3779B97F4A7C15))`).
  2. Each $E_b/N_0$ point hashes its quantized value (`llround(ebn0_db * 10000)`) into `pt_seed` via `SplitMix64`, so changing the sweep start point or step never shifts or collides an SNR point's noise stream.
  3. Within each GPU, threadblocks claim disjoint `cw_id` chunks via monotonic `atomicAdd`.
- **Random (Fresh / Run):** Draws a fresh 64-bit `secrets.randbits(64)` seed per run — statistically independent across runs and safe to pool. The generated seed is shown in the Base Seed box so you can copy it or switch to Fixed to replay any rare error event.
- **Fixed (CRN Replay):** Reuses the specified 64-bit seed so two runs (e.g., `AMin* 2-Piece` vs `AMin* 3-Piece` or `β = 0.9375` vs `β = 0.90`) evaluate the **exact same channel noise realizations** at every $E_b/N_0$ (Common Random Numbers).

### 9.5 4× Spark Ring Execution, Auto-Sweep, Live 95% Error Bars & vLLM Coexistence
- **Coordinated 4× Waterfall Fan-Out:** All selected Sparks run the active $E_b/N_0$ point concurrently; `server.py` sums completed atomic slices live and stops all nodes together when combined `Target FE`, `Max Blocks`, or `Sec / Point` is met (guaranteed zero orphaned remote processes via per-seed `pkill`).
- **Parallel Auto-Sweep Optimizer:** Evaluates 5 strategies (`Sweep Damping β`, `Compare All Algorithms`, `Sweep Offset γ`, `Sweep Channel Clamp Lmax`, `2D Grid β×γ`) with up to 4 candidates running simultaneously (1 per Spark) under a shared CRN seed, ranking winners by lowest FER → lowest Mean Iterations → highest throughput.
- **Live 95% Poisson Error Bars & Auto-Scaling Log Y-Axis:** Computes exact Garwood 95% Poisson confidence intervals ($k = 1\dots 30$ exact lookup + Wilson-Hilferty $\chi^2$ for $k > 30$) on Live Spark, Pinned, QuietBox 2 reference, and Auto-Sweep FER curves. The log Y-axis auto-scales dynamically below `1e-10` as deeper error floors are reached.
- **Selectable Background Reference (`Ref: Spark 197B | QB2 (40B) | JPL 2005 | None`):** The chart toolbar lets any viewer switch between the flagship **4× DGX Spark 196.83B-block 9-point $\beta(\text{Eb/N}_0)$** curve (**Section 9.8**), the **QuietBox 2 Circulant DMA 4CW** curve (**Section 9.6**), the original **2005 JPL AR4JA** Flood-decoder curve (**Section 9.7**), or **None**, each with exact 95% Garwood Poisson error bars.
- **Multi-User Live Mirroring, Control Handoff & Public Access (`https://ldpc.kinara-ai.com`):** Protected by dual email-allowlist authentication (**Google Sign-In** + **6-digit Email OTP** from `auth@kinara-ai.com`) over a native GCP Cloud Run WSS relay, with `cjones@kinara-ai.com`-only allowlist administration. All connected users mirror active simulation settings and live curves in real time over `/api/live-stream` (read-only while another user holds control); viewers can **Ask for Control** (amber `Request Pending` pill), holders can **Release** non-destructively (leaving any active simulation running & broadcasting so the next user can stop or continue it), with a 2-minute post-run grace, 5-minute claim window, and instant Admin override.
- **vLLM Ring Coexistence:** `ldpc_gb10` uses only `~174 MiB` GPU memory per Spark and `0 MB` DRAM decode traffic, safely coexisting with resident `DeepSeek` vLLM weights (`~89 GiB` / `128 GB`). The header polls `vllm_node` `/metrics` and displays an amber **`⚠ LLM Ring Active`** warning whenever active inference is time-slicing GB10 SMs.

### 9.6 QuietBox 2 Flagship Circulant DMA 4CW Reference Dataset (`0.00–2.60 dB` & 40B-Block Certification)

The webapp's `QB2_REFERENCE` overlay (`1.00–2.60 dB`) uses the flagship **QuietBox 2 Circulant DMA 4CW** dataset (`440 Blackhole Tensix cores`, **identical 12-layer circulant schedule** as DGX Spark; **`AMin* 2-Piece`**, **`BF16-RNE`**, **`β = 0.9375`**, **`γ = 0.00`**, **unclipped** channel LLRs, **`200` max iterations**):

- **`2.40 dB`:** **`3.208e-9`** (`25 FE / 7.79B`, 95% Poisson CI `[2.08e-9, 4.73e-9]`)
- **`2.50 dB`:** **`1.525e-9`** (`61 FE / 40.00B` 4-run aggregate — tight 95% Poisson CI **`[1.17e-9, 1.96e-9]`**, `BER = 2.087e-10`; four independent 10B-block runs yielded `18, 12, 15, 16 FE` at up to `5.48 Gsps @ 1.4 GHz`)
- **`2.60 dB`:** **`8.000e-10`** (`8 FE / 10.00B`, 95% Poisson CI `[3.45e-10, 1.58e-9]`)

#### Complete Flagship QuietBox 2 Circulant DMA 4CW Reference Table (`0.00–2.60 dB`)

| $E_b/N_0$ (dB) | Blocks Simulated | FE | BE ($K=1024$) | FER | BER | Mean Iter | QB2 Throughput (Msps) |
| :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **0.00** | 4,400,000 | 4,399,966 | 712,507,863 | `9.9999e-1` | `1.581e-1` | `199.999` | `153.44` |
| **0.10** | 4,400,000 | 4,399,692 | 698,101,154 | `9.9993e-1` | `1.549e-1` | `199.990` | `153.43` |
| **0.20** | 4,400,000 | 4,397,699 | 682,975,804 | `9.9948e-1` | `1.516e-1` | `199.921` | `153.43` |
| **0.30** | 4,400,000 | 4,387,846 | 665,713,666 | `9.9724e-1` | `1.478e-1` | `199.572` | `153.42` |
| **0.40** | 4,400,000 | 4,350,101 | 642,861,404 | `9.8866e-1` | `1.427e-1` | `198.202` | `153.44` |
| **0.50** | 4,400,000 | 4,239,180 | 608,705,681 | `9.6345e-1` | `1.351e-1` | `194.090` | `153.42` |
| **0.60** | 4,400,000 | 3,984,381 | 555,204,999 | `9.0554e-1` | `1.232e-1` | `184.406` | `153.42` |
| **0.70** | 4,400,000 | 3,523,968 | 477,080,994 | `8.0090e-1` | `1.059e-1` | `166.467` | `153.44` |
| **0.80** | 4,400,000 | 2,861,310 | 377,597,201 | `6.5030e-1` | `8.381e-2` | `139.959` | `154.12` |
| **0.90** | 4,400,000 | 2,086,718 | 269,495,513 | `4.7425e-1` | `5.981e-2` | `108.035` | `161.09` |
| **1.00** | 4,400,000 | 1,344,374 | 170,704,611 | `3.0554e-1` | `3.789e-2` | `76.372` | `185.44` |
| **1.10** | 4,400,000 | 759,604 | 95,215,277 | `1.7264e-1` | `2.113e-2` | `50.291` | `243.41` |
| **1.20** | 4,400,000 | 372,489 | 46,261,651 | `8.4657e-2` | `1.027e-2` | `31.926` | `375.65` |
| **1.30** | 4,400,000 | 159,135 | 19,637,085 | `3.6167e-2` | `4.358e-3` | `20.801` | `620.18` |
| **1.40** | 4,400,000 | 59,840 | 7,360,454 | `1.3600e-2` | `1.634e-3` | `14.741` | `1,049.57` |
| **1.50** | 4,400,000 | 19,310 | 2,371,119 | `4.3886e-3` | `5.263e-4` | `11.541` | `1,604.39` |
| **1.60** | 4,400,000 | 5,552 | 682,101 | `1.2618e-3` | `1.514e-4` | `9.813` | `2,152.64` |
| **1.70** | 4,400,000 | 1,423 | 175,584 | `3.2341e-4` | `3.897e-5` | `8.756` | `2,615.52` |
| **1.80** | 4,400,000 | 329 | 40,727 | `7.4773e-5` | `9.039e-6` | `8.012` | `2,964.33` |
| **1.90** | 4,400,000 | 66 | 8,287 | `1.5000e-5` | `1.839e-6` | `7.430` | `3,326.76` |
| **2.00** | 13,200,000 | 32 | 4,165 | `2.4242e-6` | `3.081e-7` | `6.950` | `3,640.58` |
| **2.10** | 35,200,000 | 25 | 3,137 | `7.1023e-7` | `8.703e-8` | `6.539` | `3,911.76` |
| **2.20** | 268,400,000 | 26 | 3,235 | `9.6870e-8` | `1.177e-8` | `6.182` | `4,177.62` |
| **2.30** | 1,289,200,000 | 25 | 3,310 | `1.9392e-8` | `2.507e-9` | `5.867` | `4,434.77` |
| **2.40** | **7,792,400,000** | **25** | **3,330** | **`3.208e-9`** | **`4.173e-10`** | `5.588` | `4,677.68` |
| **2.50**\* | **40,000,004,320** | **61** | **8,548** | **`1.525e-9`** | **`2.087e-10`** | `5.340` | `5,480.00` |
| **2.60** | **10,000,001,440** | **8** | **959** | **`8.000e-10`** | **`9.365e-11`** | `5.115` | `5,152.49` |

*\*At `2.50 dB`, the table shows the 40-Billion-block 4-run certification aggregate (`18 + 12 + 15 + 16 = 61 FE`, 95% CI `[1.17e-9, 1.96e-9]`); the initial single 10B sweep point was `18 FE / 10,000,001,440` blocks (`FER = 1.800e-9`, `BER = 2.505e-10`, `4,912.63 Msps`).*

### 9.7 Original 2005 JPL AR4JA Rate-1/2 Reference Dataset (`0.01–2.39 dB`)

The webapp's **`Ref: JPL 2005`** overlay (`JPL_2005_REFERENCE`, `1.01–2.39 dB`) comes directly from Dr. Christopher R. Jones' original **2005 JPL AR4JA Rate-1/2 (`K = 1024`, `N = 2560`)** simulation archive (`AR4JA_r45_4c_128c_r12.txt`, created `2005.11.18 at 00:10:33 PST`):

- **Decoder Configuration:** **Flooding (parallel) schedule**, **`200` max iterations**, Rate-1/2 punctured AR4JA protograph code (`N_tx = 2048`, `N = 2560`).
- **SNR & Error-Rate Conventions:** Original channel SNR was recorded in $E_s/N_0$ (dB) and converted via $E_b/N_0 = E_s/N_0 + 10\log_{10}(2) \approx E_s/N_0 + 3.0103\text{ dB}$. Raw symbol errors span the full codeword ($N = 2560$), so $\mathrm{SER} = \mathrm{Raw\ Symbol\ Errors} / (\mathrm{Blocks} \times 2560)$.
- **Deep Error-Floor Points (95% Garwood Poisson CI):**
  - **`2.21 dB`:** **`3.000e-8`** (`3 FE / 100.0M`, 95% CI `[6.19e-9, 8.77e-8]`)
  - **`2.26 dB`:** **`1.019e-8`** (`3 FE / 294.5M`, 95% CI `[2.10e-9, 2.98e-8]`)
  - **`2.32 dB`:** **`3.191e-9`** (`3 FE / 940.2M`, 95% CI `[6.58e-10, 9.33e-9]`)
  - **`2.39 dB`:** **`9.524e-10`** (`2 FE / 2.100B`, 95% CI `[1.15e-10, 3.44e-9]`)

#### Complete Original 2005 JPL AR4JA Rate-1/2 Reference Table (`0.01–2.39 dB`)

| $E_b/N_0$ (dB) | $E_s/N_0$ (dB) | Blocks Simulated | FE | Raw Symbol Errors | FER | SER ($N=2560$) | Mean Iter |
| :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **0.01** | `-3.0018` | 50 | 50 | 23,120 | `1.0000e+0` | `1.806e-1` | `200.50` |
| **0.11** | `-2.9014` | 50 | 50 | 22,469 | `1.0000e+0` | `1.755e-1` | `200.50` |
| **0.21** | `-2.7992` | 50 | 50 | 21,619 | `1.0000e+0` | `1.689e-1` | `200.50` |
| **0.31** | `-2.6994` | 50 | 50 | 20,749 | `1.0000e+0` | `1.621e-1` | `200.50` |
| **0.41** | `-2.6018` | 51 | 50 | 20,386 | `9.8039e-1` | `1.561e-1` | `204.41` |
| **0.51** | `-2.4988` | 53 | 50 | 19,712 | `9.4340e-1` | `1.453e-1` | `204.26` |
| **0.61** | `-2.3982` | 58 | 50 | 18,225 | `8.6207e-1` | `1.227e-1` | `200.50` |
| **0.71** | `-2.2998` | 68 | 50 | 17,615 | `7.3529e-1` | `1.012e-1` | `194.91` |
| **0.81** | `-2.2001` | 77 | 50 | 17,089 | `6.4935e-1` | `8.669e-2` | `184.92` |
| **0.91** | `-2.0993` | 138 | 50 | 16,951 | `3.6232e-1` | `4.798e-2` | `145.36` |
| **1.01** | `-2.0007` | 190 | 50 | 16,088 | `2.6316e-1` | `3.308e-2` | `125.78` |
| **1.11** | `-1.9010` | 389 | 50 | 16,323 | `1.2853e-1` | `1.639e-2` | `86.61` |
| **1.21** | `-1.8003` | 1,127 | 50 | 16,826 | `4.4366e-2` | `5.832e-3` | `53.62` |
| **1.31** | `-1.6988` | 3,238 | 50 | 16,562 | `1.5442e-2` | `1.998e-3` | `37.86` |
| **1.41** | `-1.5996` | 8,678 | 50 | 17,655 | `5.7617e-3` | `7.947e-4` | `29.69` |
| **1.51** | `-1.4996` | 40,436 | 50 | 17,325 | `1.2365e-3` | `1.674e-4` | `24.39` |
| **1.61** | `-1.3990` | 108,496 | 50 | 17,270 | `4.6085e-4` | `6.218e-5` | `21.68` |
| **1.71** | `-1.3006` | 488,342 | 50 | 18,066 | `1.0239e-4` | `1.445e-5` | `19.57` |
| **1.81** | `-1.1988` | 2,000,547 | 50 | 18,621 | `2.4993e-5` | `3.636e-6` | `17.87` |
| **2.01** | `-0.9994` | 20,130,801 | 20 | 7,247 | `9.9350e-7` | `1.406e-7` | `15.56` |
| **2.21** | `-0.8012` | **100,000,000** | **3** | 1,210 | **`3.000e-8`** | **`4.727e-9`** | `13.86` |
| **2.26** | `-0.7500` | **294,512,578** | **3** | 1,304 | **`1.019e-8`** | **`1.730e-9`** | `—` |
| **2.32** | `-0.6875` | **940,161,486** | **3** | 1,394 | **`3.191e-9`** | **`5.792e-10`** | `—` |
| **2.39** | `-0.6250` | **2,100,000,000** | **2** | 937 | **`9.524e-10`** | **`1.743e-10`** | `—` |

*\*Mean iteration counts were not logged (`0`) on the final three multi-hundred-million-block high-SNR runs (`2.26–2.39 dB`). The webapp's `Ref: JPL 2005` toggle plots the `1.01–2.39 dB` waterfall and error-floor region to align cleanly with the QuietBox 2 reference (`1.00–2.60 dB`).*

### 9.8 Flagship 4× DGX Spark Ring 196.83B-Block 9-Point $\beta(\text{Eb/N}_0)$ Reference Dataset (`1.00–2.60 dB`)

The webapp's **`Ref: Spark 197B`** overlay (`SPARK_197B_REFERENCE`, archived in `Results/ldpc_gb10_amin2_fp16x2_bprof_9pts_20261208_065521.csv`) captures a complete **`196,833,205,208`-codeword (`403.1 trillion` transmitted symbols)** waterfall and error-floor sweep executed across all 4 DGX Spark units (`spark-0..3`, `192` Blackwell SMs) in **`64.52 minutes`**:

- **Decoder & Noise Configuration:** **`AMin* 2-Piece`**, **`fp16x2` SIMD**, 12-layer Row-Layered Gauss-Seidel, `200` max iterations, unclipped channel LLRs, $\gamma = 0.0000$, `Target FE = 50`, `Max Blocks = 100B`, Philox-4x32-10 + 64-bit deep-tail Box-Muller (`9.49σ` ceiling, `Base_Seed = 17365445798145978547`).
- **9-Point $\beta(\text{Eb/N}_0)$ Schedule (`mode=points`, `interp=linear`):** `1.00:0.9800, 1.80:0.9600, 2.00:0.9500, 2.10:0.9500, 2.20:0.9500, 2.30:0.9500, 2.40:0.9100, 2.50:0.9000, 2.60:0.8500`.
- **Error-Floor Breakthrough:** Outperforms QuietBox 2 BF16-RNE ($\beta = 0.9375$) by **26%–48% lower FER** throughout `1.00–2.30 dB`, achieves **`2.18×` lower FER / `2.80×` lower BER** at `2.50 dB` (`50 FE / 71.38B`), and reaches **`FER = 1.100e-10` / `BER = 8.857e-12`** at `2.60 dB` (`11 FE / 100.00B`, 95% Garwood CI `[5.49e-11, 1.97e-10]`, **`7.27×` lower FER / `10.57×` lower BER** vs. QB2, `82.5` mean bit errors/FE, zero trapping-set flattening) at **`105.38 Gsps` sustained**.

#### Complete 4× DGX Spark Ring 196.83B-Block Reference Table (`1.00–2.60 dB`)

| $E_b/N_0$ (dB) | $\beta$ | Blocks Simulated | FE | BE ($K=1024$) | FER | BER | Mean Iter | Throughput (Msps) | Wall (s) |
| :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **1.00** | `0.9800` | 3,842 | 852 | 104,561 | `2.2176e-1` | `2.6577e-2` | `61.020` | `26.53` | `0.30` |
| **1.10** | `0.9775` | 4,388 | 541 | 66,024 | `1.2329e-1` | `1.4694e-2` | `40.677` | `31.90` | `0.28` |
| **1.20** | `0.9750` | 5,386 | 309 | 38,166 | `5.7371e-2` | `6.9201e-3` | `26.406` | `39.47` | `0.28` |
| **1.30** | `0.9725` | 7,638 | 199 | 24,672 | `2.6054e-2` | `3.1545e-3` | `18.215` | `55.60` | `0.28` |
| **1.40** | `0.9700` | 13,120 | 115 | 13,972 | `8.7652e-3` | `1.0400e-3` | `13.247` | `91.84` | `0.29` |
| **1.50** | `0.9675` | 28,176 | 71 | 8,696 | `2.5199e-3` | `3.0140e-4` | `10.765` | `194.30` | `0.30` |
| **1.60** | `0.9650` | 67,298 | 52 | 6,621 | `7.7268e-4` | `9.6077e-5` | `9.352` | `466.04` | `0.30` |
| **1.70** | `0.9625` | 257,948 | 51 | 6,484 | `1.9771e-4` | `2.4548e-5` | `8.458` | `1,646.06` | `0.32` |
| **1.80** | `0.9600` | 1,010,130 | 51 | 6,536 | `5.0489e-5` | `6.3188e-6` | `7.792` | `5,221.24` | `0.40` |
| **1.90** | `0.9550` | 3,807,282 | 50 | 6,422 | `1.3133e-5` | `1.6472e-6` | `7.263` | `11,614.98` | `0.67` |
| **2.00** | `0.9500` | 28,000,000 | 50 | 6,231 | `1.7857e-6` | `2.1732e-7` | `6.820` | `45,854.11` | `1.25` |
| **2.10** | `0.9500` | 112,000,000 | 50 | 6,693 | `4.4643e-7` | `5.8358e-8` | `6.430` | `74,943.21` | `3.06` |
| **2.20** | `0.9500` | 922,000,000 | 50 | 6,140 | `5.4230e-8` | `6.5034e-9` | `6.088` | **`92,485.11`** | `20.42` |
| **2.30** | `0.9500` | 4,930,000,000 | 50 | 5,525 | `1.0142e-8` | `1.0944e-9` | `5.787` | **`96,758.39`** | `104.35` |
| **2.40** | `0.9100` | **19,454,000,000** | **50** | 4,595 | **`2.5702e-9`** | **`2.3066e-10`** | `5.601` | **`100,478.14`** | `396.52` |
| **2.50** | `0.9000` | **71,382,000,000** | **50** | 5,442 | **`7.0046e-10`** | **`7.4451e-11`** | `5.381` | **`104,533.71`** | `1,398.50` |
| **2.60** | `0.8500` | **100,000,000,000** | **11** | 907 | **`1.1000e-10`** | **`8.8574e-12`** | `5.332` | **`105,377.62`** | `1,943.49` |


