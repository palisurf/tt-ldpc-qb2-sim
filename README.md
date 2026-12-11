# Universal LDPC Decoder on Parallel Inference Processing Engines

### NVIDIA DGX Spark Ring (1–4× Blackwell GB10 `sm_121`, 108.75 Gsps — 1 Trillion Codewords @ 2.70 dB) & Tenstorrent QuietBox 2 (440 Blackhole Tensix Cores, 5.48 Gsps)

**Author:** Dr. Christopher R. Jones  

---

![Kinara-AI Live GPU Lab — 4× DGX Spark 105.70 Gsps Waterfall vs. JPL 2005 with 9-Point Beta Profile Preview](docs/figures/ldpc_lab_live_jpl2005.png)
*Live 4× NVIDIA DGX Spark Ring (`192 SMs`, **`https://ldpc.kinara-ai.com/`**) completing `100.00B` codewords at `2.60 dB` (`105.70 Gsps`, `14 FE`, `FER = 1.400e-10`, `BER = 1.392e-11`, `5.332` mean iters) overlaid against the original **2005 JPL AR4JA** Flood-decoder reference, showing the 9-point $\beta(\text{Eb/N}_0)$ schedule (`0.980 → 0.850`) and inline SVG preview in the left control panel.*

![Kinara-AI Live GPU Lab — 4× DGX Spark 105.70 Gsps Waterfall vs. QuietBox 2 (40B-cert) Reference](docs/figures/ldpc_lab_live_qb2.png)
*Same completed 4× DGX Spark Ring sweep overlaid against the **QuietBox 2 Circulant DMA (40B-cert)** reference curve, highlighting the `7×` lower error floor at `2.60 dB` and the `1.90–2.60 dB` live telemetry table.*

> [!IMPORTANT]
> ### 🏆 New Milestone — 1.00 Trillion (`10¹²`) Codewords Simulated at $E_b/N_0 = 2.70\text{ dB}$ (`108.75 Gsps`)
> On the 4× NVIDIA DGX Spark Ring (`192` GB10 Blackwell SMs, `fp16x2` SIMD, `AMin* 2-Piece`, $\beta = 0.8400$, 200 max iters, unclipped), we have now simulated **`1,000,000,000,000` (`1.00 Trillion`) AR4JA Rate-1/2 codewords** at a single SNR point (`2.70 dB`) in **`5.23 hours`** (`18,832.85 s`), bringing the full `1.00–2.70 dB` curve to **`1.20 Trillion` total codewords**:
> - **Scale of 1T Blocks:** **`2.048 Quadrillion`** ($2.048 \times 10^{15}$) transmitted channel symbols (`N_tx = 2048`) and **`1.024 Quadrillion`** ($1.024 \times 10^{15}$) decoded information bits (`K = 1024` — **`128 TB`** of decoded user payload) processed in one unattended run.
> - **Ultra-Deep Error Floor Proof:** **`33` Frame Errors** → **`FER = 3.300e-11`** (`95% Garwood CI: [2.27e-11, 4.63e-11]`) and **`2,504` Bit Errors** → **`BER = 2.445e-12`** (`5.153` mean iters) — a **`3.33×`** further FER drop from `2.60 → 2.70 dB` (`21.2×` drop from `2.50 → 2.70 dB`) with **zero error-floor flattening**.
> - **Sustained Throughput:** **`108.75 Gsps`** (`108,746.13 Msps` / **`54.37 Gbps`** decoded information bit rate — **`19.8×`** QuietBox 2).

> [!TIP]
> ### 📄 Comprehensive System Architecture & Research Monographs
> - ⚡ **NVIDIA DGX Spark (`GB10 sm_121`) Technical Monograph:** [**`CUDA_GB10_architecture.md`**](engines/cuda_gb10/CUDA_GB10_architecture.md) — Native CUDA 13.0 zero-spill register-resident engine scaling to **`108.75 Gsps`** across 4× DGX Spark (**`1.00T` codewords @ `2.70 dB`**, `FER = 3.300e-11`, **`BER = 2.445e-12`**; **`200B`-block dual-run certified @ `2.60 dB`**).
> - 📥 **Tenstorrent QuietBox 2 Comprehensive Monograph (23-Page PDF):** [**`QuietBox 2 AR4JA LDPC Comprehensive Architecture & DSN TDM Report.pdf`**](docs/QUIETBOX2_AR4JA_LDPC_COMPREHENSIVE_ARCHITECTURE_AND_DSN_TDM_REPORT.pdf) — Complete LaTeX technical monograph covering the 5.29–5.485 Gsps Circulant DMA 4-Codeword architecture, QuietBox 2 hardware and SWaP-C economics (`$9,999`), Tensix tile/face formation, universal support for all 9 CCSDS AR4JA codes, 40-billion-block deep error-floor certification, and global NASA Deep Space Network (DSN) TDM.
> - 📜 **LaTeX Source:** [**`QUIETBOX2_AR4JA_LDPC_COMPREHENSIVE_ARCHITECTURE_AND_DSN_TDM_REPORT.tex`**](docs/QUIETBOX2_AR4JA_LDPC_COMPREHENSIVE_ARCHITECTURE_AND_DSN_TDM_REPORT.tex)
> - 📖 **Companion Online Markdown Summary:** [**`QuietBox 2 AR4JA LDPC Decoder System Report.md`**](docs/QUIETBOX2_CIRCULANT_DMA_DECODER_SYSTEM_REPORT_AND_TRAPPING_SET_RESEARCH.md)

---

## Overview

Characterizing Low-Density Parity-Check (LDPC) code performance in the asymptotic **"error floor"** regime ($\mathrm{FER} \le 10^{-8}$ to $10^{-10}$) is critical for deep space telemetry, optical deep-space downlinks, and mission-critical communications. Evaluating these error floors via conventional CPU cluster simulation is computationally prohibitive, requiring months or years of compute.

This project delivers a **universal, multi-gigabit LDPC Monte Carlo simulation and decoding engine** deployed on parallel AI/ML inference processing engines, demonstrated on both a **4× NVIDIA DGX Spark Ring (`GB10 sm_121`)** (**192 Blackwell SMs / 24,576 CUDA cores**) and the **Tenstorrent QuietBox 2 (QB2)** (**4 Tenstorrent Blackhole processors**, $2 \times 2$ mesh, **440 Tensix compute cores**).

The repository provides three production-grade, silicon-verified decoder architectures:
1. **NVIDIA DGX Spark Ring CUDA Engine (`engines/cuda_gb10/`, Blackwell `sm_121` Flagship)**: Native CUDA 13.0 zero-spill register-resident engine (`bf16` QB2 bit-exact, `fp32` IEEE, and `fp16x2` 2-CW SIMD) with inline stateless **Philox-4x32-10** + 64-bit deep-tail Box-Muller (`9.49σ` ceiling). Delivers **`22.65–28.57 Gsps`** on a single DGX Spark and **`105.38–108.75 Gsps`** sustained across a **4× DGX Spark Ring** (**`19.8×`** QB2), certified across **`1.00 Trillion` codewords at `2.70 dB`** (`33 FE`, **`FER = 3.300e-11`**, **`BER = 2.445e-12`**) and **200 billion codewords at `2.60 dB`** (`25 FE`, **`FER = 1.250e-10`**, **`BER = 1.139e-11`**).
2. **Tenstorrent QB2 Circulant DMA 4-Codeword Engine (Blackhole Flagship)**: Mobilizes native **512-bit L1 NOC DMA block transfers**, circulant slice alignment ($Z=128$), and 32-lane SFPU vector execution to achieve sustained throughputs of **$5.29\text{ Gsps}$** ($5,287.3\text{ Msps}$ at default $1,350\text{ MHz}$) and **$5.48\text{ Gsps}$** ($5,484.5\text{ Msps}$ / $2.74\text{ Gbps}$ information rate at $1,400\text{ MHz}$ ARC clock ceiling) across the 440-core mesh in full 200-iteration Monte Carlo sweeps.
3. **Tenstorrent QB2 5-Worker Dual-Codeword Packed Scalar Engine (Baseline)**: Mobilizes **2,200 concurrent RISC-V compute workers** across the 440 Tensix cores, achieving sustained throughputs of **$166\text{--}174\text{ Msps}$**.

The target code is the standard **CCSDS AR4JA Rate-1/2 LDPC code** ($N=2560$, $K=1024$, punctured by $P=512$ bits to $N_{\mathrm{tx}}=2048$ channel symbols) standardized in the CCSDS TM Synchronization and Channel Coding Blue Book (CCSDS 131.0-B-5).

---

## NVIDIA DGX Spark Ring (`GB10` / `sm_121`): 108.75 Gsps Blackwell CUDA Engine (1.00T Codewords @ 2.70 dB)

The [`engines/cuda_gb10/`](engines/cuda_gb10/) engine is a **100% native NVIDIA CUDA 13.0 (`sm_121`)** port of Dr. Jones' 12-layer Row-Layered Gauss-Seidel Approximate-Min\* decoder, engineered specifically for the **NVIDIA GB10 Blackwell** memory hierarchy and orchestrated across **1–4× NVIDIA DGX Spark units**—including via the live multi-GPU web lab at **`https://ldpc.kinara-ai.com/`** (supporting real-time 4-node waterfall sweeps, parallel Auto-Sweep parameter optimization, a 3-mode Belief Damping $\beta(\text{Eb/N}_0)$ editor with inline SVG schedule preview, multi-select reference overlays `Spark 1T` / `QB2 (40B)` / `JPL 2005`, and exact 95% Garwood Poisson error bars).

### 4× DGX Spark Ring Flagship Sweep (`1.00–2.70 dB`, `1.20 Trillion` Codewords — `1.00T` at `2.70 dB`)

![4× DGX Spark Ring Flagship Waterfall (1.20T Codewords — 1.00T @ 2.70 dB) vs. JPL 2005 & QuietBox 2](docs/figures/dgx_spark_4x_ar4ja_rate12_waterfall_vs_jpl2005.png)

Executed across 4× GB10 (`192 SMs`, `AMin* 2-Piece`, `fp16x2` SIMD, `200` max iterations, unclipped, `γ = 0.0000`, `Target FE = 50`) using a **10-point SNR-scheduled belief damping profile** (`1.00:0.9800, 1.80:0.9600, 2.00–2.30:0.9500, 2.40:0.9100, 2.50:0.9000, 2.60:0.8500, 2.70:0.8400` — higher $\beta$ in the waterfall, lower $\beta$ in the error floor):

| $E_b/N_0$ (dB) | $\beta$ | Blocks Simulated | FE | **4× Spark FER** | **4× Spark BER** | QB2 FER ($\beta=0.9375$) | Mean Iter | **4× Ring Gsps** | Wall Time |
| :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.00** | `0.9800` | 3,842 | 852 | `2.218e-01` | `2.658e-02` | `3.055e-01` | `61.020` | `0.03` | `0.30 s` |
| **1.10** | `0.9775` | 4,388 | 541 | `1.233e-01` | `1.469e-02` | `1.726e-01` | `40.677` | `0.03` | `0.28 s` |
| **1.20** | `0.9750` | 5,386 | 309 | `5.737e-02` | `6.920e-03` | `8.466e-02` | `26.406` | `0.04` | `0.28 s` |
| **1.30** | `0.9725` | 7,638 | 199 | `2.605e-02` | `3.154e-03` | `3.617e-02` | `18.215` | `0.06` | `0.28 s` |
| **1.40** | `0.9700` | 13,120 | 115 | `8.765e-03` | `1.040e-03` | `1.360e-02` | `13.247` | `0.09` | `0.29 s` |
| **1.50** | `0.9675` | 28,176 | 71 | `2.520e-03` | `3.014e-04` | `4.389e-03` | `10.765` | `0.19` | `0.30 s` |
| **1.60** | `0.9650` | 67,298 | 52 | `7.727e-04` | `9.608e-05` | `1.262e-03` | `9.352` | `0.47` | `0.30 s` |
| **1.70** | `0.9625` | 257,948 | 51 | `1.977e-04` | `2.455e-05` | `3.234e-04` | `8.458` | `1.65` | `0.32 s` |
| **1.80** | `0.9600` | 1,010,130 | 51 | `5.049e-05` | `6.319e-06` | `7.477e-05` | `7.792` | `5.22` | `0.40 s` |
| **1.90** | `0.9550` | 3,807,282 | 50 | `1.313e-05` | `1.647e-06` | `1.500e-05` | `7.263` | `11.61` | `0.67 s` |
| **2.00** | `0.9500` | 28,000,000 | 50 | `1.786e-06` | `2.173e-07` | `2.424e-06` | `6.820` | `45.85` | `1.25 s` |
| **2.10** | `0.9500` | 112,000,000 | 50 | `4.464e-07` | `5.836e-08` | `7.102e-07` | `6.430` | `74.94` | `3.06 s` |
| **2.20** | `0.9500` | 922,000,000 | 50 | `5.423e-08` | `6.503e-09` | `9.687e-08` | `6.088` | **`92.49`** | `20.42 s` |
| **2.30** | `0.9500` | 4,930,000,000 | 50 | `1.014e-08` | `1.094e-09` | `1.939e-08` | `5.787` | **`96.76`** | `104.35 s` |
| **2.40** | `0.9100` | **19,454,000,000** | 50 | **`2.570e-09`** | **`2.307e-10`** | `3.208e-09` | `5.601` | **`100.48`** | `6.61 min` |
| **2.50** | `0.9000` | **71,382,000,000** | 50 | **`7.005e-10`** | **`7.445e-11`** | `1.525e-09` | `5.381` | **`104.53`** | `23.31 min` |
| **2.60** | `0.8500` | **100,000,000,000** | 11 | **`1.100e-10`** | **`8.857e-12`** | `8.000e-10` | `5.332` | **`105.38`** | `32.39 min` |
| **2.70** | `0.8400` | **1,000,000,000,000** | **33** | **`3.300e-11`** | **`2.445e-12`** | — | `5.153` | **`108.75`** | **`5.23 hr`** |

> **DGX Spark Breakthrough (`1.20 Trillion` Total Codewords):** Across `1.197T` codewords (`2.451 quadrillion` transmitted channel symbols), SNR-scheduled damping outperforms the constant-$\beta$ QB2 baseline by **26%–48% lower FER** throughout the waterfall (`1.00–2.30 dB`), achieves **`2.18×` lower FER / `2.80×` lower BER** at `2.50 dB`, reaches **`FER = 1.100e-10` / `BER = 8.857e-12`** across `100B` codewords at `2.60 dB` (**`7.27×` lower FER / `10.57×` lower BER** vs. QB2), and continues cleanly down to **`FER = 3.300e-11` / `BER = 2.445e-12`** across **`1.00 Trillion` codewords at `2.70 dB`** (**`3.33×` further drop** from `2.60 → 2.70 dB`, **`21.2×` total drop** from `2.50 → 2.70 dB`, zero trapping-set flattening). See [`engines/cuda_gb10/CUDA_GB10_architecture.md`](engines/cuda_gb10/CUDA_GB10_architecture.md) for the full microarchitectural derivation and PTX/SASS audit.

### 1-Trillion-Codeword (`10¹²`) Ultra-Deep Error Floor Certification at $E_b/N_0 = 2.70\text{ dB}$ ($\beta = 0.8400$)

To push CCSDS AR4JA Rate-1/2 characterization directly into the $10^{-11}$ FER / $10^{-12}$ BER regime—well beyond any previously published hardware or software simulation—we executed a single continuous **`1,000,000,000,000`-codeword (`1.00T`)** Monte Carlo run at `2.70 dB`:

| Metric (`Eb/N0 = 2.70 dB`, `fp16x2`, `AMin* 2-Piece`, $\beta = 0.8400$) | Measured Value | Significance / Scale |
| :--- | :--- | :--- |
| **Total Codewords Simulated** | **`1,000,000,000,000`** (`1.00T`) | `10×` deeper than our `100B` runs; `476×` deeper than JPL 2005 (`2.1B` max) |
| **Transmitted Channel Symbols (`N_tx = 2048`)** | **`2.048 × 10¹⁵`** (`2.048 Quadrillion`) | Full 64-bit Philox-4x32-10 + Box-Muller AWGN (`9.49σ` tail ceiling) |
| **Decoded Information Bits (`K = 1024`)** | **`1.024 × 10¹⁵`** (`1.024 Quadrillion`) | **`128 TB`** of decoded user payload processed in a single run |
| **Frame Errors / FER (95% Garwood CI)** | **`33 FE`** → **`3.300e-11`** | Tight 95% Poisson CI: **`[2.27e-11, 4.63e-11]`** (zero floor flattening) |
| **Bit Errors / BER (`K = 1024`)** | **`2,504 BE`** → **`2.445e-12`** | Mean **`75.9`** bit errors per failed frame; `5.153` mean iterations |
| **Sustained 4× Ring Throughput & Wall Time** | **`108.75 Gsps`** (`54.37 Gbps` info) in **`5.23 hr`** | `18,832.85 s` (`~4.3 days` on QuietBox 2 @ `5.48 Gsps`; years on CPU clusters) |

### Dual-Run 200-Billion-Block Statistical Certification at $E_b/N_0 = 2.60\text{ dB}$ ($\beta = 0.8500$)

Two independent **`100B`-block** 4× DGX Spark runs (`409.6 trillion` transmitted channel symbols combined, fresh 64-bit Philox seeds) tightly bound the `2.60 dB` error rate:

| Certification Run ($E_b/N_0 = 2.60\text{ dB}$, `fp16x2`, $\beta = 0.8500$) | Blocks Simulated | Frame Errors (FE) | FER | 95% Garwood CI (FER) | BER ($K=1024$) | Mean Iter | Sustained Throughput | Wall Time |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1 (196.83B Sweep Table Above)** | `100,000,000,000` | `11` | `1.100e-10` | `[5.49e-11, 1.97e-10]` | `8.857e-12` | `5.332` | **`105.38 Gsps`** | `32.39 min` |
| **Run 2 (Live GPU Lab Screen Grabs Above)** | `100,000,000,000` | `14` | `1.400e-10` | `[7.65e-11, 2.35e-10]` | `1.392e-11` | `5.332` | **`105.70 Gsps`** | `32.29 min` |
| **Combined 2-Run Aggregate** | **`200,000,000,000`** | **`25`** | **`1.250e-10`** | **`[8.09e-11, 1.85e-10]`** | **`1.139e-11`** | **`5.332`** | **`105.54 Gsps`** | **`64.68 min`** |

### Platform Comparison: 4× DGX Spark Ring vs. 1× DGX Spark vs. QuietBox 2

| Architectural Dimension | **4× NVIDIA DGX Spark Ring** (`spark-0..3`) | **1× NVIDIA DGX Spark** (`GB10 sm_121`) | Tenstorrent QuietBox 2 (4-Chip Blackhole) |
| :--- | :--- | :--- | :--- |
| **Compute Units** | **192** SMs (`4 × 48`) | **48** Streaming Multiprocessors (SMs) | 440 Tensix cores (`4 × 110`) |
| **Vector / Scalar Lanes** | **24,576** CUDA cores | **6,144** CUDA cores (`128/SM`) | 14,080 SFPU lanes (`32/core`) |
| **Clock Rate** | **2.42–3.00 GHz** per node | **2.42 GHz** base / **3.00 GHz** boost | 1.35–1.40 GHz |
| **On-Chip Register File** | **48 MB** aggregate register file | **256 KB / SM** (`12 MB` chip-wide) | 1 KB SFPU LRegs + 4 KB DEST / core |
| **On-Chip Scratchpad** | **19.2 MB SMEM** + **96 MB L2** | **100 KB SMEM / SM** + **24 MB L2** | 1.5 MB L1 SRAM / core (`660 MB` mesh) |
| **Main Memory** | **512 GB** aggregate LPDDR5X (bypassed) | **128 GB** unified LPDDR5X (bypassed) | GDDR6 (bypassed during decode) |
| **Concurrent Codewords** | **768–1,536** (disjoint Philox streams) | **192–384** (`fp32`/`bf16`/`fp16x2`) | 1,760 (`4/core`, BF16-RNE) |
| **Sustained Throughput** | **`92–108.75 Gsps`** (**`108.75 Gsps`** @ `2.70 dB`) | **9.25–28.57 Gsps** (`2.0–2.2 dB`) | **4.91–5.48 Gsps** |

### Inverted Blackwell Memory Hierarchy & Zero-Spill Register-Resident Dataflow

On Tenstorrent Blackhole, `1.5 MB` of L1 SRAM per core makes SRAM-resident check messages natural while the 8-LReg SFPU register file is scarce. On NVIDIA GB10, the hierarchy is **inverted**: the **Register File (`256 KB/SM`)** is `2.56×` larger than Shared Memory (`100 KB/SM`). `ldpc_gb10.cu` exploits this inversion directly—holding only the 2,560 variable-node posteriors $L_v$ in bank-conflict-free Shared Memory while pinning **all 60 check-node messages per thread permanently inside static `#pragma unroll` registers**:

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│              NVIDIA GB10 (48 SMs, 6,144 CUDA Cores @ 2.42–3.00 GHz)                    │
│       Persistent Atomic Work-Queue: 4–5 Blocks/SM (192–384 CWs/Spark; 1,536/Ring)      │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PER THREADBLOCK (128 Threads = 4 Warps | 1 CW in bf16/fp32, 2 CWs in fp16x2 SIMD)     │
│                                                                                        │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ SHARED MEMORY (5.12 KB in bf16 | 10.24 KB in fp32 / fp16x2)                      │  │
│  │   smem_L[0..2047]   : Transmitted Variable Node Posteriors (L_v)                 │  │
│  │   smem_L[2048..2559]: Punctured Variable Nodes (initialized to 0.0)              │  │
│  │   Zero-Conflict Map : v(tid) = col_base + ((tid + shift) & 127)  [12 layers]     │  │
│  └──────────────────────────────▲─────────────────────────────┬─────────────────────┘  │
│                                 │ STS (L_new)                 │ LDS (L_v)              │
│  ┌──────────────────────────────┴─────────────────────────────▼─────────────────────┐  │
│  │ THREAD-LOCAL REGISTER FILE (96–127 Regs/Thread — 0 BYTES SPILL!)                 │  │
│  │   Thread tid ∈ [0..127] permanently owns 12 check nodes (60 edges total):        │  │
│  │     • R6[8][6] (48 edges, Layers 0..7)  +  R3[4][3] (12 edges, Layers 8..11)     │  │
│  │     • Compile-time #pragma unroll + constexpr tables -> 100% static reg names    │  │
│  │     • Check-message traffic to SMEM / L2 / LPDDR5X = ZERO!                       │  │
│  └──────────────────────────────────────────────────────────────────────────────────┘  │
│                                                                                        │
│  DECODE LOOP: 12 conflict-free Z=128 layers -> __syncthreads_or() exact syndrome exit  │
│  NOISE ENGINE: Inline Philox-4x32-10 + 64-bit Box-Muller (9.49σ ceiling, 0 B state)    │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Metal-Level `sm_121` Kernel Resources (`ptxas -v`), Precision Modes & Algorithms

Compiled natively with `nvcc -O3 -std=c++17 -arch=sm_121 --ptxas-options=-v` (`cuobjdump --dump-sass` confirms native Blackwell instruction emission: `2,046 LOP3`, `1,333 FFMA`, `1,146 FMNMX`, `541 HFMA2`, `168 HADD2`, `60 HMUL2`, `457 LDS`, `319 STS`, and `56 BAR.SYNC`):

| Kernel / Mode | Regs / Thread | SMEM / Block | Spill Stores / Loads | Active CWs (1× / 4× Ring) | 1× Spark Throughput | **4× Ring Throughput** | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`bf16`** (`ldpc_ar4ja_bf16_kernel`) | **96** | `5,152 B` | **`0 B / 0 B`** | `240` / **`960`** | `9.25–11 Gsps` | **`36–44 Gsps`** | 100% bit-exact QuietBox 2 BF16-RNE match |
| **`fp32`** (`ldpc_ar4ja_fp32_kernel`) | **120** | `10,272 B` | **`0 B / 0 B`** | `192` / **`768`** | `14.86–18 Gsps` | **`58–72 Gsps`** | Full IEEE FP32 reference (zero quantization) |
| **`fp16x2`** (`ldpc_ar4ja_fp16x2_kernel`) | **127** | `10,320 B` | **`0 B / 0 B`** | `384` / **`1,536`** | `22.65–28.57 Gsps` | **`92–108.75 Gsps`** | 2 CWs/blk `half2` SIMD, `±512` clamp, per-lane latch |
| **`noise_stats_kernel`** | **60** | `17,408 B` | **`0 B / 0 B`** | — | **`32.17 Gs/s`** | — | 1B-sample AWGN moments & deep-tail validator |

- **Runtime-Selectable Check-Node Algorithms (`--algo`):** All four rules (`amin2` Dr. Jones 2-piece, `amin3` 3-piece convex hull, `minsum` Normalized/Offset Min-Sum, and `exact` Jacobi Log-MAP) share the identical pairwise tree and apply final-output damping $\beta$ and offset $\gamma$ uniformly:
  $$|r_{m \to v}| = \beta \cdot \max\!\Big(\min(a, b) - g_{\mathrm{algo}}(|a - b|) - \gamma,\; 0\Big)$$
- **64-Bit Deep-Tail AWGN (`9.49σ` Ceiling) & Hardware Audit (`--verify`, `nsys`):**
  - **Bit-Exact Gatekeeper (`--verify`):** `0` LLR mismatches out of `163,840` nodes per test across all 18 differential CPU-vs-GPU tests (`bf16`, `fp32`, `fp16x2`).
  - **Deep-Tail AWGN (`--noise-stats 1000000000`):** Inline stateless **Philox-4x32-10** with 64-bit integer entropy mapped to normalized IEEE FP32 reaches **`9.49σ`** without FP64 penalty (`0.0311 s` for 1B samples = `32.17 Gsamples/s`, `Variance = 1.000033`, `Max |Z| = 6.1442σ`).
  - **Nsight Systems (`nsys`) & Roofline Audit:** `1.81498 s` single persistent kernel launch (`22.57 Gsps` on 1× GB10 @ `2.00 dB`), **`0.000 MB`** host↔device decode traffic (`2.9 µs` 40-byte counter readback), **`~0.80 IPC`** per warp scheduler (`96%` GPU util, `99–100 W`, `60–63°C`, `~174 MiB` GPU memory safely coexisting with resident `vLLM` models).

### NVIDIA DGX Spark (`GB10 sm_121`) Quick Start

```bash
cd engines/cuda_gb10

# Regenerate & verify 12-layer circulant table and compile for GB10 (sm_121, CUDA 13.0)
make clean all

# Gatekeeper 1: 100% bit-exact CPU vs. GPU differential check (bf16, fp32, fp16x2)
./ldpc_gb10 --verify

# Gatekeeper 2: 1B-sample 64-bit deep-tail AWGN validation (9.49σ ceiling)
./ldpc_gb10 --noise-stats 1000000000

# High-speed single-point run (bf16 | fp32 | fp16x2; amin2 | amin3 | minsum | exact)
./ldpc_gb10 --mode fp16x2 --algo amin2 --damping 0.9000 --offset 0.0000 --ch-clip 0.0 \
            --ebn0 2.0 --min-fe 50 --max-blocks 100000000 --max-iter 200 --seed 424242

# Multi-point waterfall sweep with QB2-compatible CSV export
./ldpc_gb10 --mode fp16x2 --algo amin2 --damping 0.9000 --waterfall 1.00:2.60:0.10 \
            --min-fe 50 --max-blocks 10000000000 --max-iter 200 --csv results_gb10.csv
```

---

## Tenstorrent QuietBox 2 (440 Blackhole Tensix Cores): 5.48 Gsps Circulant DMA Engine

![Tensix Core LDPC Dataflow & Memory Architecture](docs/figures/tensix_ldpc_dataflow_block_diagram.png)

### Architectural Forecast vs. Silicon Reality: The 5.48 Gsps Journey

Early roadmap projections anticipated that achieving 4 to 5 Gsps on the QuietBox 2 would require **64-way SIMD codeword batching** (decoding 64 independent codewords concurrently across 64 vector lanes) to hide scalar RISC-V memory latency. 

While that throughput forecast proved remarkably accurate (**$5.29\text{--}5.48\text{ Gsps}$ measured vs. $4.16\text{--}5.33\text{ Gsps}$ forecast**), the physical implementation converged on an entirely different, vastly leaner architecture:

```text
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                              THE 5 GSPS ARCHITECTURAL PIVOT                                 │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│ EARLY FORECAST (Theoretical SIMD)            SILICON REALITY (Circulant DMA Engine)         │
│ • 64 concurrent codewords per core          • 4 concurrent codewords per core (Quartet)     │
│ • Massive L1 footprint (>1.2 MB working set) • Ultra-lean L1 footprint (<375 KB, 24.5% L1)  │
│ • Complex inter-codeword vector permutations • 512-bit Stateful One-Packet L1 NOC DMA       │
│ • Vulnerable to divergence across batch     • Unconditional blind DMA + Convergence Latch   │
│ • Projected: 4.16 - 5.33 Gsps               • Measured Silicon: 5.29 - 5.48 Gsps Sustained  │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Key Pillars of the 5.29–5.48 Gsps Implementation:
1. **Zero Scalar Memory Chasing via Stateful 512-Bit NOC DMA**: Instead of thousands of scalar load/store instructions chasing graph edges in L1 SRAM, 16 bfloat16 variable node LLRs are gathered and scattered in atomic 512-bit block transfers (`noc_async_read_one_packet_with_state` / `noc_async_write_one_packet_with_state<false>`) with inline 8-byte wrap-around copies.
2. **Circulant-Aligned Face Parallelism ($Z=128$)**: Exploiting the quasi-cyclic structure of AR4JA, check nodes and variable nodes are structured into $16 \times 16$ circulant tiles mapped across Tensix hardware faces. Decoding only 4 concurrent codewords per core achieves maximum compute saturation while consuming only **$24.5\%$ of L1 SRAM**.
3. **Strict Lockstep Pipeline Locking ($\text{Gather} \to \text{Compute} \to \text{Scatter}$)**: In row-layered Gauss-Seidel decoding, 779 out of 780 tile pairs share variable nodes. Locking the tile pipeline in strict stop-and-wait order completely eliminates Read-After-Write (RAW) data hazards across shared variable nodes without needing complex multi-batch interleaving.
4. **Unconditional Blind DMA Scatter, Convergence Latching & Decoupled Parity Scan**: When codewords converge early ($H \cdot \mathbf{c}^T = \mathbf{0}$), their zero-error state is permanently locked and error counting ceases. Workers continue unconditional, blind 512-bit DMA scatter across all 4 codewords, avoiding slow scalar read-modify-write bitmasking loops. At Tile 39, `BRISC` signals `SCATTER_DONE_W0` prior to scanning the 1,024 information bits so `NCRISC` pops `cb_scratch_out` and records tile completion concurrently.
5. **Exact Round-to-Nearest-Even (RNE) SFPU Precision**: Dr. Christopher R. Jones' 2-region piecewise linear correction $g(\Delta)$ is evaluated branchlessly on the 32-lane SFPU. Preserving exact RNE mantissa precision (`u &= 0xFFFF0000U`) on check-to-variable messages in live SFPU registers while using mask-free `round_bf16_fast` on direct 16-bit `dst_reg` stores eliminates systematic bias drift and protects the deep error floor down to $10^{-10}$ FER.

#### Hardware-Measured Per-Tile Pipeline Breakdown (`T0 -> T5`)

Measured via gapless hardware wall-clock cycle timers (`T0` through `T5`) on Core `(0,0)` across all 40 row-layered tiles:

| Pipeline Stage | Pre-Opt Baseline (`cyc/tile`) | Optimized (`cyc/tile`) | Delta | Key Microarchitectural Optimization |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1: Gather (`T0 -> T1`)** | `722.4` | **`636.0`** | `-86.4 (-12.0%)` | Stateful one-packet NOC DMA (`noc_async_read_one_packet_with_state`) + inline 8-byte wrap copy |
| **Stage 2: Unpack (`T1 -> T2`)** | `124.8` | **`126.5`** | `+1.7` | Hardware Unpacker (`CB_SCRATCH_IN` $\to$ `dst_reg`) |
| **Stage 3: Math (`T2 -> T3`)** | `1,875.3` | **`1,764.5`** | `-110.8 (-5.9%)` | Fused Sign-Parity XOR & Pairwise $\mathrm{AMin}^*$ loads + mask-free `round_bf16_fast` + dead-store removal |
| **Stage 4: Pack (`T3 -> T4`)** | `209.4` | **`209.9`** | `+0.5` | Hardware Packer (`dst_reg` $\to$ `CB_SCRATCH_OUT`) |
| **Stage 5: Scatter (`T4 -> T5`)** | `924.8` | **`744.0`** | `-180.8 (-19.5%)` | Stateful NOC write + decoupled Tile 39 `BRISC` parity scan (`SCATTER_DONE_W0` signaled before scan) |
| **Exact Tile Turnaround (`T0 -> T5`)** | **`3,856.7`** | **`3,481.0`** | **`-375.7 (-9.7%)`** | Plus runtime `divu`/`remu` elimination across all 3 RISC-V cores |

---

### Key Architectural Breakthroughs (QuietBox 2)

| Subsystem | Architectural Innovation | Performance & Reliability Impact |
| :--- | :--- | :--- |
| **Massive Core Grid** | 440 Tensix cores across a $2 \times 2$ Blackhole mesh ($11 \times 10$ cores/chip) | 440 independent parallel Monte Carlo engines running embarrassingly parallel |
| **Data Movement** | **Stateful 512-Bit L1 NOC DMA** (`scatter_slice_l1` / `gather_slice_l1`) | **636 cyc/tile Gather & 744 cyc/tile Scatter** across all 6 check edges; zero scalar memory chasing |
| **Decoding Schedule** | **In-Place Row-Layered (Gauss-Seidel serial schedule)** | **$2\times$ faster convergence** over flood decoding; zero-overhead inline early syndrome termination ($H \cdot \mathbf{c}^T = \mathbf{0}$) |
| **Pipeline Architecture**| **Strict Stop-and-Wait Pipeline Locking** ($\text{Gather} \to \text{Compute} \to \text{Scatter}$) | Eliminates RAW graph hazards on shared variable nodes (`3,481.0 cyc/tile` total turnaround) |
| **Check Node Algorithm**| **True Recursive Approximate-Min\*** (Dr. Christopher R. Jones, MILCOM 2003) | Zero-transpose 32-lane pairwise $\mathrm{AMin}^*$ tree; 2-region piecewise linear $g(\Delta)$; within $0.05\text{ dB}$ of Shannon capacity |
| **PRNG & AWGN Channel** | **3-Tier Orthogonal `xoshiro128+` + 32-Lane SFPU Remez Box-Muller** | Non-overlapping runways $>3.7 \times 10^{17}$ blocks (batched) and $>1.3 \times 10^{28}$ blocks (continuous); deterministic (`--seed`) or random (`--random-seed`) |
| **Scatter Architecture** | **Unconditional Blind DMA Scatter & Convergence Latching** | Freezes converged codeword errors permanently; avoids $2\times$ scalar bitmasking penalty; cuts scatter latency by $>50\%$ |
| **L1 SRAM Optimization** | Native 16-bit brain floating-point (`Float16_b`) | Circulant DMA uses only **$24.5\%$** of $1.5\text{ MB}$ L1 SRAM; headroom directly supports codes up to $K=4096$ ($Z=512$) |
| **Sustained Throughput**| **Circulant DMA 4-Codeword Engine** (`1,350 MHz` / `1,400 MHz`) | **$5,287.3\text{ Msps}$ ($5.29\text{ Gsps}$)** at `1,350 MHz`; **$5,484.5\text{ Msps}$ ($5.48\text{ Gsps}$ / $2.74\text{ Gbps}$ info)** at `1,400 MHz` |

---

### Asymptotic Error Floor Results: 3-Dataset Benchmark (JPL 2005 vs. QB2 Scalar 5W vs. QB2 Circulant DMA 4CW)

The Tenstorrent QuietBox 2 engine has completed over **20.3 BILLION codewords** in scalar campaigns and full sweeps across 27 SNR points ($0.00\text{ dB}$ to $2.60\text{ dB}$), including **40 BILLION codewords across four independent 10-Billion-block certification runs at $2.50\text{ dB}$** and **10 BILLION codewords at $2.60\text{ dB}$**, penetrating deep into the $10^{-9}$ to $10^{-10}$ error floor regime.

Below is the official 3-dataset comparison plot, illustrating the complete waterfall and deep floor convergence across:
1. **Historical NASA JPL 2005 Benchmark** (Two-phase parallel flood schedule, up to 2.1B blocks, 200 max iterations).
2. **QuietBox 2 Scalar 5-Worker Engine** (Row-layered Gauss-Seidel schedule, 5 workers/core, unclipped bfloat16, 200 max iterations).
3. **QuietBox 2 Circulant DMA 4-Codeword Engine** (Row-layered Gauss-Seidel schedule, 512-bit L1 NOC DMA, unclipped bfloat16, 200 max iterations).

![AR4JA Rate-1/2 Waterfall Comparison: Historical JPL 2005 vs. QuietBox 2 Scalar 5W vs. QuietBox 2 Circulant DMA 4CW](docs/figures/ar4ja_rate12_3dataset_waterfall_comparison.png)

#### Summary of Deep Error Floor Points ($E_b/N_0 \ge 2.0\text{ dB}$, 200 Max Iterations)

| $E_b/N_0$ [dB] | Decoder Engine | Total Blocks Simulated | Frame Errors (FE) | FER | 95% Poisson CI (FER) | SER ($N=2560$) | Throughput / Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **2.00** | **Circulant DMA 4CW** | 13,200,000 | 32 | $2.42 \times 10^{-6}$ | $[1.66 - 3.43] \times 10^{-6}$ | $1.23 \times 10^{-7}$ | Completed (5.15 Gsps) |
| **2.00** | **Scalar 5-Worker** | 9,240,000 | 25 | $2.71 \times 10^{-6}$ | $[1.75 - 3.99] \times 10^{-6}$ | $2.70 \times 10^{-7}$ | Completed (158 Msps) |
| **2.01** | **JPL 2005 (Flood)** | 20,130,800 | 20 | $9.94 \times 10^{-7}$ | $[6.07 - 15.35] \times 10^{-7}$ | $1.41 \times 10^{-7}$ | Historical Benchmark |
| **2.10** | **Circulant DMA 4CW** | 35,200,000 | 25 | $7.10 \times 10^{-7}$ | $[4.60 - 10.48] \times 10^{-7}$ | $3.48 \times 10^{-8}$ | Completed (5.15 Gsps) |
| **2.10** | **Scalar 5-Worker** | 39,160,000 | 25 | $6.38 \times 10^{-7}$ | $[4.13 - 9.42] \times 10^{-7}$ | $6.47 \times 10^{-8}$ | Completed (158 Msps) |
| **2.20** | **Circulant DMA 4CW** | 268,400,000 | 26 | $9.69 \times 10^{-8}$ | $[6.33 - 14.16] \times 10^{-8}$ | $4.71 \times 10^{-9}$ | Completed (5.15 Gsps) |
| **2.20** | **Scalar 5-Worker** | 302,720,000 | 25 | $8.26 \times 10^{-8}$ | $[5.35 - 12.18] \times 10^{-8}$ | $7.96 \times 10^{-9}$ | Completed (158 Msps) |
| **2.26** | **JPL 2005 (Flood)** | 294,512,600 | 3 | $1.02 \times 10^{-8}$ | $[2.10 - 29.77] \times 10^{-9}$ | $1.73 \times 10^{-9}$ | Historical Benchmark |
| **2.30** | **Circulant DMA 4CW** | 1,289,200,000 | 25 | $1.94 \times 10^{-8}$ | $[1.26 - 2.86] \times 10^{-8}$ | $1.00 \times 10^{-9}$ | Completed (5.15 Gsps) |
| **2.30** | **Scalar 5-Worker** | 1,354,760,000 | 25 | $1.85 \times 10^{-8}$ | $[1.20 - 2.72] \times 10^{-8}$ | $1.71 \times 10^{-9}$ | Completed (158 Msps) |
| **2.39** | **JPL 2005 (Flood)** | 2,100,000,000 | 2 | $9.52 \times 10^{-10}$ | $[1.15 - 34.40] \times 10^{-10}$ | $1.74 \times 10^{-10}$ | Historical Benchmark |
| **2.40** | **Circulant DMA 4CW** | **7,792,400,000** | **25** | **$3.21 \times 10^{-9}$** | $[2.08 - 4.73] \times 10^{-9}$ | **$1.67 \times 10^{-10}$** | Completed (7.79B blks) |
| **2.40** | **Scalar 5-Worker** | 3,968,800,000 | 25 | $6.30 \times 10^{-9}$ | $[4.08 - 9.29] \times 10^{-9}$ | $5.09 \times 10^{-10}$ | Completed (3.97B blks) |
| **2.50** | **Circulant DMA 4CW (4x 10B Aggregate)** | **40,000,004,320** | **61** | **$1.53 \times 10^{-9}$** | $[1.17 - 1.96] \times 10^{-9}$ | **$8.54 \times 10^{-11}$** | **Completed (5.48 Gsps @ 1.4 GHz)** |
| **2.50** | **Scalar 5-Worker** | 4,667,520,000 | 11 | $2.36 \times 10^{-9}$ | $[1.18 - 4.22] \times 10^{-9}$ | $2.11 \times 10^{-10}$ | Completed (4.67B blks) |
| **2.60** | **Circulant DMA 4CW** | **10,000,000,000** | **8** | **$8.00 \times 10^{-10}$** | $[3.45 - 15.76] \times 10^{-10}$ | **$3.75 \times 10^{-11}$** | **Completed (10.0B Target)** |
| **2.60** | **Scalar 5-Worker** | **10,000,000,120** | **3** | **$3.00 \times 10^{-10}$** | $[0.62 - 8.77] \times 10^{-10}$ | **$1.40 \times 10^{-11}$** | **Completed (10.0B Target)** |

#### Multi-Run 40-Billion-Block Statistical Certification at $E_b/N_0 = 2.50\text{ dB}$

To verify zero accuracy regression across Stage 1/3/5 kernel optimizations and $1,400\text{ MHz}$ ASIC clock scaling, four independent $10\text{-Billion}$-block simulations ($81.92\text{ Trillion}$ channel symbols total) were executed at $2.50\text{ dB}$:

| Certification Run ($E_b/N_0 = 2.50\text{ dB}$) | ASIC Clock | Blocks Simulated | Frame Errors (FE) | Bit Errors (BE) | FER | BER ($K=1024$) | Sustained Throughput | Wall Time ($10^{10}$ Blks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1 (Pre-Opt Baseline)** | `1,350 MHz` | `10,000,000,000` | `18` | `2,568` | $1.80 \times 10^{-9}$ | $2.51 \times 10^{-10}$ | `4,910.8 Msps` (`4.91 Gsps`) | `69.5 min` (`4,170.5 s`) |
| **Run 2 (Pre-Opt Baseline, Seed `1001`)** | `1,350 MHz` | `10,000,001,440` | `12` | `1,622` | $1.20 \times 10^{-9}$ | $1.58 \times 10^{-10}$ | `4,910.2 Msps` (`4.91 Gsps`) | `69.5 min` (`4,171.0 s`) |
| **Run 3 (Optimized Kernel, Seed `20001`)** | `1,350 MHz` | `10,000,001,440` | `15` | `2,065` | $1.50 \times 10^{-9}$ | $2.02 \times 10^{-10}$ | **`5,287.3 Msps` (`5.29 Gsps`)** | `64.6 min` (`3,873.5 s`) |
| **Run 4 (Optimized Kernel, Random Seed)** | **`1,400 MHz`** | `10,000,001,440` | `16` | `2,293` | $1.60 \times 10^{-9}$ | $2.24 \times 10^{-10}$ | **`5,484.5 Msps` (`5.48 Gsps`)** | **`62.2 min` (`3,734.2 s`)** |
| **Combined 4-Run Aggregate** | — | **`40,000,004,320`** | **`61`** | **`8,548`** | **$1.525 \times 10^{-9}$** | **$2.087 \times 10^{-10}$** | — | — |

> **Key Takeaways & Deep Floor Verification:**
> 1. **Multi-Engine & Multi-Run Consistency**: Across $40\text{ Billion}$ blocks at $2.50\text{ dB}$, the four runs (`18, 12, 15, 16` FE) exhibit textbook Poisson variance around the combined mean of $15.25\text{ FE}$ per $10^{10}$ blocks ($\text{FER} = 1.525 \times 10^{-9}$), proving that all Stage 1/3/5 optimizations and the $1,400\text{ MHz}$ clock boost preserve mathematical fidelity down to $10^{-10}$ BER.
> 2. **Trapping-Set Error Floor Characterization**: At $2.60\text{ dB}$, both QuietBox 2 engines simulated $10\text{ Billion}$ blocks ($20.48\text{ Trillion}$ channel symbols each), demonstrating complete confidence interval overlap around $\text{FER} \approx 8 \times 10^{-10}$ ($[3.45 - 15.8] \times 10^{-10}$ for Circulant vs. $[0.62 - 8.77] \times 10^{-10}$ for Scalar 5W). All frame errors correspond to unsatisfied syndromes ($H\hat{\mathbf{c}}^T \ne \mathbf{0}$) caused by standard AR4JA trapping sets, with zero mathematical divergence.
> 3. **Throughput Multiplier**: The optimized Circulant DMA 4CW engine delivers this verified precision at sustained mesh throughputs of **$5.29\text{ Gsps}$ (`1,350 MHz`)** and **$5.48\text{ Gsps}$ (`1,400 MHz`)**—completing $10\text{ Billion}$ blocks ($20.48\text{ Trillion}$ channel symbols) in **`62.2 minutes`** (`3,734 seconds`), compared to $\approx 1.4\text{ days}$ for the 5-worker scalar engine and $\approx 8.4\text{ days}$ for a single-TRISC core.

---

### Throughput Evolution: From Scalar to 5.48 Gsps Silicon (and 108.75 Gsps on DGX Spark)

The progression of decoder architectures on the QuietBox 2—and the leap to the NVIDIA DGX Spark Ring—demonstrates the power of hardware-aligned data movement and vector math:

```text
Measured Throughput across 440 Tensix Cores (AR4JA Rate-1/2, 200 Iterations):
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 1. Initial Single-TRISC Scalar (1 CW/worker, 1 worker/core)                            │
│    ██ 28.2 Msps (Baseline)                                                             │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 2. 5-Worker Concurrent Architecture (1 CW/worker, 5 workers/core)                      │
│    █████ 79.8 Msps (2.8x speedup)                                                      │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 3. 5-Worker Dual-Codeword Packed Interleaving (2 CW/worker, 10 CW/core)                │
│    ██████████ 166.4 - 173.9 Msps (6.1x speedup, 2.1x over unpacked)                    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 4. Circulant DMA 4-Codeword Engine @ 1,350 MHz Default (3,481.0 cyc/tile)              │
│    ██████████████████████████████████████████████████████████████ 5,287.3 Msps         │
│    (5.29 Gsps Sustained on 440 Cores - 187.5x speedup! 10B blocks in 64.6 mins)        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 5. Circulant DMA 4-Codeword Engine @ 1,400 MHz ARC Boost [QB2 FLAGSHIP]                │
│    ████████████████████████████████████████████████████████████████ 5,484.5 Msps       │
│    (5.48 Gsps / 2.74 Gbps Info Rate - 194.5x speedup! 10B blocks in 62.2 mins)         │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Detailed Cross-Platform Throughput Comparison Table

| Architecture Implementation | Codewords / Core | Workers / Core | Primary Bottleneck / Mechanism | Sustained Throughput | Time to $10^{10}$ Blocks ($20.48\text{T}$ Syms) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **4× NVIDIA DGX Spark Ring (`192 SMs fp16x2`)** | **1,536** *(4×48 SMs)* | 128 thr/blk | Disjoint Philox 4-node ring (`~0.80 IPC`, `0 MB` DRAM) | **$108.75\text{ Gsps}$** *(19.8× QB2)* | **`3.1 min`** *(5.23 hr / $10^{12}$)* |
| **1× NVIDIA DGX Spark (`GB10 fp16x2`)** | **384** *(48 SMs)* | 128 thr/blk | Register-resident $R_{m,d}$ (`0 B` spill) + `half2` SIMD | **$22.65\text{--}28.57\text{ Gsps}$** | **$11.9\text{--}15.1\text{ minutes}$** |
| **QB2 Circulant DMA 4-CW (Optimized `1,400 MHz`)**| **4** | **3 (B/N/T1)** | **Stateful 512-bit DMA + Fused SFPU + `1,400 MHz` Boost** | **$5,484.5\text{ Msps}$ ($5.48\text{ Gsps}$)** | **$62.2\text{ minutes}$** |
| **QB2 Circulant DMA 4-CW (Optimized `1,350 MHz`)**| **4** | **3 (B/N/T1)** | **Stateful 512-bit DMA + Fused SFPU (`3,481.0 cyc/tile`)** | **$5,287.3\text{ Msps}$ ($5.29\text{ Gsps}$)** | **$64.6\text{ minutes}$** |
| **QB2 Circulant DMA 4-CW (Pre-Opt `1,350 MHz`)** | 4 | 3 (B/N/T1) | Standard NOC DMA + Unfused SFPU (`3,856.7 cyc/tile`) | $4,910.8\text{ Msps}$ ($4.91\text{ Gsps}$) | $69.5\text{ minutes}$ |
| **QB2 5-Worker Dual-Codeword Packed** | 10 | 5 | Scalar L1 instruction overhead | $166.4\text{--}173.9\text{ Msps}$ | $1.4\text{ days}$ |
| **QB2 5-Worker Concurrent (Unpacked)** | 5 | 5 | Unpacked L1 memory bus contention | $79.8\text{ Msps}$ | $3.0\text{ days}$ |
| **QB2 Single-TRISC Scalar (Unpacked)** | 1 | 1 | RV32 scalar memory loads & instruction latency | $28.2\text{ Msps}$ | $8.4\text{ days}$ |

---

### Parity-Check Matrix Tiles & Tensix Microarchitecture

The complete hardware mapping of the CCSDS AR4JA Rate-1/2 parity-check matrix onto the Tenstorrent QuietBox 2 architecture is illustrated below:

![CCSDS AR4JA Rate-1/2 Parity-Check Matrix Tiles, Faces, and Tensix Microarchitecture](docs/figures/ar4ja_h_matrix_tiles_and_faces_spy_plot.png)

#### Key Architectural Highlights
- **Matrix Decomposition (Panels A–C)**: Sparse structure showing 40 row-layered tiles partitioned into $16 \times 16$ faces, spanning 1,536 check nodes and 2,560 variable nodes.
- **Hardware-Code Match (Panel D)**: Circulant sub-matrix structure yields 128-byte contiguous memory slices per face across a 4-codeword SIMD quartet, enabling 2-cycle 512-bit DMA bursts ($128\text{ B} \div 64\text{ B/cyc} = 2\text{ clock cycles}$).
- **Five Workers in Harmony (Panel E)**: Parallel data movement orchestrated across BRISC (Worker 0, Faces 0 & 2) and NCRISC (Worker 1, Faces 1 & 3) alongside TRISC vector compute. Features **Zero-Transpose Vertical SIMD** (eliminating 100% of SFPU transpose bottlenecks) and **Strict Lockstep DMA with Convergence Latching** (guaranteeing zero RAW hazards and preserving 100% bit-exact silicon stability).
- **Full-Mesh Scaling (Panel F)**: Optimized `3,481.0 cyc/tile` turnaround delivering **5.29 Gsps (`1,350 MHz`) to 5.48 Gsps (`1,400 MHz`) sustained mesh throughput** ($2.64\text{--}2.74\text{ Gbps}$ information bit rate at Rate-1/2, 200 iterations max) across 440 Tensix cores—a **$31.8\times\text{--}33.0\times$ acceleration multiplier** over the verified 5-worker scalar baseline (`194.5x` over single-TRISC).

---

## Constraint Node Updating: Approximate-Min\* Algorithm

Both the NVIDIA DGX Spark and Tenstorrent QuietBox 2 engines execute Dr. Christopher R. Jones' recursive **Approximate-Min\*** algorithm (MILCOM 2003). Check node outgoing messages are governed by the Jacobi logarithm:
$$\min^*(a, b) = \ln(e^{-a} + e^{-b}) = \min(a, b) - \ln(1 + e^{-|a - b|}) = \min(a, b) - g(|a - b|)$$

### Recursive Accumulation (MILCOM 2003 True Formulation)

Instead of complex sorting or multi-element Jacobi trees, the algorithm:
1. Identifies the minimum incoming edge magnitude and index:
   $$d_{\min} = \arg\min_{d} |q_d|, \quad q_{\min} = |q_{d_{\min}}|$$
2. Recursively accumulates all other edges $k \ne d_{\min}$ via binary $\min^*(a, b)$ with piecewise-linear correction:
   $$M_{\text{others}} = \min^*_{k \ne d_{\min}} |q_k|$$
3. Performs a single final binary $\min^*$ with the minimum edge to form the all-inclusive metric:
   $$M_{\text{all}} = \min^*(M_{\text{others}}, q_{\min})$$
4. Outgoing check message magnitudes are assigned with **zero branching**:
   $$r_{\text{mag}}(d) = \begin{cases} M_{\text{others}}, & d = d_{\min} \\ M_{\text{all}}, & d \ne d_{\min} \end{cases}$$

### Zero-Transpose 32-Lane SFPU Pairwise $\mathrm{AMin}^*$ Tree & Intrinsic Damping (`compute_trisc.cpp`)

On the Tensix 32-lane SFPU, each tile packs 32 check nodes across 4 concurrent codewords vertically (`128` check evaluations per tile). Rather than transposing subvectors across lanes—where the hardware `SFPTRANSP` instruction destructively clobbers $L_4 \dots L_7$—the kernel pairs low/high faces vertically (Face `0` with Face `2` for Worker 0; Face `1` with Face `3` for Worker 1) and evaluates `sfpi_amin_star_branchless(a, b)` across all 32 lanes using a **fused prefix/suffix pairwise tree**:
- **Degree-6 Check Tiles (`compute_tile_deg6`)**: Fuses incoming sign-parity XOR accumulation with single-load pairwise reductions $m_{03} = \mathrm{AMin}^*(|q_0|, |q_3|)$, $m_{14} = \mathrm{AMin}^*(|q_1|, |q_4|)$, and $m_{25} = \mathrm{AMin}^*(|q_2|, |q_5|)$ staged in face scratch registers `6..7`, followed by cross-pair extrinsic combinations $m_{\text{oth},03} = \mathrm{AMin}^*(m_{14}, m_{25})$, $m_{\text{oth},14} = \mathrm{AMin}^*(m_{03}, m_{25})$, and $m_{\text{oth},25} = \mathrm{AMin}^*(m_{03}, m_{14})$ with zero register spills.
- **Degree-3 Check Tiles (`compute_tile_deg3`)**: Directly evaluates the 2-input extrinsic pairs $\mathrm{AMin}^*(|q_1|, |q_2|)$, $\mathrm{AMin}^*(|q_0|, |q_2|)$, and $\mathrm{AMin}^*(|q_0|, |q_1|)$ across all 4 faces.
- **Intrinsic Check-Message Damping ($\beta = 0.9375 = 15/16$)**: Prior to sign restoration (`sfpi::copysgn`) and Round-to-Nearest-Even (`round_bf16`) quantization, each outgoing check magnitude is scaled by an exact dyadic damping factor $\beta = 0.9375 = 15/16$:
  $$r_{\text{out}}(d) = \mathrm{round\_bf16}\!\left(\mathrm{sgn}(r_d) \cdot \beta \cdot \mathrm{AMin}^*_{k \ne d}(|q_k|)\right), \quad L_{\text{new}}(d) = \mathrm{round\_bf16\_fast}\!\left(q_d + r_{\text{out}}(d)\right)$$
  Applying $\beta = 0.9375$ counteracts slight positive bias from finite-precision `bfloat16` accumulation and pairwise tree non-associativity in high-girth row-layered schedules, suppressing oscillating trapping-set beliefs in the deep waterfall and error-floor regimes ($2.25\text{--}2.50\text{ dB}$).

### 2-Region Piecewise Linear Correction $g(\Delta)$

The transcendental correction $\ln(1 + e^{-\Delta})$ is evaluated using an exact, hardware-friendly 2-region piecewise linear function requiring **zero lookup tables**:
$$g(\Delta) \approx \begin{cases} 0.69315 - 0.40 \cdot \Delta, & 0 \le \Delta < 0.5 \\ 0.49315 - 0.328 \cdot (\Delta - 0.5), & 0.5 \le \Delta < 2.0 \\ 0.0, & \Delta \ge 2.0 \end{cases}$$

Evaluated branchlessly on both Blackwell CUDA cores and the Tensix SFPU vector floating-point pipeline, Approximate-Min\* delivers **$97.8\%$ of full belief propagation coding gain** at the execution speed of Min-Sum.

---

## Repository & Engine Directory Structure

```text
├── engines/
│   ├── cuda_gb10/                        # Flagship 108.75 Gsps NVIDIA DGX Spark (GB10 sm_121) CUDA Engine
│   │   ├── ldpc_gb10.cu                  # Zero-spill sm_121 kernels (bf16, fp32, fp16x2) & gatekeepers
│   │   ├── ar4ja_circulant_table.h       # Verified 12-layer Z=128 conflict-free circulant tables
│   │   ├── gen_ar4ja_layers.py           # Matrix parser & 7,680-edge conflict-free verifier
│   │   ├── Makefile                      # Native CUDA 13.0 sm_121 build rules
│   │   └── CUDA_GB10_architecture.md     # Full GB10 architecture monograph & benchmark tables
│   ├── circulant_dma_4cw/                # Tenstorrent QB2 5.29 - 5.48 Gsps Circulant DMA Engine
│   │   ├── compute_trisc.cpp             # TRISC1 32-lane SFPU Vector Approx-Min* & Remez Box-Muller kernel
│   │   ├── reader_brisc.cpp              # BRISC Stateful 512-bit DMA gather/scatter & info parity scan (Faces 0 & 2)
│   │   ├── writer_ncrisc.cpp             # NCRISC Stateful 512-bit DMA gather/scatter & syndrome check (Faces 1 & 3)
│   │   ├── ldpc_circulant_dma_core.h     # Hardware memory map, stateful NOC DMA helpers & RNE rounding
│   │   ├── ar4ja_circulant_descriptors_4cw.h # Precomputed 40-tile circulant slice descriptors
│   │   ├── ldpc_sim_circulant_dma.cpp    # 440-Core Mesh coordinator, CLI & Monte Carlo harness
│   │   └── Makefile                      # Dedicated engine build rules
│   ├── tile_matrix_4cw/                  # 4-Worker Tile Matrix DAE Engine
│   └── scalar_5w/                        # 5-Worker Dual-Codeword Packed Scalar Engine (166-174 Msps)
├── matrices/
│   ├── AR4JA_r45_4c_128c_r12.chinn.out   # CCSDS AR4JA rate-1/2 matrix (N=2560, M=1536)
│   ├── sample_16k.chinn                  # CCSDS Rate-1/2 16k matrix
│   └── test_code.chinn                   # Validation matrix
├── tests/
│   ├── test_circulant_dma_stepper.cpp    # Bit-exact 40-tile CPU vs. silicon/ttsim lockstep verifier
│   ├── unit_sfpu/                        # TRISC SFPU standalone vector unit tests
│   └── scalar_5w/                        # Legacy unit test suite
├── tools/
│   └── set_blackhole_clk.py              # Blackhole ARC AICLK override utility (1,400 MHz boost / DVFS release)
├── docs/
│   ├── figures/
│   │   ├── ldpc_lab_live_jpl2005.png     # Live GPU Lab screen grab (105.70 Gsps vs. JPL 2005)
│   │   ├── ldpc_lab_live_qb2.png         # Live GPU Lab screen grab (105.70 Gsps vs. QB2 40B-cert)
│   │   ├── dgx_spark_4x_ar4ja_rate12_waterfall_vs_jpl2005.png # 4x DGX Spark (1.20T blks; 1.00T @ 2.70 dB) vs. JPL 2005 & QB2
│   │   ├── ar4ja_rate12_3dataset_waterfall_comparison.png # 3-Dataset QB2 vs. JPL 2005 waterfall
│   │   └── ar4ja_h_matrix_tiles_and_faces_spy_plot.png # Parity-check matrix & Tensix mapping
│   ├── QUIETBOX2_CIRCULANT_DMA_DECODER_SYSTEM_REPORT_AND_TRAPPING_SET_RESEARCH.pdf # Publication PDF
│   └── QUIETBOX2_CIRCULANT_DMA_DECODER_SYSTEM_REPORT_AND_TRAPPING_SET_RESEARCH.md  # System Architecture Report
├── Results/
│   └── combined_ar4ja_r12_waterfall_iter200.png # Official waterfall comparison plot
├── run_10B_mesh.sh                       # Automated 10B-frame mesh runner with 1,400 MHz boost & cleanup trap
├── CallSim.sh                            # Master multi-SNR sweep script (supports all engines)
├── Makefile                              # Top-level build rules (circulant, tile, scalar)
└── README.md                             # Project overview & documentation
```

---

## Tenstorrent QuietBox 2 Quick Start

### 1. Requirements
- Ubuntu 22.04 / 24.04 LTS
- Tenstorrent QuietBox 2 (4 Blackhole processors in $2 \times 2$ mesh)
- TT-Metalium SDK (`export TT_METAL_RUNTIME_ROOT=/home/ttuser/tt-metal`)
- GCC 11+ with C++20 support
- Python 3.10+ (`pandas`, `numpy`, `matplotlib`, `tt_umd`)

### 2. Compilation
```bash
# Build the flagship 5.29 - 5.48 Gsps Circulant DMA Engine
make circulant -j

# Or build all engines
make all -j
```

### 3. Running Simulations

#### A. Automated 10-Billion-Frame Run at `1,400 MHz` (`5.48 Gsps`):
`run_10B_mesh.sh` automatically resets the 4-chip mesh, locks all 4 Blackhole ASICs to `1,400 MHz` (`FORCE_AICLK = 0x33`), runs the 440-core simulation with a fresh random seed, and releases the clocks back to `800 MHz` idle DVFS on exit:
```bash
# Usage: ./run_10B_mesh.sh [ebn0_db] [total_blocks] [max_iters] [batches_per_chunk]
./run_10B_mesh.sh 2.50 10000000000 200 1000000
```

#### B. Direct Mesh Execution with Deterministic (`--seed`) or Random (`--random-seed`) Noise:
The AWGN PRNG seed is decoupled from the hardware barrier counter, allowing either 100% bit-exact deterministic replay across multi-chunk runs or fresh 64-bit OS entropy seeds:
```bash
# 1. Deterministic replay with explicit user seed (bit-exact across runs):
./engines/circulant_dma_4cw/ldpc_sim_circulant_dma --mesh 2.50 10000000000 200 1000000 --seed 424242

# 2. Fresh non-repeating random seed from 64-bit std::random_device:
./engines/circulant_dma_4cw/ldpc_sim_circulant_dma --mesh 2.50 10000000000 200 1000000 --random-seed
```

#### C. Multi-SNR Waterfall Sweep (`CallSim.sh`):
```bash
# Sweep Eb/N0 from 1.0 to 2.6 dB across all 440 cores, 200 max iterations
ENGINE=circulant ./CallSim.sh 1.0:2.6:0.1 22727272 25 1000 --max_iter 200

# Baseline 5-Worker Scalar Engine sweep:
ENGINE=scalar ./CallSim.sh 1.0:2.5:0.1 22727272 25 1000 --max_iter 200
```

#### D. Manual Blackhole `1,400 MHz` Clock Control (`tools/set_blackhole_clk.py`):
```bash
# Lock all 4 Blackhole ASICs to the 1,400 MHz ARC firmware ceiling (+3.7% throughput):
source /home/ttuser/.tenstorrent-venv/bin/activate
python3 tools/set_blackhole_clk.py --mhz 1400

# Release override and return to dynamic 800 - 1,350 MHz DVFS:
python3 tools/set_blackhole_clk.py --unforce
```

#### E. Simulation-First Gatekeeper (`ttsim` Software Simulator):
Before dispatching kernel changes to physical silicon, verify bit-exact parity in the single-core `ttsim` simulator:
```bash
TT_METAL_RUNTIME_ROOT=/home/ttuser/tt-metal \
LIBTT_METAL_Simulator=/home/ttuser/sim/libtt_bh_ttsim.so \
  ./engines/circulant_dma_4cw/ldpc_sim_circulant_dma --single-core 2.0 4 200 1 --seed 1001
```

#### F. Troubleshooting & Post-Hang Hardware Reset:
If a simulation process is abruptly terminated (`kill -9` or `Ctrl-C`), TT-Metal leaves UMD device locks in shared memory and dirty state in the Tensix cores. Always perform a hardware reset of the 4-chip Blackhole mesh before launching subsequent runs:
```bash
source /home/ttuser/.tenstorrent-venv/bin/activate && tt-smi -r 0,1,2,3
```
Verify zero stale locks and clean status with `tt-smi -s`. (Note: `tt-smi -r` also resets any `FORCE_AICLK` clock override back to default DVFS.)

---

## Academic References

1. **C. Jones, E. Valles, M. Smith, and J. Villasenor**, *"Approximate-Min\* constraint node updating for LDPC and turbo decoding,"* in *Proceedings of the IEEE Military Communications Conference (MILCOM)*, Boston, MA, USA, Oct. 2003, vol. 1, pp. 157–162. doi: [10.1109/MILCOM.2003.1290100](https://doi.org/10.1109/MILCOM.2003.1290100).
2. **CCSDS 131.0-B-5**, *"TM Synchronization and Channel Coding,"* Recommended Standard (Blue Book), Consultative Committee for Space Data Systems, Washington, D.C., USA, 2021.
3. **D. E. Hocevar**, *"A reduced complexity decoder architecture via layered decoding of LDPC codes,"* in *IEEE Workshop on Signal Processing Systems (SIPS)*, Austin, TX, USA, 2004, pp. 107–112.
4. **C. Marchand and E. Boutillon**, *"Gauss-Seidel schedule for LDPC decoders,"* in *5th International Symposium on Turbo Codes and Related Topics*, Lausanne, Switzerland, 2008, pp. 248–252.
5. **N. D. Black, B. A. Miller, and T. E. Hall**, *"Gauss-Seidel iterative decoding of LDPC codes,"* in *Proceedings of the IEEE International Conference on Communications (ICC)*, New York, NY, USA, 2002.
6. **S. Blackman and D. Vigna**, *"Scrambled linear pseudorandom number generators,"* *ACM Transactions on Mathematical Software*, vol. 47, no. 4, pp. 1–32, 2021.
7. **G. E. P. Box and M. E. Muller**, *"A note on the generation of random normal deviates,"* *The Annals of Mathematical Statistics*, vol. 29, no. 2, pp. 610–611, 1958; and **G. Marsaglia and T. A. Bray**, *"A convenient method for generating normal variables,"* *SIAM Review*, vol. 6, no. 3, pp. 260–264, 1964.
