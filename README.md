# Gauge-RICE (`SparkFusion-Labs/gauge-rice`)

**Self-Supervised Adaptive Multigrid Setup for 4D Lattice QCD with Standard Transformer Architectures — Built Directly Inside Unmodified Upstream [QUDA](https://github.com/lattice/quda) on NVIDIA Blackwell (`GB10`, `sm_121`).**

![Operator- and Tolerance-Matched Solver Walltimes Across 32^4, 48^4, and 64^4 Against Upstream QUDA](paper/figures/fig2_scaling_and_precision_frontier.png)

### Run the Reproducibility Test Suite

```bash
# Fast smoke check (QUDA commit pin + weights SHA-256 + claims audit + paper linter):
./verify/run_tests.sh --smoke

# Inspect every exact benchmark / verification command [T0]-[T8]:
./verify/run_tests.sh --list

# Full end-to-end GPU verification suite (pinned upstream QUDA + exact physics gates):
./verify/run_tests.sh --full
```

> **Zero ML bias, zero hidden shortcuts, pinned upstream QUDA:** Every baseline Krylov solver (`QUDA EO-CG`, `QUDA EO-BiCGStab`, `QUDA-MG`), every `FP64` gauge and pseudofermion force, symplectic integration, Metropolis Hamiltonian $H$, and Wilson-flow / hadronic contraction runs **unmodified upstream [`lattice/quda`](https://github.com/lattice/quda)** pinned to exact commit [`c8e10c3cb`](quda_pin.env) (`v1.1.0` + PR #1639). The neural network's **sole job** is generating the $4^4$-block chirality-split multigrid prolongator $P_\theta[U]$ in one deterministic `BF16` Tensor-Core forward pass — fine smoothing, exact Galerkin coarsening ($D_c = P^\dagger D P$), and outer `FP64` defect correction remain **exact numerical linear algebra**.

---

## Why Gauge-RICE Exists

Modern GPUs like **NVIDIA Blackwell (`GB10` DGX Spark: 128 GB unified LPDDR5X at 273 GB/s, 500 TFLOP/s dense FP4)** have a compute-to-bandwidth ratio above **1,800 FLOP/byte** — yet 1-RHS 4D Wilson-Dirac stencils sit near **~1 FLOP/byte**.

- **Unpreconditioned `QUDA EO-CG` in `FP16`** stalls at light quark masses ($\kappa \to \kappa_c$).
- **Classical `QUDA-MG`** eliminates critical slowing down, **but** in live 1-RHS HMC where $U_\mu(x)$ evolves every MD step, rebuilding the prolongator iteratively costs **`149.8–180.4 s`** on thermalized $48^4$ (`~59–77 GiB` RAM) and **runs out of memory (`~195 GiB` volume-scaled) on $64^4$**.
- **Existing per-layer gauge-equivariant lattice networks** embed custom parallel-transport or Wilson-staple kernels into every layer, preventing unmodified dense Tensor-Core GEMMs and fused FlashAttention from running out of the box.

**Gauge-RICE** solves both bottlenecks simultaneously by isolating exact local $\mathrm{SU}(3)$ gauge covariance strictly at the **$O(N)$ $4^4$-block tokenizer / de-tokenizer boundary**:

```text
Raw 4D SU(3) Gauge Field U_mu(x)  [V = L^4 sites, 8V local gauge DoF]
   │
   ├─► Step 1: 4D Isotropic Polar-APE6 UV Filtering  (10-step Newton-Schulz -> SU(3))
   ├─► Step 2: $4^4$ Lexicographic Spanning-Tree Wilson Lines V_x  (1 3x3 matmul/site, O(N))
   ├─► Step 3: Anchor-Frame Transport -> 252 Gauge-Invariant Scalars z_b   &   14 Adjoint Matrices M_a(x)
   │                                         │                                            │
   │                                         ▼  (Stock BF16 Tensor Cores + Fused SDPA)    │ (Exact Bypass)
   │                          8-Layer Isotropic 4D Axial ViT (19.55M params)              │
   │                          + Periodic4DConv + Toroidal Physical-Scale RoPE             │
   │                          + FiLM Fine-Site Decoder                                    │
   │                                         │                                            │
   └─► Step 4: Covariant De-Tokenization  V_x^\dagger (c_0 I_3 + \sum_{a=1}^{14} c_a M_a(x))
                + 12-Step Differentiable Newton-Schulz Polar Orthonormalization (P^\dagger P = I)
                ▼
       Exact Galerkin Coarse Operator  D_c = P^\dagger D[U] P
                ▼
       Bandwidth-Compressed CUDA Two-Level V-Cycle (FP8 E4M3 / 4-bit E2M1 + INT8-Q)
                ▼
       Exact FP64 QUDA Outer Defect Correction -> Exact FP64 HMC Forces & Metropolis H
```

![Gauge-RICE Spanning-Tree Local-Frame Tokenization](paper/figures/fig_gauge_rice_mechanism.png)

---

## Verified Headline Results (Auto-Audited Against Raw Receipts)

Every number below is **automatically extracted and verified** by [`verify/generate_claims.py`](verify/generate_claims.py) directly from raw JSON/JSONL receipts in [`results/`](results/) — see [`CLAIMS_VERIFIED.md`](CLAIMS_VERIFIED.md) for the live full table including every caveat and blocked claim.

| Verification Gate / Benchmark | Measured Result (`Gauge-RICE`) | Exact Baseline / Ground Truth (Unmodified Upstream `QUDA c8e10c3cb`) | Receipt |
| :--- | :--- | :--- | :--- |
| **Exact Local $\mathrm{SU}(3)$ Equivariance (`FP64`, $8^4$)** | **`2.22 × 10⁻¹⁵`** (Axial) / `2.07 × 10⁻¹⁵` (Stock ViT) | Vanilla ViT (no Gauge-RICE): **`1.45`** (broken) | [`EXP22B`](results/EXP22B_FP64_EQUIVARIANCE_VERIFY.json) |
| **Exact Local $\mathrm{SU}(3)$ Equivariance (`FP32` / Deployed `BF16`)** | **`1.91 × 10⁻⁶`** (`FP32`, $32^4$) · **`3.56 × 10⁻³`** (C++ `BF16`) | Exact `FP64` outer refinement removes all rounding bias | [`EXP22`](results/EXP22_STOCK_VIT_ABLATION.json) · `[T1]` |
| **Fair Pure-PyTorch Ablation (`GAUGE_RICE_DISABLE_FAST_CUDA=1`)** | `EXP19B` Axial+FiLM: **`267 ms`** ($32^4$) / **`1.30 s`** ($48^4$) | `EXP22` Stock ViT: **`485 ms`** ($32^4$, **`1.82×`**) / **`2.40 s`** ($48^4$, **`1.84×`**) | [`EXP22_FAIR`](results/EXP22_FAIR_PYTORCH_ABLATION.json) |
| **Tensor-Core `BF16` GEMM Throughput (`EXP23`, GB10)** | `27.14` ($32^4$, `6.70 ms`) · `22.86` ($48^4$, `40.27 ms`) · `22.52 TFLOP/s` ($64^4$, `129.15 ms`) | Transformer GEMMs finish in **`6.0%–7.2%`** of neural forward pass | [`EXP23`](results/EXP23_TENSOR_CORE_TFLOPS.json) |
| **$32^4$ Exact `FP64` $M^\dagger M$ ($\kappa=0.1595 / 0.1601$, `1e-8`)** | **`4.31 s`** / **`15.00 s`** (`GR FP4+INT8Q`, setup+solve) | `QUDA FP16`: `9.01 s` (**`2.09×`**) / `27.05 s` (**`1.80×`**) · `QUDA FP32`: `15.10 s` (**`3.51×`**) / `33.02 s` (**`2.20×`**) | [`PINNED_L32`](results/PINNED_L32_BENCH.json) |
| **Thermalized $48^4$ ($\kappa=0.1580 / 0.1583$)** | Exact `FP64` $M^\dagger M$: **`19.27 s`** / **`23.85 s`** · Direct `FP32`: **`6.81 s`** / **`7.45 s`** (`1.99 s` setup) | `QUDA FP16` CG: `35.88 s` (**`1.86×`**) / `48.38 s` (**`2.03×`**) · `QUDA BiCGStab`: `11.80 s` (**`1.73×`**) / `15.18 s` (**`2.04×`**) · `QUDA-MG`: `156.6 s` / `187.8 s` (**`75×–91×` setup**, **`23.0×–25.2×` 1-RHS**) | [`PINNED_L48`](results/PINNED_L48_UNTILED_BENCH.json) |
| **$64^4$ Tagged `tiled_32` Equilibrated Scaling ($\kappa=0.1602$)** | Exact `FP64` $M^\dagger M$: **`368.1 s`** (`FP4+INT8Q`) / **`391.0 s`** (`FP8+FP16`) · Direct `FP32`: **`62.13 s`** (`FP8`) | `QUDA FP16` CG: **STALLS** (`6.22e-8` @ `8,000` it) · `QUDA FP32` CG: `1,148.7 s` (**`3.12×`**) · `QUDA BiCGStab`: `125.1 s` (**`2.01×`**) · `QUDA-MG`: **OOM (`~195 GiB`)** | [`PINNED_L64_TILED`](results/PINNED_L64_TILED_BENCH.json) |
| **$32^4$ Exact HMC Reversibility (Equilibrium $\kappa=0.1560$)** | **`rms(δU) = 9.04 × 10⁻¹¹`**, **`|ΔH_rt| = 2.37 × 10⁻⁵`** | Exact detailed balance; at heavy $\kappa=0.1560$, `QUDA FP16` (`18.25 s`) beats `GR` (`20.61 s`) | [`EXP18`](results/EXP18_REDUCED_PREC_HMC.json) |
| **Live Zero-Shot $48^4$ Two-Chain Dynamical HMC ($\kappa=0.1580$)** | **`540` trajectories** (`267` below + `273` hot), **`27,504` exact `FP64` solves**, **`0` breakdowns** | `max_res = 1.00 × 10⁻⁸`, `su3_u_err ≤ 1.06 × 10⁻¹³`, Hasenbusch acc **`85.2%`** (`46/54`), `~64 GiB` combined RAM (2 concurrent chains) | [`hmc_48x4/`](results/hmc_48x4/) |
| **Exact $48^4$ Quark-Propagator Parity (`tol = 1e-10`)** | **`1.59 × 10⁻⁹`** (`EXP24` `FP16-P`, `29` vs `308` it) · **`2.39 × 10⁻⁹`** (Pinned Suite C `FP4-P`, `50` vs `381` it, **`16.23` vs `48.63 s` = `3.00×`**) | Matches unmodified `QUDA` `FP64` BiCGStab to $10^{-9}$ with **`7.6×–10.6×`** fewer iterations | [`EXP24`](results/EXP24_48x4_SPECTROSCOPY.json) · [`PINNED_L48`](results/PINNED_L48_UNTILED_BENCH.json) |
| **Live Single-GPU $64^4$ Near-Critical Hasenbusch HMC ($\kappa=0.1602$)** | **`3` trajectories (`129` exact solves, `0` breakdowns)**, **`31.2 min/traj`** (`1,039` iters), **`~94–96 GiB` peak RAM** | Directly measured `QUDA EO-CG` (`FP32` sloppy, `FP64` outer): **`38.9 min/traj`** (`9,348` iters, `~83.4 GiB` RAM) — **`1.25×` walltime**, **`9.0×` fewer iters**; classical `QUDA-MG`: **OOM (`~195 GiB`)** *(early-thermalization `<P> = 0.541 → 0.551`, downhill `ΔH < 0`)* | [`hmc_64x4/`](results/hmc_64x4/results.jsonl) · [`EXP20B`](results/EXP20B_L64_QUDA_CG_CTRL.json) |

![Live Zero-Shot 48^4 Dynamical HMC Thermalization & Spectroscopy](paper/figures/fig4_48x4_thermalization_and_spectroscopy.png)

---

## Proof-Carrying Verification & Anti-Drift Suite (`verify/` + `AGENTS.md`)

A core principle of Spark Fusion Labs is **radical scientific transparency**: every claim, speedup, and quantization detail in our papers must survive automated code-and-receipt inspection.

- **[`AGENTS.md`](AGENTS.md)** — Non-negotiable engineering & scientific-integrity contract for human contributors and AI agents (forbids comparing direct-$D$ solves against $D^\dagger D$ normop baselines, forbids mixing PyTorch and C++ timings in ablations, forbids citing unmeasured `"est."` baselines, forbids calling tiled $32^4$ configs `"matched heatbath"`, and enforces static kernel-to-paper checks).
- **[`verify/generate_claims.py`](verify/generate_claims.py)** — Parses all raw JSON/JSONL receipts in `results/` **and statically inspects the actual CUDA/Python source** (`cpp/src/mg_v3_quda_opt_sm121.cu`, `cpp/apps/exp15_large_lattice_bench.cpp`, `python/src/gauge_rice_uformer.py`) to auto-generate [`CLAIMS_VERIFIED.md`](CLAIMS_VERIFIED.md) and [`results/claims_manifest.json`](results/claims_manifest.json) with explicit `VERIFIED` / `CAVEAT` / `BLOCKED` gates.
- **[`verify/check_paper.py`](verify/check_paper.py)** — Non-intrusive linter for our manually written manuscript [`paper/gauge_rice_prd2026.tex`](paper/gauge_rice_prd2026.tex): catches broken `\ref` labels (`Sec. ??`), `\cite` inside `\begin{abstract}`, out-of-order PRD `\bibitem`s, and claim/reference regressions against [`results/claims_manifest.json`](results/claims_manifest.json).
- **[`verify/run_tests.sh`](verify/run_tests.sh)** — Transparent catalog & runner showing the **exact command line** for every single test `[T0]`–`[T8]`.

```bash
# 1. Inspect every exact test command used in the paper:
./verify/run_tests.sh --list

# 2. Regenerate CLAIMS_VERIFIED.md & results/claims_manifest.json from raw receipts + source code:
python3 verify/generate_claims.py

# 3. Lint the manually authored manuscript for ref/bib/claim drift:
python3 verify/check_paper.py
```

---

## Quick Start: Exact Pinned QUDA & Gauge-RICE Build (`sm_121`)

### 1. Checkout & Build Pinned Upstream `lattice/quda`
All baselines and HMC kernels are locked to [`quda_pin.env`](quda_pin.env) (`lattice/quda` `v1.1.0`, commit `c8e10c3cba5c1313d98d0f43f74f272d3d2ad412`):

```bash
chmod +x scripts/build_quda.sh verify/run_tests.sh
./scripts/build_quda.sh
```
*(Clones `https://github.com/lattice/quda.git` into `third_party/quda`, verifies `git rev-parse HEAD == c8e10c3cba5c1313d98d0f43f74f272d3d2ad412`, and compiles `libquda.so` with `QUDA_GPU_ARCH=sm_121`, `QUDA_MULTIGRID=ON`, `QUDA_PRECISION=14`, `QUDA_RECONSTRUCT=7`.)*

### 2. Build `libgauge_rice.so` & QUDA-Integrated Drivers
```bash
cd cpp
make all          # libgauge_rice.so, gauge_rice_cli, exp17_profile_vcycle, exp19_eval_32x4, exp23_profile_tensor_cores
make quda-apps    # bench_pinned_quda_suite, bench_4way_quda_mg, exp13_hybrid_gr_qudamg, exp15_large_lattice_bench
# Note: quda_hmc_gauge_rice links QUDA's host_reference helpers (-lquda_test) and requires -DQUDA_BUILD_ALL_TESTS=ON.
```
All toolchain paths are configurable via environment variables (`QUDA_SRC_DIR`, `QUDA_BUILD_DIR`, `CUDA_HOME`, `CUDA_ARCH`). Zero hardcoded user paths.

### 3. Verify Production Weights Checksum
The exported `19.55M`-parameter `EXP19B` checkpoint (`exp19b_contender16_rope_1500.grice`, 38 MB) is distributed via GitHub Releases (kept out of git history) and verified against [`weights/SHA256SUMS`](weights/SHA256SUMS):

```bash
(cd weights && sha256sum -c SHA256SUMS)
# Expected: 4065c22faea1c88980cd01a2239de51ee95f9cadd5810dede33f4d685e025364  exp19b_contender16_rope_1500.grice
```

---

## Complete Test Matrix (`./verify/run_tests.sh --list`)

| Test ID | What It Tests | Executable / Script | Primary Receipt |
| :---: | :--- | :--- | :--- |
| **`[T0]`** | Pinned `lattice/quda` commit (`c8e10c3cb`) & weights SHA-256 | `scripts/build_quda.sh`, `sha256sum -c` | `quda_pin.env`, `weights/SHA256SUMS` |
| **`[T1]`** | Exact local $\mathrm{SU}(3)$ equivariance (`FP64`, `FP32`, deployed C++ `BF16`) | `verify/run_python_tests.py --mode equiv`, `cpp/build/gauge_rice_cli --check-equiv` | `EXP22B`, `EXP22`, `T1_CPP_BF16_EQUIV.json` |
| **`[T2]`** | Spanning-tree holonomy overlap (raw vs. `Polar-APE6`, forward vs. reverse tree) | `verify/run_python_tests.py --mode holonomy` | `EXP22D_HOLONOMY_OVERLAP.json` |
| **`[T3]`** | Matched pure-PyTorch ablation: `EXP19B` (4D Axial + FiLM) vs. `EXP22` (Stock ViT) | `GAUGE_RICE_DISABLE_FAST_CUDA=1 verify/run_python_tests.py --mode ablation` | `EXP22_FAIR_PYTORCH_ABLATION.json` |
| **`[T4]`** | Exact `FP64` $M^\dagger M$ (`1e-8`), matched `FP32` direct $D$ (`1e-6`), & `FP64` parity (`1e-10`) vs. pinned `QUDA` | `cpp/build/bench_pinned_quda_suite` | `PINNED_L{32,48_UNTILED,64_UNTILED,64_TILED}_BENCH.json` |
| **`[T5]`** | `BF16` Tensor-Core GEMM profiling ($32^4$, $48^4$, $64^4$) & V-cycle breakdown | `cpp/build/exp23_profile_tensor_cores`, `cpp/build/exp17_profile_vcycle` | `EXP23_TENSOR_CORE_TFLOPS.json` |
| **`[T6]`** | Exact $48^4$ quark-propagator parity vs. `QUDA` BiCGStab (`tol = 1e-10`) | `cpp/build/quda_hmc_gauge_rice --mode parity` | `EXP24_48x4_SPECTROSCOPY.json` |
| **`[T7]`** | Live $32^4$ reversibility, $48^4$ two-chain Hasenbusch HMC, $64^4$ capacity test | `cpp/build/quda_hmc_gauge_rice --mode run` | `results/hmc_48x4/`, `results/hmc_64x4/` |
| **`[T8]`** | Automated claims table generation & manuscript consistency lint | `verify/generate_claims.py`, `verify/check_paper.py` | `CLAIMS_VERIFIED.md`, `results/claims_manifest.json` |

---

## Repository Map

```text
SparkFusion-Labs/gauge-rice/
├── README.md                       # You are here
├── AGENTS.md                       # Non-negotiable scientific-integrity & operator-matched benchmark rules
├── ATTRIBUTION.md                  # Upstream lattice/quda attribution & prior-art provenance
├── CLAIMS_VERIFIED.md              # Auto-generated ground-truth claims table (VERIFIED/CAVEAT/BLOCKED)
├── quda_pin.env                    # Exact pinned upstream lattice/quda commit (c8e10c3cb) & CMake flags
├── scripts/build_quda.sh           # Reproducible pinned QUDA build for Blackwell sm_121
├── verify/
│   ├── run_tests.sh                # Transparent test catalog & runner (--list / --audit-only / --smoke / --full)
│   ├── run_python_tests.py         # [T1] FP64/FP32 equiv, [T2] holonomy overlap, [T3] fair pure-PyTorch ablation
│   ├── generate_claims.py          # Raw-receipt + static CUDA/Python verifier -> CLAIMS_VERIFIED.md
│   └── check_paper.py              # Non-intrusive LaTeX ref/bib/claim linter
├── cpp/
│   ├── Makefile                    # Portable C++/CUDA/QUDA Makefile (zero hardcoded paths)
│   ├── include/gauge_rice/         # grice_format.hpp, preconditioner.hpp, uformer_cublas.hpp
│   ├── src/                        # Polar-APE6, 4D Axial ViT cuBLAS, FP8/E2M1 V-cycle, FP64 defect correction
│   ├── apps/                       # bench_pinned_quda_suite, exp23_profile_tensor_cores, quda_hmc_gauge_rice, gauge_rice_cli, ...
│   └── tools/export_grice_weights.py
├── python/
│   ├── src/                        # gauge_rice_uformer.py, gauge_rice_v3.py, qcd_4d_dirac.py (self-contained, links libgauge_rice.so)
│   ├── train_gauge_rice_v3.py      # Zero-label self-supervised IR near-null-space training loop
│   └── eval_harness.py             # Equivariance, holonomy, and ablation evaluation harness
├── results/                        # Frozen raw JSON/JSONL receipts + claims_manifest.json
├── weights/SHA256SUMS              # Checksum for production .grice weights (GitHub Release asset)
└── paper/
    ├── gauge_rice_prd2026.tex      # Manually authored Physical Review D manuscript
    └── figures/                    # Reproducible figure scripts + publication PDFs & README PNGs
```

---

## Companion Repository & Attribution

- **Base LQCD Platform:** [`SparkFusion-Labs/spark-fusion-base`](https://github.com/SparkFusion-Labs/spark-fusion-base) — single-node DGX Spark `QUDA` stack (Hasenbusch HMC, 168× gauge compression, native CUDA Wilson flow & static potential, meson spectroscopy).
- **Upstream `QUDA`:** Built on and encouraging contributions to [`lattice/quda`](https://github.com/lattice/quda). Full citations and licensing details in [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`LICENSE`](LICENSE).
