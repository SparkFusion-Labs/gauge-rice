# AGENTS.md — Spark Fusion Labs `gauge-rice` Operating & Verification Guide

This file defines non-negotiable engineering, physics, and scientific-integrity rules for AI coding agents and human contributors working inside **`SparkFusion-Labs/gauge-rice`**.

---

## 1. Mission & Ownership

`SparkFusion-Labs/gauge-rice` is the reproducible software, raw-receipt, and automated claim-verification repository accompanying the *Physical Review D* manuscript on **Gauge-RICE** (amortized gauge-equivariant adaptive multigrid prolongator setup for 4D Lattice QCD on Blackwell GPUs).

- **Human author owns the manuscript prose (`paper/gauge_rice_prd2026.tex`).** Do not replace human-written LaTeX prose with opaque macro indirection or LLM boilerplate.
- **Code owns the ground-truth claims (`verify/generate_claims.py` -> `CLAIMS_VERIFIED.md` & `results/claims_manifest.json`).** Every quantitative claim reported in the paper MUST trace directly to a verified JSON/JSONL receipt and pass the hard-fail checks in `verify/generate_claims.py` and `verify/check_paper.py`.

---

## 2. Pinned Upstream QUDA Requirement

All `QUDA` baselines (`QUDA EO-CG`, `QUDA EO-BiCGStab`, `QUDA-MG`), exact `FP64` HMC forces/Hamiltonians, and spectroscopy drivers MUST link against the exact pinned upstream commit declared in `quda_pin.env`:

- **Repo:** `https://github.com/lattice/quda.git`
- **Commit:** `c8e10c3cba5c1313d98d0f43f74f272d3d2ad412` (`v1.1.0` + PR #1639)
- **Build recipe:** `./scripts/build_quda.sh`
- Never hardcode user-specific `/home/...` paths in `Makefile` or scripts; always use `QUDA_SRC_DIR`, `QUDA_BUILD_DIR`, `CUDA_HOME`, and `CUDA_ARCH`.

---

## 3. Non-Negotiable Scientific Integrity & Operator-Matched Benchmark Gates

Every benchmark, ablation, and claim in `CLAIMS_VERIFIED.md` and `paper/gauge_rice_prd2026.tex` MUST satisfy these six hard rules (enforced automatically by `verify/generate_claims.py` and `verify/check_paper.py`):

1. **Operator, precision, and tolerance parity (No apples-to-oranges speedups):**
   - Never compare a direct-$D$ solve (`Dx = b`, `FP32`, `1e-6`) against a normal-equation solve (`D^\dagger D x = \phi`, `FP64`, `1e-8`) without separating them explicitly.
   - Whenever standalone direct-$D$ solves are reported, always include `QUDA EO-BiCGStab` from the same benchmark run alongside `QUDA EO-CG` and `QUDA-MG`.
2. **No unmeasured / extrapolated headline baselines:**
   - Every headline speedup ratio MUST divide two actually measured walltimes on the **same gauge configuration (matched plaquette $\langle P \rangle$) and same stopping residual**.
   - Never promote an `"est."` (extrapolated) baseline into a headline speedup range.
3. **Strict config provenance (Tiled vs. Untiled):**
   - Never call a periodically tiled $32^4$ gauge configuration (`x & 31`, `build_tiled_gauge_qdp_eo`) a `"matched heatbath background"`. Any benchmark using tiled configs MUST be tagged `config_source = "tiled_32"` and explicitly disclosed as a systems-scaling benchmark (noting the $48^4$ seam plaquette drop and $64^4$ period-32 repetition).
   - Physics volume-transfer claims MUST come exclusively from untiled dynamical/heatbath configurations.
4. **Fair pure-PyTorch ablation parity (`EXP19B` vs. `EXP22` Stock ViT):**
   - Never mix C++/CUDA timings or convergence counts for one model against PyTorch timings/counts for another in the same table or figure panel.
   - Never enable a custom fused CUDA extension (`libuformer_fast_cuda.so`) on only one architecture when reporting a PyTorch forward-pass speedup ratio.
5. **Exact kernel-to-paper quantization honesty (`mg_v3_quda_opt_sm121.cu`):**
   - Inspect `cpp/src/mg_v3_quda_opt_sm121.cu` directly before making any 4-bit quantization claim.
   - If the CUDA kernel uses `E2M1` intrinsics with a constant global scale (`6.0f`) for $U$ and per-$4^4$-block-column `FP32` scaling for $P$, describe it accurately as `4-bit E2M1 (global/block-column scaling)` — NEVER claim 16-element two-level `FP8 E4M3 + FP32` micro-block `NVFP4` unless and until that scaling is actually implemented and verified in the kernel.
6. **Full disclosure of precision & convergence caveats:**
   - Always report deployed C++/cuBLAS `BF16` equivariance (`eps_equiv_bf16`) alongside `FP64` and `FP32` equivariance.
   - Never claim `"zero iteration loss"` for a memory optimization if any tested format (e.g., `NVFP4+INT8Q` at $64^4, \kappa=0.1602$) increases iteration count.
   - Always report $\hat{R}(P)$ alongside $\hat{R}(Q)$ when chains are still relaxing, and never label an un-equilibrated or pure-`QUDA` ensemble as a `Gauge-RICE` equilibrium spectroscopy validation.
   - Always report exact downhill $\Delta H$ values for early-thermalization stress tests.

---

## 4. Citation & Manuscript Discipline (`verify/check_paper.py`)

Before committing any edit to `paper/gauge_rice_prd2026.tex`, run:

```bash
python3 verify/generate_claims.py
python3 verify/check_paper.py
```

Hard-fail gates:
- **Zero undefined cross-references** (every `\ref{...}` must match an existing `\label{...}`; zero `??` in LaTeX logs).
- **Zero `\cite{...}` or bare `arXiv:` IDs inside `\begin{abstract}`** (APS/PRD style; preserves sequential first-appearance numbering).
- **Strict PRD first-appearance `\bibitem` order** (no swapped reference pairs).
- **Primary-source verification:** Every cited paper's claim must match what the cited paper actually proves/measures (exact format, algorithm, hardware platform, volume, and boundary conditions). Verify every cited statement directly against the primary paper before editing citations.

---

## 5. Git & Repository Hygiene

- **NEVER commit:** `*.bin` / `*.lime` gauge configs, `*.grice` / `*.pt` model weights (publish weights as GitHub Release assets verified by `weights/SHA256SUMS`), `build/`, `third_party/`, `tunecache/`, `.venv/`, or LaTeX build intermediates.
- **DO commit:** Clean C++/CUDA/Python source, `quda_pin.env`, `scripts/build_quda.sh`, `verify/` scripts, compact JSON/JSONL receipts (< 1 MB each), `CLAIMS_VERIFIED.md`, and manuscript source/figures.
- **Before launching any GPU test on DGX Spark:** Check `nvidia-smi` and `ps` so you never OOM or starve an active production HMC run.
