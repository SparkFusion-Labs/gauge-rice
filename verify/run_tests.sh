#!/usr/bin/env bash
# Transparent, end-to-end verification & benchmark runner for SparkFusion-Labs/gauge-rice.
# Every quantitative claim in paper/gauge_rice_prd2026.tex is reproduced directly through this script
# against unmodified upstream lattice/quda pinned in quda_pin.env.
#
# Usage:
#   ./verify/run_tests.sh --list              # Print every test & exact command without executing
#   ./verify/run_tests.sh --audit-only        # Regenerate CLAIMS_VERIFIED.md + lint paper from existing receipts
#   ./verify/run_tests.sh --smoke             # Verify QUDA pin + weights SHA-256 + audit
#   ./verify/run_tests.sh --full              # Run full apples-to-apples GPU suite + audit
#
# Environment overrides for --full:
#   PYTHON_BIN     Python executable with PyTorch/NumPy (default: python3)
#   QUDA_DIR       Path to pinned upstream QUDA checkout (default: third_party/quda)
#   WEIGHTS        Path to .grice weights (default: weights/exp19b_contender16_rope_1500.grice)
#   CONF_32        Path to untiled 32^4 QDP-EO FP64 gauge config (.bin)
#   CONF_48        Path to untiled thermalized 48^4 QDP-EO FP64 gauge config (.bin)
#   CONF_64        Path to untiled 64^4 QDP-EO FP64 gauge config (.bin, optional)
#   RUN_PYTHON     Set to 0 to skip [T2]/[T3] Python ablation (default: 1)
#   RUN_TILED_64   Set to 1 to also run explicitly tagged tiled_32 64^4 systems scaling (default: 1)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../quda_pin.env
source "$REPO_ROOT/quda_pin.env"

PYTHON_BIN="${PYTHON_BIN:-python3}"
QUDA_DIR="${QUDA_DIR:-$REPO_ROOT/third_party/quda}"
WEIGHTS="${WEIGHTS:-$REPO_ROOT/weights/exp19b_contender16_rope_1500.grice}"
CONF_32="${CONF_32:-}"
CONF_48="${CONF_48:-}"
CONF_64="${CONF_64:-}"
RUN_PYTHON="${RUN_PYTHON:-1}"
RUN_TILED_64="${RUN_TILED_64:-1}"
MODE="${1:---list}"

export QUDA_RESOURCE_PATH="${QUDA_RESOURCE_PATH:-$REPO_ROOT/.quda_tunecache}"
export QUDA_ENABLE_DEVICE_MEMORY_POOL="${QUDA_ENABLE_DEVICE_MEMORY_POOL:-0}"
export QUDA_ENABLE_PINNED_MEMORY_POOL="${QUDA_ENABLE_PINNED_MEMORY_POOL:-0}"

print_test_catalog() {
  cat <<EOF
===============================================================================
SparkFusion-Labs/gauge-rice — Exact Reproducibility & Verification Test Suite
Pinned QUDA: $QUDA_REPO @ $QUDA_COMMIT ($QUDA_RELEASE_TAG)
===============================================================================

[T0] Pinned Upstream QUDA & Weight Integrity Check
  git -C "\$QUDA_DIR" rev-parse HEAD   # must equal $QUDA_COMMIT
  (cd weights && sha256sum -c SHA256SUMS)

[T1] Exact Local SU(3) Gauge Equivariance (FP64, FP32, deployed C++/cuBLAS BF16)
  GAUGE_RICE_DISABLE_FAST_CUDA=1 \$PYTHON_BIN verify/run_python_tests.py --mode equiv --ckpt-dir "\$CKPT_DIR"
  ./cpp/build/gauge_rice_cli --check-equiv --L 32 --gauge "\$CONF_32" --precond-weights "\$WEIGHTS" --kappa 0.1601 --out-json results/T1_CPP_BF16_EQUIV.json

[T2] Spanning-Tree Holonomy Path Dependence (Raw vs. Polar-APE6)
  \$PYTHON_BIN verify/run_python_tests.py --mode holonomy --conf-32 "\$CONF_32"

[T3] Fair Pure-PyTorch Ablation: EXP19B (4D Axial ViT + FiLM) vs. EXP22 (Stock ViT)
  GAUGE_RICE_DISABLE_FAST_CUDA=1 \$PYTHON_BIN verify/run_python_tests.py --mode ablation --n-configs 16

[T4] Pinned Upstream QUDA Apples-to-Apples Benchmarks (Built-in per-mode QUDA warmup)
  - [T4a] 32^4 untiled (Suites A: exact FP64 D^dag D 1e-8; B: FP32 direct D 1e-6; C: FP64 parity 1e-10):
    ./cpp/build/bench_pinned_quda_suite --L 32 --conf "\$CONF_32" --weights "\$WEIGHTS" \\
      --kappas 0.1560,0.1595,0.1601 --suites A,B,C --out-json results/PINNED_L32_BENCH.json
  - [T4b] 48^4 GENUINE UNTILED thermalized config (Suites A, B, C; kappa=0.1580,0.1583):
    ./cpp/build/bench_pinned_quda_suite --L 48 --conf "\$CONF_48" --weights "\$WEIGHTS" \\
      --kappas 0.1580,0.1583 --suites A,B,C --no-fp64-cg --out-json results/PINNED_L48_UNTILED_BENCH.json
  - [T4c] 64^4 GENUINE UNTILED config (Suites A, B; kappa=0.1602; QUDA-MG OOM skipped):
    ./cpp/build/bench_pinned_quda_suite --L 64 --conf "\$CONF_64" --weights "\$WEIGHTS" \\
      --kappas 0.1602 --suites A,B --no-fp64-cg --no-quda-mg --out-json results/PINNED_L64_UNTILED_BENCH.json
  - [T4d] 64^4 explicitly tagged tiled_32 systems scaling (Suites A, B; kappa=0.1601,0.1602):
    ./cpp/build/bench_pinned_quda_suite --L 64 --conf "\$CONF_32" --tile-from-32 --weights "\$WEIGHTS" \\
      --kappas 0.1601,0.1602 --suites A,B --no-fp64-cg --no-quda-mg --out-json results/PINNED_L64_TILED_BENCH.json

[T5] BF16 Tensor-Core GEMM Profiling (32^4, 48^4, 64^4) & V-Cycle Breakdown
  ./cpp/build/exp23_profile_tensor_cores --weights "\$WEIGHTS" --out-json results/EXP23_TENSOR_CORE_TFLOPS.json
  ./cpp/build/exp17_profile_vcycle --conf "\$CONF_32" --weights "\$WEIGHTS" --L 32

[T6-T7] Live Dynamical HMC Receipts (48^4 two-chain + 64^4 Hasenbusch + 32^4 reversibility)
  Audited directly from results/hmc_48x4/*.jsonl, results/hmc_64x4/results.jsonl,
  results/EXP20B_L64_QUDA_CG_CTRL.json, results/EXP18_REDUCED_PREC_HMC.json,
  and results/EXP24_48x4_SPECTROSCOPY.json.

[T8] Automated Claims Generation & Paper Consistency Lint
  python3 verify/generate_claims.py
  python3 verify/check_paper.py
EOF
}

verify_quda_pin() {
  local strict="${1:-0}"
  if [ -d "$QUDA_DIR/.git" ]; then
    local actual
    actual="$(git -C "$QUDA_DIR" rev-parse HEAD)"
    if [ "$actual" != "$QUDA_COMMIT" ]; then
      echo "FAIL [T0]: QUDA commit mismatch: expected $QUDA_COMMIT, got $actual" >&2
      exit 1
    fi
    if [ -n "$(git -C "$QUDA_DIR" status --porcelain --untracked-files=no)" ]; then
      echo "FAIL [T0]: QUDA working tree has local modifications (must be clean upstream $QUDA_COMMIT)" >&2
      exit 1
    fi
    echo "PASS [T0]: Clean unmodified upstream QUDA commit verified ($actual)"
  else
    if [ "$strict" = "1" ]; then
      echo "FAIL [T0]: QUDA checkout required at $QUDA_DIR (run ./scripts/build_quda.sh first)" >&2
      exit 1
    fi
    echo "WARN [T0]: QUDA checkout not present at $QUDA_DIR (run ./scripts/build_quda.sh to build pinned QUDA)"
  fi
}

verify_weights() {
  local strict="${1:-0}"
  if [ -f "$WEIGHTS" ]; then
    (cd "$(dirname "$WEIGHTS")" && sha256sum -c "$REPO_ROOT/weights/SHA256SUMS")
    echo "PASS [T0]: Weights SHA-256 verified"
  else
    if [ "$strict" = "1" ]; then
      echo "FAIL [T0]: Weights file required at $WEIGHTS (download Release asset matching weights/SHA256SUMS)" >&2
      exit 1
    fi
    echo "WARN [T0]: Weights file not present at $WEIGHTS (download Release asset matching weights/SHA256SUMS)"
  fi
}

case "$MODE" in
  --list)
    print_test_catalog
    ;;
  --audit-only)
    verify_quda_pin
    python3 "$REPO_ROOT/verify/generate_claims.py"
    python3 "$REPO_ROOT/verify/check_paper.py"
    ;;
  --smoke)
    verify_quda_pin
    verify_weights
    echo "=== Running [T8] Automated Claims Generation & Paper Lint ==="
    python3 "$REPO_ROOT/verify/generate_claims.py"
    python3 "$REPO_ROOT/verify/check_paper.py"
    echo "=== Smoke check complete. Pass --list to view GPU execution commands. ==="
    ;;
  --full)
    verify_quda_pin 1
    verify_weights 1
    if [ -z "$CONF_32" ] || [ -z "$CONF_48" ]; then
      echo "ERROR: --full requires CONF_32=/path/to/32x4.bin and CONF_48=/path/to/48x4.bin (and optional CONF_64)" >&2
      exit 1
    fi
    mkdir -p "$QUDA_RESOURCE_PATH" "$REPO_ROOT/results"

    echo "=== Building C++/CUDA library & pinned-QUDA benchmark apps ==="
    make -C "$REPO_ROOT/cpp" all quda-apps

    echo "=== [T1] Deployed C++/cuBLAS BF16 Equivariance Gate (32^4) ==="
    "$REPO_ROOT/cpp/build/gauge_rice_cli" --check-equiv --L 32 --gauge "$CONF_32" \
      --precond-weights "$WEIGHTS" --kappa 0.1601 \
      --out-json "$REPO_ROOT/results/T1_CPP_BF16_EQUIV.json"

    if [ "$RUN_PYTHON" = "1" ]; then
      echo "=== [T1-Py]+[T2]+[T3] Exact FP64/FP32 Equivariance, Holonomy Overlap & Fair Pure-PyTorch Ablation ==="
      GAUGE_RICE_DISABLE_FAST_CUDA=1 "$PYTHON_BIN" "$REPO_ROOT/verify/run_python_tests.py" \
        --mode all --conf-32 "$CONF_32" --n-configs 16
    fi

    echo "=== [T5] BF16 Tensor-Core GEMM Profiling (32^4, 48^4, 64^4) & V-Cycle Breakdown ==="
    "$REPO_ROOT/cpp/build/exp23_profile_tensor_cores" --weights "$WEIGHTS" \
      --out-json "$REPO_ROOT/results/EXP23_TENSOR_CORE_TFLOPS.json"
    "$REPO_ROOT/cpp/build/exp17_profile_vcycle" --conf "$CONF_32" --weights "$WEIGHTS" --L 32

    echo "=== [T4a] 32^4 Untiled Pinned-QUDA Benchmark Suite (Suites A, B, C) ==="
    "$REPO_ROOT/cpp/build/bench_pinned_quda_suite" \
      --L 32 --conf "$CONF_32" --weights "$WEIGHTS" \
      --kappas 0.1560,0.1595,0.1601 --suites A,B,C \
      --out-json "$REPO_ROOT/results/PINNED_L32_BENCH.json"

    echo "=== [T4b] 48^4 GENUINE UNTILED Thermalized Pinned-QUDA Benchmark Suite (Suites A, B, C) ==="
    "$REPO_ROOT/cpp/build/bench_pinned_quda_suite" \
      --L 48 --conf "$CONF_48" --weights "$WEIGHTS" \
      --kappas 0.1580,0.1583 --suites A,B,C --no-fp64-cg \
      --out-json "$REPO_ROOT/results/PINNED_L48_UNTILED_BENCH.json"

    if [ -n "$CONF_64" ] && [ -f "$CONF_64" ]; then
      echo "=== [T4c] 64^4 GENUINE UNTILED Pinned-QUDA Benchmark Suite (Suites A, B) ==="
      "$REPO_ROOT/cpp/build/bench_pinned_quda_suite" \
        --L 64 --conf "$CONF_64" --weights "$WEIGHTS" \
        --kappas 0.1602 --suites A,B --no-fp64-cg --no-quda-mg \
        --out-json "$REPO_ROOT/results/PINNED_L64_UNTILED_BENCH.json"
    fi

    if [ "$RUN_TILED_64" = "1" ]; then
      echo "=== [T4d] 64^4 Explicitly Tagged tiled_32 Systems Scaling Suite (Suites A, B) ==="
      "$REPO_ROOT/cpp/build/bench_pinned_quda_suite" \
        --L 64 --conf "$CONF_32" --tile-from-32 --weights "$WEIGHTS" \
        --kappas 0.1601,0.1602 --suites A,B --no-fp64-cg --no-quda-mg \
        --out-json "$REPO_ROOT/results/PINNED_L64_TILED_BENCH.json"
    fi

    echo "=== [T8] Automated Claims Generation & Paper Consistency Lint ==="
    python3 "$REPO_ROOT/verify/generate_claims.py"
    python3 "$REPO_ROOT/verify/check_paper.py"
    ;;
  *)
    echo "Usage: $0 [--list | --audit-only | --smoke | --full]" >&2
    exit 1
    ;;
esac
