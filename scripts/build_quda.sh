#!/usr/bin/env bash
# Clone and build the exact pinned upstream lattice/quda commit for Gauge-RICE.
# Usage:
#   ./scripts/build_quda.sh
# Optional overrides:
#   QUDA_DIR=/path/to/quda QUDA_BUILD_DIR=/path/to/build QUDA_GPU_ARCH=sm_121 JOBS=16 ./scripts/build_quda.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../quda_pin.env
source "$REPO_ROOT/quda_pin.env"

QUDA_DIR="${QUDA_DIR:-$REPO_ROOT/third_party/quda}"
QUDA_BUILD_DIR="${QUDA_BUILD_DIR:-$QUDA_DIR/build}"
GPU_ARCH="${QUDA_GPU_ARCH:-sm_121}"
JOBS="${JOBS:-$(nproc)}"

if [ ! -d "$QUDA_DIR/.git" ]; then
  echo "=== Cloning upstream lattice/quda into $QUDA_DIR ==="
  mkdir -p "$(dirname "$QUDA_DIR")"
  git clone "$QUDA_REPO" "$QUDA_DIR"
fi

echo "=== Checking out pinned QUDA commit $QUDA_COMMIT ==="
git -C "$QUDA_DIR" fetch --all --tags
git -C "$QUDA_DIR" checkout --detach "$QUDA_COMMIT"

ACTUAL_COMMIT="$(git -C "$QUDA_DIR" rev-parse HEAD)"
if [ "$ACTUAL_COMMIT" != "$QUDA_COMMIT" ]; then
  echo "ERROR: QUDA commit mismatch: expected $QUDA_COMMIT, got $ACTUAL_COMMIT" >&2
  exit 1
fi
echo "Verified QUDA HEAD: $ACTUAL_COMMIT ($QUDA_COMMIT_DESC)"

echo "=== Configuring QUDA ($GPU_ARCH) ==="
cmake -S "$QUDA_DIR" -B "$QUDA_BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=RELEASE \
  -DQUDA_GPU_ARCH="$GPU_ARCH" \
  -DQUDA_MPI=OFF \
  -DQUDA_QMP=OFF \
  -DQUDA_OPENMP=ON \
  -DQUDA_DIRAC_WILSON="$QUDA_DIRAC_WILSON" \
  -DQUDA_DIRAC_CLOVER="$QUDA_DIRAC_CLOVER" \
  -DQUDA_DIRAC_CLOVER_HASENBUSCH="$QUDA_DIRAC_CLOVER" \
  -DQUDA_DIRAC_TWISTED_MASS=OFF \
  -DQUDA_DIRAC_STAGGERED=OFF \
  -DQUDA_DIRAC_DOMAIN_WALL=OFF \
  -DQUDA_MULTIGRID="$QUDA_MULTIGRID" \
  -DQUDA_MULTIGRID_NVEC_LIST="$QUDA_MULTIGRID_NVEC_LIST" \
  -DQUDA_FORCE_GAUGE="$QUDA_FORCE_GAUGE" \
  -DQUDA_GAUGE_ALG="$QUDA_GAUGE_ALG" \
  -DQUDA_GAUGE_TOOLS="$QUDA_GAUGE_TOOLS" \
  -DQUDA_INTERFACE_QDP="$QUDA_INTERFACE_QDP" \
  -DQUDA_INTERFACE_MILC="$QUDA_INTERFACE_MILC" \
  -DQUDA_PRECISION="$QUDA_PRECISION" \
  -DQUDA_RECONSTRUCT="$QUDA_RECONSTRUCT" \
  -DQUDA_BUILD_ALL_TESTS=OFF \
  -DQUDA_DOWNLOAD_EIGEN=ON

echo "=== Building libquda.so ==="
cmake --build "$QUDA_BUILD_DIR" -j "$JOBS" --target quda

echo "=== Done: $QUDA_BUILD_DIR/lib/libquda.so (commit $ACTUAL_COMMIT) ==="
