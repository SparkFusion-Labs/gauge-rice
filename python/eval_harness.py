#!/usr/bin/env python3
"""
eval_harness.py — IMMUTABLE Physics-Gate & Real 32^4 Wall-Clock Autoresearch Harness
(Zero-FP64, Zero-Bias, Exact Local SU(3) Equivariance Gate, Strict HMC-Chain Separation!)

Every autoresearch candidate MUST pass ALL 3 HARD PHYSICS GATES before its wall-time is ranked:
  Gate 1 (Zero ML Bias / Exact Linear Residual):
      true_res = ||A x - b||_2 / ||b||_2 < 1e-6  (on exact FP32 target operator A)
  Gate 2 (Formal Local SU(3) Gauge Equivariance across all 8V = 8.39M parameters):
      eps_equiv = || Gamma[Omega U Omega^dag](Omega v) - Omega(Gamma[U] v) ||_2 / || Omega(Gamma[U] v) ||_2 < 1e-5
  Gate 3 (Strict Chain Separation & Zero FP64):
      Trained ONLY on chain-above-{1,2} (318 configs), evaluated ONLY on held-out chain-below-{1,2} (312 configs).

Primary Wall-Clock Metrics on Full Raw 32^4 (1,048,576 sites):
  - T_HMC(1-RHS)   = t_setup_ms(U) + t_solve_1rhs_ms  (unamortized single-RHS HMC mode!)
  - T_prop(12-RHS) = t_setup_ms(U) + 12 * t_solve_1rhs_ms (full spin-color propagator mode!)
evaluated across chiral ladder kappa in {0.1560, 0.1580, 0.1595, 0.1605}.
"""

import csv
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN_ROOT = Path(os.environ.get("GAUGE_RICE_CAMPAIGN_32", str(ROOT / "data" / "campaign-32x4")))
LEDGER_PATH = ROOT / "results" / "autoresearch_ledger.tsv"

# Full 312-config held-out pool (156 chain-below-1 + 156 chain-below-2, STRICTLY unseen during training!)
# Standard autoresearch hold-out: 64 evenly-spaced held-out configs (32 chain-below-1 + 32 chain-below-2, d_traj=50!)
_BELOW1_ALL = sorted(glob.glob(str(CAMPAIGN_ROOT / "chain-below-1/configs/cfg_*.bin")))
_BELOW2_ALL = sorted(glob.glob(str(CAMPAIGN_ROOT / "chain-below-2/configs/cfg_*.bin")))
HELD_OUT_CONFIGS_ALL = _BELOW1_ALL + _BELOW2_ALL
HELD_OUT_CONFIGS_64 = _BELOW1_ALL[::5][:32] + _BELOW2_ALL[::5][:32]
HELD_OUT_CONFIGS_16 = _BELOW1_ALL[::20][:8] + _BELOW2_ALL[::20][:8]
HELD_OUT_CONFIGS = HELD_OUT_CONFIGS_64

CHIRAL_KAPPAS = [0.1560, 0.1580, 0.1595, 0.1601]

_EO_MAP_CACHE: Dict[int, np.ndarray] = {}


def get_train_config_paths() -> List[str]:
    """All 318 real 32^4 configs strictly from chain-above-{1,2} (ZERO overlap with chain-below!)."""
    paths = sorted(glob.glob(str(CAMPAIGN_ROOT / "chain-above-1/configs/cfg_*.bin"))) + sorted(
        glob.glob(str(CAMPAIGN_ROOT / "chain-above-2/configs/cfg_*.bin"))
    )
    return paths


def get_test_config_paths() -> List[str]:
    """All 312 real 32^4 configs strictly from chain-below-{1,2}."""
    paths = sorted(glob.glob(str(CAMPAIGN_ROOT / "chain-below-1/configs/cfg_*.bin"))) + sorted(
        glob.glob(str(CAMPAIGN_ROOT / "chain-below-2/configs/cfg_*.bin"))
    )
    return paths


def _get_eo_to_lex_map(L: int) -> np.ndarray:
    """QUDA QDP EO index for each lexicographic site (t, z, y, x)."""
    if L not in _EO_MAP_CACHE:
        coords = np.indices((L, L, L, L))
        t, z, y, x = coords[0], coords[1], coords[2], coords[3]
        lex = x + L * (y + L * (z + L * t))
        parity = (x + y + z + t) & 1
        Vh = (L ** 4) // 2
        _EO_MAP_CACHE[L] = (parity * Vh + (lex >> 1)).reshape(-1)
    return _EO_MAP_CACHE[L]


def load_32x4_gauge_eo_and_lex(path: str, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Loads a real 32^4 QUDA binary gauge config in pure FP32 (complex64):
      - U_eo:  (4, 2, Vh, 3, 3) complex64 — parity 0 (even) & parity 1 (odd), QDP EO order!
      - U_lex: (4, 32, 32, 32, 32, 3, 3) complex64 — lexicographic (t, z, y, x) order!
    """
    L = 32
    V = L ** 4
    Vh = V // 2
    raw = np.fromfile(path, dtype=np.float64).view(np.complex128)
    assert raw.size == 4 * V * 9, f"Bad gauge file size {raw.size} for {path}"
    U_eo_np = raw.reshape(4, 2, Vh, 3, 3).astype(np.complex64)
    eo_map = _get_eo_to_lex_map(L)
    U_lex_np = raw.reshape(4, V, 3, 3)[:, eo_map].reshape(4, L, L, L, L, 3, 3).astype(np.complex64)
    return torch.from_numpy(U_eo_np).to(device), torch.from_numpy(U_lex_np).to(device)


def load_32x4_gauge_eo(path: str, device: str = "cuda") -> torch.Tensor:
    """Fast load directly into QDP EO order (4, 2, Vh, 3, 3) complex64 — zero permutation overhead!"""
    L = 32
    Vh = (L ** 4) // 2
    raw = np.fromfile(path, dtype=np.float64).view(np.complex128)
    U_eo_np = raw.reshape(4, 2, Vh, 3, 3).astype(np.complex64)
    return torch.from_numpy(U_eo_np).to(device)


def random_su3_field(shape_prefix: Tuple[int, ...], device: str = "cuda", seed: int = 777) -> torch.Tensor:
    """Haar-like random local SU(3) gauge transformation Omega(x) in FP32."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    M = torch.complex(
        torch.randn(*shape_prefix, 3, 3, device=device, generator=g),
        torch.randn(*shape_prefix, 3, 3, device=device, generator=g),
    )
    r0 = M[..., 0, :]
    r0 = r0 / r0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r1 = M[..., 1, :]
    r1 = r1 - (r1 * r0.conj()).sum(dim=-1, keepdim=True) * r0
    r1 = r1 / r1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r2 = torch.linalg.cross(r0.conj(), r1.conj(), dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def gauge_transform_lex(U_lex: torch.Tensor, Omega_lex: torch.Tensor) -> torch.Tensor:
    """U'_mu(x) = Omega(x) U_mu(x) Omega^dag(x + mu) in lex (t,z,y,x) order."""
    # mu=0(x)->dim3, mu=1(y)->dim2, mu=2(z)->dim1, mu=3(t)->dim0
    axis_map = [3, 2, 1, 0]
    out = []
    for mu in range(4):
        Om_shift = torch.roll(Omega_lex, -1, dims=axis_map[mu])
        out.append(Omega_lex @ U_lex[mu] @ Om_shift.conj().transpose(-2, -1))
    return torch.stack(out, dim=0)


def lex_to_eo_gauge(U_lex: torch.Tensor) -> torch.Tensor:
    """Convert (4, L, L, L, L, 3, 3) lex gauge -> (4, 2, Vh, 3, 3) QDP EO gauge."""
    L = U_lex.shape[1]
    V = L ** 4
    Vh = V // 2
    eo_map = torch.from_numpy(_get_eo_to_lex_map(L)).to(U_lex.device)
    U_eo = torch.empty((4, V, 3, 3), dtype=U_lex.dtype, device=U_lex.device)
    U_eo[:, eo_map] = U_lex.reshape(4, V, 3, 3)
    return U_eo.reshape(4, 2, Vh, 3, 3)


def lex_to_eo_spinor(psi_lex: torch.Tensor) -> torch.Tensor:
    """Convert (L, L, L, L, 4, 3) lex spinor -> (2, Vh, 4, 3) QDP EO spinor."""
    L = psi_lex.shape[0]
    V = L ** 4
    Vh = V // 2
    eo_map = torch.from_numpy(_get_eo_to_lex_map(L)).to(psi_lex.device)
    psi_eo = torch.empty((V, 4, 3), dtype=psi_lex.dtype, device=psi_lex.device)
    psi_eo[eo_map] = psi_lex.reshape(V, 4, 3)
    return psi_eo.reshape(2, Vh, 4, 3)


def apply_gauge_to_spinor_lex(Omega_lex: torch.Tensor, psi_lex: torch.Tensor) -> torch.Tensor:
    """(Omega psi)(x)_{s,a} = sum_b Omega(x)_{a,b} psi(x)_{s,b}."""
    return torch.einsum("...ab,...sb->...sa", Omega_lex, psi_lex)


def verify_local_su3_equivariance(
    apply_precond_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    U_lex: torch.Tensor,
    parity_only: Optional[int] = None,
    seed: int = 2026,
) -> float:
    """
    FORMAL HARD PHYSICS GATE #2: Local SU(3) Gauge Equivariance across all 8V = 8.39M parameters!
      eps_equiv = || Gamma[Omega U Omega^dag](Omega v) - Omega(Gamma[U] v) ||_2 / || Omega(Gamma[U] v) ||_2
    Must satisfy eps_equiv < 1e-5 in pure FP32!
    If parity_only == 0 (even-odd preconditioner acting on even spinor of shape (Vh, 4, 3)),
    passes U_lex and transforms even-parity spinor v_e cleanly.
    """
    L = U_lex.shape[1]
    Omega_lex = random_su3_field((L, L, L, L), device=str(U_lex.device), seed=seed)
    U_prime_lex = gauge_transform_lex(U_lex, Omega_lex)

    g = torch.Generator(device=U_lex.device)
    g.manual_seed(seed + 1)
    v_lex = torch.complex(
        torch.randn(L, L, L, L, 4, 3, device=U_lex.device, generator=g),
        torch.randn(L, L, L, L, 4, 3, device=U_lex.device, generator=g),
    )
    v_lex = v_lex / v_lex.norm()
    v_prime_lex = apply_gauge_to_spinor_lex(Omega_lex, v_lex)

    if parity_only is not None:
        v_eo = lex_to_eo_spinor(v_lex)[parity_only]
        vp_eo = lex_to_eo_spinor(v_prime_lex)[parity_only]
        out1 = apply_precond_fn(U_lex, v_eo)
        out2 = apply_precond_fn(U_prime_lex, vp_eo)
        # Transform out1 by Omega on even parity
        Omega_eo = lex_to_eo_gauge(Omega_lex.unsqueeze(0).expand(4, -1, -1, -1, -1, -1, -1))[0, parity_only]
        Om_out1 = torch.einsum("nab,nsb->nsa", Omega_eo, out1)
        return float((out2 - Om_out1).norm().item() / Om_out1.norm().clamp_min(1e-12).item())
    else:
        out1 = apply_precond_fn(U_lex, v_lex)
        out2 = apply_precond_fn(U_prime_lex, v_prime_lex)
        Om_out1 = apply_gauge_to_spinor_lex(Omega_lex, out1)
        return float((out2 - Om_out1).norm().item() / Om_out1.norm().clamp_min(1e-12).item())


def log_ledger_row(
    exp_id: str,
    description: str,
    kappa: float,
    iters: float,
    setup_ms: float,
    solve_1rhs_ms: float,
    true_res: float,
    eps_equiv: float,
    status: str,
    notes: str = "",
):
    """Append a verified run to the persistent autoresearch ledger (TSV)."""
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "timestamp", "exp_id", "description", "kappa", "iters",
        "setup_ms", "solve_1rhs_ms", "total_1rhs_ms", "total_12rhs_ms",
        "true_res", "eps_equiv", "gates_pass", "status", "notes",
    ]
    write_hdr = not LEDGER_PATH.exists()
    gates_pass = (true_res < 1e-6) and (eps_equiv < 1e-5)
    row = [
        time.strftime("%Y-%m-%dT%H:%M:%S"),
        exp_id,
        description,
        f"{kappa:.4f}",
        f"{iters:.1f}",
        f"{setup_ms:.2f}",
        f"{solve_1rhs_ms:.2f}",
        f"{setup_ms + solve_1rhs_ms:.2f}",
        f"{setup_ms + 12.0 * solve_1rhs_ms:.2f}",
        f"{true_res:.2e}",
        f"{eps_equiv:.2e}",
        "PASS" if gates_pass else "FAIL",
        status,
        notes,
    ]
    with open(LEDGER_PATH, "a", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        if write_hdr:
            w.writerow(header)
        w.writerow(row)
    print(
        f"[LEDGER] {exp_id:12s} | k={kappa:.4f} | it={iters:6.1f} | setup={setup_ms:6.1f}ms | "
        f"solve={solve_1rhs_ms:7.1f}ms | 1-RHS={setup_ms+solve_1rhs_ms:7.1f}ms | "
        f"12-RHS={setup_ms+12*solve_1rhs_ms:8.1f}ms | res={true_res:.1e} | equiv={eps_equiv:.1e} | "
        f"{'PASS' if gates_pass else 'FAIL'} ({status})"
    )
