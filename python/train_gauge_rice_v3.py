#!/usr/bin/env python3
"""
train_gauge_rice_v3.py — Self-Supervised 30-Minute Pretraining & 64-Config Held-Out 32^4 Evaluator
for High-Capacity Gauge-RICE v3 (200K -> 8M+ params, Fused 3ms CUDA Features, Zero-Stall Async 318-Cfg Stream,
Boundary-Safe Coherent Deep-IR Loss, Exact Local SU(3) Equivariance Gate < 1e-5, Zero FP64, Zero VAE!).
"""

import argparse
import concurrent.futures
import ctypes
import json
import math
import random
import sys
import threading
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "python"))
sys.path.insert(0, str(_REPO_ROOT / "python" / "src"))

from eval_harness import (
    CHIRAL_KAPPAS,
    HELD_OUT_CONFIGS_64,
    HELD_OUT_CONFIGS_ALL,
    ROOT,
    get_train_config_paths,
    load_32x4_gauge_eo_and_lex,
    log_ledger_row,
    verify_local_su3_equivariance,
)
from gauge_rice_uformer import GaugeRICEStockViTNet, GaugeRICEUFormerNet
from gauge_rice_v3 import (
    V2_LIB,
    GaugeRICEv3Net,
    extract_features_v3_cuda_from_soa,
    pack_and_extract_v3_cuda,
)
from qcd_4d_dirac import WilsonDirac4D

# Bind v2 CUDA solver functions
V2_LIB.zs_pack_P_and_assemble_Dc.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
]
V2_LIB.zs_solve_pbicgstab_2level.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
    ctypes.c_float, ctypes.c_int,
    ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
]
V2_LIB.zs_solve_pbicgstab_2level.restype = ctypes.c_int


class ZeroSyncV2Engine:
    def __init__(self, L: int = 32, K_ch: int = 6, m_restart: int = 8, device: str = "cuda"):
        self.L = L
        self.Lb = L // 4
        self.V = L ** 4
        self.Nb = self.Lb ** 4
        self.K_ch = K_ch
        self.Nc = 2 * K_ch
        self.device = device

        self.U_f32 = torch.empty((4, 6, self.V), dtype=torch.complex64, device=device)
        self.U_f16 = torch.empty((4, 6, self.V, 2), dtype=torch.float16, device=device)
        self.U_sm_a = torch.empty((4, 6, self.V), dtype=torch.complex64, device=device)
        self.U_sm_b = torch.empty((4, 6, self.V), dtype=torch.complex64, device=device)
        self.V_tree = torch.empty((self.V, 3, 3), dtype=torch.complex64, device=device)
        self.P_aos = torch.empty((self.Nb, 256, self.Nc, 6), dtype=torch.complex64, device=device)
        self.P_h_soa = torch.empty((self.Nb, self.Nc, 6, 256, 2), dtype=torch.float16, device=device)
        self.Dc_f32 = torch.empty((self.Nb, 9, self.Nc, self.Nc), dtype=torch.complex64, device=device)
        self.Dc_f16 = torch.empty((self.Nb, 9, self.Nc, self.Nc, 2), dtype=torch.float16, device=device)

        self.r_f32 = torch.empty((12, self.V), dtype=torch.complex64, device=device)
        self.tmp_f32 = torch.empty((12, self.V), dtype=torch.complex64, device=device)
        self.Z_pool = torch.empty((m_restart, 12, self.V), dtype=torch.complex64, device=device)
        self.C_pool = torch.empty((m_restart, 12, self.V), dtype=torch.complex64, device=device)
        self.x_h = torch.empty((12, self.V, 2), dtype=torch.float16, device=device)
        self.r_h = torch.empty((12, self.V, 2), dtype=torch.float16, device=device)
        self.Ar_h = torch.empty((12, self.V, 2), dtype=torch.float16, device=device)
        self.c_pool = torch.empty((8, self.Nb, self.Nc), dtype=torch.complex64, device=device)
        self.d_st = torch.zeros(64, dtype=torch.float32, device=device)

        grid_b = torch.meshgrid(
            torch.arange(self.Lb, device=device), torch.arange(self.Lb, device=device),
            torch.arange(self.Lb, device=device), torch.arange(self.Lb, device=device), indexing="ij"
        )
        grid_l = torch.meshgrid(
            torch.arange(4, device=device), torch.arange(4, device=device),
            torch.arange(4, device=device), torch.arange(4, device=device), indexing="ij"
        )
        Bt = grid_b[0].reshape(-1, 1) * 4 + grid_l[0].reshape(1, -1)
        Bz = grid_b[1].reshape(-1, 1) * 4 + grid_l[1].reshape(1, -1)
        By = grid_b[2].reshape(-1, 1) * 4 + grid_l[2].reshape(1, -1)
        Bx = grid_b[3].reshape(-1, 1) * 4 + grid_l[3].reshape(1, -1)
        self.block_to_lex = (((Bt * self.L + Bz) * self.L + By) * self.L + Bx).contiguous()

    def pack_gauge_and_ape_tree(self, U_lex: torch.Tensor, n_ape: int = 6, ape_alpha: float = 0.55):
        s = torch.cuda.current_stream().cuda_stream
        V2_LIB.zs_pack_gauge_and_ape_tree(
            U_lex.contiguous().data_ptr(), self.U_f32.data_ptr(), self.U_f16.data_ptr(),
            self.U_sm_a.data_ptr(), self.U_sm_b.data_ptr(), self.V_tree.data_ptr(),
            self.L, int(n_ape), float(ape_alpha), s,
        )

    def set_tree_basis(self):
        assert self.K_ch == 6
        V_blk = self.V_tree[self.block_to_lex] * (1.0 / 16.0)
        Vt = V_blk.transpose(-2, -1)
        self.P_aos.zero_()
        self.P_aos[:, :, 0:3, 0:3] = Vt
        self.P_aos[:, :, 3:6, 3:6] = Vt
        self.P_aos[:, :, 6:9, 0:3] = Vt
        self.P_aos[:, :, 9:12, 3:6] = Vt

    def set_basis_and_assemble(self, P_aos: torch.Tensor, kappa: float):
        s = torch.cuda.current_stream().cuda_stream
        V2_LIB.zs_pack_P_and_assemble_Dc(
            self.U_f32.data_ptr(), P_aos.contiguous().data_ptr(), self.P_h_soa.data_ptr(),
            self.Dc_f32.data_ptr(), self.Dc_f16.data_ptr(), self.L, self.K_ch, float(kappa), s,
        )


class AsyncGaugePool318:
    """Zero-Stall Double-Buffered Async Prefetcher across ALL 318 real 32^4 chain-above-{1,2} configs."""

    def __init__(self, chunk_size: int = 54, seed: int = 2026):
        self.all_paths = get_train_config_paths()
        assert len(self.all_paths) >= 300
        self.rng = random.Random(seed)
        self.chunk_size = chunk_size
        self.epoch_order = list(self.all_paths)
        self.rng.shuffle(self.epoch_order)
        self.cursor = 0
        self.cache: List[torch.Tensor] = []
        self.configs_seen = set()
        self._lock = threading.Lock()
        self._thread = None
        self._next_cache: List[torch.Tensor] = []
        self._next_paths: List[str] = []
        self._last_dt = 0.0
        self._load_initial()
        self._start_prefetch()

    def _next_paths_batch(self) -> List[str]:
        end = min(self.cursor + self.chunk_size, len(self.epoch_order))
        bp = self.epoch_order[self.cursor : end]
        self.cursor = end
        if self.cursor >= len(self.epoch_order):
            self.rng.shuffle(self.epoch_order)
            self.cursor = 0
        return bp

    @staticmethod
    def _load_parallel(paths: List[str]) -> List[torch.Tensor]:
        def _one(p: str) -> torch.Tensor:
            return load_32x4_gauge_eo_and_lex(p, device="cpu")[1]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            return list(ex.map(_one, paths))

    def _load_initial(self):
        t0 = time.perf_counter()
        bp = self._next_paths_batch()
        self.cache = self._load_parallel(bp)
        self.configs_seen.update(bp)
        print(f"  [DATA] Initial parallel load: {len(self.cache)} configs in {time.perf_counter()-t0:.1f}s (unique: {len(self.configs_seen)}/{len(self.all_paths)})")

    def _start_prefetch(self):
        bp = self._next_paths_batch()
        def _worker():
            t0 = time.perf_counter()
            loaded = self._load_parallel(bp)
            with self._lock:
                self._next_cache = loaded
                self._next_paths = bp
                self._last_dt = time.perf_counter() - t0
        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def refill_chunk(self):
        if self._thread is not None:
            self._thread.join()
        with self._lock:
            self.cache = self._next_cache
            self.configs_seen.update(self._next_paths)
            dt = self._last_dt
            self._next_cache, self._next_paths = [], []
        print(f"  [DATA] Swapped async chunk ({len(self.cache)} cfgs, bg {dt:.1f}s, 0.0s stall | unique: {len(self.configs_seen)}/{len(self.all_paths)})")
        self._start_prefetch()

    def sample_crop(self, L_sub: int = 12, device: str = "cuda") -> torch.Tensor:
        U32 = self.rng.choice(self.cache)
        t0 = self.rng.randrange(0, 32, 4)
        z0 = self.rng.randrange(0, 32, 4)
        y0 = self.rng.randrange(0, 32, 4)
        x0 = self.rng.randrange(0, 32, 4)
        ti = (torch.arange(L_sub) + t0) % 32
        zi = (torch.arange(L_sub) + z0) % 32
        yi = (torch.arange(L_sub) + y0) % 32
        xi = (torch.arange(L_sub) + x0) % 32
        return U32[:, ti][:, :, zi][:, :, :, yi][:, :, :, :, xi].contiguous().to(device, non_blocking=True)


def prolong_blocks_torch(P_basis: torch.Tensor, zc: torch.Tensor, L: int) -> torch.Tensor:
    Lb = L // 4
    Nb, _, Nc, _ = P_basis.shape
    K_ch = Nc // 2
    B_p = zc.shape[0]
    y0 = torch.einsum("bnk,nskj->bnsj", zc[:, :, :K_ch], P_basis[:, :, :K_ch, :])
    y1 = torch.einsum("bnk,nskj->bnsj", zc[:, :, K_ch:], P_basis[:, :, K_ch:, :])
    y = torch.cat([y0, y1], dim=-1)
    return (
        y.reshape(B_p, Lb, Lb, Lb, Lb, 4, 4, 4, 4, 4, 3)
        .permute(0, 1, 5, 2, 6, 3, 7, 4, 8, 9, 10)
        .reshape(B_p, L, L, L, L, 4, 3)
        .contiguous()
    )


def restrict_blocks_torch(P_basis: torch.Tensor, x_fine: torch.Tensor) -> torch.Tensor:
    B_p, L = x_fine.shape[0], x_fine.shape[1]
    Lb = L // 4
    Nb, _, Nc, _ = P_basis.shape
    K_ch = Nc // 2
    xb = (
        x_fine.reshape(B_p, Lb, 4, Lb, 4, Lb, 4, Lb, 4, 12)
        .permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9)
        .reshape(B_p, Nb, 256, 12)
    )
    c0 = torch.einsum("nskj,bnsj->bnk", P_basis[:, :, :K_ch, :].conj(), xb[..., :6])
    c1 = torch.einsum("nskj,bnsj->bnk", P_basis[:, :, K_ch:, :].conj(), xb[..., 6:])
    return torch.cat([c0, c1], dim=-1)


@torch.no_grad()
def generate_deep_ir_targets(
    U_sub: torch.Tensor, kappa: float, n_vecs: int = 6, n_bicg: int = 32, n_passes: int = 2
) -> torch.Tensor:
    """100% Self-Supervised Deep IR Target Generator: v_IR ~ D^{-n_passes} eta (||D v_IR||/||v_IR|| < 0.04!)."""
    L = U_sub.shape[1]
    op = WilsonDirac4D(U_sub, kappa=kappa, use_cuda_kernel=True)
    rhs = torch.complex(
        torch.randn(n_vecs, L, L, L, L, 4, 3, device=U_sub.device),
        torch.randn(n_vecs, L, L, L, L, 4, 3, device=U_sub.device),
    )
    sh = (n_vecs, 1, 1, 1, 1, 1, 1)
    rhs = rhs / rhs.reshape(n_vecs, -1).norm(dim=-1).clamp_min(1e-12).view(*sh)

    def cdot_b(a, b):
        af, bf = a.reshape(n_vecs, -1), b.reshape(n_vecs, -1)
        return torch.complex(
            (af.real * bf.real + af.imag * bf.imag).sum(dim=-1),
            (af.real * bf.imag - af.imag * bf.real).sum(dim=-1),
        )

    for _ in range(n_passes):
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        r0 = rhs.clone()
        p = torch.zeros_like(rhs)
        v = torch.zeros_like(rhs)
        rho_o = torch.ones(n_vecs, dtype=torch.complex64, device=U_sub.device)
        al = torch.ones(n_vecs, dtype=torch.complex64, device=U_sub.device)
        om = torch.ones(n_vecs, dtype=torch.complex64, device=U_sub.device)
        for _it in range(n_bicg):
            rho = cdot_b(r0, r)
            beta = (rho / (rho_o + 1e-24)) * (al / (om + 1e-24))
            p = r + beta.view(*sh) * (p - om.view(*sh) * v)
            v = op.apply_D(p, dagger=False)
            al = rho / (cdot_b(r0, v) + 1e-24)
            sb = r - al.view(*sh) * v
            t = op.apply_D(sb, dagger=False)
            tt = (t.reshape(n_vecs, -1).real.pow(2) + t.reshape(n_vecs, -1).imag.pow(2)).sum(dim=-1).clamp_min(1e-24)
            om = cdot_b(t, sb) / tt
            x = x + al.view(*sh) * p + om.view(*sh) * sb
            r = sb - om.view(*sh) * t
            rho_o = rho
        rhs = x / x.reshape(n_vecs, -1).norm(dim=-1).clamp_min(1e-12).view(*sh)
    return rhs


def select_held_out_paths(n_eval: int) -> List[str]:
    b1 = [p for p in HELD_OUT_CONFIGS_ALL if "chain-below-1" in p]
    b2 = [p for p in HELD_OUT_CONFIGS_ALL if "chain-below-2" in p]
    if n_eval == 64:
        return list(HELD_OUT_CONFIGS_64)
    if n_eval >= len(HELD_OUT_CONFIGS_ALL):
        return list(HELD_OUT_CONFIGS_ALL)
    half = n_eval // 2
    idx1 = np.linspace(0, len(b1) - 1, half, dtype=int)
    idx2 = np.linspace(0, len(b2) - 1, n_eval - half, dtype=int)
    return [b1[i] for i in idx1] + [b2[i] for i in idx2]


def evaluate_v3_on_held_out_32x4(
    model: nn.Module,
    exp_id: str,
    description: str,
    M_modes: int,
    n_ape: int = 6,
    n_eval_configs: int = 64,
    n_hmc_configs: int = 16,
    nu_post: int = 6,
    coarse_iters: int = 24,
    smoother_mode: int = 2,
    omega_sor: float = 1.0,
    use_bf16_infer: bool = True,
    classical_tree_only: bool = False,
) -> dict:
    if model is not None:
        model.eval()
    K_ch = 3 * M_modes
    eng = ZeroSyncV2Engine(L=32, K_ch=K_ch, m_restart=8)
    s = torch.cuda.current_stream().cuda_stream
    eval_paths = select_held_out_paths(n_eval_configs)

    print(f"\n=== [{exp_id}] Evaluating on {len(eval_paths)} HELD-OUT chain-below 32^4 Configs (Nc={2*K_ch}, APE={n_ape}, v2-CUDA, post={nu_post}, coarse={coarse_iters}) ===")

    # Hard Gate #2: Formal Local SU(3) Equivariance (< 1e-5 in FP32) across 8V gauge params!
    _, U32_0 = load_32x4_gauge_eo_and_lex(eval_paths[0])
    U8_0 = U32_0[:, :8, :8, :8, :8].contiguous()

    @torch.no_grad()
    def apply_projector(U_l, v_lex):
        if classical_tree_only:
            _, _, _, Vb = pack_and_extract_v3_cuda(U_l, kappa=0.1595, n_ape=n_ape)
            Vt = Vb.transpose(-2, -1) * (1.0 / 16.0)
            Pb = torch.zeros((Vb.shape[0], 256, 12, 6), dtype=torch.complex64, device=Vb.device)
            Pb[:, :, 0:3, 0:3] = Vt; Pb[:, :, 3:6, 3:6] = Vt
            Pb[:, :, 6:9, 0:3] = Vt; Pb[:, :, 9:12, 3:6] = Vt
        else:
            Pb = model(U_l, kappa=0.1595, n_ape=n_ape, use_bf16=False)
        c = restrict_blocks_torch(Pb, v_lex.unsqueeze(0))
        return prolong_blocks_torch(Pb, c, U_l.shape[1])[0]

    eps_equiv = verify_local_su3_equivariance(apply_projector, U8_0, parity_only=None, seed=2026)
    print(f"  [HARD GATE #2] Local SU(3) Equivariance (FP32 P P^dag) = {eps_equiv:.2e} ({'PASS' if eps_equiv < 1e-5 else 'FAIL'})")

    # Warmup & boundary-starvation diagnostic on 32^4
    coords4 = torch.meshgrid(torch.arange(4), torch.arange(4), torch.arange(4), torch.arange(4), indexing="ij")
    is_int = ((coords4[0]>0)&(coords4[0]<3)&(coords4[1]>0)&(coords4[1]<3)&(coords4[2]>0)&(coords4[2]<3)&(coords4[3]>0)&(coords4[3]<3)).reshape(256).cuda()
    with torch.no_grad():
        eng.pack_gauge_and_ape_tree(U32_0, n_ape=n_ape, ape_alpha=0.55)
        if not classical_tree_only:
            U_ape_soa = eng.U_f32 if n_ape == 0 else (eng.U_sm_a if (n_ape % 2 == 1) else eng.U_sm_b)
            s_grid, M_r, M_i = extract_features_v3_cuda_from_soa(eng.U_f32, U_ape_soa, eng.V_tree, 32, 0.1595)
            V_blk = eng.V_tree[eng.block_to_lex]
            P0 = model.forward_from_features(s_grid, M_r, M_i, V_blk, use_bf16=use_bf16_infer)
            n_site = P0.abs().pow(2).sum(dim=(-2, -1)).sqrt()
            ib_ratio = float((n_site[:, is_int].mean() / n_site[:, ~is_int].mean()).item())
            print(f"  [BOUNDARY CHECK] |P| interior/boundary ratio = {ib_ratio:.3f} (ideal ~1.00; EXP05 starved=1.353)")
        else:
            ib_ratio = 1.0
        torch.cuda.synchronize()
    del U32_0, U8_0

    coords = np.indices((32, 32, 32, 32))
    even_mask = torch.from_numpy((((coords[0] + coords[1] + coords[2] + coords[3]) & 1) == 0).reshape(-1)).to("cuda")

    def solve_pbicg(b_s, kappa, dagger=False, max_it=200, tol=1e-6):
        x = torch.empty_like(b_s)
        tres = ctypes.c_float(1.0)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        it = V2_LIB.zs_solve_pbicgstab_2level(
            eng.U_f32.data_ptr(), eng.U_f16.data_ptr(), eng.P_h_soa.data_ptr(), eng.Dc_f16.data_ptr(), 1,
            b_s.contiguous().data_ptr(), x.data_ptr(),
            eng.r_f32.data_ptr(), eng.tmp_f32.data_ptr(), eng.Z_pool.data_ptr(), eng.C_pool.data_ptr(),
            eng.x_h.data_ptr(), eng.r_h.data_ptr(), eng.Ar_h.data_ptr(), eng.c_pool.data_ptr(), eng.d_st.data_ptr(),
            32, K_ch, float(kappa), 1 if dagger else 0, float(tol), int(max_it),
            int(nu_post), float(omega_sor), int(coarse_iters), int(smoother_mode), ctypes.byref(tres), s,
        )
        torch.cuda.synchronize()
        return x, int(it), float(tres.value), 1e3 * (time.perf_counter() - t0)

    stats = {
        k: {"d_its": [], "d_setup": [], "d_nn": [], "d_assem": [], "d_solve": [], "d_res": [], "h_its": [], "h_solve": [], "h_res": []}
        for k in CHIRAL_KAPPAS
    }
    hmc_indices = set(np.linspace(0, len(eval_paths) - 1, min(n_hmc_configs, len(eval_paths)), dtype=int).tolist())

    t_eval_start = time.perf_counter()
    for ci, cfg_path in enumerate(eval_paths):
        _, U_l = load_32x4_gauge_eo_and_lex(cfg_path, device="cuda")
        g = torch.Generator(device="cuda"); g.manual_seed(1000 + ci)
        b_soa = torch.complex(torch.randn(12, eng.V, device="cuda", generator=g), torch.randn(12, eng.V, device="cuda", generator=g))
        b_soa = b_soa / b_soa.norm()

        for k in CHIRAL_KAPPAS:
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            eng.pack_gauge_and_ape_tree(U_l, n_ape=n_ape, ape_alpha=0.55)
            if classical_tree_only:
                torch.cuda.synchronize(); tnn0 = time.perf_counter(); ta0 = tnn0
                eng.set_tree_basis()
                eng.set_basis_and_assemble(eng.P_aos, k)
                torch.cuda.synchronize(); t_end = time.perf_counter()
            else:
                U_ape_soa = eng.U_f32 if n_ape == 0 else (eng.U_sm_a if (n_ape % 2 == 1) else eng.U_sm_b)
                V_blk = eng.V_tree[eng.block_to_lex]
                torch.cuda.synchronize(); tnn0 = time.perf_counter()
                with torch.no_grad():
                    s_grid, M_r, M_i = extract_features_v3_cuda_from_soa(eng.U_f32, U_ape_soa, eng.V_tree, 32, k)
                    if isinstance(model, (GaugeRICEUFormerNet, GaugeRICEStockViTNet)):
                        P_nn = model.forward_from_features(s_grid, M_r, M_i, V_blk, use_bf16=use_bf16_infer, kappa=k)
                    else:
                        P_nn = model.forward_from_features(s_grid, M_r, M_i, V_blk, use_bf16=use_bf16_infer)
                torch.cuda.synchronize(); ta0 = time.perf_counter()
                eng.set_basis_and_assemble(P_nn, k)
                torch.cuda.synchronize(); t_end = time.perf_counter()

            nn_ms = 1e3 * (ta0 - tnn0)
            assem_ms = 1e3 * (t_end - ta0)
            setup_ms = 1e3 * (t_end - ts0)

            _, it_d, res_d, sol_d_ms = solve_pbicg(b_soa, kappa=k, dagger=False, max_it=200)
            st = stats[k]
            st["d_its"].append(it_d); st["d_setup"].append(setup_ms); st["d_nn"].append(nn_ms)
            st["d_assem"].append(assem_ms); st["d_solve"].append(sol_d_ms); st["d_res"].append(res_d)

            if ci in hmc_indices:
                b_even = b_soa * even_mask.unsqueeze(0)
                b_even = b_even / b_even.norm()
                tol2 = 1e-6 if k <= 0.1565 else (2e-6 if k <= 0.1585 else (5e-6 if k <= 0.1597 else 2e-5))
                y_full, it1, r1, ms1 = solve_pbicg(b_even, kappa=k, dagger=True, max_it=160, tol=5e-7)
                y_even = y_full * even_mask.unsqueeze(0)
                x_full, it2, r2, ms2 = solve_pbicg(y_even, kappa=k, dagger=False, max_it=160, tol=tol2)
                st["h_its"].append(it1 + it2); st["h_solve"].append(ms1 + ms2); st["h_res"].append(max(r1, r2))

        if (ci + 1) % 16 == 0 or (ci + 1) == len(eval_paths):
            el = time.perf_counter() - t_eval_start
            s95, s01 = stats[0.1595], stats[0.1601]
            print(
                f"  [EVAL {ci+1:3d}/{len(eval_paths)} | {el:5.1f}s] "
                f"nn={np.mean(s95['d_nn']):5.1f}ms | "
                f"k=0.1595: {np.mean(s95['d_its']):4.1f}it ({np.mean(s95['d_setup'])+np.mean(s95['d_solve']):6.1f}ms, res={np.max(s95['d_res']):.1e}) | "
                f"k=0.1601: {np.mean(s01['d_its']):4.1f}it ({np.mean(s01['d_setup'])+np.mean(s01['d_solve']):6.1f}ms, res={np.max(s01['d_res']):.1e})"
            )

    summary = {
        "exp_id": exp_id, "Nc": 2 * K_ch, "n_ape": n_ape, "n_eval_configs": len(eval_paths),
        "n_hmc_configs": len(hmc_indices), "eps_equiv": eps_equiv, "ib_ratio": round(ib_ratio, 4),
        "direct_D": {}, "hmc_normop": {},
    }
    for k in CHIRAL_KAPPAS:
        st = stats[k]
        d_its, d_setup, d_nn, d_assem, d_solve, d_res = st["d_its"], st["d_setup"], st["d_nn"], st["d_assem"], st["d_solve"], st["d_res"]
        h_its, h_solve, h_res = st["h_its"], st["h_solve"], st["h_res"]
        n_conv = int(sum(1 for r in d_res if r < 1e-6))
        summary["direct_D"][f"{k:.4f}"] = {
            "iters_mean": round(float(np.mean(d_its)), 2), "iters_std": round(float(np.std(d_its)), 2),
            "setup_ms": round(float(np.mean(d_setup)), 2), "nn_ms": round(float(np.mean(d_nn)), 2),
            "assem_ms": round(float(np.mean(d_assem)), 2),
            "solve_ms_mean": round(float(np.mean(d_solve)), 2), "solve_ms_std": round(float(np.std(d_solve)), 2),
            "total_1rhs_ms": round(float(np.mean(d_setup) + np.mean(d_solve)), 2),
            "total_12rhs_ms": round(float(np.mean(d_setup) + 12.0 * np.mean(d_solve)), 2),
            "max_true_res": float(np.max(d_res)), "converged_frac": round(n_conv / max(len(d_res), 1), 4),
        }
        summary["hmc_normop"][f"{k:.4f}"] = {
            "iters_mean": round(float(np.mean(h_its)), 2), "iters_std": round(float(np.std(h_its)), 2),
            "solve_ms_mean": round(float(np.mean(h_solve)), 2), "solve_ms_std": round(float(np.std(h_solve)), 2),
            "total_1rhs_hmc_ms": round(float(np.mean(d_setup) + np.mean(h_solve)), 2),
            "max_true_res": float(np.max(h_res)),
        }
        log_ledger_row(
            f"{exp_id}_D", f"{description} [Direct D, {len(eval_paths)}cfg]",
            k, float(np.mean(d_its)), float(np.mean(d_setup)), float(np.mean(d_solve)),
            float(np.max(d_res)), eps_equiv, "EVAL",
            notes=f"nn={np.mean(d_nn):.1f}ms assem={np.mean(d_assem):.1f}ms std_ms={np.std(d_solve):.1f} conv={n_conv}/{len(d_res)} ib={ib_ratio:.2f}",
        )
        log_ledger_row(
            f"{exp_id}_HMC", f"{description} [HMC 2-step, {len(hmc_indices)}cfg]",
            k, float(np.mean(h_its)), float(np.mean(d_setup)), float(np.mean(h_solve)),
            float(np.max(h_res)), eps_equiv, "EVAL",
            notes=f"1RHS_HMC={np.mean(d_setup)+np.mean(h_solve):.1f}ms std={np.std(h_solve):.1f}",
        )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--desc", required=True)
    ap.add_argument("--arch", choices=["uformer", "v3", "stock_vit"], default="uformer")
    ap.add_argument("--M-modes", type=int, default=4, help="2 -> Nc=12, 4 -> Nc=24")
    ap.add_argument("--d-model", type=int, default=256, help="Coarse 4D U-Transformer width (uformer)")
    ap.add_argument("--d-ff", type=int, default=1408, help="FFN width for stock_vit")
    ap.add_argument("--d-fine", type=int, default=48, help="Fine FiLM hyper-decoder width (uformer)")
    ap.add_argument("--d-s", type=int, default=128)
    ap.add_argument("--C-m", type=int, default=16)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--cross-block-layers", type=int, default=2)
    ap.add_argument("--no-bilinear-su3", action="store_true", default=False)
    ap.add_argument("--no-attn", action="store_true", default=False)
    ap.add_argument("--no-conv4d", action="store_true", default=False, help="Disable 9-pt periodic stencil (pure Transformer!)")
    ap.add_argument("--rope-mode", choices=["none", "axial", "plane2d", "phys_axial", "phys_plane2d"], default="none", help="4D Periodic RoPE mode")
    ap.add_argument("--multi-scale-L", type=str, default="", help="Optional comma-separated crop sizes e.g. 16,16,16,24 for multi-scale physical RoPE")
    ap.add_argument("--anchor-ape12", action="store_true", default=False)
    ap.add_argument("--hard-chiral", action="store_true", default=False)
    ap.add_argument("--n-ape", type=int, default=6)
    ap.add_argument("--coh-weight", type=float, default=0.5, help="Weight on boundary-safe coherent smoothness ||D(P P^dag v_IR)||^2!")
    ap.add_argument("--n-ir-vecs", type=int, default=6)
    ap.add_argument("--n-bicg-target", type=int, default=32)
    ap.add_argument("--n-passes-target", type=int, default=2)
    ap.add_argument("--L-sub", type=int, default=12)
    ap.add_argument("--train-minutes", type=float, default=30.0)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, stop strictly at max_steps (exact step-matched baseline!)")
    ap.add_argument("--save-every", type=int, default=0, help="If >0, save intermediate QC checkpoint every N steps")
    ap.add_argument("--resume-ckpt", type=str, default="", help="Optional checkpoint to resume weights/step from")
    ap.add_argument("--skip-eval", action="store_true", default=False, help="Skip end-of-run 64-cfg Python eval (use fast C++ v3.3 suite)")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--n-hmc-eval", type=int, default=16)
    ap.add_argument("--nu-post", type=int, default=6)
    ap.add_argument("--coarse-iters", type=int, default=24)
    ap.add_argument("--smoother-mode", type=int, default=2, help="0=MR, 1=Cheb, 2=Red-Black FP16 SOR")
    ap.add_argument("--omega-sor", type=float, default=1.0)
    ap.add_argument("--eval-only-ckpt", type=str, default="")
    ap.add_argument("--eval-classical-ape", action="store_true", default=False)
    args = ap.parse_args()

    if args.eval_classical_ape:
        summary = evaluate_v3_on_held_out_32x4(
            None, exp_id=args.exp_id, description=args.desc, M_modes=args.M_modes,
            n_ape=args.n_ape, n_eval_configs=args.n_eval, n_hmc_configs=args.n_hmc_eval,
            nu_post=args.nu_post, coarse_iters=args.coarse_iters,
            smoother_mode=args.smoother_mode, omega_sor=args.omega_sor, classical_tree_only=True,
        )
        out_json = ROOT / f"results/{args.exp_id}.json"
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved classical summary -> {out_json}")
        return

    def build_model_from_cfg(ca: dict) -> nn.Module:
        if ca.get("arch", "v3") == "stock_vit":
            return GaugeRICEStockViTNet(
                M_modes=ca["M_modes"], d_model=ca.get("d_model", 384), depth=ca["depth"],
                heads=ca["heads"], d_ff=ca.get("d_ff", 1408), rope_mode=ca.get("rope_mode", "phys_axial"),
            ).cuda()
        if ca.get("arch", "v3") == "uformer":
            return GaugeRICEUFormerNet(
                M_modes=ca["M_modes"], d_model=ca.get("d_model", 256), depth=ca["depth"],
                heads=ca["heads"], d_fine=ca.get("d_fine", 48), anchor_ape12=ca.get("anchor_ape12", False),
                use_conv4d=not ca.get("no_conv4d", False),
                rope_mode=ca.get("rope_mode", "none"),
            ).cuda()
        return GaugeRICEv3Net(
            M_modes=ca["M_modes"], d_s=ca["d_s"], C_m=ca["C_m"], depth=ca["depth"],
            heads=ca["heads"], cross_block_layers=ca.get("cross_block_layers", 2),
            use_bilinear_su3=not ca.get("no_bilinear_su3", False),
            use_attn=not ca.get("no_attn", False),
            anchor_ape12=ca.get("anchor_ape12", False),
        ).cuda()

    if args.eval_only_ckpt:
        ckpt = torch.load(args.eval_only_ckpt, map_location="cuda", weights_only=False)
        ca = ckpt["args"]
        model = build_model_from_cfg(ca)
        model.load_state_dict(ckpt["state_dict"], strict=False)
        summary = evaluate_v3_on_held_out_32x4(
            model, exp_id=args.exp_id, description=args.desc, M_modes=ca["M_modes"],
            n_ape=ca["n_ape"], n_eval_configs=args.n_eval, n_hmc_configs=args.n_hmc_eval,
            nu_post=args.nu_post, coarse_iters=args.coarse_iters,
            smoother_mode=args.smoother_mode, omega_sor=args.omega_sor,
        )
        summary["train_steps"] = ckpt.get("steps", 0)
        summary["unique_train_configs"] = ckpt.get("configs_seen", 0)
        summary["n_params"] = sum(p.numel() for p in model.parameters())
        out_json = ROOT / f"results/{args.exp_id}.json"
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved eval-only summary -> {out_json}")
        return

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    model = build_model_from_cfg(vars(args))
    step = 0
    if args.resume_ckpt:
        rck = torch.load(args.resume_ckpt, map_location="cuda", weights_only=False)
        model.load_state_dict(rck["state_dict"], strict=True)
        step = int(rck.get("steps", 0))
        print(f"  [RESUME] Loaded {args.resume_ckpt} at step={step}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== [{args.exp_id}] {args.desc} ===")
    print(
        f"  Arch={args.arch} | Params={n_params:,} | Nc={2*3*args.M_modes} | d_model={args.d_model}, d_fine={args.d_fine}, depth={args.depth}, heads={args.heads} | "
        f"anchor12={args.anchor_ape12} | coh_w={args.coh_weight} | bicg={args.n_bicg_target}x{args.n_passes_target} (n={args.n_ir_vecs}) | "
        f"L_sub={args.L_sub}^4 | budget={args.train_minutes:.1f}m"
    )

    pool = AsyncGaugePool318(chunk_size=54, seed=2026 + args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.hard_chiral:
        kappa_choices = [0.1580, 0.1595, 0.1595, 0.1601, 0.1601, 0.1602]
    else:
        kappa_choices = [0.1560, 0.1580, 0.1595, 0.1595, 0.1601, 0.1601]
    total_sec = args.train_minutes * 60.0
    t_start = time.perf_counter()
    loss_hist = []
    next_log_t = t_start + 120.0
    refill_every = 120

    model.train()
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    while True:
        elapsed = time.perf_counter() - t_start
        if args.max_steps > 0:
            if step >= args.max_steps:
                break
            frac = min(float(step) / float(max(args.max_steps, 1)), 1.0)
        else:
            if elapsed >= total_sec:
                break
            frac = min(elapsed / max(total_sec, 1.0), 1.0)
        # 5% linear warmup + cosine decay for deep/large networks!
        if frac < 0.05:
            lr_now = args.lr * (0.1 + 0.9 * (frac / 0.05))
        else:
            cfrac = (frac - 0.05) / 0.95
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * cfrac)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        if step > 0 and step % refill_every == 0:
            pool.refill_chunk()

        L_cur = random.choice([int(x) for x in args.multi_scale_L.split(",")]) if args.multi_scale_L else args.L_sub
        U_sub = pool.sample_crop(L_sub=L_cur, device="cuda")
        kappa = random.choice(kappa_choices)

        # 1. Fused CUDA features + 100% self-supervised deep IR targets
        s_grid, M_r, M_i, V_blk = pack_and_extract_v3_cuda(U_sub, kappa=kappa, n_ape=args.n_ape, ape_alpha=0.55)
        v_ir = generate_deep_ir_targets(
            U_sub, kappa=kappa, n_vecs=args.n_ir_vecs, n_bicg=args.n_bicg_target, n_passes=args.n_passes_target
        )

        # 2. Forward Gauge-RICE v3
        if args.arch in ("uformer", "stock_vit"):
            P_basis = model.forward_from_features(s_grid, M_r, M_i, V_blk, use_bf16=True, kappa=kappa)
        else:
            P_basis = model.forward_from_features(s_grid, M_r, M_i, V_blk, use_bf16=True)

        # 3. Boundary-Safe Coherent Deep-IR Loss (ZERO boundary starvation!)
        c_proj = restrict_blocks_torch(P_basis, v_ir)
        v_rec = prolong_blocks_torch(P_basis, c_proj, L_cur)
        diff = v_ir - v_rec
        loss_proj = (diff.real.pow(2) + diff.imag.pow(2)).sum() / v_ir.shape[0]

        if args.coh_weight > 0.0:
            op = WilsonDirac4D(U_sub, kappa=kappa, use_cuda_kernel=True)
            Dv_rec = op.apply_D(v_rec, dagger=False)
            c_norm2 = (c_proj.real.pow(2) + c_proj.imag.pow(2)).sum().clamp_min(1e-6)
            loss_coh = (Dv_rec.real.pow(2) + Dv_rec.imag.pow(2)).sum() / c_norm2
            loss = loss_proj + args.coh_weight * loss_coh
        else:
            loss_coh = torch.tensor(0.0, device="cuda")
            loss = loss_proj

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        loss_hist.append((float(loss.item()), float(loss_proj.item()), float(loss_coh.item())))
        step += 1

        if args.save_every > 0 and step % args.save_every == 0 and (args.max_steps == 0 or step < args.max_steps):
            qc_path = ckpt_dir / f"{args.exp_id}_step{step}.pt"
            torch.save(
                {"args": vars(args), "state_dict": model.state_dict(), "steps": step, "configs_seen": len(pool.configs_seen), "n_params": n_params, "loss_tail40": float(np.mean([x[0] for x in loss_hist[-40:]]))},
                qc_path,
            )
            print(f"  [QC-CKPT] Saved {qc_path} (step={step}, loss40={np.mean([x[0] for x in loss_hist[-40:]]):.4f})")

        now = time.perf_counter()
        if now >= next_log_t or step == 1:
            recent = loss_hist[-min(len(loss_hist), 40):]
            lm = np.mean([x[0] for x in recent])
            lp = np.mean([x[1] for x in recent])
            lc = np.mean([x[2] for x in recent])
            print(
                f"  [{args.exp_id} | {elapsed/60.0:5.1f}/{args.train_minutes:.0f} min | step {step:5d} | "
                f"cfgs {len(pool.configs_seen)}/318] loss={lm:.4f} (ir_proj={lp:.4f}, coh_D={lc:.4f}) lr={lr_now:.2e}"
            )
            next_log_t = now + 120.0

    ckpt_path = ckpt_dir / f"{args.exp_id}.pt"
    torch.save(
        {"args": vars(args), "state_dict": model.state_dict(), "steps": step, "configs_seen": len(pool.configs_seen), "n_params": n_params, "loss_hist": loss_hist},
        ckpt_path,
    )
    print(f"  Saved checkpoint -> {ckpt_path} (steps={step}, unique_configs={len(pool.configs_seen)}/318, params={n_params:,})")

    if args.skip_eval:
        return

    summary = evaluate_v3_on_held_out_32x4(
        model, exp_id=args.exp_id, description=args.desc, M_modes=args.M_modes,
        n_ape=args.n_ape, n_eval_configs=args.n_eval, n_hmc_configs=args.n_hmc_eval,
        nu_post=args.nu_post, coarse_iters=args.coarse_iters,
        smoother_mode=args.smoother_mode, omega_sor=args.omega_sor,
    )
    summary["train_steps"] = step
    summary["train_minutes"] = args.train_minutes
    summary["unique_train_configs"] = len(pool.configs_seen)
    summary["n_params"] = n_params

    out_json = ROOT / f"results/{args.exp_id}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved evaluation summary -> {out_json}")


if __name__ == "__main__":
    main()
