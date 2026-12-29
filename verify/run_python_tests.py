#!/usr/bin/env python3
"""
Reproducible Python verification tests for SparkFusion-Labs/gauge-rice:
  [T1] Exact FP64 & FP32 local SU(3) gauge equivariance (EXP19B, EXP22 Stock ViT, Vanilla ViT)
  [T2] Spanning-tree holonomy path-dependence overlap (raw links vs. Polar-APE6)
  [T3] Fair apples-to-apples pure-PyTorch ablation (EXP19B vs. EXP22 Stock ViT)
       with GAUGE_RICE_DISABLE_FAST_CUDA=1 (no libuformer_fast_cuda.so asymmetry!)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "python" / "src"))

from eval_harness import gauge_transform_lex, load_32x4_gauge_eo_and_lex, random_su3_field  # noqa: E402
from gauge_rice_uformer import GaugeRICEStockViTNet, GaugeRICEUFormerNet  # noqa: E402
from train_gauge_rice_v3 import V2_LIB, ZeroSyncV2Engine, select_held_out_paths  # noqa: E402
from gauge_rice_v3 import extract_features_v3_cuda_from_soa  # noqa: E402


def load_ckpt_models(ckpt_dir: Path, device: str = "cuda"):
    ck19 = torch.load(ckpt_dir / "EXP19B_CONTENDER16_ROPE.pt", map_location=device, weights_only=False)
    a19 = ck19["args"]
    m19 = GaugeRICEUFormerNet(
        M_modes=a19.get("M_modes", 2),
        d_model=a19.get("d_model", 384),
        depth=a19.get("depth", 8),
        heads=a19.get("heads", 8),
        d_fine=a19.get("d_fine", 64),
        anchor_ape12=a19.get("anchor_ape12", False),
        use_conv4d=a19.get("use_conv4d", True),
        rope_mode=a19.get("rope_mode", "phys_axial"),
    ).to(device).eval()
    m19.load_state_dict(ck19["state_dict"], strict=True)

    ck22 = torch.load(ckpt_dir / "EXP22_STOCK_VIT.pt", map_location=device, weights_only=False)
    a22 = ck22["args"]
    m22 = GaugeRICEStockViTNet(
        M_modes=a22.get("M_modes", 2),
        d_model=a22.get("d_model", 384),
        depth=a22.get("depth", 8),
        heads=a22.get("heads", 8),
        d_ff=a22.get("d_ff", 1408),
        rope_mode=a22.get("rope_mode", "phys_axial"),
    ).to(device).eval()
    m22.load_state_dict(ck22["state_dict"], strict=True)
    return m19, m22


def polar_su3_ns10(M: torch.Tensor) -> torch.Tensor:
    X = M
    for it in range(10):
        XhX = X.conj().transpose(-2, -1) @ X
        if it == 0:
            tr = XhX[..., 0, 0].real + XhX[..., 1, 1].real + XhX[..., 2, 2].real
            X = X / torch.sqrt((tr / 3.0).clamp_min(1e-12)).unsqueeze(-1).unsqueeze(-1)
            XhX = X.conj().transpose(-2, -1) @ X
        X = 0.5 * X @ (3.0 * torch.eye(3, dtype=X.dtype, device=X.device).expand_as(XhX) - XhX)
    return X * (torch.linalg.det(X) ** (-1.0 / 3.0)).unsqueeze(-1).unsqueeze(-1)


def ape_polar(U: torch.Tensor, n_ape: int = 6, alpha: float = 0.55) -> torch.Tensor:
    axis_map = [3, 2, 1, 0]
    curr = U.clone()
    for _ in range(n_ape):
        nxt = []
        for mu in range(4):
            am = axis_map[mu]
            st = torch.zeros_like(curr[mu])
            for nu in range(4):
                if nu == mu:
                    continue
                an = axis_map[nu]
                st = st + curr[nu] @ torch.roll(curr[mu], -1, dims=an) @ torch.roll(curr[nu], -1, dims=am).conj().transpose(-2, -1)
                unm = torch.roll(curr[nu], 1, dims=an)
                st = st + unm.conj().transpose(-2, -1) @ torch.roll(curr[mu], 1, dims=an) @ torch.roll(unm, -1, dims=am)
            nxt.append(polar_su3_ns10((1.0 - alpha) * curr[mu] + (alpha / 6.0) * st))
        curr = torch.stack(nxt, dim=0)
    return curr


def avg_plaquette(U: torch.Tensor) -> float:
    axis_map = [3, 2, 1, 0]
    acc = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = (
                U[mu]
                @ torch.roll(U[nu], -1, dims=axis_map[mu])
                @ torch.roll(U[mu], -1, dims=axis_map[nu]).conj().transpose(-2, -1)
                @ U[nu].conj().transpose(-2, -1)
            )
            acc += float(((P[..., 0, 0] + P[..., 1, 1] + P[..., 2, 2]).real / 3.0).mean().item())
    return acc / 6.0


def run_holonomy_t2(conf_32: str, out_path: Path) -> None:
    print(f"=== [T2] Spanning-Tree Holonomy Overlap on {conf_32} ===")
    _, U_l = load_32x4_gauge_eo_and_lex(conf_32, device="cuda")
    U_l = U_l.to(torch.complex128)
    L = U_l.shape[1]
    Lb = L // 4
    Nb = Lb ** 4

    def compute_overlap(U_src: torch.Tensor):
        Ub = U_src.view(4, Lb, 4, Lb, 4, Lb, 4, Lb, 4, 3, 3).permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9, 10).reshape(4, Nb, 4, 4, 4, 4, 3, 3)
        I3 = torch.eye(3, dtype=U_src.dtype, device=U_src.device).expand(Nb, 3, 3)
        # Forward lexicographic tree (t -> z -> y -> x outward, walking x -> y -> z -> t back)
        V1 = torch.zeros((Nb, 4, 4, 4, 4, 3, 3), dtype=U_src.dtype, device=U_src.device)
        V1[:, 0, 0, 0, 0] = I3
        for t in range(1, 4):
            V1[:, t, 0, 0, 0] = Ub[3, :, t - 1, 0, 0, 0].conj().transpose(-2, -1) @ V1[:, t - 1, 0, 0, 0]
        for z in range(1, 4):
            V1[:, :, z, 0, 0] = Ub[2, :, :, z - 1, 0, 0].conj().transpose(-2, -1) @ V1[:, :, z - 1, 0, 0]
        for y in range(1, 4):
            V1[:, :, :, y, 0] = Ub[1, :, :, :, y - 1, 0].conj().transpose(-2, -1) @ V1[:, :, :, y - 1, 0]
        for x in range(1, 4):
            V1[:, :, :, :, x] = Ub[0, :, :, :, :, x - 1].conj().transpose(-2, -1) @ V1[:, :, :, :, x - 1]

        # Reversed-order tree (x -> y -> z -> t outward, walking t -> z -> y -> x back)
        V2 = torch.zeros((Nb, 4, 4, 4, 4, 3, 3), dtype=U_src.dtype, device=U_src.device)
        V2[:, 0, 0, 0, 0] = I3
        for x in range(1, 4):
            V2[:, 0, 0, 0, x] = Ub[0, :, 0, 0, 0, x - 1].conj().transpose(-2, -1) @ V2[:, 0, 0, 0, x - 1]
        for y in range(1, 4):
            V2[:, 0, 0, y, :] = Ub[1, :, 0, 0, y - 1, :].conj().transpose(-2, -1) @ V2[:, 0, 0, y - 1, :]
        for z in range(1, 4):
            V2[:, 0, z, :, :] = Ub[2, :, 0, z - 1, :, :].conj().transpose(-2, -1) @ V2[:, 0, z - 1, :, :]
        for t in range(1, 4):
            V2[:, t, :, :, :] = Ub[3, :, t - 1, :, :, :].conj().transpose(-2, -1) @ V2[:, t - 1, :, :, :]

        M = V1 @ V2.conj().transpose(-2, -1)
        ov = ((M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]).real / 3.0)  # (Nb, 4, 4, 4, 4)
        coords = torch.meshgrid(torch.arange(4, device=ov.device), torch.arange(4, device=ov.device),
                                torch.arange(4, device=ov.device), torch.arange(4, device=ov.device), indexing="ij")
        l1 = coords[0] + coords[1] + coords[2] + coords[3]
        return {
            "avg_plaq": avg_plaquette(U_src),
            "mean_block_ov": float(ov.mean().item()),
            "near_l1_le_4_ov": float(ov[:, l1 <= 4].mean().item()),
            "far_corner_3333_ov": float(ov[:, 3, 3, 3, 3].mean().item()),
        }

    raw_stats = compute_overlap(U_l)
    ape_stats = compute_overlap(ape_polar(U_l, n_ape=6, alpha=0.55))
    res = {"exp_id": "EXP22D_HOLONOMY_OVERLAP", "config": conf_32, "raw_links": raw_stats, "polar_ape6": ape_stats}
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print("  Raw links :", raw_stats)
    print("  Polar-APE6:", ape_stats)
    print(f"  Saved {out_path}")


def run_ablation_t3(ckpt_dir: Path, out_path: Path, n_configs: int = 16) -> None:
    os.environ["GAUGE_RICE_DISABLE_FAST_CUDA"] = "1"
    print(f"=== [T3] Fair Pure-PyTorch Ablation (GAUGE_RICE_DISABLE_FAST_CUDA=1, {n_configs} held-out 32^4 cfgs) ===")
    m19, m22 = load_ckpt_models(ckpt_dir, device="cuda")
    eval_paths = select_held_out_paths(n_configs)
    eng = ZeroSyncV2Engine(L=32, K_ch=6, m_restart=8)
    stream = torch.cuda.current_stream().cuda_stream
    kappas = [0.1595, 0.1601, 0.1602]

    # Warmup both models in pure PyTorch (use_fast_cuda=False!)
    _, U0 = load_32x4_gauge_eo_and_lex(eval_paths[0], device="cuda")
    eng.pack_gauge_and_ape_tree(U0, n_ape=6, ape_alpha=0.55)
    with torch.no_grad():
        sg0, mr0, mi0 = extract_features_v3_cuda_from_soa(eng.U_f32, eng.U_sm_b, eng.V_tree, 32, 0.1595)
        V0 = eng.V_tree[eng.block_to_lex]
        for m in (m19, m22):
            _ = m.forward_from_features(sg0, mr0, mi0, V0, use_bf16=True, kappa=0.1595)
    torch.cuda.synchronize()

    def solve_one(b_s: torch.Tensor, kappa: float, max_it: int = 200):
        x = torch.empty_like(b_s)
        tres = ctypes.c_float(1.0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        it = V2_LIB.zs_solve_pbicgstab_2level(
            eng.U_f32.data_ptr(), eng.U_f16.data_ptr(), eng.P_h_soa.data_ptr(), eng.Dc_f16.data_ptr(), 1,
            b_s.contiguous().data_ptr(), x.data_ptr(),
            eng.r_f32.data_ptr(), eng.tmp_f32.data_ptr(), eng.Z_pool.data_ptr(), eng.C_pool.data_ptr(),
            eng.x_h.data_ptr(), eng.r_h.data_ptr(), eng.Ar_h.data_ptr(), eng.c_pool.data_ptr(), eng.d_st.data_ptr(),
            32, 6, float(kappa), 0, float(1e-6), int(max_it),
            6, float(1.0), 24, 2, ctypes.byref(tres), stream,
        )
        torch.cuda.synchronize()
        return int(it), float(tres.value), 1e3 * (time.perf_counter() - t0)

    results = {
        "exp_id": "EXP22_FAIR_PYTORCH_ABLATION",
        "fast_cuda_disabled": True,
        "env_GAUGE_RICE_DISABLE_FAST_CUDA": os.environ["GAUGE_RICE_DISABLE_FAST_CUDA"],
        "n_configs": n_configs,
        "params": {
            "EXP19B_UFORMER": sum(p.numel() for p in m19.parameters()),
            "EXP22_STOCK_VIT": sum(p.numel() for p in m22.parameters()),
        },
        "L32_pure_pytorch": {},
        "L32_uformer_fast_cuda_ref": {},
        "L48_pure_pytorch_fwd_ms": {},
    }

    for name, model in [("EXP19B_UFORMER", m19), ("EXP22_STOCK_VIT", m22)]:
        results["L32_pure_pytorch"][name] = {}
        for k in kappas:
            nn_ms, setup_ms, sol_ms, its, ress = [], [], [], [], []
            for ci, cfg_path in enumerate(eval_paths):
                _, U_l = load_32x4_gauge_eo_and_lex(cfg_path, device="cuda")
                g = torch.Generator(device="cuda")
                g.manual_seed(1000 + ci)
                b_soa = torch.complex(torch.randn(12, eng.V, device="cuda", generator=g), torch.randn(12, eng.V, device="cuda", generator=g))
                b_soa = b_soa / b_soa.norm()

                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                eng.pack_gauge_and_ape_tree(U_l, n_ape=6, ape_alpha=0.55)
                V_blk = eng.V_tree[eng.block_to_lex]
                torch.cuda.synchronize()
                tnn0 = time.perf_counter()
                with torch.no_grad():
                    s_grid, M_r, M_i = extract_features_v3_cuda_from_soa(eng.U_f32, eng.U_sm_b, eng.V_tree, 32, k)
                    P_nn = model.forward_from_features(s_grid, M_r, M_i, V_blk, use_bf16=True, kappa=k)
                torch.cuda.synchronize()
                ta0 = time.perf_counter()
                eng.set_basis_and_assemble(P_nn, k)
                torch.cuda.synchronize()
                t_end = time.perf_counter()

                it, r, sm = solve_one(b_soa, k, max_it=200)
                nn_ms.append(1e3 * (ta0 - tnn0))
                setup_ms.append(1e3 * (t_end - ts0))
                sol_ms.append(sm)
                its.append(it)
                ress.append(r)

            n_pass = sum(1 for r in ress if r < 1e-6)
            rec = {
                "iters_mean": float(np.mean(its)),
                "iters_std": float(np.std(its)),
                "nn_ms_mean": float(np.mean(nn_ms)),
                "setup_ms_mean": float(np.mean(setup_ms)),
                "solve_ms_mean": float(np.mean(sol_ms)),
                "max_res": float(np.max(ress)),
                "n_pass": n_pass,
                "n_total": n_configs,
            }
            results["L32_pure_pytorch"][name][f"{k:.4f}"] = rec
            print(f"  [PURE-PT] {name:16s} k={k:.4f} | nn={rec['nn_ms_mean']:6.1f}ms | setup={rec['setup_ms_mean']:6.1f}ms | it={rec['iters_mean']:5.2f} | pass={n_pass}/{n_configs} | max_r={rec['max_res']:.2e}")

    # Also measure pure-PyTorch forward pass on 48^4 (Lb=12, Nb=20736) using synthetic block features (pure NN fwd timing)
    print("  Measuring pure-PyTorch 48^4 (Nb=20,736) NN forward pass (backbone + decoder)...")
    Lb48 = 12
    Nb48 = Lb48 ** 4
    s48 = torch.randn((48, 48, 48, 48, 28), dtype=torch.float32, device="cuda") * 0.1
    mr48 = torch.randn((Nb48, 256, 14, 9), dtype=torch.float32, device="cuda") * 0.1
    mi48 = torch.randn((Nb48, 256, 14, 9), dtype=torch.float32, device="cuda") * 0.1
    v48 = torch.eye(3, dtype=torch.complex64, device="cuda").view(1, 1, 1, 1, 1, 3, 3).expand(Nb48, 4, 4, 4, 4, 3, 3).contiguous()
    for name, model in [("EXP19B_UFORMER", m19), ("EXP22_STOCK_VIT", m22)]:
        with torch.no_grad():
            _ = model.forward_from_features(s48, mr48, mi48, v48, use_bf16=True, kappa=0.1602)
            torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = model.forward_from_features(s48, mr48, mi48, v48, use_bf16=True, kappa=0.1602)
                torch.cuda.synchronize()
                ts.append(1e3 * (time.perf_counter() - t0))
        results["L48_pure_pytorch_fwd_ms"][name] = float(np.median(ts))
        print(f"  [PURE-PT 48^4] {name:16s} median_nn_fwd = {np.median(ts):.1f} ms")
    del s48, mr48, mi48, v48
    torch.cuda.empty_cache()

    # Record C++ fast-CUDA reference timing for EXP19B (transparency!)
    os.environ["GAUGE_RICE_DISABLE_FAST_CUDA"] = "0"
    with torch.no_grad():
        _ = m19.forward_from_features(sg0, mr0, mi0, V0, use_bf16=True, kappa=0.1602)
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = m19.forward_from_features(sg0, mr0, mi0, V0, use_bf16=True, kappa=0.1602)
            torch.cuda.synchronize()
            ts.append(1e3 * (time.perf_counter() - t0))
    results["L32_uformer_fast_cuda_ref"]["nn_ms_median"] = float(np.median(ts))
    print(f"  [FAST-CUDA REF 32^4] EXP19B median_nn_fwd = {np.median(ts):.1f} ms")

    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"  Saved {out_path}")


def _extract_features_pure_torch(U: torch.Tensor, kappa: float, use_gauge_rice: bool = True):
    """Pure-PyTorch FP64/FP32 exact local SU(3) feature extraction on L^4 (for [T1] FP64 equivariance gate)."""
    rdtype = torch.float64 if U.dtype == torch.complex128 else torch.float32
    L = U.shape[1]
    Lb = L // 4
    Nb = Lb ** 4
    axis_map = [3, 2, 1, 0]

    U_ape = ape_polar(U, n_ape=6, alpha=0.55)
    Ub_raw = U.view(4, Lb, 4, Lb, 4, Lb, 4, Lb, 4, 3, 3).permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9, 10).reshape(4, Nb, 4, 4, 4, 4, 3, 3)
    Ub_ape = U_ape.view(4, Lb, 4, Lb, 4, Lb, 4, Lb, 4, 3, 3).permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9, 10).reshape(4, Nb, 4, 4, 4, 4, 3, 3)
    I3 = torch.eye(3, dtype=U.dtype, device=U.device).expand(Nb, 3, 3)
    if use_gauge_rice:
        V = torch.zeros((Nb, 4, 4, 4, 4, 3, 3), dtype=U.dtype, device=U.device)
        V[:, 0, 0, 0, 0] = I3
        for t in range(1, 4):
            V[:, t, 0, 0, 0] = Ub_ape[3, :, t - 1, 0, 0, 0].conj().transpose(-2, -1) @ V[:, t - 1, 0, 0, 0]
        for z in range(1, 4):
            V[:, :, z, 0, 0] = Ub_ape[2, :, :, z - 1, 0, 0].conj().transpose(-2, -1) @ V[:, :, z - 1, 0, 0]
        for y in range(1, 4):
            V[:, :, :, y, 0] = Ub_ape[1, :, :, :, y - 1, 0].conj().transpose(-2, -1) @ V[:, :, :, y - 1, 0]
        for x in range(1, 4):
            V[:, :, :, :, x] = Ub_ape[0, :, :, :, :, x - 1].conj().transpose(-2, -1) @ V[:, :, :, :, x - 1]
    else:
        V = I3.view(Nb, 1, 1, 1, 1, 3, 3).expand(Nb, 4, 4, 4, 4, 3, 3).contiguous()

    def plaq_6(U_src):
        ps = []
        for mu in range(4):
            for nu in range(mu + 1, 4):
                P = (
                    U_src[mu]
                    @ torch.roll(U_src[nu], -1, dims=axis_map[mu])
                    @ torch.roll(U_src[mu], -1, dims=axis_map[nu]).conj().transpose(-2, -1)
                    @ U_src[nu].conj().transpose(-2, -1)
                )
                ps.append(P)
        return ps

    pr_raw = plaq_6(U)
    pr_ape = plaq_6(U_ape)
    s_ch = []
    for P in pr_raw + pr_ape:
        tr = (P[..., 0, 0] + P[..., 1, 1] + P[..., 2, 2]) / 3.0
        s_ch.append(tr.real)
        s_ch.append(tr.imag)
    m0 = max(0.5 / kappa - 3.0, 1e-3)
    ones = torch.ones((L, L, L, L), dtype=rdtype, device=U.device)
    s_ch += [
        math.log(m0) * ones,
        (20.0 * (kappa - 0.156)) * ones,
        math.log2(L / 8.0) * ones,
        (kappa * 6.0 - 0.95) * ones,
    ]
    s_grid = torch.stack(s_ch, dim=-1).to(rdtype)

    Vd = V.conj().transpose(-2, -1)  # Vd(x) -> Omega(x0) Vd(x) Omega^dag(x)
    mats = []
    for Ub in (Ub_raw, Ub_ape):
        for mu in range(4):
            am_b = 4 - mu  # V / Ub[mu] shape: (Nb, t=1, z=2, y=3, x=4, 3, 3)
            # Transported interior links in anchor frame: Vd(x) U_mu(x) V(x+mu)
            M_mu = torch.empty_like(V)
            idx_lt = [slice(None)] * 5
            idx_p1 = [slice(None)] * 5
            idx_lt[am_b] = slice(0, 3)
            idx_p1[am_b] = slice(1, 4)
            M_mu[tuple(idx_lt)] = Vd[tuple(idx_lt)] @ Ub[mu][tuple(idx_lt)] @ V[tuple(idx_p1)]
            idx_eq = [slice(None)] * 5
            idx_m1 = [slice(None)] * 5
            idx_eq[am_b] = slice(3, 4)
            idx_m1[am_b] = slice(2, 3)
            M_mu[tuple(idx_eq)] = Vd[tuple(idx_eq)] @ Ub[mu][tuple(idx_m1)].conj().transpose(-2, -1) @ V[tuple(idx_m1)]
            mats.append(M_mu.reshape(Nb, 256, 9))
    for P in pr_raw:
        Pb = P.view(Lb, 4, Lb, 4, Lb, 4, Lb, 4, 3, 3).permute(0, 2, 4, 6, 1, 3, 5, 7, 8, 9).reshape(Nb, 4, 4, 4, 4, 3, 3)
        MP = Vd @ Pb @ V
        mats.append(MP.reshape(Nb, 256, 9))
    M_all = torch.stack(mats, dim=2)  # (Nb, 256, 14, 9)
    return s_grid, M_all.real.to(rdtype), M_all.imag.to(rdtype), V.reshape(Nb, 256, 3, 3)


def run_equiv_t1(ckpt_dir: Path, out_path: Path) -> None:
    os.environ["GAUGE_RICE_DISABLE_FAST_CUDA"] = "1"
    print("=== [T1] Exact FP64 & FP32 Local SU(3) Equivariance Gate (8^4) ===")
    L = 8
    g = torch.Generator(device="cuda")
    g.manual_seed(2201)
    # Random SU(3) gauge field U and Haar-random local transformation Omega on 8^4
    U64 = random_su3_field((4, L, L, L, L), device="cuda", seed=2201).to(torch.complex128)
    Om64 = random_su3_field((L, L, L, L), device="cuda", seed=777).to(torch.complex128)
    # Re-project to exact FP64 SU(3)
    U64 = polar_su3_ns10(U64)
    Om64 = polar_su3_ns10(Om64)
    U64_t = gauge_transform_lex(U64, Om64)
    Om_blk64 = Om64.view(2, 4, 2, 4, 2, 4, 2, 4, 3, 3).permute(0, 2, 4, 6, 1, 3, 5, 7, 8, 9).reshape(16, 256, 3, 3)

    m19, m22 = load_ckpt_models(ckpt_dir, device="cuda")

    def eval_equiv(model, U_src, U_tr, Om_blk, dtype_r, use_gr: bool):
        m_copy = model.to(dtype_r).eval()
        with torch.no_grad():
            s1, mr1, mi1, V1 = _extract_features_pure_torch(U_src, 0.1601, use_gauge_rice=use_gr)
            s2, mr2, mi2, V2 = _extract_features_pure_torch(U_tr, 0.1601, use_gauge_rice=use_gr)
            P1 = m_copy.forward_from_features(s1, mr1, mi1, V1, use_bf16=False, kappa=0.1601)
            P2 = m_copy.forward_from_features(s2, mr2, mi2, V2, use_bf16=False, kappa=0.1601)
            # Compare coarse projector Pi = P P^dag on random test spinor v
            # P shape: (Nb, 256, Nc, 6) -> two chiral halves (Nb, 256, K_ch, 6)
            K_ch = P1.shape[2] // 2
            err_num = 0.0
            err_den = 0.0
            for ch in range(2):
                A = P1[:, :, ch * K_ch : (ch + 1) * K_ch, :].reshape(16, 256, K_ch, 2, 3)
                B = P2[:, :, ch * K_ch : (ch + 1) * K_ch, :].reshape(16, 256, K_ch, 2, 3)
                # Transport A -> Omega A, then put (site, spin, color) in rows and K_ch in columns!
                OmA = torch.einsum("bnij,bnksj->bnksi", Om_blk, A).permute(0, 1, 3, 4, 2).reshape(16, 256 * 6, K_ch)
                Bm = B.permute(0, 1, 3, 4, 2).reshape(16, 256 * 6, K_ch)
                Pi_OmA = OmA @ OmA.conj().transpose(-2, -1)
                Pi_B = Bm @ Bm.conj().transpose(-2, -1)
                err_num += float((Pi_B - Pi_OmA).abs().pow(2).sum().item())
                err_den += float(Pi_OmA.abs().pow(2).sum().item())
            return math.sqrt(err_num / max(err_den, 1e-30))

    res = {"exp_id": "EXP22B_FP64_EQUIVARIANCE_VERIFY", "L": L, "results": {"FP64": {}, "FP32": {}}}
    for prec_name, rd, cd in [("FP64", torch.float64, torch.complex128), ("FP32", torch.float32, torch.complex64)]:
        Us, Ut, Ob = U64.to(cd), U64_t.to(cd), Om_blk64.to(cd)
        e_ax = eval_equiv(m19, Us, Ut, Ob, rd, use_gr=True)
        e_vt = eval_equiv(m22, Us, Ut, Ob, rd, use_gr=True)
        e_vn = eval_equiv(m22, Us, Ut, Ob, rd, use_gr=False)
        res["results"][prec_name] = {
            "EXP19B_Axial_ViT_FiLM_GaugeRICE": e_ax,
            "EXP22_Stock_ViT_GaugeRICE": e_vt,
            "Vanilla_ViT_No_GaugeRICE": e_vn,
        }
        print(f"  [{prec_name}] Axial={e_ax:.2e} | StockViT={e_vt:.2e} | Vanilla(no-GR)={e_vn:.3f}")
    m19.float(); m22.float()
    assert res["results"]["FP64"]["EXP19B_Axial_ViT_FiLM_GaugeRICE"] < 1e-13, "FP64 Axial equivariance gate FAILED"
    assert res["results"]["FP64"]["EXP22_Stock_ViT_GaugeRICE"] < 1e-13, "FP64 Stock ViT equivariance gate FAILED"
    assert res["results"]["FP32"]["EXP19B_Axial_ViT_FiLM_GaugeRICE"] < 1e-5, "FP32 Axial equivariance gate FAILED"
    assert res["results"]["FP64"]["Vanilla_ViT_No_GaugeRICE"] > 0.5, "Vanilla ViT control did not break equivariance"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"  Saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["equiv", "holonomy", "ablation", "all"])
    ap.add_argument("--conf-32", default=os.environ.get("CONF_32", ""))
    ap.add_argument("--ckpt-dir", default=os.environ.get("CKPT_DIR", str(REPO_ROOT / "weights")))
    ap.add_argument("--n-configs", type=int, default=16)
    args = ap.parse_args()

    res_dir = REPO_ROOT / "results"
    if args.mode in ("equiv", "all"):
        run_equiv_t1(Path(args.ckpt_dir), res_dir / "EXP22B_FP64_EQUIVARIANCE_VERIFY.json")
    if args.mode in ("holonomy", "all"):
        if not args.conf_32:
            raise SystemExit("ERROR: --conf-32 (or env CONF_32) is required for holonomy mode.")
        run_holonomy_t2(args.conf_32, res_dir / "EXP22D_HOLONOMY_OVERLAP.json")
    if args.mode in ("ablation", "all"):
        run_ablation_t3(Path(args.ckpt_dir), res_dir / "EXP22_FAIR_PYTORCH_ABLATION.json", n_configs=args.n_configs)


if __name__ == "__main__":
    main()
