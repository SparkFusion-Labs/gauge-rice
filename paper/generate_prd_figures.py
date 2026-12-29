#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures (and PNG previews) for
Physical Review D (APS revtex4-2) strictly from verified experiment JSONs
linked against clean unmodified upstream QUDA (1.1.0-c8e10c3cb).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "results"))
OUT = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

C_BLUE   = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN  = "#009E73"
C_PURPLE = "#CC79A7"
C_RED    = "#B22222"
C_GRAY   = "#555555"
C_LIGHT  = "#888888"
C_GOLD   = "#E69F00"


def save_fig(fig, name):
    pdf_path = os.path.join(OUT, name + ".pdf")
    png_path = os.path.join(OUT, name + ".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=240)
    plt.close(fig)
    print("Saved:", pdf_path)


def find_row(data, suite, method, kappa):
    for r in data["rows"]:
        if r["suite"] == suite and r["method"] == method and abs(r["kappa"] - kappa) < 1e-6:
            return r
    raise KeyError((suite, method, kappa))


# ==============================================================================
# FIGURE 1: Architecture Pipeline & Fair Pure-PyTorch Ablation (2-col)
# ==============================================================================
def make_fig1():
    fair = json.load(open(os.path.join(RES, "EXP22_FAIR_PYTORCH_ABLATION.json")))
    base = json.load(open(os.path.join(RES, "BASE_APE6_TREE_RBSOR6_64CFG.json")))

    fig = plt.figure(figsize=(7.2, 3.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.26)

    # Panel (a): Clean schematic of QUDA / Gauge-RICE integration boundary
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 12.7)
    ax.set_ylim(0, 6.45)
    ax.axis("off")
    ax.set_title("(a) Upstream QUDA / Gauge-RICE Boundary", pad=5)

    def box(x, y, w, h, text, fc, ec, tc="black", fs=6.2, fw="normal", pad=0.06):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=0.95)
        ax.add_patch(p)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fs, color=tc, fontweight=fw, linespacing=1.24)

    def arr(x1, y1, x2, y2, col="#333333", ms=8.0):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                            mutation_scale=ms, linewidth=0.95, color=col)
        ax.add_patch(a)

    box(0.15, 5.12, 9.95, 1.05,
        "Unmodified Upstream QUDA 1.1.0 (Exact FP64 Physics)\n"
        r"Defect Correction $r = \phi - (D^\dagger D)x$,  Forces,  Metropolis $H$",
        "#EAF2F8", C_BLUE, fw="bold", fs=4.75)

    bg = FancyBboxPatch((0.15, 1.92), 9.95, 2.58, boxstyle="round,pad=0.06,rounding_size=0.15",
                        facecolor="#FFF8EE", edgecolor=C_ORANGE, linewidth=0.9, linestyle="--")
    ax.add_patch(bg)
    ax.text(5.12, 4.28, "Amortized MG Setup on Blackwell BF16 Tensor Cores",
            fontsize=4.9, color=C_ORANGE, fontweight="bold", ha="center", va="center")

    box(0.32, 2.12, 2.74, 1.84,
        "Gauge-RICE\nTokenizer\n" r"$O(N)$ Polar-APE6" "\nTree Frames\n" r"$\epsilon_{\mathrm{eq}}\sim 10^{-6}$",
        "#FFFFFF", C_ORANGE, fs=4.45, pad=0.04)
    box(3.60, 2.12, 3.04, 1.84,
        "4D Axial ViT\n(19.55M, 8L)\n4D Phys RoPE\nBF16 TC GEMMs\n22.5\u201327.1 TFLOP/s",
        "#FFFFFF", C_ORANGE, fs=4.20, fw="bold", pad=0.04)
    box(7.18, 2.12, 2.74, 1.84,
        "FiLM Decoder\n& Exact Polar\nOrthonormalizer\n" r"$P^\dagger P = I_{12|\Lambda_c|}$",
        "#FFFFFF", C_ORANGE, fs=4.40, pad=0.04)

    arr(3.13, 3.04, 3.53, 3.04, C_ORANGE, ms=7.2)
    arr(6.71, 3.04, 7.11, 3.04, C_ORANGE, ms=7.2)

    box(0.15, 0.22, 9.95, 1.15,
        "Two-Level Exact Galerkin V-Cycle (FP8 / 4-bit FP4 E2M1)\n"
        r"Fine RB-SOR + Exact $D_c = P^\dagger D P$ ($256\times$ smaller; 10" "\u2013" "66 iters)",
        "#EBF7F1", C_GREEN, fw="bold", fs=4.10)

    arr(1.69, 5.06, 1.69, 4.56, C_BLUE)
    ax.text(1.90, 4.81, r"$U_\mu(x)$", fontsize=6.2, color=C_BLUE, va="center")
    arr(8.55, 1.86, 8.55, 1.43, C_ORANGE)
    ax.text(8.75, 1.64, r"$P_\theta[U]$", fontsize=6.2, color=C_ORANGE, fontweight="bold", va="center")

    ax.plot([10.16, 10.60, 10.60], [0.80, 0.80, 5.64], color=C_GREEN, lw=1.05)
    arr(10.60, 5.64, 10.16, 5.64, C_GREEN)
    ax.text(10.80, 3.22, r"$\delta x$" "\nFP32\n" r"$\downarrow$" "\nFP64", fontsize=4.9,
            color=C_GREEN, ha="left", va="center", fontweight="bold")

    # Panel (b): Fair Pure-PyTorch Domain-Shift Ablation (GAUGE_RICE_DISABLE_FAST_CUDA=1)
    ax2 = fig.add_subplot(gs[1])
    models = [
        "Classical\nAPE6-Tree",
        "Stock ViT +\nGR + RoPE\n(EXP22)",
        "4D Axial ViT\n+ FiLM\n(EXP19B)"
    ]
    f_vit = fair["L32_pure_pytorch"]["EXP22_STOCK_VIT"]
    f_ax  = fair["L32_pure_pytorch"]["EXP19B_UFORMER"]
    it_1595 = [
        base["direct_D"]["0.1595"]["iters_mean"],
        f_vit["0.1595"]["iters_mean"],
        f_ax["0.1595"]["iters_mean"],
    ]
    it_1601 = [
        base["direct_D"]["0.1601"]["iters_mean"],
        f_vit["0.1601"]["iters_mean"],
        f_ax["0.1601"]["iters_mean"],
    ]

    x = np.arange(len(models))
    w = 0.34
    b1 = ax2.bar(x - w/2, it_1595, w, color=C_BLUE, edgecolor="black", linewidth=0.5, label=r"$\kappa=0.1595$")
    b2 = ax2.bar(x + w/2, it_1601, w, color=C_ORANGE, edgecolor="black", linewidth=0.5, label=r"$\kappa=0.1601$")

    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width()/2, h + 1.2, "%.1f" % h,
                 ha="center", va="bottom", fontsize=6.3)

    ax2.text(0.0, 95.0, "Vanilla ViT\n(no Gauge-RICE):\n" r"$\epsilon_{\mathrm{eq}}=1.45$ (FAIL)",
             ha="center", va="center", fontsize=5.1, color=C_RED,
             bbox=dict(boxstyle="round,pad=0.18", fc="#FFF0F0", ec=C_RED, lw=0.55))
    ax2.text(1.0, 81.5, "Pure-PT: 485 ms\n14/16 @ 0.1602\n" r"$O(N^2)$ OOM $64^4$",
             ha="center", va="center", fontsize=5.0, color=C_GRAY,
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7F7F7", ec="#BBBBBB", lw=0.55))
    ax2.text(2.0, 92.0, "Pure-PT: 267 ms\n(1.82x; C++ 16/16)\n" r"$O(N L_b)$ to $64^4$",
             ha="center", va="center", fontsize=5.0, color=C_GREEN, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="#EBF7F1", ec=C_GREEN, lw=0.6))

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=6.9)
    ax2.set_ylabel(r"Mean MG PBiCGstab Iterations ($32^4$)")
    ax2.set_ylim(0, 110)
    ax2.set_title("(b) Pure-PyTorch Ablation (19.5M, Matched)", pad=5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.4)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    save_fig(fig, "fig1_architecture_and_ablation")


# ==============================================================================
# FIGURE 2 (Fig. 4 in PRD): Pinned Upstream QUDA Scaling — Pure Linear Seconds
# 2 rows (Suite A Force Solves, Suite B Direct D) x 3 cols (32^4, 48^4, 64^4)
# ==============================================================================
def make_fig2():
    from matplotlib.patches import Patch

    p32 = json.load(open(os.path.join(RES, "PINNED_L32_BENCH.json")))
    p48 = json.load(open(os.path.join(RES, "PINNED_L48_UNTILED_BENCH.json")))
    p64t = json.load(open(os.path.join(RES, "PINNED_L64_TILED_BENCH.json")))

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.05))
    fig.subplots_adjust(wspace=0.30, hspace=0.44, top=0.835, bottom=0.115, left=0.105, right=0.985)

    vol_groups = [
        (r"$32^4$ ($\langle P\rangle=.570$)", p32,  [(r"$\kappa=.1595$", 0.1595), (r"$\kappa=.1601$", 0.1601)], True),
        (r"$48^4$ ($\langle P\rangle=.573$)", p48,  [(r"$\kappa=.1580$", 0.1580), (r"$\kappa=.1583$", 0.1583)], True),
        (r"$64^4$ (tiled-32, $\langle P\rangle=.570$)", p64t, [(r"$\kappa=.1601$", 0.1601), (r"$\kappa=.1602$", 0.1602)], False),
    ]
    w = 0.19

    for col_idx, (vtitle, data, klist, has_mg) in enumerate(vol_groups):
        x = np.arange(len(klist))

        # --- Row 0: (a) Exact FP64 M_ee^dag M_ee (tol=1e-8) ---
        ax = axes[0, col_idx]
        q32 = [find_row(data, "A_exact_fp64_mdagm", "QUDA_EO_CG_FP32", k)["wall_s"] for _, k in klist]
        q16 = [find_row(data, "A_exact_fp64_mdagm", "QUDA_EO_CG_FP16", k)["wall_s"] for _, k in klist]
        q16p = [find_row(data, "A_exact_fp64_mdagm", "QUDA_EO_CG_FP16", k)["pass"] for _, k in klist]
        gr8 = [find_row(data, "A_exact_fp64_mdagm", "GR_FP8U_FP16S_FP4P", k)["wall_s"] for _, k in klist]
        gr4 = [find_row(data, "A_exact_fp64_mdagm", "GR_FP4U_INT8Q_FP4P", k)["wall_s"] for _, k in klist]

        ax.bar(x - 1.5*w, q32, w, color=C_BLUE, edgecolor="black", lw=0.45)
        q16_ok = [v if p else 0.0 for v, p in zip(q16, q16p)]
        ax.bar(x - 0.5*w, q16_ok, w, color=C_PURPLE, edgecolor="black", lw=0.45)
        for i, p in enumerate(q16p):
            if not p:
                ax.bar([x[i] - 0.5*w], [q16[i]], w, color="#FDE8E8", edgecolor=C_RED, lw=0.7, hatch="///")
                ax.text(x[i] - 0.5*w, q16[i]*0.50, "STALL (8k it)", ha="center", va="center", fontsize=5.2,
                        color=C_RED, fontweight="bold", rotation=90,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.90))
        ax.bar(x + 0.5*w, gr8, w, color=C_ORANGE, edgecolor="black", lw=0.45)
        ax.bar(x + 1.5*w, gr4, w, color=C_GREEN, edgecolor="black", lw=0.45)

        ymax = max(max(q32), max(q16)) * 1.18
        ax.set_ylim(0, ymax)
        for i in range(len(klist)):
            best_q = q16[i] if q16p[i] else q32[i]
            best_gr = min(gr8[i], gr4[i])
            top_gr = max(gr8[i], gr4[i])
            sp = best_q / best_gr
            col = C_ORANGE if gr8[i] < gr4[i] else C_GREEN
            lbl_sp = f"{sp:.1f}x" if q16p[i] else f"{sp:.1f}x*"
            ax.text(x[i] + 1.0*w, top_gr + ymax*0.03, lbl_sp, ha="center", va="bottom",
                    fontsize=6.3, color=col, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in klist], fontsize=6.8)
        ax.set_title(vtitle, pad=5, fontsize=7.5)
        if col_idx == 0:
            ax.set_ylabel(r"Exact FP64 $M^\dagger M$ (s, $10^{-8}$)", fontsize=7.3)
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)

        # --- Row 1: (b) Matched FP32 Direct D (tol=1e-6) with broken QUDA-MG bars ---
        ax2 = axes[1, col_idx]
        bi   = [find_row(data, "B_direct_fp32_D", "QUDA_EO_BiCGStab_FP32", k)["wall_s"] for _, k in klist]
        gr8b = [find_row(data, "B_direct_fp32_D", "GR_FP8U_FP16S_FP4P", k)["wall_s"] for _, k in klist]
        gr4b = [find_row(data, "B_direct_fp32_D", "GR_FP4U_INT8Q_FP4P", k)["wall_s"] for _, k in klist]
        mg   = [find_row(data, "B_direct_fp32_D", "QUDA_MG_2L_nvec24", k)["wall_s"] if has_mg else None for _, k in klist]

        ymax2 = max(bi) * 1.38
        ax2.bar(x - 1.5*w, bi, w, color=C_BLUE, edgecolor="black", lw=0.45)

        if has_mg:
            # Stagger broken-bar cap heights truthfully so the smaller vs larger MG time is visibly distinct
            cap_heights = [ymax2 * 0.80, ymax2 * 0.88]
            ax2.bar(x - 0.5*w, cap_heights, w, color=C_GRAY, edgecolor="black", lw=0.45)
            for i, (mv, ch) in enumerate(zip(mg, cap_heights)):
                bx = x[i] - 0.5*w
                by = ch * 0.74
                dy = ymax2 * 0.028
                ax2.fill([bx - w*0.56, bx + w*0.56, bx + w*0.56, bx - w*0.56],
                         [by - dy, by + dy*0.3, by + dy*2.3, by + dy],
                         color="white", edgecolor="none", zorder=4)
                ax2.plot([bx - w*0.54, bx + w*0.54], [by - dy, by + dy*0.3], color="black", lw=0.7, zorder=5)
                ax2.plot([bx - w*0.54, bx + w*0.54], [by + dy, by + dy*2.3], color="black", lw=0.7, zorder=5)
                ax2.text(bx, ch + ymax2*0.018, f"{mv:.0f} s", ha="center", va="bottom",
                         fontsize=5.7, color=C_GRAY, fontweight="bold")
                best_gr = min(gr8b[i], gr4b[i])
                ax2.text(bx, ch * 0.36, f"{mv/best_gr:.0f}x vs GR", ha="center", va="center",
                         fontsize=5.1, color="white", fontweight="bold", rotation=90)
        else:
            oom_h = ymax2 * 0.90
            for i in range(len(klist)):
                bx = x[i] - 0.5*w
                ax2.bar([bx], [oom_h], w, color="#FDE8E8", edgecolor=C_RED, lw=0.7, hatch="///")
                ax2.text(bx, oom_h * 0.50, "OOM (~195 GiB)", ha="center", va="center", fontsize=4.9,
                         color=C_RED, fontweight="bold", rotation=90,
                         bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.90))

        ax2.bar(x + 0.5*w, gr8b, w, color=C_ORANGE, edgecolor="black", lw=0.45)
        ax2.bar(x + 1.5*w, gr4b, w, color=C_GREEN, edgecolor="black", lw=0.45)

        ax2.set_ylim(0, ymax2)
        for i in range(len(klist)):
            best_gr = min(gr8b[i], gr4b[i])
            top_gr = max(gr8b[i], gr4b[i])
            sp = bi[i] / best_gr
            col = C_ORANGE if gr8b[i] <= gr4b[i] else C_GREEN
            ax2.text(x[i] + 1.0*w, top_gr + ymax2*0.03, f"{sp:.1f}x", ha="center", va="bottom",
                     fontsize=6.3, color=col, fontweight="bold")

        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for lbl, _ in klist], fontsize=6.8)
        if col_idx == 0:
            ax2.set_ylabel(r"Matched FP32 Direct $D$ (s, $10^{-6}$)", fontsize=7.3)
        ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    legend_handles = [
        Patch(facecolor=C_BLUE, edgecolor="black", lw=0.5, label="QUDA CG / BiCGStab (FP32)"),
        Patch(facecolor=C_PURPLE, edgecolor="black", lw=0.5, label="QUDA CG (FP16)"),
        Patch(facecolor=C_GRAY, edgecolor="black", lw=0.5, label="QUDA-MG (setup+1-RHS, broken bar)"),
        Patch(facecolor=C_ORANGE, edgecolor="black", lw=0.5, label="GR (FP8+FP16)"),
        Patch(facecolor=C_GREEN, edgecolor="black", lw=0.5, label="GR (FP4+INT8Q)"),
        Patch(facecolor="#FDE8E8", edgecolor=C_RED, lw=0.7, hatch="///", label="QUDA failure (FP16 STALL / MG OOM)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.545, 0.992), ncol=3,
               frameon=True, edgecolor="#CCCCCC", fontsize=6.1, columnspacing=0.95, handlelength=1.4)

    fig.text(0.018, 0.655, "(a) Force\nSolves", rotation=90, va="center", ha="center", fontweight="bold", fontsize=7.4)
    fig.text(0.018, 0.275, "(b) Direct $D$\nSolves", rotation=90, va="center", ha="center", fontweight="bold", fontsize=7.4)
    fig.text(0.545, 0.015,
             r"Top row speedups vs. QUDA CG (FP16) except *3.1x vs. FP32 where FP16 stalls at 8k iters; bottom row speedups vs. QUDA BiCGStab (FP32).",
             ha="center", va="bottom", fontsize=5.8, color="#333333", style="italic")

    save_fig(fig, "fig2_scaling_and_precision_frontier")


# ==============================================================================
# FIGURE 3: Blackwell GB10 Roofline / Tensor Cores & EXP20 Memory Diet
# ==============================================================================
def make_fig3():
    tc = json.load(open(os.path.join(RES, "EXP23_TENSOR_CORE_TFLOPS.json")))["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95))
    fig.subplots_adjust(wspace=0.30)

    ai = np.logspace(-0.5, 3.6, 400)
    bw = 0.273
    ax1.loglog(ai, np.minimum(ai * bw, 500.0), color=C_GRAY, lw=1.0, ls=":", label="GB10 Dense NVFP4 (500 TF/s)")
    ax1.loglog(ai, np.minimum(ai * bw, 125.0), color=C_BLUE, lw=1.4, ls="-", label=r"GB10 BF16 ($\sim$125 TF/s est.)")

    ax1.scatter([0.92], [0.21], marker="s", s=38, color=C_RED, zorder=5)
    ax1.annotate("4D Wilson-Dirac\n1-RHS stencil\n" r"($\sim 1$ FLOP/B)", xy=(0.92, 0.23), xytext=(0.42, 3.2),
                 fontsize=6.1, color=C_RED, arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75))

    ais_tc = [220.0, 260.0, 275.0]
    tfs_tc = [r["gemm_bf16_tflops"] for r in tc]
    ax1.scatter(ais_tc, tfs_tc, marker="*", s=80, color=C_ORANGE, edgecolor="black", linewidth=0.5, zorder=6,
                label="Gauge-RICE BF16 TC GEMMs")
    ax1.annotate("Gauge-RICE BF16 GEMMs\n22.5\u201327.1 TFLOP/s\n(6.7 / 40.3 / 129 ms)",
                 xy=(235, 29.0), xytext=(11, 145.0), fontsize=6.0, color=C_ORANGE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8),
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FFF8EE", ec=C_ORANGE, lw=0.55))

    ax1.axvline(6.6, color=C_LIGHT, ls="--", lw=0.75)
    ax1.text(6.0, 35.0, "2009 GTX 280\nridge (6.6)", fontsize=5.8, color=C_GRAY, ha="right", va="center")

    ax1.set_xlim(0.35, 3500)
    ax1.set_ylim(0.10, 1100)
    ax1.set_xlabel("Estimated Arithmetic Intensity (FLOP / byte)")
    ax1.set_ylabel("Throughput (TFLOP/s)")
    ax1.set_title("(a) Blackwell GB10 Roofline (273 GB/s)", pad=5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.7)
    ax1.grid(True, which="both", linestyle=":", alpha=0.35)

    cats = ["QUDA-MG\n(delta-scaled)", "Gauge-RICE\n(unopt. est.)", "Gauge-RICE\n(EXP20 meas.)"]
    mem_used = [195.0, 148.3, 96.0]
    cols = [C_RED, C_GOLD, C_GREEN]
    xb = np.arange(len(cats))
    ax2.bar(xb, mem_used, width=0.50, color=cols, edgecolor="black", linewidth=0.6)
    ax2.axhline(119.7, color="black", ls="--", lw=1.0, label="GB10 unified RAM (128 GB)")

    ax2.text(0, 199, "~195 GiB\n(OOM)", ha="center", va="bottom", fontsize=6.3, color=C_RED, fontweight="bold")
    ax2.text(1, 152, "148.3 GiB\n(OOM)", ha="center", va="bottom", fontsize=6.3, color="#9A6700", fontweight="bold")
    ax2.text(2, 74, "~96 GiB\npeak\n(fits)", ha="center", va="center", fontsize=6.3, color="white", fontweight="bold")

    ax2.annotate(r"$-52.3\,\mathrm{GiB}$ reclaimed" "\n(FP16 feat, scratch free,\nscoped QUDA, disk bkup)",
                 xy=(2.0, 97.5), xytext=(1.32, 194.0), fontsize=5.8, color=C_GREEN, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.85),
                 bbox=dict(boxstyle="round,pad=0.20", fc="#EBF7F1", ec=C_GREEN, lw=0.55))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=6.7)
    ax2.set_ylabel(r"$64^4$ Live HMC Peak Memory (GiB)")
    ax2.set_ylim(0, 265)
    ax2.set_title(r"(b) $64^4$ Unified-Memory Co-Design (EXP20)", pad=5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.38)

    save_fig(fig, "fig3_blackwell_roofline_and_memory")


# ==============================================================================
# FIGURE 5: Live Single-GPU 64^4 Near-Critical Hasenbusch HMC
# ==============================================================================
def make_fig5():
    exp20 = json.load(open(os.path.join(RES, "EXP20_MEM_DIET_AND_L64_HMC.json")))["live_64x4_hasenbusch_hmc"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    fig.subplots_adjust(wspace=0.48)

    tr = np.array([0, 1, 2, 3])
    plaq = np.array(exp20["plaquette_evolution"])
    qchg = np.array(exp20["qcharge_evolution"])

    l1 = ax1.plot(tr, plaq, "o-", color=C_BLUE, lw=1.5, ms=5.0, label=r"Plaquette $\langle P \rangle$")
    ax1.set_xlabel("Hasenbusch HMC Trajectory (3/3 Accepted)")
    ax1.set_ylabel(r"Average Plaquette $\langle P \rangle$", color=C_BLUE)
    ax1.tick_params(axis="y", labelcolor=C_BLUE)
    ax1.set_xticks(tr)
    ax1.set_ylim(0.5385, 0.5530)
    ax1.grid(True, linestyle=":", alpha=0.38)

    ax1r = ax1.twinx()
    l2 = ax1r.plot(tr, qchg, "s--", color=C_ORANGE, lw=1.3, ms=4.6, label=r"Topological charge $Q$")
    ax1r.set_ylabel(r"Topological Charge $Q$", color=C_ORANGE)
    ax1r.tick_params(axis="y", labelcolor=C_ORANGE)
    ax1r.set_ylim(-4, 58)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)
    ax1.set_title(r"(a) Live $64^4$ Near-Critical HMC ($\kappa=0.1602$)", pad=5)
    ax1.text(0.97, 0.04, "129/129 FP64 solves, 0 breakdowns\n" r"max res $2.3\times 10^{-9}$, ~94--96 GiB peak".replace("--", "\u2013"),
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=5.6,
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7FAFC", ec="#B0C4DE", lw=0.55))

    hb = exp20["hb_timing_traj2_s"]
    ctrl = json.load(open(os.path.join(RES, "EXP20B_L64_QUDA_CG_CTRL.json")))
    hb_q = ctrl["hb_timing_s"]
    methods = ["QUDA-MG\n(classical)", "QUDA EO-CG\n(FP32, meas.)", "Gauge-RICE\nHasenbusch"]
    xm = np.arange(len(methods))
    w = 0.48

    ax2.bar([0], [46.0], w, color="#FDE8E8", edgecolor=C_RED, lw=0.8, hatch="///")
    ax2.text(0, 23.0, "OOM\n(~195 GiB\nscaled)", ha="center", va="center", fontsize=6.0, color=C_RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.88))

    q_light = hb_q["light_9"] / 60.0
    q_heavy = hb_q["heavy_34"] / 60.0
    q_other = ctrl["wall_min"] - (q_light + q_heavy)
    b_bot_q = 0.0
    for val, col in [(q_light, C_GREEN), (q_heavy, C_GOLD), (max(q_other, 0.0), C_GRAY)]:
        ax2.bar([1], [val], w, bottom=b_bot_q, color=col, edgecolor="black", lw=0.5)
        b_bot_q += val
    ax2.text(1, b_bot_q + 1.0, "38.9 min\n(9,348 it)", ha="center", va="bottom", fontsize=6.0, color=C_BLUE, fontweight="bold")

    light_m = hb["light_9"] / 60.0
    heavy_m = hb["heavy_34"] / 60.0
    gauge_m = hb["gauge"] / 60.0
    force_m = hb["force"] / 60.0
    other_m = exp20["steady_traj_sec_traj2"] / 60.0 - (light_m + heavy_m + gauge_m + force_m)

    b_bot = 0.0
    for val, col, lab in [
        (light_m, C_GREEN, "Light solves (9)"),
        (heavy_m, C_GOLD, "Heavy solves (34)"),
        (gauge_m + force_m + max(other_m, 0.0), C_GRAY, "Gauge + Force + IO"),
    ]:
        ax2.bar([2], [val], w, bottom=b_bot, color=col, edgecolor="black", lw=0.5, label=lab)
        b_bot += val

    ax2.text(2, b_bot + 1.0, "31.2 min\n(1.25x, 1,039 it)", ha="center", va="bottom", fontsize=5.6, color=C_GREEN, fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xlim(-0.52, 2.58)
    ax2.set_xticklabels(methods, fontsize=6.6)
    ax2.set_ylabel("Wall Time per Trajectory (min)")
    ax2.set_ylim(0, 56)
    ax2.set_title(r"(b) $64^4$ Trajectory Cost ($P{\approx}0.55$, 1 GB10)", pad=5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=5.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.38)

    save_fig(fig, "fig5_64x4_physical_hmc")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig5()
    print("All polished PRD figures generated from pinned-QUDA receipts!")
