#!/usr/bin/env python3
"""
Generate publication-grade vector PRD Figure 4:
  48^4 (beta=5.60, kappa=0.1580) zero-shot 2-chain dynamical HMC thermalization,
  topological tunneling, Wilson flow scale, and Gauge-RICE hadron spectroscopy.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.linewidth": 0.75,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RES_DIR = REPO_ROOT / "results"
HMC48_DIR = RES_DIR / "hmc_48x4"
SPEC_JSON = RES_DIR / "EXP24_48x4_SPECTROSCOPY.json"
OUT_DIR = SCRIPT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_chain(filename):
    d = {}
    with open(HMC48_DIR / filename) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "trajectory" in r:
                    d[int(r["trajectory"])] = r
    ts = sorted(d)
    trajs, md_acc, plaq, qch, scs = [], [], [], [], []
    cum = 0.0
    for t in ts:
        r = d[t]
        sc = int(r["solves_count"])
        dtau = 1.0 if sc >= 100 else 0.5
        if r["accepted"]:
            cum += dtau
        trajs.append(t)
        md_acc.append(cum)
        plaq.append(r["full_observables"]["plaquette"])
        qch.append(r["qcharge"])
        scs.append(sc)
    return dict(
        traj=np.array(trajs),
        md_acc=np.array(md_acc),
        plaq=np.array(plaq),
        q=np.array(qch),
        sc=np.array(scs),
    )


def main():
    c_b = load_chain("chain_below_1.jsonl")
    c_h = load_chain("chain_hot_1.jsonl")
    spec = json.loads(SPEC_JSON.read_text())

    fig = plt.figure(figsize=(7.2, 2.58), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.05, 1.18], wspace=0.38,
                          left=0.07, right=0.985, top=0.88, bottom=0.19)

    col_b = "#1565C0"  # deep blue
    col_h = "#D84315"  # burnt orange
    col_g = "#2E7D32"  # forest green

    # ------------------------------------------------------------------
    # Panel (a): 2-chain plaquette relaxation vs accepted MD time
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    n_b, n_h = len(c_b["traj"]), len(c_h["traj"])
    ax.plot(c_b["md_acc"], c_b["plaq"], color=col_b, lw=1.25, label=rf"Chain 1 ($T={n_b}$)")
    ax.plot(c_h["md_acc"], c_h["plaq"], color=col_h, lw=1.25, alpha=0.9, label=rf"Chain 2 ($T={n_h}$)")

    # Mark switch to tau=1.0 (sc >= 100) and two-level Hasenbusch (sc >= 120)
    idx_tau1_b = np.where(c_b["sc"] >= 100)[0][0]
    idx_hb_b = np.where(c_b["sc"] >= 120)[0][0]
    ax.axvline(c_b["md_acc"][idx_tau1_b], color="#546E7A", lw=0.75, ls="--")
    ax.text(c_b["md_acc"][idx_tau1_b] - 2.0, 0.5565, r"$\tau=1$", ha="right", va="bottom",
            fontsize=6.5, color="#455A64")
    ax.axvline(c_b["md_acc"][idx_hb_b], color="#6A1B9A", lw=0.75, ls="-.")
    ax.text(c_b["md_acc"][idx_hb_b] + 2.0, 0.5565, "HB", ha="left", va="bottom",
            fontsize=6.5, color="#6A1B9A")

    # TchiL 24^3 x 40 equilibrium plaquette (Orth et al., PRD 72, 014503, Table I): 0.573375(16)
    ax.axhline(0.573375, color=col_g, lw=0.9, ls=":", label=r"T$\chi$L $24^3{\times}40$ ($0.573375$)")

    ax.set_xlabel(r"Accepted MD time $t_{\mathrm{MD}}$", fontsize=8.0)
    ax.set_ylabel(r"Plaquette $\langle P \rangle$", fontsize=8.0)
    ax.set_xlim(0, max(c_b["md_acc"][-1], c_h["md_acc"][-1]) + 6.0)
    ax.set_ylim(0.542, 0.5755)
    ax.set_title(r"(a) Zero-shot $48^4$ HMC ($\kappa=0.1580$)", fontsize=8.3, fontweight="bold", pad=5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CFD8DC", fontsize=5.8, handlelength=1.25)
    ax.grid(alpha=0.22, lw=0.5)

    # ------------------------------------------------------------------
    # Panel (b): Topological charge Q tunneling
    # ------------------------------------------------------------------
    def split_rhat(a1, a2):
        h = min(len(a1), len(a2)) // 2
        segs = [a1[-2*h:-h], a1[-h:], a2[-2*h:-h], a2[-h:]]
        means = [np.mean(s) for s in segs]
        vars_ = [np.var(s, ddof=1) for s in segs]
        W = np.mean(vars_)
        B = h * np.var(means, ddof=1)
        return float(np.sqrt((((h - 1) / h) * W + (1.0 / h) * B) / W))

    k_hb = min(int(np.sum(c_b["sc"] >= 120)), int(np.sum(c_h["sc"] >= 120)))
    rhat_q = split_rhat(c_b["q"][-k_hb:], c_h["q"][-k_hb:])
    rhat_q2 = split_rhat(c_b["q"][-k_hb:]**2, c_h["q"][-k_hb:]**2)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(c_b["traj"], c_b["q"], color=col_b, lw=0.72, alpha=0.82, label="Chain 1 $Q$")
    ax.plot(c_h["traj"], c_h["q"], color=col_h, lw=0.72, alpha=0.78, label="Chain 2 $Q$")
    ax.axhline(0.0, color="#90A4AE", lw=0.6, ls="--")

    ax.set_xlabel(r"HMC trajectory $T$", fontsize=8.0)
    ax.set_ylabel(r"Topological charge $Q$", fontsize=8.0)
    ax.set_xlim(1, max(n_b, n_h) + 6)
    ax.set_ylim(-48, 48)
    ax.set_title(r"(b) Free $Q$ tunneling (0 breakdowns)", fontsize=8.3, fontweight="bold", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CFD8DC", fontsize=6.3, handlelength=1.2)
    ax.text(0.97, 0.05, rf"$\hat{{R}}(Q)={rhat_q:.2f}$" + "\n" + rf"$\hat{{R}}(Q^2)={rhat_q2:.2f}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CFD8DC", alpha=0.92))
    ax.grid(alpha=0.22, lw=0.5)

    # ------------------------------------------------------------------
    # Panel (c): Hadron spectroscopy thermometer: a*m_pi(T) & sqrt(t0)/a(T)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    per = spec["per_config"]
    tb = [r["trajectory"] for r in per if r["chain_id"] == "chain-below-1"]
    mpb = [r["a_m_pi_1cfg_12_19"] for r in per if r["chain_id"] == "chain-below-1"]
    mrb = [r["a_m_rho_1cfg_10_16"] for r in per if r["chain_id"] == "chain-below-1"]
    st0b = [r["sqrt_t0"] for r in per if r["chain_id"] == "chain-below-1"]

    th = [r["trajectory"] for r in per if r["chain_id"] == "chain-hot-1"]
    mph = [r["a_m_pi_1cfg_12_19"] for r in per if r["chain_id"] == "chain-hot-1"]
    mrh = [r["a_m_rho_1cfg_10_16"] for r in per if r["chain_id"] == "chain-hot-1"]

    ax.plot(tb, mpb, "-o", color=col_b, ms=3.5, lw=1.15, label=r"$a m_\pi$ (Ch. 1)")
    ax.plot(th, mph, "-s", color=col_h, ms=3.3, lw=1.15, label=r"$a m_\pi$ (Ch. 2)")
    ax.plot(tb, mrb, "--^", color="#6A1B9A", ms=3.2, lw=0.95, alpha=0.88, label=r"$a m_\rho$ (Ch. 1)")

    # Reference lines: 32^4 k=0.1560 (0.44685; SESAM/Orth 16^3x32: 0.4469(23)) and TchiL 24^3x40 k=0.1580 (0.1991(33))
    ax.axhspan(0.1991 - 0.0033, 0.1991 + 0.0033, color=col_g, alpha=0.18, zorder=0)
    ax.axhline(0.1991, color=col_g, lw=0.9, ls=":", label=r"T$\chi$L $a m_\pi=0.1991(33)$")
    ax.axhline(0.44685, color="#78909C", lw=0.8, ls="-.", label=r"$\kappa{=}0.1560$ ($0.447$)")

    ax.text(0.04, 0.16, r"$\sqrt{t_0}/a$: $1.41 \to 1.61$" + "\n" + r"$a m_{\mathrm{PCAC}}$: $0.043 \to 0.029$",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CFD8DC", alpha=0.92))

    ax.set_xlabel(r"HMC trajectory $T$", fontsize=8.0)
    ax.set_ylabel(r"Hadron mass ($a m_\pi,\, a m_\rho$)", fontsize=8.0)
    ax.set_xlim(134, 234)
    ax.set_ylim(0.16, 0.65)
    ax.set_title(r"(c) $48^4$ spectroscopy ($1.6\times 10^{-9}$)", fontsize=8.3, fontweight="bold", pad=5)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, edgecolor="#CFD8DC",
              fontsize=5.6, handlelength=1.2, columnspacing=0.6, labelspacing=0.25)
    ax.grid(alpha=0.22, lw=0.5)

    pdf_path = OUT_DIR / "fig4_48x4_thermalization_and_spectroscopy.pdf"
    png_path = OUT_DIR / "fig4_48x4_thermalization_and_spectroscopy.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
