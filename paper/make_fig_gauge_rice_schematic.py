#!/usr/bin/env python3
"""
Generate compact, single-column publication-grade vector PRD schematic illustrating Gauge-RICE:
  (a) Raw 4^4 block (2D slice) with independent local SU(3) color bases Omega(x)
  (b) Lexicographic spanning-tree parallel transport V_x (x -> y -> z -> t) to anchor x_0(b)
"""
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.linewidth": 0.8,
})

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_color_triad(ax, cx, cy, angle_deg, radius=0.24, lw=1.15, alpha=0.95):
    """Draw a miniature 3-color (R, G, B) local SU(3) basis triad rotated by angle_deg."""
    cols = ["#C62828", "#2E7D32", "#1565C0"]  # R, G, B
    base_angles = [0.0, 120.0, 240.0]
    for c, ba in zip(cols, base_angles):
        th = math.radians(angle_deg + ba)
        dx, dy = radius * math.cos(th), radius * math.sin(th)
        ax.annotate(
            "", xy=(cx + dx, cy + dy), xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.14",
                            color=c, lw=lw, shrinkA=0, shrinkB=0, alpha=alpha),
            zorder=5,
        )


def main():
    # Single-column PRD width (~3.45 in) scaled up cleanly for crisp legibility
    fig = plt.figure(figsize=(4.95, 2.65), dpi=300)
    gs = fig.add_gridspec(1, 2, wspace=0.08, left=0.02, right=0.98, top=0.88, bottom=0.08)

    # ------------------------------------------------------------------
    # Panel (a): Raw 4x4 slice of a 4^4 block with independent Omega(x)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.62, 3.62)
    ax.set_ylim(-0.95, 3.70)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(FancyBboxPatch(
        (-0.50, -0.58), 4.00, 4.16,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#F8F9FA", edgecolor="#90A4AE", lw=0.9, ls="--", zorder=0
    ))

    for i in range(4):
        for j in range(4):
            if i < 3:
                ax.plot([i, i + 1], [j, j], color="#B0BEC5", lw=1.0, zorder=1)
            if j < 3:
                ax.plot([i, i], [j, j + 1], color="#B0BEC5", lw=1.0, zorder=1)

    rng = np.random.default_rng(7)
    angles = rng.uniform(0, 360, size=(4, 4))
    angles[0, 0] = 22.0

    for i in range(4):
        for j in range(4):
            is_anchor = (i == 0 and j == 0)
            ax.add_patch(Circle((i, j), 0.085 if is_anchor else 0.052,
                                facecolor="#F57C00" if is_anchor else "#37474F",
                                edgecolor="white", lw=0.55, zorder=4))
            draw_color_triad(ax, i, j, angles[i, j], radius=0.24, lw=1.12)

    ax.annotate("", xy=(2.82, 2.0), xytext=(2.18, 2.0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18",
                                color="#263238", lw=1.35), zorder=3)
    ax.text(2.50, 2.13, r"$U_\mu(x)$", ha="center", va="bottom", fontsize=7.6, color="#263238")
    ax.text(-0.02, -0.33, r"anchor $x_0(b)$", ha="left", va="top", fontsize=7.2,
            color="#E65100", fontweight="bold")
    ax.text(1.50, -0.74, r"Independent local $\mathrm{SU}(3)$ bases $\Omega(x)$",
            ha="center", va="top", fontsize=7.3, color="#37474F")
    ax.set_title("(a) Raw $4^4$ block (2D $xy$ slice)", fontsize=8.4, fontweight="bold", pad=6)

    # ------------------------------------------------------------------
    # Panel (b): Spanning-tree parallel transport V_x -> aligned anchor frame
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(-0.62, 3.62)
    ax.set_ylim(-0.95, 3.70)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(FancyBboxPatch(
        (-0.50, -0.58), 4.00, 4.16,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FFFDF7", edgecolor="#FB8C00", lw=1.0, zorder=0
    ))

    # Non-tree links (dotted = residual curvature)
    for i in range(4):
        for j in range(4):
            if j < 3 and i > 0:
                ax.plot([i, i], [j, j + 1], color="#CFD8DC", lw=0.95, ls=":", zorder=1)

    # Spanning-tree edges (walk x -> 0, then y -> 0 to anchor (0,0))
    for j in range(4):
        for i in range(1, 4):
            ax.annotate("", xy=(i - 0.80, j), xytext=(i - 0.18, j),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16",
                                        color="#0277BD", lw=1.35, alpha=0.88), zorder=2)
    for j in range(1, 4):
        ax.annotate("", xy=(0, j - 0.80), xytext=(0, j - 0.18),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16",
                                    color="#0277BD", lw=1.55), zorder=2)

    # Highlight one Wilson-line path (3,3) -> (0,3) -> (0,0)
    ax.plot([3.0, 0.0, 0.0], [3.0, 3.0, 0.0], color="#E65100", lw=3.2,
            alpha=0.28, solid_capstyle="round", solid_joinstyle="round", zorder=1.5)

    anchor_ang = angles[0, 0]
    for i in range(4):
        for j in range(4):
            is_anchor = (i == 0 and j == 0)
            is_src = (i == 3 and j == 3)
            fc = "#F57C00" if is_anchor else ("#0277BD" if is_src else "#455A64")
            ax.add_patch(Circle((i, j), 0.09 if is_anchor else (0.072 if is_src else 0.05),
                                facecolor=fc, edgecolor="white", lw=0.55, zorder=4))
            draw_color_triad(ax, i, j, anchor_ang, radius=0.23, lw=1.12)

    ax.text(3.05, 3.28, r"site $x$", ha="center", va="bottom", fontsize=7.2,
            color="#01579B", fontweight="bold")
    ax.text(1.40, 3.28, r"tree path $V_x$", ha="center", va="bottom", fontsize=7.2,
            color="#E65100", fontweight="bold")
    ax.text(-0.02, -0.33, r"anchor $x_0(b)$", ha="left", va="top", fontsize=7.2,
            color="#E65100", fontweight="bold")
    ax.text(1.50, -0.74, r"Aligned to $x_0(b)$ via $V_x \in \mathrm{SU}(3)$",
            ha="center", va="top", fontsize=7.3, color="#37474F")
    ax.set_title(r"(b) Lexicographic tree ($x \to y \to z \to t$)", fontsize=8.4, fontweight="bold", pad=6)

    pdf_path = OUT_DIR / "fig_gauge_rice_mechanism.pdf"
    png_path = OUT_DIR / "fig_gauge_rice_mechanism.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
