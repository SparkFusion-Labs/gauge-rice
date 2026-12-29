#!/usr/bin/env python3
"""
Non-intrusive manuscript consistency & citation linter for manually written paper/gauge_rice_prd2026.tex.

Checks:
  1. Undefined \\ref{...} labels (e.g. broken Sec.~\\ref{sec:method} -> "Sec. ??").
  2. \\cite{...} or bare arXiv IDs inside \\begin{abstract}...\\end{abstract} (APS/PRD violation).
  3. Undefined \\cite keys, uncited \\bibitem entries, and strict PRD first-appearance \\bibitem order.
  4. Known high-risk empirical/reference regressions tracked against claims_manifest.json.

Exit code:
  0 if zero hard errors; 1 if any hard errors remain (prints actionable line-by-line report).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEX_PATH = REPO_ROOT / "paper" / "gauge_rice_prd2026.tex"
MANIFEST_PATH = REPO_ROOT / "results" / "claims_manifest.json"


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        # Strip unescaped % comments
        m = re.search(r"(?<!\\)%", line)
        out.append(line[: m.start()] if m else line)
    return "\n".join(out)


def find_line(lines: list[str], pattern: str) -> list[int]:
    rx = re.compile(pattern)
    return [i + 1 for i, l in enumerate(lines) if rx.search(l)]


def main() -> int:
    if not TEX_PATH.exists():
        print(f"ERROR: Manuscript not found at {TEX_PATH}", file=sys.stderr)
        return 1

    raw = TEX_PATH.read_text(encoding="utf-8")
    clean = strip_comments(raw)
    lines = clean.splitlines()

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Cross-reference integrity (\ref / \eqref vs \label)
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    for i, line in enumerate(lines, 1):
        for ref in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", line):
            if ref not in labels:
                errors.append(f"[REF] L{i}: Undefined reference '\\ref{{{ref}}}' (no matching \\label).")

    # 2. Abstract hygiene (no \cite, no bare arXiv ID)
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", clean, re.S)
    if abs_m:
        abs_body = abs_m.group(1)
        abs_start_line = clean[: abs_m.start()].count("\n") + 1
        for cite in re.findall(r"\\cite\{([^}]+)\}", abs_body):
            errors.append(
                f"[ABSTRACT] ~L{abs_start_line}: Found '\\cite{{{cite}}}' inside abstract "
                "(violates APS/PRD style and breaks bibliography numbering order)."
            )
        if re.search(r"arXiv:\d{4}\.\d{4,5}", abs_body):
            warnings.append(
                f"[ABSTRACT] ~L{abs_start_line}: Bare arXiv ID inside abstract (discouraged by APS/PRD style)."
            )

    # 3. Bibliography integrity & PRD first-appearance order
    bib_start = clean.find(r"\begin{thebibliography}")
    body_text = clean[:bib_start] if bib_start != -1 else clean
    bib_text = clean[bib_start:] if bib_start != -1 else ""

    bibitems = re.findall(r"\\bibitem\{([^}]+)\}", bib_text)
    bib_set = set(bibitems)

    first_seen_order: list[str] = []
    seen_set: set[str] = set()
    for match in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", body_text):
        for key in [k.strip() for k in match.group(1).split(",") if k.strip()]:
            if key not in bib_set:
                errors.append(f"[BIB] Undefined citation key '\\cite{{{key}}}'.")
            if key not in seen_set:
                seen_set.add(key)
                first_seen_order.append(key)

    for key in bibitems:
        if key not in seen_set:
            warnings.append(f"[BIB] Uncited bibliography entry '\\bibitem{{{key}}}'.")

    # Check PRD first-citation order (excluding abstract cites if already flagged)
    body_no_abs = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body_text, flags=re.S)
    body_order: list[str] = []
    body_seen: set[str] = set()
    for match in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", body_no_abs):
        for key in [k.strip() for k in match.group(1).split(",") if k.strip()]:
            if key in bib_set and key not in body_seen:
                body_seen.add(key)
                body_order.append(key)

    cited_bibitems = [k for k in bibitems if k in body_seen]
    if cited_bibitems != body_order:
        # Identify out-of-order positions
        mismatches = [
            f"pos {idx+1}: bib has '{b}' vs first-cite '{c}'"
            for idx, (b, c) in enumerate(zip(cited_bibitems, body_order))
            if b != c
        ]
        errors.append(
            f"[BIB-ORDER] Bibliography is out of PRD first-citation order ({len(mismatches)} positions differ; "
            f"first 4: {'; '.join(mismatches[:4])})."
        )

    # 4. Known stop-ship claim/citation regression patterns (synced with claims_manifest.json)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    fp4_blocked = not manifest.get("code_inspections", {}).get("fp4_kernel", {}).get(
        "implements_16elem_fp8_microblock_nvfp4", False
    )

    regression_checks: list[tuple[str, str, str, bool]] = [
        (
            "C7-stale-44.9x",
            r"44\.9\\times",
            "Stale 44.9x microbenchmark from earlier synthetic prototype still present.",
            True,
        ),
        (
            "C5-unmeasured-4.8x",
            r"(?<!\d)4\.8\\times|150\\,\s*\\mathrm\{min/traj\}",
            "Unmeasured 64^4 '~150 min/traj (~4.8x)' QUDA EO-CG estimate still cited as headline.",
            True,
        ),
        (
            "C1-tiled-heatbath",
            r"matched heatbath backgrounds at \$48\^4\$ and \$64\^4\$",
            "Standalone 48^4/64^4 configs are tiled copies of one 32^4 config (exp15_large_lattice_bench.cpp), not matched heatbath.",
            True,
        ),
        (
            "H4-physical-mass-intro",
            r"64\^4\$ physical-mass HMC",
            "Stale '64^4 physical-mass HMC' phrasing contradicts near-critical stress-test framing.",
            True,
        ),
        (
            "REF-rouhani-nvfp4",
            r"NVFP4[^.\n]*\\cite\{[^}]*rouhani2023mx",
            "rouhani2023mx defines OCP MXFP4 (block-32 E8M0), NOT Blackwell NVFP4.",
            True,
        ),
        (
            "REF-frommer-gpu",
            r"QUDA.*multigrid[^.\n]*\\cite\{[^}]*frommer2014",
            "frommer2014 is 100% CPU-only (Xeon X5570) and cannot be cited for GPU QUDA-MG speedups.",
            True,
        ),
        (
            "REF-atlas-selfsup",
            r"scientific pretraining in physical domains[^.\n]*\\cite\{[^}]*atlas2026",
            "atlas2026 is VLM-captioned / SfM-posed / depth-supervised view synthesis, not zero-label self-supervised pretraining.",
            True,
        ),
        (
            "REF-lehner-selfsup",
            r"self-supervised[^.\n]*preconditioners[^.\n]*\\cite\{[^}]*lehner2024",
            "lehner2024 Eq. (19) trains on exact inverses D^{-1} v_2, not zero-label self-supervised.",
            True,
        ),
        (
            "REF-sun-dense-kernels",
            r"cannot directly exploit[^.\n]*\\cite\{[^}]*dao2022flash|Fourier operators[^.\n]*\\cite\{[^}]*sun2026",
            "sun2026's best model is a 4-layer 3x3 dense-conv FCN using dense GPU kernels (Footnote 3, p. 12).",
            False,
        ),
    ]
    if fp4_blocked:
        regression_checks.append(
            (
                "C3-fp4-microblock",
                r"micro-block 4-bit \\texttt\{NVFP4\}",
                "CUDA kernel mg_v3_quda_opt_sm121.cu uses E2M1 with fixed global U scale + per-block-column P scale, not 16-element micro-block NVFP4.",
                True,
            )
        )

    for tag, pat, msg, is_err in regression_checks:
        hits = find_line(lines, pat)
        for ln in hits:
            entry = f"[{tag}] L{ln}: {msg}"
            if is_err:
                errors.append(entry)
            else:
                warnings.append(entry)

    print(f"=== Paper Lint Report: {TEX_PATH.relative_to(REPO_ROOT)} ===")
    print(f"Labels: {len(labels)} | Bibitems: {len(bibitems)} | Hard errors: {len(errors)} | Warnings: {len(warnings)}")
    if errors:
        print("\nHARD ERRORS (must fix before PRD submission):")
        for e in errors:
            print(f"  - {e}")
    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")
    if not errors:
        print("\nPASS: Zero hard errors detected.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
