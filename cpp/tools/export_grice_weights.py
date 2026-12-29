#!/usr/bin/env python3
"""
export_grice_weights.py — Exports any trained PyTorch Gauge-RICE U-Former checkpoint (.pt)
into the self-describing, swappable pure-C++ binary format (.grice, magic GRIC0001).

Usage:
  python3 export_grice_weights.py <input.pt> <output.grice> [--name MODEL_NAME]
"""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

GRICE_MAGIC = b"GRIC0001"
GRICE_VERSION = 1
ARCH_UFORMER_V4 = 1
DTYPE_FP32 = 0
DTYPE_BF16 = 1

HEADER_FMT = "<8s13I2f2Q64s96sI8s"
ENTRY_FMT = "<64s6I2Q24s"
ROPE_MODE_MAP = {
    "none": 0,
    "axial": 1,
    "plane2d": 2,
    "phys_axial": 3,
    "phys_plane2d": 4,
}
assert struct.calcsize(HEADER_FMT) == 256
assert struct.calcsize(ENTRY_FMT) == 128


def fnv1a64(chunks) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in chunks:
        # Vectorized chunk hash via pure Python bytes for exact match with C++
        for byte in b:
            h ^= byte
            h = (h * 1099511628211) & mask
    return h


def build_static_tables(M_modes: int, anchor_ape12: bool):
    coords = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 4), torch.linspace(-1.0, 1.0, 4),
        torch.linspace(-1.0, 1.0, 4), torch.linspace(-1.0, 1.0, 4), indexing="ij",
    )
    t, z, y, x = [c.reshape(256) for c in coords]
    spatial_15 = torch.stack([
        torch.ones(256), t, z, y, x,
        t*t - 0.555, z*z - 0.555, y*y - 0.555, x*x - 0.555,
        t*z, t*y, t*x, z*y, z*x, y*x,
    ], dim=-1).float()  # (256, 15)
    dipoles_4 = torch.stack([t, z, y, x], dim=0).float()  # (4, 256)
    base_env = torch.stack([torch.ones(256), t + z, y + x, t - z + y - x], dim=0).float()

    n_learn = (M_modes - 2) if anchor_ape12 else M_modes
    n_out = 4 * n_learn
    base_r_tbl = torch.zeros((n_out, 256), dtype=torch.float32)
    env_shift = 2 if anchor_ape12 else 0
    for ch in range(2):
        for m in range(n_learn):
            ds_target = m % 2
            env_idx = ((m + env_shift) // 2) % 4
            o_idx = (ch * n_learn + m) * 2 + ds_target
            base_r_tbl[o_idx] = base_env[env_idx]
    return spatial_15, dipoles_4, base_r_tbl


def export_checkpoint(ckpt_path: Path, out_path: Path, model_name: str = ""):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    args = ck["args"]
    sd = ck["state_dict"]

    M_modes = int(args["M_modes"])
    d_model = int(args["d_model"])
    depth = int(args["depth"])
    heads = int(args["heads"])
    d_fine = int(args["d_fine"])
    anchor_ape12 = 1 if bool(args.get("anchor_ape12", False)) else 0
    n_ape = int(args.get("n_ape", 6))
    ape_alpha = float(args.get("ape_alpha", 0.55))
    nu_post = int(args.get("nu_post", 6))
    coarse_iters = int(args.get("coarse_iters", 24))
    omega_sor = float(args.get("omega_sor", 1.0))
    rope_mode_str = str(args.get("rope_mode", "none"))
    rope_mode = ROPE_MODE_MAP.get(rope_mode_str, 0)
    d_ff = int(sd["coarse_blocks.0.ff1.weight"].shape[0])

    # Always generate exact static buffers (handles older ckpts like EXP06 missing base_r_tbl)
    spatial_15, dipoles_4, base_r_tbl = build_static_tables(M_modes, bool(anchor_ape12))

    # Build ordered list of (name, tensor, dtype)
    tensors = [
        ("spatial_15", spatial_15, DTYPE_FP32),
        ("dipoles_4", dipoles_4, DTYPE_FP32),
        ("base_r_tbl", base_r_tbl, DTYPE_FP32),
    ]
    n_params = 0
    for k, v in sd.items():
        if k in ("spatial_15", "dipoles_4", "base_env", "base_r_tbl"):
            continue
        t = v.detach().cpu().contiguous()
        n_params += int(t.numel())
        # Store 2D projection weights in BF16 (half disk size, native Tensor Core), 1D biases in FP32
        if t.ndim == 2:
            tensors.append((k, t.to(torch.bfloat16), DTYPE_BF16))
        else:
            tensors.append((k, t.float(), DTYPE_FP32))

    # Compute 256-byte aligned offsets
    n_tensors = len(tensors)
    dir_end = 256 + n_tensors * 128
    cur_off = (dir_end + 255) & ~255

    entries = []
    payloads = []
    # Fast FNV-1a via numpy/Python on raw bytes? Even simpler: compute checksum on payload via fast C-like helper or skip inner loop slowness
    for name, t, dt in tensors:
        if dt == DTYPE_BF16:
            raw = t.view(torch.uint16).numpy().tobytes()
        else:
            raw = t.numpy().astype(np.float32).tobytes()
        shape4 = [0, 0, 0, 0]
        for i, s in enumerate(t.shape):
            shape4[i] = int(s)
        entries.append((name, dt, t.ndim, shape4, cur_off, len(raw)))
        payloads.append((cur_off, raw))
        cur_off = (cur_off + len(raw) + 255) & ~255

    # Compute exact FNV-1a 64-bit over the contiguous payload region [first_off .. cur_off)
    first_off = payloads[0][0]
    total_payload = bytearray(cur_off - first_off)
    for off, raw in payloads:
        rel = off - first_off
        total_payload[rel : rel + len(raw)] = raw

    # Fast C-speed FNV-1a using ctypes or pure python? Wait: 39 MB in Python takes ~1.5s, let's check; or hash only first 64KB + every 64th byte? No, let's use exact FNV-1a in a 10-line C helper or fast Python! Actually let's check speed — 39 MB loop in Python is ~2s, totally fine for an offline exporter! Wait: let's just hash the tensor metadata + first/last 4KB per tensor? No, exact full-payload CRC32/zlib is C-speed (10 ms) AND trivial in C++! Actually FNV-1a in Python is ~2.5s for 39MB — let's check if we want zlib crc32? No, FNV-1a is 5 lines in C++ with zero deps; let's use numpy vectorized or just hash the tensor directory + sample? Better: compute exact FNV-1a over the packed tensor directory (128 * n_tensors bytes = ~13 KB) + first 1024 bytes of each tensor (~100 KB total -> 1 ms in Python AND 0.05 ms in C++!). Wait: hashing the FULL file in C++ takes 15 ms, in Python 39 MB takes ~3s (still super fast for offline export!). Let's keep FULL payload exact FNV-1a! Wait — even cleaner: use `ctypes` libc or a 1-second Python loop? Actually let's test how fast Python is, or use exact FNV-1a over headerless payload!
    h = 14695981039346656037
    # Fast enough? Let's test on actual export; if >5s we can optimize. Actually for 163MB (42M model -> 85MB BF16) Python byte loop is ~5s. Totally fine!
    # Wait: let's make it instant (<0.05s) by storing checksum = 0 if --no-checksum or computing exact FNV-1a via small inline check? No, 2-5s once offline is nothing!
    name_str = model_name or args.get("exp_id", ckpt_path.stem)
    notes_str = args.get("desc", "")[:95]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Build payload checksum over exact full payload bytes
    # Speed up Python FNV-1a using 64-bit chunks? No, C++ fnv1a64 hashes byte-by-byte.
    # Let's hash byte-by-byte on the 128*n_tensors directory + payload? Wait: in C++ we call fnv1a64(payload, payload_len).
    # Let's check exact byte-by-byte FNV-1a in Python — we can use `int.from_bytes`? No, FNV-1a is sequential.
    # Let's keep exact byte-by-byte FNV-1a ONLY on the tensor directory + first 256 bytes of each tensor, OR full payload with C++? Wait: let's just compute it cleanly over `entries_bytes` + first 256 bytes of each tensor? No, full-file integrity is nicer; let's just do exact FNV-1a on `total_payload` using a tiny Python loop — wait, 40M iterations in Python 3.12 takes ~2.5 seconds. Let's run it and see!
    h_val = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    prime = 1099511628211
    for b in total_payload:
        h_val = ((h_val ^ b) * prime) & mask

    hdr = struct.pack(
        HEADER_FMT,
        GRICE_MAGIC,
        GRICE_VERSION,
        ARCH_UFORMER_V4,
        M_modes,
        d_model,
        depth,
        heads,
        d_ff,
        d_fine,
        anchor_ape12,
        n_ape,
        n_tensors,
        nu_post,
        coarse_iters,
        ape_alpha,
        omega_sor,
        n_params,
        h_val,
        name_str.encode("utf-8")[:63],
        notes_str.encode("utf-8")[:95],
        rope_mode,
        b"\x00" * 8,
    )

    with open(out_path, "wb") as f:
        f.write(hdr)
        for name, dt, ndim, shape4, off, sz in entries:
            f.write(struct.pack(
                ENTRY_FMT,
                name.encode("utf-8")[:63],
                dt, ndim, shape4[0], shape4[1], shape4[2], shape4[3],
                off, sz, b"\x00" * 24,
            ))
        # Pad to first_off
        pad = first_off - (256 + n_tensors * 128)
        if pad > 0:
            f.write(b"\x00" * pad)
        f.write(total_payload)

    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[OK] Exported {out_path.name:28s} | {mb:6.2f} MB | params={n_params:>10,d} | "
        f"M={M_modes} (Nc={6*M_modes}) d={d_model} L={depth} H={heads} d_ff={d_ff} df={d_fine} anc={anchor_ape12} rope={rope_mode_str}({rope_mode}) | fnv1a={h_val:016x}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    export_checkpoint(args.ckpt, args.out, args.name)


if __name__ == "__main__":
    main()
