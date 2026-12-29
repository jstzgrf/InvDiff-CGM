"""Export a compact inference-only checkpoint from a full training checkpoint.

Strips optimizer, scheduler, and GradScaler states, bundles the matched
orthonormal sensing matrix ``phi_matrix`` (~412 KB, FP32) for self-contained
evaluation, and preserves shared tensor storage across reversible module
aliases so FP16 exports stay compact (~220 MB).

Example:
    python scripts/export_clean_weights.py \
        --input outputs/invdiff_cgm/checkpoint_epoch_50.pth \
        --output checkpoints/invdiff_cgm_radiomap3dseer_ep50.pth
"""

import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from invdiff.operators import build_orthogonal_block_operator


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description="Export a compact inference-only InvDiff-CGM checkpoint.")
    parser.add_argument("--input", type=str, required=True, help="Path to source training checkpoint (.pth).")
    parser.add_argument("--output", type=str, required=True, help="Output path for compact inference checkpoint.")
    parser.add_argument("--fp16", action="store_true", help="Cast floating-point model weights to float16 (~220 MB).")
    parser.add_argument("--T", type=int, default=3, help="Diffusion steps T metadata.")
    parser.add_argument("--operator", type=str, default="block_cs", choices=["block_cs", "pixel_mask"])
    parser.add_argument("--block_size", type=int, default=32, help="Orthogonal block size metadata.")
    parser.add_argument("--cs_ratio", type=float, default=0.10, help="Sampling ratio metadata.")
    parser.add_argument("--phi_seed", type=int, default=2025, help="Seed used during training to construct Phi.")
    parser.add_argument("--injector_mode", type=str, default="zero_dc", help="Verified injector_mode metadata.")
    parser.add_argument("--building_type", type=str, default="buildingsWHeight", help="Verified building_type metadata.")
    parser.add_argument("--antenna_type", type=str, default="antennasWHeight", help="Verified antenna_type metadata.")
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt = torch.load(args.input, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        raw_sd = ckpt["model_state_dict"]
        epoch = int(ckpt.get("epoch", 50))
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_sd = ckpt["state_dict"]
        epoch = int(ckpt.get("epoch", 50))
    elif isinstance(ckpt, dict):
        raw_sd = ckpt
        epoch = 50
    else:
        raise TypeError(f"Unsupported checkpoint format: {type(ckpt)}")

    # Strip any DDP / torch.compile prefix
    for prefix in ("module._orig_mod.", "_orig_mod.module.", "module.", "_orig_mod."):
        if raw_sd and all(k.startswith(prefix) for k in raw_sd.keys()):
            raw_sd = {k[len(prefix):]: v for k, v in raw_sd.items()}
            break

    # Preserve shared tensor storage across aliased RevModule keys
    clean_sd = {}
    converted_cache = {}
    for k, v in raw_sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        cache_key = (v.data_ptr(), tuple(v.shape), tuple(v.stride()), v.storage_offset())
        if cache_key in converted_cache:
            clean_sd[k] = converted_cache[cache_key]
            continue
        t = v.detach().cpu()
        if args.fp16 and t.is_floating_point():
            t = t.half()
        converted_cache[cache_key] = t
        clean_sd[k] = t

    payload = {
        "paper": "InvDiff-CGM: Invertible Diffusion for Low-Memory Channel Gain Map Construction in Wireless Communication Networks",
        "venue": "IEEE Communications Letters, vol. 30, pp. 1681-1685, 2026",
        "doi": "10.1109/LCOMM.2026.3683894",
        "arxiv": "2604.11255",
        "epoch": epoch,
        "T": args.T,
        "operator": args.operator,
        "block_size": args.block_size,
        "cs_ratio": args.cs_ratio,
        "cond_channels": 2,
        "injector_mode": args.injector_mode,
        "building_type": args.building_type,
        "antenna_type": args.antenna_type,
        "dtype": "float16" if args.fp16 else "float32",
        "model_state_dict": clean_sd,
    }

    # Bundle exact orthonormal sensing matrix Phi (FP32, ~412 KB) for self-contained inference
    if args.operator == "block_cs":
        if isinstance(ckpt, dict) and isinstance(ckpt.get("phi_matrix"), torch.Tensor):
            phi_cpu = ckpt["phi_matrix"].detach().cpu().float()
        else:
            _, _, phi_cpu = build_orthogonal_block_operator(
                block_size=args.block_size,
                cs_ratio=args.cs_ratio,
                patch_size=256,
                seed=args.phi_seed,
                device=torch.device("cpu"),
            )
        payload["phi_matrix"] = phi_cpu

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(payload, args.output)

    in_mb = os.path.getsize(args.input) / (1024 ** 2)
    out_mb = os.path.getsize(args.output) / (1024 ** 2)
    digest = sha256_file(args.output)
    phi_info = f", bundled phi_matrix={tuple(payload['phi_matrix'].shape)}" if "phi_matrix" in payload else ""
    print(f"[OK] Exported {len(clean_sd)} keys ({len(converted_cache)} unique tensors{phi_info}) -> {args.output}")
    print(f"     Size   : {in_mb:.2f} MB -> {out_mb:.2f} MB")
    print(f"     SHA-256: {digest}")


if __name__ == "__main__":
    main()
