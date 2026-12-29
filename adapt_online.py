"""Online adaptation benchmark reproducing Section IV-C of the paper.

Fine-tunes a pretrained InvDiff-CGM checkpoint on 50 unseen RadioMap3DSeer test
maps at batch_size=4, measuring pre- and post-adaptation PSNR, wall-clock
adaptation time, and peak GPU memory. Passing ``--no_invertible`` runs the
non-invertible baseline under the same setting to reproduce the OOM failure on
single-GPU edge hardware.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from invdiff import (
    InvDiffCGM,
    RadioMap3DSeerDataset,
    build_block_operator_from_matrix,
    build_orthogonal_block_operator,
    build_pixel_mask_operator,
    evaluate_prediction,
    load_pretrained_sd_unet,
    load_state_dict_strict,
)
from invdiff.backprop import amp_autocast


def parse_args():
    parser = argparse.ArgumentParser(description="Online adaptation of InvDiff-CGM on 50 unseen maps (Sec. IV-C)")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to extracted RadioMap3DSeer root directory.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Pretrained InvDiff-CGM checkpoint (.pth).")
    parser.add_argument("--output_dir", type=str, default="outputs/online_adapt")
    parser.add_argument("--T", type=int, default=3)
    parser.add_argument("--operator", type=str, default="block_cs", choices=["block_cs", "pixel_mask"])
    parser.add_argument("--cs_ratio", type=float, default=0.10)
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--phi_seed", type=int, default=2025)
    parser.add_argument("--num_adapt_maps", type=int, default=50, help="Number of unseen test maps for adaptation.")
    parser.add_argument("--adapt_epochs", type=int, default=10, help="Fine-tuning epochs over the unseen maps.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--injector_mode", type=str, default="zero_dc", choices=["zero_dc", "dc", "prior"])
    parser.add_argument("--building_type", type=str, default="buildingsWHeight")
    parser.add_argument("--antenna_type", type=str, default="antennasWHeight")
    parser.add_argument("--no_invertible", action="store_true", help="Run non-invertible baseline to test OOM boundary.")
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def _make_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def eval_subset(model, loader, device, args, block_ops=None):
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    use_amp = (not args.disable_amp) and (device.type == "cuda")

    psnrs, ssims, nmses, rmses = [], [], [], []
    for cond, target in loader:
        cond, target = cond.to(device), target.to(device)
        if args.operator == "block_cs":
            A_op, AT_op = block_ops
        else:
            A_op, AT_op, _ = build_pixel_mask_operator(
                target.shape, cs_ratio=args.cs_ratio, device=device, generator=gen
            )
        pred = model(A_op(target), A_op, AT_op, cond, use_amp=use_amp)
        for p, t in zip(pred[:, 0].float().clamp(0, 1).cpu().numpy(), target[:, 0].float().cpu().numpy()):
            m = evaluate_prediction(t, p, data_range=1.0)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            nmses.append(m["nmse"])
            rmses.append(m["rmse"])
    return {
        "PSNR_dB": round(float(np.mean(psnrs)), 4),
        "SSIM": round(float(np.mean(ssims)), 4),
        "NMSE": round(float(np.mean(nmses)), 6),
        "RMSE": round(float(np.mean(rmses)), 5),
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.disable_amp) and (device.type == "cuda")
    use_invertible = not args.no_invertible

    unet_arch = load_pretrained_sd_unet(random_init=True)
    model = InvDiffCGM(
        T=args.T,
        unet_pretrained=unet_arch,
        use_invertible=use_invertible,
        injector_mode=args.injector_mode,
    ).to(device)
    _, meta = load_state_dict_strict(model, args.checkpoint, map_location=device)

    block_ops = None
    if args.operator == "block_cs":
        bundled_phi = meta.get("phi_matrix") if isinstance(meta, dict) else None
        if isinstance(bundled_phi, torch.Tensor):
            A_blk, AT_blk, _ = build_block_operator_from_matrix(
                bundled_phi, block_size=args.block_size, patch_size=256, device=device
            )
        else:
            A_blk, AT_blk, _ = build_orthogonal_block_operator(
                block_size=args.block_size, cs_ratio=args.cs_ratio, patch_size=256, seed=args.phi_seed, device=device
            )
        block_ops = (A_blk, AT_blk)

    full_test = RadioMap3DSeerDataset(
        root_dir=args.data_dir,
        split="test",
        building_type=args.building_type,
        antenna_type=args.antenna_type,
        augment=False,
    )
    step = max(1, len(full_test) // args.num_adapt_maps)
    indices = list(range(0, len(full_test), step))[: args.num_adapt_maps]
    subset = Subset(full_test, indices)
    train_loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    eval_loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False)

    before = eval_subset(model, eval_loader, device, args, block_ops=block_ops)
    print(f"[Before Adaptation] PSNR={before['PSNR_dB']:.2f} dB | SSIM={before['SSIM']:.4f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = _make_scaler(enabled=use_amp)
    criterion = nn.L1Loss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    model.train()
    for _ in range(1, args.adapt_epochs + 1):
        for cond, target in train_loader:
            cond, target = cond.to(device), target.to(device)
            if args.operator == "block_cs":
                A_op, AT_op = block_ops
            else:
                A_op, AT_op, _ = build_pixel_mask_operator(
                    target.shape, cs_ratio=args.cs_ratio, device=device
                )
            y = A_op(target)

            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(enabled=use_amp, cache_enabled=False):
                pred = model(y, A_op, AT_op, cond, use_amp=use_amp)
                loss = criterion(pred, target)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    adapt_time_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

    after = eval_subset(model, eval_loader, device, args, block_ops=block_ops)
    print(
        f"[After Adaptation]  PSNR={after['PSNR_dB']:.2f} dB | SSIM={after['SSIM']:.4f} | "
        f"Time={adapt_time_s:.1f}s | PeakVRAM={peak_gb:.2f} GB"
    )

    summary = {
        "invertible": use_invertible,
        "operator": args.operator,
        "num_adapt_maps": len(indices),
        "adapt_epochs": args.adapt_epochs,
        "batch_size": args.batch_size,
        "adapt_time_s": round(adapt_time_s, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "before": before,
        "after": after,
    }
    out_path = os.path.join(args.output_dir, "online_adapt_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {out_path}")


if __name__ == "__main__":
    main()
