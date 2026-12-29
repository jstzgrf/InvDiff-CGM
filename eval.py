"""Evaluation script for InvDiff-CGM on the RadioMap3DSeer test set.

Reproduces Table I metrics (PSNR, SSIM, NMSE, RMSE) on test maps 600-700
using the deterministic orthogonal block sampling operator (block_size=32,
cs_ratio=0.10, seed=2025) and optionally exports qualitative visualizations
matching Fig. 2 and Fig. 3 of the paper.
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate InvDiff-CGM on RadioMap3DSeer")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to extracted RadioMap3DSeer root directory.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained InvDiff-CGM checkpoint (.pth).")
    parser.add_argument("--output_dir", type=str, default="outputs/eval", help="Directory for JSON metrics and visual samples.")
    parser.add_argument("--T", type=int, default=3, help="Number of diffusion steps (must match checkpoint).")
    parser.add_argument("--operator", type=str, default="block_cs", choices=["block_cs", "pixel_mask"])
    parser.add_argument("--cs_ratio", type=float, default=0.10, help="Sampling ratio (default: 0.10 = 10%).")
    parser.add_argument("--block_size", type=int, default=32, help="Block size for orthogonal block_cs operator.")
    parser.add_argument("--phi_seed", type=int, default=2025, help="CPU RNG seed for orthogonal Phi matrix.")
    parser.add_argument("--injector_mode", type=str, default="zero_dc", choices=["zero_dc", "dc", "prior"])
    parser.add_argument("--no_injector", action="store_true", help="Disable injectors (Fig. 3 ablation).")
    parser.add_argument("--building_type", type=str, default="buildingsWHeight", choices=["buildingsWHeight", "buildings_complete"])
    parser.add_argument("--antenna_type", type=str, default="antennasWHeight", choices=["antennasWHeight", "antennas"])
    parser.add_argument("--test_maps", type=int, nargs=2, default=[600, 700], metavar=("START", "END"))
    parser.add_argument("--max_samples", type=int, default=0, help="Evaluate at most N test samples (0 = all).")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_vis", type=int, default=8, help="Number of qualitative PNG panels to save.")
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def save_qualitative_panel(
    out_path: str,
    sample_id: str,
    building: np.ndarray,
    aty_vis: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    metrics: dict,
):
    err = np.abs(pred - gt)
    cmap_jet = plt.cm.jet.copy()
    cmap_jet.set_bad(color="black")

    pred_masked = pred.copy()
    gt_masked = gt.copy()
    pred_masked[building > 0] = np.nan
    gt_masked[building > 0] = np.nan

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), dpi=180)
    titles = [
        f"Building ({sample_id})",
        "Back-Projection A^T(Y)",
        f"InvDiff-CGM\nPSNR={metrics['psnr']:.2f} dB",
        "Ground Truth",
        f"Abs Error\nRMSE={metrics['rmse']:.4f}",
    ]
    panels = [
        (building, "gray", 0.0, 1.0),
        (np.clip(aty_vis, 0.0, 1.0), "jet", 0.0, 1.0),
        (pred_masked, cmap_jet, 0.0, 1.0),
        (gt_masked, cmap_jet, 0.0, 1.0),
        (err, "inferno", 0.0, 0.15),
    ]
    for ax, title, (img, cmap, vmin, vmax) in zip(axes, titles, panels):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    vis_dir = os.path.join(args.output_dir, "visuals")
    if args.num_vis > 0:
        os.makedirs(vis_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.disable_amp) and (device.type == "cuda")
    use_injector = not args.no_injector
    dc_mode = "per_step" if use_injector else "final_only"

    # Instantiate architecture from config (checkpoint provides all weights, no HF download needed!)
    unet_arch = load_pretrained_sd_unet(random_init=True)
    model = InvDiffCGM(
        T=args.T,
        unet_pretrained=unet_arch,
        cond_channels=2,
        use_invertible=True,
        use_injector=use_injector,
        injector_mode=args.injector_mode,
        dc_mode=dc_mode,
    ).to(device)

    n_loaded, meta = load_state_dict_strict(model, args.checkpoint, map_location=device)
    model.eval()
    print(f"[OK] Strictly loaded {n_loaded} tensors from {args.checkpoint}")

    block_ops = None
    phi_source = "bundled_checkpoint"
    if args.operator == "block_cs":
        bundled_phi = meta.get("phi_matrix") if isinstance(meta, dict) else None
        if isinstance(bundled_phi, torch.Tensor):
            A_blk, AT_blk, phi = build_block_operator_from_matrix(
                bundled_phi, block_size=args.block_size, patch_size=256, device=device
            )
            print(f"[OK] Loaded bundled orthogonal sensing matrix Phi={tuple(phi.shape)} from checkpoint.")
        else:
            phi_source = f"generated_seed_{args.phi_seed}"
            A_blk, AT_blk, phi = build_orthogonal_block_operator(
                block_size=args.block_size,
                cs_ratio=args.cs_ratio,
                patch_size=256,
                seed=args.phi_seed,
                device=device,
            )
            print(f"[OK] Generated orthogonal sensing matrix Phi={tuple(phi.shape)} (seed={args.phi_seed}).")
        block_ops = (A_blk, AT_blk)

    dataset = RadioMap3DSeerDataset(
        root_dir=args.data_dir,
        split="test",
        map_range=tuple(args.test_maps),
        building_type=args.building_type,
        antenna_type=args.antenna_type,
        augment=False,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        return_meta=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    psnrs, ssims, nmses, rmses = [], [], [], []
    saved_vis = 0
    total_infer_s = 0.0
    total_maps = 0

    for cond, target, sample_ids in tqdm(loader, desc="Evaluating RadioMap3DSeer"):
        cond = cond.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if args.operator == "block_cs":
            A_op, AT_op = block_ops
        else:
            A_op, AT_op, _ = build_pixel_mask_operator(
                target.shape, cs_ratio=args.cs_ratio, device=device, generator=gen
            )

        y = A_op(target)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model(y, A_op, AT_op, cond, use_amp=use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_s += time.perf_counter() - t0
        total_maps += target.shape[0]

        pred_np = pred[:, 0].float().clamp(0.0, 1.0).cpu().numpy()
        gt_np = target[:, 0].float().cpu().numpy()
        bld_np = cond[:, 0].float().cpu().numpy()
        aty_np = AT_op(y)[:, 0].float().cpu().numpy() if saved_vis < args.num_vis else None

        for idx in range(target.shape[0]):
            m = evaluate_prediction(gt_np[idx], pred_np[idx], data_range=1.0)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            nmses.append(m["nmse"])
            rmses.append(m["rmse"])

            if saved_vis < args.num_vis:
                save_qualitative_panel(
                    os.path.join(vis_dir, f"sample_{sample_ids[idx]}.png"),
                    sample_ids[idx],
                    bld_np[idx],
                    aty_np[idx],
                    pred_np[idx],
                    gt_np[idx],
                    m,
                )
                saved_vis += 1

    summary = {
        "checkpoint": os.path.basename(args.checkpoint),
        "num_samples": total_maps,
        "T": args.T,
        "operator": args.operator,
        "block_size": args.block_size,
        "phi_source": phi_source if args.operator == "block_cs" else "pixel_mask",
        "cs_ratio": args.cs_ratio,
        "injector_mode": args.injector_mode,
        "use_injector": use_injector,
        "building_type": args.building_type,
        "antenna_type": args.antenna_type,
        "PSNR_dB": round(float(np.mean(psnrs)), 4),
        "SSIM": round(float(np.mean(ssims)), 4),
        "NMSE": round(float(np.mean(nmses)), 6),
        "RMSE": round(float(np.mean(rmses)), 5),
        "latency_s_per_map": round(total_infer_s / max(total_maps, 1), 4),
    }

    print("\n================ Evaluation Summary ================")
    for k, v in summary.items():
        print(f"  {k:20s}: {v}")
    print("====================================================")

    out_json = os.path.join(args.output_dir, "eval_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {out_json}")


if __name__ == "__main__":
    main()
