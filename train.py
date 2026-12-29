"""Training script for InvDiff-CGM on RadioMap3DSeer.

Reproduces the training configuration described in Section IV of:
    R. Gao et al., "Invertible Diffusion for Low-Memory Channel Gain Map
    Construction in Wireless Communication Networks," IEEE Communications
    Letters, vol. 30, pp. 1681-1685, 2026.

Default hyperparameters:
  - Backbone: Pruned Stable Diffusion v1.5 U-Net (conv_in: 4 -> 12)
  - Steps: T = 3 invertible diffusion iterations
  - Sampling operator: Orthogonal block operator (block_size=32, cs_ratio=0.10, seed=2025)
  - Optimizer: Adam (lr = 1e-4), MultiStepLR (milestones = [25, 38], gamma = 0.1)
  - Loss: L1 loss, gradient clipping = 1.0, AMP enabled
  - Batch size: 4, Epochs: 50
"""

import argparse
import logging
import os
import random
import sys
import time

import numpy as np
import torch
from torch import nn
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
from invdiff.backprop import amp_autocast


def parse_args():
    parser = argparse.ArgumentParser(description="Train InvDiff-CGM on RadioMap3DSeer")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to extracted RadioMap3DSeer root directory.")
    parser.add_argument(
        "--sd_model_path",
        type=str,
        default="stable-diffusion-v1-5/stable-diffusion-v1-5",
        help="Hugging Face repo ID or local path to Stable Diffusion v1.5 (or its unet/ folder).",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/invdiff_cgm", help="Directory for checkpoints and logs.")
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint path to resume training.")

    # Model & operator options
    parser.add_argument("--T", type=int, default=3, help="Number of invertible diffusion steps.")
    parser.add_argument("--operator", type=str, default="block_cs", choices=["block_cs", "pixel_mask"])
    parser.add_argument("--cs_ratio", type=float, default=0.10, help="Measurement / sampling ratio.")
    parser.add_argument("--block_size", type=int, default=32, help="Block size for orthogonal block_cs operator.")
    parser.add_argument("--phi_seed", type=int, default=2025, help="CPU RNG seed for orthogonal Phi matrix.")
    parser.add_argument("--injector_mode", type=str, default="zero_dc", choices=["zero_dc", "dc", "prior"])
    parser.add_argument("--no_invertible", action="store_true", help="Disable invertible backprop (O(T) memory baseline).")
    parser.add_argument("--no_injector", action="store_true", help="Disable multi-scale injectors (Fig. 3 ablation).")

    # Dataset options
    parser.add_argument("--building_type", type=str, default="buildingsWHeight", choices=["buildingsWHeight", "buildings_complete"])
    parser.add_argument("--antenna_type", type=str, default="antennasWHeight", choices=["antennasWHeight", "antennas"])
    parser.add_argument("--train_maps", type=int, nargs=2, default=[0, 499], metavar=("START", "END"))
    parser.add_argument("--val_maps", type=int, nargs=2, default=[500, 599], metavar=("START", "END"))
    parser.add_argument("--val_samples", type=int, default=200, help="Number of validation maps evaluated per epoch.")

    # Optimization
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--milestones", type=int, nargs="+", default=[25, 38])
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--disable_amp", action="store_true", help="Disable automatic mixed precision.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_interval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2025)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger()
    logger.handlers = []
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(os.path.join(output_dir, "train.log"), mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def validate(model, val_loader, device, args, block_ops=None):
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    use_amp = (not args.disable_amp) and (device.type == "cuda")

    psnrs, ssims, nmses, rmses = [], [], [], []
    for cond, target in val_loader:
        cond = cond.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if args.operator == "block_cs":
            A_op, AT_op = block_ops
        else:
            A_op, AT_op, _ = build_pixel_mask_operator(
                target.shape, cs_ratio=args.cs_ratio, device=device, generator=gen
            )

        y = A_op(target)
        pred = model(y, A_op, AT_op, cond, use_amp=use_amp)

        pred_np = pred[:, 0].float().clamp(0.0, 1.0).cpu().numpy()
        tgt_np = target[:, 0].float().cpu().numpy()
        for p, t in zip(pred_np, tgt_np):
            m = evaluate_prediction(t, p, data_range=1.0)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            nmses.append(m["nmse"])
            rmses.append(m["rmse"])

    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "nmse": float(np.mean(nmses)),
        "rmse": float(np.mean(rmses)),
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    setup_logger(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.disable_amp) and (device.type == "cuda")
    use_invertible = not args.no_invertible
    use_injector = not args.no_injector
    dc_mode = "per_step" if use_injector else "final_only"

    logging.info(
        "Device: %s | AMP: %s | Invertible: %s | Operator: %s | Injector: %s (%s)",
        device, use_amp, use_invertible, args.operator, use_injector, args.injector_mode,
    )

    block_ops = None
    phi_cpu = None
    if args.operator == "block_cs":
        A_blk, AT_blk, phi = build_orthogonal_block_operator(
            block_size=args.block_size,
            cs_ratio=args.cs_ratio,
            patch_size=256,
            seed=args.phi_seed,
            device=device,
        )
        block_ops = (A_blk, AT_blk)
        phi_cpu = phi.detach().cpu()
        logging.info("Orthogonal block operator ready: Phi shape=%s (seed=%d)", tuple(phi.shape), args.phi_seed)

    unet_base = load_pretrained_sd_unet(args.sd_model_path, random_init=False)
    model = InvDiffCGM(
        T=args.T,
        unet_pretrained=unet_base,
        cond_channels=2,
        use_invertible=use_invertible,
        use_injector=use_injector,
        injector_mode=args.injector_mode,
        dc_mode=dc_mode,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    logging.info("Model initialized: %.2f M parameters.", total_params / 1e6)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.milestones, gamma=args.gamma
    )
    scaler = make_grad_scaler(enabled=use_amp)
    criterion = nn.L1Loss()

    start_epoch = 1
    best_psnr = -1.0
    if args.resume:
        n_loaded, meta = load_state_dict_strict(model, args.resume, map_location=device)
        logging.info("Resumed model weights (%d tensors) from %s", n_loaded, args.resume)
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if isinstance(ckpt, dict):
            if args.operator == "block_cs" and isinstance(ckpt.get("phi_matrix"), torch.Tensor):
                A_blk, AT_blk, phi = build_block_operator_from_matrix(
                    ckpt["phi_matrix"], block_size=args.block_size, patch_size=256, device=device
                )
                block_ops = (A_blk, AT_blk)
                phi_cpu = phi.detach().cpu()
                logging.info("Restored bundled phi_matrix=%s from resumed checkpoint.", tuple(phi.shape))
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            if "epoch" in ckpt:
                start_epoch = int(ckpt["epoch"]) + 1
            if "best_psnr" in ckpt:
                best_psnr = float(ckpt["best_psnr"])

    train_dataset = RadioMap3DSeerDataset(
        root_dir=args.data_dir,
        split="train",
        map_range=tuple(args.train_maps),
        building_type=args.building_type,
        antenna_type=args.antenna_type,
        augment=True,
    )
    val_dataset = RadioMap3DSeerDataset(
        root_dir=args.data_dir,
        split="val",
        map_range=tuple(args.val_maps),
        building_type=args.building_type,
        antenna_type=args.antenna_type,
        augment=False,
        max_samples=args.val_samples,
    )
    logging.info("Dataset ready: train=%d, val=%d", len(train_dataset), len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 4),
        pin_memory=(device.type == "cuda"),
    )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}", leave=False)
        for step_idx, (cond, target) in enumerate(pbar, start=1):
            cond = cond.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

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
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            if step_idx % 50 == 0 or step_idx == len(train_loader):
                pbar.set_postfix(
                    loss=f"{running_loss / step_idx:.5f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                )

        scheduler.step()
        elapsed = time.perf_counter() - t0
        avg_loss = running_loss / max(len(train_loader), 1)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

        val_metrics = validate(model, val_loader, device, args, block_ops=block_ops)
        logging.info(
            "Epoch %02d/%02d | L1=%.5f | Val PSNR=%.2f dB | SSIM=%.4f | NMSE=%.5f | RMSE=%.4f | PeakVRAM=%.2f GB | Time=%.1fs",
            epoch, args.epochs, avg_loss,
            val_metrics["psnr"], val_metrics["ssim"], val_metrics["nmse"], val_metrics["rmse"],
            peak_gb, elapsed,
        )

        if val_metrics["psnr"] > best_psnr:
            best_psnr = val_metrics["psnr"]
            best_payload = {
                "epoch": epoch,
                "T": args.T,
                "operator": args.operator,
                "block_size": args.block_size,
                "cs_ratio": args.cs_ratio,
                "injector_mode": args.injector_mode,
                "building_type": args.building_type,
                "antenna_type": args.antenna_type,
                "val_metrics": val_metrics,
                "model_state_dict": model.state_dict(),
            }
            if phi_cpu is not None:
                best_payload["phi_matrix"] = phi_cpu
            torch.save(best_payload, os.path.join(args.output_dir, "best_weights.pth"))

        if epoch % args.save_interval == 0 or epoch == args.epochs:
            ckpt_payload = {
                "epoch": epoch,
                "T": args.T,
                "operator": args.operator,
                "block_size": args.block_size,
                "cs_ratio": args.cs_ratio,
                "best_psnr": best_psnr,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            }
            if phi_cpu is not None:
                ckpt_payload["phi_matrix"] = phi_cpu
            torch.save(ckpt_payload, os.path.join(args.output_dir, f"checkpoint_epoch_{epoch:02d}.pth"))

    logging.info("Training complete. Best validation PSNR: %.2f dB", best_psnr)


if __name__ == "__main__":
    main()
