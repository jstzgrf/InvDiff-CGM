"""GPU memory and runtime profiler reproducing Table II and Section IV-C.

Compares peak training GPU memory (GB) for InvDiff-CGM (invertible) versus the
non-invertible baseline across T in {1, 2, 3}, and measures single-map
inference latency and per-iteration training runtime.

Each trial runs in a fresh isolated Python subprocess so CUDA OOM failures on
the non-invertible baseline never leak memory into subsequent invertible trials.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import torch
from torch import nn

from invdiff import (
    InvDiffCGM,
    build_orthogonal_block_operator,
    load_pretrained_sd_unet,
)
from invdiff.backprop import amp_autocast


def parse_args():
    parser = argparse.ArgumentParser(description="Profile InvDiff-CGM GPU memory and latency (Table II & Sec. IV-C)")
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3], help="Diffusion step counts T to profile.")
    parser.add_argument("--train_batch_size", type=int, default=4, help="Batch size for peak training memory (Table II).")
    parser.add_argument("--iter_batch_size", type=int, default=2, help="Batch size for per-iteration timing (Sec. IV-C).")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--block_size", type=int, default=32)
    parser.add_argument("--cs_ratio", type=float, default=0.10)
    parser.add_argument("--sd_model_path", type=str, default="", help="Optional local/HF SD v1.5 path; omit for instant config init.")
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--output_json", type=str, default="outputs/profile_summary.json")

    # Internal isolated worker flags
    parser.add_argument("--_worker", type=str, default="", choices=["", "train", "infer"], help=argparse.SUPPRESS)
    parser.add_argument("--_T", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--_invertible", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--_bs", type=int, default=4, help=argparse.SUPPRESS)
    return parser.parse_args()


def _make_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _worker_train(args):
    device = torch.device("cuda")
    use_amp = not args.disable_amp
    invertible = bool(args._invertible)
    torch.cuda.reset_peak_memory_stats(device)

    try:
        unet = load_pretrained_sd_unet(args.sd_model_path, random_init=(args.sd_model_path == ""))
        model = InvDiffCGM(T=args._T, unet_pretrained=unet, use_invertible=invertible).to(device)
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scaler = _make_scaler(enabled=use_amp)
        criterion = nn.L1Loss()

        A_op, AT_op, _ = build_orthogonal_block_operator(
            block_size=args.block_size, cs_ratio=args.cs_ratio, patch_size=args.img_size, seed=2025, device=device
        )
        cond = torch.rand(args._bs, 2, args.img_size, args.img_size, device=device)
        target = torch.rand(args._bs, 1, args.img_size, args.img_size, device=device)
        y = A_op(target)

        timings = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with amp_autocast(enabled=use_amp, cache_enabled=False):
                pred = model(y, A_op, AT_op, cond, use_amp=use_amp)
                loss = criterion(pred, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - t0)

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        res = {"status": "ok", "peak_gb": round(peak_gb, 2), "iter_s": round(timings[-1], 3)}
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            res = {"status": "OOM", "peak_gb": None, "iter_s": None}
        else:
            raise
    print("__RESULT__" + json.dumps(res))


@torch.no_grad()
def _worker_infer(args):
    device = torch.device("cuda")
    use_amp = not args.disable_amp
    unet = load_pretrained_sd_unet(args.sd_model_path, random_init=(args.sd_model_path == ""))
    model = InvDiffCGM(T=args._T, unet_pretrained=unet, use_invertible=True).to(device)
    model.eval()

    A_op, AT_op, _ = build_orthogonal_block_operator(
        block_size=args.block_size, cs_ratio=args.cs_ratio, patch_size=args.img_size, seed=2025, device=device
    )
    cond = torch.rand(1, 2, args.img_size, args.img_size, device=device)
    target = torch.rand(1, 1, args.img_size, args.img_size, device=device)
    y = A_op(target)

    for _ in range(5):
        _ = model(y, A_op, AT_op, cond, use_amp=use_amp)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(y, A_op, AT_op, cond, use_amp=use_amp)
    torch.cuda.synchronize()
    avg_s = (time.perf_counter() - t0) / iters
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    res = {"latency_s_per_map": round(avg_s, 4), "peak_infer_gb": round(peak_gb, 2)}
    print("__RESULT__" + json.dumps(res))


def _run_isolated(args, worker_kind: str, T: int, invertible: bool, bs: int):
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--_worker", worker_kind,
        "--_T", str(T),
        "--_invertible", "1" if invertible else "0",
        "--_bs", str(bs),
        "--img_size", str(args.img_size),
        "--block_size", str(args.block_size),
        "--cs_ratio", str(args.cs_ratio),
        "--sd_model_path", args.sd_model_path,
    ]
    if args.disable_amp:
        cmd.append("--disable_amp")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("__RESULT__"):
            return json.loads(line[len("__RESULT__"):])
    if "out of memory" in proc.stderr.lower():
        return {"status": "OOM", "peak_gb": None, "iter_s": None}
    raise RuntimeError(f"Worker failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")


def main():
    args = parse_args()
    if args._worker == "train":
        _worker_train(args)
        return
    if args._worker == "infer":
        _worker_infer(args)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for GPU memory profiling.")

    use_amp = not args.disable_amp
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} ({total_vram_gb:.1f} GB VRAM) | AMP={use_amp} | Isolated Subprocesses")

    table_ii = []
    print(f"\n=== Table II: Peak Training GPU Memory (BS={args.train_batch_size}, {args.img_size}x{args.img_size}) ===")
    print(f"{'T':>3s} | {'Invertible (GB)':>16s} | {'Non-Invertible (GB)':>20s} | {'Memory Reduction':>16s}")
    print("-" * 66)

    for T in args.steps:
        inv_res = _run_isolated(args, "train", T, True, args.train_batch_size)
        non_res = _run_isolated(args, "train", T, False, args.train_batch_size)

        inv_str = f"{inv_res['peak_gb']:.2f}" if inv_res["status"] == "ok" else "OOM"
        non_str = f"{non_res['peak_gb']:.2f}" if non_res["status"] == "ok" else "OOM"
        if inv_res["status"] == "ok" and non_res["status"] == "ok" and non_res["peak_gb"] > 0:
            red = 100.0 * (1.0 - inv_res["peak_gb"] / non_res["peak_gb"])
            red_str = f"{red:.2f}%"
        else:
            red = None
            red_str = "N/A (OOM)"

        print(f"{T:3d} | {inv_str:>16s} | {non_str:>20s} | {red_str:>16s}")
        table_ii.append({
            "T": T,
            "invertible": inv_res,
            "non_invertible": non_res,
            "reduction_pct": round(red, 2) if red is not None else None,
        })

    print(f"\n=== Section IV-C: Runtime Trade-off (T=3, BS={args.iter_batch_size}) ===")
    inv_iter = _run_isolated(args, "train", 3, True, args.iter_batch_size)
    non_iter = _run_isolated(args, "train", 3, False, args.iter_batch_size)
    infer_stats = _run_isolated(args, "infer", 3, True, 1)
    print(f"  Inference latency (BS=1) : {infer_stats['latency_s_per_map']:.4f} s/map (peak {infer_stats['peak_infer_gb']:.2f} GB)")
    print(f"  Train iter (Invertible)  : {inv_iter['iter_s']} s/iter (peak {inv_iter['peak_gb']} GB)")
    print(f"  Train iter (Non-Inv)     : {non_iter['iter_s']} s/iter (peak {non_iter['peak_gb']} GB)")

    out = {
        "gpu": gpu_name,
        "vram_gb": round(total_vram_gb, 2),
        "amp": use_amp,
        "train_batch_size": args.train_batch_size,
        "table_ii": table_ii,
        "runtime_sec_iv_c": {
            "iter_batch_size": args.iter_batch_size,
            "invertible": inv_iter,
            "non_invertible": non_iter,
            "inference": infer_stats,
        },
    }
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved profiling results to {args.output_json}")


if __name__ == "__main__":
    main()
