"""RadioMap3DSeer dataset loader for InvDiff-CGM.

Supports the public RadioMap3DSeer dataset (Yapar et al., IEEE DataPort,
DOI: 10.21227/0gtx-6v30) with 701 urban city maps x 80 transmitter locations
(56,080 path-loss maps at 3.5 GHz, 256x256 resolution, 1 m^2/pixel).

Expected directory layout under ``root_dir``:
    root_dir/
      gain/                     # 0_0.png .. 700_79.png (256x256 grayscale path-loss)
      png/
        buildingsWHeight/       # 0.png .. 700.png (building height prior C_b)
        buildings_complete/     # 0.png .. 700.png (optional binary buildings)
        antennasWHeight/        # 0_0.png .. 700_79.png (BS location & height c_s)
        antennas/               # 0_0.png .. 700_79.png (optional binary BS map)
"""

import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


DEFAULT_SPLITS: Dict[str, Tuple[int, int]] = {
    "train": (0, 499),   # 500 city maps x 80 Tx = 40,000 samples
    "val": (500, 599),   # 100 city maps x 80 Tx =  8,000 samples
    "test": (600, 700),  # 101 city maps x 80 Tx =  8,080 samples
}


def _resolve_subdir(root_dir: str, candidates: List[str], label: str) -> str:
    for rel in candidates:
        path = os.path.join(root_dir, rel)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(
        f"Could not find {label} directory under '{root_dir}'. "
        f"Checked: {[os.path.join(root_dir, c) for c in candidates]}"
    )


def _load_gray_float(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


class RadioMap3DSeerDataset(Dataset):
    """Scene-disjoint RadioMap3DSeer dataset returning ``(condition, target)``.

    Returns:
        condition: Float32 tensor of shape ``(2, H, W)`` in ``[0, 1]`` where
            channel 0 is the building geometry prior ``C_b`` and channel 1 is
            the transmitter location/height map ``c_s``.
        target: Float32 tensor of shape ``(1, H, W)`` in ``[0, 1]`` representing
            the ground-truth normalized channel gain map ``X``.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        map_range: Optional[Tuple[int, int]] = None,
        building_type: str = "buildingsWHeight",
        antenna_type: str = "antennasWHeight",
        augment: Optional[bool] = None,
        max_samples: Optional[int] = None,
        return_meta: bool = False,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.augment = (split == "train") if augment is None else augment
        self.return_meta = return_meta

        if map_range is None:
            if split not in DEFAULT_SPLITS:
                raise ValueError(
                    f"Unknown split '{split}'. Use one of {list(DEFAULT_SPLITS)} or pass map_range."
                )
            map_start, map_end = DEFAULT_SPLITS[split]
        else:
            map_start, map_end = map_range

        self.gain_dir = _resolve_subdir(root_dir, ["gain", os.path.join("png", "gain")], "gain")
        self.building_dir = _resolve_subdir(
            root_dir,
            [os.path.join("png", building_type), building_type],
            f"building ({building_type})",
        )
        self.antenna_dir = _resolve_subdir(
            root_dir,
            [os.path.join("png", antenna_type), antenna_type],
            f"antenna ({antenna_type})",
        )

        # Pre-cache all building maps in RAM (~701 x 256 x 256 x 4B ≈ 180 MB)
        self.building_cache: Dict[int, torch.Tensor] = {}
        for mid in range(map_start, map_end + 1):
            b_path = os.path.join(self.building_dir, f"{mid}.png")
            if os.path.isfile(b_path):
                self.building_cache[mid] = torch.from_numpy(_load_gray_float(b_path))

        # Index all (map_id, tx_id) pairs belonging to the requested scene range
        self.samples: List[Tuple[int, int, str, str]] = []
        for mid in sorted(self.building_cache.keys()):
            for tx_id in range(80):
                fname = f"{mid}_{tx_id}.png"
                g_path = os.path.join(self.gain_dir, fname)
                a_path = os.path.join(self.antenna_dir, fname)
                if os.path.isfile(g_path) and os.path.isfile(a_path):
                    self.samples.append((mid, tx_id, g_path, a_path))

        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[:max_samples]

        if not self.samples:
            raise RuntimeError(
                f"No aligned RadioMap3DSeer samples found for split='{split}' "
                f"(map_ids {map_start}..{map_end}) in '{root_dir}'."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        mid, tx_id, g_path, a_path = self.samples[idx]

        building = self.building_cache[mid]
        antenna = torch.from_numpy(_load_gray_float(a_path))
        target = torch.from_numpy(_load_gray_float(g_path)).unsqueeze(0)
        condition = torch.stack([building, antenna], dim=0)

        if self.augment:
            if random.random() < 0.5:
                condition = torch.flip(condition, dims=[-1])
                target = torch.flip(target, dims=[-1])
            if random.random() < 0.5:
                condition = torch.flip(condition, dims=[-2])
                target = torch.flip(target, dims=[-2])

        if self.return_meta:
            return condition, target, f"{mid}_{tx_id}"
        return condition, target


def sample_sparse_mask(
    shape: Tuple[int, ...],
    cs_ratio: float = 0.1,
    device: torch.device = torch.device("cpu"),
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Generate a binary random sampling mask A with observation ratio ``cs_ratio``."""
    rand = torch.rand(shape, device=device, generator=generator)
    return (rand < cs_ratio).to(dtype=torch.float32)
