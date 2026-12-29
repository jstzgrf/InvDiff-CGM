"""Evaluation metrics for Channel Gain Map (CGM) construction.

Implements PSNR, SSIM, NMSE, and RMSE matching Section IV of the
IEEE Communications Letters paper, computed in float64 to prevent overflow.
"""

import math
from typing import Dict
import numpy as np
from skimage.metrics import structural_similarity as _skimage_ssim


def _to_float64(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64)


def calculate_mse(img_true: np.ndarray, img_pred: np.ndarray) -> float:
    """Mean squared error between ground-truth and reconstructed CGMs."""
    t = _to_float64(img_true)
    p = _to_float64(img_pred)
    return float(np.mean((t - p) ** 2))


def calculate_rmse(img_true: np.ndarray, img_pred: np.ndarray) -> float:
    """Root mean squared error: sqrt(MSE)."""
    return math.sqrt(calculate_mse(img_true, img_pred))


def calculate_nmse(
    img_true: np.ndarray, img_pred: np.ndarray, eps: float = 1e-10
) -> float:
    """Normalized mean squared error: ||X_hat - X||_F^2 / ||X||_F^2."""
    t = _to_float64(img_true)
    p = _to_float64(img_pred)
    mse = float(np.mean((t - p) ** 2))
    energy = float(np.mean(t ** 2))
    return mse / (energy + eps)


def calculate_psnr(
    img_true: np.ndarray, img_pred: np.ndarray, data_range: float = 1.0
) -> float:
    """Peak signal-to-noise ratio (dB): 10 * log10(data_range^2 / MSE)."""
    mse = calculate_mse(img_true, img_pred)
    if mse <= 0.0:
        return 100.0
    return 10.0 * math.log10((data_range ** 2) / mse)


def calculate_ssim(
    img_true: np.ndarray, img_pred: np.ndarray, data_range: float = 1.0
) -> float:
    """Structural similarity index measure (SSIM)."""
    t = _to_float64(img_true)
    p = _to_float64(img_pred)
    return float(_skimage_ssim(t, p, data_range=data_range))


def evaluate_prediction(
    img_true: np.ndarray, img_pred: np.ndarray, data_range: float = 1.0
) -> Dict[str, float]:
    """Compute PSNR (dB), SSIM, NMSE, and RMSE on a single 2D CGM pair.

    Inputs should be normalized to ``[0, 1]`` when ``data_range=1.0`` (default,
    matching the scale of Table I in the paper where RMSE ≈ 0.0123 and
    PSNR ≈ 38.02 dB).
    """
    t = _to_float64(img_true)
    p = np.clip(_to_float64(img_pred), 0.0, data_range)
    mse = float(np.mean((t - p) ** 2))
    rmse = math.sqrt(mse)
    nmse = mse / (float(np.mean(t ** 2)) + 1e-10)
    psnr_val = 100.0 if mse <= 0.0 else 10.0 * math.log10((data_range ** 2) / mse)
    ssim_val = float(_skimage_ssim(t, p, data_range=data_range))
    return {
        "psnr": psnr_val,
        "ssim": ssim_val,
        "nmse": nmse,
        "rmse": rmse,
    }
