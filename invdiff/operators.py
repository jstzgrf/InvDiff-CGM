"""Sampling operators A and adjoint operators A^T for InvDiff-CGM.

Implements:
  1. Orthogonal block-based sampling operator (``block_cs``, default):
     Uses an orthonormal measurement matrix Phi of shape (B^2, q) with
     q = ceil(cs_ratio * B^2) satisfying Phi^T Phi = I_q (hence A A^T = I,
     A^T = A^dagger as in Section III-B-2, Eq. 5 of the paper).
  2. Point-wise random pixel mask operator (``pixel_mask``):
     Binary random observation mask with sampling probability ``cs_ratio``.
"""

import math
from typing import Callable, Optional, Tuple

import torch


def build_block_operator_from_matrix(
    phi_block: torch.Tensor,
    block_size: int = 32,
    patch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor], torch.Tensor]:
    """Build ``(A_op, AT_op, Phi)`` from a precomputed orthonormal matrix ``phi_block``."""
    if patch_size % block_size != 0:
        raise ValueError(f"patch_size ({patch_size}) must be divisible by block_size ({block_size}).")
    n_pixels = block_size * block_size
    if phi_block.ndim != 2 or phi_block.shape[0] != n_pixels:
        raise ValueError(
            f"Expected phi_block of shape ({n_pixels}, q), got {tuple(phi_block.shape)}."
        )

    phi_dev = phi_block.to(device=device, dtype=torch.float32).contiguous()
    phi_t = phi_dev.t().contiguous()
    blk_h = patch_size // block_size
    blk_w = patch_size // block_size

    def A_op(z: torch.Tensor) -> torch.Tensor:
        bsz = z.size(0)
        z_unfold = z.unfold(2, block_size, block_size).unfold(3, block_size, block_size)
        z_vec = z_unfold.permute(0, 2, 3, 1, 4, 5).contiguous().reshape(bsz, blk_h * blk_w, n_pixels)
        return z_vec @ phi_dev.to(dtype=z_vec.dtype)

    def AT_op(y: torch.Tensor) -> torch.Tensor:
        bsz = y.size(0)
        x_vec = y @ phi_t.to(dtype=y.dtype)
        x_blk = x_vec.reshape(bsz, blk_h, blk_w, 1, block_size, block_size)
        return x_blk.permute(0, 3, 1, 4, 2, 5).contiguous().reshape(bsz, 1, patch_size, patch_size)

    return A_op, AT_op, phi_dev


def build_orthogonal_block_operator(
    block_size: int = 32,
    cs_ratio: float = 0.10,
    patch_size: int = 256,
    seed: int = 2025,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor], torch.Tensor]:
    """Generate a deterministic orthonormal block sensing matrix via CPU SVD."""
    if patch_size % block_size != 0:
        raise ValueError(f"patch_size ({patch_size}) must be divisible by block_size ({block_size}).")

    n_pixels = block_size * block_size
    q_meas = int(math.ceil(cs_ratio * n_pixels))

    rng_state = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        init_cpu = torch.randn(n_pixels, n_pixels, device="cpu")
        u_mat, _, vh_mat = torch.linalg.svd(init_cpu)
        phi_block = (u_mat @ vh_mat.mH)[:, :q_meas].to(dtype=torch.float32).contiguous()
    finally:
        torch.set_rng_state(rng_state)

    return build_block_operator_from_matrix(
        phi_block, block_size=block_size, patch_size=patch_size, device=device
    )


def build_pixel_mask_operator(
    shape: Tuple[int, ...],
    cs_ratio: float = 0.10,
    device: torch.device = torch.device("cpu"),
    generator: Optional[torch.Generator] = None,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor], torch.Tensor]:
    """Build point-wise random binary mask sampling operators ``(A, AT, mask)``."""
    mask = (torch.rand(shape, device=device, generator=generator) < cs_ratio).to(dtype=torch.float32)

    def A_op(z: torch.Tensor) -> torch.Tensor:
        return z * mask

    def AT_op(y: torch.Tensor) -> torch.Tensor:
        return y * mask

    return A_op, AT_op, mask
