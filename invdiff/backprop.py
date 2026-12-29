"""Reversible backpropagation primitives for InvDiff-CGM.

Implements the invertible coupling layer (Eq. 2 in the IEEE Communications
Letters paper) and custom PyTorch autograd function that reconstructs
intermediate activations on the fly during back-propagation, reducing
training-time memory from O(T) to near-constant O(1).
"""

from contextlib import nullcontext
import torch
from torch import nn

# Cross-version AMP compatibility (PyTorch 1.13 through 2.x).
_HAS_NEW_AMP = hasattr(torch, "amp") and hasattr(torch.amp, "custom_fwd")


def amp_autocast(enabled: bool = True, cache_enabled: bool = False):
    """Return a CUDA autocast context manager compatible across PyTorch versions.

    Setting ``cache_enabled=False`` ensures that parameters recomputed inside
    ``RevModule.backward_pass`` do not reuse detached FP16 weights cached during
    the ``no_grad`` forward pass.
    """
    if not enabled or not torch.cuda.is_available():
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(
            "cuda", enabled=True, cache_enabled=cache_enabled
        )
    return torch.cuda.amp.autocast(enabled=True, cache_enabled=cache_enabled)


def _custom_fwd(fn):
    if _HAS_NEW_AMP:
        return torch.amp.custom_fwd(fn, device_type="cuda")
    return torch.cuda.amp.custom_fwd(fn)


def _custom_bwd(fn):
    if _HAS_NEW_AMP:
        return torch.amp.custom_bwd(fn, device_type="cuda")
    return torch.cuda.amp.custom_bwd(fn)


class RevModule(nn.Module):
    """Invertible coupling wrapper for a diffusion step or U-Net submodule.

    Forward coupling rule (Eq. 2):
        y1 = (1 - v) * F(x1) + v * x2
        y2 = x1

    Inverse reconstruction during back-propagation:
        x1 = y2
        x2 = (y1 - (1 - v) * F(x1)) / v
    """

    def __init__(self, body: nn.Module = None, v: float = 0.5):
        super().__init__()
        if body is not None:
            self.body = body
        self.v = nn.Parameter(torch.tensor([v], dtype=torch.float32))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        return (1.0 - self.v) * self.body(x1) + self.v * x2, x1

    def backward_pass(
        self,
        y1: torch.Tensor,
        y2: torch.Tensor,
        dy1: torch.Tensor,
        dy2: torch.Tensor,
    ):
        """Reconstruct inputs from outputs and back-propagate gradients."""
        with torch.no_grad():
            x1 = y2.detach()
            del y2

        with torch.enable_grad():
            x1.requires_grad_(True)
            f_body = self.body(x1)
            f_scaled = (1.0 - self.v) * f_body
            # retain_graph=True is required when outer Step modules share
            # alpha_bar or skip tensors across multiple reversible stages.
            f_scaled.backward(dy1, retain_graph=True)

        with torch.no_grad():
            dx1 = x1.grad + dy2 if x1.grad is not None else dy2
            if x1.grad is not None:
                del x1.grad
            del dy2

            v_val = self.v
            dx2 = v_val * dy1
            x2 = (y1 - f_scaled.detach()) / v_val
            del y1, f_scaled, f_body

            if v_val.requires_grad:
                # Note: (1 - v) * f_body already accumulated -(f_body * dy1)
                # into v.grad during f_scaled.backward(dy1); add the v * x2 term.
                dv_x2 = (x2 * dy1).sum().reshape_as(v_val)
                if v_val.grad is None:
                    v_val.grad = dv_x2.to(v_val.dtype)
                else:
                    v_val.grad.add_(dv_x2.to(v_val.dtype))

            del dy1

        return x1.detach(), x2.detach(), dx1, dx2


class RevBackProp(torch.autograd.Function):
    """Custom autograd controller executing O(1)-memory reversible backprop."""

    @staticmethod
    @_custom_fwd
    def forward(ctx, x: torch.Tensor, layers: nn.ModuleList):
        x1, x2 = x.chunk(2, dim=1)
        for layer in layers:
            x1, x2 = layer(x1, x2)
        y = torch.cat([x1, x2], dim=1)
        ctx.layers = layers
        ctx.save_for_backward(x1.detach(), x2.detach())
        return y

    @staticmethod
    @_custom_bwd
    def backward(ctx, dy: torch.Tensor):
        y1_out, y2_out = ctx.saved_tensors
        dy1, dy2 = dy.chunk(2, dim=1)

        for layer in reversed(ctx.layers):
            y1_out, y2_out, dy1, dy2 = layer.backward_pass(
                y1_out, y2_out, dy1, dy2
            )

        dx = torch.cat([dy1, dy2], dim=1)
        return dx, None


def run_reversible_sequence(
    x: torch.Tensor, layers: nn.ModuleList, invertible: bool = True
) -> torch.Tensor:
    """Execute a sequence of ``RevModule`` layers with or without reversible backprop.

    When ``invertible=True``, uses ``RevBackProp`` so intermediate activations
    are discarded and recomputed on demand during back-propagation.
    When ``invertible=False``, uses standard PyTorch autograd (caching all
    intermediate activations), enabling the non-invertible memory baseline
    reported in Table II of the paper.
    """
    if invertible:
        return RevBackProp.apply(x, layers)

    x1, x2 = x.chunk(2, dim=1)
    for layer in layers:
        x1, x2 = layer(x1, x2)
    return torch.cat([x1, x2], dim=1)
