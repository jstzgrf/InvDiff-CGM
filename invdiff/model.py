"""InvDiff-CGM model architecture.

Implements the dual-invertible diffusion framework proposed in:
    R. Gao, S. Li, J. Wang, Q. Zhu, and S. Sun, "Invertible Diffusion for
    Low-Memory Channel Gain Map Construction in Wireless Communication
    Networks," IEEE Communications Letters, vol. 30, pp. 1681-1685, 2026.

Key components:
  1. Multi-step Invertible Iterative Sampler (`Step` + `RevBackProp`, Eq. 2-6).
  2. Prior-Informed Invertible U-Net Noise Estimator (pruned 2-down / 2-up
     Stable Diffusion v1.5 U-Net with `conv_in` expanded from 4 -> 12 channels
     to ingest 2-channel environmental priors C = (C_b, c_s)).
  3. Multi-Scale Prior-Informed Injector (`Injector`, Eq. 7).

State-dict keys match the published pretrained checkpoint 1-to-1 (1,035 keys,
581 unique parameter tensors, ~115.30M total parameters) for strict loading.
"""

from dataclasses import dataclass
import logging
import os
import types
from typing import Callable, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .backprop import RevModule, amp_autocast, run_reversible_sequence
from .forward import (
    down_block_sd15_forward,
    resnet_block_sd15_forward,
    transformer_2d_sd15_forward,
    unet_sd15_forward,
    up_block_sd15_forward,
)


@dataclass
class _RuntimeContext:
    """Mutable per-forward context shared across reversible steps and injectors."""

    y: Optional[torch.Tensor] = None
    A: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    AT: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    ATy: Optional[torch.Tensor] = None
    unet: Optional[nn.Module] = None
    alpha_bar: Optional[torch.Tensor] = None
    condition: Optional[torch.Tensor] = None
    t: int = 0
    use_amp: bool = True
    amp_cache_enabled: bool = False
    use_injector: bool = True
    injector_mode: str = "zero_dc"
    use_step_dc: bool = True


_CTX = _RuntimeContext()


SD15_UNET_CONFIG = {
    "act_fn": "silu",
    "attention_head_dim": 8,
    "block_out_channels": [320, 640, 1280, 1280],
    "center_input_sample": False,
    "cross_attention_dim": 768,
    "down_block_types": [
        "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D",
        "CrossAttnDownBlock2D",
        "DownBlock2D",
    ],
    "downsample_padding": 1,
    "flip_sin_to_cos": True,
    "freq_shift": 0,
    "in_channels": 4,
    "layers_per_block": 2,
    "mid_block_scale_factor": 1,
    "norm_eps": 1e-05,
    "norm_num_groups": 32,
    "out_channels": 4,
    "sample_size": 64,
    "up_block_types": [
        "UpBlock2D",
        "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D",
        "CrossAttnUpBlock2D",
    ],
}


def load_pretrained_sd_unet(
    sd_model_path: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
    random_init: bool = False,
):
    """Load the Stable Diffusion v1.5 U-Net backbone without pulling full pipeline deps.

    Loading ``UNet2DConditionModel`` directly avoids downloading the text
    encoder and VAE (~3.4 GB vs ~10 GB) and prevents ``transformers`` version
    conflicts inside ``StableDiffusionPipeline``.

    Args:
        sd_model_path: Hugging Face repo ID or local directory containing either
            a ``unet/`` subfolder or ``config.json`` directly.
        random_init: If True, instantiate the SD v1.5 U-Net architecture from
            ``SD15_UNET_CONFIG`` without downloading weights (useful for
            checkpoint-backed inference or memory profiling).
    """
    from diffusers import UNet2DConditionModel

    if random_init:
        logging.info("Instantiating SD v1.5 U-Net architecture from config (no download).")
        return UNet2DConditionModel.from_config(SD15_UNET_CONFIG)

    if os.path.isdir(sd_model_path):
        unet_sub = os.path.join(sd_model_path, "unet")
        if os.path.isdir(unet_sub):
            logging.info("Loading SD v1.5 U-Net from local directory: %s", unet_sub)
            return UNet2DConditionModel.from_pretrained(unet_sub, torch_dtype=torch.float32)
        logging.info("Loading SD v1.5 U-Net from local directory: %s", sd_model_path)
        return UNet2DConditionModel.from_pretrained(sd_model_path, torch_dtype=torch.float32)

    logging.info("Loading SD v1.5 U-Net from Hugging Face Hub: %s", sd_model_path)
    return UNet2DConditionModel.from_pretrained(
        sd_model_path, subfolder="unet", torch_dtype=torch.float32
    )


class Injector(nn.Module):
    """Multi-scale prior-informed injector (Section III-C-2, Eq. 7).

    Lifts U-Net features ``F_in`` of shape ``(B, nf, H/r, W/r)`` to the image
    domain via PixelShuffle + 1x1 conv (``f2i``), concatenates with measurement
    and environmental guidance channels, and projects back to feature space via
    1x1 conv + PixelUnshuffle (``i2f``) as a residual update.
    """

    def __init__(self, nf: int, r: int, T_total_steps: int):
        super().__init__()
        rr = r * r
        self.f2i = nn.ModuleList(
            [
                nn.Sequential(
                    nn.PixelShuffle(r),
                    nn.Conv2d(nf // rr, 1, kernel_size=1),
                )
                for _ in range(T_total_steps)
            ]
        )
        self.i2f = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(3, nf // rr, kernel_size=1),
                    nn.PixelUnshuffle(r),
                )
                for _ in range(T_total_steps)
            ]
        )

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if not _CTX.use_injector:
            return x_in

        t = _CTX.t
        if t < 1 or t > len(self.f2i):
            raise RuntimeError(f"Invalid diffusion step index t={t} for Injector (T={len(self.f2i)}).")
        if _CTX.ATy is None:
            raise RuntimeError("ATy is not initialized in InvDiff-CGM runtime context.")

        x_img = self.f2i[t - 1](x_in)
        target_hw = x_img.shape[2:]

        aty = _CTX.ATy.detach()
        if aty.shape[2:] != target_hw:
            aty = F.interpolate(aty, size=target_hw, mode="bilinear", align_corners=False)

        mode = _CTX.injector_mode
        if mode == "prior":
            # Eq. (7): Concat(Conv1(S_up(F_in)), A^T(Y), C_b)
            if _CTX.condition is None:
                raise RuntimeError("Environmental prior C is None in Injector.")
            c_prior = _CTX.condition[:, 0:1].detach()
            if c_prior.shape[2:] != target_hw:
                c_prior = F.interpolate(c_prior, size=target_hw, mode="bilinear", align_corners=False)
            x_cat = torch.cat([x_img, aty, c_prior], dim=1)
        elif mode == "zero_dc":
            # Compatible mode matching the 3-channel [x_img, 0, A^T(Y)] layout
            dc_zero = torch.zeros_like(x_img)
            x_cat = torch.cat([x_img, dc_zero, aty], dim=1)
        elif mode == "dc":
            # Data-consistency mode: [x_img, A^T(A(x_img)), A^T(Y)]
            if _CTX.A is None or _CTX.AT is None:
                raise RuntimeError("Operators A / AT are None in Injector.")
            dc_term = _CTX.AT(_CTX.A(x_img))
            if dc_term.shape[2:] != target_hw:
                dc_term = F.interpolate(dc_term, size=target_hw, mode="bilinear", align_corners=False)
            x_cat = torch.cat([x_img, dc_term, aty], dim=1)
        else:
            raise ValueError(f"Unsupported injector_mode='{mode}'. Choose from 'prior', 'zero_dc', 'dc'.")

        x_feat_update = self.i2f[t - 1](x_cat)
        return x_in + x_feat_update


class Step(RevModule):
    """Single invertible diffusion step F_t (Section III-B, Eq. 2-6)."""

    def __init__(self, t_current_step: int):
        super().__init__()
        self.t_current_step = t_current_step

    def body(self, x: torch.Tensor) -> torch.Tensor:
        _CTX.t = self.t_current_step

        with amp_autocast(enabled=_CTX.use_amp, cache_enabled=_CTX.amp_cache_enabled):
            t = _CTX.t
            cur_alpha_bar = _CTX.alpha_bar[t]
            prev_alpha_bar = _CTX.alpha_bar[t - 1]

            # PixelUnshuffle(2): (B, 1, H, W) -> (B, 4, H/2, W/2)
            x_unshuffled = F.pixel_unshuffle(x, 2)
            if _CTX.condition is None:
                raise ValueError("Environmental condition tensor C cannot be None.")

            # PixelUnshuffle(2): (B, 2, H, W) -> (B, 8, H/2, W/2)
            cond_unshuffled = F.pixel_unshuffle(_CTX.condition, 2)
            if cond_unshuffled.shape[2:] != x_unshuffled.shape[2:]:
                cond_unshuffled = F.interpolate(
                    cond_unshuffled,
                    size=x_unshuffled.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )

            # Concatenate to 12 channels (4 latent + 8 environmental prior)
            unet_in = torch.cat([x_unshuffled, cond_unshuffled], dim=1)
            e_unshuffled = _CTX.unet(unet_in)
            e = F.pixel_shuffle(e_unshuffled, 2)

            # Eq. (4): Unconstrained clean map estimate X_{0|t}
            pred_x0 = (x - (1.0 - cur_alpha_bar).sqrt() * e) / cur_alpha_bar.sqrt()

            # Eq. (5): Orthogonal data-consistency projection (eta = 1)
            if _CTX.use_step_dc:
                residual = _CTX.A(pred_x0) - _CTX.y
                pred_x0_dc = pred_x0 - _CTX.AT(residual)
            else:
                pred_x0_dc = pred_x0

            # Eq. (6): Deterministic DDIM state update
            x_prev = (
                prev_alpha_bar.sqrt() * pred_x0_dc
                + (1.0 - prev_alpha_bar).sqrt() * e
            )
            return x_prev


class InvDiffCGM(nn.Module):
    """Dual-invertible diffusion model for low-memory 2D CGM construction.

    Args:
        T: Number of unrolled invertible diffusion steps (default: 3).
        unet_pretrained: Pretrained Stable Diffusion v1.5 ``UNet2DConditionModel``.
        cond_channels: Number of 2D environmental prior channels (default: 2 for
            building height map ``C_b`` and transmitter location/height map ``c_s``).
        use_invertible: Enable reversible backpropagation (``True`` -> O(1) memory;
            ``False`` -> standard autograd O(T) baseline for Table II ablation).
        use_injector: Enable multi-scale prior-informed injectors (``False`` for
            Fig. 3 ablation).
        injector_mode: 3-channel input wiring for ``Injector.i2f``:
            ``"prior"`` (Eq. 7: ``[x_img, A^T(Y), C_b]``),
            ``"zero_dc"`` (``[x_img, 0, A^T(Y)]``), or
            ``"dc"`` (``[x_img, A^T(A(x_img)), A^T(Y)]``).
        dc_mode: ``"per_step"`` (Eq. 5 at every step) or ``"final_only"``
            (global projection only at the output, used when ``use_injector=False``).
    """

    def __init__(
        self,
        T: int = 3,
        unet_pretrained: Optional[nn.Module] = None,
        cond_channels: int = 2,
        use_invertible: bool = True,
        use_injector: bool = True,
        injector_mode: str = "zero_dc",
        dc_mode: str = "per_step",
    ):
        super().__init__()
        if unet_pretrained is None:
            unet_pretrained = load_pretrained_sd_unet(random_init=True)

        self.T = T
        self.cond_channels = cond_channels
        self.use_invertible = use_invertible
        self.use_injector = use_injector
        self.injector_mode = injector_mode
        self.dc_mode = dc_mode

        unet = unet_pretrained
        if hasattr(unet, "time_embedding"):
            del unet.time_embedding
        if hasattr(unet, "mid_block"):
            del unet.mid_block

        # Expand conv_in from 4 -> 4 + 4 * cond_channels (12 for 2-channel prior C)
        target_in_ch = 4 + 4 * cond_channels
        old_conv_in = unet.conv_in
        if old_conv_in.in_channels != target_in_ch:
            new_conv_in = nn.Conv2d(
                target_in_ch,
                old_conv_in.out_channels,
                kernel_size=old_conv_in.kernel_size,
                stride=old_conv_in.stride,
                padding=old_conv_in.padding,
                bias=old_conv_in.bias is not None,
            )
            with torch.no_grad():
                new_conv_in.weight.zero_()
                n_copy = min(old_conv_in.in_channels, 4)
                new_conv_in.weight[:, :n_copy, :, :].copy_(old_conv_in.weight[:, :n_copy, :, :])
                if old_conv_in.bias is not None:
                    new_conv_in.bias.copy_(old_conv_in.bias)
            unet.conv_in = new_conv_in

        # Retain top two down-sampling and bottom two up-sampling stages
        unet.down_blocks = unet.down_blocks[:-2]
        if len(unet.down_blocks) > 0 and hasattr(unet.down_blocks[-1], "downsamplers"):
            unet.down_blocks[-1].downsamplers = None
        unet.up_blocks = unet.up_blocks[2:]

        self.unet = unet
        self.body = nn.ModuleList([Step(T - i) for i in range(T)])

        # Learnable initialization (s_T), output fusion (s_0), and noise schedule (alpha_t)
        self.input_help_scale_factor = nn.Parameter(torch.tensor([1.0]))
        self.merge_scale_factor = nn.Parameter(torch.tensor([0.0]))
        self.alpha = nn.Parameter(torch.full((T,), 0.5))

        self._add_down_rev_modules_and_injectors(T)
        self._add_up_rev_modules_and_injectors(T)
        self._remove_resnet_time_emb_proj()
        self._remove_cross_attn()
        self._set_inplace_ops()
        self._replace_forward_methods()
        self.set_invertible(use_invertible)

    def _add_down_rev_modules_and_injectors(self, T: int):
        for i, block in enumerate(self.unet.down_blocks):
            if not (hasattr(block, "resnets") and hasattr(block, "attentions")):
                continue
            nf = block.resnets[0].out_channels
            r_factor = 2 if i == 0 else 4
            num_inj = len(block.resnets) * 2
            block.register_module(
                "injectors",
                nn.ModuleList([Injector(nf, r_factor, T) for _ in range(num_inj)]),
            )
            block.register_module("rev_module_lists", nn.ModuleList([]))
            block.register_parameter("input_help_scale_factor", nn.Parameter(torch.ones(1)))
            block.register_parameter(
                "merge_scale_factors", nn.Parameter(torch.zeros(len(block.resnets)))
            )

            for j in range(len(block.resnets)):
                if j >= len(block.attentions):
                    break
                rev_list = nn.ModuleList([])
                if block.resnets[j].in_channels == block.resnets[j].out_channels:
                    rev_list.append(RevModule(block.resnets[j]))
                rev_list.append(RevModule(block.injectors[2 * j]))
                rev_list.append(RevModule(block.attentions[j]))
                rev_list.append(RevModule(block.injectors[2 * j + 1]))
                block.rev_module_lists.append(rev_list)

    def _add_up_rev_modules_and_injectors(self, T: int):
        for i, block in enumerate(self.unet.up_blocks):
            if not (hasattr(block, "resnets") and hasattr(block, "attentions")):
                continue
            nf = 640 if i == 0 else 320
            r_factor = 4 if i == 0 else 2
            num_inj = len(block.resnets) * 2
            block.register_module(
                "injectors",
                nn.ModuleList([Injector(nf, r_factor, T) for _ in range(num_inj)]),
            )
            block.register_parameter("input_help_scale_factor", nn.Parameter(torch.ones(1)))
            block.register_parameter("merge_scale_factor", nn.Parameter(torch.zeros(1)))

            rev_list = nn.ModuleList([])
            for j in range(len(block.resnets)):
                if j >= len(block.attentions):
                    break
                if j > 0 and block.resnets[j].in_channels == block.resnets[j].out_channels:
                    rev_list.append(RevModule(block.resnets[j]))
                rev_list.append(RevModule(block.injectors[2 * j]))
                rev_list.append(RevModule(block.attentions[j]))
                rev_list.append(RevModule(block.injectors[2 * j + 1]))
            block.register_module("rev_module_list", rev_list)

    def _remove_resnet_time_emb_proj(self):
        from diffusers.models.resnet import ResnetBlock2D

        def _fn(module):
            if isinstance(module, ResnetBlock2D) and hasattr(module, "time_emb_proj"):
                module.time_emb_proj = None

        self.unet.apply(_fn)

    def _remove_cross_attn(self):
        from diffusers.models.attention import BasicTransformerBlock

        def _fn(module):
            if isinstance(module, BasicTransformerBlock):
                if hasattr(module, "attn2"):
                    module.attn2 = None
                if hasattr(module, "norm2"):
                    module.norm2 = None

        self.unet.apply(_fn)

    def _set_inplace_ops(self):
        def _fn(module):
            if isinstance(module, (nn.Dropout, nn.SiLU)):
                module.inplace = True

        self.unet.apply(_fn)

    def _replace_forward_methods(self):
        from diffusers.models.resnet import ResnetBlock2D
        from diffusers.models.transformers.transformer_2d import Transformer2DModel
        from diffusers.models.unets.unet_2d_blocks import (
            CrossAttnDownBlock2D,
            CrossAttnUpBlock2D,
        )

        def _fn(module):
            if isinstance(module, CrossAttnDownBlock2D):
                module.forward = types.MethodType(down_block_sd15_forward, module)
            elif isinstance(module, CrossAttnUpBlock2D):
                module.forward = types.MethodType(up_block_sd15_forward, module)
            elif isinstance(module, ResnetBlock2D):
                module.forward = types.MethodType(resnet_block_sd15_forward, module)
            elif isinstance(module, Transformer2DModel):
                module.forward = types.MethodType(transformer_2d_sd15_forward, module)

        self.unet.apply(_fn)
        self.unet.forward = types.MethodType(unet_sd15_forward, self.unet)

    def set_invertible(self, enabled: bool) -> None:
        """Toggle invertible backpropagation across both sampler and U-Net blocks."""
        self.use_invertible = enabled
        for block in self.unet.down_blocks:
            block._use_invertible = enabled
        for block in self.unet.up_blocks:
            block._use_invertible = enabled

    def forward(
        self,
        y: torch.Tensor,
        A: Callable[[torch.Tensor], torch.Tensor],
        AT: Callable[[torch.Tensor], torch.Tensor],
        condition: torch.Tensor,
        use_amp: bool = True,
        amp_cache_enabled: bool = False,
    ) -> torch.Tensor:
        """Reconstruct a 2D Channel Gain Map from sparse observations and priors.

        Args:
            y: Compressed or sparse measurements ``Y = A(X)`` (e.g., shape
                ``(B, N_blocks, q)`` for orthogonal block CS or ``(B, 1, H, W)``
                for point-wise masks).
            A: Linear sampling operator.
            AT: Adjoint sampling operator satisfying ``AT(y)`` of shape ``(B, 1, H, W)``.
            condition: 2-channel environmental prior ``C = [C_b, c_s]`` of shape
                ``(B, 2, H, W)`` normalized to ``[0, 1]``.
            use_amp: Enable automatic mixed precision during denoising steps.
            amp_cache_enabled: Keep ``False`` (default) so recomputed layers
                inside ``RevModule.backward_pass`` receive exact gradients.

        Returns:
            Reconstructed CGM tensor ``X_hat`` of shape ``(B, 1, H, W)``.
        """
        if condition.shape[1] != self.cond_channels:
            raise ValueError(
                f"Expected condition with {self.cond_channels} channels, got {condition.shape[1]}."
            )

        _CTX.y = y
        _CTX.A = A
        _CTX.AT = AT
        _CTX.unet = self.unet
        _CTX.condition = condition
        _CTX.use_amp = use_amp
        _CTX.amp_cache_enabled = amp_cache_enabled
        _CTX.use_injector = self.use_injector
        _CTX.injector_mode = self.injector_mode
        _CTX.use_step_dc = self.dc_mode == "per_step"

        clamped_alpha = torch.clamp(self.alpha, 0.01, 0.99)
        alpha_bar = torch.cumprod(clamped_alpha, dim=0)
        _CTX.alpha_bar = torch.cat([torch.ones(1, device=y.device, dtype=alpha_bar.dtype), alpha_bar], dim=0)

        # Stage 1: Physical measurement initialization
        x_at_y = AT(y)
        _CTX.ATy = x_at_y.detach().clone()
        x_init = torch.cat([x_at_y, self.input_help_scale_factor * x_at_y], dim=1)

        # Stage 2: T-step invertible denoising iteration
        x_out = run_reversible_sequence(x_init, self.body, invertible=self.use_invertible)

        # Stage 3: State reconstruction and output
        final_out = x_out[:, :1] + self.merge_scale_factor * x_out[:, 1:]

        if self.dc_mode == "final_only":
            final_out = final_out - AT(A(final_out) - y)

        return final_out


def load_state_dict_strict(
    model: nn.Module, checkpoint_path: str, map_location="cpu"
) -> Tuple[int, dict]:
    """Load an InvDiff-CGM checkpoint with strict key/shape verification.

    Supports both raw weight dictionaries and wrapped checkpoints containing
    ``"model_state_dict"`` or ``"state_dict"`` as well as optional DDP
    ``"module."`` prefixes.
    """
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(ckpt)}")

    # Strip uniform DDP / torch.compile prefixes if present
    for prefix in ("module._orig_mod.", "_orig_mod.module.", "module.", "_orig_mod."):
        if state and all(k.startswith(prefix) for k in state.keys()):
            state = {k[len(prefix):]: v for k, v in state.items()}
            break

    expected = model.state_dict()
    missing = sorted(set(expected.keys()) - set(state.keys()))
    unexpected = sorted(set(state.keys()) - set(expected.keys()))
    shape_mismatch = [
        (k, tuple(state[k].shape), tuple(expected[k].shape))
        for k in sorted(set(expected.keys()) & set(state.keys()))
        if tuple(state[k].shape) != tuple(expected[k].shape)
    ]
    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            f"Checkpoint mismatch for {checkpoint_path}: "
            f"missing={len(missing)}, unexpected={len(unexpected)}, "
            f"shape_mismatch={len(shape_mismatch)} (e.g. {shape_mismatch[:3]})."
        )

    model.load_state_dict(state, strict=True)
    meta = {k: v for k, v in ckpt.items() if k not in ("model_state_dict", "state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict")} if isinstance(ckpt, dict) else {}
    return len(state), meta
