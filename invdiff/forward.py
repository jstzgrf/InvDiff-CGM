"""Custom forward hooks for the pruned, invertible SD v1.5 U-Net backbone.

Replaces standard Diffusers forward methods on the retained two down-sampling
and two up-sampling stages so that computationally heavy residual, attention,
and prior-informed injector layers run inside reversible blocks while
resolution-changing layers and skip connections retain standard U-Net paths.
"""

import torch
from .backprop import run_reversible_sequence


def _maybe_checkpoint(module, x: torch.Tensor, use_checkpoint: bool) -> torch.Tensor:
    """Apply activation checkpointing for non-invertible resolution-changing layers."""
    if not use_checkpoint or not torch.is_grad_enabled():
        return module(x)

    def _fn(m, z):
        return m(z)

    return torch.utils.checkpoint.checkpoint(_fn, module, x, use_reentrant=False)


def unet_sd15_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Forward pass for the pruned 2-down / 2-up invertible U-Net noise estimator."""
    x = self.conv_in(x)

    skips = [x]
    for down in self.down_blocks:
        x, cur_skips = down(x)
        skips.extend(cur_skips)

    # Match the channel width expected by the first retained up-sampling block
    # after pruning the deeper stages and mid_block of SD v1.5.
    x = x.repeat(1, 2, 1, 1)

    for up in self.up_blocks:
        n_res = len(up.resnets)
        x = up(x, skips[-n_res:])
        skips = skips[:-n_res]

    x = self.conv_norm_out(x)
    x = self.conv_act(x)
    x = self.conv_out(x)
    return x


def down_block_sd15_forward(self, x: torch.Tensor):
    """Invertible down-sampling stage (dual-stream across both reversible stacks)."""
    use_inv = getattr(self, "_use_invertible", True)
    skips = []

    if self.resnets[0].in_channels != self.resnets[0].out_channels:
        x = _maybe_checkpoint(self.resnets[0], x, use_checkpoint=use_inv)

    x = torch.cat([x, self.input_help_scale_factor * x], dim=1)
    x_merge = None
    for i in range(len(self.rev_module_lists)):
        x = run_reversible_sequence(x, self.rev_module_lists[i], invertible=use_inv)
        x_main, x_aux = x.chunk(2, dim=1)
        x_merge = x_main + self.merge_scale_factors[i] * x_aux
        skips.append(x_merge)
    x = x_merge

    if self.downsamplers is not None:
        x = _maybe_checkpoint(self.downsamplers[0], x, use_checkpoint=use_inv)
        skips.append(x)

    return x, skips


def up_block_sd15_forward(self, x: torch.Tensor, skips):
    """Invertible up-sampling stage (skip-concat ResNet + reversible stack + up-conv)."""
    use_inv = getattr(self, "_use_invertible", True)

    x = _maybe_checkpoint(
        self.resnets[0], torch.cat([x, skips[-1]], dim=1), use_checkpoint=use_inv
    )
    self.resnets[1].register_buffer("skip", skips[-2], persistent=False)
    self.resnets[2].register_buffer("skip", skips[-3], persistent=False)

    x = torch.cat([x, self.input_help_scale_factor * x], dim=1)
    x = run_reversible_sequence(x, self.rev_module_list, invertible=use_inv)
    x_main, x_aux = x.chunk(2, dim=1)
    x = x_main + self.merge_scale_factor * x_aux

    if self.upsamplers is not None:
        x = _maybe_checkpoint(self.upsamplers[0], x, use_checkpoint=use_inv)

    return x


def resnet_block_sd15_forward(self, x_in: torch.Tensor) -> torch.Tensor:
    """Time-embedding-free ResNet block with optional skip concatenation."""
    if hasattr(self, "skip") and self.skip is not None:
        x_in = torch.cat([x_in, self.skip], dim=1)

    x = self.norm1(x_in)
    x = self.nonlinearity(x)
    x = self.conv1(x)
    x = self.norm2(x)
    x = self.nonlinearity(x)
    x = self.dropout(x)
    x = self.conv2(x)

    if self.conv_shortcut is not None:
        x_in = self.conv_shortcut(x_in)

    return x_in + x


def transformer_2d_sd15_forward(self, x_in: torch.Tensor) -> torch.Tensor:
    """Self-attention-only spatial Transformer block (retaining proj_in and proj_out)."""
    b, c, h, w = x_in.shape
    x = self.norm(x_in)
    x = self.proj_in(x)
    x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)

    for block in self.transformer_blocks:
        x = x + block.attn1(block.norm1(x))
        x = x + block.ff(block.norm3(x))

    x = x.reshape(b, h, w, c).permute(0, 3, 1, 2)
    x = self.proj_out(x)
    return x + x_in
