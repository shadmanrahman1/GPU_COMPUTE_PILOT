"""Conditional MRI-to-Ultrasound-like 2-channel DDPM U-Net workload."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from computepilot_worker.harness import WorkloadHarness


class CondTimeBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(4, out_ch)
        self.t_proj = nn.Linear(time_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(4, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = h + self.t_proj(t_emb)[:, :, None, None]
        h = F.silu(self.gn2(self.conv2(h)))
        return h + self.skip(x)


class ConditionalDDPMUNet(nn.Module):
    """Takes concatenated [x_noisy (1ch), cond_mri (1ch)] = 2 channels -> predicts 1ch noise."""

    def __init__(self, base_ch: int = 16) -> None:
        super().__init__()
        time_dim = base_ch * 2
        self.t_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.enc1 = CondTimeBlock(2, base_ch, time_dim)
        self.down = nn.Conv2d(base_ch, base_ch, 3, stride=2, padding=1)
        self.mid = CondTimeBlock(base_ch, base_ch * 2, time_dim)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = CondTimeBlock(base_ch * 3, base_ch, time_dim)
        self.head = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x_noisy: torch.Tensor, cond_mri: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        t_emb = self.t_mlp(t_norm.unsqueeze(-1))
        x_in = torch.cat([x_noisy, cond_mri], dim=1)
        h1 = self.enc1(x_in, t_emb)
        hb = self.mid(self.down(h1), t_emb)
        hd = self.dec1(torch.cat([self.up(hb), h1], dim=1), t_emb)
        return self.head(hd)


class ConditionalDDPMWorkload(WorkloadHarness):
    name = "conditional-ddpm"
    kind = "conditional_ddpm"
    default_batch_size = 4

    def __init__(self, image_size: int = 32, num_timesteps: int = 1000) -> None:
        self.image_size = image_size
        self.num_timesteps = num_timesteps

    def build_model(self, device: torch.device | str) -> nn.Module:
        return ConditionalDDPMUNet(base_ch=16).to(device)

    def get_fixed_batch(
        self,
        batch_size: int,
        seed: int,
        device: torch.device | str,
    ) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        cond_mri = torch.randn((batch_size, 1, self.image_size, self.image_size), generator=gen)
        target_us = 0.6 * cond_mri + 0.4 * torch.randn(
            (batch_size, 1, self.image_size, self.image_size), generator=gen
        )
        eps = torch.randn((batch_size, 1, self.image_size, self.image_size), generator=gen)
        t = torch.randint(0, self.num_timesteps, (batch_size,), generator=gen, dtype=torch.long)
        t_norm = t.float() / float(self.num_timesteps)
        alpha_bar = torch.cos((t_norm + 0.008) / 1.008 * (math.pi / 2.0)) ** 2
        alpha_bar = alpha_bar.view(batch_size, 1, 1, 1)
        x_noisy = torch.sqrt(alpha_bar) * target_us + torch.sqrt(1.0 - alpha_bar) * eps
        return {
            "x_noisy": x_noisy.to(device),
            "cond_mri": cond_mri.to(device),
            "t_norm": t_norm.to(device),
            "eps": eps.to(device),
        }

    def train_step(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        batch: dict[str, torch.Tensor],
        adapter_ctx: Any = None,
    ) -> dict[str, torch.Tensor]:
        if adapter_ctx is not None:
            batch = adapter_ctx.prepare_batch(batch)
            with adapter_ctx.autocast():
                pred = model(batch["x_noisy"], batch["cond_mri"], batch["t_norm"])
                loss = F.mse_loss(pred.float(), batch["eps"].float())
            adapter_ctx.backward_and_step(loss, optimizer)
        else:
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch["x_noisy"], batch["cond_mri"], batch["t_norm"])
            loss = F.mse_loss(pred, batch["eps"])
            loss.backward()
            optimizer.step()
        return {"loss": loss.detach(), "output": pred.detach()}
