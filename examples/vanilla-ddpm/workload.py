"""Compact 2D U-Net DDPM denoiser workload with deterministic (t, eps) batch fixture."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from computepilot_worker.harness import WorkloadHarness


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.proj(emb)


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(4, out_ch)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(4, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class CompactUNetDDPM(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_ch: int = 16) -> None:
        super().__init__()
        time_dim = base_ch * 2
        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.enc1 = ResBlock2D(in_channels, base_ch, time_dim)
        self.down = nn.Conv2d(base_ch, base_ch, kernel_size=3, stride=2, padding=1)
        self.bot = ResBlock2D(base_ch, base_ch * 2, time_dim)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = ResBlock2D(base_ch * 3, base_ch, time_dim)
        self.out_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x_noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h1 = self.enc1(x_noisy, t_emb)
        h2 = self.down(h1)
        hb = self.bot(h2, t_emb)
        hu = self.up(hb)
        hd = self.dec1(torch.cat([hu, h1], dim=1), t_emb)
        return self.out_conv(hd)


class VanillaDDPMWorkload(WorkloadHarness):
    name = "vanilla-ddpm"
    kind = "vanilla_ddpm"
    default_batch_size = 4

    def __init__(self, image_size: int = 32, channels: int = 1, num_timesteps: int = 1000) -> None:
        self.image_size = image_size
        self.channels = channels
        self.num_timesteps = num_timesteps

    def build_model(self, device: torch.device | str) -> nn.Module:
        return CompactUNetDDPM(in_channels=self.channels, out_channels=self.channels, base_ch=16).to(device)

    def get_fixed_batch(
        self,
        batch_size: int,
        seed: int,
        device: torch.device | str,
    ) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x0 = torch.randn((batch_size, self.channels, self.image_size, self.image_size), generator=gen)
        eps = torch.randn((batch_size, self.channels, self.image_size, self.image_size), generator=gen)
        t = torch.randint(0, self.num_timesteps, (batch_size,), generator=gen, dtype=torch.long)
        alpha_bar = torch.cos(((t.float() / self.num_timesteps) + 0.008) / 1.008 * (math.pi / 2.0)) ** 2
        alpha_bar = alpha_bar.view(batch_size, 1, 1, 1)
        x_noisy = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * eps
        return {
            "x_noisy": x_noisy.to(device),
            "t": t.to(device),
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
                pred = model(batch["x_noisy"], batch["t"])
                loss = F.mse_loss(pred.float(), batch["eps"].float())
            adapter_ctx.backward_and_step(loss, optimizer)
        else:
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch["x_noisy"], batch["t"])
            loss = F.mse_loss(pred, batch["eps"])
            loss.backward()
            optimizer.step()
        return {"loss": loss.detach(), "output": pred.detach()}
