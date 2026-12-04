"""Lightweight synthetic Conv+MLP tensor workload for fast CPU/GPU benchmarking."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from computepilot_worker.harness import WorkloadHarness


class SyntheticConvNet(nn.Module):
    def __init__(self, in_ch: int = 3, width: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(width * 2, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.stem(x).flatten(1)
        return self.head(feats)


class SyntheticTensorWorkload(WorkloadHarness):
    name = "synthetic-tensor"
    kind = "custom"
    default_batch_size = 4

    def __init__(self, image_size: int = 32, channels: int = 3) -> None:
        self.image_size = image_size
        self.channels = channels

    def build_model(self, device: torch.device | str) -> nn.Module:
        return SyntheticConvNet(in_ch=self.channels, width=16).to(device)

    def get_fixed_batch(
        self,
        batch_size: int,
        seed: int,
        device: torch.device | str,
    ) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn((batch_size, self.channels, self.image_size, self.image_size), generator=gen)
        y = torch.randn((batch_size, 4), generator=gen)
        return {"x": x.to(device), "y": y.to(device)}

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
                out = model(batch["x"])
                loss = F.mse_loss(out.float(), batch["y"].float())
            adapter_ctx.backward_and_step(loss, optimizer)
        else:
            optimizer.zero_grad(set_to_none=True)
            out = model(batch["x"])
            loss = F.mse_loss(out, batch["y"])
            loss.backward()
            optimizer.step()
        return {"loss": loss.detach(), "output": out.detach()}
