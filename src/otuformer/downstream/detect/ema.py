"""Exponential moving average model state for detection fitting."""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping

import torch
import torch.nn as nn

__all__ = ["DetectionEMA"]


class DetectionEMA:
    """Eval-only deep-copied model updated with the pinned update-time decay."""

    def __init__(
        self, model: nn.Module, *, momentum: float = 0.9999, warmup_updates: int = 2000
    ) -> None:
        if not isinstance(model, nn.Module):
            raise ValueError("DetectionEMA needs an nn.Module")
        momentum = float(momentum)
        if not math.isfinite(momentum) or not 0.0 <= momentum <= 1.0:
            raise ValueError("EMA momentum must be finite in [0,1]")
        if isinstance(warmup_updates, bool) or not isinstance(warmup_updates, int) or warmup_updates < 0:
            raise ValueError("EMA warmup_updates must be a non-negative integer")
        self.momentum = momentum
        self.warmup_updates = int(warmup_updates)
        self.updates = 0
        self.model = copy.deepcopy(model)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def decay(self, update: int | None = None) -> float:
        updates = self.updates if update is None else int(update)
        if updates <= 0:
            return 0.0
        if self.warmup_updates <= 0:
            return self.momentum
        return self.momentum * (1.0 - math.exp(-float(updates) / float(self.warmup_updates)))

    def update(self, live: nn.Module) -> None:
        if not isinstance(live, nn.Module):
            raise ValueError("live model must be an nn.Module")
        live_state = live.state_dict()
        ema_state = self.model.state_dict()
        if set(live_state) != set(ema_state):
            raise ValueError("live and EMA model state names differ")
        for name, ema_tensor in ema_state.items():
            live_tensor = live_state[name]
            if tuple(live_tensor.shape) != tuple(ema_tensor.shape):
                raise ValueError(f"live/EMA shape mismatch for {name}")
            if ema_tensor.is_floating_point() and not bool(torch.isfinite(live_tensor).all()):
                raise ValueError(f"live tensor {name} must be finite")
        next_update = self.updates + 1
        decay = self.decay(next_update)
        with torch.no_grad():
            for name, ema_tensor in ema_state.items():
                live_tensor = live_state[name]
                if ema_tensor.is_floating_point():
                    ema_tensor.mul_(decay).add_(live_tensor.detach().to(ema_tensor.dtype), alpha=1.0 - decay)
        self.updates = next_update
        self.model.eval()

    def state_dict(self) -> dict[str, Any]:
        return {
            "model_state": {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.model.state_dict().items()
            },
            "updates": int(self.updates),
            "momentum": float(self.momentum),
            "warmup_updates": int(self.warmup_updates),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("EMA state must be a mapping")
        expected_keys = {"model_state", "updates", "momentum", "warmup_updates"}
        if set(state) != expected_keys:
            raise ValueError(f"EMA state keys must be {sorted(expected_keys)}")
        updates = state["updates"]
        if isinstance(updates, bool) or not isinstance(updates, int) or updates < 0:
            raise ValueError("EMA updates must be a non-negative integer")
        momentum = float(state["momentum"])
        warmup = state["warmup_updates"]
        if not math.isfinite(momentum) or not 0.0 <= momentum <= 1.0:
            raise ValueError("EMA momentum is invalid")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ValueError("EMA warmup_updates is invalid")
        model_state = state["model_state"]
        current = self.model.state_dict()
        if not isinstance(model_state, Mapping) or set(model_state) != set(current):
            raise ValueError("EMA model_state names differ from model")
        with torch.no_grad():
            for name, target in current.items():
                value = model_state[name]
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"EMA tensor {name} must be a Tensor")
                if tuple(value.shape) != tuple(target.shape) or value.dtype != target.dtype:
                    raise ValueError(f"EMA tensor {name} shape/dtype mismatch")
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"EMA tensor {name} must be finite")
                target.copy_(value.to(device=target.device))
        self.updates = int(updates)
        self.momentum = momentum
        self.warmup_updates = int(warmup)
        self.model.eval()
