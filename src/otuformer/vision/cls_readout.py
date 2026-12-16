"""Shared runtime for unified global CLS readouts.

Capture runs one standard ViT token path and returns pre-final-norm complete
block outputs for the selected CLS sources plus, when requested, the spatial
tokens of the final block. The backbone final norm is then applied exactly once
to each selected CLS source and once to the final-block patch tokens before
coverage-weighted pooling. This module imports no training, downstream or CLI
code; fitted weights belong to the caller's workflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

from .features import (
    ClsFeatureContract,
    _backbone,
    _blocks,
    _norm_module,
    get_module_by_name,
    validate_cls_readout_contract,
)


@dataclass(frozen=True)
class ClsReadoutSources:
    """Captured normalized sources for one batch.

    ``cls_layers`` are the ordered post-final-norm CLS vectors; ``patch_pooled``
    is the optional coverage-pooled final-block patch vector.
    """

    cls_layers: tuple[torch.Tensor, ...]
    patch_pooled: torch.Tensor | None


def _channel_l2(tensor: torch.Tensor, epsilon: float) -> torch.Tensor:
    norms = torch.linalg.vector_norm(tensor, dim=-1, keepdim=True)
    return tensor / norms.clamp_min(float(epsilon))


def _contract_grid(contract: Any) -> tuple[int, int]:
    return (
        int(contract.input_hw[0]) // int(contract.patch_hw[0]),
        int(contract.input_hw[1]) // int(contract.patch_hw[1]),
    )


def capture_cls_readout_sources(
    encoder: torch.nn.Module,
    contract: ClsFeatureContract,
    images: torch.Tensor,
    *,
    patch_support: torch.Tensor | None = None,
) -> ClsReadoutSources:
    """Run one backbone forward and capture normalized CLS/patch sources.

    The token path mirrors timm's ViT ``forward_features`` up to the blocks, so
    the backbone final norm is applied manually exactly once per selected CLS
    source and at most once to the final-block patch tokens. Prefix/register
    tokens are verified and excluded from patch pooling; the caller supplies
    exact per-view support weights shaped ``[B, grid_h, grid_w]``.
    """
    try:
        contract = validate_cls_readout_contract(contract)
    except ValueError as exc:
        raise ValueError(f"capture needs a verified CLS readout contract: {exc}") from exc
    if images.ndim != 4:
        raise ValueError(f"expected (B, 3, H, W) input, got {tuple(images.shape)}")
    backbone = _backbone(encoder)
    if getattr(backbone, "cls_token", None) is None:
        raise ValueError("CLS readout requires a backbone CLS token")
    grid_h, grid_w = _contract_grid(contract)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    if (height, width) != tuple(contract.input_hw):
        raise ValueError(
            f"input is {width}x{height} but the feature contract fixes "
            f"{contract.input_hw[0]}x{contract.input_hw[1]}"
        )
    if patch_support is not None and getattr(contract, "patch_pool", None) is None:
        raise ValueError("patch support supplied for a CLS-only readout")
    patch_requested = getattr(contract, "patch_pool", None) is not None
    if patch_requested and patch_support is None:
        raise ValueError("CLS-plus-patch readout requires exact patch support weights")
    if patch_support is not None:
        tracing = bool(
            torch.jit.is_tracing() or torch.compiler.is_compiling()
        )
        if patch_support.ndim != 3:
            raise ValueError(
                "patch support must be [B, grid_h, grid_w], got "
                f"{tuple(patch_support.shape)}"
            )
        if not tracing:
            if tuple(patch_support.shape) != (int(images.shape[0]), grid_h, grid_w):
                raise ValueError(
                    f"patch support shape {tuple(patch_support.shape)} does not match "
                    f"batch {int(images.shape[0])} and grid {(grid_h, grid_w)}"
                )
            if not bool(torch.isfinite(patch_support).all()):
                raise ValueError("patch support weights must be finite")
            if bool((patch_support < 0).any()) or bool((patch_support > 1.0 + 1e-6).any()):
                raise ValueError("patch support weights must lie in [0, 1]")
            # Keep the positive-support check on the tensor's device in
            # float32: MPS has no float64 tensor dtype.
            sums = patch_support.to(torch.float32).reshape(
                int(images.shape[0]), -1
            ).sum(dim=1)
            if bool((sums <= 0).any()):
                raise ValueError("a view has no positive valid patch support")

    blocks = _blocks(backbone)
    selected: list[int] = []
    for path in contract.layer_paths:
        module = get_module_by_name(backbone, path)
        found = None
        for index, block in enumerate(blocks):
            if block is module:
                found = index
                break
        if found is None:
            raise ValueError(f"feature layer {path!r} is not a complete block")
        selected.append(found)
    if len(selected) != len(contract.layer_paths):
        raise ValueError("selected CLS sources are incomplete")
    wanted = {index: order for order, index in enumerate(selected)}
    final_index = int(contract.layers[-1].block_index)
    norm, _ = _norm_module(backbone, contract.norm)

    patches = backbone.patch_embed(images)
    if patches.dim() == 4:
        batch_h, grid_h_patch, grid_w_patch, _ = patches.shape
        if (int(grid_h_patch), int(grid_w_patch)) != (grid_h, grid_w):
            raise ValueError(
                f"patch embedding produced grid {(grid_h_patch, grid_w_patch)} but "
                f"the contract expects {(grid_h, grid_w)}"
            )
    tokens = backbone._pos_embed(patches)
    if tokens.dim() == 4:
        tokens = tokens.flatten(2).transpose(1, 2)
    tokens = backbone.patch_drop(tokens)
    tokens = backbone.norm_pre(tokens)
    prefix = int(contract.prefix_tokens)
    expected_tokens = grid_h * grid_w + prefix
    if int(tokens.shape[1]) != expected_tokens:
        raise ValueError(
            f"token path produced {int(tokens.shape[1])} tokens for a "
            f"{grid_h}x{grid_w} grid and {prefix} prefix token(s)"
        )
    if prefix < 1:
        raise ValueError("CLS readout requires at least one prefix token for token 0")

    captured: list[torch.Tensor | None] = [None] * len(contract.layer_paths)
    patch_tokens: torch.Tensor | None = None
    for index, block in enumerate(blocks):
        tokens = block(tokens)
        order = wanted.get(index)
        if order is not None:
            captured[order] = tokens
            if index == final_index and patch_requested:
                patch_tokens = tokens[:, prefix:, :]
    if any(item is None for item in captured):
        raise ValueError("a selected CLS source block was never executed")
    if patch_requested and patch_tokens is None:
        raise ValueError("the final block patch tokens were never captured")
    if patch_tokens is not None and int(patch_tokens.shape[1]) != grid_h * grid_w:
        raise ValueError(
            f"final block produced {int(patch_tokens.shape[1])} spatial tokens "
            f"for a {grid_h}x{grid_w} grid"
        )

    cls_layers: list[torch.Tensor] = []
    per_layer_l2 = bool(contract.l2) and contract.l2_order == "per-layer"
    for order in range(len(captured)):
        block_output = captured[order]
        assert block_output is not None
        vector = block_output[:, 0, :]
        if norm is not None:
            vector = norm(vector)
        if per_layer_l2:
            vector = _channel_l2(vector, float(contract.epsilon))
        cls_layers.append(vector)

    patch_pooled: torch.Tensor | None = None
    if patch_tokens is not None:
        assert patch_support is not None
        if norm is not None:
            patch_tokens = norm(patch_tokens)
        weights = patch_support.to(
            device=patch_tokens.device, dtype=patch_tokens.dtype
        )
        flat = weights.reshape(-1, grid_h * grid_w, 1)
        denominator = flat.sum(dim=1).clamp_min(1e-12)
        patch_pooled = (patch_tokens * flat).sum(dim=1) / denominator
    return ClsReadoutSources(
        cls_layers=tuple(cls_layers), patch_pooled=patch_pooled
    )


class ClsReadout(nn.Module):
    """Fitted CLS aggregation module over captured source vectors.

    Fixed aggregations keep no learned parameter. ``weighted-sum`` registers
    the canonical float32 ``layer_weight_logits`` parameter (zeros by default)
    and applies softmax over the ordered CLS sources at use.
    """

    def __init__(
        self,
        contract: ClsFeatureContract,
        fitted_state: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        contract = validate_cls_readout_contract(contract)
        self.contract = contract
        self.aggregation = str(contract.aggregation)
        self._weighted = self.aggregation == "weighted-sum"
        state = {} if fitted_state is None else dict(fitted_state)
        if self._weighted:
            if set(state) - {"layer_weight_logits"}:
                raise ValueError(
                    "weighted-sum fitted state carries only layer_weight_logits"
                )
            n_sources = len(contract.layer_paths)
            if "layer_weight_logits" in state:
                logits = state["layer_weight_logits"]
                if not isinstance(logits, torch.Tensor):
                    raise ValueError("layer_weight_logits must be a Tensor")
                if logits.dtype != torch.float32:
                    raise ValueError("layer_weight_logits must be float32")
                if logits.ndim != 1 or int(logits.shape[0]) != n_sources:
                    raise ValueError(
                        f"layer_weight_logits must have shape [{n_sources}], got "
                        f"{tuple(logits.shape)}"
                    )
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("layer_weight_logits must be finite")
                initial = logits.detach().cpu().clone()
            else:
                initial = torch.zeros(n_sources, dtype=torch.float32)
            self.layer_weight_logits = nn.Parameter(initial)
        else:
            if state:
                raise ValueError(
                    f"aggregation {self.aggregation!r} takes no fitted readout state"
                )

    def fitted_state(self) -> dict[str, torch.Tensor]:
        if not self._weighted:
            return {}
        assert isinstance(self.layer_weight_logits, torch.Tensor)
        return {
            "layer_weight_logits": self.layer_weight_logits.detach().cpu().clone()
        }

    def forward(self, sources: ClsReadoutSources) -> torch.Tensor:
        expected = len(self.contract.layer_paths)
        if len(sources.cls_layers) != expected:
            raise ValueError(
                f"readout needs {expected} CLS source(s), got "
                f"{len(sources.cls_layers)}"
            )
        if self.aggregation == "per-layer":
            if expected != 1:
                raise ValueError("per-layer CLS readout resolves exactly one source")
            fused = sources.cls_layers[0]
        elif self.aggregation == "mean":
            fused = torch.stack(sources.cls_layers, dim=0).mean(dim=0)
        elif self.aggregation == "concat":
            fused = torch.cat(sources.cls_layers, dim=-1)
        elif self.aggregation == "weighted-sum":
            reference = sources.cls_layers[0]
            weights = torch.softmax(
                self.layer_weight_logits.to(
                    device=reference.device, dtype=reference.dtype
                ),
                dim=0,
            )
            fused = torch.stack(sources.cls_layers, dim=0) * weights.view(
                -1, *([1] * reference.ndim)
            )
            fused = fused.sum(dim=0)
        else:  # pragma: no cover - constructors validate aggregation
            raise ValueError(f"unknown aggregation {self.aggregation!r}")
        if bool(self.contract.l2) and self.contract.l2_order == "after-aggregation":
            fused = _channel_l2(fused, float(self.contract.epsilon))
        if sources.patch_pooled is not None:
            if getattr(self.contract, "patch_pool", None) is None:
                raise ValueError("pooled patch vector supplied for a CLS-only readout")
            fused = torch.cat([fused, sources.patch_pooled], dim=-1)
        elif getattr(self.contract, "patch_pool", None) is not None:
            raise ValueError("CLS-plus-patch readout needs the pooled patch vector")
        expected_widths = {
            int(item.channels) for item in self.contract.representations
        }
        if int(fused.shape[-1]) not in expected_widths:
            raise ValueError(
                f"fused readout width {int(fused.shape[-1])} does not match "
                f"represented width(s) {sorted(expected_widths)}"
            )
        return fused
