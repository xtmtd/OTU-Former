"""Verified absolute-position handling for optional non-native grids (G0).

The shared loader may adapt a checkpoint's learned absolute positional lattice
to another patch grid exactly once: only the separable 2-D spatial rows are
bicubically interpolated in float32 with ``align_corners=False``; prefix
(CLS/register) rows and every other learned weight are preserved. Unknown or
unverifiable layouts are rejected instead of being inferred from tensor shapes.

Native requests are a no-op, and the returned identity records what happened so
a cache with matching tensor shapes but a different positional history is not
mistaken for an equivalent feature source.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

__all__ = [
    "NATIVE_POLICY",
    "POSITION_FIELDS",
    "POSITION_ATTR",
    "RESAMPLE_POLICY",
    "adapt_absolute_position",
    "encoder_position_identity",
    "resolve_native_input_hw",
    "validate_position_identity",
]

NATIVE_POLICY = "native-no-op"
RESAMPLE_POLICY = "bicubic-fp32-align-corners-false-v1"
POSITION_ATTR = "position_identity"
POSITION_FIELDS = (
    "policy",
    "native_input_hw",
    "target_input_hw",
    "native_grid_hw",
    "target_grid_hw",
    "prefix_tokens",
    "prefix_layout",
)
_PREFIX_LAYOUTS = ("embedded", "separate")


def _patch_hw(backbone: torch.nn.Module) -> tuple[int, int]:
    patch_embed = getattr(backbone, "patch_embed", None)
    if patch_embed is None:
        raise ValueError(
            "the backbone declares no patch embedding, so its positional "
            "layout cannot be verified"
        )
    if bool(getattr(patch_embed, "dynamic_img_pad", False)):
        raise ValueError(
            "dynamic patch padding is unsupported: the positional lattice would "
            "depend on hidden padding"
        )
    size = getattr(patch_embed, "patch_size", None)
    if size is None:
        raise ValueError("the patch embedding does not report a patch size")
    values = (size, size) if isinstance(size, int) else tuple(size)
    if len(values) != 2 or min(int(v) for v in values) <= 0:
        raise ValueError(f"unsupported patch size {size!r} for positional handling")
    return (int(values[0]), int(values[1]))


def _tiled_grid(
    input_hw: tuple[int, int], patch_hw: tuple[int, int], what: str
) -> tuple[tuple[int, int], tuple[int, int]]:
    height, width = int(input_hw[0]), int(input_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"{what} input {height}x{width} must be positive")
    if height % patch_hw[0] or width % patch_hw[1]:
        raise ValueError(
            f"{what} input {height}x{width} is not a whole number of "
            f"{patch_hw[0]}x{patch_hw[1]} patches; the positional lattice "
            "cannot be aligned"
        )
    return (height, width), (height // patch_hw[0], width // patch_hw[1])


def resolve_native_input_hw(
    *,
    pos_tokens: int,
    prefix_tokens: int,
    patch_hw: tuple[int, int],
    recorded_size: int | None,
) -> tuple[int, int]:
    """Derive the input size the stored absolute positions were trained at.

    A recorded training size is verified against the stored lattice; without
    one, the lattice must be a perfect square. Anything else is unknown and
    rejected rather than guessed.
    """
    tokens = int(pos_tokens)
    prefix = int(prefix_tokens)
    if tokens <= prefix:
        raise ValueError(
            f"positional embedding holds {tokens} row(s), which cannot cover "
            f"{prefix} prefix token(s)"
        )
    spatial_rows = tokens - prefix
    if recorded_size is not None:
        native_hw, grid = _tiled_grid(
            (int(recorded_size), int(recorded_size)), patch_hw, "recorded"
        )
        if grid[0] * grid[1] != spatial_rows:
            raise ValueError(
                f"positional embedding holds {spatial_rows} spatial row(s) but "
                f"the recorded {recorded_size} input with patch {patch_hw} needs "
                f"{grid[0] * grid[1]}; the positional layout cannot be verified"
            )
        return native_hw
    side = math.isqrt(spatial_rows)
    if side * side != spatial_rows:
        raise ValueError(
            f"positional embedding holds {spatial_rows} spatial row(s), which is "
            "not a square lattice and no recorded input size explains it; the "
            "positional layout cannot be verified"
        )
    return (side * patch_hw[0], side * patch_hw[1])


def _prefix_rows(backbone: torch.nn.Module) -> int:
    prefix = getattr(backbone, "num_prefix_tokens", None)
    if isinstance(prefix, bool) or not isinstance(prefix, int) or prefix < 0:
        raise ValueError(
            "the backbone does not report an integer prefix count; its "
            "positional layout cannot be verified"
        )
    register = getattr(backbone, "reg_token", None)
    registers = 0 if register is None else int(register.shape[1])
    has_cls = getattr(backbone, "cls_token", None) is not None
    expected = (1 if has_cls else 0) + registers
    if expected != prefix:
        raise ValueError(
            f"positional prefix layout reports {prefix} row(s) but the backbone "
            f"declares {expected} (CLS/register) prefix token(s)"
        )
    return prefix


def adapt_absolute_position(
    encoder: torch.nn.Module,
    *,
    native_input_hw: tuple[int, int],
    target_input_hw: tuple[int, int],
) -> dict[str, object]:
    """Interpolate ``encoder``'s spatial positions to the target lattice once.

    ``encoder.pos_embed`` must currently hold the native lattice. The native
    request is a verified no-op; the target request replaces the parameter with
    float32 bicubic (``align_corners=False``) spatial rows inside the original
    dtype, keeps every prefix row, and declares the target patch grid so timm
    does not resample a second time. Returns the position identity.
    """
    backbone = getattr(encoder, "backbone", encoder)
    patch_hw = _patch_hw(backbone)
    native_hw, native_grid = _tiled_grid(native_input_hw, patch_hw, "native")
    target_hw, target_grid = _tiled_grid(target_input_hw, patch_hw, "target")
    positions = getattr(backbone, "pos_embed", None)
    if (
        not isinstance(positions, torch.Tensor)
        or positions.ndim != 3
        or int(positions.shape[0]) != 1
    ):
        raise ValueError(
            "positional embedding is not a (1, tokens, channels) tensor; only a "
            "learned absolute 2-D lattice can be verified"
        )
    prefix = _prefix_rows(backbone)
    tokens = int(positions.shape[1])
    expected = native_grid[0] * native_grid[1]
    if tokens == expected + prefix:
        offset = prefix
        stored_layout = "embedded"
    elif tokens == expected:
        offset = 0
        stored_layout = "separate"
    else:
        raise ValueError(
            f"positional embedding holds {tokens} row(s) but the "
            f"{native_grid[0]}x{native_grid[1]} native lattice with {prefix} "
            f"prefix token(s) needs {expected + prefix}; the positional layout "
            "cannot be verified"
        )

    identity: dict[str, object] = {
        "policy": NATIVE_POLICY if native_hw == target_hw else RESAMPLE_POLICY,
        "native_input_hw": [native_hw[0], native_hw[1]],
        "target_input_hw": [target_hw[0], target_hw[1]],
        "native_grid_hw": [native_grid[0], native_grid[1]],
        "target_grid_hw": [target_grid[0], target_grid[1]],
        "prefix_tokens": prefix,
        "prefix_layout": stored_layout,
    }
    if native_hw == target_hw:
        return identity

    channels = int(positions.shape[-1])
    spatial = (
        positions[:, offset:]
        .reshape(1, native_grid[0], native_grid[1], channels)
        .permute(0, 3, 1, 2)
        .to(torch.float32)
    )
    resized = F.interpolate(
        spatial, size=target_grid, mode="bicubic", align_corners=False
    )
    lattice = (
        resized.permute(0, 2, 3, 1).reshape(1, target_grid[0] * target_grid[1], channels)
    ).to(positions.dtype)
    adapted = (
        torch.cat([positions[:, :offset], lattice], dim=1) if offset else lattice
    )
    backbone.pos_embed = torch.nn.Parameter(
        adapted, requires_grad=bool(positions.requires_grad)
    )
    _declare_target_lattice(backbone, target_hw, target_grid)
    return identity


def _declare_target_lattice(
    backbone: torch.nn.Module, target_hw: tuple[int, int], target_grid: tuple[int, int]
) -> None:
    """Make the patched lattice explicit so timm's resampler is a no-op."""
    patch_embed = getattr(backbone, "patch_embed", None)
    if patch_embed is not None:
        if hasattr(patch_embed, "img_size"):
            patch_embed.img_size = (int(target_hw[0]), int(target_hw[1]))
        if hasattr(patch_embed, "grid_size"):
            patch_embed.grid_size = (int(target_grid[0]), int(target_grid[1]))
        if hasattr(patch_embed, "num_patches"):
            patch_embed.num_patches = int(target_grid[0] * target_grid[1])


def encoder_position_identity(
    encoder: torch.nn.Module,
) -> dict[str, object] | None:
    """The recorded position identity, or ``None`` for a legacy/native load."""
    identity = getattr(encoder, POSITION_ATTR, None)
    return dict(identity) if isinstance(identity, Mapping) else None


def validate_position_identity(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a stored position identity."""
    if not isinstance(payload, Mapping):
        raise ValueError("position identity must be a mapping")
    if set(payload) != set(POSITION_FIELDS):
        raise ValueError(
            "position identity must hold exactly "
            f"{sorted(POSITION_FIELDS)}, got {sorted(payload)}"
        )
    policy = payload["policy"]
    if policy not in (NATIVE_POLICY, RESAMPLE_POLICY):
        raise ValueError(f"unknown position policy {policy!r}")
    identity: dict[str, Any] = {"policy": str(policy)}
    for name in ("native_input_hw", "target_input_hw", "native_grid_hw", "target_grid_hw"):
        values = payload[name]
        if not isinstance(values, (list, tuple)) or len(values) != 2:
            raise ValueError(f"position identity {name} must have two entries")
        pair: list[int] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"position identity {name} must hold positive integers"
                )
            pair.append(int(value))
        identity[name] = pair
    prefix = payload["prefix_tokens"]
    if isinstance(prefix, bool) or not isinstance(prefix, int) or prefix < 0:
        raise ValueError("position identity prefix_tokens must be a non-negative integer")
    identity["prefix_tokens"] = int(prefix)
    layout = payload["prefix_layout"]
    if layout not in _PREFIX_LAYOUTS:
        raise ValueError(
            f"position identity prefix_layout must be one of {_PREFIX_LAYOUTS}"
        )
    identity["prefix_layout"] = str(layout)
    native = tuple(identity["native_input_hw"])
    target = tuple(identity["target_input_hw"])
    if native == target and policy != NATIVE_POLICY:
        raise ValueError(
            "position identity resamples from a native size equal to its target; "
            "that is a native no-op"
        )
    if native != target and policy == NATIVE_POLICY:
        raise ValueError(
            "position identity changes input size but claims a native no-op"
        )
    return identity
