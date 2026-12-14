"""Named complete-block presets and their ordered path identities."""

from __future__ import annotations

import pytest

from otuformer.vision.features import (
    PATCH_BLOCK_PRESETS,
    block_indices,
    resolve_block_preset,
)


def test_preset_paths_at_representative_depths() -> None:
    assert resolve_block_preset("last", 12) == ("blocks.11",)
    assert resolve_block_preset("last4", 12) == (
        "blocks.8",
        "blocks.9",
        "blocks.10",
        "blocks.11",
    )
    assert resolve_block_preset("distributed4", 12) == (
        "blocks.2",
        "blocks.5",
        "blocks.8",
        "blocks.11",
    )
    assert resolve_block_preset("distributed4", 24) == (
        "blocks.5",
        "blocks.11",
        "blocks.17",
        "blocks.23",
    )
    assert resolve_block_preset("last4", 4) == resolve_block_preset(
        "distributed4", 4
    ) == ("blocks.0", "blocks.1", "blocks.2", "blocks.3")


def test_every_supported_depth_yields_four_ordered_blocks() -> None:
    for depth in range(4, 65):
        last4 = block_indices(resolve_block_preset("last4", depth))
        distributed = block_indices(resolve_block_preset("distributed4", depth))
        for indices in (last4, distributed):
            assert len(indices) == 4
            assert len(set(indices)) == 4
            assert list(indices) == sorted(indices)
            assert indices[-1] == depth - 1
            assert min(indices) >= 0
        # At depths 4 and 5 both presets happen to name the same trailing
        # blocks; from depth 6 they diverge. Neither may be inferred from the
        # other, so the resolver always follows the preset's own formula.
        assert (last4 == distributed) is (depth in (4, 5))


def test_small_depth_and_unknown_preset_are_rejected() -> None:
    for preset in ("last4", "distributed4"):
        with pytest.raises(ValueError, match="at least 4"):
            resolve_block_preset(preset, 3)
    assert resolve_block_preset("last", 1) == ("blocks.0",)
    for depth in (0, -1, True, 12.0, "12", None):
        with pytest.raises(ValueError, match="positive integer"):
            resolve_block_preset("last", depth)  # type: ignore[arg-type]
    for preset in ("", "Last", "blocks.5", None):
        with pytest.raises(ValueError, match="unknown layer preset"):
            resolve_block_preset(preset, 12)  # type: ignore[arg-type]
    assert PATCH_BLOCK_PRESETS == ("last", "last4", "distributed4")


def test_block_indices_parses_only_complete_block_paths() -> None:
    for preset in PATCH_BLOCK_PRESETS:
        for depth in (4, 12, 24):
            paths = resolve_block_preset(preset, depth)
            assert block_indices(paths) == tuple(
                int(path.split(".")[1]) for path in paths
            )
    # Source order is the caller's choice; distributed4 is non-contiguous too.
    assert block_indices(("blocks.5", "blocks.0")) == (5, 0)
    for paths in (
        ("blocks",),
        ("blocks.x",),
        ("block.3",),
        ("blocks.-1",),
        ("blocks.5.1",),
        ("blocks.5", "blocks.5"),
        ("blocks.5", 5),
    ):
        with pytest.raises(ValueError):
            block_indices(paths)  # type: ignore[arg-type]
