"""Recipe resolution for the named patch-target source presets."""

from __future__ import annotations

import argparse

import pytest

from otuformer.training.patch_objective import (
    _PATCH_CONFIG_KEYS,
    _PATCH_RESUME_COMPARISON_KEYS,
    _resolve_patch_config,
    resolve_patch_target_sources,
)


def _args(**overrides):
    base = {
        "patch_loss": "masked-feature",
        "masking_strategy": "random",
        "mask_ratio": "auto",
        "ibot_prototypes": 512,
        "lambda_mask": 1.0,
        "patch_target_preset": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _saved(**overrides):
    base = {
        "patch_loss": "masked-feature",
        "masking_strategy": "random",
        "mask_ratio_requested": "auto",
        "mask_ratio_resolved": 0.30,
        "ibot_prototypes": None,
        "patch_target_layers": 4,
        "patch_center_momentum": None,
    }
    base.update(overrides)
    return {"config": base}


def test_preset_defaults_and_applicability_by_mode() -> None:
    masked = _resolve_patch_config(_args(), None)
    assert masked["patch_target_preset"] == "last4"
    # Pending until a depth is known; never persisted in this form.
    assert masked["patch_target_block_paths"] is None

    ibot = _resolve_patch_config(_args(patch_loss="ibot"), None)
    assert ibot["patch_target_preset"] == "last"
    assert ibot["patch_target_block_paths"] is None

    # masked-feature may also select the single final block.
    single = _resolve_patch_config(_args(patch_target_preset="last"), None)
    assert single["patch_target_preset"] == "last"
    for mode in ("none", "consistency"):
        with pytest.raises(ValueError, match="not applicable"):
            _resolve_patch_config(
                _args(patch_loss=mode, patch_target_preset="last4"), None
            )
        assert (
            _resolve_patch_config(_args(patch_loss=mode), None)[
                "patch_target_preset"
            ]
            is None
        )
    with pytest.raises(ValueError, match="Unsupported patch_target_preset"):
        _resolve_patch_config(_args(patch_target_preset="trailing"), None)

    # A known depth resolves the authoritative paths.
    resolved = _resolve_patch_config(_args(), None, depth=12)
    assert resolved["patch_target_block_paths"] == [
        "blocks.8",
        "blocks.9",
        "blocks.10",
        "blocks.11",
    ]


def test_resolve_patch_target_sources_matches_preset_and_depth() -> None:
    for preset, expected in (
        ("last", ("blocks.11",)),
        ("last4", ("blocks.8", "blocks.9", "blocks.10", "blocks.11")),
        (
            "distributed4",
            ("blocks.2", "blocks.5", "blocks.8", "blocks.11"),
        ),
    ):
        for mode in ("masked-feature", "ibot"):
            if mode == "masked-feature" and preset == "last":
                continue
            assert (
                resolve_patch_target_sources(
                    {"patch_loss": mode, "patch_target_preset": preset},
                    depth=12,
                )
                == expected
            )
    assert resolve_patch_target_sources(
        {"patch_loss": "none", "patch_target_preset": None}, depth=12
    ) == ()
    with pytest.raises(ValueError, match="at least 4"):
        resolve_patch_target_sources(
            {"patch_loss": "ibot", "patch_target_preset": "distributed4"},
            depth=3,
        )
    assert resolve_patch_target_sources(
        {"patch_loss": "masked-feature", "patch_target_preset": "last"},
        depth=12,
    ) == ("blocks.11",)
    with pytest.raises(ValueError, match="unresolved"):
        resolve_patch_target_sources(
            {"patch_loss": "ibot", "patch_target_preset": None}, depth=12
        )
    with pytest.raises(ValueError, match="contradict"):
        resolve_patch_target_sources(
            {
                "patch_loss": "masked-feature",
                "patch_target_preset": "last4",
                "patch_target_block_paths": ["blocks.0", "blocks.1", "blocks.2", "blocks.3"],
            },
            depth=12,
        )
    assert "patch_target_preset" in _PATCH_CONFIG_KEYS
    assert "patch_target_block_paths" in _PATCH_CONFIG_KEYS
    assert "patch_target_preset" in _PATCH_RESUME_COMPARISON_KEYS
    assert "patch_target_block_paths" in _PATCH_RESUME_COMPARISON_KEYS


def test_legacy_records_map_to_preserved_recipes() -> None:
    masked = _resolve_patch_config(argparse.Namespace(), _saved())
    assert masked["patch_target_preset"] == "last4"
    assert masked["patch_target_block_paths"] is None
    assert (
        _resolve_patch_config(argparse.Namespace(), _saved(), depth=12)[
            "patch_target_block_paths"
        ]
        == ["blocks.8", "blocks.9", "blocks.10", "blocks.11"]
    )

    legacy_ibot = _saved(
        patch_loss="ibot",
        patch_target_layers=None,
        ibot_prototypes=512,
        patch_center_momentum=0.9,
    )
    ibot = _resolve_patch_config(argparse.Namespace(), legacy_ibot)
    assert ibot["patch_target_preset"] == "last"
    assert _resolve_patch_config(
        argparse.Namespace(), legacy_ibot, depth=12
    )["patch_target_block_paths"] == ["blocks.11"]

    with pytest.raises(ValueError, match="Cannot resume"):
        _resolve_patch_config(
            _args(patch_target_preset="distributed4"), _saved()
        )
    with pytest.raises(ValueError, match="Cannot resume"):
        _resolve_patch_config(
            _args(patch_loss="ibot", ibot_prototypes=512, patch_target_preset="last4"),
            legacy_ibot,
        )
    accepted = _resolve_patch_config(
        _args(patch_target_preset="last4"), _saved()
    )
    assert accepted["patch_target_preset"] == "last4"


def test_partial_or_contradictory_metadata_is_rejected() -> None:
    with pytest.raises(ValueError, match="only one of"):
        _resolve_patch_config(
            argparse.Namespace(), _saved(patch_target_preset="last4")
        )
    with pytest.raises(ValueError, match="patch_target_preset"):
        _resolve_patch_config(
            argparse.Namespace(),
            _saved(patch_target_block_paths=["blocks.8"]),
        )
    with pytest.raises(ValueError, match="patch_target_preset"):
        _resolve_patch_config(
            argparse.Namespace(),
            _saved(
                patch_target_preset="trailing",
                patch_target_block_paths=["blocks.8"],
            ),
        )
    with pytest.raises(ValueError, match="needs 4 block paths"):
        _resolve_patch_config(
            argparse.Namespace(),
            _saved(
                patch_target_preset="last4",
                patch_target_block_paths=["blocks.11"],
            ),
        )
    with pytest.raises(ValueError, match="historical four-block"):
        _resolve_patch_config(
            argparse.Namespace(), _saved(patch_target_layers=2)
        )
    # The saved identity must agree with the actual depth when it is known.
    with pytest.raises(ValueError, match="contradict"):
        _resolve_patch_config(
            argparse.Namespace(),
            _saved(
                patch_target_preset="last4",
                patch_target_block_paths=[
                    "blocks.0",
                    "blocks.1",
                    "blocks.2",
                    "blocks.3",
                ],
            ),
            depth=12,
        )
    with pytest.raises(ValueError, match="no patch target"):
        _resolve_patch_config(
            argparse.Namespace(),
            _saved(
                patch_loss="consistency",
                masking_strategy=None,
                patch_target_layers=None,
                patch_target_preset="last4",
                patch_target_block_paths=["blocks.11"],
            ),
        )


def test_patch_target_import_direction() -> None:
    """Master design §2.2: behaviour stays in its domain, extras stay level."""
    import ast
    from pathlib import Path

    source_root = Path(__file__).resolve().parents[2] / "src" / "otuformer"
    features = ast.parse(
        (source_root / "vision" / "features.py").read_text(encoding="utf-8")
    )
    imported = set()
    for node in ast.walk(features):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(
                f"{node.module}.{alias.name}" for alias in node.names
            )
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert not {
        name
        for name in imported
        if name.startswith(("otuformer.training", "otuformer.cli", "training", "cli"))
        or ".training" in name
        or ".cli" in name
    }

    patch_objective = ast.parse(
        (source_root / "training" / "patch_objective.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(patch_objective):
        modules = []
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        elif isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        for module in modules:
            assert not module.startswith(("otuformer.cli", "cli")), module


def test_present_null_target_metadata_is_not_a_legacy_fallback() -> None:
    """Key presence, not a null value, decides whether a record is new-format."""
    with pytest.raises(ValueError, match="null patch target metadata"):
        _resolve_patch_config(
            argparse.Namespace(),
            _saved(patch_target_preset=None, patch_target_block_paths=None),
        )
    with pytest.raises(ValueError, match="only one of"):
        _resolve_patch_config(
            argparse.Namespace(), _saved(patch_target_block_paths=None)
        )
    # A new-format record without a patch target is valid and stays inapplicable.
    inapplicable = _resolve_patch_config(
        argparse.Namespace(),
        _saved(
            patch_loss="consistency",
            masking_strategy=None,
            patch_target_layers=None,
            patch_target_preset=None,
            patch_target_block_paths=None,
        ),
    )
    assert inapplicable["patch_target_preset"] is None
    assert inapplicable["patch_loss"] == "consistency"


def test_target_metadata_without_a_patch_recipe_is_rejected() -> None:
    config = _saved(patch_target_preset="distributed4", patch_target_block_paths=["blocks.1"])
    del config["config"]["patch_loss"]
    with pytest.raises(ValueError, match="without a patch recipe"):
        _resolve_patch_config(argparse.Namespace(), config)


def test_historical_layer_marker_only_names_the_four_block_recipe() -> None:
    """`patch_target_layers` must never claim sources the run did not use."""
    assert _resolve_patch_config(_args(), None)["patch_target_layers"] == 4
    assert (
        _resolve_patch_config(_args(patch_target_preset="last"), None)[
            "patch_target_layers"
        ]
        is None
    )
    assert (
        _resolve_patch_config(_args(patch_target_preset="distributed4"), None)[
            "patch_target_layers"
        ]
        is None
    )
    assert (
        _resolve_patch_config(
            _args(patch_loss="ibot", patch_target_preset="last4"), None
        )["patch_target_layers"]
        is None
    )


def test_saved_layer_marker_must_agree_with_the_saved_preset() -> None:
    with pytest.raises(ValueError, match="must record 4"):
        _resolve_patch_config(
            argparse.Namespace(),
            _saved(
                patch_target_preset="last4",
                patch_target_block_paths=[
                    "blocks.8",
                    "blocks.9",
                    "blocks.10",
                    "blocks.11",
                ],
                patch_target_layers=None,
            ),
        )
    for preset, paths in (
        ("last", ["blocks.11"]),
        ("distributed4", ["blocks.2", "blocks.5", "blocks.8", "blocks.11"]),
    ):
        with pytest.raises(ValueError, match="did not use"):
            _resolve_patch_config(
                argparse.Namespace(),
                _saved(
                    patch_target_preset=preset,
                    patch_target_block_paths=paths,
                    patch_target_layers=4,
                ),
            )
