"""Fine-tune block selection: exact ``--trainable-blocks``, legacy ratio, resume."""

from __future__ import annotations

import math
import re

import pytest
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.training.finetune_support import (
    _apply_backbone_freeze,
    _resolve_trainable_blocks,
    _validate_finetune_block_freeze,
    resolve_backbone_block_count,
)


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _flat(text: str) -> str:
    """Error text independent of Rich styling and panel borders.

    Colour escapes can sit inside a word, and the panel wraps long messages, so
    strip escapes and box borders before collapsing whitespace.
    """
    plain = ANSI_RE.sub("", text)
    for char in "\u2502\u2500\u256d\u256e\u2570\u256f":
        plain = plain.replace(char, " ")
    return " ".join(plain.split())


def _encoder():
    from otuformer.vision.model import OTUFormerEncoder

    return OTUFormerEncoder(
        model_name="vit_tiny_patch16_224", out_dim=16, pretrained=False, img_size=32
    )


def _trainable_by_block(model) -> list[bool]:
    return [
        all(p.requires_grad for p in block.parameters())
        for block in model.backbone.blocks
    ]


def test_exact_count_keeps_only_the_last_blocks_trainable() -> None:
    model = _encoder()
    _apply_backbone_freeze(model, freeze_ratio=0.7, trainable_blocks=3)
    flags = _trainable_by_block(model)
    assert flags == [False] * (len(flags) - 3) + [True] * 3


def test_zero_blocks_freezes_every_transformer_block() -> None:
    model = _encoder()
    _apply_backbone_freeze(model, freeze_ratio=0.0, trainable_blocks=0)
    assert _trainable_by_block(model) == [False] * len(model.backbone.blocks)


def test_legacy_ratio_keeps_its_floor_semantics() -> None:
    model = _encoder()
    blocks = len(model.backbone.blocks)
    _apply_backbone_freeze(model, freeze_ratio=0.7, trainable_blocks=None)
    frozen = int(math.floor(blocks * 0.7))
    assert _trainable_by_block(model) == [False] * frozen + [True] * (blocks - frozen)


def test_count_above_the_backbone_depth_is_rejected() -> None:
    model = _encoder()
    with pytest.raises(ValueError, match="exceeds"):
        _apply_backbone_freeze(
            model, freeze_ratio=0.0, trainable_blocks=len(model.backbone.blocks) + 1
        )


def test_depth_probe_matches_the_resolved_encoder() -> None:
    checkpoint = {"config": {"model_name": "vit_tiny_patch16_224"}}
    assert resolve_backbone_block_count(
        checkpoint, "vit_tiny_patch16_224"
    ) == len(_encoder().backbone.blocks)


def test_resume_requires_the_recorded_count() -> None:
    checkpoint = {"config": {"trainable_blocks": 3, "freeze_ratio": 0.75}}
    _validate_finetune_block_freeze(
        checkpoint, freeze_ratio=0.7, trainable_blocks=3
    )
    with pytest.raises(ValueError, match="trainable_blocks=3"):
        _validate_finetune_block_freeze(
            checkpoint, freeze_ratio=0.75, trainable_blocks=None
        )
    with pytest.raises(ValueError, match="trainable_blocks=3"):
        _validate_finetune_block_freeze(
            checkpoint, freeze_ratio=0.75, trainable_blocks=4
        )


def test_legacy_checkpoint_still_resumes_by_ratio() -> None:
    checkpoint = {"config": {"freeze_ratio": 0.5}}
    _validate_finetune_block_freeze(
        checkpoint, freeze_ratio=0.5, trainable_blocks=None
    )
    with pytest.raises(ValueError, match="freeze_ratio=0.5"):
        _validate_finetune_block_freeze(
            checkpoint, freeze_ratio=0.5, trainable_blocks=6
        )
    with pytest.raises(ValueError, match="freeze_ratio"):
        _validate_finetune_block_freeze(
            checkpoint, freeze_ratio=0.7, trainable_blocks=None
        )


def test_cli_rejects_both_block_selection_options(tmp_path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "finetune",
            "--trainable-blocks",
            "2",
            "--freeze-ratio",
            "0.5",
            "--out-dir",
            str(tmp_path / "out"),
            "--input-images-dir",
            str(tmp_path),
            "--train-data",
            str(tmp_path / "data.csv"),
        ],
    )
    assert result.exit_code != 0
    assert "cannot be used together" in _flat(result.output)
    assert "--freeze-ratio is deprecated" in _flat(result.output)


def test_cli_rejects_a_negative_block_count(tmp_path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "finetune",
            "--trainable-blocks",
            "-1",
            "--out-dir",
            str(tmp_path / "out"),
            "--input-images-dir",
            str(tmp_path),
            "--train-data",
            str(tmp_path / "data.csv"),
        ],
    )
    assert result.exit_code != 0
    assert "non-negative" in _flat(result.output)


def test_default_count_matches_the_historical_freeze_ratio_on_twelve_blocks() -> None:
    model = _encoder()
    blocks = len(model.backbone.blocks)
    assert blocks == 12  # vit_tiny: exactly where 0.7 and 4 coincide
    _apply_backbone_freeze(model, freeze_ratio=0.7, trainable_blocks=None)
    by_ratio = _trainable_by_block(model)
    model = _encoder()
    _apply_backbone_freeze(model, freeze_ratio=0.7, trainable_blocks=4)
    assert _trainable_by_block(model) == by_ratio


def test_default_count_is_used_for_a_new_run() -> None:
    assert _resolve_trainable_blocks(4, explicit=False, resumed_config=None) == 4


def test_explicit_count_wins_over_the_default() -> None:
    assert _resolve_trainable_blocks(6, explicit=True, resumed_config=None) == 6


def test_legacy_resume_keeps_the_ratio_path_when_nothing_is_given() -> None:
    assert (
        _resolve_trainable_blocks(
            4, explicit=False, resumed_config={"freeze_ratio": 0.5}
        )
        is None
    )


def test_block_recorded_checkpoint_keeps_the_count_on_resume() -> None:
    assert (
        _resolve_trainable_blocks(
            4,
            explicit=False,
            resumed_config={"freeze_ratio": 0.75, "trainable_blocks": 3},
        )
        == 4
    )
