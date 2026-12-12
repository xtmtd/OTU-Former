"""Decoder head: finer cells, coverage/alignment, v2 format and tuned blocks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from otuformer.downstream.segment.decoder import SegmentDecoder, decoder_patch_hw
from otuformer.downstream.segment.head import HEAD_FORMAT, _make_head, head_patch_hw, load_head
from otuformer.downstream.segment.records import ClassSchema

SCHEMA = ClassSchema.build(("Head",), (7,))


def test_decoder_predicts_at_the_finer_pitch():
    head = SegmentDecoder(16, 3, upsample=4)
    out = head(torch.zeros(16, 6, 5))
    assert tuple(out.shape) == (3, 24, 20)
    assert decoder_patch_hw((8, 8), 4) == (2, 2)
    assert head_patch_hw((8, 8), 4) == (2, 2)
    assert head_patch_hw((16, 16), 1) == (16, 16)
    with pytest.raises(ValueError, match="upsample must be"):
        decoder_patch_hw((8, 8), 3)


def test_make_head_dispatches_and_rejects_a_linear_upsample():
    linear = _make_head(8, 2, torch.device("cpu"), arch="linear")
    assert linear.__class__.__name__ == "Conv2d"
    decoder = _make_head(8, 2, torch.device("cpu"), arch="decoder", upsample=2)
    assert isinstance(decoder, SegmentDecoder) and decoder.upsample == 2
    from otuformer.downstream.segment.head import _validate_settings

    with pytest.raises(ValueError):
        _validate_settings({"arch": "linear", "upsample": 2, "max_epochs": 1, "learning_rate": 1e-3})
    # trainable blocks need a decoder, and the backbone rate needs trainable blocks
    with pytest.raises(ValueError):
        _validate_settings({"arch": "linear", "trainable_blocks": 1, "max_epochs": 1, "learning_rate": 1e-3})
    with pytest.raises(ValueError):
        _validate_settings({"arch": "decoder", "max_epochs": 1, "learning_rate": 1e-3,
                            "backbone_learning_rate": 1e-4})
    accepted = _validate_settings({"arch": "decoder", "trainable_blocks": 2,
                                   "max_epochs": 1, "learning_rate": 1e-3})
    assert accepted["upsample"] == 4
    assert accepted["backbone_learning_rate"] == pytest.approx(1e-4)


def test_v1_head_artifact_is_refused(tmp_path):
    payload = {
        "format": "segment-head-v1",
        "head": torch.nn.Conv2d(8, 2, 1).state_dict(),
        "schema": SCHEMA.to_json(),
        "feature": {},
        "network_size": 32,
    }
    torch.save(payload, tmp_path / "head.pth")
    with pytest.raises(ValueError, match="segment-head-v2"):
        load_head(tmp_path / "head.pth", expected_feature={})


@pytest.mark.parametrize("arch,upsample", [
    ("decodre", 1), ("linear", 4), ("decoder", 1), ("decoder", 3),
    (None, 1), ("linear", None), ("linear", True), ("decoder", 2.5),
])
def test_v2_architecture_metadata_rejected_at_load(tmp_path, arch, upsample):
    payload = {
        "format": HEAD_FORMAT, "feature": {}, "schema": SCHEMA.to_json(),
        "head": torch.nn.Conv2d(8, SCHEMA.class_count, 1).state_dict(),
        "tuned_blocks": 0, "tuned_names": [], "tuned": {}, "tuned_digest": None,
    }
    if arch is not None:
        payload["arch"] = arch
    if upsample is not None:
        payload["upsample"] = upsample
    path = tmp_path / "head.pth"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="arch|upsample"):
        load_head(path, expected_feature={})


def test_decoder_head_round_trip_writes_v2_metadata(tmp_path):
    contract = {
        "checkpoint_sha256": "c" * 64, "branch": "teacher",
        "model_name": "vit_small_patch8_224", "layer": "blocks.11",
        "norm": "backbone", "input_hw": [32, 32], "patch_hw": [8, 8],
        "grid_hw": [4, 4], "position": None, "product_id": None,
    }
    head = SegmentDecoder(8, SCHEMA.class_count, upsample=4)
    payload = {
        "format": HEAD_FORMAT, "arch": "decoder", "upsample": 4,
        "decoder": {"width": 64}, "tuned_blocks": 0, "tuned_names": [], "tuned": {},
        "tuned_digest": None,
        "selection": {"metric": "miou", "score_name": "foreground_miou", "score": 0.5},
        "head": head.state_dict(), "schema": SCHEMA.to_json(),
        "feature": contract, "network_size": 32,
    }
    torch.save(payload, tmp_path / "head.pth")
    loaded, schema, metadata = load_head(tmp_path / "head.pth", expected_feature=contract)
    assert schema == SCHEMA
    assert metadata["arch"] == "decoder" and metadata["upsample"] == 4
    assert isinstance(loaded, SegmentDecoder)
    descriptors = torch.zeros(8, 4, 4)
    assert tuple(loaded(descriptors).shape) == (SCHEMA.class_count, 16, 16)


def test_tuned_weights_round_trip_and_digest_mismatch_is_refused(tmp_path):
    from otuformer.downstream.segment.features import tuned_digest

    tuned = {"blocks.11": {"weight": torch.ones(2, 2, device="cpu")}}
    digest = tuned_digest(tuned)
    assert digest == tuned_digest(tuned)
    assert digest != tuned_digest({"blocks.11": {"weight": torch.zeros(2, 2)}})

    contract = {"checkpoint_sha256": "c" * 64, "branch": "teacher", "model_name": "m",
                "layer": "blocks.11", "norm": "backbone", "input_hw": [32, 32],
                "patch_hw": [8, 8], "grid_hw": [4, 4], "position": None, "product_id": None}
    payload = {
        "format": HEAD_FORMAT, "arch": "linear", "upsample": 1,
        "tuned_blocks": 1, "tuned_names": ["blocks.11"], "tuned": tuned, "tuned_digest": digest,
        "head": torch.nn.Conv2d(8, 2, 1).state_dict(), "schema": SCHEMA.to_json(),
        "feature": contract, "network_size": 32,
    }
    torch.save(payload, tmp_path / "head.pth")
    _, _, metadata = load_head(tmp_path / "head.pth", expected_feature=contract)
    assert metadata["tuned_digest"] == digest

    payload["tuned"] = {"blocks.11": {"weight": torch.zeros(2, 2)}}
    torch.save(payload, tmp_path / "bad.pth")
    with pytest.raises(ValueError, match="digest"):
        load_head(tmp_path / "bad.pth", expected_feature=contract)


def test_decoder_trains_end_to_end_and_reloads(tmp_path):
    """A decoder run must finish, select an epoch and write v2 metadata."""
    pytest.importorskip("pycocotools")
    from otuformer.downstream.segment.head import fit_head
    from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture
    from otuformer.downstream.segment.inputs import load_supervision

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    result = fit_head(
        _FakeSource(),
        train,
        val,
        out_dir=tmp_path / "fit",
        settings={"learning_rate": 0.01, "max_epochs": 1, "batch_size": 1,
                  "arch": "decoder", "upsample": 2},
    )
    payload = torch.load(tmp_path / "fit" / "head.pth", map_location="cpu", weights_only=True)
    assert payload["format"] == HEAD_FORMAT
    assert payload["arch"] == "decoder" and payload["upsample"] == 2
    assert payload["selection"]["metric"] == "miou"
    assert result["status"] == "completed"

    head, schema, metadata = load_head(
        tmp_path / "fit" / "head.pth", expected_feature=payload["feature"]
    )
    assert isinstance(head, SegmentDecoder) and metadata["upsample"] == 2
