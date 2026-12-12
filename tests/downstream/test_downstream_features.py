"""Frozen final-CLS extraction (design §4.2) against the shared read path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.support.downstream import CHECKPOINT_NAME, write_downstream_fixture
from otuformer.downstream.classify.context import feature_identity
from otuformer.downstream.classify.data import validate_selection
from otuformer.downstream.classify.features import (
    FeatureIdentity,
    build_feature_table,
    extract_final_cls,
)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory) -> dict[str, Path]:
    return write_downstream_fixture(tmp_path_factory.mktemp("downstream"))


def train_selection(fixture):
    return validate_selection(
        fixture["train"], role="train", image_root=fixture["images"]
    )


def test_encoded_selection_keeps_validated_order_and_width(fixture) -> None:
    selection = train_selection(fixture)

    batch = extract_final_cls(fixture["checkpoint"], selection, branch="teacher")

    assert list(batch.table.ids) == list(selection.ids)
    assert batch.table.dimensions == batch.table.matrix.shape[1]
    assert batch.table.dimensions > 0
    assert np.isfinite(batch.table.matrix).all()


def test_identity_records_the_consumed_checkpoint_and_branch(fixture) -> None:
    selection = train_selection(fixture)

    batch = extract_final_cls(fixture["checkpoint"], selection)

    identity = batch.identity
    assert isinstance(identity, FeatureIdentity)
    assert identity.mode == "checkpoint"
    assert identity.branch == "model_state_dict"
    assert identity.layer == "backbone.final_norm.cls_token_0"
    assert identity.image_size == 32
    assert identity.checkpoint_sha256 and len(identity.checkpoint_sha256) == 64
    assert identity.width == batch.table.dimensions
    assert batch.settings["token_mode"] == "cls"
    assert batch.settings["use_projector_output"] is False
    assert batch.settings["feature_layer"] is None


def test_features_are_deterministic_across_runs(fixture) -> None:
    selection = train_selection(fixture)

    first = extract_final_cls(fixture["checkpoint"], selection)
    second = extract_final_cls(fixture["checkpoint"], selection)

    assert np.array_equal(first.table.matrix, second.table.matrix)


@pytest.mark.parametrize("profile", ["conservative", "global-barcode"])
def test_augmented_views_are_epoch_seeded_and_worker_independent(fixture, profile) -> None:
    import torch
    from torch.utils.data import DataLoader
    from otuformer.downstream.classify.features import AugmentedImageDataset

    selection = train_selection(fixture)
    def views(epoch, workers):
        rows = AugmentedImageDataset(selection, 32, profile, 42, epoch)
        return list(DataLoader(rows, batch_size=len(rows), num_workers=workers))[0][0]

    first = views(2, 0)
    torch.testing.assert_close(first, views(2, 1), rtol=0, atol=0)
    assert not torch.equal(first, views(3, 0))


def test_backbone_parameters_stay_frozen(fixture, monkeypatch) -> None:
    from otuformer.downstream.classify import features as module

    captured: dict[str, bool] = {}
    original = module.load_checkpoint_encoder

    def observe(*args, **kwargs):
        encoder, architecture = original(*args, **kwargs)
        # Record the state the encoder had when it left the loader; the
        # extraction itself freezes everything and extracts under no_grad.
        captured["trainable_at_load"] = any(
            parameter.requires_grad for parameter in encoder.parameters()
        )
        return encoder, architecture

    monkeypatch.setattr(module, "load_checkpoint_encoder", observe)

    batch = extract_final_cls(fixture["checkpoint"], train_selection(fixture))

    assert captured["trainable_at_load"] is True
    assert batch.settings["frozen_parameters"] is True
    assert np.isfinite(batch.table.matrix).all()


def test_student_branch_is_recorded_when_requested(fixture, tmp_path: Path) -> None:
    import torch

    payload = torch.load(fixture["checkpoint"], map_location="cpu")
    payload["student"] = payload["model_state_dict"]
    student_path = tmp_path / "student.ckpt"
    torch.save(payload, student_path)

    batch = extract_final_cls(student_path, train_selection(fixture), branch="student")

    assert batch.identity.branch == "student"
    assert batch.settings["requested_student"] is True
    assert batch.settings["source_key"] == "student"


def test_unknown_branch_is_rejected(fixture) -> None:
    with pytest.raises(ValueError, match="branch"):
        extract_final_cls(
            fixture["checkpoint"], train_selection(fixture), branch="ema"
        )


def test_missing_image_root_fails_before_encoding(fixture) -> None:
    selection = validate_selection(fixture["train"], role="train")

    with pytest.raises(ValueError, match="image"):
        extract_final_cls(fixture["checkpoint"], selection)


def test_unsupported_backbone_fails_explicitly(tmp_path: Path, fixture) -> None:
    import torch

    payload = torch.load(fixture["checkpoint"], map_location="cpu")
    payload["config"]["model_name"] = "resnet18"
    broken = tmp_path / "broken.ckpt"
    torch.save(payload, broken)

    with pytest.raises(Exception):
        extract_final_cls(broken, train_selection(fixture))


def test_parity_with_extract_token_mode_cls(fixture) -> None:
    """The downstream read must equal ``extract --token-mode cls`` exactly."""
    from otuformer.embedding.extractor import extract_embeddings

    selection = train_selection(fixture)
    ours = extract_final_cls(fixture["checkpoint"], selection)

    exported = extract_embeddings(
        fixture["checkpoint"],
        fixture["images"],
        extract_size=32,
        device="cpu",
        extract_csv=fixture["train"],
        token_mode="cls",
        use_projector_output=False,
        num_workers=0,
    )

    exported_dims = exported.filter(like="dim_").to_numpy()
    assert exported["id"].tolist() == list(ours.table.ids)
    assert exported_dims.shape == ours.table.matrix.shape
    assert np.allclose(exported_dims, ours.table.matrix, atol=1e-5)


def test_feature_batch_exposes_a_reusable_table(fixture) -> None:
    batch = extract_final_cls(fixture["checkpoint"], train_selection(fixture))

    index = batch.table.row_index()

    assert set(index) == set(batch.selection.ids)
    assert batch.table.sha256 and len(batch.table.sha256) == 64


def test_identity_and_hash_bind_the_consumed_checkpoint_and_values(fixture) -> None:
    """Design §4.2: a reused head/threshold must pin the real feature source."""
    batch = extract_final_cls(fixture["checkpoint"], train_selection(fixture))
    identity = feature_identity(
        {"checkpoint": fixture["checkpoint"], "feature_id": None}, batch.table
    )
    assert identity["checkpoint_sha256"] == batch.identity.checkpoint_sha256
    assert identity["branch"] == "model_state_dict"
    assert identity["image_size"] == 32
    assert identity["width"] == batch.table.dimensions

    changed = batch.table.matrix.copy()
    changed[0, 0] += 1.0
    other = build_feature_table(
        changed, list(batch.table.ids), fixture["checkpoint"]
    )
    assert other.sha256 != batch.table.sha256

def test_missing_explicit_ssl_branch_fails_without_shared_fallback(fixture, tmp_path):
    import torch
    from otuformer.downstream.classify.features import prepare_encoder
    payload = torch.load(fixture["checkpoint"], weights_only=False)
    payload["teacher"] = payload.pop("model_state_dict")
    path = tmp_path / "teacher-only.pth"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="no requested SSL branch"):
        prepare_encoder(path, branch="student", eval_transform="center-crop", model_name="vit_tiny_patch16_224", image_size=None)


def test_per_layer_table_identity_resolves_its_own_entry(tmp_path):
    """A nested table's identity comes from its feature_outputs entry."""
    import hashlib
    import json

    from otuformer.downstream.classify.data import load_feature_table

    run = tmp_path / "run"
    directory = run / "layers" / "blocks.11"
    directory.mkdir(parents=True)
    table = directory / "embeddings.csv"
    table.write_text("id,dim_0,dim_1\na,1.0,0.0\nb,0.0,1.0\n", encoding="utf-8")
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    record = {
        "command": "extract",
        "artifacts": [{"path": "layers/blocks.11/embeddings.csv", "sha256": digest}],
        "used_files": [],
        "requested": {},
        "effective": {
            "feature_outputs": {
                "blocks.11": {
                    "table": "layers/blocks.11/embeddings.csv",
                    "sources": ["blocks.11"],
                    "channels": 2,
                    "stages": {"feature_norm": "backbone"},
                    "statistics": {},
                },
                "blocks.5": {
                    "table": "layers/blocks.5/embeddings.csv",
                    "sources": ["blocks.5"],
                    "channels": 2,
                    "stages": {"feature_norm": "backbone"},
                    "statistics": {},
                },
            }
        },
    }
    (run / "run_provenance.json").write_text(json.dumps(record), encoding="utf-8")

    loaded = load_feature_table(table)
    identity = loaded.identity
    source = identity["source"]
    # The supplied table, never the first or a global chain, decides the identity.
    assert source["feature_layer"] == "blocks.11"
    assert source["feature_layer_norm"] == "backbone.norm"
    assert source["feature_chain"]["output_dim"] == 2
    assert source["feature_chain"]["token_mode"] == "cls"
