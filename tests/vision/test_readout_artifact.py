"""Immutable fitted readout artifact codec tests (Task 2)."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest
import torch

from otuformer.vision.features import (
    cls_feature_contract_sha256,
    resolve_cls_readout_choice,
    resolve_cls_readout_contract,
)
from otuformer.vision.model import OTUFormerEncoder
from otuformer.vision.readout_artifact import (
    READOUT_ARTIFACT_FORMAT,
    artifact_digest,
    backbone_state_sha256,
    build_readout_artifact,
    fitted_state_sha256,
    load_readout_artifact,
    readout_artifact_filename,
    readout_binding,
    save_readout_artifact,
    validate_readout_artifact_payload,
    validate_readout_binding,
)


def _contract(aggregation="weighted-sum", preset="last4", patch=False):
    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=8,
        pretrained=False,
        img_size=32,
    )
    choice = resolve_cls_readout_choice(preset, aggregation, patch)
    return resolve_cls_readout_contract(
        encoder,
        32,
        choice,
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
    )


def _context(contract, **overrides):
    base = {
        "encoder_sha256": "1" * 64,
        "encoder_format": "legacy-checkpoint",
        "branch": "teacher",
        "input_hw": [32, 32],
        "eval_transform": "center-crop",
        "patch_hw": [16, 16],
        "patch_grid_hw": [2, 2],
        "prefix_tokens": int(contract.prefix_tokens),
        "register_tokens": 0,
        "source_checkpoint_sha256": "2" * 64,
        "adapted_backbone_sha256": None,
    }
    base.update(overrides)
    return base


def _artifact(aggregation="weighted-sum", state=None, **kwargs):
    contract = _contract(aggregation)
    context = _context(contract, **kwargs)
    if aggregation == "weighted-sum":
        fitted = state or {"layer_weight_logits": torch.tensor([0.1, -0.2, 0.3, 0.0])}
    else:
        fitted = None
    return contract, build_readout_artifact(
        contract,
        run_id="run-1",
        selected_epoch=2,
        update_count=5,
        feature_context=context,
        fitted_state=fitted,
    )


def test_envelope_fields_and_fixed_absent_state():
    contract, weighted = _artifact()
    payload = weighted.payload()
    assert payload["format"] == READOUT_ARTIFACT_FORMAT
    assert payload["feature_contract"] == contract.to_json()
    assert payload["feature_contract_sha256"] == cls_feature_contract_sha256(contract)
    assert "fitted_state" in payload
    assert payload["fitted_state_sha256"] == fitted_state_sha256(
        payload["fitted_state"]
    )
    assert payload["artifact_digest"] == artifact_digest(weighted)
    assert validate_readout_artifact_payload(payload) == weighted

    _, fixed = _artifact("mean")
    fixed_payload = fixed.payload()
    assert "fitted_state" not in fixed_payload
    assert fixed_payload["fitted_state_sha256"] == hashlib.sha256(b"").hexdigest()
    assert validate_readout_artifact_payload(fixed_payload) == fixed


def test_fitted_state_hash_is_order_independent_canonical_and_strict():
    a = torch.tensor([1.0, 2.0], dtype=torch.float32)
    b = torch.tensor([[3, 4]], dtype=torch.int64)
    forward = fitted_state_sha256({"a": a, "b": b})
    reverse = fitted_state_sha256({"b": b, "a": a})
    assert forward == reverse
    noncontiguous = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
    canonical = noncontiguous.contiguous()
    assert fitted_state_sha256({"x": noncontiguous}) == fitted_state_sha256({"x": canonical})
    assert fitted_state_sha256({}) == hashlib.sha256(b"").hexdigest()
    for bad in (
        {"x": torch.tensor([1.0, float("nan")])},
        {"x": torch.tensor([1.0, float("inf")])},
        {"": torch.zeros(1)},
        {"x": torch.zeros(1, dtype=torch.complex64)},
    ):
        with pytest.raises(ValueError):
            fitted_state_sha256(bad)
    with pytest.raises(ValueError, match="mapping"):
        fitted_state_sha256([("x", torch.zeros(1))])  # type: ignore[arg-type]


def test_backbone_state_digest_is_canonical_tensor_state_hash():
    state = {"backbone.a": torch.ones(2), "backbone.b": torch.zeros(3, dtype=torch.int64)}
    assert backbone_state_sha256(state) == fitted_state_sha256(state)


def test_mutations_change_digest_and_invalidate_old_binding(tmp_path):
    contract, artifact = _artifact()
    target, binding = save_readout_artifact(tmp_path, artifact)
    original_digest = artifact.artifact_digest
    changed_state = build_readout_artifact(
        contract,
        run_id="run-1",
        selected_epoch=2,
        update_count=5,
        feature_context=artifact.feature_context,
        fitted_state={"layer_weight_logits": torch.tensor([0.1, -0.2, 0.3, 0.01])},
    )
    assert changed_state.artifact_digest != original_digest
    with pytest.raises(ValueError, match="artifact_digest"):
        validate_readout_binding(binding, changed_state, run_root=tmp_path)
    changed_header = build_readout_artifact(
        contract,
        run_id="run-1",
        selected_epoch=3,
        update_count=5,
        feature_context=artifact.feature_context,
        fitted_state=artifact.fitted_state,
    )
    assert changed_header.artifact_digest != original_digest
    changed_context = build_readout_artifact(
        contract,
        run_id="run-1",
        selected_epoch=2,
        update_count=5,
        feature_context=_context(contract, branch="student"),
        fitted_state=artifact.fitted_state,
    )
    assert changed_context.artifact_digest != original_digest
    assert target.exists()


def test_reserializing_same_semantic_payload_keeps_identity(tmp_path):
    _, artifact = _artifact()
    first = save_readout_artifact(tmp_path, artifact)
    second = save_readout_artifact(tmp_path, artifact)
    assert first[0] == second[0]
    assert first[1] == second[1]
    loaded = load_readout_artifact(tmp_path, first[1])
    assert loaded == artifact
    # A different Torch container ordering/bytes with the same semantic payload
    # still validates to the same digest when read from another root.
    other = tmp_path / "other"
    other.mkdir()
    payload = artifact.payload()
    torch.save(
        {
            "artifact_digest": payload["artifact_digest"],
            "run_id": payload["run_id"],
            "format": payload["format"],
            "selected_epoch": payload["selected_epoch"],
            "update_count": payload["update_count"],
            "feature_contract": payload["feature_contract"],
            "feature_contract_sha256": payload["feature_contract_sha256"],
            "feature_context": payload["feature_context"],
            "fitted_state": payload["fitted_state"],
            "fitted_state_sha256": payload["fitted_state_sha256"],
        },
        other / "custom.pth",
    )
    custom_binding = dict(first[1])
    custom_binding["artifact_path"] = "custom.pth"
    # Binding basename must still be the immutable artifact filename.
    with pytest.raises(ValueError):
        load_readout_artifact(other, custom_binding)
    loaded_other = validate_readout_artifact_payload(torch.load(other / "custom.pth", weights_only=True))
    assert loaded_other.artifact_digest == artifact.artifact_digest


def test_unknown_format_and_malformed_context_fail_before_tensors():
    _, artifact = _artifact()
    bad_format = artifact.payload()
    bad_format["format"] = "otuformer.global-readout.v1"
    with pytest.raises(ValueError, match="unsupported"):
        validate_readout_artifact_payload(bad_format)
    bad_context = artifact.payload()
    bad_context["feature_context"] = dict(artifact.feature_context)
    bad_context["feature_context"]["extra"] = 1
    with pytest.raises(ValueError, match="feature_context"):
        validate_readout_artifact_payload(bad_context)
    wrong_contract = artifact.payload()
    wrong_contract["feature_contract_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="feature_contract_sha256"):
        validate_readout_artifact_payload(wrong_contract)


def test_relative_path_traversal_absolute_and_symlink_escape_rejected(tmp_path):
    _, artifact = _artifact()
    target, binding = save_readout_artifact(tmp_path, artifact)
    filename = readout_artifact_filename(artifact)
    for bad in (
        f"../{filename}",
        f"/tmp/{filename}",
        f"readouts\\{filename}",
        f"C:/{filename}",
        f"readouts/./{filename}",
    ):
        broken = dict(binding)
        broken["artifact_path"] = bad
        with pytest.raises(ValueError):
            validate_readout_binding(broken, artifact, run_root=tmp_path)
    link_root = tmp_path / "linkroot"
    (link_root / "readouts").mkdir(parents=True)
    outside = tmp_path / "outside.pth"
    shutil.copyfile(target, outside)
    (link_root / "readouts" / filename).symlink_to(outside)
    escaped = dict(binding)
    with pytest.raises(ValueError, match="escapes"):
        validate_readout_binding(escaped, artifact, run_root=link_root)


def test_moving_complete_run_preserves_resolution_and_missing_fails(tmp_path):
    _, artifact = _artifact()
    root = tmp_path / "run"
    target, binding = save_readout_artifact(root, artifact)
    moved = tmp_path / "moved"
    shutil.move(str(root), str(moved))
    resolved = validate_readout_binding(binding, artifact, run_root=moved)
    assert resolved == (moved / "readouts" / readout_artifact_filename(artifact)).resolve()
    loaded = load_readout_artifact(moved, binding)
    assert loaded == artifact
    target = moved / binding["artifact_path"]
    target.unlink()
    with pytest.raises(FileNotFoundError):
        load_readout_artifact(moved, binding)
    with pytest.raises(FileNotFoundError):
        validate_readout_binding(binding, artifact, run_root=moved)


def test_wrong_binding_fields_and_missing_companion_rejected(tmp_path):
    _, artifact = _artifact()
    target, binding = save_readout_artifact(tmp_path, artifact)
    for field, value in (
        ("run_id", "other"),
        ("selected_epoch", 1),
        ("update_count", 9),
        ("namespace", "x"),
    ):
        broken = dict(binding)
        if field == "namespace":
            broken["artifact_digest"] = "0" * 64
        else:
            broken[field] = value
        with pytest.raises(ValueError):
            load_readout_artifact(tmp_path, broken)
    missing_field = dict(binding)
    missing_field.pop("artifact_path")
    with pytest.raises(ValueError):
        load_readout_artifact(tmp_path, missing_field)


def test_fixed_artifact_missing_fitted_state_is_required_and_rejected(tmp_path):
    _, fixed = _artifact("mean")
    payload = fixed.payload()
    payload["fitted_state"] = {"layer_weight_logits": torch.zeros(4)}
    with pytest.raises(ValueError, match="omit fitted_state"):
        validate_readout_artifact_payload(payload)
    contract = _contract("weighted-sum")
    with pytest.raises(ValueError, match="layer_weight_logits"):
        build_readout_artifact(
            contract,
            run_id="r",
            selected_epoch=1,
            update_count=0,
            feature_context=_context(contract),
            fitted_state={},
        )


def test_nonfinite_and_wrong_length_logits_rejected():
    contract = _contract("weighted-sum")
    for logits in (
        torch.zeros(3),
        torch.tensor([1.0, float("nan"), 0.0, 0.0]),
        torch.zeros(4, dtype=torch.float64),
    ):
        with pytest.raises(ValueError):
            build_readout_artifact(
                contract,
                run_id="r",
                selected_epoch=1,
                update_count=0,
                feature_context=_context(contract),
                fitted_state={"layer_weight_logits": logits},
            )
    _, artifact = _artifact()
    payload = artifact.payload()
    payload["fitted_state"] = {"layer_weight_logits": torch.zeros(3)}
    with pytest.raises(ValueError, match="shape"):
        validate_readout_artifact_payload(payload)


def test_staged_write_failure_leaves_no_valid_target(tmp_path, monkeypatch):
    _, artifact = _artifact()
    real_save = torch.save

    def corrupt(obj, target):
        with open(target, "wb") as handle:
            handle.write(b"not a torch file")
        return None

    monkeypatch.setattr(torch, "save", corrupt)
    with pytest.raises(ValueError, match="unreadable"):
        save_readout_artifact(tmp_path, artifact)
    directory = tmp_path / "readouts"
    assert not list(directory.glob("*.pth"))
    assert not list(directory.glob("*.part"))
    monkeypatch.setattr(torch, "save", real_save)
    target, binding = save_readout_artifact(tmp_path, artifact)
    assert target.is_file()


def test_expected_contract_and_context_validation(tmp_path):
    contract, artifact = _artifact()
    target, binding = save_readout_artifact(tmp_path, artifact)
    loaded = load_readout_artifact(
        tmp_path,
        binding,
        expected_contract=contract,
        expected_context=artifact.feature_context,
    )
    assert loaded == artifact
    with pytest.raises(ValueError, match="context"):
        load_readout_artifact(
            tmp_path,
            binding,
            expected_context=_context(contract, branch="student"),
        )
    other = _contract("mean")
    with pytest.raises(ValueError, match="contract"):
        load_readout_artifact(tmp_path, binding, expected_contract=other)


def test_readout_artifact_rejects_extraction_only_contracts():
    encoder = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=8,
        pretrained=False,
        img_size=32,
    )
    from otuformer.vision.features import resolve_cls_feature_contract

    extraction = resolve_cls_feature_contract(
        encoder,
        32,
        ("blocks.11",),
        norm="none",
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
    )
    context = _context(extraction)
    with pytest.raises(ValueError, match="source preset|norm 'backbone'"):
        build_readout_artifact(
            extraction,
            run_id="run-1",
            selected_epoch=1,
            update_count=0,
            feature_context=context,
        )
    after = resolve_cls_feature_contract(
        encoder,
        32,
        ("blocks.10", "blocks.11"),
        aggregation="mean",
        norm_order="after-aggregation",
        normalization={"mean": [], "std": [], "space": "unspecified"},
        model_identity={},
    )
    with pytest.raises(ValueError, match="source preset|norm_order"):
        build_readout_artifact(
            after,
            run_id="run-1",
            selected_epoch=1,
            update_count=0,
            feature_context=_context(after),
        )
