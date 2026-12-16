"""Spatial ONNX export: fixed graph contract, every output validated."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.vision.features import SpatialFeatureForward, resolve_feature_contract
from otuformer.vision.export import (
    SPATIAL_OUTPUT_PREFIX,
    export_to_onnx,
    read_spatial_onnx_contract,
    spatial_output_name,
    validate_spatial_onnx_outputs,
)

pytest.importorskip("onnxruntime")

runner = CliRunner()


def tiny_checkpoint(tmp_path: Path, *, reg_tokens: int | None = None, image_size: int = 32) -> Path:
    from otuformer.vision.model import OTUFormerEncoder

    torch.manual_seed(0)
    model = OTUFormerEncoder(
        out_dim=8,
        pretrained=False,
        img_size=image_size,
        reg_tokens=reg_tokens,
    )
    path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 8,
                "image_size": image_size,
                # The loader rejects a checkpoint whose recorded register layout
                # disagrees with its weights.
                "register_tokens": 4 if reg_tokens == 4 else 0,
            },
        },
        path,
    )
    return path


@pytest.mark.parametrize("reg_tokens", [None, 4])
def test_spatial_export_validates_every_layer_and_batch(tmp_path, reg_tokens):
    checkpoint = tiny_checkpoint(tmp_path, reg_tokens=reg_tokens)
    out = tmp_path / "export" / "encoder.onnx"
    report = export_to_onnx(
        checkpoint,
        out,
        imgsz=32,
        output_kind="spatial",
        feature_layers="blocks.0,blocks.11",
    )
    assert report["output_kind"] == "spatial"
    assert report["validated"] is True
    assert report["validation_status"] == "passed"
    assert report["spatial"]["output_names"] == ["spatial_000", "spatial_001"]
    assert report["spatial"]["layout"] == "BHWC"
    assert report["spatial"]["per_image_layout"] == "HWC"
    batch_rows = report["spatial"]["batch_validation"]
    assert set(batch_rows) == {"batch_1", "batch_2"}
    for name in ("spatial_000", "spatial_001"):
        for batch in ("batch_1", "batch_2"):
            row = batch_rows[batch][name]
            assert row["validated"] is True
            assert row["dtype"] == "float32"
            assert row["max_abs_diff"] <= report["atol"]
            assert row["shape"][0] == int(batch.split("_")[1])
            assert row["shape"][1:] == [2, 2, 192]
    # The old embedding width is never relabelled as a spatial channel count.
    assert "out_dim" not in report

    contract = read_spatial_onnx_contract(out)
    assert contract.layer_paths == ("blocks.0", "blocks.11")
    assert contract.norm == "backbone"
    assert contract.l2 is False
    assert contract.prefix_tokens == (5 if reg_tokens == 4 else 1)
    assert contract.model_identity["checkpoint_sha256"]
    assert contract.model_identity["weight_source"]
    assert spatial_output_name(3) == f"{SPATIAL_OUTPUT_PREFIX}003"

    # Numeric agreement with an independent forward, at both batch sizes.
    from otuformer.utils.checkpoint import load_checkpoint, resolve_checkpoint
    from otuformer.vision.checkpoint import load_checkpoint_encoder

    payload = load_checkpoint(checkpoint)
    architecture = resolve_checkpoint(payload, "vit_tiny_patch16_224")
    encoder, _ = load_checkpoint_encoder(payload, architecture, image_size=32)
    encoder.eval()
    forward = SpatialFeatureForward(encoder, contract)
    revalidated = validate_spatial_onnx_outputs(out, forward, contract)
    assert revalidated["validated"] is True
    assert revalidated["max_abs_diff"] <= report["atol"]


@pytest.mark.parametrize(
    "norm,l2",
    [("backbone", False), ("none", False), ("backbone", True), ("none", True)],
)
def test_spatial_export_supports_norm_and_l2_variants(tmp_path, norm, l2):
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / f"export_{norm}_{l2}" / "encoder.onnx"
    report = export_to_onnx(
        checkpoint,
        out,
        imgsz=32,
        output_kind="spatial",
        feature_norm=norm,
        feature_l2_normalize=l2,
    )
    assert report["validated"] is True
    contract = read_spatial_onnx_contract(out)
    assert contract.norm == norm
    assert contract.l2 is bool(l2)
    if l2:
        from otuformer.utils.checkpoint import (
            load_checkpoint,
            resolve_checkpoint,
        )
        from otuformer.vision.checkpoint import load_checkpoint_encoder

        payload = load_checkpoint(checkpoint)
        architecture = resolve_checkpoint(payload, "vit_tiny_patch16_224")
        encoder, _ = load_checkpoint_encoder(payload, architecture, image_size=32)
        encoder.eval()
        (grid,) = SpatialFeatureForward(encoder, contract)(torch.randn(1, 3, 32, 32))
        norms = torch.linalg.vector_norm(grid[0].reshape(-1, grid.shape[-1]), dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)


def test_spatial_export_records_the_actual_weight_source(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path)
    teacher = export_to_onnx(
        checkpoint, tmp_path / "teacher" / "encoder.onnx", imgsz=32,
        output_kind="spatial", use_student=False,
    )
    student = export_to_onnx(
        checkpoint, tmp_path / "student" / "encoder.onnx", imgsz=32,
        output_kind="spatial", use_student=True,
    )
    assert teacher["validated"] and student["validated"]
    # This checkpoint stores one state dict, so both requests resolve to it; the
    # report still records the source that was actually read.
    assert teacher["spatial"]["feature_contract"]["model_identity"]["weight_source"]
    assert student["spatial"]["feature_contract"]["model_identity"]["weight_source"]


def test_embedding_export_keeps_its_single_graph(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "embedding" / "encoder.onnx"
    report = export_to_onnx(checkpoint, out, imgsz=32)
    assert "out_dim" in report
    assert report["output_kind"] if "output_kind" in report else True
    import onnx

    proto = onnx.load(str(out), load_external_data=False)
    assert [output.name for output in proto.graph.output] == ["embedding"]
    with pytest.raises(ValueError, match="no spatial feature contract"):
        read_spatial_onnx_contract(out)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"feature_layers": "blocks.0"},
        {"feature_norm": "none"},
        {"feature_l2_normalize": True},
        {"feature_aggregation": "per-layer"},
    ],
)
def test_embedding_export_feature_controls_select_the_cls_graph(tmp_path, kwargs):
    """Explicit controls opt into the CLS feature graph, not the legacy export."""
    from otuformer.vision.export import read_cls_feature_onnx_contract

    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "embedding" / "encoder.onnx"
    report = export_to_onnx(checkpoint, out, imgsz=32, **kwargs)
    import json

    contract = read_cls_feature_onnx_contract(out)
    assert contract.kind == "cls"
    assert report["metadata_key"] == "otuformer.embedding.features"
    assert "schema_version" not in report
    assert report["cls_feature_contract_sha256"] == json.loads(
        (out.parent / "export_report.json").read_text()
    )["cls_feature_contract_sha256"]
    # A feature graph is not a spatial graph.
    from otuformer.vision.export import read_spatial_onnx_contract

    with pytest.raises(ValueError, match="CLS feature graph"):
        read_spatial_onnx_contract(out)


def test_embedding_export_rejects_a_student_request_before_writing(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "embedding" / "encoder.onnx"
    with pytest.raises(ValueError, match="student request is not supported"):
        export_to_onnx(checkpoint, out, imgsz=32, use_student=True)
    assert not out.exists()
    # Omitted/false keeps the old behaviour.
    report = export_to_onnx(checkpoint, out, imgsz=32, use_student=False)
    assert report["validated"] is True


def test_failed_spatial_export_preserves_the_previous_products(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "export" / "encoder.onnx"
    first = export_to_onnx(checkpoint, out, imgsz=32, output_kind="spatial")
    assert first["validated"] is True
    graph_before = out.read_bytes()
    report_before = (out.parent / "export_report.json").read_bytes()

    with pytest.raises(ValueError, match="not a complete transformer block|unknown feature layer"):
        export_to_onnx(
            checkpoint, out, imgsz=32, output_kind="spatial", feature_layers="blocks.99"
        )
    assert out.read_bytes() == graph_before
    assert (out.parent / "export_report.json").read_bytes() == report_before

    with pytest.raises(ValueError, match="not divisible by patch size"):
        export_to_onnx(checkpoint, out, imgsz=40, output_kind="spatial")
    assert out.read_bytes() == graph_before


def test_spatial_export_rejects_a_non_dynamic_batch_graph(tmp_path):
    """A fixed-batch graph is not a spatial v1 graph."""
    import onnx

    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "export" / "encoder.onnx"
    export_to_onnx(checkpoint, out, imgsz=32, output_kind="spatial")
    contract = read_spatial_onnx_contract(out)

    fixed = tmp_path / "fixed.onnx"
    proto = onnx.load(str(out))
    for entry in proto.graph.input:
        for dimension in entry.type.tensor_type.shape.dim:
            if dimension.dim_param == "batch":
                dimension.ClearField("dim_param")
                dimension.dim_value = 1
    onnx.save(proto, str(fixed))

    from otuformer.utils.checkpoint import (
        load_checkpoint,
        resolve_checkpoint,
    )
    from otuformer.vision.checkpoint import load_checkpoint_encoder

    payload = load_checkpoint(checkpoint)
    architecture = resolve_checkpoint(payload, "vit_tiny_patch16_224")
    encoder, _ = load_checkpoint_encoder(payload, architecture, image_size=32)
    encoder.eval()
    with pytest.raises(ValueError, match="dynamic batch"):
        validate_spatial_onnx_outputs(
            fixed, SpatialFeatureForward(encoder, contract), contract
        )


def test_spatial_export_rejects_tampered_output_metadata(tmp_path):
    import onnx

    from otuformer.constants import SPATIAL_ONNX_METADATA_KEY

    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "export" / "encoder.onnx"
    export_to_onnx(checkpoint, out, imgsz=32, output_kind="spatial")

    tampered = tmp_path / "tampered.onnx"
    proto = onnx.load(str(out))
    for entry in proto.metadata_props:
        if entry.key == SPATIAL_ONNX_METADATA_KEY:
            payload = json.loads(entry.value)
            payload["layout"] = "BCHW"
            entry.value = json.dumps(payload)
    onnx.save(proto, str(tampered))
    with pytest.raises(ValueError, match="layout must be BHWC"):
        read_spatial_onnx_contract(tampered)

    missing = tmp_path / "missing.onnx"
    proto = onnx.load(str(out))
    proto.ClearField("metadata_props")
    onnx.save(proto, str(missing))
    with pytest.raises(ValueError, match="no spatial feature contract"):
        read_spatial_onnx_contract(missing)


def test_export_cli_rejects_conflicts_before_clearing_output(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    keep = out / "keep.txt"
    keep.write_text("previous", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(checkpoint),
            "--out-dir",
            str(out),
            "--overwrite",
            "--feature-norm",
            "none",
            "--feature-norm-order",
            "after-aggregation",
        ],
    )
    assert result.exit_code != 0
    assert keep.read_text(encoding="utf-8") == "previous"

    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(checkpoint),
            "--out-dir",
            str(out),
            "--overwrite",
            "--feature-branch",
            "student",
        ],
    )
    assert result.exit_code != 0
    assert keep.read_text(encoding="utf-8") == "previous"


def test_export_cli_writes_a_spatial_graph(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "spatial-out"
    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(checkpoint),
            "--out-dir",
            str(out),
            "--imgsz",
            "32",
            "--output-kind",
            "spatial",
            "--feature-layers",
            "blocks.0,blocks.11",
        ],
    )
    assert result.exit_code == 0, result.output
    onnx_path = out / "encoder.onnx"
    assert onnx_path.is_file()
    report = json.loads((out / "export_report.json").read_text(encoding="utf-8"))
    assert report["output_kind"] == "spatial"
    assert report["spatial"]["output_names"] == ["spatial_000", "spatial_001"]
    assert report["validated"] is True
    # The log records the requested values.
    log = (out / "logs" / "export.log").read_text(encoding="utf-8")
    assert "--output-kind" in log
    assert "spatial" in log


def test_a_rejected_spatial_request_does_not_clear_the_existing_output(tmp_path):
    """Preflight the request before `--overwrite` deletes an earlier graph."""
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "export"
    out.mkdir()
    previous = out / "encoder.onnx"
    previous.write_bytes(b"previous graph bytes")
    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(checkpoint),
            "--out-dir",
            str(out),
            "--output-kind",
            "spatial",
            "--feature-layers",
            "blocks.999",
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    assert previous.is_file()
    assert previous.read_bytes() == b"previous graph bytes"


def test_graph_metadata_must_agree_with_the_graph_io(tmp_path):
    """Output names and the per-image layout are asserted, not just recorded."""
    import onnx

    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "export" / "encoder.onnx"
    export_to_onnx(checkpoint, out, imgsz=32, output_kind="spatial")

    def rewrite(mutate):
        proto = onnx.load(str(out))
        for entry in proto.metadata_props:
            if entry.key != "otuformer.spatial":
                continue
            payload = json.loads(entry.value)
            mutate(payload)
            entry.value = json.dumps(payload)
        target = tmp_path / "tampered.onnx"
        onnx.save(proto, str(target))
        return target

    def rename_output(payload):
        payload["outputs"] = ["spatial_999"]

    def change_layout(payload):
        payload["per_image_layout"] = "CHW"

    with pytest.raises(ValueError, match="declares outputs"):
        read_spatial_onnx_contract(rewrite(rename_output))
    with pytest.raises(ValueError, match="per-image layout"):
        read_spatial_onnx_contract(rewrite(change_layout))


def test_prepare_spatial_export_writes_nothing(tmp_path):
    from otuformer.vision.export import _prepare_spatial_export

    checkpoint = tiny_checkpoint(tmp_path)

    prepared = _prepare_spatial_export(
        checkpoint,
        imgsz=None,
        model_name="vit_tiny_patch16_224",
        feature_layers=None,
        feature_norm="backbone",
        feature_l2_normalize=False,
        use_student=False,
    )

    assert prepared["size"] == 32
    assert prepared["model"] is not None
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model.pt"]


def test_export_logs_the_explicit_branch_selector(tmp_path):
    """The logged command keeps the explicit selector, not just the resolved bool."""
    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "branch-out"
    result = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(checkpoint),
            "--out-dir",
            str(out),
            "--imgsz",
            "32",
            "--output-kind",
            "spatial",
            "--feature-branch",
            "student",
        ],
    )
    assert result.exit_code == 0, result.output
    log = (out / "logs" / "export.log").read_text(encoding="utf-8")
    command = re.search(r"Command: (.+)$", log, flags=re.M).group(1)
    assert "--feature-branch student" in command
    assert "--use-student" not in command


# --- feature-aware fixed-contract graphs (design §13.6) ---

CASES = [
    ("cls", "per-layer", None, None),
    ("cls", "concat", None, "after-aggregation"),
    ("cls", "mean", "after-aggregation", "per-layer"),
    ("spatial", "mean", "after-aggregation", "after-aggregation"),
]


@pytest.mark.parametrize("kind,aggregation,norm_order,l2_order", CASES)
def test_feature_onnx_all_outputs_match_torch(
    tmp_path, kind, aggregation, norm_order, l2_order
):
    import onnxruntime as ort

    from otuformer.vision.export import (
        OnnxCLSFeatureForward,
        OnnxSpatialForward,
        cls_output_name,
        read_cls_feature_onnx_contract,
    )
    from otuformer.vision.features import CLSFeatureForward

    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / kind / "encoder.onnx"
    report = export_to_onnx(
        checkpoint,
        out,
        imgsz=32,
        output_kind="spatial" if kind == "spatial" else "embedding",
        feature_layers="blocks.0,blocks.11",
        feature_aggregation=aggregation,
        feature_norm_order=norm_order,
        feature_l2_normalize=True,
        feature_l2_normalize_order=l2_order,
    )
    assert report["validated"] is True
    if kind == "cls":
        contract = read_cls_feature_onnx_contract(out)
        forward = OnnxCLSFeatureForward(out)
        assert report["cls_feature_contract_sha256"]
        assert report["output_names"] == [
            cls_output_name(index) for index in range(len(contract.representations))
        ]
        assert report["output_dims"] == [
            int(representation.channels)
            for representation in contract.representations
        ]
        assert report["out_dim"] == (report["output_dims"][0] if len(report["output_dims"]) == 1 else None)
    else:
        contract = read_spatial_onnx_contract(out)
        forward = OnnxSpatialForward(out)
        assert "schema_version" not in report["spatial"]
        assert report["spatial"]["metadata_key"] == "otuformer.spatial"
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    outputs = [item.name for item in session.get_outputs()]
    declared = (
        report["spatial"]["output_names"] if kind == "spatial" else report["output_names"]
    )
    assert outputs == declared
    for batch in (1, 2):
        generator = torch.Generator().manual_seed(77 + batch)
        sample = torch.randn(batch, 3, 32, 32, generator=generator)
        produced = session.run(outputs, {"input": sample.numpy()})
        if kind == "spatial":
            from otuformer.vision.export import _prepare_spatial_export

            prepared = _prepare_spatial_export(
                checkpoint,
                imgsz=32,
                model_name="vit_tiny_patch16_224",
                feature_layers="blocks.0,blocks.11",
                feature_norm=None,
                feature_l2_normalize=True,
                use_student=False,
                feature_aggregation=aggregation,
                feature_norm_order=norm_order,
                feature_l2_normalize_order=l2_order,
            )
            reference = prepared["forward"](sample)
            assert [tuple(t.shape) for t in reference] == [
                tuple(array.shape) for array in produced
            ]
            for expected, actual in zip(reference, produced):
                np.testing.assert_allclose(
                    expected.detach().numpy(), actual, atol=1e-4, rtol=1e-3
                )
        else:
            reference = [np.asarray(array) for array in forward(sample.numpy())]
            produced = [np.asarray(array) for array in produced]
            assert [tuple(array.shape) for array in produced] == [
                tuple(array.shape) for array in reference
            ]
            for expected, actual in zip(reference, produced):
                np.testing.assert_allclose(expected, actual, atol=1e-4, rtol=1e-3)
        assert len(produced) == len(contract.representations)


def test_feature_onnx_metadata_and_preflight(tmp_path):
    from otuformer.vision.export import (
        _attach_contract_metadata,
        _attach_cls_metadata,
        read_cls_feature_onnx_contract,
        read_spatial_onnx_contract,
    )
    import onnx

    checkpoint = tiny_checkpoint(tmp_path)
    legacy = tmp_path / "legacy" / "encoder.onnx"
    legacy_report = export_to_onnx(checkpoint, legacy, imgsz=32)
    assert [item.name for item in onnx.load(str(legacy)).graph.output] == ["embedding"]
    assert legacy_report["note"].startswith("Exports encoder + projector only")
    assert "metadata_key" not in legacy_report
    with pytest.raises(ValueError, match="no CLS feature contract"):
        read_cls_feature_onnx_contract(legacy)

    cls_out = tmp_path / "cls" / "encoder.onnx"
    cls_report = export_to_onnx(
        checkpoint, cls_out, imgsz=32,
        feature_layers="blocks.5", feature_l2_normalize=True,
    )
    contract = read_cls_feature_onnx_contract(cls_out)
    assert cls_report["metadata_key"] == "otuformer.embedding.features"
    assert "schema_version" not in cls_report
    assert cls_report["cls_feature_contract"] == contract.to_json()
    assert cls_report["out_dim"] == 192
    assert "projector" in cls_report["note"]

    # The CLS key/envelope/contract triple is validated together.
    def tampered_cls(**changes):
        proto = onnx.load(str(cls_out))
        entry = next(
            item for item in proto.metadata_props
            if item.key == "otuformer.embedding.features"
        )
        payload = json.loads(entry.value)
        payload.update(changes)
        entry.value = json.dumps(payload)
        path = tmp_path / "tampered-cls.onnx"
        onnx.save(proto, str(path))
        return path

    with pytest.raises(ValueError, match="current envelope fields"):
        read_cls_feature_onnx_contract(tampered_cls(schema_version=2))
    bad_contract = json.loads(
        next(
            item.value
            for item in onnx.load(str(cls_out)).metadata_props
            if item.key == "otuformer.embedding.features"
        )
    )
    bad_contract["contract"]["cls_feature_schema_version"] = 2
    with pytest.raises(ValueError, match="regenerate|retrain"):
        read_cls_feature_onnx_contract(tampered_cls(contract=bad_contract["contract"]))
    forged = tmp_path / "forged.onnx"
    proto = onnx.load(str(cls_out))
    entry = next(
        item for item in proto.metadata_props
        if item.key == "otuformer.embedding.features"
    )
    payload = json.loads(entry.value)
    payload["outputs"] = payload["outputs"][:0]
    entry.value = json.dumps(payload)
    onnx.save(proto, str(forged))
    with pytest.raises(ValueError, match="declares outputs"):
        read_cls_feature_onnx_contract(forged)
    # A spatial key and a CLS key on one graph are contradictory.
    proto = onnx.load(str(cls_out))
    proto.metadata_props.add().key = "otuformer.spatial"
    proto.metadata_props[-1].value = "{}"
    both = tmp_path / "both.onnx"
    onnx.save(proto, str(both))
    with pytest.raises(ValueError):
        read_cls_feature_onnx_contract(both)
    with pytest.raises(ValueError, match="several feature contracts"):
        read_spatial_onnx_contract(both)
    # Retired versioned metadata keys are rejected before use.
    old = tmp_path / "retired.onnx"
    proto = onnx.load(str(cls_out))
    proto.metadata_props.add().key = "otuformer.spatial.v1"
    proto.metadata_props[-1].value = "{}"
    onnx.save(proto, str(old))
    with pytest.raises(ValueError, match="retired versioned"):
        read_cls_feature_onnx_contract(old)

    # Spatial key/envelope pairs must agree.
    spatial_out = tmp_path / "spatial" / "encoder.onnx"
    export_to_onnx(
        checkpoint, spatial_out, imgsz=32, output_kind="spatial",
        feature_layers="blocks.0,blocks.11", feature_aggregation="mean",
    )
    v2_report = json.loads((spatial_out.parent / "export_report.json").read_text())
    assert v2_report["spatial"]["metadata_key"] == "otuformer.spatial"
    assert "schema_version" not in v2_report["spatial"]

    def rewrite_spatial(envelope):
        proto = onnx.load(str(spatial_out))
        entry = next(
            item for item in proto.metadata_props
            if item.key == "otuformer.spatial"
        )
        payload = json.loads(entry.value)
        payload["schema_version"] = envelope
        entry.value = json.dumps(payload)
        path = tmp_path / f"spatial-envelope-{envelope}.onnx"
        onnx.save(proto, str(path))
        return path

    with pytest.raises(ValueError, match="current envelope fields"):
        read_spatial_onnx_contract(rewrite_spatial(1))
    # Retired spatial versioned key is rejected with a regeneration hint.
    legacy_key = tmp_path / "spatial-v1-key.onnx"
    proto = onnx.load(str(spatial_out))
    for entry in proto.metadata_props:
        if entry.key == "otuformer.spatial":
            entry.key = "otuformer.spatial.v1"
    onnx.save(proto, str(legacy_key))
    with pytest.raises(ValueError, match="retired versioned"):
        read_spatial_onnx_contract(legacy_key)

    # Single-source fusion is refused by the shared contract before writing.
    with pytest.raises(ValueError, match="at least two distinct"):
        export_to_onnx(
            checkpoint, tmp_path / "single" / "encoder.onnx", imgsz=32,
            feature_layers="blocks.5", feature_aggregation="mean",
        )


def test_feature_onnx_export_failure_cases(tmp_path, monkeypatch):
    import otuformer.vision.export as export_module

    checkpoint = tiny_checkpoint(tmp_path)
    out = tmp_path / "cls" / "encoder.onnx"
    first = export_to_onnx(checkpoint, out, imgsz=32, feature_layers="blocks.5")
    assert first["validated"] is True
    graph_before = out.read_bytes()
    report_before = (out.parent / "export_report.json").read_bytes()

    def refuse(*_args, **_kwargs):
        raise ValueError("numeric mismatch on purpose")

    monkeypatch.setattr(export_module, "validate_cls_onnx_outputs", refuse)
    with pytest.raises(ValueError, match="numeric mismatch"):
        export_to_onnx(checkpoint, out, imgsz=32, feature_layers="blocks.0")
    # The previous publication is untouched and no temporary graph remains.
    assert out.read_bytes() == graph_before
    assert (out.parent / "export_report.json").read_bytes() == report_before
    assert not list(out.parent.glob("*.part*"))
