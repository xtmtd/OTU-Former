"""Exemplar CLI leaf options, panels, rejections and end-to-end invocation."""

from __future__ import annotations

from pathlib import Path

import typer
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.downstream.segment.exemplar.artifacts import open_exemplar_product
from tests.downstream.segment.exemplar.support import (
    build_reference_manifest,
    write_target_images,
)
from tests.downstream.segment.support.segment_features import _checkpoint, _state

RUNNER = CliRunner()


def _invoke(argv):
    return RUNNER.invoke(app, argv, terminal_width=200, color=False)


def _exemplar_command():
    root = typer.main.get_command(app)
    return root.commands["downstream"].commands["segment"].commands["exemplar"]


def test_exemplar_cli_options_order_panels_defaults_and_forbidden_absence():
    command = _exemplar_command()
    expected_order = [
        ("input_data", "--input-data", None),
        ("predictions", "--predictions", None),
        ("checkpoint", "--checkpoint", None),
        ("spatial_input", "--spatial-input", None),
        ("feature_branch", "--feature-branch", "teacher"),
        ("feature_layers", "--feature-layers", None),
        ("feature_layer_preset", "--feature-layer-preset", None),
        ("feature_norm", "--feature-norm", "backbone"),
        ("feature_aggregation", "--feature-aggregation", None),
        ("feature_fusion", "--feature-fusion", "single-stage"),
        ("extract_size", "--extract-size", "auto"),
        ("input_images_dir", "--input-images-dir", None),
        ("basis_artifact", "--basis-artifact", None),
        ("reference_manifest", "--reference-manifest", None),
        ("support_type", "--support-type", None),
        ("reference_mode", "--reference-mode", "multi-shot"),
        ("fusion_mode", "--fusion-mode", "prototype"),
        ("feature_view", "--feature-view", "raw"),
        ("calibration_data", "--calibration-data", None),
        ("calibration_coco_instances", "--calibration-coco-instances", None),
        ("truth_data", "--truth-data", None),
        ("coco_instances", "--coco-instances", None),
        ("categories", "--categories", None),
        ("assume_annotations_complete", "--assume-annotations-complete", False),
        ("input_bbox_format", "--input-bbox-format", "xywh"),
        ("boundary_tolerance_px", "--boundary-tolerance-px", None),
        ("connectivity", "--connectivity", 8),
        ("counts_reference", "--counts-reference", None),
        ("counts_reference_semantics", "--counts-reference-semantics", None),
        ("device", "--device", "auto"),
        ("batch_size", "--batch-size", 32),
        ("num_workers", "--num-workers", 4),
        ("cpus", "--cpus", 8),
        ("out_dir", "--out-dir", None),
        ("overwrite", "--overwrite", False),
        ("resume", "--resume", False),
        ("save_object_crops", "--save-object-crops", "none"),
        ("megaregion_distance_px", "--megaregion-distance-px", 5.0),
        ("save_masked_image", "--save-masked-image", "none"),
        ("save_overlay", "--save-overlay", "none"),
        ("output_bbox_format", "--output-bbox-format", "xywh"),
        ("coco_representation", "--coco-representation", "both"),
        ("coco_mask_format", "--coco-mask-format", "rle"),
        ("export_components", "--export-components", False),
        ("save_basis", "--save-basis", None),
    ]
    assert [(p.name, p.opts[0], p.default) for p in command.params] == expected_order
    panels = {
        "input_data": "Input data",
        "predictions": "Input data",
        "checkpoint": "Feature source",
        "basis_artifact": "Feature source",
        "reference_manifest": "Exemplar",
        "calibration_coco_instances": "Exemplar",
        "truth_data": "Evaluation and reporting",
        "counts_reference_semantics": "Evaluation and reporting",
        "device": "Runtime and reproducibility",
        "cpus": "Runtime and reproducibility",
        "out_dir": "Output and safety",
        "save_basis": "Output and safety",
    }
    by_name = {param.name: param for param in command.params}
    for name, panel in panels.items():
        assert getattr(by_name[name], "rich_help_panel", None) == panel
    assert by_name["out_dir"].required is True
    opts = {opt for param in command.params for opt in param.opts}
    for forbidden in (
        "--seed",
        "--region-resolution",
        "--method",
        "--k",
        "--prototypes",
        "--feature-source",
        "--foreground-source",
        "--tile-size",
        "--tta-scales",
        "--refine-boundaries",
        "--group-column",
        "--manual-rank",
    ):
        assert forbidden not in opts
    help_text = _invoke(["downstream", "segment", "exemplar", "--help"]).output
    assert "--reference-manifest" in help_text
    assert "--support-type" in help_text
    assert "--export-components" in help_text
    assert "--save-basis" in help_text
    assert "--region-resolution" not in help_text
    top_help = _invoke(["downstream", "segment", "--help"]).output
    assert "exemplar" in top_help


def test_exemplar_cli_rejects_invalid_request_combinations(tmp_path):
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--feature-fusion",
            "same-grid",
        ]
    )
    assert result.exit_code != 0
    assert "rejected" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--connectivity",
            "6",
        ]
    )
    assert result.exit_code != 0 and "connectivity" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--counts-reference",
            "count_col",
        ]
    )
    assert result.exit_code != 0 and "export-components" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--export-components",
            "--counts-reference",
            "count_col",
            "--counts-reference-semantics",
            "instances",
        ]
    )
    assert result.exit_code != 0 and "candidate-components" in result.output
    product = tmp_path / "product"
    product.mkdir()
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "eval-out"),
            "--predictions",
            str(product),
            "--truth-data",
            str(tmp_path / "truth.csv"),
            "--coco-instances",
            str(tmp_path / "coco.json"),
            "--resume",
        ]
    )
    assert result.exit_code != 0 and "inactive" in result.output
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--out-dir",
            str(tmp_path / "out"),
            "--region-resolution",
            "model-view",
        ]
    )
    assert result.exit_code != 0


def test_exemplar_cli_runs_checkpoint_inference_through_product_writer(tmp_path):
    images = tmp_path / "images"
    targets, _paths = write_target_images(images, keys=("t1.png", "t2.png"))
    manifest_path, _payload = build_reference_manifest(
        tmp_path / "manifest", keys=("ref-a",)
    )
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(9, size=32)}, size=32
    )
    out = tmp_path / "matching"
    result = _invoke(
        [
            "downstream",
            "segment",
            "exemplar",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--input-data",
            str(targets),
            "--reference-manifest",
            str(manifest_path),
            "--support-type",
            "mask",
            "--export-components",
            "--out-dir",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    assert "segment exemplar: complete" in result.output
    product = open_exemplar_product(out)
    assert product.requested_keys == ("t1.png", "t2.png")
    assert product.manifest["component_export"] == {"enabled": True, "connectivity": 8}
    assert (out / ".batch-resume" / "final.json").is_file()
    for key in product.requested_keys:
        record = product.records[key]
        assert bool(record.prediction.support.all())
        if record.status == "not_found":
            assert not record.prediction.labels.any()
            assert record.score is None and record.score_basis is None
