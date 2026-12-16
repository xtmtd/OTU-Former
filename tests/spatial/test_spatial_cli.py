"""Spatial extract CLI: mode matrix, help panels and requested/resolved logs."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import shlex
from pathlib import Path

import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from otuformer.cli.main import app

runner = CliRunner()
TIMESTAMP = re.compile(r"^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}\] ")


def flat(text: str) -> str:
    """Letters/digits only: Rich wraps long messages and inserts box borders."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def write_images(root: Path, keys=("a.png", "nested/b.png"), size=(48, 40)) -> Path:
    for key in keys:
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, (20, 60, 90)).save(path)
    return root


def write_checkpoint(path: Path, image_size: int = 32) -> Path:
    from otuformer.vision.model import OTUFormerEncoder

    model = OTUFormerEncoder(out_dim=8, pretrained=False, img_size=image_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 8,
                "image_size": image_size,
            },
        },
        path,
    )
    return path


def log_text(path: Path) -> str:
    stripped = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = TIMESTAMP.match(line)
        stripped.append(line[match.end() :] if match else line)
    return "\n".join(stripped)


def parse_log(path: Path) -> dict:
    """Exactly one request block, plus the separately labeled resolved block."""
    text = log_text(path)
    assert text.count("Command: ") == 1, text
    assert text.count("Parameters:") == 1
    assert text.count("Resolved:") == 1
    command = re.search(r"^Command: (.*)$", text, flags=re.MULTILINE).group(1)
    parameters = text.split("Parameters:", 1)[1].split("-" * 80, 1)[0]
    resolved = text.split("Resolved:", 1)[1]
    return {
        "command": command,
        "parameters": json.loads(parameters),
        "resolved": json.JSONDecoder().raw_decode(resolved.lstrip())[0],
        "text": text,
    }


def spatial_argv(tmp_path: Path, images: Path, checkpoint: Path, *extra: str) -> list[str]:
    return [
        "extract",
        "--output-kind",
        "spatial",
        "--checkpoint",
        str(checkpoint),
        "--input-images-dir",
        str(images),
        "--out-dir",
        str(tmp_path / "product"),
        *extra,
    ]


def test_spatial_extraction_logs_requested_and_resolved_separately(tmp_path):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    out = tmp_path / "product"
    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path,
            images,
            checkpoint,
            "--feature-norm",
            "backbone",
            "--spatial-layout",
            "sharded",
        ),
    )
    assert result.exit_code == 0, result.output
    log = parse_log(out / "logs" / "extract.log")

    # Requested values are what was typed, including an auto size and an omitted
    # layer list; they are never backfilled with resolved values.
    assert log["parameters"]["extract_size"] == "auto"
    assert log["parameters"]["feature_layers"] == ""
    assert log["parameters"]["feature_norm"] == "backbone"
    assert log["parameters"]["seed"] == 42
    assert log["parameters"]["spatial_eval"] is False
    assert log["text"].count("Expected") == 0

    # Resolved facts live in their own block and match the contract/provenance.
    assert log["resolved"]["input_size"] == 32
    assert log["resolved"]["feature_layers"] == ["blocks.11"]
    assert log["resolved"]["feature_norm"] == "backbone"
    assert log["resolved"]["layout"] == "sharded"
    assert log["resolved"]["eval_transform"] == "whole-specimen-pad"
    envelope = json.loads((out / "run_provenance.json").read_text(encoding="utf-8"))
    assert envelope["status"] == "completed"
    contract = envelope["effective"]["feature_contract"]
    assert [layer["path"] for layer in contract["layers"]] == log["resolved"]["feature_layers"]
    assert contract["norm"] == log["resolved"]["feature_norm"]
    assert "Features saved: 2 images" in log["text"]
    assert str(out / "spatial_manifest.json") in log["text"]
    assert log["text"].endswith(f"Output: {out}")
    assert f"Run record saved: {out / 'run_provenance.json'}" in result.output
    assert "Run record saved:" not in log["text"]
    import hashlib
    artifact = next(a for a in envelope["artifacts"] if a["path"] == "logs/extract.log")
    assert artifact["sha256"] == hashlib.sha256((out / artifact["path"]).read_bytes()).hexdigest()

    # The command line is replayable, quoting path values.
    argv = shlex.split(log["command"])
    assert argv[0] == "otuformer" and argv[1] == "extract"
    assert "--spatial-layout" in argv and "sharded" in argv


def test_command_log_is_posix_replayable_with_spaces_and_explicit_defaults(tmp_path):
    spaced = tmp_path / "images with space"
    images = write_images(spaced / "nested", keys=("a.png",))
    checkpoint = write_checkpoint(tmp_path / "model with space.pt")
    out = tmp_path / "product out"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--out-dir",
            str(out),
            "--feature-norm",
            "backbone",
            "--spatial-layout",
            "per-image",
        ],
    )
    assert result.exit_code == 0, result.output
    log = parse_log(out / "logs" / "extract.log")
    argv = shlex.split(log["command"])
    assert str(images) in argv and str(out) in argv
    # Explicit default-valued flags survive the round trip.
    assert "--feature-norm" in argv and "backbone" in argv


def test_read_mode_needs_no_images_or_model(tmp_path):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    product = tmp_path / "product"
    extract = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint))
    assert extract.exit_code == 0, extract.output

    checkpoint.unlink()
    import shutil

    shutil.rmtree(images)
    read_out = tmp_path / "read-out"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--spatial-input",
            str(product),
            "--out-dir",
            str(read_out),
        ],
    )
    assert result.exit_code == 0, result.output
    log = parse_log(read_out / "logs" / "extract.log")
    assert log["parameters"]["checkpoint"] == ""
    assert log["resolved"]["mode"] == "read"
    assert "Features saved:" not in log["text"]
    assert f"Reports saved: {read_out / 'spatial_results.csv'}" in log["text"]
    assert log["text"].endswith(f"Output: {read_out}")
    envelope = json.loads((read_out / "run_provenance.json").read_text(encoding="utf-8"))
    assert envelope["source_product"]["product_id"]
    assert not (read_out / "spatial_manifest.json").exists()


def test_explicit_embedding_only_options_fail_before_clearing_output(tmp_path):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    out = tmp_path / "existing"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("previous run", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            *spatial_argv(tmp_path, images, checkpoint),
            "--out-dir",
            str(out),
            "--overwrite",
            "--token-mode",
            "cls",
        ],
    )
    assert result.exit_code != 0
    assert "embeddingonly" in flat(result.output)
    assert sentinel.read_text(encoding="utf-8") == "previous run"
    assert not (out / "run_provenance.json").exists()


def test_spatial_input_without_spatial_output_kind_is_actionable(tmp_path):
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        ["extract", "--spatial-input", "somewhere", "--out-dir", str(out)],
    )
    assert result.exit_code != 0
    assert "outputkindspatial" in flat(result.output)
    assert not out.exists()


def test_read_mode_rejects_extraction_overrides_before_writing(tmp_path):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    product = tmp_path / "product"
    assert runner.invoke(app, spatial_argv(tmp_path, images, checkpoint)).exit_code == 0
    before = (product / "spatial_manifest.json").read_bytes()

    read_out = tmp_path / "read-out"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--spatial-input",
            str(product),
            "--out-dir",
            str(read_out),
            "--feature-layers",
            "blocks.0",
        ],
    )
    assert result.exit_code != 0
    assert "cannotbesupplied" in flat(result.output)
    assert (product / "spatial_manifest.json").read_bytes() == before
    assert not read_out.exists()


def test_read_mode_rejects_an_output_inside_the_source_product(tmp_path):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    product = tmp_path / "product"
    assert runner.invoke(app, spatial_argv(tmp_path, images, checkpoint)).exit_code == 0
    before = (product / "spatial_manifest.json").read_bytes()
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--spatial-input",
            str(product),
            "--out-dir",
            str(product / "nested"),
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    assert "sourceproduct" in flat(result.output) or "containstheinput" in flat(result.output)
    assert (product / "spatial_manifest.json").read_bytes() == before
    assert not (product / "nested").exists()


def test_spatial_eval_writes_paired_results_and_plan(tmp_path):
    images = write_images(tmp_path / "images")
    # A 64 px checkpoint so the 4x4 grid has enough centres to sample queries.
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=64)
    out = tmp_path / "product"
    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path, images, checkpoint, "--spatial-eval",
            "--spatial-eval-sample-size", "2",
            # A 4x4 patch grid with full-coverage preprocessing keeps queries
            # geometrically eligible, so the report has rows to compare.
            "--extract-size", "64", "--eval-transform", "center-crop",
        ),
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(
        (out / "spatial_evaluation_plan.json").read_text(encoding="utf-8")
    )
    assert plan["protocol"] == "spatial-geometry-v1"
    assert plan["seed"] == 42
    assert plan["selected_keys"]
    evaluation = json.loads((out / "spatial_evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["protocol"] == "spatial-geometry-v1"
    assert evaluation["metrics"]["pck_thresholds"] == [0.01, 0.02, 0.05]
    assert (out / "spatial_matches.csv").is_file()
    envelope = json.loads((out / "run_provenance.json").read_text(encoding="utf-8"))
    assert envelope["evaluation"]["status"] == "completed"
    assert envelope["evaluation"]["seed"] == 42

    # Reading the product back reproduces the stored plan without a model.
    checkpoint.unlink()
    import shutil

    shutil.rmtree(images)
    read_out = tmp_path / "read-out"
    read = runner.invoke(
        app,
        [
            "extract", "--output-kind", "spatial", "--spatial-input", str(out),
            "--out-dir", str(read_out), "--spatial-eval",
        ],
    )
    assert read.exit_code == 0, read.output
    import csv

    def first_match(path):
        with path.open(encoding="utf-8") as handle:
            return next(csv.DictReader(handle))

    replayed = first_match(read_out / "spatial_matches.csv")
    stored = first_match(out / "spatial_matches.csv")
    assert replayed["image_key"] == stored["image_key"]
    assert replayed["match_status"] == stored["match_status"]
    assert replayed["normalized_error"] == stored["normalized_error"]
    assert replayed["raw_error"] == stored["raw_error"]


def test_dump_model_structure_continues_extraction(tmp_path):
    images = write_images(tmp_path / "images", keys=("a.png",))
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    out = tmp_path / "product"
    result = runner.invoke(
        app, spatial_argv(tmp_path, images, checkpoint, "--dump-model-structure")
    )
    assert result.exit_code == 0, result.output
    report = out / "model_layers.txt"
    assert report.is_file()
    text = report.read_text(encoding="utf-8")
    assert "blocks.11" in text
    assert (out / "spatial_manifest.json").is_file()
    assert (out / "spatial_results.csv").is_file()


def test_failed_spatial_run_records_a_failed_envelope(tmp_path, monkeypatch):
    images = write_images(tmp_path / "images", keys=("a.png",))
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    out = tmp_path / "product"
    # A missing feature layer is rejected during preparation: no output at all.
    result = runner.invoke(
        app,
        spatial_argv(tmp_path, images, checkpoint, "--feature-layers", "blocks.99"),
    )
    assert result.exit_code != 0
    assert not out.exists()

    # A failure inside the run (not during preparation) is recorded as a failed
    # envelope instead of leaving an unreadable half-product.
    from otuformer.spatial import extractor as extractor_module

    def boom(*args, **kwargs):
        raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(extractor_module, "extract_spatial", boom)
    result = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint))
    assert result.exit_code != 0
    envelope = json.loads((out / "run_provenance.json").read_text(encoding="utf-8"))
    assert envelope["status"] in ("failed", "interrupted")
    assert envelope["failure"]["reason"]
    log = out / "logs" / "extract.log"
    assert log.is_file()
    # The log closes normally: the requested block is present and closed.
    assert "Command: " in log_text(log)
    assert "Resolved:" in log_text(log)  # Configuration was known before inference failed.
    assert "Features saved:" not in log_text(log)
    # No completed product is readable.
    from otuformer.spatial.storage import open_spatial_product

    with pytest.raises(Exception):
        open_spatial_product(out)


def test_preflight_rejection_preserves_protected_outputs(tmp_path):
    images = write_images(tmp_path / "images", keys=("a.png",))
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    out = tmp_path / "product"
    out.mkdir()
    keep = out / "keep.txt"
    keep.write_text("older", encoding="utf-8")
    # The checkpoint lives inside the output directory: clearing it would delete
    # the model this run reads.
    inside = out / "model.pt"
    inside.write_bytes(checkpoint.read_bytes())
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--checkpoint",
            str(inside),
            "--input-images-dir",
            str(images),
            "--out-dir",
            str(out),
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    assert keep.read_text(encoding="utf-8") == "older"
    assert inside.is_file()


@pytest.mark.parametrize("records", [False, True])
def test_embedding_checkpoint_layer_and_dump_are_consumed(tmp_path, records):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    out = tmp_path / "embedding"
    argv = [
        "extract", "--checkpoint", str(checkpoint), "--input-images-dir", str(images),
        "--out-dir", str(out), "--feature-layers", "blocks.5",
        "--dump-model-structure", "--device", "cpu", "--num-workers", "0",
        "--disable-umap",
    ]
    if records:
        selector = tmp_path / "selected.csv"
        selector.write_text("image\na.png\nnested/b.png\n", encoding="utf-8")
        argv += ["--label-csv", str(selector)]
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output + str(result.exception)
    assert (out / "embeddings.csv").is_file()
    report = (out / "model_layers.txt").read_text()
    assert "blocks.5" in report and "embedding-cls-eligible" in report
    if records:
        provenance = json.loads((out / "run_provenance.json").read_text())
        assert provenance["effective"]["feature_layer"] == "blocks.5"
        assert any(row["path"] == "model_layers.txt" for row in provenance["artifacts"])


@pytest.mark.parametrize("flags", [
    ["--spatial-eval"],
    ["--spatial-layout", "per-image"],
    ["--feature-norm", "none", "--feature-norm-order", "per-layer"],
    ["--feature-layers", "blocks.1,blocks.1"],
    ["--feature-layers", "blocks.1", "--token-mode", "patch-topk"],
    ["--onnx-path", "missing.onnx", "--dump-model-structure"],
])
def test_embedding_inapplicable_flags_fail_before_cleanup(tmp_path, flags):
    out = tmp_path / "preserved"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep")
    result = runner.invoke(app, ["extract", "--out-dir", str(out), "--overwrite", *flags])
    assert result.exit_code != 0
    assert sentinel.read_text() == "keep"


def test_spatial_help_panels_cover_every_new_option():
    result = runner.invoke(app, ["extract", "--help"])
    assert result.exit_code == 0
    import re

    output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    for panel in (
        "Input and output",
        "Model and feature source",
        "Preprocessing and geometry",
        "Embedding output",
        "Embedding evaluation and visualization",
        "Spatial output and diagnostics",
        "Runtime and reproducibility",
        "Safety",
    ):
        assert panel in output, panel
    for flag in (
        "--output-kind",
        "--spatial-input",
        "--feature-layers",
        "--feature-norm",
        "--feature-l2-normalize",
        "--spatial-layout",
        "--spatial-eval",
        "--spatial-eval-sample-size",
        "--dump-model-structure",
    ):
        assert flag in output, flag
    # Panels appear in the designed order.
    positions = [
        output.index(panel)
        for panel in (
            "Input and output",
            "Model and feature source",
            "Preprocessing and geometry",
            "Embedding output",
            "Embedding evaluation and visualization",
            "Spatial output and diagnostics",
            "Runtime and reproducibility",
            "Safety",
        )
    ]
    assert positions == sorted(positions)


@pytest.mark.parametrize("fault", ["hash", "close", "interrupt", "open"])
def test_cli_records_a_failed_publication_instead_of_leaving_it_open(tmp_path, monkeypatch, fault):
    """The CLI's own final hash/publish is part of the attempt's lifecycle."""
    images = write_images(tmp_path / "images", keys=("a.png",))
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    product = tmp_path / "product"
    assert runner.invoke(app, spatial_argv(tmp_path, images, checkpoint)).exit_code == 0

    read_out = tmp_path / "read-out"
    from otuformer.spatial import extractor as module

    from otuformer.utils.logging import TeeLogger

    closed = []
    original_close = module.PreparedSpatialRequest.close

    def close_request(request):
        closed.append(request.mode)
        original_close(request)

    def boom(*args, **kwargs):
        if fault == "interrupt":
            raise KeyboardInterrupt()
        raise OSError("simulated publication failure")

    monkeypatch.setattr(module.PreparedSpatialRequest, "close", close_request)
    if fault == "close":
        original_log_close = TeeLogger.close

        def close_log(logger):
            original_log_close(logger)
            boom()

        monkeypatch.setattr(TeeLogger, "close", close_log)
    elif fault == "open":
        monkeypatch.setattr(TeeLogger, "__init__", boom)
    else:
        monkeypatch.setattr(module, "_artifact_rows", boom)
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--spatial-input",
            str(product),
            "--out-dir",
            str(read_out),
        ],
    )
    assert result.exit_code != 0
    envelope = json.loads((read_out / "run_provenance.json").read_text())
    assert "Run record saved:" not in result.output
    assert closed == ["read"]
    assert envelope["status"] == ("interrupted" if fault == "interrupt" else "failed")
    if fault == "interrupt":
        assert result.exit_code == 130
    else:
        assert "simulated publication failure" in json.dumps(envelope)


def write_points(path: Path, rows) -> Path:
    path.write_text(
        "image,x,y\n" + "".join(f"{image},{x},{y}\n" for image, x, y in rows),
        encoding="utf-8",
    )
    return path


def write_coco(path: Path, file_name="a.png") -> Path:
    path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": file_name, "width": 64, "height": 64}
                ],
                "categories": [{"id": 4, "name": "Head"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 4,
                        "bbox": [4, 4, 28, 28],
                        "area": 784,
                        "iscrowd": 0,
                        "segmentation": [[4, 4, 32, 4, 32, 32, 4, 32]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def square_images(tmp_path: Path) -> tuple[Path, Path]:
    images = write_images(tmp_path / "square", keys=("a.png",), size=(64, 64))
    checkpoint = write_checkpoint(tmp_path / "square.pt", image_size=32)
    return images, checkpoint


@pytest.mark.parametrize("symlink", [False, True])
def test_query_csv_inside_output_survives_overwrite_preflight(tmp_path, symlink):
    images, checkpoint = square_images(tmp_path)
    out = tmp_path / "product"
    out.mkdir()
    external = write_points(tmp_path / "external.csv", [("a.png", 32, 32)])
    if symlink:
        points = out / "points.csv"
        points.symlink_to(external)
    else:
        points = write_points(out / "points.csv", [("a.png", 32, 32)])
    original = points.read_bytes()
    result = runner.invoke(app, spatial_argv(
        tmp_path, images, checkpoint, "--spatial-query-csv", str(points), "--overwrite"
    ))
    assert result.exit_code != 0
    assert points.read_bytes() == original
    assert not (out / "spatial_manifest.json").exists()


def test_duplicate_query_headers_rejected_before_inference(tmp_path, monkeypatch):
    import otuformer.spatial.extractor as extractor
    images, checkpoint = square_images(tmp_path)
    points = tmp_path / "points.csv"
    points.write_text("image,x, x,y\na.png,1,23,8\n")
    def unexpected(*args, **kwargs):
        pytest.fail("inference must not start")
    monkeypatch.setattr(extractor, "_run_checkpoint_extraction", unexpected)
    result = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint,
        "--spatial-query-csv",str(points)))
    assert result.exit_code != 0
    assert "duplicate" in result.output
    assert not (tmp_path / "product").exists()


def test_query_render_uses_snapshotted_content(tmp_path, monkeypatch):
    import otuformer.spatial.extractor as extractor
    images, checkpoint = square_images(tmp_path)
    points = write_points(tmp_path / "points.csv", [("a.png", 8, 8)])
    real = extractor._run_checkpoint_extraction
    def replace_after_inference(*args, **kwargs):
        result = real(*args, **kwargs)
        points.write_text("image,x,y\na.png,48,48\n")
        return result
    monkeypatch.setattr(extractor, "_run_checkpoint_extraction", replace_after_inference)
    result = runner.invoke(app, spatial_argv(
        tmp_path, images, checkpoint, "--spatial-query-csv", str(points),
    ))
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "product" / "spatial_visualization.json").read_text())
    coordinate = manifest["coordinates"]["images"]["a.png"]
    assert coordinate["x"] == coordinate["y"] == 8
    assert manifest["maps"][0]["row"] == 0


@pytest.mark.parametrize("failure", ["create", "write"])
def test_attention_temp_failure_keeps_feature_product(tmp_path, monkeypatch, failure):
    import tempfile
    import otuformer.spatial.extractor as extractor
    images, checkpoint = square_images(tmp_path)
    created = []
    real = tempfile.NamedTemporaryFile
    def temporary(*args, **kwargs):
        if failure == "create":
            raise OSError("temp partition unavailable")
        handle = real(*args, **kwargs)
        created.append(Path(handle.name))
        return handle
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", temporary)
    if failure == "write":
        def full(*args, **kwargs):
            raise OSError("temp partition full")
        monkeypatch.setattr(extractor.np, "save", full)
    result = runner.invoke(app, spatial_argv(
        tmp_path, images, checkpoint, "--spatial-pca-map", "--spatial-attention-map",
    ))
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "product" / "spatial_visualization.json").read_text())
    assert manifest["attention"]["status"] == "unavailable"
    attention_map = next(item for item in manifest["maps"] if item["kind"] == "attention")
    assert "temp partition" in attention_map["reason"]
    assert "storage" in manifest["attention"]["layers"]["blocks.11"]["reason"]
    assert next(item for item in manifest["maps"] if item["kind"] == "pca")["status"] == "written"
    assert all(not path.exists() for path in created)


def test_unavailable_attention_capture_keeps_real_extraction(tmp_path, monkeypatch):
    import otuformer.vision.features as features

    def unavailable(*args, **kwargs):
        raise AttributeError("qkv unavailable")

    monkeypatch.setattr(features, "cls_attention_grid", unavailable)
    images, checkpoint = square_images(tmp_path)
    result = runner.invoke(app, spatial_argv(
        tmp_path, images, checkpoint, "--spatial-pca-map", "--spatial-attention-map",
    ))
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "product" / "spatial_visualization.json").read_text())
    assert manifest["attention"]["status"] == "unavailable"
    assert next(item for item in manifest["maps"] if item["kind"] == "pca")["status"] == "written"
    assert (tmp_path / "product" / "spatial_manifest.json").exists()


def test_spatial_visualization_products_are_published(tmp_path):
    images, checkpoint = square_images(tmp_path)
    points = write_points(tmp_path / "points.csv", [("a.png", 32, 32)])
    out = tmp_path / "product"

    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path,
            images,
            checkpoint,
            "--spatial-pca-map",
            "--spatial-query-csv",
            str(points),
            "--spatial-attention-map",
            "--cpus",
            "2",
        ),
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "spatial_visualization.json").read_text())
    assert manifest["status"] == "completed"
    text = log_text(out / "logs" / "extract.log")
    assert text.index("Parameters:") < text.index("Resolved:") < text.index("Features saved:")
    assert text.index("Features saved:") < text.index("Maps saved: 3 written, 0 unavailable, 0 failed") < text.index("Output:")
    assert manifest["requested"]["pca_map"] is True
    assert manifest["requested"]["cpus"] == 2
    assert manifest["resolved"]["workers"] == 2
    assert manifest["coordinates"]["images"]["a.png"]["status"] == "mapped"
    assert manifest["coordinates"]["images"]["a.png"]["row"] == 1
    assert manifest["attention"]["status"] == "available"
    kinds = {entry["kind"]: entry["status"] for entry in manifest["maps"]}
    assert kinds == {
        "pca": "written",
        "query_similarity": "written",
        "attention": "written",
    }
    for entry in manifest["maps"]:
        if entry["status"] == "written":
            assert (out / entry["path"]).is_file()

    envelope = json.loads((out / "run_provenance.json").read_text())
    assert envelope["status"] == "completed"
    paths = {entry["path"] for entry in envelope["artifacts"]}
    assert "spatial_visualization.json" in paths
    assert any(path.startswith("visualizations/") for path in paths)
    assert envelope["visualizations"]["status"] == "completed"


def test_read_mode_renders_pca_from_stored_features(tmp_path):
    images, checkpoint = square_images(tmp_path)
    product = tmp_path / "product"
    assert (
        runner.invoke(app, spatial_argv(tmp_path, images, checkpoint)).exit_code == 0
    )
    report = tmp_path / "report"
    points = write_points(tmp_path / "points.csv", [("a.png", 32, 32)])

    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--spatial-input",
            str(product),
            "--out-dir",
            str(report),
            "--spatial-pca-map",
            "--spatial-query-csv",
            str(points),
            "--spatial-attention-map",
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((report / "spatial_visualization.json").read_text())
    kinds = {entry["kind"]: entry["status"] for entry in manifest["maps"]}
    assert kinds == {
        "pca": "written",
        "query_similarity": "written",
        "attention": "unavailable",
    }
    assert "Maps saved: 2 written, 1 unavailable, 0 failed" in log_text(report / "logs" / "extract.log")
    # A stored product cannot reconstruct attention weights.
    assert manifest["attention"]["layers"]["blocks.11"]["status"] == "unavailable"


def test_spatial_mask_options_need_a_map_and_an_annotation_source(tmp_path):
    images, checkpoint = square_images(tmp_path)

    result = runner.invoke(
        app,
        spatial_argv(tmp_path, images, checkpoint, "--spatial-masks"),
    )
    assert result.exit_code != 0
    assert "spatialpcamap" in flat(result.output)

    result = runner.invoke(
        app,
        spatial_argv(tmp_path, images, checkpoint, "--spatial-masks", "--spatial-pca-map"),
    )
    assert result.exit_code != 0
    assert "annotionsource" in flat(result.output) or "coco" in flat(result.output)

    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path, images, checkpoint, "--spatial-mask-display", "filter"
        ),
    )
    assert result.exit_code != 0
    assert "spatialmasks" in flat(result.output)

    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path, images, checkpoint, "--spatial-mask-geometry", "polygons"
        ),
    )
    assert result.exit_code != 0

    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path, images, checkpoint, "--spatial-map-space", "view"
        ),
    )
    assert result.exit_code != 0
    assert "spatialpcamap" in flat(result.output)


@pytest.mark.parametrize("encoding", ["polygon", "rle", "unrelated_rle"])
def test_mask_dimension_mismatch_keeps_extraction_and_reports_unavailable(tmp_path, encoding):
    images, checkpoint = square_images(tmp_path)
    coco = write_coco(tmp_path / "coco.json")
    payload = json.loads(coco.read_text())
    payload["images"][0]["width"] = 99
    if encoding in ("rle", "unrelated_rle"):
        import numpy as np
        from pycocotools import mask as coco_mask
        raster = np.zeros((64, 99 if encoding == "rle" else 80), dtype=np.uint8)
        raster[8:24, 8:24] = 1
        rle = coco_mask.encode(np.asfortranarray(raster))
        rle["counts"] = rle["counts"].decode("ascii")
        payload["annotations"][0].update(segmentation=rle, area=256, bbox=[8, 8, 16, 16])
    coco.write_text(json.dumps(payload))
    result = runner.invoke(app, spatial_argv(
        tmp_path, images, checkpoint, "--coco-instances", str(coco),
        "--spatial-pca-map", "--spatial-masks",
    ))
    if encoding == "unrelated_rle":
        assert result.exit_code != 0
        assert not (tmp_path / "product" / "spatial_manifest.json").exists()
        return
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "product" / "spatial_visualization.json").read_text())
    assert manifest["maps"][0]["status"] == "written"
    assert manifest["masks"]["images"]["a.png"]["base"]["status"] == "dimension_mismatch"


@pytest.mark.parametrize("kind", ["instance", "panoptic", "invalid_instance", "invalid_panoptic"])
def test_declared_coordinate_frame_is_validated_before_mask_degradation(tmp_path, kind):
    import numpy as np
    images = write_images(tmp_path / "images", keys=("a.png",), size=(32, 32))
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    coco = write_coco(tmp_path / "coco.json")
    payload = json.loads(coco.read_text())
    x = 48 if not kind.startswith("invalid") else 80
    segment = {"id": 1, "category_id": 4, "bbox": [x, 8, 8, 8], "area": 64, "iscrowd": 0}
    extra = []
    if "panoptic" in kind:
        masks = tmp_path / "masks"
        masks.mkdir()
        raster = np.zeros((64, 64, 3), dtype=np.uint8)
        raster[8:16, 48:56, 0] = 1
        Image.fromarray(raster).save(masks / "mask.png")
        payload["annotations"] = [{"image_id": 1, "file_name": "mask.png", "segments_info": [segment]}]
        extra = ["--coco-panoptic", str(coco), "--panoptic-masks-dir", str(masks)]
    else:
        payload["annotations"] = [{**segment, "image_id": 1,
            "segmentation": [[x, 8, x+8, 8, x+8, 16, x, 16]]}]
        extra = ["--coco-instances", str(coco)]
    coco.write_text(json.dumps(payload))
    result = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint,
        *extra, "--spatial-pca-map", "--spatial-masks"))
    if kind.startswith("invalid"):
        assert result.exit_code != 0
        return
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "product" / "spatial_visualization.json").read_text())
    assert manifest["maps"][0]["status"] == "written"
    assert manifest["masks"]["images"]["a.png"]["base"]["status"] == "dimension_mismatch"


def test_display_masks_isolate_conflicting_source_sizes(tmp_path):
    import numpy as np
    from otuformer.data.reader import read_dataset
    images = write_images(tmp_path / "images", keys=("a.png",), size=(32,32))
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    instances = write_coco(tmp_path / "instances.json")
    payload = json.loads(instances.read_text())
    payload["images"][0].update(width=32,height=32)
    instances.write_text(json.dumps(payload))
    panoptic = tmp_path / "panoptic.json"
    masks = tmp_path / "masks"
    masks.mkdir()
    raster = np.zeros((64,64,3), dtype=np.uint8)
    raster[8:16,48:56,0] = 1
    Image.fromarray(raster).save(masks / "mask.png")
    panoptic.write_text(json.dumps({"images":[{"id":1,"file_name":"a.png","width":64,"height":64}],
        "categories":[{"id":4,"name":"Head"}], "annotations":[{"image_id":1,"file_name":"mask.png",
        "segments_info":[{"id":1,"category_id":4,"bbox":[48,8,8,8],"area":64,"iscrowd":0}]}]}))
    ordinary = read_dataset(images, coco_instances=instances, coco_panoptic=panoptic, panoptic_masks_dir=masks)
    assert not ordinary.validation.valid
    assert any(issue.code == "conflicting_dimensions" for issue in ordinary.validation.issues)
    result = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint,
        "--coco-instances",str(instances),"--coco-panoptic",str(panoptic),
        "--panoptic-masks-dir",str(masks),"--spatial-pca-map","--spatial-masks"))
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "product" / "spatial_visualization.json").read_text())
    mask = manifest["masks"]["images"]["a.png"]["base"]
    assert mask["status"] == "mapped"
    assert {(item["source_id"], item["annotation_id"], item["status"]) for item in mask["records"]} == {
        ("instances", 1, "mapped"), ("panoptic", 1, "dimension_mismatch"),
    }


@pytest.mark.parametrize("valid", [True, False])
def test_display_keypoint_frame_mismatch_is_scoped(tmp_path, valid):
    images = write_images(tmp_path / "images", keys=("a.png",), size=(32,32))
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    instances = write_coco(tmp_path / "instances.json")
    points = tmp_path / "keypoints.json"
    payload = json.loads(instances.read_text())
    payload["categories"][0].update(keypoints=["p"], skeleton=[])
    payload["annotations"][0].update(keypoints=[48 if valid else 80,8,2],num_keypoints=1)
    points.write_text(json.dumps(payload))
    result = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint,
        "--coco-instances",str(instances),"--coco-keypoints",str(points),"--spatial-pca-map","--spatial-masks"))
    assert (result.exit_code == 0) == valid, result.output


def test_coco_extension_cannot_override_mask_dimensions(tmp_path):
    images, checkpoint = square_images(tmp_path)
    coco = write_coco(tmp_path / "coco.json")
    payload = json.loads(coco.read_text())
    payload["annotations"][0]["visualization_dimension_mismatch"] = True
    coco.write_text(json.dumps(payload))
    result = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint,
        "--coco-instances", str(coco), "--spatial-pca-map", "--spatial-masks"))
    assert result.exit_code == 0, result.output
    out = tmp_path / "product"
    manifest = json.loads((out / "spatial_visualization.json").read_text())
    assert manifest["masks"]["images"]["a.png"]["base"]["status"] == "mapped"
    from otuformer.spatial.storage import open_spatial_product
    reader = open_spatial_product(out)
    try:
        assert reader.annotation_records("a.png")[0]["annotation"] == payload["annotations"][0]
    finally:
        reader.close()


def test_spatial_masks_are_mapped_into_the_product(tmp_path):
    images, checkpoint = square_images(tmp_path)
    coco = write_coco(tmp_path / "coco.json")
    out = tmp_path / "product"

    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path,
            images,
            checkpoint,
            "--coco-instances",
            str(coco),
            "--spatial-pca-map",
            "--spatial-masks",
        ),
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "spatial_visualization.json").read_text())
    entry = manifest["masks"]["images"]["a.png"]["base"]
    assert entry["status"] == "mapped"
    assert manifest["masks"]["geometry"] == "segmentation"
    assert manifest["masks"]["display"] == "overlay"


def test_cpus_bounds_workers_and_sets_torch_threads(tmp_path, monkeypatch):
    images, checkpoint = square_images(tmp_path)
    calls: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", lambda value: calls.append(value))

    result = runner.invoke(
        app,
        spatial_argv(tmp_path, images, checkpoint, "--spatial-pca-map", "--cpus", "2"),
    )
    assert result.exit_code == 0, result.output
    assert calls == [2]
    manifest = json.loads((tmp_path / "product" / "spatial_visualization.json").read_text())
    assert manifest["resolved"]["workers"] == 2

    zero_out = tmp_path / "zero"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--out-dir",
            str(zero_out),
            "--spatial-pca-map",
            "--cpus",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls == [2]  # <=0 leaves PyTorch threads unchanged (one worker)
    manifest = json.loads((zero_out / "spatial_visualization.json").read_text())
    assert manifest["resolved"]["workers"] == 1


def test_spatial_visualization_options_are_rejected_for_embedding(tmp_path):
    images, checkpoint = square_images(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--out-dir",
            str(out),
            "--spatial-pca-map",
        ],
    )
    assert result.exit_code != 0
    assert "spatialonly" in flat(result.output) or "spatial" in flat(result.output)
    assert not out.exists()


def test_end_to_end_embedding_and_spatial_visualizations(tmp_path):
    """One selection, both output kinds: matrices, maps, masks, stable IDs."""
    images = write_images(tmp_path / "images", size=(64, 64))
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    labels = tmp_path / "labels.csv"
    labels.write_text("image,label\nnested/b.png,001\na.png,NA\n", encoding="utf-8")
    coco = write_coco(tmp_path / "coco.json")
    points = write_points(
        tmp_path / "points.csv",
        [("a.png", 32, 32), ("nested/b.png", 32, 32)],
    )
    vectors = tmp_path / "vectors"
    spatial = tmp_path / "spatial"

    embedding = runner.invoke(
        app,
        [
            "extract",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--label-csv",
            str(labels),
            "--similarity-max-images",
            "2000",
            "--out-dir",
            str(vectors),
            "--num-workers",
            "0",
        ],
    )
    assert embedding.exit_code == 0, embedding.output
    ids = pd.read_csv(vectors / "embeddings.csv")["id"].tolist()
    assert ids == ["nested/b.png", "a.png"]  # the CSV selection order
    assert pd.read_csv(vectors / "similarity_matrix.csv", index_col="id").index.tolist() == ids
    matrix = np.load(vectors / "similarity_matrix.npy")
    assert matrix.shape == (len(ids), len(ids))
    assert (vectors / "similarity_heatmap.pdf").is_file()
    assert pd.read_csv(vectors / "similarity_heatmap_order.csv")["id"].tolist() == ids

    extraction = runner.invoke(
        app,
        [
            "extract",
            "--output-kind",
            "spatial",
            "--checkpoint",
            str(checkpoint),
            "--input-images-dir",
            str(images),
            "--label-csv",
            str(labels),
            "--coco-instances",
            str(coco),
            "--spatial-pca-map",
            "--spatial-query-csv",
            str(points),
            "--spatial-attention-map",
            "--spatial-masks",
            "--out-dir",
            str(spatial),
        ],
    )
    assert extraction.exit_code == 0, extraction.output

    manifest = json.loads((spatial / "spatial_visualization.json").read_text())
    # Checkpoint extraction captures CLS attention for the stored base views.
    assert manifest["attention"]["status"] == "available"
    assert manifest["attention"]["layers"]["blocks.11"]["status"] == "available"
    assert manifest["masks"]["images"]["a.png"]["base"]["status"] == "mapped"
    assert (
        manifest["masks"]["images"]["nested/b.png"]["base"]["status"]
        == "no_matching_annotation"
    )
    statuses = {
        (entry["image_key"], entry["kind"]): entry["status"]
        for entry in manifest["maps"]
    }
    for key in ids:
        assert statuses[(key, "pca")] == "written"
        assert statuses[(key, "query_similarity")] == "written"
        assert statuses[(key, "attention")] == "written"

    from otuformer.spatial.storage import open_spatial_product

    with open_spatial_product(spatial) as reader:
        # Same stable image IDs and selection order as the embedding products.
        assert list(reader.image_keys) == ids
    attention_path = spatial / next(
        entry["path"]
        for entry in manifest["maps"]
        if entry["kind"] == "attention" and entry["status"] == "written"
    )
    assert attention_path.is_file()
    envelope = json.loads((spatial / "run_provenance.json").read_text())
    assert envelope["status"] == "completed"
    assert envelope["visualizations"]["status"] == "completed"


def test_malformed_query_csv_is_rejected_before_the_model_runs(tmp_path):
    images, checkpoint = square_images(tmp_path)
    points = tmp_path / "points.csv"
    points.write_text("image,x\nplate/a.png,1\n", encoding="utf-8")
    out = tmp_path / "product"

    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path,
            images,
            checkpoint,
            "--spatial-pca-map",
            "--spatial-query-csv",
            str(points),
        ),
    )

    assert result.exit_code != 0
    assert "image, x, y" in flat(result.output) or "imagexy" in flat(result.output)
    assert not out.exists()


def test_spatial_log_covers_every_applicable_option(tmp_path):
    from typer.main import get_command

    from otuformer.spatial.request import EMBEDDING_ONLY_OPTIONS

    images, checkpoint = square_images(tmp_path)
    assert runner.invoke(app, spatial_argv(tmp_path, images, checkpoint)).exit_code == 0
    logged = parse_log(tmp_path / "product" / "logs" / "extract.log")["parameters"]
    command = get_command(app).commands["extract"]
    applicable = {
        parameter.name
        for parameter in command.params
        if getattr(parameter, "name", None) not in ("ctx", "context")
    } - set(EMBEDDING_ONLY_OPTIONS)
    assert applicable - set(logged) == set()


def test_spatial_map_space_selects_the_output_canvas(tmp_path):
    images, checkpoint = square_images(tmp_path)  # 64x64 images, 32px view
    out = tmp_path / "product"

    result = runner.invoke(
        app,
        spatial_argv(
            tmp_path,
            images,
            checkpoint,
            "--spatial-pca-map",
            "--spatial-map-space",
            "both",
        ),
    )

    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "spatial_visualization.json").read_text())
    assert manifest["requested"]["map_space"] == "both"
    assert manifest["resolved"]["map_space"] == ["source", "view"]
    pcas = [entry for entry in manifest["maps"] if entry["kind"] == "pca"]
    assert {entry["space"] for entry in pcas} == {"source", "view"}
    sizes = {}
    for entry in pcas:
        with Image.open(out / entry["path"]) as image:
            sizes[entry["space"]] = image.size
    assert sizes == {"source": (64, 64), "view": (32, 32)}


def test_spatial_extraction_shows_progress_for_the_model_phase(tmp_path, monkeypatch):
    import otuformer.spatial.extractor as spatial_extractor

    images, checkpoint = square_images(tmp_path)
    calls: list[dict] = []

    class Recorder:
        def __init__(self, iterable=None, **kwargs):
            self._items = list(iterable or ())
            calls.append(kwargs)

        def __iter__(self):
            return iter(self._items)

        def update(self, step=1):
            pass

        def close(self):
            pass

    monkeypatch.setattr(spatial_extractor, "tqdm", Recorder)

    result = runner.invoke(app, spatial_argv(tmp_path, images, checkpoint))

    assert result.exit_code == 0, result.output
    assert calls and calls[0]["desc"] == "Spatial features"
    assert calls[0]["ncols"] == 120


def test_fused_spatial_online_and_read_parity(tmp_path):
    """A fused product stores only the final grid; reads reproduce it exactly."""
    import numpy as np
    from otuformer.spatial.storage import open_spatial_product

    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")

    per_layer = tmp_path / "per-layer"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind", "spatial",
            "--checkpoint", str(checkpoint),
            "--input-images-dir", str(images),
            "--out-dir", str(per_layer),
            "--feature-layers", "blocks.0,blocks.1",
        ],
    )
    assert result.exit_code == 0, result.output

    fused = tmp_path / "fused"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind", "spatial",
            "--checkpoint", str(checkpoint),
            "--input-images-dir", str(images),
            "--out-dir", str(fused),
            "--feature-layers", "blocks.0,blocks.1",
            "--feature-aggregation", "mean",
            "--spatial-eval",
            "--spatial-eval-sample-size", "1",
        ],
    )
    assert result.exit_code == 0, result.output

    manifest = json.loads((fused / "spatial_manifest.json").read_text())
    assert "schema_version" not in manifest
    contract = manifest["feature_contract"]
    assert contract["aggregation"] == "mean"
    (representation,) = contract["representations"]
    assert representation["sources"] == ["blocks.0", "blocks.1"]
    index = [
        json.loads(line)
        for line in (fused / "spatial_index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert all("schema_version" not in entry for entry in index)
    assert index[0]["feature_layers"] == ["mean"]
    assert set(index[0]["arrays"]) >= {"feature:mean"}
    assert not {"feature:blocks.0", "feature:blocks.1"} & set(index[0]["arrays"])

    diagnostics = json.loads((fused / "spatial_diagnostics.json").read_text())
    assert diagnostics["layers"] == ["mean"]

    # The stored grid is the mean of the two per-layer grids it names.
    per_reader = open_spatial_product(per_layer)
    fused_reader = open_spatial_product(fused)
    try:
        assert fused_reader.product_id != per_reader.product_id
        assert fused_reader.evaluation_plan["schema_version"] == 1
        key = fused_reader.image_keys[0]
        fused_view = fused_reader.get_view(key, "base")
        expected = (
            per_reader.get_view(key, "base").features["blocks.0"]
            + per_reader.get_view(key, "base").features["blocks.1"]
        ) / 2.0
        np.testing.assert_allclose(
            fused_view.features["mean"], expected, atol=1e-5, rtol=1e-4
        )
        assert tuple(fused_view.features) == ("mean",)
        # Support/geometry are shared, unchanged by fusion.
        assert np.array_equal(
            fused_view.patch_sampling_valid,
            per_reader.get_view(key, "base").patch_sampling_valid,
        )
    finally:
        per_reader.close()
        fused_reader.close()

    # Reading the product reproduces the same numeric diagnostics.
    read_out = tmp_path / "read"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind", "spatial",
            "--spatial-input", str(fused),
            "--out-dir", str(read_out),
        ],
    )
    assert result.exit_code == 0, result.output
    read_diagnostics = json.loads((read_out / "spatial_diagnostics.json").read_text())
    assert read_diagnostics["layers"] == ["mean"]
    assert read_diagnostics["rows"] == diagnostics["rows"]
    assert read_diagnostics["views"] == diagnostics["views"]
    assert read_diagnostics["averages"] == diagnostics["averages"]

    # A read may not re-define the sealed representation before output mutation.
    guarded = tmp_path / "guarded"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind", "spatial",
            "--spatial-input", str(fused),
            "--out-dir", str(guarded),
            "--feature-aggregation", "concat",
        ],
    )
    assert result.exit_code != 0
    assert not (guarded / "spatial_manifest.json").exists()


def test_fused_spatial_attention_stays_per_source_block(tmp_path):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    out = tmp_path / "product"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind", "spatial",
            "--checkpoint", str(checkpoint),
            "--input-images-dir", str(images),
            "--out-dir", str(out),
            "--feature-layers", "blocks.0,blocks.1",
            "--feature-aggregation", "mean",
            "--spatial-attention-map",
            "--spatial-pca-map",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "spatial_visualization.json").read_text())
    assert manifest["requested"]["layers"] == ["mean"]
    # Attention is recorded for the real source blocks, never for the fused output.
    assert manifest["requested"]["attention_layers"] == ["blocks.0", "blocks.1"]
    assert set(manifest["attention"]["layers"]) == {"blocks.0", "blocks.1"}
    assert "mean" not in manifest["attention"]["layers"]
    assert any(
        entry["kind"] == "pca" and entry["layer"] == "mean"
        for entry in manifest["maps"]
    )
    assert not any(
        entry["kind"] == "attention" and entry["layer"] == "mean"
        for entry in manifest["maps"]
    )

    # A stored read cannot expose attention, and that never suppresses maps.
    read_out = tmp_path / "read"
    result = runner.invoke(
        app,
        [
            "extract",
            "--output-kind", "spatial",
            "--spatial-input", str(out),
            "--out-dir", str(read_out),
            "--spatial-attention-map",
            "--spatial-pca-map",
        ],
    )
    assert result.exit_code == 0, result.output
    read_manifest = json.loads((read_out / "spatial_visualization.json").read_text())
    assert read_manifest["attention"]["status"] == "unavailable"
    assert any(
        entry["kind"] == "pca" and entry["status"] == "written"
        for entry in read_manifest["maps"]
    )
