"""Exemplar end-to-end lifecycle, evaluation, extension and offline CLI tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.downstream.segment.exemplar import recovery as recovery_module
from otuformer.downstream.segment.exemplar import runtime as runtime_module
from otuformer.downstream.segment.exemplar.artifacts import open_exemplar_product
from otuformer.downstream.segment.exemplar.evaluation import EVALUATION_FILES
from otuformer.downstream.segment.exemplar.inputs import resolve_exemplar_request
from otuformer.downstream.segment.exemplar.recovery import ExemplarRecovery
from tests.downstream.segment.exemplar.support import (
    build_reference_manifest,
    write_target_images,
)
from tests.downstream.segment.exemplar.test_evaluation import (
    _controlled_product,
    _truth_fixture,
)
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_json,
)
from tests.downstream.segment.support.segment_features import _checkpoint, _state


def _online_truth(tmp_path: Path, *, concept="Head", keys=("t1.png", "t2.png")):
    images = [image_entry(index, key, 16, 16) for index, key in enumerate(keys, 1)]
    annotations = [
        annotation(
            index,
            index,
            1,
            [polygon(2, 2, 12, 12)],
            bbox=(2, 2, 10, 10),
            area=100.0,
        )
        for index in range(1, len(keys) + 1)
    ]
    coco = write_json(
        tmp_path / "truth.coco.json",
        coco_source(images, annotations, categories=[{"id": 1, "name": concept}]),
    )
    selection = write_csv(
        tmp_path / "truth.csv",
        ["image", "annotation_status", "candidate_count"],
        [[key, "complete", str(index)] for index, key in enumerate(keys, 1)],
    )
    return selection, coco


def _fixture(
    tmp_path: Path,
    *,
    size=32,
    feature_view="raw",
    fusion_mode="prototype",
    counts=True,
    keys=("ref-a",),
    reference_mode="multi-shot",
):
    images = tmp_path / "images"
    targets, _paths = write_target_images(images, keys=("t1.png", "t2.png"))
    truth, coco = _online_truth(tmp_path)
    manifest, _payload = build_reference_manifest(
        tmp_path / "manifest",
        keys=keys,
        species=("spA",) * len(keys),
        conditions=[
            {
                "support_type": "mask",
                "reference_mode": reference_mode,
                "fusion_mode": fusion_mode,
            }
        ],
    )
    checkpoint = _checkpoint(
        tmp_path / "ssl.pth", {"teacher": _state(11, size=size)}, size=size
    )
    values = {
        "out_dir": tmp_path / "out",
        "checkpoint": checkpoint,
        "input_images_dir": images,
        "input_data": targets,
        "reference_manifest": manifest,
        "support_type": "mask",
        "reference_mode": reference_mode,
        "fusion_mode": fusion_mode,
        "feature_view": feature_view,
        "truth_data": truth,
        "coco_instances": coco,
        "export_components": True,
    }
    if counts:
        values["counts_reference"] = "candidate_count"
        values["counts_reference_semantics"] = "candidate-components"
    return resolve_exemplar_request(values), {"truth": truth, "coco": coco}


def test_online_checkpoint_evaluation_lifecycle_and_basis_rank_metadata(tmp_path):
    request, _inputs = _fixture(tmp_path, size=96, feature_view="debiased")
    port = ExemplarRecovery()
    try:
        outcome = runtime_module.run_exemplar(request, recovery=port)
    finally:
        port.close()
    assert outcome.status == "complete"
    root = Path(request.out_dir)
    product = open_exemplar_product(root)
    assert product.requested_keys == ("t1.png", "t2.png")
    assert product.manifest["method"]["official"] is True
    assert product.manifest["method"]["extension"] is False
    assert product.manifest["feature_view"] == "debiased"
    assert product.manifest["rank_selection"]["rank"] == 24
    assert product.manifest["counts_declaration"] == {
        "column": "candidate_count",
        "semantics": "candidate-components",
    }
    evaluation = root / "evaluation"
    for name in EVALUATION_FILES:
        assert (evaluation / name).is_file(), name
    summary = json.loads((evaluation / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["prediction_manifest_sha256"] == product.manifest_sha256
    assert summary["metrics"]["truth_images"] == 2
    assert summary["metrics"]["prediction_images"] == 2
    assert summary["metrics"]["confirmed_empty_images"] == 0
    assert summary["metrics"]["count_kind"] == "candidate_components"
    assert summary["metrics"]["count_samples"] == 2
    assert summary["feature_view"] == "debiased"
    assert summary["condition"]["reference_mode"] == "multi-shot"
    provenance = json.loads((evaluation / "evaluation_provenance.json").read_text())
    assert provenance["status"] == "complete"
    assert provenance["prediction_manifest_sha256"] == product.manifest_sha256
    assert provenance["counts_declaration"] == product.manifest["counts_declaration"]
    assert provenance["counts_reference_semantics"] == "candidate-components"
    journal_receipt = json.loads((root / ".batch-resume" / "final.json").read_text())
    assert "evaluation/summary.json" in journal_receipt["files"]
    assert "evaluation/evaluation_provenance.json" in journal_receipt["files"]
    assert "manifest.json" in journal_receipt["files"]


def test_official_prototype_and_score_fusion_extension_are_separately_identified(tmp_path):
    prototype_request, _ = _fixture(tmp_path / "proto", size=32, fusion_mode="prototype")
    score_request, _ = _fixture(tmp_path / "score", size=32, fusion_mode="score")
    prototype_outcome = runtime_module.run_exemplar(
        prototype_request, recovery=ExemplarRecovery()
    )
    score_outcome = runtime_module.run_exemplar(score_request, recovery=ExemplarRecovery())
    assert prototype_outcome.status == "complete" and score_outcome.status == "complete"
    proto = open_exemplar_product(Path(prototype_request.out_dir))
    score = open_exemplar_product(Path(score_request.out_dir))
    assert proto.manifest["method"]["name"] == "insid3-style-prototype-averaging"
    assert proto.manifest["method"]["official"] is True
    assert proto.manifest["method"]["extension"] is False
    assert score.manifest["method"]["name"] == "otuformer-arithmetic-mean-score-fusion"
    assert score.manifest["method"]["official"] is False
    assert score.manifest["method"]["extension"] is True
    assert score.manifest["condition"]["fusion_mode"] == "score"
    for request, product in ((prototype_request, proto), (score_request, score)):
        summary = json.loads(
            (Path(request.out_dir) / "evaluation" / "summary.json").read_text()
        )
        assert summary["method"] == product.manifest["method"]
        assert summary["condition"] == product.manifest["condition"]


def test_evaluation_failure_leaves_partial_resumable_run_and_resume_reevaluates(
    tmp_path, monkeypatch
):
    request, _inputs = _fixture(tmp_path, size=32, counts=True)
    original_evaluate = recovery_module.evaluate_online_exemplar
    calls = []

    def failing(*args, **kwargs):
        calls.append("fail")
        raise ValueError("simulated evaluation failure")

    monkeypatch.setattr(recovery_module, "evaluate_online_exemplar", failing)
    port = ExemplarRecovery()
    try:
        with pytest.raises(ValueError, match="simulated evaluation failure"):
            runtime_module.run_exemplar(request, recovery=port)
    finally:
        port.close()
    root = Path(request.out_dir)
    assert calls == ["fail"]
    assert (root / "manifest.json").is_file()
    assert (root / "predictions" / "predictions.jsonl").is_file()
    assert not (root / ".batch-resume" / "final.json").exists()
    assert not (root / "evaluation" / "summary.json").exists() or json.loads(
        (root / "evaluation" / "summary.json").read_text()
    )["status"] == "incomplete"

    monkeypatch.setattr(recovery_module, "evaluate_online_exemplar", original_evaluate)
    match_calls = []
    original_match = runtime_module.match_target

    def counting_match(*args, **kwargs):
        match_calls.append(1)
        return original_match(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "match_target", counting_match)
    resume_request = replace(request, resume=True)
    resume_port = ExemplarRecovery()
    try:
        resumed = runtime_module.run_exemplar(resume_request, recovery=resume_port)
    finally:
        resume_port.close()
    assert resumed.status == "complete"
    assert resumed.record["reused_keys"] == ["t1.png", "t2.png"]
    assert resumed.record["processed_keys"] == []
    assert match_calls == []
    assert (root / ".batch-resume" / "final.json").is_file()
    for name in EVALUATION_FILES:
        assert (root / "evaluation" / name).is_file(), name
    assert json.loads((root / "evaluation" / "summary.json").read_text())["status"] == "complete"


def test_offline_cli_evaluation_accepts_counts_and_rejects_inference_options(tmp_path):
    product = _controlled_product(tmp_path)
    _truth, selection, coco = _truth_fixture(tmp_path, product)
    out = tmp_path / "offline-eval"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "downstream",
            "segment",
            "exemplar",
            "--predictions",
            str(product.root),
            "--truth-data",
            str(selection),
            "--coco-instances",
            str(coco),
            "--categories",
            "Head",
            "--counts-reference",
            "candidate_count",
            "--counts-reference-semantics",
            "candidate-components",
            "--out-dir",
            str(out),
        ],
        terminal_width=200,
        color=False,
    )
    assert result.exit_code == 0, result.output
    for name in EVALUATION_FILES:
        assert (out / name).is_file(), name
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["metrics"]["truth_images"] == 4
    assert summary["metrics"]["count_kind"] == "candidate_components"
    provenance = json.loads((out / "evaluation_provenance.json").read_text())
    assert provenance["prediction_manifest_sha256"] == product.manifest_sha256
    assert provenance["counts_declaration"] == {
        "column": "candidate_count",
        "semantics": "candidate-components",
    }
    for extra in (
        ["--resume"],
        ["--checkpoint", str(tmp_path / "ssl.pth")],
        ["--feature-view", "debiased"],
        ["--export-components"],
    ):
        rejected = runner.invoke(
            app,
            [
                "downstream",
                "segment",
                "exemplar",
                "--predictions",
                str(product.root),
                "--truth-data",
                str(selection),
                "--coco-instances",
                str(coco),
                "--categories",
                "Head",
                "--out-dir",
                str(tmp_path / "rejected-eval"),
                *extra,
            ],
            terminal_width=200,
            color=False,
        )
        assert rejected.exit_code != 0
        assert "rejected" in rejected.output


def test_one_shot_runtime_persists_reference_masks_and_reports_reference_level(tmp_path):
    request, _inputs = _fixture(
        tmp_path,
        size=32,
        keys=("ref-a", "ref-b"),
        reference_mode="one-shot",
        counts=False,
    )
    outcome = runtime_module.run_exemplar(request, recovery=ExemplarRecovery())
    assert outcome.status == "complete"
    root = Path(request.out_dir)
    product = open_exemplar_product(root)
    for key in ("t1.png", "t2.png"):
        record = product.records[key]
        assert [entry["reference_id"] for entry in record.reference_results] == [
            "ref-a",
            "ref-b",
        ]
        for entry in record.reference_results:
            assert (root / entry["mask_path"]).is_file()
            assert entry["support"] == "full_canvas"
    summary = json.loads((root / "evaluation" / "summary.json").read_text())
    reference_level = summary["reference_level"]
    assert reference_level["mode"] == "one-shot"
    assert reference_level["reference_ids"] == ["ref-a", "ref-b"]
    assert reference_level["reference_count"] == 2
    assert "foreground_miou" in reference_level["macro_mean"]
    assert "foreground_miou" in reference_level["distribution"]
    assert len(reference_level["per_reference"]) == 2
    receipt = json.loads((root / ".batch-resume" / "final.json").read_text())
    assert any(
        name.startswith("predictions/reference_results/")
        for name in receipt["files"]
    )
