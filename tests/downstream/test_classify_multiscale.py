"""Multi-view classification score products, recipes, calibration and recovery."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from otuformer.cli.main import app
from otuformer.downstream.batch_resume import json_bytes
from otuformer.downstream.classify.multiscale import (
    classification_inference_recipe,
    mean_view_log_probabilities,
    stable_log_softmax,
    validate_classification_inference_recipe,
)
from tests.support.downstream import write_downstream_fixture

RUNNER = CliRunner()


def _read_rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.read_text().splitlines()))


def test_mean_view_log_probabilities_is_equal_probability_not_mean_logits():
    logits = np.asarray([[3.0, -1.0, 0.5], [-20.0, 2.0, 1.0]])
    other = np.asarray([[-4.0, 0.0, 2.0], [1.0, 4.0, -3.0]])
    first = stable_log_softmax(logits)
    second = stable_log_softmax(other)
    fused = mean_view_log_probabilities([first, second])
    expected = np.log((np.exp(first) + np.exp(second)) / 2.0)
    assert np.allclose(np.exp(fused), np.exp(expected), rtol=1e-14, atol=1e-14)
    assert np.allclose(np.exp(fused).sum(axis=1), 1.0, rtol=1e-14, atol=1e-14)
    mean_logit_softmax = np.exp(logits + other - (logits + other).max(axis=1, keepdims=True))
    mean_logit_softmax /= mean_logit_softmax.sum(axis=1, keepdims=True)
    assert not np.allclose(np.exp(fused), mean_logit_softmax, atol=1e-2)
    assert list(np.argmax(fused, axis=1)) == list(np.argmax(expected, axis=1))
    assert list(np.argsort(-fused[0], kind="stable")[:3]) == list(
        np.argsort(-expected[0], kind="stable")[:3]
    )

    extreme = stable_log_softmax(
        np.asarray([[1000.0, -2000.0], [999.0, -2000.0]])
    )
    fused_extreme = mean_view_log_probabilities([extreme])
    assert np.isfinite(fused_extreme).all()
    assert float(fused_extreme[0, 1]) < -1000.0
    assert float(np.exp(fused_extreme)[0, 1]) == 0.0
    assert float(np.exp(fused_extreme[0]).max()) == pytest.approx(1.0)

    for bad in (
        [],
        [np.zeros((2, 3))],
        [first, first[:, :2]],
        [np.asarray([[np.nan, 0.0, 0.0]])],
        [np.asarray([[np.log(0.2), np.log(0.2), 0.0]])],
    ):
        with pytest.raises(ValueError):
            mean_view_log_probabilities(bad)


def test_single_view_probabilities_preserve_legacy_calibration_boundary(monkeypatch):
    from types import SimpleNamespace
    from otuformer.downstream.classify import context
    from otuformer.downstream.classify.commands import _classification_fused_scores
    from otuformer.downstream.classify.rejection import known_score

    logits = np.asarray([[0.0, -0.875]])
    monkeypatch.setattr(context, "rows_for", lambda *args: np.zeros((1, 2)))
    head = SimpleNamespace(logits=lambda rows: logits)
    logp, probabilities, ranking = _classification_fused_scores(
        {}, head, [object()], object(), use_cache=False,
    )
    historical_threshold = known_score(logits)[0]
    assert probabilities.max(axis=1)[0] == historical_threshold
    assert probabilities.max(axis=1)[0] >= historical_threshold
    assert np.array_equal(ranking, logits)
    assert np.isfinite(logp).all()


def test_stable_log_softmax_keeps_shifted_normalizer_for_large_common_offsets():
    equal = stable_log_softmax(np.asarray([[1e16, 1e16, 1e16]]))
    assert np.allclose(equal, np.full((1, 3), -np.log(3.0)), rtol=0, atol=1e-16)
    assert np.exp(equal).sum(axis=1) == pytest.approx([1.0], abs=1e-15)

    shifted = np.asarray([[0.0, -2.0, -4.0]])
    expected = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    unequally = stable_log_softmax(np.asarray([[1e16, 1e16 - 2.0, 1e16 - 4.0]]))
    assert np.allclose(unequally, expected, rtol=0, atol=1e-15)
    assert np.exp(unequally).sum(axis=1) == pytest.approx([1.0], abs=1e-15)
    assert float(unequally[0, 0] - unequally[0, 1]) == pytest.approx(2.0, abs=1e-12)

    underflow = stable_log_softmax(np.asarray([[1e16, 1e16 - 2.0, -1e16]]))
    assert np.isfinite(underflow).all()
    assert float(np.exp(underflow)[0, 2]) == 0.0
    assert np.exp(underflow).sum(axis=1) == pytest.approx([1.0], abs=1e-15)
    assert float(underflow[0, 2]) < -1e16


def test_large_common_offset_logits_publish_normalized_products_single_and_multiview(
    online, tmp_path, monkeypatch
):
    from otuformer.downstream.classify.head import LinearHead

    original = LinearHead.logits

    def offset_logits(self, features):
        raw = original(self, features)
        values = np.empty((raw.shape[0], 3), dtype=np.float64)
        values[:, 0] = 1e16
        values[:, 1] = 1e16 - 2.0
        values[:, 2] = -1e16
        return values

    monkeypatch.setattr(LinearHead, "logits", offset_logits)
    shifted = np.asarray([0.0, -2.0, -2e16])
    log_denominator = np.log(np.exp(shifted).sum())
    expected_logp = shifted - log_denominator
    expected_prob = np.exp(expected_logp)
    for name, extra in (("single", ()), ("multi", ("--tta-scales", "48"))):
        out = tmp_path / name
        _predict(online, out, "--save-probabilities", *extra)
        summary = json.loads((out / "summary.json").read_text())
        classes = summary["classes"]
        probability_columns = [summary["probability_columns"][label] for label in classes]
        log_columns = [summary["log_probability_columns"][label] for label in classes]
        predictions = _read_rows(out / "predictions.csv")
        probabilities = _read_rows(out / "probabilities.csv")
        log_probabilities = _read_rows(out / "log_probabilities.csv")
        for prediction, probability_row, log_row in zip(
            predictions, probabilities, log_probabilities, strict=True
        ):
            probability = np.asarray(
                [float(probability_row[column]) for column in probability_columns]
            )
            log_probability = np.asarray(
                [float(log_row[column]) for column in log_columns]
            )
            assert np.isfinite(log_probability).all()
            assert np.allclose(probability, expected_prob, rtol=1e-14, atol=1e-15)
            assert np.allclose(np.exp(log_probability), probability, rtol=1e-14, atol=1e-15)
            assert probability.sum() == pytest.approx(1.0, abs=1e-14)
            assert probability[2] == 0.0
            assert log_probability[2] < -1e16
            assert float(prediction["max_softmax"]) == pytest.approx(
                float(probability.max()), abs=1e-14
            )
            assert prediction["candidate"] == classes[int(np.argmax(log_probability))]


def test_classification_inference_recipe_exact_fields_and_validation():
    recipe = classification_inference_recipe(
        32, [32, 48], eval_transform="center-crop", gallery=True
    )
    assert recipe == {
        "kind": "classification",
        "base_size": 32,
        "sizes": [32, 48],
        "reduction": "mean-probability",
        "eval_transform": "center-crop",
        "gallery_reduction": "mean-l2",
    }
    assert validate_classification_inference_recipe(recipe, gallery=True) == recipe
    with pytest.raises(ValueError, match="gallery_reduction"):
        validate_classification_inference_recipe(
            classification_inference_recipe(32, [32], eval_transform="center-crop", gallery=False),
            gallery=True,
        )
    single_view = classification_inference_recipe(
        32, [32], eval_transform="center-crop", gallery=False
    )
    for change in (
        {"kind": "descriptor"},
        {"reduction": "mean-logit"},
        {"sizes": [48, 32]},
        {"sizes": [32, 32]},
        {"eval_transform": "unknown"},
        {"extra": True},
    ):
        altered = {**recipe, **change}
        with pytest.raises(ValueError):
            validate_classification_inference_recipe(altered)
    with pytest.raises(ValueError, match="gallery_reduction"):
        validate_classification_inference_recipe(
            {**single_view, "gallery_reduction": "mean-l2"}, gallery=False
        )


@pytest.fixture(scope="module")
def online(tmp_path_factory):
    root = tmp_path_factory.mktemp("classify-multiscale")
    fx = write_downstream_fixture(root / "fx")
    common = [
        "--checkpoint", str(fx["checkpoint"]),
        "--input-images-dir", str(fx["images"]),
        "--device", "cpu", "--num-workers", "0",
    ]
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "train", *common,
            "--train-data", str(fx["train"]), "--val-data", str(fx["val"]),
            "--max-epochs", "2", "--out-dir", str(root / "train"),
        ],
    )
    assert result.exit_code == 0, result.output
    return {
        "root": root,
        "fx": fx,
        "common": common,
        "head": root / "train" / "head.pth",
    }


def _predict(online, out: Path, *extra: str, status: int = 0):
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "predict",
            *online["common"],
            "--head", str(online["head"]),
            "--input-data", str(online["fx"]["test"]),
            "--out-dir", str(out),
            *extra,
        ],
    )
    assert result.exit_code == status, (result.output, result.exception)
    return result


def test_multiview_probability_and_log_probability_products(online, tmp_path):
    out = tmp_path / "predict"
    _predict(online, out, "--tta-scales", "48", "--save-probabilities")
    assert {p.name for p in out.iterdir()} == {
        "logs", ".batch-resume", "predictions.csv", "probabilities.csv",
        "log_probabilities.csv", "summary.json", "run_provenance.json",
    }
    assert not (out / "logits.csv").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["inference_recipe"] == {
        "kind": "classification",
        "base_size": 32,
        "sizes": [32, 48],
        "reduction": "mean-probability",
        "eval_transform": "center-crop",
    }
    classes = summary["classes"]
    probability_columns = [summary["probability_columns"][label] for label in classes]
    log_columns = [summary["log_probability_columns"][label] for label in classes]
    assert probability_columns == [f"prob_{label}" for label in classes]
    assert log_columns == [f"log_prob_{label}" for label in classes]
    assert "logit_columns" not in summary
    predictions = _read_rows(out / "predictions.csv")
    probabilities = _read_rows(out / "probabilities.csv")
    log_probabilities = _read_rows(out / "log_probabilities.csv")
    assert list(probabilities[0]) == ["sample_id", *probability_columns]
    assert list(log_probabilities[0]) == ["sample_id", *log_columns]
    assert [row["sample_id"] for row in predictions] == [row["sample_id"] for row in probabilities] == [row["sample_id"] for row in log_probabilities]
    for prediction, probability_row, log_row in zip(predictions, probabilities, log_probabilities, strict=True):
        probability = np.asarray([float(probability_row[column]) for column in probability_columns])
        log_probability = np.asarray([float(log_row[column]) for column in log_columns])
        assert np.all(np.isfinite(log_probability))
        assert np.allclose(np.exp(log_probability), probability, rtol=1e-12, atol=1e-12)
        assert probability.sum() == pytest.approx(1.0, abs=1e-12)
        assert probability.max() == pytest.approx(float(prediction["max_softmax"]), abs=1e-12)
        assert classes[int(np.argmax(log_probability))] == prediction["candidate"]
        assert "accepted" not in prediction
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["effective"]["inference_recipe"] == summary["inference_recipe"]
    assert record["effective"]["feature"]["inference_recipe"] == summary["inference_recipe"]
    assert record["effective"]["feature"]["view_image_sizes"] == [32, 48]
    assert record["effective"]["feature"]["tta_scales"] == [48]

    bare = tmp_path / "bare"
    _predict(online, bare, "--tta-scales", "48")
    assert not (bare / "probabilities.csv").exists()
    assert not (bare / "log_probabilities.csv").exists()
    assert not (bare / "logits.csv").exists()
    bare_summary = json.loads((bare / "summary.json").read_text())
    assert "probability_columns" not in bare_summary
    assert "log_probability_columns" not in bare_summary

    # A stale raw-logit product is never left beside the new prediction.
    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / "logits.csv").write_text("old\n")
    (stale / "probabilities.csv").write_text("old\n")
    (stale / "log_probabilities.csv").write_text("old\n")
    _predict(online, stale, "--tta-scales", "48", "--overwrite")
    assert not (stale / "logits.csv").exists()
    assert not (stale / "probabilities.csv").exists()
    assert not (stale / "log_probabilities.csv").exists()


def test_calibration_recipe_legacy_manual_and_preflight_preservation(online, tmp_path):
    common = online["common"]
    head = online["head"]
    fx = online["fx"]
    calibrated = tmp_path / "calibrated"
    result = RUNNER.invoke(
        app,
        [
            "downstream", "classify", "calibrate", *common,
            "--head", str(head),
            "--known-data", str(fx["test"]),
            "--score-method", "max-softmax",
            "--max-known-frr", "0.1",
            "--tta-scales", "48",
            "--out-dir", str(calibrated),
        ],
    )
    assert result.exit_code == 0, result.output
    artifact_path = calibrated / "calibration.json"
    artifact = json.loads(artifact_path.read_text())
    expected_recipe = {
        "kind": "classification",
        "base_size": 32,
        "sizes": [32, 48],
        "reduction": "mean-probability",
        "eval_transform": "center-crop",
    }
    assert artifact["inference_recipe"] == expected_recipe
    assert "inference_recipe" not in artifact["feature_identity"]

    out = tmp_path / "predict"
    _predict(online, out, "--calibration", str(artifact_path), "--tta-scales", "48", "--save-probabilities")
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["calibration"]["status"] == "applied"
    assert record["calibration"]["inference_recipe"] == expected_recipe

    # Rejected incompatible recipes never clear an existing protected output.
    sentinel = tmp_path / "sentinel"
    sentinel.mkdir()
    keep = sentinel / "keep.bin"
    keep.write_bytes(b"old output\x00")
    _predict(
        online, sentinel,
        "--calibration", str(artifact_path), "--tta-scales", "64", "--overwrite",
        status=2,
    )
    assert keep.read_bytes() == b"old output\x00"

    # A legacy artifact remains single-view only, never a wildcard for TTA.
    legacy = tmp_path / "legacy.json"
    legacy_payload = {k: v for k, v in artifact.items() if k != "inference_recipe"}
    legacy.write_text(json.dumps(legacy_payload))
    legacy_out = tmp_path / "legacy-out"
    _predict(online, legacy_out, "--calibration", str(legacy), status=0)
    _predict(
        online, sentinel,
        "--calibration", str(legacy), "--tta-scales", "48", "--overwrite",
        status=2,
    )
    assert keep.read_bytes() == b"old output\x00"

    manual = tmp_path / "manual"
    _predict(
        online, manual,
        "--tta-scales", "48", "--reject-max-softmax-threshold", "0.9",
    )
    manual_record = json.loads((manual / "run_provenance.json").read_text())
    assert manual_record["calibration"]["status"] == "not_provided"
    assert manual_record["thresholds"]["policy"] == "numeric"
    assert manual_record["thresholds"]["inference_recipe"] == expected_recipe


def test_probability_only_tta_does_not_require_nonzero_descriptors(
    online, tmp_path, monkeypatch
):
    from otuformer.downstream.classify import context
    from otuformer.downstream.classify.features import build_feature_table

    original = context._encode_classification_view
    active = {"mode": "cancelled"}

    def altered(values, selection, size):
        table, settings, identity = original(values, selection, size)
        if selection.role != "input":
            return table, settings, identity
        matrix = np.zeros_like(table.matrix, dtype=np.float64)
        if active["mode"] == "cancelled":
            matrix[:, 0] = 1.0 if int(size) == 32 else -1.0
        changed = build_feature_table(
            matrix, list(table.ids), table.path, identity=table.identity
        )
        return changed, settings, identity

    monkeypatch.setattr(context, "_encode_classification_view", altered)
    for mode in ("cancelled", "zero"):
        active["mode"] = mode
        out = tmp_path / f"{mode}-plain"
        _predict(
            online, out, "--tta-scales", "48", "--save-probabilities"
        )
        assert (out / "probabilities.csv").is_file()
        assert (out / "log_probabilities.csv").is_file()
        rows = _read_rows(out / "probabilities.csv")
        summary = json.loads((out / "summary.json").read_text())
        columns = [
            summary["probability_columns"][label]
            for label in summary["classes"]
        ]
        for row in rows:
            probability = np.asarray([float(row[column]) for column in columns])
            assert np.isfinite(probability).all()
            assert probability.sum() == pytest.approx(1.0, abs=1e-12)

        rejected = tmp_path / f"{mode}-max"
        _predict(
            online, rejected,
            "--tta-scales", "48",
            "--reject-max-softmax-threshold", "0.0",
        )
        assert (rejected / "predictions.csv").is_file()

        sentinel = tmp_path / f"{mode}-cosine"
        result = _predict(
            online, sentinel,
            "--tta-scales", "48",
            "--reject-gallery-cosine-threshold", "0.5",
            "--gallery-data", str(online["fx"]["train"]),
            status=2,
        )
        assert "nonzero" in result.output


def test_multiview_recovery_reuses_healthy_rows_and_invalidates_legacy_result(online, tmp_path, monkeypatch):
    from otuformer.downstream.classify import context

    calls = []
    original = context._encode_classification_view

    def counted(values, selection, size):
        calls.append((selection.role, int(size)))
        return original(values, selection, size)

    monkeypatch.setattr(context, "_encode_classification_view", counted)
    out = tmp_path / "resume"
    args = ["--tta-scales", "48", "--save-probabilities"]
    _predict(online, out, *args)
    assert calls
    files = ("predictions.csv", "probabilities.csv", "log_probabilities.csv", "summary.json")
    before = {name: (out / name).read_bytes() for name in files}
    calls.clear()
    _predict(online, out, *args, "--resume")
    assert calls == []
    assert {name: (out / name).read_bytes() for name in files} == before

    # Simulate a legacy softmax result unit without the normalized product
    # contract. It is invalidated and recomputed, while internal caches stay.
    units = out / ".batch-resume" / "units"
    prediction_record = None
    for path in units.glob("*.json"):
        record = json.loads(path.read_text())
        if record["stage"] == "prediction":
            prediction_record = (path, record)
            break
    assert prediction_record is not None
    path, record = prediction_record
    record["value"]["result"].pop("score_product_contract", None)
    record["value"]["result"].pop("log_probabilities", None)
    record["value"]["result"]["logits"] = [0.0]
    record.pop("content_sha256", None)
    record["content_sha256"] = hashlib.sha256(json_bytes(record)).hexdigest()
    path.write_text(json.dumps(record))
    calls.clear()
    _predict(online, out, *args, "--resume")
    assert calls == []
    assert {name: (out / name).read_bytes() for name in files} == before

    # A changed view recipe with the same request binding fails before output mutation.
    before_state = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    _predict(online, out, "--tta-scales", "64", "--save-probabilities", "--resume", status=2)
    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == before_state
