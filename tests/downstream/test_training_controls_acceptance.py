"""Acceptance: adapted encoder pair, legacy flow and import direction."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from otuformer.downstream.classify.context import HEAD_FILE
from otuformer.downstream.classify.operations import execute, prepare

from .test_classify_online_resume import _head, _snapshot
from .test_classify_training_controls import (
    ENCODER_FILE,
    _checkpoint,
    _dataset,
    _train,
    _values,
)


def _digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_leaf(tmp_path, operation, values, explicit=frozenset(), name=None):
    out_dir = Path(values["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare(operation, values, explicit=explicit)
    return execute(
        operation, f"downstream classify {operation}", values, out_dir, prepared
    )


def test_training_controls_adapted_encoder_round_trip(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    settings = dict(
        max_epochs=2,
        trainable_blocks=1,
        lr_schedule="warmup-cosine",
        warmup_epochs=0.5,
    )
    explicit = frozenset({"max_epochs", "trainable_blocks", "lr_schedule", "warmup_epochs"})

    # Uninterrupted CPU reference.
    _train(tmp_path, _values(tmp_path, ckpt, train_csv, val_csv, images, name="ref", **settings), explicit)
    reference = _snapshot(tmp_path / "ref")

    # Interrupted at an epoch boundary, then resumed.
    first = _values(tmp_path, ckpt, train_csv, val_csv, images, name="cand", **settings)
    first["max_epochs"] = 1
    _train(tmp_path, first, explicit)
    resumed = _values(tmp_path, ckpt, train_csv, val_csv, images, name="cand", **settings)
    resumed["resume"] = str(tmp_path / "cand" / "head_latest.pth")
    _train(tmp_path, resumed, explicit)
    candidate = _snapshot(tmp_path / "cand")

    assert candidate["fit"]["selected_epoch"] == reference["fit"]["selected_epoch"]
    assert candidate["fit"]["completed_steps"] == reference["fit"]["completed_steps"]
    assert candidate["training_snapshot_version"] == 2
    assert candidate["fit"]["numeric_mode"] == "online-float32"
    encoder_path = tmp_path / "cand" / ENCODER_FILE
    head_path = tmp_path / "cand" / HEAD_FILE
    head = torch.load(head_path, map_location="cpu", weights_only=True)
    assert head["format_version"] == 2
    assert head["encoder_binding"]["sha256"] == _digest(encoder_path)
    assert head["encoder_binding"]["selected_epoch"] == head["validation"]["selected_epoch"]
    assert head["linear"]["weight"].dtype == torch.float64

    payload = torch.load(encoder_path, map_location="cpu", weights_only=False)
    from otuformer.utils.checkpoint import require_final_cls_capability

    require_final_cls_capability(payload, "classify")
    require_final_cls_capability(payload, "extract-final-cls")
    with pytest.raises(ValueError, match="capability"):
        require_final_cls_capability(payload, "segment")

    # Predict, calibrate, retrieve, knn from the published pair.
    base = dict(
        score_method="max-softmax",
        checkpoint=encoder_path,
        input_images_dir=images,
        feature_branch="teacher",
        eval_transform="center-crop",
        head=head_path,
        group_column=None,
        batch_size=4,
        num_workers=0,
        device="cpu",
        seed=42,
        feature_id=None,
        embeddings=None,
    )
    prediction = _run_leaf(
        tmp_path,
        "predict",
        {
            **base,
            "input_data": val_csv,
            "out_dir": str(tmp_path / "predict"),
            "overwrite": False,
            "save_probabilities": True,
        },
    )
    assert (tmp_path / "predict" / "predictions.csv").is_file()
    calibration_out = tmp_path / "calibrate"
    _run_leaf(
        tmp_path,
        "calibrate",
        {
            **base,
            "known_data": val_csv,
            "out_dir": str(calibration_out),
            "overwrite": False,
            "max_known_frr": 0.1,
            "calibration_cap": None,
        },
    )
    calibration = next(calibration_out.glob("calibration*.json"), None)
    assert calibration is not None
    cal_payload = json.loads(calibration.read_text())
    assert cal_payload["feature_identity"]["source_kind"] == "final-cls-encoder"
    _run_leaf(
        tmp_path,
        "predict",
        {
            **base,
            "input_data": train_csv,
            "calibration": calibration,
            "out_dir": str(tmp_path / "predict_cal"),
            "overwrite": False,
        },
    )
    for operation in ("retrieve", "knn"):
        _run_leaf(
            tmp_path,
            operation,
            {
                **base,
                "gallery_data": train_csv,
                "query_data": val_csv,
                "out_dir": str(tmp_path / operation),
                "overwrite": False,
                "top_k": 2,
                "k": 2,
            },
        )

    # Raw final-CLS extract must reproduce the head's logits for the same rows.
    from otuformer.embedding.extractor import extract_embeddings

    frame = extract_embeddings(
        encoder_path, images, model_name="vit_tiny_patch16_224", device="cpu"
    )
    frame = frame.set_index("id")
    dims = [column for column in frame.columns if str(column).startswith("dim_")]
    import numpy as np

    from otuformer.downstream.classify.features import prepare_encoder

    prepared = prepare_encoder(
        encoder_path,
        branch="teacher",
        eval_transform="center-crop",
        model_name="vit_tiny_patch16_224",
        image_size=None,
    )
    from otuformer.downstream.classify.data import validate_selection
    from otuformer.downstream.classify.features import extract_final_cls

    selection = validate_selection(val_csv, role="input", image_root=images)
    batch = extract_final_cls(
        encoder_path,
        selection,
        branch="teacher",
        device="cpu",
        batch_size=4,
        prepared=prepared,
    )
    weight = head["linear"]["weight"].double().numpy()
    bias = head["linear"]["bias"].double().numpy()
    logits = batch.table.matrix @ weight.T + bias
    imported = frame.loc[list(selection.ids), dims].to_numpy(dtype=float)
    assert abs(imported - batch.table.matrix).max() < 1e-5
    from otuformer.downstream.classify.head import load_head

    loaded = load_head(
        head_path, feature_identity=prepared.identity, encoder_binding=prepared.binding
    )
    np.testing.assert_allclose(
        loaded.logits(batch.table.matrix), logits, rtol=0, atol=1e-9
    )

    # Saved outputs score through the unchanged evaluate leaf.
    truth = tmp_path / "truth.csv"
    frame = pd.read_csv(val_csv)
    frame.rename(columns={"image": "id"}).to_csv(truth, index=False)
    _run_leaf(
        tmp_path,
        "evaluate",
        {
            "predictions": tmp_path / "predict" / "predictions.csv",
            "truth_data": truth,
            "out_dir": str(tmp_path / "evaluate"),
            "overwrite": False,
            "batch_size": 4,
            "num_workers": 0,
            "device": "cpu",
            "seed": 42,
            "checkpoint": None,
            "embeddings": None,
        },
    )
    assert (tmp_path / "evaluate" / "summary.json").is_file()
    assert (tmp_path / "evaluate" / "metrics.csv").is_file() or (
        tmp_path / "evaluate" / "per_class_metrics.csv"
    ).is_file()


def test_legacy_training_controls_acceptance(tmp_path):
    ckpt = _checkpoint(tmp_path)
    train_csv, val_csv, images = _dataset(tmp_path)
    _train(
        tmp_path,
        _values(tmp_path, ckpt, train_csv, val_csv, images, name="legacy"),
        frozenset(),
    )
    head = torch.load(
        tmp_path / "legacy" / HEAD_FILE, map_location="cpu", weights_only=True
    )
    assert head["format_version"] == 1
    assert "encoder_binding" not in head
    assert head["feature_identity"].get("source_kind") is None

    # An old calibration artifact stays usable with the legacy head.
    base = dict(
        score_method="max-softmax",
        checkpoint=ckpt,
        input_images_dir=images,
        feature_branch="teacher",
        eval_transform="center-crop",
        head=tmp_path / "legacy" / HEAD_FILE,
        group_column=None,
        batch_size=4,
        num_workers=0,
        device="cpu",
        seed=42,
        feature_id=None,
        embeddings=None,
    )
    calibration_out = tmp_path / "legacy_cal"
    _run_leaf(
        tmp_path,
        "calibrate",
        {
            **base,
            "known_data": val_csv,
            "out_dir": str(calibration_out),
            "overwrite": False,
            "max_known_frr": 0.1,
            "calibration_cap": None,
        },
    )
    calibration = next(calibration_out.glob("calibration*.json"), None)
    assert calibration is not None
    _run_leaf(
        tmp_path,
        "predict",
        {
            **base,
            "input_data": val_csv,
            "calibration": calibration,
            "out_dir": str(tmp_path / "legacy_predict"),
            "overwrite": False,
        },
    )

    # An old (v1) snapshot still resumes and keeps writing v1.
    snapshot = _snapshot(tmp_path / "legacy")
    v1 = copy.deepcopy(snapshot)
    v1["training_snapshot_version"] = 1
    for key in ("lr_schedule_state", "numeric_mode", "augmentation_state"):
        v1["fit"].pop(key)
    v1["settings"] = {
        key: value
        for key, value in snapshot["settings"].items()
        if key
        not in ("lr_schedule", "warmup_epochs", "trainable_blocks", "backbone_learning_rate")
    }
    path = tmp_path / "legacy" / "head_latest.pth"
    torch.save(v1, path)
    resumed = _values(
        tmp_path, ckpt, train_csv, val_csv, images, name="legacy_branch", max_epochs=2
    )
    resumed["resume"] = str(path)
    _train(tmp_path, resumed, frozenset({"max_epochs"}))
    latest = _snapshot(tmp_path / "legacy_branch")
    assert latest["training_snapshot_version"] == 1
    assert "lr_schedule_state" not in latest["fit"]


def test_training_controls_import_direction():
    """Bounded dependency check for the modules this topic changed."""
    root = Path(__file__).resolve().parents[2] / "src" / "otuformer"
    changed = [
        root / "training" / "lr_ledger.py",
        root / "training" / "pretrain_recipe.py",
        root / "training" / "finetune_support.py",
        root / "training" / "finetune_loop.py",
        root / "utils" / "checkpoint.py",
        root / "utils" / "position.py",
        root / "vision" / "checkpoint.py",
        root / "downstream" / "classify" / "features.py",
        root / "downstream" / "classify" / "head.py",
        root / "downstream" / "classify" / "snapshots.py",
        root / "downstream" / "classify" / "commands.py",
        root / "embedding" / "extractor.py",
    ]
    for path in changed:
        tree = ast.parse(path.read_text())
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
        relative = path.relative_to(root)
        if relative.parts[0] in ("utils", "training"):
            for name in imported:
                parts = name.split(".")
                assert "downstream" not in parts or relative.parts[0] == "downstream", (
                    relative,
                    name,
                )
        if relative.as_posix() == "training/lr_ledger.py":
            for name in imported:
                parts = name.split(".")
                assert "downstream" not in parts and "cli" not in parts, (name,)
                assert not relative.parts[0] == "cli"

    # The CLI must stay importable after the core modules load on their own.
    script = (
        "import sys;"
        "import otuformer.training.lr_ledger;"
        "import otuformer.utils.checkpoint;"
        "import otuformer.utils.position;"
        "import otuformer.vision.checkpoint;"
        "assert not any(name == 'otuformer.cli' or name.startswith('otuformer.cli.')"
        " for name in sys.modules), sorted(sys.modules)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=root.parents[1]
    )
    assert completed.returncode == 0, completed.stderr
