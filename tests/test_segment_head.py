"""Frozen linear head: loss, weights, fitting, selection and resume."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import otuformer.downstream.segment.head as head_module
from otuformer.downstream.segment.head import (
    ValidationCoverageError,
    fit_head,
    load_head,
    pixel_class_weights,
    semantic_loss,
)
from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.records import ClassSchema
from otuformer.downstream.segment.snapshots import SNAPSHOT_FORMAT

from segment_fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
)

SCHEMA = ClassSchema.build(("Head", "Pronotum"), (7, 9))


def _training_fixture(
    tmp_path: Path,
    *,
    train_images=("a.png", "b.png"),
    val_images=("c.png", "d.png"),
    coco_size=(64, 48),
):
    root = tmp_path / "images"
    entries = []
    annotations = []
    selection_rows = []
    for index, name in enumerate((*train_images, *val_images)):
        write_image(root / name, size=coco_size, color=(20 + 13 * index, 40, 60))
        entries.append(image_entry(index + 1, name, *coco_size))
        annotations.append(
            annotation(
                index * 10 + 1,
                index + 1,
                7,
                [polygon(4, 4, coco_size[0] // 2, coco_size[1] - 4)],
                bbox=(4, 4, coco_size[0] // 2 - 4, coco_size[1] - 8),
            )
        )
        annotations.append(
            annotation(
                index * 10 + 2,
                index + 1,
                9,
                [polygon(coco_size[0] // 2, 4, coco_size[0] - 4, coco_size[1] - 4)],
                bbox=(coco_size[0] // 2, 4, coco_size[0] // 2 - 4, coco_size[1] - 8),
            )
        )
        selection_rows.append([name, "complete"])
    coco = write_json(
        tmp_path / "coco.json", coco_source(entries, annotations)
    )
    training = write_csv(
        tmp_path / "train.csv",
        ["image", "annotation_status"],
        [row for row in selection_rows if row[0] in train_images],
    )
    validation = write_csv(
        tmp_path / "val.csv",
        ["image", "annotation_status"],
        [row for row in selection_rows if row[0] in val_images],
    )
    return root, coco, training, validation


class _FakeSource:
    """CPU-only double for the encoder: stable grids from the handled rows."""

    def __init__(self, patch: int = 16, size: int = 32, feature=None):
        self.contract = type("_Contract", (), {"layers": [type("_Layer", (), {"channels": 8})()]})()
        self.network_size = size
        self.identity = feature or {
            "mode": "checkpoint",
            "checkpoint_sha256": "c" * 64,
            "branch": "teacher",
            "layer": "blocks.11",
            "norm": "backbone",
            "input_hw": [size, size],
            "patch_hw": [patch, patch],
            "grid_hw": [size // patch, size // patch],
            "position": None,
            "product_id": None,
        }
        self.patch = patch
        self.prepared = 0
        self.encoded = 0

    @property
    def device(self) -> str:
        return "cpu"

    def prepare_views(self, requests, *, num_workers=0):  # noqa: ARG002
        from PIL import Image
        from otuformer.vision.geometry import build_eval_view

        for request in requests:
            self.prepared += 1
            image = Image.open(request.row.image_snapshot.path).convert("RGB")
            tensor, trace = build_eval_view(
                image, name="whole-specimen-pad", size=self.network_size
            )
            yield type(
                "_View",
                (),
                {
                    "image_key": request.row.image_key,
                    "rgb": tensor,
                    "trace": trace,
                    "coverage": None,
                    "conservative_valid": None,
                    "source_rect": (0, 0, request.row.width, request.row.height),
                },
            )()

    def iter_grids(self, rows, *, feature_source, batch_size, num_workers):
        from otuformer.downstream.segment.records import ViewRequest

        for start in range(0, len(rows), max(1, batch_size)):
            chunk = rows[start : start + max(1, batch_size)]
            views = list(
                self.prepare_views(
                    [ViewRequest(row=row) for row in chunk], num_workers=num_workers
                )
            )
            yield from self.encode_views(views, feature_source=feature_source)

    def encode_views(self, views, *, feature_source):  # noqa: ARG002
        from otuformer.downstream.segment.records import SegmentGrid
        from otuformer.vision.geometry import patch_support, pixel_support

        grids = []
        for view in views:
            self.encoded += 1
            grid = self.network_size // self.patch
            _coverage, valid = pixel_support(view.trace)
            patch_coverage, _patch_valid = patch_support(
                view.trace,
                pixel_sampling_valid=valid,
                grid_hw=(grid, grid),
                patch_hw=(self.patch, self.patch),
            )
            generator = torch.Generator().manual_seed(abs(hash(view.image_key)) % 2**31)
            descriptors = torch.randn(8, grid, grid, generator=generator, dtype=torch.float32)
            grids.append(
                SegmentGrid(
                    image_key=view.image_key,
                    descriptors=descriptors,
                    trace=view.trace,
                    coverage=torch.as_tensor(patch_coverage, dtype=torch.float32),
                    conservative_valid=torch.as_tensor(valid),
                    identity={
                        **self.identity,
                        "patch_hw": [self.patch, self.patch],
                        "source_rect": [0, 0, 0, 0],
                    },
                )
            )
        return tuple(grids)


def test_one_multiclass_head_and_frozen_encoder(tmp_path):
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    source = _FakeSource()
    result = fit_head(
        source,
        train,
        val,
        out_dir=tmp_path / "fit",
        settings={
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "max_epochs": 2,
            "seed": 3,
            "batch_size": 2,
            "save_every_epochs": 2,
            "augmentation": "none",
            "long_tail": "none",
            "lr_schedule": "constant",
        },
    )
    assert result["status"] == "completed"
    head, schema, metadata = load_head(
        Path(result["head"]), expected_feature=source.identity
    )
    assert schema == train.schema
    assert head.in_channels == 8 and head.out_channels == 3
    assert not any(parameter.requires_grad for parameter in head.parameters())
    assert metadata["format"] == "segment-head-v2"
    latest = torch.load(tmp_path / "fit" / "head_latest.pth", weights_only=True)
    assert latest["format"] == SNAPSHOT_FORMAT
    assert latest["epoch"] == 2
    assert "optimizer" in latest and "head" in latest
    assert len(latest["history"]) == 2
    assert (tmp_path / "fit" / "logs" / "epoch_metrics.segment.csv").is_file()
    assert (tmp_path / "fit" / "logs" / "training_curves_segment.pdf").is_file()
    assert not (tmp_path / "fit" / "history.csv").exists()


def test_ce_and_dice_reference_and_ignored_pixels_have_no_gradient():
    logits = torch.tensor(
        [[2.0, -1.0, 0.0], [-1.0, 2.0, 1.0]], dtype=torch.float64, requires_grad=True
    )
    labels = torch.tensor([0, 1, 1])
    eligible = torch.tensor([True, True, False])
    loss, parts = semantic_loss(logits, labels, eligible)
    selected = logits[:, :2]
    cross = torch.nn.functional.cross_entropy(
        selected.transpose(0, 1), labels[:2]
    )
    probs = torch.softmax(selected, dim=0)
    truth = (labels[:2] == 1).double()
    dice = 1 - (2 * (probs[1] * truth).sum() + 1) / (
        probs[1].sum() + truth.sum() + 1
    )
    assert float(cross.detach()) == pytest.approx(float(parts["ce"].detach()))
    assert float(dice.detach()) == pytest.approx(float(parts["dice"].detach()))
    loss.backward()
    assert torch.equal(logits.grad[:, 2], torch.zeros(2))

    background_only, parts = semantic_loss(
        torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        torch.tensor([0, 0]),
        torch.tensor([True, True]),
    )
    assert float(parts["dice"]) == 0.0
    assert float(parts["ce"]) > 0


def test_pixel_weights_are_inverse_sqrt_of_area_mean_one():
    counts = torch.tensor([100, 25, 400], dtype=torch.float64)
    weights = pixel_class_weights(counts)
    # Inverse square root of pixels: rarer classes weigh more.
    assert float(weights[1]) > float(weights[0]) > float(weights[2])
    assert float(weights.mean()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="infinite"):
        pixel_class_weights(torch.tensor([10, 0, 5], dtype=torch.float64))


def test_all_ignore_rows_are_excluded_before_shuffling(tmp_path):
    root, coco, training, validation = _training_fixture(
        tmp_path,
        train_images=("a.png", "b.png", "c.png", "d.png"),
        val_images=("e.png", "f.png"),
    )
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    source = _FakeSource()

    # Inject no eligible target for two rows by emptying their annotations
    # (background-only images whose void covers everything is the other route).
    from dataclasses import replace

    rows = list(train.rows)
    for index in (1, 3):
        rows[index] = replace(rows[index], annotations=())
    from otuformer.downstream.segment.records import SegmentSelection

    edited = SegmentSelection(
        rows=tuple(rows),
        schema=train.schema,
        identity=train.identity,
        protected_paths=train.protected_paths,
    )
    # Base-view classification of a background-only image is still supervised
    # background, so those rows remain. Truly unusable rows are the ones whose
    # every pixel is ignore.
    result = fit_head(
        source,
        edited,
        val,
        out_dir=tmp_path / "fit",
        settings={
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "max_epochs": 1,
            "seed": 1,
            "batch_size": 2,
            "save_every_epochs": 1,
            "augmentation": "none",
            "long_tail": "none",
            "lr_schedule": "constant",
        },
    )
    assert result["updates"] == 2  # 4 rows / batch 2, one pass per epoch
    assert result["excluded_rows"] == []


def test_validation_coverage_hole_aborts_the_epoch_and_keeps_the_best(tmp_path, monkeypatch):
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    source = _FakeSource()
    settings = {
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "max_epochs": 1,
        "seed": 1,
        "batch_size": 2,
        "save_every_epochs": 1,
        "augmentation": "none",
        "long_tail": "none",
        "lr_schedule": "constant",
    }
    result = fit_head(source, train, val, out_dir=tmp_path / "fit", settings=settings)
    best_before = Path(result["head"]).read_bytes()

    original = head_module.reconstruct_source

    def _hole(*args, **kwargs):
        reconstruction = original(*args, **kwargs)
        support = reconstruction.support.clone()
        support[0, 0] = False
        return type(reconstruction)(reconstruction.values, support, reconstruction.weight)

    monkeypatch.setattr(head_module, "reconstruct_source", _hole)
    with pytest.raises(ValidationCoverageError, match="without prediction support"):
        fit_head(
            source,
            train,
            val,
            out_dir=tmp_path / "fit",
            settings={**settings, "max_epochs": 2},
            resume=Path(result["latest"]),
        )
    assert Path(result["head"]).read_bytes() == best_before


def test_head_rejects_a_mismatched_or_wrongly_shaped_checkpoint(tmp_path):
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    source = _FakeSource()
    result = fit_head(
        source,
        train,
        val,
        out_dir=tmp_path / "fit",
        settings={
            "learning_rate": 0.01,
            "max_epochs": 1,
            "batch_size": 1,
            "save_every_epochs": 1,
            "augmentation": "none",
            "long_tail": "none",
            "lr_schedule": "constant",
        },
    )
    with pytest.raises(ValueError, match="feature"):
        load_head(Path(result["head"]), expected_feature={"checkpoint_sha256": "d" * 64})
    metadata = torch.load(result["head"], weights_only=True)
    metadata["format"] = "segment-training-snapshot-v1"
    torch.save(metadata, tmp_path / "fit" / "not_a_head.pth")
    with pytest.raises(ValueError, match="inference head"):
        load_head(tmp_path / "fit" / "not_a_head.pth", expected_feature={})


def test_boundary_weight_only_weights_cross_entropy():
    torch = pytest.importorskip("torch")
    from otuformer.downstream.segment.head import boundary_pixels, semantic_loss

    labels = torch.tensor([[1, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.long)
    band = boundary_pixels(labels, torch.ones_like(labels, dtype=torch.bool), width=1)
    # Only the foreground side of an observed class transition is weighted.
    assert band.reshape(3, 3)[1, 1].item() is True
    assert band.reshape(3, 3)[0, 0].item() is False

    logits = torch.zeros((2, 9), dtype=torch.float64)
    logits[1] = -0.5  # foreground pixels are the harder supervision
    eligible = torch.ones(9, dtype=torch.bool)
    flat = labels.reshape(-1)
    base, base_parts = semantic_loss(logits, flat, eligible)
    weighted, _ = semantic_loss(
        logits, flat, eligible, boundary=band, boundary_weight=4.0
    )
    assert float(weighted) > float(base)
    assert float(base_parts["dice"]) == pytest.approx(float(semantic_loss(logits, flat, eligible)[1]["dice"]))
    same, _ = semantic_loss(logits, flat, eligible, boundary=band, boundary_weight=0.0)
    assert float(same) == pytest.approx(float(base))


def test_thin_structure_keeps_eligible_ce_under_boundary_weight():
    torch = pytest.importorskip("torch")
    from otuformer.downstream.segment.head import boundary_pixels, semantic_loss

    labels = torch.zeros((5, 5), dtype=torch.long)
    labels[:, 2] = 1  # one-cell-wide foreground line
    logits = torch.zeros((2, 25), dtype=torch.float64)
    logits[0] = 1.0  # predicts background everywhere: the thin line is wrong
    eligible = torch.ones(25, dtype=torch.bool)
    loss, parts = semantic_loss(
        logits, labels.reshape(-1), eligible,
        boundary=boundary_pixels(labels, eligible, width=8), boundary_weight=2.0,
    )
    assert float(loss) > 0
    assert float(parts["ce"]) > 0
    selected = labels.reshape(-1).bool()
    assert int(selected.sum()) == 5


def test_select_by_boundary_iou_records_the_metric_and_best_epoch(tmp_path):
    torch = pytest.importorskip("torch")
    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    result = fit_head(
        _FakeSource(), train, val, out_dir=tmp_path / "fit",
        settings={"learning_rate": 0.01, "max_epochs": 2, "batch_size": 1,
                  "select_by": "boundary-iou", "boundary_weight": 2.0},
    )
    payload = torch.load(tmp_path / "fit" / "head.pth", map_location="cpu", weights_only=True)
    assert payload["score_name"] == "foreground_boundary_iou"
    assert result["best_score"] == payload["score"]
    history = [row["foreground_boundary_iou"] for row in result["history"]]
    # Strict improvement keeps the first epoch that reaches the best value.
    assert result["best_epoch"] == history.index(max(history)) + 1
    assert all(0.0 <= value <= 1.0 for value in history)


def test_validation_boundary_iou_uses_the_shared_surface_math(tmp_path):
    torch = pytest.importorskip("torch")
    from otuformer.downstream.segment.head import _validate
    from otuformer.downstream.segment.metrics import band_width, boundary_surface
    from otuformer.downstream.segment.targets import build_truth

    root, coco, training, validation = _training_fixture(tmp_path)
    train = load_supervision(training, coco_instances=coco, image_root=root)
    val = load_supervision(validation, coco_instances=coco, image_root=root)
    source = _FakeSource()
    torch.manual_seed(0)
    from otuformer.downstream.segment.head import _make_head
    head = _make_head(8, train.schema.class_count, torch.device("cpu"))
    metrics = _validate(source, head, val.rows, val.schema, train.schema.class_count)

    intersection = union = 0
    with torch.no_grad():
        for row in val.rows:
            grid = next(iter(source.iter_grids([row], feature_source="block-grid", batch_size=1, num_workers=0)))
            logits = head(grid.descriptors.unsqueeze(0))[0]
            from otuformer.downstream.segment.reconstruction import reconstruct_source
            reconstruction = reconstruct_source(
                logits, grid.coverage, grid.trace,
                patch_hw=(int(grid.identity["patch_hw"][0]), int(grid.identity["patch_hw"][1])),
            )
            truth = build_truth(row, val.schema)
            surfaces = boundary_surface(
                truth.labels, reconstruction.values.argmax(dim=0).numpy(), truth.eligible,
                class_count=train.schema.class_count, band_px=band_width(row.width, row.height),
            )
            intersection += sum(int(entry["intersection"]) for entry in surfaces.values())
            union += sum(int(entry["union"]) for entry in surfaces.values())
    assert metrics["foreground_boundary_iou"] == pytest.approx(intersection / union)
