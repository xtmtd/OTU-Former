"""Shared helpers extracted from `segment_head` tests."""

from __future__ import annotations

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
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
)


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
        from otuformer.constants import IMAGENET_MEAN, IMAGENET_STD

        self.contract = type("_Contract", (), {"layers": [type("_Layer", (), {"channels": 8})()]})()
        self.network_size = size
        self.identity = feature or {
            "mode": "checkpoint",
            "product_id": None,
            "checkpoint_sha256": "c" * 64,
            "branch": "teacher",
            "model_name": "vit_tiny_patch16_224",
            "source_preset": "last",
            "layers": ["blocks.11"],
            "source_widths": [8],
            "norm": "backbone",
            "norm_module": {"path": "norm", "qualname": "torch.nn.LayerNorm"},
            "epsilon": 1e-12,
            "l2": False,
            "norm_order": "per-layer",
            "l2_order": "per-layer",
            "input_hw": [size, size],
            "patch_hw": [patch, patch],
            "grid_hw": [size // patch, size // patch],
            "position": None,
            "normalization": {
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
                "space": "rgb01",
            },
            "prefix_tokens": 1,
            "register_tokens": 0,
            "added_register_tokens": 0,
            "eval_transform": "whole-specimen-pad",
        }
        self.layers = tuple(self.identity.get("layers", ("blocks.11",)))
        self.source_preset = self.identity.get("source_preset")
        self.source_widths = tuple(self.identity.get("source_widths", (8,)))
        self.layer = self.layers[0]
        self.patch = patch
        self.prepared = 0
        self.encoded = 0

    @property
    def online(self) -> bool:
        return True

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

