"""Shared helpers extracted from `segment_prediction` tests."""

from __future__ import annotations

from __future__ import annotations
import numpy as np
import pytest
import torch
from PIL import Image
from otuformer.downstream.segment.prediction import (
    WINDOW_LIMIT,
    _accumulate,
    plan_windows,
    predict_semantic,
)
from otuformer.downstream.segment.records import SegmentGrid, SegmentRow
from otuformer.downstream.segment.regions import extract_regions
from otuformer.vision.geometry import (
    GeometryOp,
    apply_geometry,
    evaluation_view_ops,
    normalize_tensor,
    patch_support,
    pixel_support,
)


class _WindowSource:
    """Fake online source whose logits are constant per window."""

    def __init__(self, *, size: int = 16, patch: int = 8):
        self.network_size = size
        self.patch = patch
        self.identity = {"patch_hw": [patch, patch]}
        self.online = True
        self.last_rects: list[tuple[int, int, int, int]] = []

    def prepare_views(self, requests, *, num_workers=0):  # noqa: ARG002
        for request in requests:
            row = request.row
            rect = request.source_rect or (0, 0, row.width, row.height)
            self.last_rects.append(rect)
            image = Image.open(row.image_snapshot.path).convert("RGB")
            ops = []
            cropped = image
            if rect != (0, 0, row.width, row.height):
                ops.append(
                    GeometryOp(
                        "crop",
                        {
                            "left": rect[0],
                            "top": rect[1],
                            "width": rect[2] - rect[0],
                            "height": rect[3] - rect[1],
                        },
                    )
                )
                cropped = image.crop(rect)
            ops.extend(
                evaluation_view_ops(
                    cropped, name="whole-specimen-pad", size=self.network_size
                )
            )
            viewed, trace = apply_geometry(image, ops, track=True)
            tensor = normalize_tensor(viewed)
            yield type(
                "_View",
                (),
                {
                    "image_key": row.image_key,
                    "rgb": tensor,
                    "trace": trace,
                    "coverage": None,
                    "conservative_valid": None,
                    "source_rect": rect,
                },
            )()

    def encode_views(self, views, *, feature_source):  # noqa: ARG002
        grids = []
        for view in views:
            grid = self.network_size // self.patch
            _coverage, valid = pixel_support(view.trace)
            patch_coverage, _patch_valid = patch_support(
                view.trace,
                pixel_sampling_valid=valid,
                grid_hw=(grid, grid),
                patch_hw=(self.patch, self.patch),
            )
            left = view.source_rect[0] == 0
            vector = torch.tensor([1.0, 0.0]) if left else torch.tensor([0.0, 1.0])
            descriptors = vector[:, None, None].repeat(1, grid, grid)
            grids.append(
                SegmentGrid(
                    image_key=view.image_key,
                    descriptors=descriptors,
                    trace=view.trace,
                    coverage=torch.as_tensor(patch_coverage, dtype=torch.float32),
                    conservative_valid=torch.as_tensor(valid),
                    identity={
                        **self.identity,
                        "source_rect": list(view.source_rect),
                    },
                )
            )
        return tuple(grids)



def _head():
    from otuformer.downstream.segment.model import SegmentSpatialModel
    from otuformer.vision.spatial_fusion import SpatialFusion, resolve_spatial_fusion

    recipe = resolve_spatial_fusion(
        ("blocks.11",), (2,), kind="single-stage", aggregation=None
    )
    head = torch.nn.Conv2d(2, 2, 1)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[[[0.0]], [[3.0]]], [[[3.0]], [[0.0]]]]))
        head.bias.zero_()
    model = SegmentSpatialModel(
        SpatialFusion(recipe), head, arch="linear", upsample=1
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model



def _row(tmp_path, size=(8, 4)) -> SegmentRow:
    from otuformer.data.provenance import snapshot_bytes

    path = tmp_path / "images" / "a.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (30, 60, 90)).save(path)
    _data, snapshot = snapshot_bytes(path)
    return SegmentRow(
        image_key="a.png",
        width=size[0],
        height=size[1],
        image_sha256=snapshot.sha256,
        image_snapshot=snapshot,
        metadata={},
        annotations=(),
    )

