"""Shared helpers extracted from `segment_features` tests."""

from __future__ import annotations

from __future__ import annotations
import copy
import json
import shutil
from pathlib import Path
import numpy as np
import pytest
import torch
from otuformer.downstream.segment.features import (
    SegmentFeatureError,
    prepare_source,
)
from otuformer.downstream.segment.records import SegmentRow, ViewRequest
from otuformer.vision.model import OTUFormerEncoder
from otuformer.vision.features import capture_attention_keys


def _state(seed: int, size: int = 32) -> dict:
    torch.manual_seed(seed)
    model = OTUFormerEncoder(
        model_name=MODEL, out_dim=8, img_size=size, pretrained=False
    )
    return model.state_dict()



def _checkpoint(path: Path, payload: dict, size: int = 32) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**payload, "config": _config(size)}, path)
    return path



def _row(tmp_path: Path, name: str = "a.png", size=(64, 48), seed: int = 5) -> SegmentRow:
    from PIL import Image

    path = tmp_path / "images" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    values = (torch.rand(3, size[1], size[0]) * 255).to(torch.uint8)
    Image.fromarray(values.permute(1, 2, 0).numpy(), mode="RGB").save(path)
    from otuformer.data.provenance import snapshot_bytes

    data, snapshot = snapshot_bytes(path)
    return SegmentRow(
        image_key=Path(name).as_posix(),
        width=size[0],
        height=size[1],
        image_sha256=snapshot.sha256,
        image_snapshot=snapshot,
        metadata={},
        annotations=(),
    )


MODEL = "vit_tiny_patch16_224"



def _config(size: int = 32) -> dict:
    return {"model_name": MODEL, "out_dim": 8, "image_size": size}

