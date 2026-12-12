"""Shared spatial evaluation helpers (distinct from the extraction request values)."""

from __future__ import annotations

import torch
from PIL import Image

from pathlib import Path

from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request


def base_values(tmp_path: Path, **overrides) -> dict:
    values = {
        "output_kind": "spatial",
        "checkpoint": None,
        "onnx_path": None,
        "input_images_dir": None,
        "out_dir": str(tmp_path / "product"),
        "model_name": "vit_tiny_patch16_224",
        "extract_size": "auto",
        "eval_transform": "center-crop",
        "use_student": False,
        "feature_layers": None,
        "feature_norm": "backbone",
        "feature_l2_normalize": False,
        "spatial_layout": "per-image",
        "spatial_eval": True,
        "spatial_eval_sample_size": 100,
        "spatial_input": None,
        "label_csv": None,
        "coco_instances": None,
        "coco_keypoints": None,
        "coco_panoptic": None,
        "panoptic_masks_dir": None,
        "dump_model_structure": False,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "seed": 42,
        "overwrite": False,
    }
    values.update(overrides)
    return values


def run_extraction(tmp_path, **overrides):
    images = write_images(tmp_path / "images")
    checkpoint = write_checkpoint(tmp_path / "model.pt")
    values = base_values(
        tmp_path, checkpoint=str(checkpoint), input_images_dir=str(images), **overrides
    )
    request = prepare_spatial_request(
        values, explicit_options=frozenset({"checkpoint", "input_images_dir"})
    )
    try:
        return extract_spatial(request)
    finally:
        request.close()


def write_images(root: Path, keys=("a.png", "b.png")) -> Path:
    for key in keys:
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (20 + len(key), 60, 90)).save(path)
    return root


def write_checkpoint(path: Path, image_size: int = 64) -> Path:
    from otuformer.vision.model import OTUFormerEncoder

    torch.manual_seed(0)
    model = OTUFormerEncoder(out_dim=8, pretrained=False, img_size=image_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "model_name": "vit_tiny_patch16_224",
                "out_dim": 8,
                "image_size": image_size,
                "register_tokens": 0,
            },
        },
        path,
    )
    return path
