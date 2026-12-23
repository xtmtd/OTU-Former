"""Tiny real fixtures and CLI invocation helpers for Task 10 integration tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from PIL import Image

from click.testing import CliRunner
from typer.main import get_command

from otuformer.cli.main import app
from tests.downstream.segment.support.segment_features import _checkpoint, _state


def dataset(root: Path, *, size: int = 64):
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    checkpoint = _checkpoint(root / "ssl.pth", {"teacher": _state(3, size=size)}, size=size)
    specs = [
        ("a.png", 7, [10.0, 10.0, 20.0, 20.0], 1),
        ("b.png", 7, [8.0, 8.0, 18.0, 18.0], 2),
        ("c.png", 7, [12.0, 10.0, 16.0, 16.0], 3),
        ("d.png", None, None, 4),
        ("e.png", None, None, 5),
    ]
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 7, "name": "Head"}],
    }
    for index, (name, category_id, bbox, seed) in enumerate(specs, start=1):
        torch.manual_seed(seed)
        values = (torch.rand(3, 48, size) * 255).to(torch.uint8).permute(1, 2, 0).numpy()
        Image.fromarray(values).save(images / name)
        coco["images"].append({
            "id": index, "file_name": name, "width": size, "height": 48,
        })
        if category_id is not None:
            coco["annotations"].append({
                "id": index, "image_id": index, "category_id": category_id,
                "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0,
            })
    (root / "instances.json").write_text(json.dumps(coco), encoding="utf-8")

    def write_csv(name: str, rows: list[tuple[str, bool]]) -> Path:
        path = root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "annotation_status", "confirmed_empty"])
            for image, empty in rows:
                writer.writerow([image, "complete", "true" if empty else "false"])
        return path

    train_csv = write_csv("train.csv", [("a.png", False), ("b.png", False), ("d.png", True)])
    val_csv = write_csv("val.csv", [("c.png", False), ("e.png", True)])
    return {
        "root": root, "images": images, "checkpoint": checkpoint,
        "coco": root / "instances.json", "train_csv": train_csv, "val_csv": val_csv,
    }


def train_args(data: dict, out_dir: Path, *, extra: list[str] | None = None,
               checkpoint: bool = True, feature_layers: str = "blocks.0",
               num_queries: int = 8, save_every: int = 1) -> list[str]:
    args = [
        "downstream", "detect", "train",
        "--input-images-dir", str(data["images"]),
        "--train-data", str(data["train_csv"]),
        "--val-data", str(data["val_csv"]),
        "--coco-instances", str(data["coco"]),
        "--feature-layers", feature_layers,
        "--one-to-one-queries", str(num_queries), "--batch-size", "3",
        "--device", "cpu", "--cpus", "1", "--save-every-epochs", str(save_every),
        "--out-dir", str(out_dir),
    ]
    if checkpoint:
        args += ["--checkpoint", str(data["checkpoint"]), "--extract-size", "64"]
    if extra:
        args += list(extra)
    return args


def predict_args(data: dict, head: Path, out_dir: Path, *, extra: list[str] | None = None,
                 checkpoint: bool = True, feature_layers: str = "blocks.0") -> list[str]:
    args = [
        "downstream", "detect", "predict", "--head", str(head),
        "--input-images-dir", str(data["images"]),
        "--input-data", str(data["val_csv"]),
        "--feature-layers", feature_layers,
        "--device", "cpu", "--cpus", "1", "--out-dir", str(out_dir),
    ]
    if checkpoint:
        args += ["--checkpoint", str(data["checkpoint"])]
    if extra:
        args += list(extra)
    return args


def evaluate_args(data: dict, product: Path, out_dir: Path, *, extra: list[str] | None = None) -> list[str]:
    args = [
        "downstream", "detect", "evaluate", "--predictions", str(product),
        "--truth-data", str(data["val_csv"]),
        "--coco-instances", str(data["coco"]),
        "--cpus", "1", "--out-dir", str(out_dir),
    ]
    if extra:
        args += list(extra)
    return args


def invoke(args: list[str]):
    return CliRunner().invoke(get_command(app), args)


def write_spatial_cache(data: dict, out_dir: Path, *, feature_layers: str = "blocks.0") -> Path:
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request

    values = {
        "output_kind": "spatial", "checkpoint": str(data["checkpoint"]),
        "onnx_path": None, "input_images_dir": str(data["images"]),
        "out_dir": str(out_dir), "model_name": "vit_tiny_patch16_224",
        "extract_size": "auto", "eval_transform": "whole-specimen-pad",
        "use_student": False, "feature_layers": feature_layers,
        "feature_norm": "backbone", "feature_l2_normalize": False,
        "spatial_layout": "per-image", "spatial_eval": False,
        "spatial_eval_sample_size": 100, "spatial_input": None,
        "label_csv": None, "coco_instances": None, "coco_keypoints": None,
        "coco_panoptic": None, "panoptic_masks_dir": None,
        "dump_model_structure": False, "batch_size": 2, "num_workers": 0,
        "device": "cpu", "seed": 42, "overwrite": False,
    }
    request = prepare_spatial_request(
        values, explicit_options=frozenset({"feature_layers"})
    )
    try:
        result = extract_spatial(request)
    finally:
        request.close()
    assert result["status"] == "completed"
    return out_dir
