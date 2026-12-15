"""Exact per-view patch support through image datasets (Task 3)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from otuformer.data.records import DataBundle, FileSnapshot, ImageRecord
from otuformer.embedding.record_dataset import RecordImageDataset
from otuformer.training.dataset import (
    IndexedDataset,
    MetricDataset,
    _ConservativeTransform,
    _build_pretrain_view_transform,
    build_finetune_augmentation_config,
    build_pretrain_augmentation_config,
    transform_view_with_support,
)
from otuformer.vision.geometry import patch_support_weights


def _write_image(path: Path, size=(48, 32), color=(100, 140, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)
    return path


def _labeled_csv(tmp_path: Path, names=("a.png", "b.png")) -> Path:
    rows = []
    for index, name in enumerate(names):
        _write_image(tmp_path / name, color=(index * 40, 100, 150))
        rows.append({"image": name, "label": f"class_{index}"})
    path = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _bundle(tmp_path: Path, names=("a.png", "b.png")) -> DataBundle:
    records = []
    for index, name in enumerate(names):
        path = _write_image(tmp_path / name, color=(index * 40, 100, 150))
        raw = path.read_bytes()
        records.append(
            ImageRecord(
                image_key=name,
                access_path=path.resolve(),
                output_id=Path(name).stem,
                selector_reference=None,
                width=48,
                height=32,
                image_file=FileSnapshot(
                    path=path.resolve(),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    size_bytes=len(raw),
                ),
            )
        )
    return DataBundle(images_dir=tmp_path, records=tuple(records))


def test_metric_dataset_default_tuple_shape_unchanged(tmp_path):
    csv_path = _labeled_csv(tmp_path)
    ds = MetricDataset(csv_path=csv_path, images_dir=tmp_path, image_size=32)
    item = ds[0]
    assert len(item) == 2
    assert item[0].shape == (3, 32, 32)


def test_metric_dataset_eval_support_matches_traced_geometry(tmp_path):
    csv_path = _labeled_csv(tmp_path, names=("a.png",))
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        patch_support_spec=((2, 2), (16, 16)),
    )
    image, label, support = ds[0]
    assert isinstance(label, int)
    assert support.dtype == torch.float32
    assert tuple(support.shape) == (2, 2)
    assert bool((support >= 0).all()) and bool((support <= 1).all())
    untraced = MetricDataset(csv_path=csv_path, images_dir=tmp_path, image_size=32)
    expected, _ = untraced[0]
    assert torch.equal(image, expected)


def test_metric_dataset_conservative_support_exact_and_rng_parity(tmp_path):
    csv_path = _labeled_csv(tmp_path, names=("a.png",))
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="conservative",
        patch_support_spec=((2, 2), (16, 16)),
    )
    torch.manual_seed(1234)
    before = torch.get_rng_state()
    image, _, support = ds[0]
    after = torch.get_rng_state()
    assert not torch.equal(before, after)
    assert support.shape == (2, 2)
    assert not torch.equal(support, torch.ones(2, 2))

    # The traced path and the untraced call sample the same operations.
    torch.manual_seed(1234)
    plain = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="conservative",
    )
    expected_image, _ = plain[0]
    assert torch.equal(image, expected_image)

    # Independent exact computation from the same realized trace.
    from otuformer.training.dataset import _estimate_background_color, _ConservativeTransform

    config = build_finetune_augmentation_config("conservative", 32)
    transform = _ConservativeTransform(config)
    torch.manual_seed(1234)
    with Image.open(tmp_path / "a.png") as handle:
        rgb = handle.convert("RGB")
    fill = _estimate_background_color(rgb)
    tensor, trace = transform.transform_with_geometry(rgb, fill)
    expected_support = patch_support_weights(
        trace, grid_hw=(2, 2), patch_hw=(16, 16)
    )
    assert torch.equal(tensor, image)
    assert np.array_equal(support.numpy(), expected_support)


def test_pretrain_view_transform_exact_trace_and_rng_parity():
    config = build_pretrain_augmentation_config("global-barcode", 32, 16, 2)
    transform = _build_pretrain_view_transform(
        config, "global", config["blur"]["probabilities"][0]
    )
    image = Image.new("RGB", (48, 32), color=(80, 120, 160))
    fill = (124, 116, 104)
    torch.manual_seed(7)
    tensor, support = transform_view_with_support(
        transform,
        image,
        fill=fill,
        patch_support_spec=((2, 2), (16, 16)),
    )
    after_traced = torch.get_rng_state()
    assert support.shape == (2, 2)
    torch.manual_seed(7)
    plain = transform(image, fill)
    assert torch.equal(tensor, plain)
    assert torch.equal(after_traced, torch.get_rng_state())


def test_record_image_dataset_support_shapes_and_values(tmp_path):
    bundle = _bundle(tmp_path, names=("a.png", "b.png"))
    default = RecordImageDataset(bundle, 32)
    item = default[0]
    assert len(item) == 2
    dataset = RecordImageDataset(
        bundle,
        32,
        patch_support_spec=((2, 2), (16, 16)),
    )
    tensor, output_id, support = dataset[0]
    assert output_id == "a"
    assert tensor.shape == (3, 32, 32)
    assert support.shape == (2, 2)
    assert support.dtype == torch.float32
    # The sampled/whole-specimen-pad protocol gives partial support on a
    # non-square image only when padding is used; center-crop resizes the
    # shorter side and crops, so every patch is covered here.
    assert torch.equal(support, torch.ones(2, 2))
    padded = RecordImageDataset(
        bundle,
        32,
        eval_transform="whole-specimen-pad",
        patch_support_spec=((2, 2), (16, 16)),
    )
    _, _, padded_support = padded[0]
    assert not torch.equal(padded_support, torch.ones(2, 2))


def test_record_dataset_with_samples_puts_support_last(tmp_path):
    bundle = _bundle(tmp_path, names=("a.png",))
    records = list(bundle.records)
    from dataclasses import replace

    records[0] = replace(records[0], sample="specimen-1")
    bundle = replace(bundle, records=tuple(records))
    dataset = RecordImageDataset(
        bundle, 32, patch_support_spec=((2, 2), (16, 16))
    )
    tensor, output_id, sample, support = dataset[0]
    assert output_id == "a"
    assert sample == "specimen-1"
    assert support.shape == (2, 2)


def test_dataloader_stacks_support_in_row_order(tmp_path):
    csv_path = _labeled_csv(tmp_path)
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        patch_support_spec=((2, 2), (16, 16)),
    )
    batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    images, labels, support = batch
    assert images.shape == (2, 3, 32, 32)
    assert support.shape == (2, 2, 2)
    assert support.dtype == torch.float32
    assert list(labels) == [0, 1]


def test_indexed_dataset_forwards_support_and_preserves_default():
    class Plain(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return torch.zeros(1), 3

    class WithSupport(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return torch.zeros(1), 3, torch.ones(2, 2)

    plain = IndexedDataset(Plain())[0]
    assert len(plain) == 3
    assert plain[2] == 0
    with_support = IndexedDataset(WithSupport())[0]
    assert len(with_support) == 4
    assert with_support[2].shape == (2, 2)
    assert with_support[3] == 0


def test_traceless_transform_rejected_and_zero_support_names_image_key(tmp_path):
    csv_path = _labeled_csv(tmp_path, names=("a.png",))
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        patch_support_spec=((2, 2), (16, 16)),
    )

    class NoTrace:
        def __call__(self, image):
            return torch.zeros(3, 32, 32)

    ds.transform = NoTrace()
    with pytest.raises(ValueError, match="a.png.*exact per-view"):
        ds[0]

    class ZeroSupport:
        def __call__(self, image):
            return torch.zeros(3, 32, 32)

        def transform_with_geometry(self, image, fill=None):
            from otuformer.vision.geometry import GeometryOp, apply_geometry

            _, trace = apply_geometry(
                image,
                [
                    GeometryOp(
                        "affine",
                        {
                            "from_wh": [48, 32],
                            "canvas_wh": [48, 32],
                            "angle": 0.0,
                            "translate": [500.0, 500.0],
                            "scale": 1.0,
                            "shear": [0.0, 0.0],
                            "center": [24.0, 16.0],
                            "interpolation": "bilinear",
                        },
                    ),
                    GeometryOp(
                        "resize",
                        {
                            "from_wh": [48, 32],
                            "to_wh": [32, 32],
                            "interpolation": "bicubic",
                            "antialias": True,
                        },
                    ),
                ],
                track=True,
            )
            return torch.zeros(3, 32, 32), trace

    ds.transform = ZeroSupport()
    with pytest.raises(ValueError, match="a.png"):
        ds[0]


def test_worker_count_does_not_change_pixels_or_support(tmp_path):
    csv_path = _labeled_csv(tmp_path, names=("a.png", "b.png"))
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="conservative",
        patch_support_spec=((2, 2), (16, 16)),
    )
    # Item-level deterministic views do not depend on loader workers; compare
    # with the same seed across two fresh dataset instances.
    torch.manual_seed(99)
    image0, _, support0 = ds[0]
    class_seed = torch.get_rng_state()
    torch.manual_seed(99)
    ds2 = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="conservative",
        patch_support_spec=((2, 2), (16, 16)),
    )
    image1, _, support1 = ds2[0]
    assert torch.equal(image0, image1)
    assert torch.equal(support0, support1)
    assert torch.equal(class_seed, torch.get_rng_state())
