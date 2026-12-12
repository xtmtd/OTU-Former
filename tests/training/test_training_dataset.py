import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import transforms

import otuformer.training.dataset as dataset_module
from otuformer.training.dataset import (
    EVAL_TRANSFORMS,
    FINETUNE_AUGMENTATIONS,
    ORIENTATION_POLICIES,
    PRETRAIN_AUGMENTATIONS,
    MetricDataset,
    MultiCropDataset,
    _PretrainViewTransform,
    _estimate_background_color,
    build_eval_transform,
    build_finetune_augmentation_config,
    build_pretrain_augmentation_config,
    center_crop_eval_transform,
    prepare_relational_data,
    whole_specimen_pad_transform,
)


def make_dummy_images(tmp_path: Path, n: int = 4) -> Path:
    records = []
    for i in range(n):
        img_path = tmp_path / f"img_{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 50, 0, 0)).save(img_path)
        records.append({"image": f"img_{i}.jpg"})
    csv_path = tmp_path / "images.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    return csv_path


def make_dummy_labeled_images(tmp_path: Path, n: int = 4) -> Path:
    records = []
    for i in range(n):
        img_path = tmp_path / f"img_{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 50, 0, 0)).save(img_path)
        records.append({"image": f"img_{i}.jpg", "label": f"class_{i % 2}"})
    csv_path = tmp_path / "labels.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    return csv_path


def test_multicrop_dataset_returns_list(tmp_path: Path):
    csv_path = make_dummy_images(tmp_path)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    views = ds[0]
    assert isinstance(views, list)
    assert len(views) == 4


def test_multicrop_dataset_view_shapes(tmp_path: Path):
    csv_path = make_dummy_images(tmp_path)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    views = ds[0]
    for v in views[:2]:
        assert v.shape == (3, 32, 32)
    for v in views[2:]:
        assert v.shape == (3, 16, 16)


def test_metric_dataset_returns_image_label(tmp_path: Path):
    csv_path = make_dummy_labeled_images(tmp_path)
    ds = MetricDataset(csv_path=csv_path, images_dir=tmp_path, image_size=32)
    img, label = ds[0]
    assert img.shape == (3, 32, 32)
    assert isinstance(label, int)


def test_multicrop_dataset_resolves_image_in_subdir_by_filename(tmp_path: Path):
    subdir = tmp_path / "nested"
    subdir.mkdir(parents=True, exist_ok=True)
    img_path = subdir / "sample.jpg"
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(img_path)

    csv_path = tmp_path / "images.csv"
    pd.DataFrame([{"image": "sample.jpg"}]).to_csv(csv_path, index=False)

    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    views = ds[0]
    assert len(views) == 4


def test_metric_dataset_resolves_image_in_subdir_by_filename(tmp_path: Path):
    subdir = tmp_path / "nested"
    subdir.mkdir(parents=True, exist_ok=True)
    img_path = subdir / "sample.jpg"
    Image.new("RGB", (64, 64), color=(0, 255, 0)).save(img_path)

    csv_path = tmp_path / "labels.csv"
    pd.DataFrame([{"image": "sample.jpg", "label": "class_a"}]).to_csv(
        csv_path, index=False
    )

    ds = MetricDataset(csv_path=csv_path, images_dir=tmp_path, image_size=32)
    img, label = ds[0]
    assert img.shape == (3, 32, 32)
    assert label == 0


def test_multicrop_dataset_uses_all_images_when_csv_missing(tmp_path: Path):
    root_img = tmp_path / "a.jpg"
    nested_dir = tmp_path / "nested"
    nested_dir.mkdir(parents=True, exist_ok=True)
    nested_img = nested_dir / "b.jpg"

    Image.new("RGB", (64, 64), color=(1, 2, 3)).save(root_img)
    Image.new("RGB", (64, 64), color=(4, 5, 6)).save(nested_img)

    ds = MultiCropDataset(
        csv_path=None,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    assert len(ds) == 2


def test_center_crop_eval_transform_equals_old_composition():
    """The retained builder is numerically the historical composition.

    The structure assertion was a proxy; the shared geometry owner now executes
    the same operations, so parity is pinned by an independent local copy of the
    historical Compose on an asymmetric, non-square input.
    """
    tf = center_crop_eval_transform(64)
    assert isinstance(tf, transforms.Compose)
    reference = transforms.Compose(
        [
            transforms.Resize(64, interpolation=Image.BICUBIC),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = Image.new("RGB", (37, 91))
    for x in range(37):
        for y in range(91):
            image.putpixel((x, y), (x * 5 % 256, y * 3 % 256, (x + y) % 256))
    torch.testing.assert_close(tf(image), reference(image))


def test_whole_specimen_pad_transform_preserves_aspect_ratio():
    img = Image.new("RGB", (8, 4))
    for x in range(4):
        for y in range(4):
            img.putpixel((x, y), (0, 128, 0))
    for x in range(4, 8):
        for y in range(4):
            img.putpixel((x, y), (0, 0, 255))

    tf = whole_specimen_pad_transform(32)
    out = tf(img)
    assert out.shape == (3, 32, 32)
    # green specimen half stays on the left, blue on the right: no distortion
    assert out[1, :, 2].mean() > out[2, :, 2].mean()  # col 2 is green-dominant
    assert out[2, :, 30].mean() > out[1, :, 30].mean()  # col 30 is blue-dominant


def test_estimate_background_color_returns_edge_median():
    img = Image.new("RGB", (6, 6), (255, 0, 0))
    for x in range(1, 5):
        for y in range(1, 5):
            img.putpixel((x, y), (0, 255, 0))
    assert _estimate_background_color(img) == (255, 0, 0)


def test_estimate_background_color_fallback_on_failure():
    assert _estimate_background_color(123) == (124, 116, 104)
    assert _estimate_background_color(Image.new("RGB", (1, 1))) == (124, 116, 104)


def test_build_eval_transform_maps_names_and_rejects_unknown():
    assert set(EVAL_TRANSFORMS) == {"center-crop", "whole-specimen-pad"}

    def spec(tf):
        return [(type(t).__name__, getattr(t, "size", None)) for t in tf.transforms]

    assert spec(build_eval_transform("center-crop", 64)) == spec(
        center_crop_eval_transform(64)
    )
    assert spec(build_eval_transform("whole-specimen-pad", 64)) == spec(
        whole_specimen_pad_transform(64)
    )
    with pytest.raises(ValueError, match="Unknown eval transform 'bogus'"):
        build_eval_transform("bogus", 64)


def test_pad_to_square_uses_edge_median_fill():
    from otuformer.training.dataset import pad_to_square

    img = Image.new("RGB", (6, 4), (10, 20, 30))
    padded = pad_to_square(img)
    assert padded.size == (6, 6)
    assert padded.getpixel((0, 0)) == (10, 20, 30)


def test_augmentation_profile_names_are_fixed():
    assert PRETRAIN_AUGMENTATIONS == ("global-barcode", "color-robust", "legacy")
    assert FINETUNE_AUGMENTATIONS == ("none", "conservative")
    assert ORIENTATION_POLICIES == ("invariant", "sensitive")


def test_builders_default_to_sensitive_orientation_policy():
    assert (
        build_pretrain_augmentation_config("global-barcode", 224, 96, 6)[
            "orientation_policy"
        ]
        == "sensitive"
    )
    assert (
        build_pretrain_augmentation_config("legacy", 224, 96, 6)[
            "orientation_policy"
        ]
        == "sensitive"
    )
    assert (
        build_finetune_augmentation_config("conservative", 224)["orientation_policy"]
        == "sensitive"
    )
    assert (
        build_finetune_augmentation_config("none", 224)["orientation_policy"]
        == "sensitive"
    )


def test_pretrain_profile_configs_are_fully_expanded():
    barcode = build_pretrain_augmentation_config(
        "global-barcode", 224, 96, 6, orientation_policy="invariant"
    )
    robust = build_pretrain_augmentation_config(
        "color-robust", 224, 96, 6, orientation_policy="invariant"
    )
    sensitive = build_pretrain_augmentation_config(
        "global-barcode", 224, 96, 6, orientation_policy="sensitive"
    )
    sensitive_robust = build_pretrain_augmentation_config(
        "color-robust", 224, 96, 6, orientation_policy="sensitive"
    )
    legacy = build_pretrain_augmentation_config("legacy", 224, 96, 6)
    sensitive_legacy = build_pretrain_augmentation_config(
        "legacy", 224, 96, 6, orientation_policy="sensitive"
    )

    assert barcode["global_crop"]["scale"] == [0.4, 1.0]
    assert barcode["local_crop"]["scale"] == [0.05, 0.4]
    assert barcode["crop_ratio"] == [0.75, 4 / 3]
    assert barcode["local_crops"] == 6
    assert barcode["rotation"] == {
        "degrees": [-180.0, 180.0],
        "interpolation": "bicubic",
        "expand": True,
        "fill": "edge-median-rgb",
    }
    assert barcode["profile"] == "global-barcode"
    assert barcode["orientation_policy"] == "invariant"
    assert barcode["horizontal_flip_probability"] == 0.5
    assert barcode["vertical_flip_probability"] == 0.0
    assert sensitive["orientation_policy"] == "sensitive"
    assert sensitive["rotation"]["degrees"] == [-15.0, 15.0]
    assert sensitive["horizontal_flip_probability"] == 0.0
    assert sensitive_robust["orientation_policy"] == "sensitive"
    assert sensitive_robust["rotation"]["degrees"] == [-15.0, 15.0]
    assert sensitive_robust["horizontal_flip_probability"] == 0.0
    assert sensitive_legacy["orientation_policy"] == "sensitive"
    assert sensitive_legacy["rotation"] == legacy["rotation"]
    assert sensitive_legacy["horizontal_flip_probability"] == 0.5
    assert barcode["color_jitter"] == {
        "probability": 0.8,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.1,
        "hue": 0.02,
    }
    assert barcode["grayscale_probability"] == 0.0
    assert barcode["blur"]["probabilities"] == [1.0, 0.1, 0.5]
    assert robust["color_jitter"]["brightness"] == 0.4
    assert robust["color_jitter"]["saturation"] == 0.2
    assert robust["grayscale_probability"] == 0.2
    assert legacy["rotation"]["expand"] is False
    assert legacy["rotation"]["fill"] == [0, 0, 0]
    assert legacy["vertical_flip_probability"] == 0.5
    assert legacy["blur"]["probabilities"] == [1.0, 1.0, 1.0]

    none = build_finetune_augmentation_config("none", image_size=32)
    conservative = build_finetune_augmentation_config(
        "conservative", image_size=32
    )
    sensitive_conservative = build_finetune_augmentation_config(
        "conservative", image_size=32, orientation_policy="sensitive"
    )
    assert none["image_size"] == 32
    assert conservative["image_size"] == 32
    assert sensitive_conservative["orientation_policy"] == "sensitive"
    assert sensitive_conservative["rotation"]["degrees"] == [-15.0, 15.0]
    assert sensitive_conservative["horizontal_flip_probability"] == 0.0
    assert conservative["transform_order"][-3:] == [
        "resize",
        "to_tensor",
        "normalize",
    ]


def test_unknown_augmentation_profiles_fail():
    with pytest.raises(ValueError, match="Unknown pretrain augmentation profile"):
        build_pretrain_augmentation_config("unknown", 224, 96, 6)
    with pytest.raises(ValueError, match="Unknown orientation policy"):
        build_pretrain_augmentation_config(
            "global-barcode", 224, 96, 6, orientation_policy="unknown"
        )
    with pytest.raises(ValueError, match="Unknown finetune augmentation profile"):
        build_finetune_augmentation_config("unknown", 224)


def test_expanded_augmentation_configs_are_json_serializable():
    for profile in PRETRAIN_AUGMENTATIONS:
        for policy in ORIENTATION_POLICIES:
            config = build_pretrain_augmentation_config(profile, 224, 96, 6, policy)
            json.loads(json.dumps(config))
    for profile in FINETUNE_AUGMENTATIONS:
        for policy in ORIENTATION_POLICIES:
            config = build_finetune_augmentation_config(profile, 224, policy)
            json.loads(json.dumps(config))


def test_builders_return_fresh_configs():
    first = build_pretrain_augmentation_config(
        "global-barcode", 224, 96, 6, orientation_policy="invariant"
    )
    first["global_crop"]["scale"].append(9.9)
    first["blur"]["probabilities"].append(9.9)
    first["rotation"]["degrees"].append(9.9)
    first["color_jitter"]["brightness"] = 9.9
    second = build_pretrain_augmentation_config(
        "global-barcode", 224, 96, 6, orientation_policy="invariant"
    )
    assert second["global_crop"]["scale"] == [0.4, 1.0]
    assert second["blur"]["probabilities"] == [1.0, 0.1, 0.5]
    assert second["rotation"]["degrees"] == [-180.0, 180.0]
    assert second["color_jitter"]["brightness"] == 0.2

    none_first = build_finetune_augmentation_config("none", 32)
    none_first["transform_order"].append("bogus")
    assert build_finetune_augmentation_config("none", 32)["transform_order"] == [
        "resize",
        "center_crop",
        "to_tensor",
        "normalize",
    ]


def test_new_profile_blur_kernels_resolve_to_odd_values_within_crop_size():
    config = build_pretrain_augmentation_config("global-barcode", 20, 6, 2)
    assert config["blur"]["global_kernel"] == 19
    assert config["blur"]["local_kernel"] == 5


def test_new_profiles_reject_crop_sizes_below_three():
    with pytest.raises(ValueError, match="crop size"):
        build_pretrain_augmentation_config("global-barcode", 2, 96, 6)
    with pytest.raises(ValueError, match="crop size"):
        build_pretrain_augmentation_config("global-barcode", 224, 2, 6)


def test_local_crops_zero_skips_local_size_validation():
    config = build_pretrain_augmentation_config("global-barcode", 224, 2, 0)
    assert config["local_crops"] == 0
    assert config["local_crop"]["size"] == 2


def test_multicrop_dataset_local_crops_zero_returns_two_views(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=2,  # small and unused when local_crops == 0
        local_crops=0,
    )
    views = ds[0]
    assert [tuple(view.shape) for view in views] == [(3, 32, 32), (3, 32, 32)]


@pytest.mark.parametrize("profile", PRETRAIN_AUGMENTATIONS)
def test_pretrain_profiles_return_fixed_shapes_for_rectangular_images(
    tmp_path, profile
):
    csv_path = make_dummy_images(tmp_path, n=1)
    Image.new("RGB", (91, 47), color=(240, 240, 240)).save(tmp_path / "img_0.jpg")
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile=profile,
    )
    views = ds[0]
    assert [tuple(view.shape) for view in views] == [
        (3, 32, 32),
        (3, 32, 32),
        (3, 16, 16),
        (3, 16, 16),
    ]


def test_multicrop_default_still_returns_six_local_views(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    views = MultiCropDataset(csv_path=csv_path, images_dir=tmp_path)[0]
    assert len(views) == 8


@pytest.mark.parametrize("profile", FINETUNE_AUGMENTATIONS)
def test_finetune_profiles_return_fixed_shape_for_rectangular_images(
    tmp_path, profile
):
    csv_path = make_dummy_labeled_images(tmp_path, n=1)
    Image.new("RGB", (91, 47), color=(240, 240, 240)).save(tmp_path / "img_0.jpg")
    image, label = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile=profile,
    )[0]
    assert image.shape == (3, 32, 32)
    assert label == 0


@pytest.mark.parametrize("profile", ["global-barcode", "color-robust"])
def test_pretrain_view_transforms_are_separate_with_expected_blur_probabilities(
    tmp_path, profile
):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile=profile,
    )
    assert ds.global_tf1 is not ds.global_tf2
    assert ds.global_tf1 is not ds.local_tf
    assert ds.global_tf2 is not ds.local_tf
    assert ds.global_tf1.blur_probability == 1.0
    assert ds.global_tf2.blur_probability == 0.1
    assert ds.local_tf.blur_probability == 0.5
    assert ds.global_tf1.uses_edge_fill is True
    assert ds.global_tf1.post_rotation_resize is True
    assert ds.global_tf1.crop_size == 32
    assert ds.local_tf.crop_size == 16


def test_legacy_profile_keeps_historical_transform_structure(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile="legacy",
    )
    config = ds.augmentation_config
    assert config["rotation"]["expand"] is False
    assert config["rotation"]["fill"] == [0, 0, 0]
    assert config["vertical_flip_probability"] == 0.5
    assert config["horizontal_flip_probability"] == 0.5
    assert config["grayscale_probability"] == 0.2
    assert config["blur"]["probabilities"] == [1.0, 1.0, 1.0]
    assert "resize" not in config["transform_order"]
    for view in (ds.global_tf1, ds.global_tf2, ds.local_tf):
        assert view.uses_edge_fill is False
        assert view.rotation_expand is False
        assert view.post_rotation_resize is False
        assert view.vertical_flip_probability == 0.5
        assert view.grayscale_probability == 0.2
        assert view.rotation_fill == (0, 0, 0)
    assert ds.global_tf1.blur_kernel == 23
    assert ds.local_tf.blur_kernel == 7


def test_finetune_none_profile_keeps_deterministic_compose(tmp_path):
    csv_path = make_dummy_labeled_images(tmp_path, n=1)
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="none",
    )
    assert isinstance(ds.transform, transforms.Compose)
    assert len(ds.transform.transforms) == 1
    # Parity with the historical composition is pinned numerically above; the
    # profile still selects the deterministic center-crop protocol.
    assert ds.transform.transforms[0].name == "center-crop"


def test_conservative_config_has_no_removed_transforms():
    config = build_finetune_augmentation_config("conservative", image_size=32)
    assert "random_resized_crop" not in config["transform_order"]
    assert "blur" not in config
    assert config["grayscale_probability"] == 0.0
    assert config["solarization_probability"] == 0.0
    assert config["translation"] == [0.05, 0.05]
    assert config["scale"] == [0.9, 1.1]
    assert config["transform_order"][-3:] == ["resize", "to_tensor", "normalize"]


@pytest.mark.parametrize("policy", ORIENTATION_POLICIES)
def test_legacy_records_orientation_policy_without_changing_transforms(
    tmp_path, policy
):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile="legacy",
        orientation_policy=policy,
    )
    assert ds.orientation_policy == policy
    assert ds.augmentation_config["orientation_policy"] == policy
    assert ds.augmentation_config["rotation"]["degrees"] == [-180.0, 180.0]
    assert ds.augmentation_config["horizontal_flip_probability"] == 0.5
    assert ds.augmentation_config["vertical_flip_probability"] == 0.5
    for view in (ds.global_tf1, ds.global_tf2, ds.local_tf):
        assert view.rotation_degrees == (-180.0, 180.0)
        assert view.horizontal_flip_probability == 0.5


@pytest.mark.parametrize("profile", ["global-barcode", "color-robust", "legacy"])
def test_sensitive_orientation_policy_reaches_every_pretrain_view(tmp_path, profile):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile=profile,
        orientation_policy="sensitive",
    )
    assert ds.augmentation_config["orientation_policy"] == "sensitive"
    if profile == "legacy":
        expected_degrees = (-180.0, 180.0)
        expected_flip = 0.5
    else:
        expected_degrees = (-15.0, 15.0)
        expected_flip = 0.0
    assert ds.augmentation_config["rotation"]["degrees"] == list(expected_degrees)
    assert ds.augmentation_config["horizontal_flip_probability"] == expected_flip
    for view in (ds.global_tf1, ds.global_tf2, ds.local_tf):
        assert view.rotation_degrees == expected_degrees
        assert view.horizontal_flip_probability == expected_flip


def test_sensitive_orientation_policy_reaches_conservative_finetune(tmp_path):
    csv_path = make_dummy_labeled_images(tmp_path, n=1)
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="conservative",
        orientation_policy="sensitive",
    )
    config = ds.augmentation_config
    assert config["orientation_policy"] == "sensitive"
    assert config["rotation"]["degrees"] == [-15.0, 15.0]
    assert config["horizontal_flip_probability"] == 0.0
    assert ds.transform.rotation_degrees == (-15.0, 15.0)
    assert ds.transform.horizontal_flip_probability == 0.0


def test_build_finetune_conservative_sensitive_config():
    config = build_finetune_augmentation_config(
        "conservative", image_size=32, orientation_policy="sensitive"
    )
    assert config["rotation"]["degrees"] == [-15.0, 15.0]
    assert config["horizontal_flip_probability"] == 0.0


def _asymmetric_half_image(size: int = 32) -> Image.Image:
    image = Image.new("RGB", (size, size), (255, 0, 0))
    for x in range(size // 2, size):
        for y in range(size):
            image.putpixel((x, y), (0, 0, 255))
    return image


def _controlled_view(profile: str, policy: str) -> _PretrainViewTransform:
    """A policy-driven view transform with identity spatial geometry.

    Cropping, rotation, and resize are disabled so the only source of output
    variation is the profile's flip probabilities.
    """
    config = build_pretrain_augmentation_config(
        profile, 32, 16, 0, orientation_policy=policy
    )
    return _PretrainViewTransform(
        crop_size=32,
        scale=(1.0, 1.0),
        crop_ratio=(1.0, 1.0),
        rotation_degrees=(0.0, 0.0),
        rotation_expand=False,
        rotation_fill=(0, 0, 0),
        horizontal_flip_probability=config["horizontal_flip_probability"],
        vertical_flip_probability=config["vertical_flip_probability"],
        color_jitter={**config["color_jitter"], "probability": 0.0},
        grayscale_probability=0.0,
        blur_probability=0.0,
        blur_kernel=1,
        blur_sigma=tuple(config["blur"]["sigma"]),
        post_rotation_resize=False,
    )


def test_sensitive_policy_never_horizontally_mirrors():
    transform = _controlled_view("global-barcode", "sensitive")
    assert transform.horizontal_flip_probability == 0.0
    image = _asymmetric_half_image()
    reference = transform(image, (0, 0, 0))
    torch.manual_seed(1234)
    for _ in range(25):
        assert torch.allclose(transform(image, (0, 0, 0)), reference)


def test_legacy_policy_keeps_historical_flips():
    transform = _controlled_view("legacy", "sensitive")
    assert transform.horizontal_flip_probability == 0.5
    assert transform.vertical_flip_probability == 0.5
    image = _asymmetric_half_image()
    reference = transform(image, (0, 0, 0))
    torch.manual_seed(0)
    outputs = [transform(image, (0, 0, 0)) for _ in range(50)]
    assert any(not torch.allclose(out, reference) for out in outputs)


def test_finetune_none_skips_background_estimation(tmp_path, monkeypatch):
    csv_path = make_dummy_labeled_images(tmp_path, n=1)
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="none",
    )

    def fail_estimation(image):
        raise AssertionError("profile none must skip background estimation")

    monkeypatch.setattr(
        "otuformer.training.dataset._estimate_background_color", fail_estimation
    )
    image, label = ds[0]
    assert image.shape == (3, 32, 32)
    assert label == 0


def test_pretrain_view_shape_mismatch_raises_value_error(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    ds.global_tf2 = lambda image, fill: torch.zeros(3, 8, 8)
    with pytest.raises(ValueError) as excinfo:
        ds[0]
    message = str(excinfo.value)
    assert "(3, 32, 32)" in message
    assert "(3, 8, 8)" in message


def test_pretrain_non_tensor_view_raises_value_error(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    ds.global_tf2 = lambda image, fill: [1, 2, 3]
    with pytest.raises(ValueError) as excinfo:
        ds[0]
    message = str(excinfo.value)
    assert "(3, 32, 32)" in message
    assert "None" in message


def test_finetune_conservative_shape_mismatch_raises_value_error(tmp_path):
    csv_path = make_dummy_labeled_images(tmp_path, n=1)
    ds = MetricDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        image_size=32,
        augmentation_profile="conservative",
    )
    ds.transform = lambda image, fill: torch.zeros(3, 8, 8)
    with pytest.raises(ValueError) as excinfo:
        ds[0]
    message = str(excinfo.value)
    assert "(3, 32, 32)" in message
    assert "(3, 8, 8)" in message


def test_datasets_reject_unknown_profiles_and_policies(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    with pytest.raises(ValueError, match="Unknown pretrain augmentation profile"):
        MultiCropDataset(
            csv_path=csv_path, images_dir=tmp_path, augmentation_profile="unknown"
        )
    with pytest.raises(ValueError, match="Unknown orientation policy"):
        MultiCropDataset(
            csv_path=csv_path, images_dir=tmp_path, orientation_policy="unknown"
        )
    labeled_csv = make_dummy_labeled_images(tmp_path, n=1)
    with pytest.raises(ValueError, match="Unknown finetune augmentation profile"):
        MetricDataset(
            csv_path=labeled_csv, images_dir=tmp_path, augmentation_profile="unknown"
        )
    with pytest.raises(ValueError, match="Unknown orientation policy"):
        MetricDataset(
            csv_path=labeled_csv, images_dir=tmp_path, orientation_policy="unknown"
        )


def test_all_pretrain_views_share_one_background_estimate(tmp_path, monkeypatch):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    estimates = []

    def fake_estimate(image):
        estimates.append(image)
        return (11, 22, 33)

    monkeypatch.setattr(
        "otuformer.training.dataset._estimate_background_color", fake_estimate
    )
    recorded = []

    def recorder(size):
        def view(image, fill):
            recorded.append(fill)
            return torch.zeros(3, size, size)

        return view

    ds.global_tf1 = recorder(32)
    ds.global_tf2 = recorder(32)
    ds.local_tf = recorder(16)
    views = ds[0]
    assert [tuple(view.shape) for view in views] == [
        (3, 32, 32),
        (3, 32, 32),
        (3, 16, 16),
        (3, 16, 16),
    ]
    assert recorded == [(11, 22, 33)] * 4
    assert len(estimates) == 1


def test_legacy_views_skip_background_estimation(tmp_path, monkeypatch):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile="legacy",
    )
    estimates = []

    def fake_estimate(image):
        estimates.append(image)
        return (11, 22, 33)

    monkeypatch.setattr(
        "otuformer.training.dataset._estimate_background_color", fake_estimate
    )
    views = ds[0]
    assert [tuple(view.shape) for view in views] == [
        (3, 32, 32),
        (3, 32, 32),
        (3, 16, 16),
        (3, 16, 16),
    ]
    assert estimates == []


def test_pretrain_view_transform_uses_supplied_edge_fill(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    view = ds.global_tf1
    image = Image.new("RGB", (64, 64), color=(255, 255, 255))
    torch.manual_seed(0)
    first = view(image, (11, 22, 33))
    torch.manual_seed(0)
    second = view(image, (200, 200, 200))
    assert not torch.equal(first, second)


def test_legacy_view_transform_ignores_supplied_edge_fill(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile="legacy",
    )
    view = ds.global_tf1
    image = Image.new("RGB", (64, 64), color=(255, 255, 255))
    torch.manual_seed(0)
    first = view(image, (11, 22, 33))
    torch.manual_seed(0)
    second = view(image, (200, 200, 200))
    assert torch.equal(first, second)


def test_pretrain_view_transform_is_picklable(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    for view in (ds.global_tf1, ds.global_tf2, ds.local_tf):
        pickle.loads(pickle.dumps(view))


# --- weak relational teacher views -----------------------------------------

_GEOMETRY_KEYS = (
    "global_crop",
    "crop_ratio",
    "transform_order",
    "rotation",
    "fallback_fill",
    "horizontal_flip_probability",
    "vertical_flip_probability",
)


@pytest.mark.parametrize("profile", PRETRAIN_AUGMENTATIONS)
@pytest.mark.parametrize("policy", ORIENTATION_POLICIES)
def test_weak_teacher_config_preserves_geometry(profile, policy):
    import copy

    from otuformer.training.dataset import build_weak_teacher_augmentation_config

    ordinary = build_pretrain_augmentation_config(profile, 32, 16, 2, policy)
    snapshot = copy.deepcopy(ordinary)
    weak = build_weak_teacher_augmentation_config(ordinary)

    assert ordinary == snapshot
    assert "normalize" not in ordinary
    for key in _GEOMETRY_KEYS:
        assert weak[key] == ordinary[key], key
        if isinstance(ordinary[key], (dict, list)):
            assert weak[key] is not ordinary[key], key
    # legacy ignores the orientation policy for transforms; the weak record
    # must mirror that instead of applying modern sensitive geometry.
    if profile == "legacy":
        assert weak["rotation"]["expand"] is False
        assert weak["rotation"]["fill"] == [0, 0, 0]
        assert "resize" not in weak["transform_order"]
        assert weak["vertical_flip_probability"] == 0.5
    assert weak["global_crop"]["scale"] == [0.4, 1.0]

    assert weak["color_jitter"] == {
        "probability": 0.0,
        "brightness": 0.0,
        "contrast": 0.0,
        "saturation": 0.0,
        "hue": 0.0,
    }
    assert weak["grayscale_probability"] == 0.0
    assert list(weak["blur"]["probabilities"])[:2] == [0.0, 0.0]
    assert weak["solarization_probability"] == 0.0
    assert weak["normalize"]["mean"] == [0.485, 0.456, 0.406]
    assert weak["normalize"]["std"] == [0.229, 0.224, 0.225]
    assert weak["normalize"]["mean"] is not ordinary.get("normalize")

    # The weak record is a fresh structure, not an alias of the ordinary one.
    weak["color_jitter"]["probability"] = 1.0
    weak["blur"]["probabilities"][0] = 1.0
    assert ordinary == snapshot


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        {"mean": [0.5, 0.5], "std": [1.0, 1.0, 1.0]},
        {"mean": [0.5, 0.5, 0.5], "std": [1.0, 1.0, True]},
        {"mean": [0.5, 0.5, float("nan")], "std": [1.0, 1.0, 1.0]},
        {"mean": [0.5, 0.5, 0.5], "std": [1.0, 0.0, 1.0]},
    ],
)
def test_weak_normalize_record_rejects_malformed(record):
    from otuformer.training.dataset import (
        _build_pretrain_view_transform,
        build_weak_teacher_augmentation_config,
    )

    weak = build_weak_teacher_augmentation_config(
        build_pretrain_augmentation_config("global-barcode", 32, 16, 0)
    )
    weak["normalize"] = record
    with pytest.raises(ValueError, match="normalize"):
        _build_pretrain_view_transform(
            weak, "global", 0.0, use_recorded_normalize=True
        )


def test_weak_teacher_config_consumes_recorded_normalization(tmp_path):
    from otuformer.training.dataset import build_weak_teacher_augmentation_config

    csv_path = make_dummy_images(tmp_path, n=1)
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(tmp_path / "img_0.jpg")
    base = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=0,
    )
    ordinary_views = base[0]

    weak = build_weak_teacher_augmentation_config(base.augmentation_config)
    weak["normalize"] = {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=0,
        include_weak_teacher_views=True,
        weak_teacher_augmentation_config=weak,
    )
    weak_views = ds[0][2:]
    assert len(weak_views) == 2
    # A zero mean / unit std must change the executed normalization: a white
    # crop reaches 1.0 instead of the ImageNet-normalized sub-1.0 value.
    for view in weak_views:
        assert float(view.max()) == pytest.approx(1.0)

    default_weak = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=0,
        include_weak_teacher_views=True,
    )[0][2:]
    for view in default_weak:
        assert float(view.max()) > 2.0
    # the ordinary record gains no normalization keys
    assert "normalize" not in base.augmentation_config
    assert "normalize" not in ordinary_views


@pytest.mark.parametrize("local_crops", [0, 2])
def test_multicrop_weak_views_are_appended(tmp_path, local_crops):
    csv_path = make_dummy_images(tmp_path, n=1)
    plain = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=local_crops,
    )
    weak = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=local_crops,
        include_weak_teacher_views=True,
    )
    assert len(plain[0]) == 2 + local_crops
    views = weak[0]
    assert len(views) == 4 + local_crops
    for view in views[:2] + views[2 + local_crops :]:
        assert view.shape == (3, 32, 32)
    for view in views[2 : 2 + local_crops]:
        assert view.shape == (3, 16, 16)
    assert weak.weak_teacher_tf1 is not weak.weak_teacher_tf2
    assert weak.weak_teacher_tf1.blur_probability == 0.0
    assert weak.weak_teacher_tf2.blur_probability == 0.0
    assert weak.weak_teacher_tf1.grayscale_probability == 0.0
    for transform in (weak.weak_teacher_tf1, weak.weak_teacher_tf2):
        pickle.loads(pickle.dumps(transform))
    assert plain.weak_teacher_augmentation_config is None


def test_multicrop_weak_view_call_order_is_deterministic(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        include_weak_teacher_views=True,
    )
    calls: list[str] = []

    def marker(name: str, size: int):
        def transform(image, fill):
            calls.append(name)
            return torch.full((3, size, size), float(len(calls)))

        return transform

    ds.global_tf1 = marker("global_A", 32)
    ds.global_tf2 = marker("global_B", 32)
    ds.local_tf = marker("local", 16)
    ds.weak_teacher_tf1 = marker("weak_A", 32)
    ds.weak_teacher_tf2 = marker("weak_B", 32)

    views = ds[0]
    assert calls == ["global_A", "global_B", "local", "local", "weak_A", "weak_B"]
    assert float(views[4].flatten()[0]) == 5.0
    assert float(views[5].flatten()[0]) == 6.0


def test_multicrop_weak_views_keep_legacy_fixed_fill(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=0,
        augmentation_profile="legacy",
        include_weak_teacher_views=True,
    )
    assert ds._estimate_edge_fill is False
    assert ds.weak_teacher_tf1.uses_edge_fill is False
    assert ds.weak_teacher_tf1.rotation_fill == (0, 0, 0)
    assert len(ds[0]) == 4


def test_multicrop_weak_view_shape_error_names_the_slot(tmp_path):
    csv_path = make_dummy_images(tmp_path, n=1)
    ds = MultiCropDataset(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=0,
        include_weak_teacher_views=True,
    )
    ds.weak_teacher_tf2 = lambda image, fill: torch.zeros(3, 16, 16)
    with pytest.raises(ValueError, match="weak_teacher_B"):
        ds[0]


def test_weak_teacher_dataset_config_authority(tmp_path):
    from otuformer.training.dataset import build_weak_teacher_augmentation_config

    csv_path = make_dummy_images(tmp_path, n=1)
    ordinary = build_pretrain_augmentation_config("global-barcode", 32, 16, 2)
    kwargs = dict(
        csv_path=csv_path,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
        augmentation_profile="global-barcode",
        orientation_policy="sensitive",
    )
    snapshot = pickle.dumps(ordinary)
    ds = MultiCropDataset(**kwargs, augmentation_config=ordinary)
    assert ds.augmentation_config is ordinary
    assert pickle.dumps(ordinary) == snapshot
    assert len(ds[0]) == 4

    for conflict in (
        {"augmentation_profile": "color-robust"},
        {"orientation_policy": "invariant"},
        {"global_crop_size": 64},
        {"local_crop_size": 8},
        {"local_crops": 0},
    ):
        with pytest.raises(ValueError, match="supplied augmentation_config"):
            MultiCropDataset(**{**kwargs, **conflict}, augmentation_config=ordinary)

    # a supplied weak config must mirror geometry and disable photometrics
    weak = build_weak_teacher_augmentation_config(ordinary)
    broken = dict(weak)
    broken["rotation"] = {**weak["rotation"], "degrees": [-180.0, 180.0]}
    with pytest.raises(ValueError, match="weak teacher augmentation"):
        MultiCropDataset(
            **kwargs, include_weak_teacher_views=True,
            weak_teacher_augmentation_config=broken,
        )

    jittered = build_weak_teacher_augmentation_config(ordinary)
    jittered["color_jitter"] = {**jittered["color_jitter"], "probability": 0.5}
    with pytest.raises(ValueError, match="color jitter"):
        MultiCropDataset(
            **kwargs, include_weak_teacher_views=True,
            weak_teacher_augmentation_config=jittered,
        )

    with pytest.raises(ValueError, match="include_weak_teacher_views"):
        MultiCropDataset(**kwargs, weak_teacher_augmentation_config=weak)


def test_resolve_dataset_image_paths_matches_the_loader(tmp_path):
    """The cleanup guard must see the paths the dataset actually opens.

    An absolute CSV reference and a symlinked image both escape the images root,
    so protecting the root alone leaves the pixels exposed to --overwrite.
    """
    from otuformer.training.dataset import resolve_dataset_image_paths

    images = tmp_path / "images"
    images.mkdir()
    outside = tmp_path / "out"
    outside.mkdir()
    absolute = Image.new("RGB", (8, 8), (1, 2, 3))
    absolute.save(outside / "absolute.jpg")
    real = Image.new("RGB", (8, 8), (4, 5, 6))
    real.save(outside / "real.jpg")
    (images / "link.jpg").symlink_to(outside / "real.jpg")
    Image.new("RGB", (8, 8), (7, 8, 9)).save(images / "plain.jpg")

    csv_path = tmp_path / "figs.csv"
    pd.DataFrame(
        {"image": [str(outside / "absolute.jpg"), "link.jpg", "plain.jpg"]}
    ).to_csv(csv_path, index=False)

    resolved = resolve_dataset_image_paths(csv_path, images)
    dataset = MultiCropDataset(csv_path=csv_path, images_dir=images)
    assert resolved == dataset.image_paths
    assert resolved[0].is_absolute()
    # The symlink is reported where it lives; resolving it reaches the target.
    assert resolved[1] == images / "link.jpg"
    assert resolved[1].resolve() == (outside / "real.jpg").resolve()


# --- Relational FIFO: enabled-only prepared selection and keyed views ------


def _make_png(path: Path, color: tuple[int, int, int] = (10, 20, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=color).save(path)


def _write_csv(path: Path, rows: list[str], extra_columns: str = "") -> Path:
    header = "image" + extra_columns
    lines = [header]
    for index, row in enumerate(rows):
        if extra_columns:
            lines.append(f"{row},label_{index % 2}")
        else:
            lines.append(row)
    path.write_text("\n".join(lines) + "\n")
    return path


def test_fifo_preparation_keeps_two_internal_aliases(tmp_path):
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "one.png")
    (tmp_path / "alias.png").symlink_to("one.png")
    csv = tmp_path / "images.csv"
    csv.write_text("image\none.png\nalias.png\n")
    data = prepare_relational_data(csv, tmp_path, batch_size=2)
    assert data.image_keys == ("one.png", "alias.png")
    assert len(data.data_fingerprint) == 64


def test_fifo_preparation_preserves_selected_paths_and_alias_keys(tmp_path):
    _make_png(tmp_path / "one.png", (10, 20, 30))
    _make_png(tmp_path / "a" / "one.png", (1, 2, 3))
    _make_png(tmp_path / "a" / "x.png", (4, 5, 6))
    (tmp_path / "a" / "x").mkdir()
    (tmp_path / "lnk").symlink_to("a/x")
    (tmp_path / "link.png").symlink_to("a/one.png")

    # `a/../one.png` and `one.png` open one file and share one identity.
    collision = _write_csv(
        tmp_path / "collision.csv", ["one.png", "a/../one.png"]
    )
    with pytest.raises(ValueError, match="one CSV row per image identity"):
        prepare_relational_data(collision, tmp_path, batch_size=1)

    # A lexical fold never invents an identity: the link's `..` addresses a/x.
    folded = _write_csv(tmp_path / "folded.csv", ["lnk/../one.png"])
    folded_data = prepare_relational_data(folded, tmp_path, batch_size=1)
    assert folded_data.image_keys == ("a/one.png",)
    assert folded_data.image_paths == (tmp_path / "lnk" / ".." / "one.png",)

    # Two valid internal aliases of one file stay two identities.
    aliases = _write_csv(tmp_path / "aliases.csv", ["a/one.png", "link.png"])
    alias_data = prepare_relational_data(aliases, tmp_path, batch_size=2)
    assert alias_data.image_keys == ("a/one.png", "link.png")

    # A legacy recursive basename match keeps the location it actually opened.
    basename = _write_csv(tmp_path / "basename.csv", ["x.png"])
    basename_data = prepare_relational_data(basename, tmp_path, batch_size=1)
    assert basename_data.image_keys == ("a/x.png",)
    assert basename_data.image_paths == (tmp_path / "a" / "x.png",)


def test_fifo_preparation_content_order_and_relocation(tmp_path):
    _make_png(tmp_path / "one.png", (10, 20, 30))
    _make_png(tmp_path / "two.png", (40, 50, 60))
    csv = _write_csv(tmp_path / "images.csv", ["one.png", "two.png"])
    base = prepare_relational_data(csv, tmp_path, batch_size=2)
    assert len(base.data_fingerprint) == 64
    assert base.data_size_bytes == sum(
        (tmp_path / name).stat().st_size for name in ("one.png", "two.png")
    )

    # Labels and other CSV columns are not part of the training-data identity.
    labeled = _write_csv(
        tmp_path / "labeled.csv", ["one.png", "two.png"], extra_columns=",label"
    )
    assert (
        prepare_relational_data(labeled, tmp_path, batch_size=2).data_fingerprint
        == base.data_fingerprint
    )

    # A relocated root keeps keys, bytes and row order: the digest is stable.
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("one.png", "two.png"):
        (moved / name).write_bytes((tmp_path / name).read_bytes())
    relocated = prepare_relational_data(csv, moved, batch_size=2)
    assert relocated.data_fingerprint == base.data_fingerprint
    assert relocated.image_keys == base.image_keys
    assert all(path.parent == moved for path in relocated.image_paths)

    # Row order is identity: shuffle indices address that order.
    reordered = _write_csv(tmp_path / "reordered.csv", ["two.png", "one.png"])
    assert (
        prepare_relational_data(reordered, tmp_path, batch_size=2).data_fingerprint
        != base.data_fingerprint
    )

    # Renaming (same bytes) and changed content both invalidate the lock.
    _make_png(tmp_path / "three.png", (40, 50, 60))
    (tmp_path / "two.png").unlink()
    renamed = _write_csv(tmp_path / "renamed.csv", ["one.png", "three.png"])
    renamed_fingerprint = prepare_relational_data(
        renamed, tmp_path, batch_size=2
    ).data_fingerprint
    assert renamed_fingerprint != base.data_fingerprint

    _make_png(tmp_path / "three.png", (40, 50, 61))
    changed = prepare_relational_data(renamed, tmp_path, batch_size=2)
    assert changed.data_fingerprint != renamed_fingerprint


def test_fifo_preparation_rejects_invalid_inputs(tmp_path):
    outside = tmp_path / "outside"
    _make_png(outside / "ext.png", (1, 1, 1))
    root = tmp_path / "root"
    _make_png(root / "one.png")
    _make_png(root / "two.png")

    absolute = _write_csv(tmp_path / "absolute.csv", [str(outside / "ext.png")])
    with pytest.raises(ValueError, match="inside the declared image root"):
        prepare_relational_data(absolute, root, batch_size=1)

    (root / "escape.png").symlink_to(outside / "ext.png")
    escaping = _write_csv(tmp_path / "escaping.csv", ["escape.png"])
    with pytest.raises(ValueError, match="inside the declared image root"):
        prepare_relational_data(escaping, root, batch_size=1)

    missing = _write_csv(tmp_path / "missing.csv", ["nope.png"])
    with pytest.raises(ValueError, match="could not read"):
        prepare_relational_data(missing, root, batch_size=1)

    (root / "corrupt.png").write_bytes(b"not an image")
    corrupt = _write_csv(tmp_path / "corrupt.csv", ["corrupt.png"])
    with pytest.raises(ValueError, match="decodable"):
        prepare_relational_data(corrupt, root, batch_size=1)

    duplicated = _write_csv(tmp_path / "duplicated.csv", ["one.png", "./one.png"])
    with pytest.raises(ValueError, match="one CSV row per image identity"):
        prepare_relational_data(duplicated, root, batch_size=1)

    incomplete = _write_csv(tmp_path / "incomplete.csv", ["one.png"])
    with pytest.raises(ValueError, match="complete batch"):
        prepare_relational_data(incomplete, root, batch_size=4)


def test_fifo_preparation_rejects_a_truncated_but_parseable_image(tmp_path):
    """A header check is not a decode check: the training path must open it."""
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buffer, format="JPEG")
    truncated = buffer.getvalue()[:-2]
    # The header still parses, so only a real decode can reject this file.
    with Image.open(io.BytesIO(truncated)) as handle:
        handle.verify()
    (tmp_path / "cut.jpg").write_bytes(truncated)
    _make_png(tmp_path / "fine.png")
    csv = _write_csv(tmp_path / "images.csv", ["cut.jpg", "fine.png"])
    with pytest.raises(ValueError, match="decodable"):
        prepare_relational_data(csv, tmp_path, batch_size=2)


def test_fifo_preparation_deduplicates_in_linear_time(tmp_path, monkeypatch):
    """Membership must not rescan the growing key list."""
    count = 100_000
    paths = [f"img_{index}.png" for index in range(count)]
    monkeypatch.setattr(
        dataset_module,
        "resolve_dataset_image_paths",
        lambda *args, **kwargs: list(paths),
    )
    monkeypatch.setattr(
        dataset_module, "_selected_identity_key", lambda root, path: str(path)
    )

    started = time.monotonic()
    with pytest.raises(ValueError, match="could not read"):
        prepare_relational_data(None, tmp_path, batch_size=2)
    elapsed_unique = time.monotonic() - started
    # The list-membership form needs ~22s for this input; the set form ~0.6s.
    assert elapsed_unique < 8.0, elapsed_unique

    # Duplicates are still rejected, before any image is read.
    duplicated = paths + [paths[0]]
    monkeypatch.setattr(
        dataset_module,
        "resolve_dataset_image_paths",
        lambda *args, **kwargs: list(duplicated),
    )
    started = time.monotonic()
    with pytest.raises(ValueError, match="one CSV row per image identity"):
        prepare_relational_data(None, tmp_path, batch_size=2)
    assert time.monotonic() - started < 8.0


def test_fifo_keyed_batches_preserve_view_rng_and_alignment(tmp_path):
    from torch.utils.data import DataLoader

    for index in range(4):
        _make_png(tmp_path / f"img_{index}.png", (index * 40, 20, 10))
    csv = _write_csv(
        tmp_path / "images.csv",
        [f"img_{index}.png" for index in range(4)],
        extra_columns=",label",
    )
    prepared = prepare_relational_data(csv, tmp_path, batch_size=2)

    common = dict(
        csv_path=csv,
        images_dir=tmp_path,
        global_crop_size=32,
        local_crop_size=16,
        local_crops=2,
    )
    legacy = MultiCropDataset(**common)
    keyed = MultiCropDataset(prepared_relational_data=prepared, **common)
    assert legacy.image_keys is None
    assert keyed.image_keys == prepared.image_keys

    torch.manual_seed(7)
    legacy_views = legacy[0]
    torch.manual_seed(7)
    keyed_sample = keyed[0]
    assert isinstance(legacy_views, list)
    assert set(keyed_sample) == {"views", "image_key"}
    assert keyed_sample["image_key"] == "img_0.png"
    assert len(keyed_sample["views"]) == len(legacy_views)
    for produced, expected in zip(keyed_sample["views"], legacy_views):
        assert torch.equal(produced, expected)
    assert torch.get_rng_state().tolist() != []

    loader = DataLoader(keyed, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    assert set(batch) == {"views", "image_key"}
    assert tuple(batch["image_key"]) == ("img_0.png", "img_1.png")
    assert len(batch["views"]) == len(legacy_views)
    assert all(view.shape[0] == 2 for view in batch["views"])

    worker_loader = DataLoader(keyed, batch_size=2, shuffle=False, num_workers=2)
    worker_batch = next(iter(worker_loader))
    assert set(worker_batch) == {"views", "image_key"}
    assert tuple(worker_batch["image_key"]) == ("img_0.png", "img_1.png")
    assert all(view.shape[0] == 2 for view in worker_batch["views"])


def test_resolve_training_images_keeps_numeric_names_as_text(tmp_path):
    """A bare numeric image reference is identity, not a number (B-1)."""
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "0001.png").write_bytes(b"x")
    manifest = tmp_path / "labels.csv"
    manifest.write_text("image,label\n0001.png,cat\n", encoding="utf-8")

    resolved = dataset_module.resolve_training_images(
        manifest, tmp_path / "images"
    )

    assert [str(ref) for ref in resolved.refs] == ["0001.png"]
