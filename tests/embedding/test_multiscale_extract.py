"""Identity-bound multi-scale descriptor extraction contracts."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from otuformer.embedding.extractor import _extract_embeddings_result, extract_embeddings
from otuformer.training.dataset import build_eval_transform
from otuformer.vision.global_multiscale import mean_l2_descriptors
from tests.embedding.test_extractor import make_images, make_legacy_checkpoint
from tests.embedding.test_final_cls_extract import _images, _payload


def _columns(frame):
    return [name for name in frame.columns if name.startswith("dim_")]


def _expected(base, extra, columns):
    return mean_l2_descriptors(
        [
            torch.from_numpy(base.frame[columns].to_numpy(copy=True)),
            torch.from_numpy(extra.frame[columns].to_numpy(copy=True)),
        ]
    ).numpy()


def test_multiscale_embedding_equals_mean_l2_of_separate_views(tmp_path):
    images = tmp_path / "images"
    make_images(images, 2)
    checkpoint = make_legacy_checkpoint(tmp_path, global_crop_size=32)
    result = _extract_embeddings_result(
        checkpoint,
        images,
        extract_size=32,
        tta_scales=(64,),
        device="cpu",
        batch_size=2,
    )
    base = _extract_embeddings_result(
        checkpoint, images, extract_size=32, device="cpu", batch_size=2
    )
    extra = _extract_embeddings_result(
        checkpoint, images, extract_size=64, device="cpu", batch_size=2
    )
    columns = _columns(result.frame)
    expected = _expected(base, extra, columns)
    np.testing.assert_allclose(result.frame[columns].to_numpy(), expected, atol=1e-7)
    assert result.effective["inference_recipe"] == {
        "kind": "descriptor",
        "base_size": 32,
        "sizes": [32, 64],
        "reduction": "mean-l2",
        "eval_transform": "center-crop",
    }
    assert result.effective["requested"]["tta_scales"] == [64]
    frame = extract_embeddings(
        checkpoint,
        images,
        extract_size=32,
        tta_scales=(64,),
        device="cpu",
        batch_size=2,
    )
    np.testing.assert_allclose(
        frame[_columns(frame)].to_numpy(), result.frame[columns].to_numpy(), atol=1e-7
    )


def test_multiscale_rejects_invalid_sizes_and_onnx_before_model(tmp_path):
    images = tmp_path / "images"
    make_images(images, 1)
    checkpoint = make_legacy_checkpoint(tmp_path, global_crop_size=32)
    with pytest.raises(ValueError, match="duplicate inference scale size"):
        _extract_embeddings_result(
            checkpoint, images, extract_size=32, tta_scales=(32,), device="cpu"
        )
    with pytest.raises(ValueError, match="divisible"):
        _extract_embeddings_result(
            checkpoint, images, extract_size=32, tta_scales=(33,), device="cpu"
        )
    with pytest.raises(ValueError, match="positive integer"):
        _extract_embeddings_result(
            checkpoint, images, extract_size=32, tta_scales=(True,), device="cpu"
        )
    with pytest.raises(ValueError, match="ONNX"):
        _extract_embeddings_result(
            checkpoint,
            images,
            tta_scales=(64,),
            onnx_path=tmp_path / "graph.onnx",
            device="cpu",
        )


def test_final_cls_multiscale_uses_separate_image_views(tmp_path):
    checkpoint = tmp_path / "encoder.pth"
    torch.save(_payload(), checkpoint)
    images = _images(tmp_path)
    result = _extract_embeddings_result(
        checkpoint, images, tta_scales=(64,), device="cpu", batch_size=2
    )
    base = _extract_embeddings_result(checkpoint, images, device="cpu", batch_size=2)
    extra = _extract_embeddings_result(
        checkpoint, images, extract_size=64, device="cpu", batch_size=2
    )
    columns = _columns(result.frame)
    np.testing.assert_allclose(
        result.frame[columns].to_numpy(), _expected(base, extra, columns), atol=1e-7
    )
    assert result.effective["inference_recipe"]["sizes"] == [32, 64]


def test_final_cls_tta_rejects_projector_before_return(tmp_path):
    checkpoint = tmp_path / "encoder.pth"
    torch.save(_payload(), checkpoint)
    images = _images(tmp_path)
    with pytest.raises(ValueError, match="final-CLS encoder product"):
        _extract_embeddings_result(
            checkpoint,
            images,
            tta_scales=(64,),
            use_projector_output=True,
            device="cpu",
        )


def test_cli_rejects_final_cls_projector_tta_before_overwrite(tmp_path):
    checkpoint = tmp_path / "encoder.pth"
    torch.save(_payload(), checkpoint)
    images = _images(tmp_path)
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    prior = out_dir / "prior.txt"
    prior.write_text("keep", encoding="utf-8")
    result = subprocess.run(
        [
            "otuformer", "extract",
            "--checkpoint", str(checkpoint),
            "--input-images-dir", str(images),
            "--tta-scales", "64",
            "--use-projector-output",
            "--out-dir", str(out_dir),
            "--overwrite",
            "--device", "cpu",
            "--num-workers", "0",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "final-CLS encoder product" in (result.stderr + result.stdout)
    assert prior.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("protocol", ["center-crop", "whole-specimen-pad"])
def test_each_view_rebuilds_named_transform_from_source(tmp_path, monkeypatch, protocol):
    images = tmp_path / "images"
    images.mkdir()
    source = Image.new("RGB", (53, 31), (17, 29, 41))
    draw = ImageDraw.Draw(source)
    draw.rectangle((0, 0, 13, 7), fill=(220, 20, 30))
    draw.rectangle((39, 0, 52, 10), fill=(20, 210, 40))
    draw.rectangle((0, 23, 8, 30), fill=(30, 50, 220))
    draw.rectangle((21, 9, 34, 21), fill=(230, 220, 50))
    draw.rectangle((43, 22, 52, 30), fill=(80, 220, 230))
    source.save(images / "odd.png")
    checkpoint = make_legacy_checkpoint(tmp_path, global_crop_size=32)
    from timm.models.vision_transformer import VisionTransformer

    original_forward = VisionTransformer.forward_features
    captured = []

    def recording_forward(self, value):
        captured.append(value.detach().cpu().clone())
        return original_forward(self, value)

    monkeypatch.setattr(VisionTransformer, "forward_features", recording_forward)
    result = _extract_embeddings_result(
        checkpoint,
        images,
        extract_size=32,
        tta_scales=(48,),
        eval_transform=protocol,
        device="cpu",
        batch_size=1,
    )
    assert result.effective["inference_recipe"]["eval_transform"] == protocol
    assert captured
    by_width = {}
    for batch in captured:
        assert batch.shape[0] == 1 and batch.shape[-1] == batch.shape[-2]
        by_width[int(batch.shape[-1])] = batch
    assert set(by_width) == {32, 48}
    for size in (32, 48):
        expected = build_eval_transform(protocol, size)(source).unsqueeze(0)
        torch.testing.assert_close(by_width[size], expected, atol=1e-6, rtol=1e-6)


def test_metric_projector_multiscale_matches_separate_views(tmp_path):
    images = tmp_path / "images"
    make_images(images, 1)
    checkpoint = make_legacy_checkpoint(tmp_path, global_crop_size=32)
    base = _extract_embeddings_result(
        checkpoint,
        images,
        extract_size=32,
        use_projector_output=True,
        device="cpu",
        batch_size=1,
    )
    extra = _extract_embeddings_result(
        checkpoint,
        images,
        extract_size=64,
        use_projector_output=True,
        device="cpu",
        batch_size=1,
    )
    result = _extract_embeddings_result(
        checkpoint,
        images,
        extract_size=32,
        tta_scales=(64,),
        use_projector_output=True,
        device="cpu",
        batch_size=1,
    )
    columns = _columns(result.frame)
    np.testing.assert_allclose(
        result.frame[columns].to_numpy(), _expected(base, extra, columns), atol=1e-7
    )
