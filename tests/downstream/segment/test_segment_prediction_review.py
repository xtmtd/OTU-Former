"""Prediction review regression through the public CLI and real preflight."""

import pytest
import torch
from PIL import Image

from otuformer.downstream.segment.features import prepare_source
from otuformer.downstream.segment.head import HEAD_FORMAT, _make_head
from otuformer.downstream.segment.prediction import smallest_tile_within_budget, total_windows
from otuformer.downstream.segment.records import ClassSchema
from tests.downstream.segment.support.segment_cli import _invoke
from tests.spatial.support.helpers import write_checkpoint


@pytest.mark.parametrize("scales, error", [
    ((48, 64), "9075"), ((32, 48), "repeat"), ((48, 48), "repeat"),
    ((40, 48), "divisible"),
])
def test_cli_refuses_invalid_tta_without_touching_existing_output(tmp_path, monkeypatch, scales, error):
    import otuformer.downstream.segment.prediction as prediction

    def unexpected_inference(*args, **kwargs):
        raise AssertionError("over-budget inference must never start")

    monkeypatch.setattr(prediction, "predict_semantic", unexpected_inference)
    checkpoint = write_checkpoint(tmp_path / "checkpoint.pth")
    with prepare_source(checkpoint=checkpoint, device="cpu", purpose="semantic") as source:
        identity = dict(source.identity)
    from tests.downstream.segment.support.segment_formats import make_model_payload

    path = tmp_path / "head.pth"
    torch.save(
        make_model_payload(
            schema=ClassSchema.build(("Head",), (7,)),
            feature=identity,
            arch="linear",
            upsample=1,
        ),
        path,
    )
    import otuformer.downstream.segment.features as features

    opened = []

    def tracked_source(**kwargs):
        opened.append(kwargs.get("extract_size"))
        return prepare_source(**kwargs)

    monkeypatch.setattr(features, "prepare_source", tracked_source)
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (110, 110)).save(images / "a.png")
    # 3025 windows at each of three scales: individually legal, total 9075.
    assert total_windows(110, 110, tile_size=2, overlap=0.0, scale_count=3) == 9075
    out = tmp_path / "prediction"
    out.mkdir()
    (out / "keep.bin").write_bytes(b"existing output")
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    result = _invoke([
        "downstream", "segment", "semantic", "predict", "--head", str(path),
        "--checkpoint", str(checkpoint), "--input-images-dir", str(images),
        "--out-dir", str(out), "--overwrite", "--device", "cpu", "--cpus", "1",
        "--inference-mode", "sliding", "--tile-size", "2", "--tile-overlap", "0",
        "--tta-scales", str(scales[0]), "--tta-scales", str(scales[1]),
    ])
    assert result.exit_code != 0
    assert error in result.output
    if error == "9075":
        assert "8192" in result.output
        suggestion = smallest_tile_within_budget(110, 110, overlap=0.0, scale_count=3, start=2)
        assert f"--tile-size {suggestion}" in result.output
    else:
        assert len(opened) <= 1  # no additional encoder was opened
    after = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before
