"""Shared helpers extracted from `segment_cli` tests."""

from __future__ import annotations

from __future__ import annotations
from pathlib import Path
import pytest
from typer.testing import CliRunner
from otuformer.cli.main import app
from tests.downstream.segment.support.fixtures import (
    annotation,
    coco_source,
    image_entry,
    polygon,
    write_csv,
    write_image,
    write_json,
)


def _invoke(argv):
    import re
    result = RUNNER.invoke(app, argv, terminal_width=160, color=False)
    for name in ("stdout_bytes", "stderr_bytes", "output_bytes"):
        value = getattr(result, name, None)
        if value is not None:
            setattr(result, name, re.sub(rb"\x1b\[[0-9;]*m", b"", value))
    return result



def _cache_and_truth(tmp_path):
    from otuformer.spatial.extractor import extract_spatial, prepare_spatial_request
    from tests.spatial.support.helpers import base_values, write_checkpoint

    images = tmp_path / "images"
    entries, annotations = [], []
    for index, name in enumerate(("a.png", "b.png")):
        write_image(images / name, size=(48, 40), color=(20 + index, 40, 60))
        entries.append(image_entry(index + 1, name, 48, 40))
        annotations.append(
            annotation(
                index + 1,
                index + 1,
                7,
                [polygon(4, 4, 24, 36)],
                bbox=(4, 4, 20, 32),
                area=640.0,
            )
        )
    coco = write_json(tmp_path / "coco.json", coco_source(entries, annotations))
    checkpoint = write_checkpoint(tmp_path / "model.pt", image_size=32)
    request = prepare_spatial_request(
        base_values(tmp_path, checkpoint=str(checkpoint), input_images_dir=str(images)),
        explicit_options=frozenset(),
    )
    try:
        result = extract_spatial(request)
    finally:
        request.close()
    assert result["status"] == "completed"
    train = write_csv(
        tmp_path / "train.csv", ["image", "annotation_status"], [["a.png", "complete"]]
    )
    val = write_csv(
        tmp_path / "val.csv", ["image", "annotation_status"], [["b.png", "complete"]]
    )
    return Path(result["out_dir"]), coco, train, val


RUNNER = CliRunner()

