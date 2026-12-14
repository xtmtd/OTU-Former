"""Extract support for the final-CLS encoder product: raw CLS only."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from PIL import Image

from otuformer.constants import FINAL_CLS_ENCODER_FORMAT
from otuformer.downstream.classify.data import Selection, validate_selection
from otuformer.downstream.classify.features import (
    CLS_LAYER,
    extract_final_cls,
    prepare_encoder,
)
from otuformer.embedding.extractor import _load_model, extract_embeddings
from otuformer.vision.checkpoint import FinalCLSEncoder, build_final_cls_payload
from otuformer.vision.model import OTUFormerEncoder

MODEL = "vit_tiny_patch16_224"
SIZE = 32


def _payload():
    encoder = OTUFormerEncoder(
        model_name=MODEL, out_dim=16, pretrained=False, img_size=SIZE
    )
    width = int(encoder.backbone.num_features)
    return build_final_cls_payload(
        encoder,
        config={
            "model_name": MODEL,
            "image_size": SIZE,
            "register_tokens": 0,
            "added_register_tokens": 0,
            "position_identity": {
                "policy": "native-no-op",
                "native_input_hw": [SIZE, SIZE],
                "target_input_hw": [SIZE, SIZE],
                "native_grid_hw": [SIZE // 16, SIZE // 16],
                "target_grid_hw": [SIZE // 16, SIZE // 16],
                "prefix_tokens": 1,
                "prefix_layout": "embedded",
            },
        },
        feature_contract={
            "width": width,
            "image_size": SIZE,
            "layer": CLS_LAYER,
            "eval_transform": "center-crop",
            "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
            "norm": "backbone",
            "l2_normalize": False,
            "use_projector_output": False,
        },
        adaptation={
            "task": "classify",
            "selected_epoch": 3,
            "run_id": "run-1",
            "trainable_blocks": 1,
            "block_names": ["backbone.blocks.11"],
            "source_branch": "final-cls",
            "dtype": "float32",
            "encoder_mode": "eval",
        },
        source={"sha256": "a" * 64, "lineage": {"format": FINAL_CLS_ENCODER_FORMAT}},
    )


def _images(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for index in range(3):
        Image.new("RGB", (SIZE, SIZE), color=(index * 60, 20, 30)).save(
            images / f"img_{index}.jpg"
        )
    return images


def test_final_cls_product_extract_route(tmp_path):
    path = tmp_path / "encoder.pth"
    torch.save(_payload(), path)
    effective: dict = {}
    model, size = _load_model(
        path, MODEL, torch.device("cpu"), use_student=False, effective=effective
    )
    assert isinstance(model, FinalCLSEncoder)
    assert size == SIZE
    assert not hasattr(model, "projector")
    assert effective["checkpoint"]["source_kind"] == "final-cls-encoder"
    assert effective["checkpoint"]["source_key"] == "final-cls"
    with pytest.raises(ValueError, match="one fixed source"):
        _load_model(path, MODEL, torch.device("cpu"), use_student=True)


def test_extract_raw_cls_matches_classify(tmp_path):
    path = tmp_path / "encoder.pth"
    torch.save(_payload(), path)
    images = _images(tmp_path)
    frame = extract_embeddings(
        path, images, model_name=MODEL, device="cpu", token_mode="cls"
    )
    frame = frame.sort_values("id").reset_index(drop=True)

    csv = tmp_path / "rows.csv"
    pd.DataFrame({"image": [f"img_{i}.jpg" for i in range(3)]}).to_csv(
        csv, index=False
    )
    selection: Selection = validate_selection(csv, role="input", image_root=images)
    prepared = prepare_encoder(
        path,
        branch="teacher",
        eval_transform="center-crop",
        model_name=MODEL,
        image_size=None,
    )
    batch = extract_final_cls(
        path,
        selection,
        branch="teacher",
        device="cpu",
        batch_size=3,
        prepared=prepared,
        progress=False,
    )
    assert batch.identity.source_kind == "final-cls-encoder"
    assert batch.identity.branch == "final-cls"
    ordered = frame.set_index("id").loc[list(batch.selection.ids)]
    dims = [column for column in ordered.columns if str(column).startswith("dim_")]
    extracted = ordered[dims].to_numpy(dtype=float)
    assert extracted.shape == batch.table.matrix.shape
    # Raw final CLS: identical images, identical deterministic preprocessing.
    assert abs(extracted - batch.table.matrix).max() < 1e-5


def test_unsupported_extract_modes_are_rejected(tmp_path):
    path = tmp_path / "encoder.pth"
    torch.save(_payload(), path)
    images = _images(tmp_path)
    with pytest.raises(ValueError, match="raw final CLS"):
        extract_embeddings(
            path, images, model_name=MODEL, device="cpu", use_projector_output=True
        )


def test_extract_rejects_a_conflicting_preprocessing_request(tmp_path):
    path = tmp_path / "encoder.pth"
    torch.save(_payload(), path)
    images = _images(tmp_path)
    with pytest.raises(ValueError, match="records the preprocessing"):
        extract_embeddings(
            path,
            images,
            model_name=MODEL,
            device="cpu",
            eval_transform="whole-specimen-pad",
        )
