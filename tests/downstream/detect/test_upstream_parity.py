"""Pinned cached-source fixture checks for positions, RPE and box updates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from otuformer.downstream.detect.decoder import DecoderLayer, refine_boxes_pixels
from otuformer.downstream.detect.positions import query_positions


def test_upstream_fixture_provenance():
    root = Path("tests/fixtures/detection")
    provenance = json.loads((root / "provenance.json").read_text())
    sources = provenance["pinned_sources"]
    assert sources["dinov3_commit"] == "6876159a11b4df116f30f667f8c9888617df0751"
    assert sources["lightlytrain_commit"] == "a28369e88a866380ef8ed2df6501be247583d512"
    assert sources["plain_detr_commit"] == "6ad930bb85f5d10417ebe979780132a9a466a8e0"
    assert provenance["settings"]["decoder_rpe_type"] == "linear"
    assert provenance["settings"]["reparam"] is True
    assert provenance["tolerances"] == {"atol": 1e-5, "rtol": 1e-4}
    payload = (root / "upstream_expected.npz").read_bytes()
    assert provenance["checksums"]["upstream_expected.npz"] == hashlib.sha256(payload).hexdigest()
    with np.load(root / "upstream_expected.npz") as data:
        assert {
            "pos_boxes_px", "pos_trans_weight", "pos_trans_bias",
            "pos_norm_weight", "pos_norm_bias", "expected_query_pos",
            "rpe_boxes_px", "rpe_key_centres", "expected_rpe_bias",
            "box_proposals_px", "box_deltas", "expected_box_cxcywh",
        } <= set(data.files)


def test_pinned_query_positions_rpe_and_box_clipping_match_upstream():
    with np.load(Path("tests/fixtures/detection/upstream_expected.npz")) as data:
        pos_trans = nn.Linear(16, 16)
        pos_norm = nn.LayerNorm(16)
        with torch.no_grad():
            pos_trans.weight.copy_(torch.from_numpy(data["pos_trans_weight"]))
            pos_trans.bias.copy_(torch.from_numpy(data["pos_trans_bias"]))
            pos_norm.weight.copy_(torch.from_numpy(data["pos_norm_weight"]))
            pos_norm.bias.copy_(torch.from_numpy(data["pos_norm_bias"]))
        boxes = torch.from_numpy(data["pos_boxes_px"])
        actual_query = query_positions(
            boxes[0], pos_trans=pos_trans, pos_trans_norm=pos_norm
        )
        torch.testing.assert_close(
            actual_query,
            torch.from_numpy(data["expected_query_pos"][0]),
            atol=1e-5,
            rtol=1e-4,
        )

        layer = DecoderLayer(
            hidden_dim=8, heads=2, ffn_dim=16, rpe_hidden_dim=4
        )
        with torch.no_grad():
            layer.rpe_x[0].weight.copy_(torch.from_numpy(data["rpe_x_w0"]))
            layer.rpe_x[0].bias.copy_(torch.from_numpy(data["rpe_x_b0"]))
            layer.rpe_x[2].weight.copy_(torch.from_numpy(data["rpe_x_w2"]))
            layer.rpe_y[0].weight.copy_(torch.from_numpy(data["rpe_y_w0"]))
            layer.rpe_y[0].bias.copy_(torch.from_numpy(data["rpe_y_b0"]))
            layer.rpe_y[2].weight.copy_(torch.from_numpy(data["rpe_y_w2"]))
        actual_rpe = layer.rpe_bias(
            torch.from_numpy(data["rpe_boxes_px"]),
            torch.from_numpy(data["rpe_key_centres"]),
        )
        torch.testing.assert_close(
            actual_rpe,
            torch.from_numpy(data["expected_rpe_bias"]),
            atol=1e-5,
            rtol=1e-4,
        )

        actual_boxes = refine_boxes_pixels(
            torch.from_numpy(data["box_proposals_px"]),
            torch.from_numpy(data["box_deltas"]),
            view_wh=(100, 100),
        )
        torch.testing.assert_close(
            actual_boxes,
            torch.from_numpy(data["expected_box_cxcywh"]),
            atol=1e-5,
            rtol=1e-4,
        )
