"""Shared helpers extracted from `segment_training_review` tests."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from copy import deepcopy
import pytest
import torch
import otuformer.downstream.segment.head as training
from otuformer.downstream.segment.features import set_tuned_blocks, tuned_blocks_state
from otuformer.downstream.segment.inputs import load_supervision
from otuformer.downstream.segment.snapshots import lr_at
from tests.downstream.segment.support.segment_head import _FakeSource, _training_fixture


def _fit_inputs(tmp_path):
    root, coco, train, val = _training_fixture(
        tmp_path, train_images=("a.png",), val_images=("b.png",), coco_size=(32, 32)
    )
    return (
        load_supervision(train, coco_instances=coco, image_root=root),
        load_supervision(val, coco_instances=coco, image_root=root),
    )

