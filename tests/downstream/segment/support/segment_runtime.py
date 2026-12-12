"""Shared helpers extracted from `segment_runtime` tests."""

from __future__ import annotations

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from otuformer.downstream.segment.artifacts import (
    PredictionWriter,
    open_predictions,
    write_product_manifest,
)
from otuformer.downstream.segment.inputs import SegmentInputError
from otuformer.downstream.segment.records import (
    ClassSchema,
    ImagePrediction,
    MaskObject,
)
from otuformer.downstream.segment.runtime import (
    run_discover,
    run_evaluate,
    run_predict,
    run_train,
)
from tests.downstream.segment.support.fixtures import write_csv, write_void
from tests.downstream.segment.support.segment_cli import _cache_and_truth


def _train_request(tmp_path, cache, coco, train, val, **overrides):
    request = {
        "out_dir": tmp_path / "fit",
        "overwrite": False,
        "spatial_input": cache,
        "checkpoint": None,
        "train_data": train,
        "val_data": val,
        "coco_instances": coco,
        "annotations_complete": True,
        "categories": ("Head",),
        "max_epochs": 1,
        "batch_size": 1,
        "save_every_epochs": 1,
        "learning_rate": 1e-2,
        "weight_decay": 0.0,
        "seed": 7,
        "early_stopping_patience": None,
        "lr_schedule": "constant",
        "warmup_epochs": 0.0,
        "long_tail": "none",
        "augmentation": "none",
        "group_column": None,
        "feature_branch": "teacher",
        "feature_layers": None,
        "feature_norm": "backbone",
        "extract_size": "auto",
        "input_bbox_format": "xywh",
        "input_images_dir": None,
        "device": "cpu",
        "num_workers": 0,
        "cpus": 1,
    }
    request.update(overrides)
    return request



def _train_once(tmp_path, cache, coco, train, val, **overrides):
    outcome = run_train(_train_request(tmp_path, cache, coco, train, val, **overrides))
    assert outcome.status == "complete"
    return outcome

