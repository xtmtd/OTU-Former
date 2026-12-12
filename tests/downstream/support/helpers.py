"""Shared downstream test helpers."""

from __future__ import annotations

import csv
import json
import hashlib
from pathlib import Path

import numpy as np

from otuformer.downstream.classify.data import validate_selection
from otuformer.downstream.classify.features import build_feature_table
from otuformer.downstream.classify.head import CFG_DEFAULT_LEARNING_RATE, CFG_DEFAULT_MAX_EPOCHS, CFG_DEFAULT_WEIGHT_DECAY
from tests.support.downstream import CENTRES


def feature(path, sample, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'id,dim_0,dim_1\n{sample},1,2\n')
    checkpoint = hashlib.sha256(checkpoint.encode()).hexdigest()
    record = {'command': 'extract', 'artifacts': [{'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}],
              'effective': {'checkpoint': {'source_key': 'teacher', 'model_name': 'tiny'}, 'input_size': 224,
                            'preprocessing': {'eval_transform': 'center-crop'}, 'feature_output': 'backbone_cls_token',
                            'input_normalization': {'mean': [0.5], 'std': [0.5]},
                            'vector_normalization': {'status': 'none'}, 'feature_chain': {'token_mode': 'cls', 'ops': ['cls_token_index_0'], 'input_dim': 2, 'output_dim': 2},
                            'backbone_output_norm': {'status': 'applied'}},
              'requested': {'checkpoint': 'ssl.pth'}, 'used_files': [{'path': 'ssl.pth', 'sha256': checkpoint}]}
    (path.parent / 'run_provenance.json').write_text(json.dumps(record))
    return path

def table(vectors, ids, path: Path):
    return build_feature_table(np.asarray(vectors, dtype=np.float64), list(ids), path)

def selection_with(path: Path, rows, role: str, group_column: str | None = None):
    import csv

    width = max(len(row) for row in rows)
    header = ["image", "label"] + ([group_column] if group_column else [])
    header = header[:width] if width < len(header) else header
    padded = [list(row) + [""] * (len(header) - len(row)) for row in rows]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(padded)
    return validate_selection(path, role=role, group_column=group_column)

def separable(rows_per_class: int = 6, jitter: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels: list[str] = []
    vectors: list[list[float]] = []
    for label, centre in CENTRES.items():
        for _ in range(rows_per_class):
            labels.append(label)
            vectors.append(
                [
                    centre[0] + rng.normal(0, jitter),
                    centre[1] + rng.normal(0, jitter),
                ]
            )
    return np.asarray(vectors, dtype=np.float64), labels

SETTINGS = {
    "max_epochs": CFG_DEFAULT_MAX_EPOCHS,
    "learning_rate": CFG_DEFAULT_LEARNING_RATE,
    "weight_decay": CFG_DEFAULT_WEIGHT_DECAY,
    "seed": 0,
}
