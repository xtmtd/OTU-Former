"""Tiny deterministic downstream fixtures.

Everything the six ``otuformer downstream classify`` leaves need for a
software-contract test lives here and is generated into ``tmp_path`` at call
time, so the repository carries no image or checkpoint payloads. The
Lucaninae-v2 benchmark data is never used for acceptance.

Layout produced by :func:`write_downstream_fixture`::

    <root>/images/                  flat PNG root, ids equal the file names
    <root>/train.csv                image,label,group
    <root>/val.csv                  image,label,group
    <root>/test.csv                 image,label,group
    <root>/query.csv                image,(label),group
    <root>/train.dims.csv           id,dim_0,dim_1  (separable features)
    <root>/val.dims.csv             id,dim_0,dim_1
    <root>/test.dims.csv            id,dim_0,dim_1
    <root>/train.sample.csv         id,sample,dim_0,dim_1  (sample == label trap)
    <root>/tiny.ckpt                vit_tiny_patch16_224 at img_size 32

The three species are ``alpha``, ``beta`` and ``gamma``; every known split
covers all three so a closed-set protocol has a defined class vocabulary.
"""

from __future__ import annotations

import csv
from pathlib import Path

SIZE = 32
CHECKPOINT_NAME = "tiny.ckpt"

#: Species -> (train ids, known-test id) so every split covers the vocabulary.
SPECIES = {
    "alpha": (("a001", "a002", "a003"), "a004"),
    "beta": (("b001", "b002", "b003"), "b004"),
    "gamma": (("g001", "g002", "g003"), "g004"),
}

#: Hand-chosen separable feature centres so a linear head separates them.
CENTRES = {
    "alpha": (1.0, 0.0),
    "beta": (0.0, 1.0),
    "gamma": (-1.0, -1.0),
}

#: Validation ids per species: the second train id is reused as a separate row.
VAL_IDS = {"alpha": "a005", "beta": "b005", "gamma": "g005"}

#: Specimen groups: two specimens per species, several images per specimen.
GROUP_OF = {
    "a001": "spec_a1",
    "a002": "spec_a1",
    "a003": "spec_a2",
    "a004": "spec_a2",
    "a005": "spec_a3",
    "b001": "spec_b1",
    "b002": "spec_b1",
    "b003": "spec_b2",
    "b004": "spec_b2",
    "b005": "spec_b3",
    "g001": "spec_g1",
    "g002": "spec_g1",
    "g003": "spec_g2",
    "g004": "spec_g2",
    "g005": "spec_g3",
}


def _write_png(path: Path, color: tuple[int, int, int]) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 40), color).save(path)
    return path


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _sample_id(name: str) -> str:
    return name


def write_downstream_fixture(root: Path) -> dict[str, Path]:
    """Materialise the fixture set under ``root`` and return its paths."""
    images = root / "images"
    colours = {"alpha": (200, 40, 40), "beta": (40, 200, 40), "gamma": (40, 40, 200)}
    rows: dict[str, list[list[str]]] = {"train": [], "val": [], "test": []}
    for species, (train_ids, test_id) in SPECIES.items():
        for index, sample in enumerate(train_ids):
            name = f"{sample}.png"
            _write_png(images / name, colours[species])
            rows["train"].append([name, species, GROUP_OF[sample]])
        for split, sample in (("val", VAL_IDS[species]), ("test", test_id)):
            name = f"{sample}.png"
            _write_png(images / name, colours[species])
            rows[split].append([name, species, GROUP_OF[sample]])

    header = ["image", "label", "group"]
    paths = {
        split: _write_csv(root / f"{split}.csv", header, split_rows)
        for split, split_rows in rows.items()
    }
    # A query selection without labels; retrieval/kNN accept it.
    query_rows = [[row[0], row[2]] for row in rows["test"]]
    paths["query"] = _write_csv(root / "query.csv", ["image", "group"], query_rows)

    feature_paths = {}
    for split, split_rows in rows.items():
        body = []
        for index, (image, label, _group) in enumerate(split_rows):
            centre = CENTRES[label]
            jitter = 0.1 * index
            body.append(
                [
                    _sample_id(image),
                    f"{centre[0] + jitter:.4f}",
                    f"{centre[1] - jitter:.4f}",
                ]
            )
        feature_paths[split] = _write_csv(
            root / f"{split}.dims.csv", ["id", "dim_0", "dim_1"], body
        )
    paths.update({f"{name}_features": path for name, path in feature_paths.items()})

    # ``sample`` carries the species label on purpose: it must never be used as
    # an ID, a label or an implicit specimen group.
    sample_body = []
    for split_rows in rows.values():
        for image, label, _group in split_rows:
            centre = CENTRES[label]
            sample_body.append([_sample_id(image), label, f"{centre[0]}", f"{centre[1]}"])
    paths["sample_table"] = _write_csv(
        root / "train.sample.csv", ["id", "sample", "dim_0", "dim_1"], sample_body
    )

    paths["images"] = images
    paths["checkpoint"] = write_tiny_checkpoint(root / CHECKPOINT_NAME)
    return paths


def write_tiny_checkpoint(path: Path, *, out_dim: int = 8, size: int = SIZE) -> Path:
    """A supported ``vit_tiny_patch16_224`` checkpoint at ``img_size=32``."""
    import torch

    from otuformer.training.model import OTUFormerEncoder

    model = OTUFormerEncoder(
        model_name="vit_tiny_patch16_224",
        out_dim=out_dim,
        pretrained=False,
        img_size=size,
    )
    state = {
        "model_state_dict": model.state_dict(),
        "config": {"model_name": "vit_tiny_patch16_224", "out_dim": out_dim},
        "args": {"global_crop_size": size},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


def feature_rows(path: Path):
    """Read a feature table as ``(ids, records)`` for assertions."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)