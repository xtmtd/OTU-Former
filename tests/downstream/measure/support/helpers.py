"""Shared measure test helpers.

Extracted from the measure test modules so no test imports another ``test_*``
module; behaviour is unchanged.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from otuformer.downstream.measure.inputs import prepare_measure
from otuformer.downstream.measure.records import MeasureOptions, ObjectRef, SectionProfile
from otuformer.downstream.measure.runtime import measure_object, run_measure

from tests.downstream.measure.support.fixtures import write_mask

def mask_run(tmp_path, masks: Path, name: str, **kwargs):
    options = MeasureOptions(mask_dir=masks, out_dir=tmp_path / name, **kwargs)
    prepared = prepare_measure(options, requested={"name": name})
    return prepared

def run(prepared, name: str = "run"):
    return run_measure(
        prepared, command_line="otuformer downstream measure", requested_settings={}, effective_settings={}
    )

def two_mask_dir(tmp_path) -> Path:
    """RGBA cutouts with binary alpha: the default --mask-kind."""
    masks = tmp_path / "masks"
    first = np.zeros((6, 10, 4), dtype=np.uint8)
    first[1:5, 1:9, 3] = 255
    write_mask(masks / "a.png", first)
    second = np.zeros((8, 8, 4), dtype=np.uint8)
    second[2:6, 2:6, 3] = 255
    write_mask(masks / "b.png", second)
    return masks

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def make_ref() -> ObjectRef:
    return ObjectRef(
        object_key='["mask","m.png","label",1]',
        image_key="m.png",
        source_id="mask",
        category_id=None,
        category_name=None,
        annotation_id=None,
        label_id=1,
        iscrowd=None,
        score=None,
        geometry_sha256="0" * 64,
        payload={"mask_kind": "binary", "relative_path": "m.png"},
    )

def options(**kwargs) -> MeasureOptions:
    return MeasureOptions(
        mask_dir=Path("/tmp/masks"), out_dir=Path("/tmp/out"), **kwargs
    )

def fragmented_mask() -> np.ndarray:
    """Two blocks split by one empty row: sampled sections include an empty one."""
    mask = np.zeros((6, 12), dtype=bool)
    mask[0:2, 2:10] = True
    mask[3:5, 2:10] = True
    return mask

def measure(mask, **kwargs):
    return measure_object(make_ref(), mask, kwargs.pop("options", options()), **kwargs)

def figure_texts(figure) -> str:
    return " ".join(item.get_text() for item in figure.texts) + " " + " ".join(
        text.get_text() for axis in figure.axes for text in axis.texts
    )

def profile_of(
    values, *, offsets=None, support_span=200.0, step=1.0, axis_id=1
) -> SectionProfile:
    values = np.asarray(values, dtype=np.float64)
    if offsets is None:
        offsets = np.arange(values.size, dtype=np.float64) * step
    return SectionProfile(
        axis_id=axis_id,
        offsets_px=np.asarray(offsets, dtype=np.float64),
        intervals_px=tuple(np.empty((0, 2)) for _ in values),
        outer_span_px=values,
        occupied_length_px=np.where(np.isfinite(values), values, np.nan),
        longest_interval_length_px=values.copy(),
        section_length_px=values.copy(),
        endpoints_xy=np.full((values.size, 2, 2), np.nan),
        support_span_px=support_span,
        support_lower_px=float(offsets[0]) if len(offsets) else 0.,
        support_upper_px=(float(offsets[0]) if len(offsets) else 0.) + support_span,
        step_px=step,
    )

def scalar_codes(mask, frame):
    """Independent scalar slab intersections of each square at each centre."""
    coords = np.argwhere(mask)
    result = np.zeros(mask.shape, np.uint8)
    for row, col in coords:
        chosen = []
        point = np.array([col+.5, row+.5])
        for a in range(2):
            u, v = frame.vectors_xy[a], frame.vectors_xy[1-a]
            parts = []
            for r, c in coords:
                lo, hi = -np.inf, np.inf
                for axis, base in enumerate((c, r)):
                    if u[axis] == 0:
                        if not base <= point[axis] < base+1:
                            lo, hi = 1., 0.
                            break
                    else:
                        ends = sorted(((base-point[axis])/u[axis], (base+1-point[axis])/u[axis]))
                        lo, hi = max(lo, ends[0]), min(hi, ends[1])
                if hi > lo:
                    parts.append((lo, hi))
            merged=[]
            for lo,hi in sorted(parts):
                if merged and lo <= merged[-1][1] + 1e-9:
                    merged[-1][1]=max(hi,merged[-1][1])
                else: merged.append([lo,hi])
            winner=max(merged,key=lambda t:t[1]-t[0])
            chosen.append(winner[0] <= 0 <= winner[1])
        result[row,col] = 1 if all(chosen) else 2 if chosen[0] else 3 if chosen[1] else 4
    return result
