"""Region request resolution, selection, source reuse and reference sampling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from otuformer.downstream.segment.region_discovery.inputs import (
    RegionInputError,
    load_region_rows,
    resolve_region_request,
    sample_reference_rows,
)
from tests.downstream.segment.support.segment_regions import make_rows


def _fixture(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    checkpoint = tmp_path / "ssl.pth"
    checkpoint.write_bytes(b"checkpoint")
    spatial = tmp_path / "spatial"
    spatial.mkdir()
    reference = tmp_path / "reference.csv"
    reference.write_text("image\na.png\n", encoding="utf-8")
    prototypes = tmp_path / "prototypes.npz"
    prototypes.write_bytes(b"prototypes")
    selection = tmp_path / "selection.csv"
    selection.write_text("image\na.png\n", encoding="utf-8")
    foreground = tmp_path / "foreground.json"
    foreground.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "Head"}],
                "images": [],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )
    truth = tmp_path / "truth.csv"
    truth.write_text("image\na.png\n", encoding="utf-8")
    coco = tmp_path / "coco.json"
    coco.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "Head"}],
                "images": [],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )
    return {
        "images": images,
        "checkpoint": checkpoint,
        "spatial": spatial,
        "reference": reference,
        "prototypes": prototypes,
        "selection": selection,
        "foreground": foreground,
        "truth": truth,
        "coco": coco,
    }


def _base(fixtures, **overrides):
    values = {
        "out_dir": fixtures["images"].parent / "out",
        "checkpoint": fixtures["checkpoint"],
        "input_images_dir": fixtures["images"],
    }
    values.update(overrides)
    return values


def _resolve(fixtures, explicit=frozenset(), **overrides):
    return resolve_region_request(_base(fixtures, **overrides), explicit)


def test_offline_mode_requires_truth_and_rejects_producer_options(tmp_path):
    fixtures = _fixture(tmp_path)
    predictions = tmp_path / "product"
    predictions.mkdir()
    out = tmp_path / "eval"
    request = resolve_region_request(
        {
            "out_dir": out,
            "predictions": predictions,
            "truth_data": fixtures["truth"],
            "coco_instances": fixtures["coco"],
        },
        frozenset({"predictions"}),
    )
    assert request.predictions == predictions
    assert request.truth_data == fixtures["truth"]
    assert request.coco_instances == fixtures["coco"]
    assert request.method == "patch" and request.k == 8
    assert request.coco_representation == "both"
    assert request.checkpoint is None and request.spatial_input is None
    assert not out.exists()

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {
                "out_dir": out,
                "predictions": predictions,
                "truth_data": fixtures["truth"],
                "coco_instances": fixtures["coco"],
                "resume": True,
            },
            frozenset({"predictions", "resume"}),
        )
    assert exc.value.code == "inactive_option"

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {"out_dir": out, "predictions": predictions},
            frozenset({"predictions"}),
        )
    assert exc.value.code == "missing_truth"

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {
                "out_dir": out,
                "predictions": predictions,
                "truth_data": fixtures["truth"],
                "coco_instances": fixtures["coco"],
                "checkpoint": fixtures["checkpoint"],
            },
            frozenset({"predictions"}),
        )
    assert exc.value.code == "inactive_option"
    assert "checkpoint" in str(exc.value)

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {
                "out_dir": out,
                "predictions": predictions,
                "truth_data": fixtures["truth"],
                "coco_instances": fixtures["coco"],
                "coco_representation": "both",
            },
            frozenset({"predictions", "coco_representation"}),
        )
    assert exc.value.code == "inactive_option"

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {
                "out_dir": out,
                "predictions": predictions,
                "truth_data": fixtures["truth"],
                "coco_instances": fixtures["coco"],
                "method": "part-dino",
            },
            frozenset({"predictions", "method"}),
        )
    assert exc.value.code == "inactive_option"


def test_fitting_defaults_and_reference_mode_rules(tmp_path):
    fixtures = _fixture(tmp_path)
    request = _resolve(fixtures)
    assert request.method == "patch"
    assert request.k == 8
    assert request.seed == 42
    assert request.overwrite is False
    assert request.feature_branch == "teacher"
    assert request.feature_layers is None
    assert request.feature_layer_preset is None
    assert request.feature_norm == "backbone"
    assert request.feature_fusion == "single-stage"
    assert request.feature_aggregation == "per-layer"
    assert request.extract_size == "auto"
    assert request.device == "auto"
    assert request.batch_size == 32
    assert request.num_workers == 4
    assert request.cpus == 8
    assert request.foreground_source == "alpha"
    assert request.foreground_categories == ()
    assert request.region_resolution == "model-view"
    assert request.ramp_width == 5
    assert request.seed_distance == 2
    assert request.min_region_area == 10
    assert request.n_reference == 6000
    assert request.reference_data is None
    assert request.prototypes is None
    assert request.coco_representation == "both"

    multi = _resolve(
        fixtures,
        feature_layers="blocks.0,blocks.1",
    )
    assert multi.feature_aggregation == "concat"
    preset = _resolve(fixtures, feature_layer_preset="last4")
    assert preset.feature_aggregation == "concat"

    with pytest.raises(RegionInputError) as exc:
        _resolve(
            fixtures,
            prototypes=fixtures["prototypes"],
            reference_data=fixtures["reference"],
        )
    assert exc.value.code == "exclusive_reference"

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            _base(fixtures, n_reference=20),
            frozenset({"n_reference"}),
        )
    assert exc.value.code == "missing_reference"

    reference_request = resolve_region_request(
        _base(
            fixtures,
            reference_data=fixtures["reference"],
            n_reference=20,
        ),
        frozenset({"reference_data", "n_reference"}),
    )
    assert reference_request.reference_data == fixtures["reference"]
    assert reference_request.n_reference == 20


def test_prototype_load_leaves_inherited_options_unresolved_and_rejects_conflicts(tmp_path):
    fixtures = _fixture(tmp_path)
    request = resolve_region_request(
        _base(fixtures, prototypes=fixtures["prototypes"]),
        frozenset({"prototypes"}),
    )
    assert request.prototypes == fixtures["prototypes"]
    assert request.method is None
    assert request.k is None
    assert request.feature_layers is None
    assert request.feature_layer_preset is None
    assert request.feature_norm is None
    assert request.feature_fusion is None
    assert request.feature_aggregation is None
    assert request.extract_size is None
    assert request.region_resolution is None
    assert request.ramp_width is None
    assert request.seed_distance is None
    assert request.min_region_area is None

    explicit = resolve_region_request(
        _base(
            fixtures,
            prototypes=fixtures["prototypes"],
            method="patch",
            k=4,
            feature_layers="blocks.0,blocks.1",
            feature_norm="none",
            feature_fusion="single-stage",
            feature_aggregation="mean",
            extract_size="32",
            region_resolution="original",
            ramp_width=7,
            watershed_min_distance=3,
            min_region_area=12,
        ),
        frozenset(
            {
                "prototypes",
                "method",
                "k",
                "feature_layers",
                "feature_norm",
                "feature_fusion",
                "feature_aggregation",
                "extract_size",
                "region_resolution",
                "ramp_width",
                "watershed_min_distance",
                "min_region_area",
            }
        ),
    )
    assert explicit.method == "patch" and explicit.k == 4
    assert explicit.feature_layers == "blocks.0,blocks.1"
    assert explicit.feature_norm == "none"
    assert explicit.feature_aggregation == "mean"
    assert explicit.extract_size == "32"
    assert explicit.region_resolution == "original"
    assert explicit.ramp_width == 7 and explicit.seed_distance == 3
    assert explicit.min_region_area == 12

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            _base(
                fixtures,
                prototypes=fixtures["prototypes"],
                feature_layers="blocks.0",
                feature_layer_preset="last",
            ),
            frozenset({"prototypes", "feature_layers", "feature_layer_preset"}),
        )
    assert exc.value.code == "invalid_parameter"

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            _base(
                fixtures,
                prototypes=fixtures["prototypes"],
                method="part-dino",
                foreground_source="full_image",
            ),
            frozenset({"prototypes", "method", "foreground_source"}),
        )
    assert exc.value.code == "unsupported_foreground"

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            _base(fixtures, prototypes=fixtures["prototypes"], n_reference=20),
            frozenset({"prototypes", "n_reference"}),
        )
    assert exc.value.code == "missing_reference"


def test_learned_fusion_routes_are_rejected_with_unsupported(tmp_path):
    fixtures = _fixture(tmp_path)
    for option in (
        {"feature_fusion": "same-grid"},
        {"feature_fusion": "multi-scale"},
        {"feature_aggregation": "weighted-sum"},
    ):
        with pytest.raises(RegionInputError) as exc:
            _resolve(fixtures, **option)
        assert exc.value.code == "unsupported"
    fixed = _resolve(
        fixtures,
        feature_layers="blocks.0,blocks.1",
        feature_aggregation="mean",
    )
    assert fixed.feature_aggregation == "mean"
    assert fixed.feature_fusion == "single-stage"
    with pytest.raises(RegionInputError) as exc:
        _resolve(fixtures, feature_aggregation="mean")
    assert exc.value.code == "invalid_parameter"
    with pytest.raises(RegionInputError) as exc:
        _resolve(
            fixtures,
            feature_layers="blocks.0,blocks.1",
            feature_aggregation="per-layer",
        )
    assert exc.value.code == "invalid_parameter"


def test_foreground_rules_and_spatial_input_constraints(tmp_path):
    fixtures = _fixture(tmp_path)
    assert _resolve(fixtures, foreground_source="full_image").foreground_source == "full_image"

    with pytest.raises(RegionInputError) as exc:
        _resolve(fixtures, method="part-dino", foreground_source="full_image")
    assert exc.value.code == "unsupported_foreground"

    with pytest.raises(RegionInputError) as exc:
        _resolve(fixtures, spatial_input=fixtures["spatial"], checkpoint=None)
    assert exc.value.code == "spatial_input_alpha"

    spatial_full = _resolve(
        fixtures,
        spatial_input=fixtures["spatial"],
        checkpoint=None,
        input_images_dir=None,
        foreground_source="full_image",
    )
    assert spatial_full.spatial_input == fixtures["spatial"]

    with pytest.raises(RegionInputError) as exc:
        _resolve(fixtures, foreground_source="coco_truth")
    assert exc.value.code == "missing_coco_foreground"

    coco = _resolve(
        fixtures,
        foreground_source="coco_truth",
        coco_foreground=fixtures["foreground"],
        foreground_categories=("Head",),
    )
    assert coco.foreground_categories == ("Head",)

    with pytest.raises(RegionInputError) as exc:
        _resolve(
            fixtures,
            foreground_source="coco_truth",
            coco_foreground=fixtures["foreground"],
            foreground_categories=("Unknown",),
        )
    assert exc.value.code == "invalid_categories"

    with pytest.raises(RegionInputError) as exc:
        _resolve(
            fixtures,
            coco_foreground=fixtures["foreground"],
            foreground_source="alpha",
        )
    assert exc.value.code == "inactive_option"

    with pytest.raises(RegionInputError) as exc:
        _resolve(
            fixtures,
            method="part-dino",
            spatial_input=fixtures["spatial"],
            checkpoint=None,
            input_images_dir=None,
            foreground_source="coco_truth",
            coco_foreground=fixtures["foreground"],
        )
    assert exc.value.code == "part_dino_needs_rgb"

    spatial_part = _resolve(
        fixtures,
        method="part-dino",
        spatial_input=fixtures["spatial"],
        checkpoint=None,
        foreground_source="coco_truth",
        coco_foreground=fixtures["foreground"],
    )
    assert spatial_part.input_images_dir == fixtures["images"]

    with pytest.raises(RegionInputError) as exc:
        _resolve(
            fixtures,
            spatial_input=fixtures["spatial"],
            checkpoint=None,
            foreground_source="alpha",
        )
    assert exc.value.code == "spatial_input_alpha"


def test_original_resolution_uses_defaults_or_explicit_region_parameters(tmp_path):
    fixtures = _fixture(tmp_path)
    defaults = {"region_resolution": "original", "ramp_width": 5, "seed_distance": 2, "min_region_area": 10}
    request = resolve_region_request(
        _base(fixtures, **defaults),
        frozenset({"region_resolution"}),
    )
    assert request.region_resolution == "original"
    assert (request.ramp_width, request.seed_distance, request.min_region_area) == (5, 2, 10)

    explicit = resolve_region_request(
        _base(fixtures, **defaults),
        frozenset({"region_resolution", "ramp_width", "watershed_min_distance", "min_region_area"}),
    )
    assert explicit.region_resolution == "original"
    assert (explicit.ramp_width, explicit.seed_distance, explicit.min_region_area) == (5, 2, 10)

    with pytest.raises(RegionInputError) as exc:
        _resolve(fixtures, ramp_width=0)
    assert exc.value.code == "invalid_parameter"


def test_invalid_paths_fail_before_output_mutation(tmp_path):
    fixtures = _fixture(tmp_path)
    out = tmp_path / "must-not-exist"
    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {
                "out_dir": out,
                "checkpoint": tmp_path / "missing.pth",
                "input_images_dir": fixtures["images"],
            }
        )
    assert exc.value.code == "invalid_path"
    assert not out.exists()

    with pytest.raises(RegionInputError) as exc:
        resolve_region_request(
            {
                "out_dir": out,
                "spatial_input": tmp_path / "missing-cache",
                "foreground_source": "full_image",
            }
        )
    assert exc.value.code == "invalid_path"

    output_file = tmp_path / "not-a-directory"
    output_file.write_text("x")
    with pytest.raises(RegionInputError) as exc:
        _resolve(fixtures, out_dir=output_file)
    assert exc.value.code == "invalid_path"
    assert not out.exists()


def test_reference_sampling_is_seeded_and_capped():
    rows = make_rows(5)
    chosen, meta = sample_reference_rows(rows, 20, seed=7)
    assert len(chosen) == 5 and meta["requested"] == 20 and meta["actual"] == 5
    again, _ = sample_reference_rows(rows, 20, seed=7)
    assert [row.image_key for row in chosen] == [row.image_key for row in again]
    assert [row.image_key for row in chosen] == [row.image_key for row in rows]

    subset, subset_meta = sample_reference_rows(rows, 3, seed=7)
    assert subset_meta["requested"] == 3 and subset_meta["actual"] == 3
    assert len({row.image_key for row in subset}) == 3
    other, _ = sample_reference_rows(rows, 3, seed=8)
    keys = [row.image_key for row in rows]
    assert [keys.index(row.image_key) for row in subset] == sorted(
        keys.index(row.image_key) for row in subset
    )
    assert [row.image_key for row in subset] == [row.image_key for row in sample_reference_rows(rows, 3, seed=7)[0]]
    with pytest.raises(RegionInputError):
        sample_reference_rows(rows, 0, seed=1)
    with pytest.raises(RegionInputError):
        sample_reference_rows(rows, 2, seed=-1)


def test_load_region_rows_uses_strict_selection_for_reference_and_prediction(tmp_path):
    from otuformer.downstream.segment.inputs import SegmentInputError
    from tests.downstream.segment.support.segment_cli import _cache_and_truth

    cache, coco, train, val = _cache_and_truth(tmp_path)
    request = resolve_region_request(
        {
            "out_dir": tmp_path / "out",
            "spatial_input": cache,
            "foreground_source": "full_image",
        },
    )
    rows = load_region_rows(request, selection=None, reference=False)
    assert {row.image_key for row in rows} == {"a.png", "b.png"}
    assert all((row.width, row.height) == (48, 40) for row in rows)
    with pytest.raises(RegionInputError) as exc:
        load_region_rows(request, selection=None, reference=True)
    assert exc.value.code == "missing_reference"

    references = load_region_rows(request, selection=train, reference=True)
    assert [row.image_key for row in references] == ["a.png"]
    predictions = load_region_rows(request, selection=val, reference=False)
    assert [row.image_key for row in predictions] == ["b.png"]

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text("image\na.png\na.png\n", encoding="utf-8")
    with pytest.raises(RegionInputError) as exc:
        load_region_rows(request, selection=duplicate, reference=False)
    assert exc.value.code == "duplicate_selection"

    missing = tmp_path / "missing.csv"
    missing.write_text("image\nmissing.png\n", encoding="utf-8")
    with pytest.raises((RegionInputError, SegmentInputError)) as exc:
        load_region_rows(request, selection=missing, reference=False)
    assert getattr(exc.value, "code", "") in {"missing_image", "selection_failures"}

    online = resolve_region_request(
        {
            "out_dir": tmp_path / "online-out",
            "checkpoint": tmp_path / "model.pt",
            "input_images_dir": tmp_path / "images",
            "foreground_source": "full_image",
        }
    )
    online_rows = load_region_rows(online, selection=val, reference=False)
    assert [row.image_key for row in online_rows] == ["b.png"]
    assert online_rows[0].width == 48 and online_rows[0].height == 40


def test_offline_rows_are_not_loaded(tmp_path):
    fixtures = _fixture(tmp_path)
    predictions = tmp_path / "product"
    predictions.mkdir()
    request = resolve_region_request(
        {
            "out_dir": tmp_path / "eval",
            "predictions": predictions,
            "truth_data": fixtures["truth"],
            "coco_instances": fixtures["coco"],
        }
    )
    with pytest.raises(RegionInputError) as exc:
        load_region_rows(request, selection=None, reference=False)
    assert exc.value.code == "offline_predictions"
