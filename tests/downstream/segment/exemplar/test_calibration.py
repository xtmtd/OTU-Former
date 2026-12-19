"""Task-scoped positional rank calibration and fold construction."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.downstream.segment.exemplar.calibration import (
    CalibrationCondition,
    CalibrationFold,
    CalibrationFolds,
    CalibrationScope,
    RankSelection,
    ValidationSelection,
    build_calibration_folds,
    select_rank,
)
from otuformer.downstream.segment.metrics import pixel_confusion, summarize_confusion


def _scope(**overrides) -> CalibrationScope:
    values = {
        "task": "whole-insect",
        "dataset": "Epidorcus",
        "concept": "insect",
        "feature_identity": {"checkpoint_sha256": "a" * 64, "branch": "teacher"},
        "feature_recipe": {"kind": "single-stage", "aggregation": "per-layer"},
        "input_hw": (224, 224),
        "channels": 32,
    }
    values.update(overrides)
    return CalibrationScope(**values)


def _condition(support="mask", reference_mode="multi-shot", fusion_mode="prototype"):
    return CalibrationCondition(
        support_type=support,
        reference_mode=reference_mode,
        fusion_mode=fusion_mode,
    )


def _reference(key, *, mask=True, box=True, point=True):
    entry = {"image_key": key, "annotation_id": f"ann-{key}"}
    if mask:
        entry["mask"] = f"masks/{key}.png"
    if box:
        entry["box_xyxy"] = [0.0, 0.0, 4.0, 4.0]
    if point:
        entry["point_xy"] = [1.5, 1.5]
    return entry


def _manifest(*entries) -> dict:
    return {
        "schema_version": "otuformer.exemplar.references.v1",
        "dataset_id": "Epidorcus",
        "concept": "insect",
        "species_condition": "same-species",
        "selection": {"rule": "fixture"},
        "references": list(entries),
        "exclusions": [],
        "calibration_conditions": [],
    }


def _arrays(truth_pixels, prediction_pixels, *, size=4):
    truth = np.zeros((size, size), dtype=np.uint8)
    prediction = np.zeros((size, size), dtype=np.uint8)
    for y, x in truth_pixels:
        truth[y, x] = 1
    for y, x in prediction_pixels:
        prediction[y, x] = 1
    eligible = np.ones((size, size), dtype=bool)
    return prediction, truth, eligible


def test_validation_folds_filter_ineligible_targets_and_order_conditions():
    scope = _scope()
    manifest = _manifest(_reference("A"), _reference("B"))
    conditions = (
        _condition("mask", "multi-shot", "prototype"),
        _condition("box", "one-shot", "score"),
    )
    validation = ValidationSelection(
        image_ids=("v1", "v2", "v3"),
        truth_ids=("t1", "t2", "t3"),
        eligible=(True, False, True),
    )
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=validation,
        reference_manifest=manifest,
        conditions=conditions,
    )
    assert isinstance(folds, CalibrationFolds)
    assert isinstance(folds, tuple)
    assert folds.mode == "validation"
    assert folds.declared_conditions == conditions
    assert folds.reference_image_ids == ("A", "B")
    assert folds.validation_image_ids == ("v1", "v3")
    assert folds.excluded_image_ids == ("A", "B", "v1", "v3")
    assert folds.omissions == ()
    records = [(fold.prompt_ids, fold.held_out_image_id, fold.held_out_truth_id, fold.condition) for fold in folds]
    assert records == [
        (("A", "B"), "v1", "t1", conditions[0]),
        (("A", "B"), "v3", "t3", conditions[0]),
        (("A",), "v1", "t1", conditions[1]),
        (("A",), "v3", "t3", conditions[1]),
        (("B",), "v1", "t1", conditions[1]),
        (("B",), "v3", "t3", conditions[1]),
    ]
    assert all(fold.calibration_mode == "validation" for fold in folds)
    # Negative/unknown targets never become calibration folds.
    assert all(fold.held_out_image_id != "v2" for fold in folds)


def test_select_rank_pools_eligible_pixel_confusion_and_breaks_ties_smaller():
    scope = _scope()
    manifest = _manifest(_reference("A"), _reference("B"))
    conditions = (_condition("mask", "multi-shot", "prototype"),)
    validation = ValidationSelection(
        image_ids=("big", "small"),
        truth_ids=("big-truth", "small-truth"),
        eligible=(True, True),
    )
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=validation,
        reference_manifest=manifest,
        conditions=conditions,
    )
    assert len(folds) == 2
    big_truth = [(y, x) for y in range(3) for x in range(3)]  # 9 pixels
    small_truth = [(0, 0)]  # 1 pixel
    calls = []

    def predict(rank, fold):
        calls.append((rank, fold.held_out_image_id))
        if fold.held_out_image_id == "small":
            return _arrays(small_truth, small_truth)
        if rank == 4:
            return _arrays(big_truth, [])
        return _arrays(big_truth, big_truth)

    selection = select_rank(
        [8, 4],
        scope=scope,
        folds=folds,
        reference_count=2,
        predict=predict,
    )
    assert isinstance(selection, RankSelection)
    assert selection.rank == 8
    assert selection.candidate_scores[4] == pytest.approx(0.1)
    assert selection.candidate_scores[8] == pytest.approx(1.0)
    total4 = np.zeros((2, 2), dtype=np.int64)
    for truth_pixels, prediction_pixels in (
        (small_truth, small_truth),
        (big_truth, []),
    ):
        prediction, truth, eligible = _arrays(truth_pixels, prediction_pixels)
        total4 += pixel_confusion(truth, prediction, eligible, class_count=2)
    assert summarize_confusion(total4, foreground_ids=(1,))["foreground_miou"] == pytest.approx(0.1)
    assert selection.calibration_mode == "validation"
    assert selection.provenance["metric"].startswith("eligible-pixel binary foreground IoU")
    assert selection.provenance["omitted_conditions"] == []
    assert selection.provenance["fold_count"] == 2
    assert selection.excluded_image_ids == ("A", "B", "big", "small")
    assert set(calls) == {(4, "small"), (4, "big"), (8, "small"), (8, "big")}

    # Equal scores pick the smaller rank regardless of the candidate order.
    def tied(rank, fold):
        return _arrays(small_truth, small_truth)

    tied_selection = select_rank(
        [8, 4], scope=scope, folds=folds, reference_count=2, predict=tied
    )
    assert tied_selection.rank == 4
    assert tied_selection.candidate_scores[4] == pytest.approx(1.0)
    assert tied_selection.candidate_scores[8] == pytest.approx(1.0)


def test_selection_scope_and_conditions_limit_reuse():
    scope = _scope()
    manifest = _manifest(_reference("A"))
    conditions = (
        _condition("mask", "multi-shot", "prototype"),
        _condition("point", "one-shot", "score"),
    )
    validation = ValidationSelection(("v1",), ("t1",), (True,))

    def predict(rank, fold):
        return _arrays([(0, 0)], [(0, 0)])

    selection = select_rank(
        [4, 8],
        scope=scope,
        folds=build_calibration_folds(
            scope=scope,
            independent_validation=validation,
            reference_manifest=manifest,
            conditions=conditions,
        ),
        reference_count=1,
        predict=predict,
    )
    assert selection.calibration_mode == "validation"
    assert selection.reusable_for(scope, conditions)
    assert selection.reusable_for(scope, (conditions[0],))
    assert not selection.reusable_for(scope, (conditions[0], _condition("box")))
    for changed in (
        _scope(task="part"),
        _scope(dataset="Lucaninae"),
        _scope(concept="Head"),
        _scope(feature_identity={"checkpoint_sha256": "b" * 64, "branch": "teacher"}),
        _scope(feature_recipe={"kind": "single-stage", "aggregation": "mean"}),
        _scope(input_hw=(384, 384)),
        _scope(channels=16),
    ):
        assert not selection.reusable_for(changed, conditions)
    # A separate task scope selects independently and records its own scope.
    part_scope = _scope(task="part", dataset="Lucaninae", concept="Head")
    part_selection = select_rank(
        [4, 8],
        scope=part_scope,
        folds=build_calibration_folds(
            scope=part_scope,
            independent_validation=validation,
            reference_manifest=manifest,
            conditions=(conditions[0],),
        ),
        reference_count=1,
        predict=predict,
    )
    assert part_selection.scope == part_scope
    assert not selection.reusable_for(part_selection.scope, conditions)
    assert selection.provenance["scope"] == scope.to_json()
    assert part_selection.provenance["scope"] == part_scope.to_json()


def test_leave_one_reference_out_excludes_held_out_and_records_omissions():
    scope = _scope()
    manifest = _manifest(
        _reference("A"),
        _reference("B", box=False),
        _reference("C", box=False, point=False),
    )
    conditions = (
        _condition("mask", "multi-shot", "prototype"),
        _condition("box", "multi-shot", "prototype"),
        _condition("point", "one-shot", "score"),
    )
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=None,
        reference_manifest=manifest,
        conditions=conditions,
    )
    assert folds.mode == "leave-one-reference-out"
    assert folds.excluded_image_ids == ("A", "B", "C")
    assert folds.validation_image_ids == ()
    assert len(folds) == 5
    assert all(fold.calibration_mode == "leave-one-reference-out" for fold in folds)
    # Held-out image never appears in its own prompt.
    assert all(fold.held_out_image_id not in fold.prompt_ids for fold in folds)
    mask_folds = [fold for fold in folds if fold.condition.support_type == "mask"]
    assert [(fold.prompt_ids, fold.held_out_image_id, fold.held_out_truth_id) for fold in mask_folds] == [
        (("B", "C"), "A", "ann-A"),
        (("A", "C"), "B", "ann-B"),
        (("A", "B"), "C", "ann-C"),
    ]
    point_folds = [fold for fold in folds if fold.condition.support_type == "point"]
    assert [(fold.prompt_ids, fold.held_out_image_id) for fold in point_folds] == [
        (("B",), "A"),
        (("A",), "B"),
    ]
    assert not [fold for fold in folds if fold.condition.support_type == "box"]
    omissions = list(folds.omissions)
    # Box condition is omitted with recorded per-held-out reasons: A/B prompts
    # lack box on C; held-out C lacks its own box annotation.
    box_omissions = [item for item in omissions if item["condition"]["support_type"] == "box"]
    assert len(box_omissions) == 3
    assert all("box" in item["reason"] for item in box_omissions)
    assert {item["held_out_image_id"] for item in box_omissions} == {"A", "B", "C"}
    assert any(
        item["held_out_image_id"] == "C" and "held-out" in item["reason"]
        for item in box_omissions
    )
    # One-shot point prompt on C was omitted because C lacks point and the
    # held-out C lacks its own point annotation.
    point_omissions = [item for item in omissions if item["condition"]["support_type"] == "point"]
    assert any("C" in item["reference_image_ids"] for item in point_omissions)

    def predict(rank, fold):
        return _arrays([(0, 0)], [(0, 0)])

    selection = select_rank(
        [4, 8], scope=scope, folds=folds, reference_count=3, predict=predict
    )
    assert selection.calibration_mode == "leave-one-reference-out"
    assert selection.rank == 4
    assert selection.excluded_image_ids == ("A", "B", "C")
    assert selection.provenance["mode"] == "leave-one-reference-out"
    assert selection.provenance["calibrated"] is True
    assert selection.provenance["omitted_conditions"] == omissions
    assert len(selection.provenance["folds"]) == 5
    assert selection.reusable_for(scope, (conditions[0], conditions[2]))
    # A declared condition remains part of the reusable set even when it had no
    # valid fold and was recorded as omitted; a condition outside the declared
    # set requires a new calibration scope.
    assert selection.reusable_for(scope, (conditions[1],))
    assert not selection.reusable_for(
        scope,
        (CalibrationCondition("mask", "multi-shot", "score"),),
    )
    assert selection.declared_conditions == conditions


def test_leave_one_reference_out_omits_all_conditions_and_fails_without_folds():
    scope = _scope()
    manifest = _manifest(
        _reference("A", box=False),
        _reference("B", box=False),
    )
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=None,
        reference_manifest=manifest,
        conditions=(_condition("box", "multi-shot", "prototype"),),
    )
    assert len(folds) == 0
    assert folds.mode == "leave-one-reference-out"
    assert len(folds.omissions) == 2
    with pytest.raises(ValueError, match="no valid folds"):
        select_rank(
            [4, 8],
            scope=scope,
            folds=folds,
            reference_count=2,
            predict=lambda rank, fold: _arrays([(0, 0)], [(0, 0)]),
        )


def test_single_reference_fallback_is_explicit_and_uncalibrated():
    scope = _scope(channels=32)
    manifest = _manifest(_reference("A"))
    conditions = (_condition("mask", "one-shot", "prototype"),)
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=None,
        reference_manifest=manifest,
        conditions=conditions,
    )
    assert len(folds) == 0
    assert folds.mode == "single-reference-fallback"
    assert folds.reference_image_ids == ("A",)
    assert folds.excluded_image_ids == ("A",)
    calls = []

    def predict(rank, fold):
        calls.append(rank)
        return _arrays([(0, 0)], [(0, 0)])

    selection = select_rank(
        [4, 8, 16], scope=scope, folds=folds, reference_count=1, predict=predict
    )
    assert calls == []
    assert selection.rank == 8
    assert selection.calibration_mode == "single-reference-fallback"
    assert selection.candidate_scores == {}
    assert selection.excluded_image_ids == ("A",)
    assert selection.provenance["calibrated"] is False
    assert selection.provenance["uncalibrated"] is True
    assert selection.provenance["exploratory"] is True
    assert "floor(channels/4)" in selection.provenance["selection_rule"]
    assert not selection.reusable_for(scope, conditions)

    # Unavailable floor(D/4) falls back to the smallest legal candidate.
    smallest = select_rank(
        [4, 16], scope=scope, folds=folds, reference_count=1, predict=predict
    )
    assert smallest.rank == 4
    assert "smallest legal candidate" in smallest.provenance["selection_rule"]


def test_validation_precedes_single_reference_fallback():
    scope = _scope(channels=32)
    manifest = _manifest(_reference("A"))
    conditions = (_condition("mask", "one-shot", "prototype"),)
    validation = ValidationSelection(("v1",), ("t1",), (True,))
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=validation,
        reference_manifest=manifest,
        conditions=conditions,
    )
    assert folds.mode == "validation"
    assert len(folds) == 1
    seen = []

    def predict(rank, fold):
        seen.append((rank, fold.held_out_image_id))
        return _arrays([(0, 0)], [(0, 0)])

    selection = select_rank(
        [4, 8], scope=scope, folds=folds, reference_count=1, predict=predict
    )
    assert seen == [(4, "v1"), (8, "v1")]
    assert selection.calibration_mode == "validation"
    assert selection.rank == 4
    assert selection.reusable_for(scope, conditions)


def test_validation_omissions_for_missing_support_and_no_eligible_targets():
    scope = _scope()
    manifest = _manifest(_reference("A"), _reference("B", mask=False))
    validation = ValidationSelection(("v1",), ("t1",), (True,))
    conditions = (
        _condition("mask", "multi-shot", "prototype"),
        _condition("mask", "one-shot", "prototype"),
    )
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=validation,
        reference_manifest=manifest,
        conditions=conditions,
    )
    # Multi-shot mask is omitted because B lacks a mask annotation.
    assert all(fold.condition.reference_mode != "multi-shot" for fold in folds)
    # One-shot mask runs with A only and records the omitted B prompt.
    assert [(fold.prompt_ids, fold.held_out_image_id, fold.condition.reference_mode) for fold in folds] == [
        (("A",), "v1", "one-shot")
    ]
    omissions = list(folds.omissions)
    assert any(
        item["condition"]["reference_mode"] == "multi-shot"
        and "mask" in item["reason"]
        and "B" in item["reference_image_ids"]
        for item in omissions
    )
    assert any(
        item["condition"]["reference_mode"] == "one-shot"
        and item["reference_image_ids"] == ["B"]
        and "omitted" in item["reason"]
        for item in omissions
    )

    no_positive = ValidationSelection(("v1", "v2"), ("t1", "t2"), (False, False))
    empty = build_calibration_folds(
        scope=scope,
        independent_validation=no_positive,
        reference_manifest=manifest,
        conditions=conditions,
    )
    assert len(empty) == 0
    assert empty.mode == "validation"
    assert any("no eligible confirmed-positive" in item["reason"] for item in empty.omissions)
    with pytest.raises(ValueError, match="no valid folds"):
        select_rank(
            [4, 8],
            scope=scope,
            folds=empty,
            reference_count=2,
            predict=lambda rank, fold: _arrays([(0, 0)], [(0, 0)]),
        )


def test_predict_callback_validation_and_invalid_candidate_sets():
    scope = _scope()
    manifest = _manifest(_reference("A"), _reference("B"))
    folds = build_calibration_folds(
        scope=scope,
        independent_validation=ValidationSelection(("v1",), ("t1",), (True,)),
        reference_manifest=manifest,
        conditions=(_condition("mask", "multi-shot", "prototype"),),
    )
    with pytest.raises(ValueError, match="non-empty"):
        select_rank([], scope=scope, folds=folds, reference_count=2, predict=lambda r, f: None)
    for bad in ([0], [-4], [32], [40], [4, 4], [True], ["4"]):
        with pytest.raises(ValueError):
            select_rank(bad, scope=scope, folds=folds, reference_count=2, predict=lambda r, f: None)
    with pytest.raises(ValueError, match="no valid folds"):
        select_rank(
            [4, 8],
            scope=scope,
            folds=(),
            reference_count=2,
            predict=lambda r, f: _arrays([(0, 0)], [(0, 0)]),
        )
    with pytest.raises(ValueError, match="callable"):
        select_rank([4], scope=scope, folds=folds, reference_count=2, predict=None)

    def bad_shape(rank, fold):
        return np.zeros((4, 4), dtype=bool), np.zeros((4, 5), dtype=bool), np.ones((4, 4), dtype=bool)

    def bad_eligible(rank, fold):
        return np.zeros((4, 4), dtype=bool), np.zeros((4, 4), dtype=bool), np.ones((4, 4), dtype=np.uint8)

    def no_eligible(rank, fold):
        return _arrays([(0, 0)], [(0, 0)])[0], _arrays([(0, 0)], [(0, 0)])[1], np.zeros((4, 4), dtype=bool)

    def no_positive(rank, fold):
        return _arrays([], [(0, 0)])

    def bad_labels(rank, fold):
        prediction, truth, eligible = _arrays([(0, 0)], [(0, 0)])
        prediction[0, 0] = 2
        return prediction, truth, eligible

    for callback, match in (
        (bad_shape, "matching|shape"),
        (bad_eligible, "Boolean"),
        (no_eligible, "no eligible pixels"),
        (no_positive, "confirmed-positive"),
        (bad_labels, "0 or 1"),
    ):
        with pytest.raises(ValueError, match=match):
            select_rank(
                [4], scope=scope, folds=folds, reference_count=2, predict=callback
            )

    def mapping_callback(rank, fold):
        prediction, truth, eligible = _arrays([(0, 0)], [(0, 0)])
        return {"prediction": prediction.astype(bool), "truth": truth, "eligible": eligible}

    selection = select_rank(
        [4], scope=scope, folds=folds, reference_count=2, predict=mapping_callback
    )
    assert selection.rank == 4


def test_validation_selection_rejects_reference_image_overlap():
    scope = _scope()
    manifest = _manifest(_reference("A"))
    conditions = (_condition("mask", "one-shot", "prototype"),)
    overlapping = ValidationSelection(
        image_ids=("A",),
        truth_ids=("ann-A",),
        eligible=(True,),
    )
    with pytest.raises(ValueError, match="overlap reference images"):
        build_calibration_folds(
            scope=scope,
            independent_validation=overlapping,
            reference_manifest=manifest,
            conditions=conditions,
        )
    # Even an ineligible selection row may not name a reference image.
    ineligible_overlap = ValidationSelection(
        image_ids=("A", "v1"),
        truth_ids=("ann-A", "t1"),
        eligible=(False, True),
    )
    with pytest.raises(ValueError, match="overlap reference images"):
        build_calibration_folds(
            scope=scope,
            independent_validation=ineligible_overlap,
            reference_manifest=manifest,
            conditions=conditions,
        )


def test_duplicate_reference_annotation_id_is_rejected():
    scope = _scope()
    manifest = _manifest(_reference("A"), _reference("B"))
    manifest["references"][1]["annotation_id"] = "ann-A"
    with pytest.raises(ValueError, match="annotation_id"):
        build_calibration_folds(
            scope=scope,
            independent_validation=ValidationSelection(("v1",), ("t1",), (True,)),
            reference_manifest=manifest,
            conditions=(_condition("mask", "multi-shot", "prototype"),),
        )


def test_build_validation_and_condition_errors():
    scope = _scope()
    manifest = _manifest(_reference("A"))
    validation = ValidationSelection(("v1",), ("t1",), (True,))
    with pytest.raises(ValueError, match="non-empty"):
        build_calibration_folds(
            scope=scope,
            independent_validation=validation,
            reference_manifest=manifest,
            conditions=(),
        )
    with pytest.raises(ValueError, match="repeats"):
        build_calibration_folds(
            scope=scope,
            independent_validation=validation,
            reference_manifest=manifest,
            conditions=(_condition(), _condition()),
        )
    with pytest.raises(ValueError, match="support_type"):
        CalibrationCondition("mask2", "one-shot", "prototype")
    with pytest.raises(ValueError, match="reference_mode"):
        CalibrationCondition("mask", "zero-shot", "prototype")
    with pytest.raises(ValueError, match="fusion_mode"):
        CalibrationCondition("mask", "one-shot", "learned")
    with pytest.raises(ValueError, match="references"):
        build_calibration_folds(
            scope=scope,
            independent_validation=validation,
            reference_manifest={"references": []},
            conditions=(_condition(),),
        )
    with pytest.raises(ValueError, match="image_key"):
        build_calibration_folds(
            scope=scope,
            independent_validation=validation,
            reference_manifest={"references": [{"image_key": "A", "annotation_id": 1}, {"image_key": "A", "annotation_id": 2}]},
            conditions=(_condition(),),
        )
    with pytest.raises(ValueError, match="annotation_id"):
        build_calibration_folds(
            scope=scope,
            independent_validation=validation,
            reference_manifest={"references": [{"image_key": "A"}]},
            conditions=(_condition(),),
        )
    with pytest.raises(ValueError, match="lengths"):
        ValidationSelection(("v1",), ("t1", "t2"), (True,))
    with pytest.raises(ValueError, match="Boolean"):
        ValidationSelection(("v1",), ("t1",), (1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="repeats"):
        ValidationSelection(("v1", "v1"), ("t1", "t2"), (True, True))
    with pytest.raises(ValueError, match="scope"):
        _scope(task="")
    with pytest.raises(ValueError, match="input_hw"):
        _scope(input_hw=(0, 224))
    with pytest.raises(ValueError, match="channels"):
        _scope(channels=True)
    with pytest.raises(ValueError, match="CalibrationScope"):
        build_calibration_folds(
            scope={"task": "x"},  # type: ignore[arg-type]
            independent_validation=validation,
            reference_manifest=manifest,
            conditions=(_condition(),),
        )
    with pytest.raises(ValueError, match="mask"):
        build_calibration_folds(
            scope=scope,
            independent_validation=validation,
            reference_manifest={
                "references": [
                    {"image_key": "A", "annotation_id": 1, "mask": 123}
                ]
            },
            conditions=(_condition("mask", "multi-shot", "prototype"),),
        )
