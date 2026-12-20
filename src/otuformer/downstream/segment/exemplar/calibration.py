"""Task-scoped positional-rank calibration and fold construction.

Calibration is pure orchestration: folds carry prompt and held-out identities
plus the predeclared support/fusion condition, and the injected predictor
supplies original-coordinate prediction/truth/eligibility arrays for the
shared eligible-pixel confusion metric. Whole-insect and part scopes are never
pooled.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ....utils.progress import progress
from ..metrics import pixel_confusion, summarize_confusion

__all__ = [
    "SUPPORT_TYPES",
    "FOREGROUND_SOURCES",
    "REFERENCE_MODES",
    "FUSION_MODES",
    "CALIBRATION_MODES",
    "CalibrationCondition",
    "CalibrationFold",
    "CalibrationFolds",
    "CalibrationScope",
    "ValidationSelection",
    "RankSelection",
    "build_calibration_folds",
    "select_rank",
]

SUPPORT_TYPES = ("mask", "box", "point")
FOREGROUND_SOURCES = ("annotation", "alpha", "full-image")
REFERENCE_MODES = ("one-shot", "multi-shot")
FUSION_MODES = ("prototype", "score")
CALIBRATION_MODES = ("validation", "leave-one-reference-out", "single-reference-fallback")


def _canonical_json(value: Any) -> Any:
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("calibration metadata must contain finite JSON values") from exc


def _stable_id(value: Any, what: str) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{what} must be a non-empty string or integer")
    if isinstance(value, str):
        if not value:
            raise ValueError(f"{what} must be a non-empty string or integer")
        return value
    if isinstance(value, int):
        return str(value)
    raise ValueError(f"{what} must be a non-empty string or integer")


def _exact_int(value: Any, what: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{what} must be at least {minimum}")
    return int(value)


@dataclass(frozen=True)
class CalibrationCondition:
    """One declared calibration condition identity."""

    support_type: str | None
    reference_mode: str
    fusion_mode: str
    foreground_source: str = "annotation"

    def __post_init__(self) -> None:
        if not isinstance(self.foreground_source, str):
            raise ValueError("foreground_source must be text")
        if self.foreground_source not in FOREGROUND_SOURCES:
            raise ValueError(f"foreground_source must be one of {FOREGROUND_SOURCES}")
        for name in ("reference_mode", "fusion_mode"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be text")
        if self.foreground_source == "annotation":
            if self.support_type not in SUPPORT_TYPES:
                raise ValueError(f"support_type must be one of {SUPPORT_TYPES}")
        else:
            if self.support_type not in (None, ""):
                raise ValueError("support_type is only valid for foreground_source 'annotation'")
            object.__setattr__(self, "support_type", None)
        if self.reference_mode not in REFERENCE_MODES:
            raise ValueError(f"reference_mode must be one of {REFERENCE_MODES}")
        if self.fusion_mode not in FUSION_MODES:
            raise ValueError(f"fusion_mode must be one of {FUSION_MODES}")

    @property
    def condition_kind(self) -> str:
        if self.foreground_source == "annotation":
            return str(self.support_type)
        return self.foreground_source

    def to_json(self) -> dict[str, str]:
        if self.foreground_source == "annotation":
            return {
                "support_type": str(self.support_type),
                "reference_mode": self.reference_mode,
                "fusion_mode": self.fusion_mode,
            }
        return {
            "foreground_source": self.foreground_source,
            "reference_mode": self.reference_mode,
            "fusion_mode": self.fusion_mode,
        }


@dataclass(frozen=True)
class CalibrationScope:
    """The complete frozen scope a selected rank may be reused within."""

    task: str
    dataset: str
    concept: str
    feature_identity: Mapping[str, Any]
    feature_recipe: Mapping[str, Any]
    input_hw: tuple[int, int]
    channels: int

    def __post_init__(self) -> None:
        for name in ("task", "dataset", "concept"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"calibration scope {name} must be non-empty text")
        if not isinstance(self.feature_identity, Mapping):
            raise ValueError("calibration scope feature_identity must be a mapping")
        if not isinstance(self.feature_recipe, Mapping):
            raise ValueError("calibration scope feature_recipe must be a mapping")
        object.__setattr__(
            self, "feature_identity", _canonical_json(dict(self.feature_identity))
        )
        object.__setattr__(
            self, "feature_recipe", _canonical_json(dict(self.feature_recipe))
        )
        input_hw = self.input_hw
        if not isinstance(input_hw, (list, tuple)) or len(input_hw) != 2:
            raise ValueError("calibration scope input_hw must be a pair")
        values = []
        for value in input_hw:
            values.append(_exact_int(value, "calibration scope input_hw", minimum=1))
        object.__setattr__(self, "input_hw", (values[0], values[1]))
        object.__setattr__(
            self, "channels", _exact_int(self.channels, "calibration scope channels", minimum=1)
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "dataset": self.dataset,
            "concept": self.concept,
            "feature_identity": _canonical_json(dict(self.feature_identity)),
            "feature_recipe": _canonical_json(dict(self.feature_recipe)),
            "input_hw": [int(self.input_hw[0]), int(self.input_hw[1])],
            "channels": int(self.channels),
        }


@dataclass(frozen=True)
class ValidationSelection:
    """Ordered independent validation targets with confirmed-positive eligibility."""

    image_ids: tuple[str, ...]
    truth_ids: tuple[str, ...]
    eligible: tuple[bool, ...]

    def __post_init__(self) -> None:
        images = tuple(self.image_ids)
        truths = tuple(self.truth_ids)
        eligible = tuple(self.eligible)
        if not (len(images) == len(truths) == len(eligible)):
            raise ValueError("validation selection image, truth and eligibility lengths differ")
        normalized_images = []
        normalized_truths = []
        normalized_eligible = []
        for image_id, truth_id, flip in zip(images, truths, eligible):
            normalized_images.append(_stable_id(image_id, "validation image id"))
            normalized_truths.append(_stable_id(truth_id, "validation truth id"))
            if not isinstance(flip, bool):
                raise ValueError("validation eligibility must be Boolean")
            normalized_eligible.append(flip)
        if len(set(normalized_images)) != len(normalized_images):
            raise ValueError("validation selection repeats an image id")
        object.__setattr__(self, "image_ids", tuple(normalized_images))
        object.__setattr__(self, "truth_ids", tuple(normalized_truths))
        object.__setattr__(self, "eligible", tuple(normalized_eligible))


@dataclass(frozen=True)
class CalibrationFold:
    """One prompt/target/condition calibration unit."""

    prompt_ids: tuple[str, ...]
    held_out_image_id: str
    held_out_truth_id: str
    condition: CalibrationCondition
    calibration_mode: str = "validation"

    def __post_init__(self) -> None:
        prompts = tuple(self.prompt_ids)
        if not prompts:
            raise ValueError("calibration fold needs at least one prompt id")
        normalized = tuple(_stable_id(value, "calibration prompt id") for value in prompts)
        if len(set(normalized)) != len(normalized):
            raise ValueError("calibration fold repeats a prompt id")
        object.__setattr__(self, "prompt_ids", normalized)
        object.__setattr__(
            self,
            "held_out_image_id",
            _stable_id(self.held_out_image_id, "calibration held-out image id"),
        )
        object.__setattr__(
            self,
            "held_out_truth_id",
            _stable_id(self.held_out_truth_id, "calibration held-out truth id"),
        )
        if not isinstance(self.condition, CalibrationCondition):
            raise ValueError("calibration fold condition must be a CalibrationCondition")
        if self.calibration_mode not in ("validation", "leave-one-reference-out"):
            raise ValueError(
                "calibration fold mode must be 'validation' or 'leave-one-reference-out'"
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "prompt_ids": list(self.prompt_ids),
            "held_out_image_id": self.held_out_image_id,
            "held_out_truth_id": self.held_out_truth_id,
            "condition": self.condition.to_json(),
            "calibration_mode": self.calibration_mode,
        }


class CalibrationFolds(tuple):
    """Ordered folds plus their scope-level declared/omitted condition metadata."""

    def __new__(
        cls,
        folds: Sequence[CalibrationFold] = (),
        *,
        mode: str = "validation",
        declared_conditions: Sequence[CalibrationCondition] = (),
        omissions: Sequence[Mapping[str, Any]] = (),
        reference_image_ids: Sequence[str] = (),
        validation_image_ids: Sequence[str] = (),
        excluded_image_ids: Sequence[str] = (),
    ) -> "CalibrationFolds":
        if mode not in CALIBRATION_MODES:
            raise ValueError(f"calibration mode must be one of {CALIBRATION_MODES}")
        obj = super().__new__(cls, tuple(folds))
        obj.mode = mode
        obj.declared_conditions = tuple(declared_conditions)
        obj.omissions = tuple(dict(item) for item in omissions)
        obj.reference_image_ids = tuple(reference_image_ids)
        obj.validation_image_ids = tuple(validation_image_ids)
        obj.excluded_image_ids = tuple(excluded_image_ids)
        return obj


@dataclass(frozen=True)
class RankSelection:
    """One frozen rank decision with its provenance."""

    rank: int
    candidate_scores: Mapping[int, float]
    scope: CalibrationScope
    calibration_mode: str
    excluded_image_ids: tuple[str, ...]
    provenance: Mapping[str, Any]
    declared_conditions: tuple[CalibrationCondition, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
            raise ValueError("selected rank must be a positive integer")
        if self.calibration_mode not in CALIBRATION_MODES:
            raise ValueError(f"calibration_mode must be one of {CALIBRATION_MODES}")
        if not isinstance(self.scope, CalibrationScope):
            raise ValueError("rank selection scope must be a CalibrationScope")
        scores: dict[int, float] = {}
        for key, value in dict(self.candidate_scores).items():
            if isinstance(key, bool) or not isinstance(key, int) or key <= 0:
                raise ValueError("candidate score keys must be positive integer ranks")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("candidate scores must be finite numbers")
            scores[key] = float(value)
        object.__setattr__(self, "candidate_scores", scores)
        object.__setattr__(
            self,
            "excluded_image_ids",
            tuple(_stable_id(value, "excluded calibration image id") for value in self.excluded_image_ids),
        )
        if not isinstance(self.provenance, Mapping):
            raise ValueError("rank selection provenance must be a mapping")
        object.__setattr__(self, "provenance", _canonical_json(dict(self.provenance)))
        conditions = tuple(self.declared_conditions)
        for condition in conditions:
            if not isinstance(condition, CalibrationCondition):
                raise ValueError("declared_conditions must hold CalibrationCondition values")
        object.__setattr__(self, "declared_conditions", conditions)

    @property
    def selected_rank(self) -> int:
        return self.rank

    @property
    def mode(self) -> str:
        return self.calibration_mode

    def reusable_for(
        self, scope: CalibrationScope, conditions: Sequence[CalibrationCondition] = ()
    ) -> bool:
        """Same scope and a requested condition subset of the declared set."""
        if not isinstance(scope, CalibrationScope) or scope != self.scope:
            return False
        if self.calibration_mode not in ("validation", "leave-one-reference-out"):
            return False
        requested = set(conditions)
        declared = set(self.declared_conditions)
        if any(not isinstance(item, CalibrationCondition) for item in requested):
            return False
        return requested <= declared

    def to_json(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "candidate_scores": {
                str(rank): float(score)
                for rank, score in sorted(self.candidate_scores.items())
            },
            "scope": self.scope.to_json(),
            "calibration_mode": self.calibration_mode,
            "excluded_image_ids": list(self.excluded_image_ids),
            "declared_conditions": [
                condition.to_json() for condition in self.declared_conditions
            ],
            "provenance": _canonical_json(dict(self.provenance)),
        }


def _validate_conditions(
    conditions: Sequence[CalibrationCondition],
) -> tuple[CalibrationCondition, ...]:
    if isinstance(conditions, (str, bytes)) or not isinstance(conditions, Sequence):
        raise ValueError("calibration conditions must be a sequence")
    if not conditions:
        raise ValueError("calibration_conditions must be non-empty")
    values = []
    seen = set()
    for condition in conditions:
        if not isinstance(condition, CalibrationCondition):
            raise ValueError("calibration conditions must be CalibrationCondition values")
        identity = (
            condition.foreground_source,
            condition.support_type,
            condition.reference_mode,
            condition.fusion_mode,
        )
        if identity in seen:
            raise ValueError("calibration_conditions repeats a condition")
        seen.add(identity)
        values.append(condition)
    return tuple(values)


def _manifest_references(
    reference_manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    if not isinstance(reference_manifest, Mapping):
        raise ValueError("reference_manifest must be a mapping")
    raw = reference_manifest.get("references")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise ValueError("reference_manifest must declare ordered non-empty references")
    references = []
    seen = set()
    seen_annotations = set()
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise ValueError("reference_manifest references must be mappings")
        image_key = _stable_id(entry.get("image_key"), "reference image_key")
        if image_key in seen:
            raise ValueError("reference_manifest repeats an image_key")
        seen.add(image_key)
        item = dict(entry)
        item["image_key"] = image_key
        raw_annotation = entry.get("annotation_id")
        if raw_annotation is not None:
            annotation_id = _stable_id(raw_annotation, "reference annotation_id")
            if annotation_id in seen_annotations:
                raise ValueError("reference_manifest repeats an annotation_id")
            seen_annotations.add(annotation_id)
            item["annotation_id"] = annotation_id
        else:
            item.pop("annotation_id", None)
        references.append(item)
    return tuple(references)


def _support_present(entry: Mapping[str, Any], support_type: str) -> bool:
    key = {"mask": "mask", "box": "box_xyxy", "point": "point_xy"}.get(support_type)
    if key is None:
        return False
    if key not in entry or entry.get(key) is None:
        return False
    value = entry[key]
    if support_type == "mask":
        if not isinstance(value, str) or not value:
            raise ValueError("reference mask support must be a non-empty path string")
        return True
    if not isinstance(value, (list, tuple)) or len(value) != (4 if support_type == "box" else 2):
        raise ValueError(
            f"reference {key} support must have {4 if support_type == 'box' else 2} numeric entries"
        )
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValueError(f"reference {key} support entries must be finite numbers")
    return True


def _omission(
    condition: CalibrationCondition,
    *,
    calibration_mode: str,
    reason: str,
    held_out_image_id: str | None = None,
    reference_image_ids: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "condition": condition.to_json(),
        "calibration_mode": calibration_mode,
        "held_out_image_id": held_out_image_id,
        "reference_image_ids": [str(value) for value in reference_image_ids],
        "reason": reason,
    }


def _condition_prompts(
    references: Sequence[Mapping[str, Any]],
    condition: CalibrationCondition,
    *,
    calibration_mode: str,
    held_out_image_id: str | None = None,
) -> tuple[tuple[tuple[str, ...], ...], list[dict[str, Any]]]:
    available: list[Mapping[str, Any]] = []
    missing: list[str] = []
    for entry in references:
        if held_out_image_id is not None and entry["image_key"] == held_out_image_id:
            continue
        if condition.foreground_source != "annotation" or _support_present(entry, condition.support_type):
            available.append(entry)
        else:
            missing.append(entry["image_key"])
    omissions: list[dict[str, Any]] = []
    if condition.reference_mode == "multi-shot":
        if not available:
            omissions.append(
                _omission(
                    condition,
                    calibration_mode=calibration_mode,
                    held_out_image_id=held_out_image_id,
                    reference_image_ids=missing,
                    reason=(
                        f"no prompt reference provides required {condition.condition_kind} "
                        "support"
                    ),
                )
            )
            return (), omissions
        if missing:
            omissions.append(
                _omission(
                    condition,
                    calibration_mode=calibration_mode,
                    held_out_image_id=held_out_image_id,
                    reference_image_ids=missing,
                    reason=(
                        f"multi-shot condition needs every prompt reference to provide the "
                        f"required {condition.condition_kind} support"
                    ),
                )
            )
            return (), omissions
        return (tuple(str(entry["image_key"]) for entry in available),), omissions
    prompts = tuple((str(entry["image_key"]),) for entry in available)
    if not prompts:
        omissions.append(
            _omission(
                condition,
                calibration_mode=calibration_mode,
                held_out_image_id=held_out_image_id,
                reference_image_ids=missing,
                reason=(
                    f"no reference provides required {condition.condition_kind} support"
                ),
            )
        )
    elif missing:
        omissions.append(
            _omission(
                condition,
                calibration_mode=calibration_mode,
                held_out_image_id=held_out_image_id,
                reference_image_ids=missing,
                reason=(
                    f"reference lacks required {condition.condition_kind} support; "
                    "that one-shot prompt was omitted"
                ),
            )
        )
    return prompts, omissions


def build_calibration_folds(
    *,
    scope: CalibrationScope,
    independent_validation: ValidationSelection | None,
    reference_manifest: Mapping[str, Any],
    conditions: Sequence[CalibrationCondition],
) -> CalibrationFolds:
    """Build ordered calibration folds for the resolved mode."""
    if not isinstance(scope, CalibrationScope):
        raise ValueError("calibration scope must be a CalibrationScope")
    declared = _validate_conditions(conditions)
    references = _manifest_references(reference_manifest)
    reference_ids = tuple(str(entry["image_key"]) for entry in references)
    folds: list[CalibrationFold] = []
    omissions: list[dict[str, Any]] = []
    if independent_validation is not None:
        if not isinstance(independent_validation, ValidationSelection):
            raise ValueError("independent_validation must be a ValidationSelection")
        reference_set = set(reference_ids)
        overlapping = [
            image_id
            for image_id in independent_validation.image_ids
            if image_id in reference_set
        ]
        if overlapping:
            raise ValueError(
                "validation selection images overlap reference images: "
                f"{overlapping}"
            )
        targets = [
            (image_id, truth_id)
            for image_id, truth_id, eligible in zip(
                independent_validation.image_ids,
                independent_validation.truth_ids,
                independent_validation.eligible,
            )
            if eligible
        ]
        mode = "validation"
        validation_ids = tuple(image_id for image_id, _truth in targets)
        if not targets:
            for condition in declared:
                omissions.append(
                    _omission(
                        condition,
                        calibration_mode=mode,
                        reason="no eligible confirmed-positive validation target",
                    )
                )
        else:
            for condition in declared:
                prompts, condition_omissions = _condition_prompts(
                    references, condition, calibration_mode=mode
                )
                omissions.extend(condition_omissions)
                if not prompts:
                    continue
                for prompt_ids in prompts:
                    for image_id, truth_id in targets:
                        folds.append(
                            CalibrationFold(
                                prompt_ids=prompt_ids,
                                held_out_image_id=image_id,
                                held_out_truth_id=truth_id,
                                condition=condition,
                                calibration_mode=mode,
                            )
                        )
        excluded = tuple(
            dict.fromkeys((*reference_ids, *validation_ids))
        )
        return CalibrationFolds(
            folds,
            mode=mode,
            declared_conditions=declared,
            omissions=omissions,
            reference_image_ids=reference_ids,
            validation_image_ids=validation_ids,
            excluded_image_ids=excluded,
        )

    if len(reference_ids) >= 2:
        mode = "leave-one-reference-out"
        for condition in declared:
            for held_out in references:
                held_out_id = str(held_out["image_key"])
                if condition.foreground_source == "annotation" and not _support_present(held_out, condition.support_type):
                    omissions.append(
                        _omission(
                            condition,
                            calibration_mode=mode,
                            held_out_image_id=held_out_id,
                            reason=(
                                f"held-out reference lacks required "
                                f"{condition.condition_kind} support"
                            ),
                        )
                    )
                    continue
                prompts, condition_omissions = _condition_prompts(
                    references,
                    condition,
                    calibration_mode=mode,
                    held_out_image_id=held_out_id,
                )
                omissions.extend(condition_omissions)
                if not prompts:
                    continue
                for prompt_ids in prompts:
                    folds.append(
                        CalibrationFold(
                            prompt_ids=prompt_ids,
                            held_out_image_id=held_out_id,
                            held_out_truth_id=(
                                str(held_out.get("annotation_id"))
                                if held_out.get("annotation_id") is not None
                                else held_out_id
                            ),
                            condition=condition,
                            calibration_mode=mode,
                        )
                    )
        return CalibrationFolds(
            folds,
            mode=mode,
            declared_conditions=declared,
            omissions=omissions,
            reference_image_ids=reference_ids,
            validation_image_ids=(),
            excluded_image_ids=reference_ids,
        )

    if not reference_ids:
        raise ValueError("reference manifest has no reference")
    return CalibrationFolds(
        (),
        mode="single-reference-fallback",
        declared_conditions=declared,
        omissions=(),
        reference_image_ids=reference_ids,
        validation_image_ids=(),
        excluded_image_ids=reference_ids,
    )


def _validated_arrays(result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(result, Mapping):
        missing = {"prediction", "truth", "eligible"} - set(result)
        if missing:
            raise ValueError(
                f"prediction callback result is missing {sorted(missing)}"
            )
        prediction = result["prediction"]
        truth = result["truth"]
        eligible = result["eligible"]
    elif isinstance(result, (tuple, list)) and len(result) == 3:
        prediction, truth, eligible = result
    else:
        raise ValueError(
            "prediction callback must return (prediction, truth, eligible) arrays "
            "or a mapping with those keys"
        )
    arrays = []
    for name, value in (("prediction", prediction), ("truth", truth)):
        array = np.asarray(value)
        if array.ndim != 2 or min(array.shape) <= 0:
            raise ValueError(f"{name} must be a non-empty 2-D array")
        if array.dtype == np.bool_:
            converted = array.astype(np.int64)
        elif array.dtype.kind in ("u", "i"):
            if bool(((array < 0) | (array > 1)).any()):
                raise ValueError(f"{name} binary labels must be 0 or 1")
            converted = array.astype(np.int64)
        else:
            raise ValueError(f"{name} must hold boolean or binary integer labels")
        arrays.append(converted)
    truth_array = np.asarray(eligible)
    if truth_array.ndim != 2 or truth_array.shape != arrays[0].shape:
        raise ValueError("eligible must be a Boolean array matching prediction/truth")
    if arrays[0].shape != arrays[1].shape:
        raise ValueError("prediction and truth shapes differ")
    if truth_array.dtype != np.bool_:
        raise ValueError("eligible must be Boolean")
    if not bool(truth_array.any()):
        raise ValueError("calibration fold has no eligible pixels")
    predicted_int, truth_int = arrays
    if not bool((truth_int[truth_array] == 1).any()):
        raise ValueError("calibration fold has no eligible confirmed-positive truth")
    return predicted_int, truth_int, truth_array


def _validate_candidates(
    candidates: Sequence[int], *, channels: int
) -> tuple[int, ...]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise ValueError("rank candidates must be a sequence")
    if not candidates:
        raise ValueError("rank candidates must be non-empty")
    values = []
    for value in candidates:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("rank candidates must be integers")
        if value <= 0 or value >= channels:
            raise ValueError(
                f"rank candidate {value} must satisfy 0 < s < channels ({channels})"
            )
        values.append(int(value))
    if len(set(values)) != len(values):
        raise ValueError("rank candidates repeat a value")
    return tuple(sorted(values))


def select_rank(
    candidates: Sequence[int],
    *,
    scope: CalibrationScope,
    folds: Sequence[CalibrationFold],
    reference_count: int,
    predict: Callable[[int, CalibrationFold], Any],
) -> RankSelection:
    """Select one shared rank from the complete declared fold set."""
    if not isinstance(scope, CalibrationScope):
        raise ValueError("calibration scope must be a CalibrationScope")
    checked_candidates = _validate_candidates(candidates, channels=scope.channels)
    count = _exact_int(reference_count, "reference_count", minimum=1)
    if isinstance(folds, (str, bytes)) or not isinstance(folds, Sequence):
        raise ValueError("folds must be a sequence of CalibrationFold values")
    fold_values = tuple(folds)
    for fold in fold_values:
        if not isinstance(fold, CalibrationFold):
            raise ValueError("folds must hold CalibrationFold values")
    metadata_mode = getattr(folds, "mode", None)
    declared_conditions = tuple(getattr(folds, "declared_conditions", ()))
    omissions = [dict(item) for item in getattr(folds, "omissions", ())]
    reference_ids = tuple(getattr(folds, "reference_image_ids", ()))
    validation_ids = tuple(getattr(folds, "validation_image_ids", ()))
    excluded_ids = tuple(getattr(folds, "excluded_image_ids", ()))
    if metadata_mode == "single-reference-fallback":
        mode = "single-reference-fallback"
    elif metadata_mode in ("validation", "leave-one-reference-out"):
        mode = metadata_mode
        if not fold_values:
            raise ValueError("calibration has no valid folds")
    elif fold_values:
        fold_modes = {fold.calibration_mode for fold in fold_values}
        if len(fold_modes) != 1:
            raise ValueError("calibration folds mix calibration modes")
        mode = next(iter(fold_modes))
    elif count == 1:
        mode = "single-reference-fallback"
    else:
        raise ValueError("calibration has no valid folds")

    if mode == "single-reference-fallback":
        floor_quarter = int(scope.channels) // 4
        if floor_quarter in checked_candidates:
            selected = floor_quarter
            rule = "floor(channels/4) legal candidate"
        else:
            selected = min(checked_candidates)
            rule = "smallest legal candidate (floor(channels/4) unavailable)"
        if not excluded_ids and reference_ids:
            excluded_ids = reference_ids
        provenance = {
            "mode": mode,
            "calibrated": False,
            "uncalibrated": True,
            "exploratory": True,
            "selection_rule": f"uncalibrated single-reference fallback: {rule}",
            "scope": scope.to_json(),
            "declared_conditions": [item.to_json() for item in declared_conditions],
            "omitted_conditions": omissions,
            "candidate_ranks": list(checked_candidates),
            "candidate_scores": {},
            "selected_rank": selected,
            "reference_count": count,
            "reference_image_ids": list(reference_ids),
            "validation_image_ids": list(validation_ids),
            "excluded_calibration_image_ids": list(excluded_ids),
            "fold_count": 0,
            "fallback_floor_quarter": floor_quarter,
            "full_image_loro_all_foreground_image_ids": [],
            "held_out_truth_semantics": {
                "leave-one-reference-out": "annotation/alpha/point support-derived truth; full-image uses all held-out pixels as truth and eligible",
                "validation": "declared calibration target truth",
            },
        }
        return RankSelection(
            rank=selected,
            candidate_scores={},
            scope=scope,
            calibration_mode=mode,
            excluded_image_ids=excluded_ids,
            provenance=provenance,
            declared_conditions=declared_conditions,
        )

    if not callable(predict):
        raise ValueError("predict must be callable")
    for fold in fold_values:
        if fold.calibration_mode != mode:
            raise ValueError("calibration fold mode disagrees with the selection mode")
    scores: dict[int, float] = {}
    for rank in progress(checked_candidates, desc="Exemplar rank", unit="candidate"):
        total = np.zeros((2, 2), dtype=np.int64)
        for fold in fold_values:
            arrays = _validated_arrays(predict(rank, fold))
            predicted_int, truth_int, eligible = arrays
            total += pixel_confusion(
                truth_int, predicted_int, eligible, class_count=2
            )
        summary = summarize_confusion(total, foreground_ids=(1,))
        score = summary["foreground_miou"]
        if score is None or not math.isfinite(float(score)):
            raise ValueError(
                "calibration foreground IoU is undefined (no eligible foreground truth)"
            )
        scores[int(rank)] = float(score)
    selected = None
    best_score = None
    for rank in sorted(scores):
        score = scores[rank]
        if best_score is None or score > best_score:
            selected = rank
            best_score = score
    assert selected is not None and best_score is not None
    if not excluded_ids:
        derived: list[str] = []
        for fold in fold_values:
            derived.extend(fold.prompt_ids)
            derived.append(fold.held_out_image_id)
        excluded_ids = tuple(dict.fromkeys(derived))
    fold_summaries = [fold.to_json() for fold in fold_values]
    full_image_loro_ids = list(
        dict.fromkeys(
            fold.held_out_image_id
            for fold in fold_values
            if fold.calibration_mode == "leave-one-reference-out"
            and fold.condition.foreground_source == "full-image"
        )
    )
    provenance = {
        "mode": mode,
        "calibrated": True,
        "uncalibrated": False,
        "exploratory": False,
        "selection_rule": (
            "highest dataset-accumulated foreground IoU across all valid folds "
            "and declared conditions; ties broken by smaller rank"
        ),
        "metric": "eligible-pixel binary foreground IoU accumulated before division",
        "scope": scope.to_json(),
        "declared_conditions": [item.to_json() for item in declared_conditions],
        "omitted_conditions": omissions,
        "candidate_ranks": list(checked_candidates),
        "full_image_loro_all_foreground_image_ids": full_image_loro_ids,
        "held_out_truth_semantics": {
            "leave-one-reference-out": "annotation/alpha/point support-derived truth; full-image uses all held-out pixels as truth and eligible",
            "validation": "declared calibration target truth",
        },
        "candidate_scores": {
            str(rank): float(scores[rank]) for rank in sorted(scores)
        },
        "selected_rank": int(selected),
        "reference_count": count,
        "reference_image_ids": list(reference_ids),
        "validation_image_ids": list(validation_ids),
        "excluded_calibration_image_ids": list(excluded_ids),
        "fold_count": len(fold_values),
        "folds": fold_summaries,
    }
    return RankSelection(
        rank=int(selected),
        candidate_scores=scores,
        scope=scope,
        calibration_mode=mode,
        excluded_image_ids=excluded_ids,
        provenance=provenance,
        declared_conditions=declared_conditions,
    )
