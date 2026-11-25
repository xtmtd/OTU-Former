"""Frozen-feature linear head: fit, select, save, reload (design §5.1).

The head is one affine layer over frozen features. Training is a plain
multiclass cross-entropy loop; ``--long-tail cb-drw`` reweights the unreduced CE
with the shared effective-number weights, cap and ramp from
:mod:`otuformer.training.class_weights`. Nothing here builds, loads or unfreezes
a backbone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from otuformer.training.class_weights import (
    CB_DRW_MAX_CLASS_WEIGHT,
    CB_DRW_RAMP_FRACTION,
    CB_DRW_START_FRACTION,
    CB_DRW_BETA,
    cb_drw_class_weights,
    cb_drw_r_bar,
    drw_lambda,
    effective_number_class_weights,
    weighted_ce,
)

#: Operator-approved defaults (design 2026-11-24 §3.1). A frozen linear probe is
#: not a fine-tuning recipe, so these are stated here instead of imported.
CFG_DEFAULT_MAX_EPOCHS = 50
CFG_DEFAULT_LEARNING_RATE = 0.001
CFG_DEFAULT_WEIGHT_DECAY = 0.0001

HEAD_FORMAT_VERSION = 1
LONG_TAIL_MODES = ("none", "cb-drw")


class FeatureIdentityMismatch(ValueError):
    """A head is being loaded against a different feature space."""


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    balanced_accuracy: float
    accuracy: float
    mean_loss: float
    validation_support: dict[str, int] = field(default_factory=dict)
    #: Mean validation class recall inside each fixed training-support band.
    mean_class_recall_1_9: float | None = None
    mean_class_recall_10_19: float | None = None
    mean_class_recall_20_plus: float | None = None
    #: Cumulative optimizer updates after this epoch, and the lambda its last
    #: update actually used (``None`` for plain CE).
    completed_steps: int = 0
    last_lambda: float | None = None


@dataclass(frozen=True)
class CbDrwRecord:
    """What the selected checkpoint's reweighting actually did."""

    beta: float
    max_class_weight: float
    total_steps: int
    completed_steps: int
    pre_step_index: int
    last_lambda: float
    used_non_uniform_weights: bool
    selected_before_effective_reweighting: bool
    train_counts: tuple[int, ...]
    target_weights: tuple[float, ...]
    r_bar: float


@dataclass(frozen=True)
class HeadFitResult:
    classes: tuple[str, ...]
    weights: np.ndarray
    bias: np.ndarray
    selected_epoch: int
    history: tuple[EpochRecord, ...]
    validation_support: dict[str, int]
    support_bands: dict[str, dict[str, Any]]
    requested: dict[str, Any]
    effective: dict[str, Any]
    cb_drw: CbDrwRecord | None = None

    def predict(self, features: np.ndarray) -> list[str]:
        logits = self.logits(features)
        return [self.classes[int(index)] for index in logits.argmax(axis=1)]

    def logits(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self.weights.shape[1]:
            raise ValueError(
                f"features must be (n, {self.weights.shape[1]}), got {matrix.shape}"
            )
        return matrix @ self.weights.T + self.bias

    def softmax(self, features: np.ndarray) -> np.ndarray:
        """Stable float64 softmax, the score the rejection path consumes."""
        logits = self.logits(features)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class LinearHead:
    classes: tuple[str, ...]
    weights: np.ndarray
    bias: np.ndarray
    feature_identity: dict[str, Any]
    settings: dict[str, Any]
    validation: dict[str, Any]
    #: The train/validation role evidence the fit consumed, for later checks.
    fit_roles: dict[str, dict[str, Any]] = field(default_factory=dict)

    def logits(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self.weights.shape[1]:
            raise FeatureIdentityMismatch(
                f"head expects {self.weights.shape[1]} feature dimensions, got "
                f"{matrix.shape}"
            )
        return matrix @ self.weights.T + self.bias

    def predict(self, features: np.ndarray) -> list[str]:
        return [self.classes[int(i)] for i in self.logits(features).argmax(axis=1)]

    def softmax(self, features: np.ndarray) -> np.ndarray:
        logits = self.logits(features)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------- helpers


def _class_order(labels: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(labels))


def _balanced_accuracy(
    predictions: Sequence[str], truth: Sequence[str], classes: Sequence[str]
) -> float:
    recalls = [
        value for value in _class_recalls(predictions, truth, classes).values()
        if value is not None
    ]
    return float(np.mean(recalls)) if recalls else 0.0


def _class_recalls(
    predictions: Sequence[str], truth: Sequence[str], classes: Sequence[str]
) -> dict[str, float | None]:
    """Per-class recall; a class absent from the truth rows stays unavailable."""
    recalls: dict[str, float | None] = {}
    for label in classes:
        indices = [i for i, value in enumerate(truth) if value == label]
        recalls[label] = (
            None
            if not indices
            else sum(1 for i in indices if predictions[i] == label) / len(indices)
        )
    return recalls


def _validate_support(
    train_labels: Sequence[str], val_labels: Sequence[str], classes: Sequence[str]
) -> None:
    missing = [label for label in classes if label not in set(train_labels)]
    if missing:
        raise ValueError(
            "every modeled class needs training support; missing: "
            + ", ".join(sorted(missing))
        )
    introduced = sorted(set(val_labels) - set(classes))
    if introduced:
        raise ValueError(
            "known validation must not introduce classes the training vocabulary "
            "does not contain: " + ", ".join(introduced)
        )


#: Fixed training-support bands (design §5.1); a band is assigned from training
#: counts only.
SUPPORT_BANDS = (("1-9", 1, 9), ("10-19", 10, 19), ("20+", 20, None))


def _support_bands(
    labels: Sequence[str], classes: Sequence[str]
) -> dict[str, dict[str, Any]]:
    counts = {label: sum(1 for value in labels if value == label) for label in classes}
    bands: dict[str, dict[str, Any]] = {}
    for name, low, high in SUPPORT_BANDS:
        members = {
            label: count
            for label, count in counts.items()
            if count >= low and (high is None or count <= high)
        }
        bands[name] = {"classes": len(members), "train_images": int(sum(members.values()))}
    return bands


def _support_band_recalls(
    counts: Mapping[str, int],
    recalls: Mapping[str, float | None],
    classes: Sequence[str],
) -> dict[str, float | None]:
    """Mean validation recall per band; a band without support is unavailable."""
    values: dict[str, float | None] = {}
    for name, low, high in SUPPORT_BANDS:
        members = [
            label
            for label in classes
            if counts[label] >= low and (high is None or counts[label] <= high)
        ]
        available = [recalls[label] for label in members if recalls[label] is not None]
        values[name] = float(np.mean(available)) if available else None
    return values


def _one_hot(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    index = {label: position for position, label in enumerate(classes)}
    matrix = np.zeros((len(labels), len(classes)), dtype=np.float64)
    for row, label in enumerate(labels):
        matrix[row, index[label]] = 1.0
    return matrix


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------- fit


def fit_linear_head(
    train_features,
    train_labels: Sequence[str],
    val_features,
    val_labels: Sequence[str],
    settings: Mapping[str, Any],
    *,
    long_tail: str = "none",
    steps_override: int | None = None,
    on_epoch: Callable[[EpochRecord], None] | None = None,
) -> HeadFitResult:
    """Fit one affine head over frozen features and select the best epoch.

    ``steps_override`` exists for tests that need a different CB-DRW horizon than
    the real training length; production callers never pass it.
    ``on_epoch`` receives each completed epoch record so a caller can persist
    progress; it runs after the record exists and before the next epoch.
    """
    if long_tail not in LONG_TAIL_MODES:
        raise ValueError(
            f"--long-tail must be one of: {', '.join(LONG_TAIL_MODES)}; got {long_tail!r}"
        )
    train_matrix = np.asarray(train_features, dtype=np.float64)
    val_matrix = np.asarray(val_features, dtype=np.float64)
    if train_matrix.ndim != 2 or val_matrix.ndim != 2:
        raise ValueError("features must be two-dimensional")
    if train_matrix.shape[1] != val_matrix.shape[1]:
        raise ValueError("training and validation features must share a width")
    if train_matrix.shape[0] != len(train_labels):
        raise ValueError("training labels must match the training feature rows")
    if val_matrix.shape[0] != len(val_labels):
        raise ValueError("validation labels must match the validation feature rows")

    classes = _class_order(train_labels)
    if len(classes) < 2:
        raise ValueError(
            "the closed-set head needs at least two classes in the training selection"
        )
    _validate_support(train_labels, val_labels, classes)

    requested = dict(settings)
    max_epochs = int(
        requested.get("max_epochs", CFG_DEFAULT_MAX_EPOCHS)
    )
    if max_epochs < 1:
        raise ValueError("--max-epochs must be a positive integer")
    learning_rate = float(requested.get("learning_rate", CFG_DEFAULT_LEARNING_RATE))
    weight_decay = float(requested.get("weight_decay", CFG_DEFAULT_WEIGHT_DECAY))
    seed = int(requested.get("seed", 0))
    batch_size = int(requested.get("batch_size", 32)) or 32

    counts = np.asarray([sum(1 for value in train_labels if value == c) for c in classes])
    counts_by_class = {
        label: int(count) for label, count in zip(classes, counts)
    }
    steps_per_epoch = max(1, int(np.ceil(len(train_labels) / batch_size)))
    total_steps = steps_override if steps_override is not None else steps_per_epoch * max_epochs
    use_cb_drw = long_tail == "cb-drw"
    # One dtype boundary: the shared helper returns a CPU float64 torch tensor
    # (MPS has no float64), and this fit only ever needs the numbers.
    target_weights = (
        effective_number_class_weights(counts).numpy() if use_cb_drw else None
    )
    training_counts = counts.astype(np.float64)

    rng = np.random.default_rng(seed)
    one_hot = _one_hot(train_labels, classes)
    weights = np.zeros((len(classes), train_matrix.shape[1]), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    history: list[EpochRecord] = []
    selected: EpochRecord | None = None
    # The selected epoch's parameters and reweighting state, snapshotted when it
    # wins: returning the last epoch's arrays would persist epoch N's metrics
    # beside epoch max_epochs-1's weights (design §5.1).
    best_weights = np.zeros_like(weights)
    best_bias = np.zeros_like(bias)
    best_steps = 0
    best_lambda = 0.0
    completed_steps = 0
    last_lambda = 0.0

    for epoch in range(max_epochs):
        order = rng.permutation(len(train_labels))
        epoch_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            logits = train_matrix[batch] @ weights.T + bias
            probabilities = _softmax_rows(logits)
            per_row = -np.log(
                np.clip((probabilities * one_hot[batch]).sum(axis=1), 1e-12, None)
            )
            if use_cb_drw:
                # The coefficient is evaluated at the pre-update step index, which
                # is exactly the index this update consumes.
                last_lambda = drw_lambda(completed_steps, total_steps)
                class_weights = 1.0 + last_lambda * (target_weights - 1.0)
                r_bar = float((class_weights * training_counts).sum() / training_counts.sum())
                loss = float(
                    (class_weights[np.asarray([classes.index(train_labels[i]) for i in batch])] * per_row).sum()
                    / (len(batch) * r_bar)
                )
                coefficient = class_weights / r_bar
            else:
                loss = float(per_row.mean())
                coefficient = np.ones(len(classes))
            epoch_losses.append(loss)

            index = {label: position for position, label in enumerate(classes)}
            row_weights = np.asarray(
                [coefficient[index[train_labels[i]]] for i in batch], dtype=np.float64
            )
            error = probabilities - one_hot[batch]
            weighted_error = error * row_weights[:, None]
            weights -= learning_rate * (weighted_error.T @ train_matrix[batch]) / len(batch)
            weights -= learning_rate * weight_decay * weights
            bias -= learning_rate * weighted_error.sum(axis=0) / len(batch)
            completed_steps += 1

        val_logits = val_matrix @ weights.T + bias
        val_probabilities = _softmax_rows(val_logits)
        predictions = [classes[int(i)] for i in val_probabilities.argmax(axis=1)]
        accuracy = float(np.mean([p == t for p, t in zip(predictions, val_labels)]))
        balanced = _balanced_accuracy(predictions, val_labels, classes)
        bands = _support_band_recalls(
            counts_by_class,
            _class_recalls(predictions, val_labels, classes),
            classes,
        )
        record = EpochRecord(
            epoch=epoch,
            balanced_accuracy=balanced,
            accuracy=accuracy,
            mean_loss=float(np.mean(epoch_losses)),
            validation_support={
                label: sum(1 for value in val_labels if value == label) for label in classes
            },
            mean_class_recall_1_9=bands["1-9"],
            mean_class_recall_10_19=bands["10-19"],
            mean_class_recall_20_plus=bands["20+"],
            completed_steps=completed_steps,
            last_lambda=last_lambda if use_cb_drw else None,
        )
        history.append(record)
        if on_epoch is not None:
            on_epoch(record)
        # Earlier epoch wins an exact tie: a later epoch must be strictly better.
        if selected is None or balanced > selected.balanced_accuracy:
            selected = record
            best_weights = weights.copy()
            best_bias = bias.copy()
            best_steps = completed_steps
            best_lambda = last_lambda

    assert selected is not None
    cb_drw = None
    if use_cb_drw:
        assert target_weights is not None
        final_weights = cb_drw_class_weights(
            torch.as_tensor(target_weights), best_steps, total_steps
        )
        r_bar = cb_drw_r_bar(final_weights, training_counts)
        cb_drw = CbDrwRecord(
            beta=CB_DRW_BETA,
            max_class_weight=CB_DRW_MAX_CLASS_WEIGHT,
            total_steps=total_steps,
            completed_steps=best_steps,
            pre_step_index=best_steps - 1,
            last_lambda=best_lambda,
            used_non_uniform_weights=best_lambda > 0.0,
            selected_before_effective_reweighting=best_lambda <= 0.0,
            train_counts=tuple(int(value) for value in counts),
            target_weights=tuple(float(value) for value in target_weights),
            r_bar=r_bar,
        )

    effective = {
        "seed": seed,
        "device": "cpu",
        "long_tail": long_tail,
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps if use_cb_drw else None,
        "completed_steps": completed_steps,
        "epochs_run": len(history),
        "class_order": list(classes),
        "cb_drw_schedule": (
            {
                "start_fraction": CB_DRW_START_FRACTION,
                "ramp_fraction": CB_DRW_RAMP_FRACTION,
            }
            if use_cb_drw
            else None
        ),
        "weighted_ce": weighted_ce is not None if use_cb_drw else False,
    }
    return HeadFitResult(
        classes=classes,
        weights=best_weights,
        bias=best_bias,
        selected_epoch=selected.epoch,
        history=tuple(history),
        validation_support=dict(selected.validation_support),
        support_bands=_support_bands(train_labels, classes),
        requested=requested,
        effective=effective,
        cb_drw=cb_drw,
    )


# --------------------------------------------------------------- save / load


def save_head(
    path: Path,
    result: HeadFitResult,
    *,
    feature_identity: Any,
    label_schema: Sequence[str],
    fit_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write an independent head checkpoint and return its artifact record."""
    if tuple(label_schema) != result.classes:
        raise ValueError(
            "the declared label schema must match the fitted class order: "
            f"{list(label_schema)} != {list(result.classes)}"
        )
    identity = _identity_record(feature_identity)
    if identity.get("width") not in (None, result.weights.shape[1]):
        raise FeatureIdentityMismatch(
            f"feature identity declares width {identity['width']} but the fitted "
            f"head consumes {result.weights.shape[1]}"
        )
    import torch

    payload = {
        "format_version": HEAD_FORMAT_VERSION,
        "classes": list(result.classes),
        "linear": {
            "weight": torch.as_tensor(result.weights, dtype=torch.float64),
            "bias": torch.as_tensor(result.bias, dtype=torch.float64),
        },
        "feature_identity": identity,
        "fit_roles": {name: dict(role) for name, role in (fit_roles or {}).items()},
        "settings": {
            "requested": _resolved_requested(result.requested),
            "effective": dict(result.effective),
        },
        "validation": {
            "selected_epoch": result.selected_epoch,
            "support": dict(result.validation_support),
            "support_bands": dict(result.support_bands),
            "history": [
                {
                    "epoch": row.epoch,
                    "balanced_accuracy": row.balanced_accuracy,
                    "accuracy": row.accuracy,
                    "mean_loss": row.mean_loss,
                    "support": dict(row.validation_support),
                    "mean_class_recall_1_9": row.mean_class_recall_1_9,
                    "mean_class_recall_10_19": row.mean_class_recall_10_19,
                    "mean_class_recall_20_plus": row.mean_class_recall_20_plus,
                    "completed_steps": row.completed_steps,
                    "last_lambda": row.last_lambda,
                }
                for row in result.history
            ],
        },
        "cb_drw": (
            {
                "beta": result.cb_drw.beta,
                "max_class_weight": result.cb_drw.max_class_weight,
                "total_steps": result.cb_drw.total_steps,
                "completed_steps": result.cb_drw.completed_steps,
                "pre_step_index": result.cb_drw.pre_step_index,
                "last_lambda": result.cb_drw.last_lambda,
                "used_non_uniform_weights": result.cb_drw.used_non_uniform_weights,
                "selected_before_effective_reweighting": (
                    result.cb_drw.selected_before_effective_reweighting
                ),
                "train_counts": list(result.cb_drw.train_counts),
                "target_weights": list(result.cb_drw.target_weights),
                "r_bar": result.cb_drw.r_bar,
            }
            if result.cb_drw is not None
            else None
        ),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    import hashlib

    return {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selected_epoch": result.selected_epoch,
        "classes": len(result.classes),
    }


import torch


def _resolved_requested(requested: Mapping[str, Any]) -> dict[str, Any]:
    """Requested values, with an omitted option recorded as the approved default.

    The file must answer "which numbers trained this head" without the caller
    having to know today's defaults, and an omitted option is not the same as an
    unset setting (master design §2.3).
    """
    resolved = dict(requested)
    resolved.setdefault("max_epochs", CFG_DEFAULT_MAX_EPOCHS)
    resolved.setdefault("learning_rate", CFG_DEFAULT_LEARNING_RATE)
    resolved.setdefault("weight_decay", CFG_DEFAULT_WEIGHT_DECAY)
    resolved.setdefault("long_tail", requested.get("long_tail", "none"))
    return resolved


#: Fields that decide whether two feature spaces are comparable (design §4.2).
IDENTITY_FIELDS = (
    "mode",
    "feature_id",
    "width",
    "checkpoint_sha256",
    "branch",
    "model_name",
    "embedding_head",
    "layer",
    "norm",
    "image_size",
    "eval_transform",
)


def _identity_record(identity: Any) -> dict[str, Any]:
    if hasattr(identity, "as_record"):
        return dict(identity.as_record())
    if isinstance(identity, Mapping):
        return dict(identity)
    raise TypeError(f"unsupported feature identity {type(identity).__name__}")


def load_head(path: Path, *, feature_identity: Any) -> LinearHead:
    """Load a head and refuse a different feature space or class schema."""
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"head checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - any unreadable file is an input error
        raise ValueError(f"cannot read head checkpoint {path}: {exc}") from exc
    if not isinstance(payload, Mapping) or "format_version" not in payload:
        raise ValueError(f"{path} is not a downstream head checkpoint")
    if int(payload["format_version"]) != HEAD_FORMAT_VERSION:
        raise ValueError(
            f"head format version {payload['format_version']} is not supported "
            f"(expected {HEAD_FORMAT_VERSION}); retrain the head"
        )
    recorded = dict(payload["feature_identity"])
    expected = _identity_record(feature_identity)
    width = int(payload["linear"]["weight"].shape[1])
    # ``sha256`` is provenance of the consumed table, not comparability: a
    # different selection legitimately has different bytes (design §4.2).
    mismatches = [
        name
        for name in IDENTITY_FIELDS
        if expected.get(name) not in (None, recorded.get(name))
    ]
    if "width" not in mismatches and recorded.get("width") not in (None, width):
        mismatches.append("width")
    if expected.get("width") not in (None, width):
        mismatches.append("width")
    if mismatches:
        raise FeatureIdentityMismatch(
            "the head was fitted on a different feature space: "
            + ", ".join(sorted(set(mismatches)))
            + f" (recorded={recorded}, requested={expected}); retrain the head "
            "instead of reusing incompatible weights"
        )
    return LinearHead(
        classes=tuple(payload["classes"]),
        weights=payload["linear"]["weight"].numpy(),
        bias=payload["linear"]["bias"].numpy(),
        feature_identity=recorded,
        settings=dict(payload["settings"]),
        validation=dict(payload["validation"]),
        fit_roles=dict(payload.get("fit_roles") or {}),
    )