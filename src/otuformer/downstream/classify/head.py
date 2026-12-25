"""Frozen-feature linear head: fit, select, save, reload (design §5.1).

The head is one affine layer over frozen features. Training is a plain
multiclass cross-entropy loop; ``--long-tail cb-drw`` reweights the unreduced CE
with the shared effective-number weights, cap and ramp from
:mod:`otuformer.training.class_weights`. Nothing here builds, loads or unfreezes
a backbone.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from otuformer.training.lr_ledger import (
    LR_SCHEDULES,
    apply_group_lr,
    build_group_lr_state,
    extend_group_lr_state,
    validate_group_lr_state,
)
from otuformer.training.class_weights import (
    CB_DRW_MAX_CLASS_WEIGHT,
    CB_DRW_BETA,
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
DRW_DEFAULT_FRACTIONS = (0.2, 0.1)

FINAL_CLS_SOURCE_KIND = "final-cls-encoder"
FINAL_CLS_BRANCH = "final-cls"
ENCODER_BINDING_FIELDS = ("sha256", "format", "selected_epoch", "run_id")
LONG_TAIL_MODES = ("none", "cb-drw")


class FeatureIdentityMismatch(ValueError):
    """A head is being loaded against a different feature space."""


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    balanced_accuracy: float
    accuracy: float
    mean_loss: float | None
    validation_support: dict[str, int] = field(default_factory=dict)
    #: Mean validation class recall inside each fixed training-support band.
    mean_class_recall_1_9: float | None = None
    mean_class_recall_10_19: float | None = None
    mean_class_recall_20_plus: float | None = None
    #: Cumulative optimizer updates after this epoch, and the lambda its last
    #: update actually used (``None`` for plain CE).
    completed_steps: int = 0
    last_lambda: float | None = None
    #: Completed-epoch reporting fields appended to the history CSV contract.
    total_epochs: int | None = None
    selected_epoch: int | None = None
    monitor: str | None = None
    monitor_value: float | None = None
    best_value: float | None = None
    elapsed_seconds: float | None = None
    head_lr: float | None = None
    backbone_lr: float | None = None
    readout_lr: float | None = None


def _applied_group_lrs(
    descriptors: Sequence[Mapping[str, Any]], optimizer: torch.optim.Optimizer, *, updated: bool
) -> dict[str, float | None]:
    values: dict[str, float | None] = {"head_lr": None, "backbone_lr": None, "readout_lr": None}
    if not updated:
        return values
    for descriptor, group in zip(descriptors, optimizer.param_groups):
        key = f"{descriptor['name']}_lr"
        if key in values:
            values[key] = float(group["lr"])
    return values


@dataclass(frozen=True)
class CbDrwRecord:
    """What the selected checkpoint's reweighting actually did."""

    beta: float
    max_class_weight: float
    total_steps: int
    completed_steps: int
    pre_step_index: int
    last_lambda: float
    #: Whether any update up to the selected checkpoint actually used class
    #: weights that differ across classes (a positive lambda alone does not).
    used_non_uniform_weights: bool
    #: Whether any update in the whole completed run used non-uniform weights.
    any_non_uniform_weights: bool
    selected_before_effective_reweighting: bool
    #: True when the training counts give every class the same target weight.
    uniform_class_weights: bool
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
    cb_drw: CbDrwRecord | None
    #: The selected epoch's backbone for an online adapted fit (``None`` when
    #: the encoder is frozen, which publishes no local encoder copy).
    best_backbone: dict[str, torch.Tensor] | None = None
    readout_state: dict[str, torch.Tensor] | None = None
    best_readout_state: dict[str, torch.Tensor] | None = None
    best_completed_steps: int | None = None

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
    source_sha256: str = ""
    #: The consumed final-CLS encoder binding (``None`` for a legacy source).
    encoder_binding: dict[str, Any] | None = None
    #: The immutable fitted-readout binding (``None`` for a non-readout head).
    readout_binding: dict[str, Any] | None = None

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
    uncovered = sorted(set(classes) - set(val_labels))
    if uncovered:
        raise ValueError(
            "known validation must cover every training class; missing: "
            + ", ".join(uncovered)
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


# ----------------------------------------------------------------------- fit



def _final_cls_features(encoder, images):
    """The raw final-normalized CLS readout of the current encoder."""
    backbone = getattr(encoder, "backbone", encoder)
    features = backbone.forward_features(images)
    if isinstance(features, dict):
        features = features["x"]
    return features[:, 0]


def _capture_device_rng(device: torch.device) -> dict[str, Any]:
    """Torch CPU state plus the active accelerator state where applicable."""
    state: dict[str, Any] = {"cpu": torch.random.get_rng_state().clone()}
    if device.type == "cuda":
        state["cuda"] = [item.clone() for item in torch.cuda.get_rng_state_all()]
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state().clone()
    return state


def _validate_device_rng_structure(state: Mapping[str, Any]) -> None:
    """Validate every present saved stream without checking target hardware."""
    from ...utils.reproducibility import (
        validate_loader_rng_state,
        validate_rng_tensor_state,
    )

    if not isinstance(state, Mapping):
        raise ValueError("saved device RNG state must be a mapping")
    if "cpu" not in state:
        raise ValueError("saved device RNG state is missing the CPU generator")
    unknown = set(state) - {"cpu", "cuda", "mps"}
    if unknown:
        raise ValueError(
            f"saved device RNG state has unknown streams: {sorted(unknown)}"
        )
    validate_loader_rng_state(state["cpu"], label="device RNG state cpu")
    if "cuda" in state:
        entries = state["cuda"]
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError(
                "saved device RNG state cuda must be a nonempty sequence"
            )
        for index, entry in enumerate(entries):
            validate_rng_tensor_state(
                entry, label=f"device RNG state cuda[{index}]"
            )
    if "mps" in state:
        validate_rng_tensor_state(state["mps"], label="device RNG state mps")


def _validate_device_rng(
    state: Mapping[str, Any],
    device: torch.device,
    *,
    strict: bool = False,
    warn: bool = True,
) -> None:
    """Validate saved streams structurally and check the target requirement.

    Present target streams are always validated against the target hardware.
    Missing target accelerator state is a hard error only for strict replay;
    ordinary cross-device or legacy continuation warns and keeps the existing
    target-device policy. Malformed present streams always reject.
    """
    _validate_device_rng_structure(state)
    target = device.type
    if target == "cuda":
        if "cuda" not in state:
            if strict:
                raise ValueError(
                    "saved device RNG state is missing the CUDA generator"
                )
            if warn:
                print(
                    "[Warning] saved device RNG state has no CUDA generator for "
                    "the target device; continuing best-effort with the "
                    "target-device RNG policy."
                )
            return
        if not torch.cuda.is_available():
            raise RuntimeError(
                "saved device RNG state requires an available CUDA device"
            )
        entries = state["cuda"]
        templates = torch.cuda.get_rng_state_all()
        if len(entries) != len(templates):
            raise ValueError(
                "saved device RNG state does not match the CUDA device count"
            )
        for index, (entry, template) in enumerate(zip(entries, templates)):
            if entry.numel() != template.numel():
                raise ValueError(
                    f"saved device RNG state cuda[{index}] has the wrong size"
                )
        return
    if target == "mps":
        if "mps" not in state:
            if strict:
                raise ValueError(
                    "saved device RNG state is missing the MPS generator"
                )
            if warn:
                print(
                    "[Warning] saved device RNG state has no MPS generator for "
                    "the target device; continuing best-effort with the "
                    "target-device RNG policy."
                )
            return
        if not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError(
                "saved device RNG state requires an available MPS device"
            )
        entry = state["mps"]
        if entry.numel() != torch.mps.get_rng_state().numel():
            raise ValueError("saved device RNG state mps has the wrong size")
        return
    if target == "cpu":
        if ("cuda" in state or "mps" in state) and warn:
            print(
                "[Warning] saved device RNG state records incompatible "
                "accelerator streams for the CPU target; skipping them and "
                "continuing best-effort with the target-device RNG policy."
            )
        return
    raise ValueError(f"unsupported device RNG target {target!r}")


def _restore_device_rng(
    state: Mapping[str, Any],
    device: torch.device,
    *,
    strict: bool = False,
    warn: bool = True,
) -> None:
    _validate_device_rng(state, device, strict=strict, warn=warn)
    torch.random.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    elif device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def _resume_device_rng_strict(
    resume_state: Mapping[str, Any],
    settings: Mapping[str, Any] | None,
    strict: bool,
) -> bool:
    saved = resume_state.get("reproducibility")
    return bool(
        strict
        or (isinstance(saved, Mapping) and saved.get("deterministic") is True)
        or (isinstance(settings, Mapping) and settings.get("deterministic") is True)
    )


def _lr_parameter_names(linear, online_encoder) -> dict[int, str]:
    """Canonical names for the classify LR groups' parameters."""
    names = {id(linear.weight): "head.weight", id(linear.bias): "head.bias"}
    if online_encoder is not None:
        for name, parameter in online_encoder.named_parameters():
            names[id(parameter)] = name
    return names


def _saved_lr_layout(state, optimizer, linear, online_encoder):
    """Prove a recorded group layout still names this optimizer, in order."""
    stored = state.get("groups")
    if isinstance(stored, (str, bytes)) or not stored:
        raise ValueError("saved LR state must hold ordered groups")
    if len(stored) != len(optimizer.param_groups):
        raise ValueError(
            f"resume requires the recorded {len(stored)} optimizer group(s), "
            f"the resolved layout has {len(optimizer.param_groups)}"
        )
    names = _lr_parameter_names(linear, online_encoder)
    descriptors = []
    for index, (group, parameter_group) in enumerate(
        zip(stored, optimizer.param_groups)
    ):
        actual = [names.get(id(parameter)) for parameter in parameter_group["params"]]
        if actual != list(group["parameter_names"]):
            raise ValueError(
                f"resume requires optimizer group {index} to keep its recorded "
                "trainable parameter set"
            )
        descriptors.append(
            {
                "name": group["name"],
                "parameter_names": list(group["parameter_names"]),
                "base_lr": float(group["base_lr"]),
            }
        )
    validate_group_lr_state(state, descriptors)
    return descriptors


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
    resume_state: Mapping[str, Any] | None = None,
    on_snapshot: Callable[[dict[str, Any]], None] | None = None,
    snapshot_interval: int = 1,
    epoch_features: Callable[[int], np.ndarray] | None = None,
    online_encoder: torch.nn.Module | None = None,
    train_batches: Callable[[int, Sequence[int]], Any] | None = None,
    val_batches: Callable[[], Any] | None = None,
    strict_device_rng: bool = False,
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
    online = online_encoder is not None
    if online and (train_batches is None or val_batches is None):
        raise ValueError(
            "online fitting needs both a training and a validation batch source"
        )
    if online and (epoch_features is not None or steps_override is not None):
        raise ValueError(
            "online fitting cannot use precomputed features or a steps override"
        )
    val_matrix = np.asarray(val_features, dtype=np.float64)
    train_matrix = None if epoch_features is not None else np.asarray(train_features, dtype=np.float64)
    if val_matrix.ndim != 2 or (train_matrix is not None and train_matrix.ndim != 2):
        raise ValueError("features must be two-dimensional")
    train_shape = (len(train_labels), val_matrix.shape[1]) if train_matrix is None else train_matrix.shape
    if not np.isfinite(val_matrix).all() or (train_matrix is not None and not np.isfinite(train_matrix).all()):
        raise ValueError("features must be finite")
    if train_shape[1] != val_matrix.shape[1]:
        raise ValueError("training and validation features must share a width")
    if train_shape[0] != len(train_labels):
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
    fractions = (
        float(requested.get("drw_start_fraction", DRW_DEFAULT_FRACTIONS[0])),
        float(requested.get("drw_ramp_fraction", DRW_DEFAULT_FRACTIONS[1])),
    )
    if not all(0 <= f <= 1 for f in fractions) or sum(fractions) > 1:
        raise ValueError("CB-DRW fractions must be in [0, 1] and sum to at most one")
    schedule_fractions = tuple(Fraction(str(value)) for value in fractions)
    monitor = str(requested.get("monitor", "accuracy"))
    if monitor not in ("accuracy", "balanced-accuracy"):
        raise ValueError("--select-by must be accuracy or balanced-accuracy")
    patience = requested.get("early_stopping_patience")
    if patience is not None and patience < 1:
        raise ValueError("--early-stopping-patience must be positive")
    stale_epochs = 0
    stop_reason = "max_epochs"
    best_score = -float("inf")
    # One dtype boundary: the shared helper returns a CPU float64 torch tensor
    # (MPS has no float64), and this fit only ever needs the numbers.
    target_weights = (
        effective_number_class_weights(counts).numpy() if use_cb_drw else None
    )
    training_counts = counts.astype(np.float64)

    rng = np.random.default_rng(seed)
    class_indices = {label: position for position, label in enumerate(classes)}
    targets = torch.tensor([class_indices[label] for label in train_labels])
    train_tensor = None if train_matrix is None else torch.from_numpy(train_matrix)
    val_tensor = torch.from_numpy(val_matrix)
    lr_schedule = str(requested.get("lr_schedule") or "constant")
    if lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"unknown --lr-schedule {lr_schedule!r}")
    warmup_epochs = float(requested.get("warmup_epochs", 0.0) or 0.0)
    if not np.isfinite(warmup_epochs) or warmup_epochs < 0:
        raise ValueError("--warmup-epochs must be finite and non-negative")
    backbone_learning_rate = requested.get("backbone_learning_rate")
    device = torch.device("cpu")
    if online:
        device = next(online_encoder.parameters()).device
        head_parameters = [
            parameter for parameter in online_encoder.parameters() if parameter.requires_grad
        ]
        if not head_parameters:
            raise ValueError(
                "online fitting needs at least one trainable encoder block; "
                "--trainable-blocks 0 keeps the frozen feature path"
            )
        with torch.no_grad():
            linear = torch.nn.Linear(
                train_shape[1], len(classes), dtype=torch.float32, device=device
            )
            linear.weight.zero_()
            linear.bias.zero_()
        if backbone_learning_rate is None:
            raise ValueError(
                "online fitting requires --backbone-learning-rate"
            )
        backbone_names = [
            name
            for name, parameter in online_encoder.named_parameters()
            if parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": list(linear.parameters()), "lr": learning_rate},
                {"params": head_parameters, "lr": float(backbone_learning_rate)},
            ],
            weight_decay=weight_decay,
        )
        lr_descriptors = [
            {
                "name": "head",
                "parameter_names": ["head.weight", "head.bias"],
                "base_lr": learning_rate,
            },
            {
                "name": "backbone",
                "parameter_names": backbone_names,
                "base_lr": float(backbone_learning_rate),
            },
        ]
    else:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            linear = torch.nn.Linear(train_shape[1], len(classes), dtype=torch.float64)
            linear.weight.zero_()
            linear.bias.zero_()
        optimizer = torch.optim.AdamW(
            linear.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        lr_descriptors = [
            {
                "name": "head",
                "parameter_names": ["head.weight", "head.bias"],
                "base_lr": learning_rate,
            }
        ]
    # One scalar LR ledger per optimizer group, independent of the CB-DRW step
    # index. A recorded ledger wins on resume; a missing one is the historical
    # constant trajectory.
    saved_lr_state = (
        resume_state.get("lr_schedule_state") if resume_state is not None else None
    )
    if saved_lr_state is not None:
        lr_state = dict(saved_lr_state)
        lr_descriptors = _saved_lr_layout(lr_state, optimizer, linear, online_encoder)
        recorded_max = int(lr_state["groups"][0]["ledger"]["max_epochs"])
        if max_epochs > recorded_max:
            lr_state = extend_group_lr_state(lr_state, max_epochs=max_epochs)
        lr_schedule = str(lr_state["groups"][0]["ledger"]["schedule"])
    else:
        lr_state = build_group_lr_state(
            lr_descriptors,
            schedule=lr_schedule,
            updates_per_epoch=steps_per_epoch,
            max_epochs=max_epochs,
            warmup_epochs=warmup_epochs,
        )
    # The frozen historical path is exactly constant-LR: apply the ledger only
    # where the schedule can differ from the constructed optimizer LR.
    apply_ledger = online or lr_schedule != "constant"
    cross_entropy = torch.nn.CrossEntropyLoss(reduction="none")
    history: list[EpochRecord] = []
    selected: EpochRecord | None = None
    # The selected epoch's parameters and reweighting state, snapshotted when it
    # wins: returning the last epoch's arrays would persist epoch N's metrics
    # beside epoch max_epochs-1's weights (design §5.1).
    best_weights = linear.weight.detach().to("cpu", torch.float64).numpy().copy()
    best_bias = linear.bias.detach().to("cpu", torch.float64).numpy().copy()
    best_backbone = (
        {
            key: value.detach().to("cpu").clone()
            for key, value in online_encoder.backbone.state_dict().items()
        }
        if online
        else None
    )
    best_steps = 0
    best_lambda = 0.0
    completed_steps = 0
    last_lambda = 0.0
    used_non_uniform_any = False
    best_non_uniform = False
    uniform_class_weights = bool(
        target_weights is not None and float(np.ptp(target_weights)) == 0.0
    )

    if resume_state is not None:
        linear.load_state_dict(resume_state["linear"])
        optimizer.load_state_dict(resume_state["optimizer"])
        rng.bit_generator.state = resume_state["rng"]
        history = [EpochRecord(**row) for row in resume_state["history"]]
        selected = history[resume_state["selected_epoch"] - 1]
        best_weights = resume_state["best_weight"].numpy().copy()
        best_bias = resume_state["best_bias"].numpy().copy()
        best_score = resume_state["best_score"]
        best_steps = selected.completed_steps
        best_lambda = selected.last_lambda or 0.0
        best_non_uniform = resume_state["best_non_uniform"]
        used_non_uniform_any = resume_state["used_non_uniform_any"]
        completed_steps = resume_state["completed_steps"]
        total_steps = resume_state["total_steps"]
        stale_epochs = 0 if resume_state["stop_reason"] == "patience" else resume_state["stale_epochs"]
        if not apply_ledger and lr_state["completed_updates"] > 0:
            # Never rewriting the LR is not the same as never checking it: a
            # loaded optimizer whose applied LR contradicts the recorded ledger
            # fails before any update.
            from otuformer.training.lr_ledger import verify_group_lr

            verify_group_lr(lr_state, optimizer)
        if online:
            online_encoder.backbone.load_state_dict(
                resume_state["backbone"], strict=True
            )
            best_backbone = {
                key: value.detach().to("cpu").clone()
                for key, value in resume_state["best_backbone"].items()
            }
            _restore_device_rng(
                resume_state["device_rng"],
                device,
                strict=_resume_device_rng_strict(
                    resume_state, settings, strict_device_rng
                ),
            )
    from otuformer.utils.progress import progress

    for epoch in progress(range(len(history) + 1, max_epochs + 1), desc="Classify train", unit="epoch"):
        epoch_started = time.monotonic()
        epoch_start_steps = completed_steps
        if epoch_features is not None:
            matrix = np.asarray(epoch_features(epoch), dtype=np.float64)
            if matrix.shape != train_shape or not np.isfinite(matrix).all():
                raise ValueError("augmented training features must be finite and match the original shape")
            train_tensor = torch.from_numpy(matrix)
        order = rng.permutation(len(train_labels))
        epoch_losses: list[float] = []
        if online:
            # The encoder stays in eval mode everywhere (dropout/stochastic
            # depth/buffers) while its selected blocks receive gradients.
            online_encoder.eval()
            for images, batch_positions in train_batches(epoch, order):
                batch = torch.as_tensor(list(batch_positions), dtype=torch.long)
                labels = targets[batch].to(device)
                optimizer.zero_grad(set_to_none=True)
                features = _final_cls_features(online_encoder, images.to(device))
                per_row = cross_entropy(linear(features.to(torch.float32)), labels)
                if use_cb_drw:
                    last_lambda = drw_lambda(
                        completed_steps, total_steps, fractions=schedule_fractions
                    )
                    class_weights = 1.0 + last_lambda * (target_weights - 1.0)
                    used_non_uniform_any |= float(np.ptp(class_weights)) > 0.0
                    cpu_weights = torch.from_numpy(class_weights)
                    r_bar = cb_drw_r_bar(cpu_weights, training_counts)
                    loss = weighted_ce(
                        per_row,
                        labels,
                        cpu_weights.to(device=per_row.device, dtype=per_row.dtype),
                        r_bar,
                    )
                else:
                    loss = per_row.mean()
                epoch_losses.append(loss.item())
                loss.backward()
                if apply_ledger:
                    apply_group_lr(lr_state, optimizer)
                optimizer.step()
                lr_state["completed_updates"] += 1
                completed_steps += 1
            predictions = []
            with torch.no_grad():
                for images, _positions in val_batches():
                    features = _final_cls_features(online_encoder, images.to(device))
                    logits = linear(features.to(torch.float32))
                    predictions.extend(
                        classes[i] for i in logits.argmax(dim=1).tolist()
                    )
            if len(predictions) != len(val_labels):
                raise ValueError(
                    "online validation produced "
                    f"{len(predictions)} row(s) for {len(val_labels)} label(s)"
                )
        else:
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                labels = targets[batch]
                per_row = cross_entropy(linear(train_tensor[batch]), labels)
                if use_cb_drw:
                    last_lambda = drw_lambda(completed_steps, total_steps, fractions=schedule_fractions)
                    class_weights = 1.0 + last_lambda * (target_weights - 1.0)
                    used_non_uniform_any |= float(np.ptp(class_weights)) > 0.0
                    class_weights = torch.from_numpy(class_weights)
                    r_bar = cb_drw_r_bar(class_weights, training_counts)
                    loss = weighted_ce(per_row, labels, class_weights, r_bar)
                else:
                    loss = per_row.mean()
                epoch_losses.append(loss.item())
                loss.backward()
                if apply_ledger:
                    apply_group_lr(lr_state, optimizer)
                optimizer.step()
                lr_state["completed_updates"] += 1
                completed_steps += 1

            with torch.no_grad():
                predictions = [classes[i] for i in linear(val_tensor).argmax(dim=1).tolist()]
        accuracy = float(np.mean([p == t for p, t in zip(predictions, val_labels)]))
        balanced = _balanced_accuracy(predictions, val_labels, classes)
        bands = _support_band_recalls(
            counts_by_class,
            _class_recalls(predictions, val_labels, classes),
            classes,
        )
        score = accuracy if monitor == "accuracy" else balanced
        record = EpochRecord(
            epoch=epoch,
            balanced_accuracy=balanced,
            accuracy=accuracy,
            mean_loss=float(np.mean(epoch_losses)) if epoch_losses else None,
            validation_support={
                label: sum(1 for value in val_labels if value == label) for label in classes
            },
            mean_class_recall_1_9=bands["1-9"],
            mean_class_recall_10_19=bands["10-19"],
            mean_class_recall_20_plus=bands["20+"],
            completed_steps=completed_steps,
            last_lambda=last_lambda if use_cb_drw else None,
            total_epochs=max_epochs,
            selected_epoch=(
                epoch
                if score > best_score
                else (selected.epoch if selected is not None else epoch)
            ),
            monitor=monitor,
            monitor_value=score,
            best_value=score if score > best_score else best_score,
            elapsed_seconds=time.monotonic() - epoch_started,
            **_applied_group_lrs(
                lr_descriptors, optimizer, updated=completed_steps > epoch_start_steps
            ),
        )
        history.append(record)
        # Earlier epoch wins an exact tie: a later epoch must be strictly better.
        if score > best_score:
            best_score = score
            stale_epochs = 0
            selected = record
            best_weights = linear.weight.detach().to("cpu", torch.float64).numpy().copy()
            best_bias = linear.bias.detach().to("cpu", torch.float64).numpy().copy()
            if online:
                best_backbone = {
                    key: value.detach().to("cpu").clone()
                    for key, value in online_encoder.backbone.state_dict().items()
                }
            best_steps = completed_steps
            best_lambda = last_lambda
            # The selected checkpoint's update history, not the run end.
            best_non_uniform = used_non_uniform_any
        elif not use_cb_drw or uniform_class_weights or last_lambda == 1.0:
            stale_epochs += 1
            if patience is not None and stale_epochs >= patience:
                stop_reason = "patience"
        if on_epoch is not None:
            on_epoch(record)
        if on_snapshot is not None and (epoch % snapshot_interval == 0 or stop_reason == "patience" or epoch == max_epochs):
            state = dict(
                epoch=epoch, completed_steps=completed_steps, total_steps=total_steps,
                linear=linear.state_dict(), optimizer=optimizer.state_dict(),
                rng=rng.bit_generator.state, history=[asdict(row) for row in history],
                selected_epoch=selected.epoch, best_score=best_score,
                best_weight=torch.from_numpy(best_weights), best_bias=torch.from_numpy(best_bias),
                used_non_uniform_any=used_non_uniform_any, best_non_uniform=best_non_uniform,
                stale_epochs=stale_epochs,
                stop_reason=stop_reason if stop_reason == "patience" or epoch == max_epochs else None,
                numeric_mode="online-float32" if online else "frozen-cpu-float64",
                lr_schedule_state=copy.deepcopy(lr_state),
                augmentation_state=dict(requested.get("augmentation_state") or {}),
            )
            if online:
                state["backbone"] = {
                    key: value.detach().to("cpu").clone()
                    for key, value in online_encoder.backbone.state_dict().items()
                }
                state["best_backbone"] = {
                    key: value.to("cpu").clone() for key, value in best_backbone.items()
                }
                state["device_rng"] = _capture_device_rng(device)
            on_snapshot(state)
        if stop_reason == "patience":
            break

    assert selected is not None
    cb_drw = None
    if use_cb_drw:
        assert target_weights is not None
        final_weights = torch.from_numpy(1.0 + best_lambda * (target_weights - 1.0))
        r_bar = cb_drw_r_bar(final_weights, training_counts)
        cb_drw = CbDrwRecord(
            beta=CB_DRW_BETA,
            max_class_weight=CB_DRW_MAX_CLASS_WEIGHT,
            total_steps=total_steps,
            completed_steps=best_steps,
            pre_step_index=best_steps - 1,
            last_lambda=best_lambda,
            used_non_uniform_weights=best_non_uniform,
            any_non_uniform_weights=used_non_uniform_any,
            selected_before_effective_reweighting=not best_non_uniform,
            uniform_class_weights=uniform_class_weights,
            train_counts=tuple(int(value) for value in counts),
            target_weights=tuple(float(value) for value in target_weights),
            r_bar=r_bar,
        )

    effective = {
        "seed": seed,
        "device": str(device),
        "numeric_mode": "online-float32" if online else "frozen-cpu-float64",
        "optimizer": "adamw",
        "monitor": monitor,
        "best_score": best_score,
        "early_stopping_patience": patience,
        "stop_reason": stop_reason,
        "long_tail": long_tail,
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps if use_cb_drw else None,
        "completed_steps": completed_steps,
        "epochs_run": len(history),
        "class_order": list(classes),
        "cb_drw_schedule": (
            {
                "start_fraction": fractions[0],
                "ramp_fraction": fractions[1],
            }
            if use_cb_drw
            else None
        ),
        "weighted_ce": use_cb_drw,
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
        best_backbone=best_backbone,
    )


def fit_cls_readout_head(
    train_labels: Sequence[str],
    val_labels: Sequence[str],
    settings: Mapping[str, Any],
    *,
    contract,
    readout_module,
    online_encoder: torch.nn.Module | None = None,
    train_batches: Callable[[int, Sequence[int]], Any] | None = None,
    val_batches: Callable[[], Any] | None = None,
    frozen_train_sources: Callable[[int], tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    frozen_val_sources: Callable[[], tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    source_cache_identity: Mapping[str, Any] | None = None,
    on_epoch: Callable[[EpochRecord], None] | None = None,
    resume_state: Mapping[str, Any] | None = None,
    on_snapshot: Callable[[dict[str, Any]], None] | None = None,
    snapshot_interval: int = 1,
    strict_device_rng: bool = False,
) -> HeadFitResult:
    """Fit a global-CLS readout plus affine head for classification."""
    from otuformer.training.lr_ledger import (
        apply_group_lr,
        build_group_lr_state,
        extend_group_lr_state,
        verify_group_lr,
    )
    from otuformer.vision.cls_readout import ClsReadoutSources

    online = online_encoder is not None
    if online:
        if train_batches is None or val_batches is None:
            raise ValueError("online readout fitting needs train and validation batches")
    elif frozen_train_sources is None or frozen_val_sources is None:
        raise ValueError("frozen readout fitting needs train and validation source providers")
    classes = _class_order(train_labels)
    if len(classes) < 2:
        raise ValueError("the closed-set head needs at least two classes in the training selection")
    _validate_support(train_labels, val_labels, classes)
    requested = dict(settings)
    max_epochs = int(requested.get("max_epochs", CFG_DEFAULT_MAX_EPOCHS))
    if max_epochs < 1:
        raise ValueError("--max-epochs must be a positive integer")
    learning_rate = float(requested.get("learning_rate", CFG_DEFAULT_LEARNING_RATE))
    weight_decay = float(requested.get("weight_decay", CFG_DEFAULT_WEIGHT_DECAY))
    seed = int(requested.get("seed", 0))
    batch_size = int(requested.get("batch_size", 32)) or 32
    counts = np.asarray([sum(1 for value in train_labels if value == c) for c in classes])
    counts_by_class = {label: int(count) for label, count in zip(classes, counts)}
    steps_per_epoch = max(1, int(np.ceil(len(train_labels) / batch_size)))
    total_steps = steps_per_epoch * max_epochs
    use_cb_drw = requested.get("long_tail", "none") == "cb-drw"
    if str(requested.get("long_tail", "none")) not in LONG_TAIL_MODES:
        raise ValueError(f"unknown long-tail mode {requested.get('long_tail')!r}")
    fractions = (
        float(requested.get("drw_start_fraction", DRW_DEFAULT_FRACTIONS[0])),
        float(requested.get("drw_ramp_fraction", DRW_DEFAULT_FRACTIONS[1])),
    )
    if not all(0 <= f <= 1 for f in fractions) or sum(fractions) > 1:
        raise ValueError("CB-DRW fractions must be in [0, 1] and sum to at most one")
    schedule_fractions = tuple(Fraction(str(value)) for value in fractions)
    monitor = str(requested.get("monitor", "accuracy"))
    if monitor not in ("accuracy", "balanced-accuracy"):
        raise ValueError("--select-by must be accuracy or balanced-accuracy")
    patience = requested.get("early_stopping_patience")
    if patience is not None and patience < 1:
        raise ValueError("--early-stopping-patience must be positive")
    target_weights = effective_number_class_weights(counts).numpy() if use_cb_drw else None
    training_counts = counts.astype(np.float64)
    rng = np.random.default_rng(seed)
    class_indices = {label: position for position, label in enumerate(classes)}
    targets = torch.tensor([class_indices[label] for label in train_labels])
    lr_schedule = str(requested.get("lr_schedule") or "constant")
    from otuformer.training.lr_ledger import LR_SCHEDULES

    if lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"unknown --lr-schedule {lr_schedule!r}")
    warmup_epochs = float(requested.get("warmup_epochs", 0.0) or 0.0)
    if not np.isfinite(warmup_epochs) or warmup_epochs < 0:
        raise ValueError("--warmup-epochs must be finite and non-negative")
    backbone_learning_rate = requested.get("backbone_learning_rate")
    width = int(contract.representations[0].channels)
    readout_parameters = list(readout_module.parameters())
    if online:
        device = next(online_encoder.parameters()).device
        readout_module.to(device)
        with torch.no_grad():
            linear = torch.nn.Linear(width, len(classes), dtype=torch.float32, device=device)
            linear.weight.zero_()
            linear.bias.zero_()
        backbone_parameters = [p for p in online_encoder.parameters() if p.requires_grad]
        if not backbone_parameters:
            raise ValueError("online readout fitting needs trainable encoder blocks")
        if backbone_learning_rate is None:
            raise ValueError("online fitting requires --backbone-learning-rate")
        backbone_names = [name for name, p in online_encoder.named_parameters() if p.requires_grad]
        groups = [
            {"params": list(linear.parameters()), "lr": learning_rate},
            {"params": backbone_parameters, "lr": float(backbone_learning_rate)},
        ]
        descriptors = [
            {"name": "head", "parameter_names": ["head.weight", "head.bias"], "base_lr": learning_rate},
            {"name": "backbone", "parameter_names": backbone_names, "base_lr": float(backbone_learning_rate)},
        ]
        if readout_parameters:
            groups.append({"params": readout_parameters, "lr": learning_rate})
            descriptors.append({
                "name": "readout",
                "parameter_names": ["readout.layer_weight_logits"],
                "base_lr": learning_rate,
            })
        optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
        numeric_mode = "online-float32"
    else:
        device = torch.device("cpu")
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            linear = torch.nn.Linear(width, len(classes), dtype=torch.float64)
            linear.weight.zero_()
            linear.bias.zero_()
        groups = [{"params": list(linear.parameters()), "lr": learning_rate}]
        descriptors = [
            {"name": "head", "parameter_names": ["head.weight", "head.bias"], "base_lr": learning_rate}
        ]
        if readout_parameters:
            groups.append({"params": readout_parameters, "lr": learning_rate})
            descriptors.append({
                "name": "readout",
                "parameter_names": ["readout.layer_weight_logits"],
                "base_lr": learning_rate,
            })
        optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
        numeric_mode = "frozen-cpu-float64"
    saved_lr_state = resume_state.get("lr_schedule_state") if resume_state is not None else None
    if saved_lr_state is not None:
        lr_state = dict(saved_lr_state)
        recorded_max = int(lr_state["groups"][0]["ledger"]["max_epochs"])
        if max_epochs > recorded_max:
            lr_state = extend_group_lr_state(lr_state, max_epochs=max_epochs)
        lr_schedule = str(lr_state["groups"][0]["ledger"]["schedule"])
    else:
        lr_state = build_group_lr_state(
            descriptors,
            schedule=lr_schedule,
            updates_per_epoch=steps_per_epoch,
            max_epochs=max_epochs,
            warmup_epochs=warmup_epochs,
        )
    apply_ledger = online or lr_schedule != "constant" or bool(readout_parameters)
    cross_entropy = torch.nn.CrossEntropyLoss(reduction="none")
    history: list[EpochRecord] = []
    selected: EpochRecord | None = None
    best_score = -float("inf")
    best_weights = linear.weight.detach().to("cpu", torch.float64).numpy().copy()
    best_bias = linear.bias.detach().to("cpu", torch.float64).numpy().copy()
    best_backbone = (
        {k: v.detach().to("cpu").clone() for k, v in online_encoder.backbone.state_dict().items()}
        if online else None
    )
    best_readout = {k: v.detach().to("cpu").clone() for k, v in readout_module.state_dict().items()}
    best_completed_steps = 0
    best_steps = 0
    best_lambda = 0.0
    completed_steps = 0
    last_lambda = 0.0
    used_non_uniform_any = False
    best_non_uniform = False
    uniform_class_weights = bool(target_weights is not None and float(np.ptp(target_weights)) == 0.0)
    if resume_state is not None:
        linear.load_state_dict(resume_state["linear"])
        optimizer.load_state_dict(resume_state["optimizer"])
        rng.bit_generator.state = resume_state["rng"]
        history = [EpochRecord(**row) for row in resume_state["history"]]
        selected = history[resume_state["selected_epoch"] - 1]
        best_weights = resume_state["best_weight"].numpy().copy()
        best_bias = resume_state["best_bias"].numpy().copy()
        best_score = resume_state["best_score"]
        best_steps = selected.completed_steps
        best_lambda = selected.last_lambda or 0.0
        best_non_uniform = resume_state["best_non_uniform"]
        used_non_uniform_any = resume_state["used_non_uniform_any"]
        completed_steps = resume_state["completed_steps"]
        total_steps = resume_state["total_steps"]
        stale_epochs = 0 if resume_state["stop_reason"] == "patience" else resume_state["stale_epochs"]
        if "readout" in resume_state:
            readout_module.load_state_dict(resume_state["readout"])
        if "best_readout" in resume_state:
            best_readout = {k: v.detach().to("cpu").clone() for k, v in resume_state["best_readout"].items()}
        best_completed_steps = int(resume_state.get("best_completed_steps", best_steps))
        if not apply_ledger and lr_state["completed_updates"] > 0:
            verify_group_lr(lr_state, optimizer)
        if online:
            online_encoder.backbone.load_state_dict(resume_state["backbone"], strict=True)
            best_backbone = {k: v.detach().to("cpu").clone() for k, v in resume_state["best_backbone"].items()}
            _restore_device_rng(
                resume_state["device_rng"],
                device,
                strict=_resume_device_rng_strict(
                    resume_state, settings, strict_device_rng
                ),
            )
    else:
        stale_epochs = 0
    stop_reason = "max_epochs"

    def _frozen_batch_sources(stacked, patch, batch):
        cls_layers = tuple(
            stacked[batch, index].to(torch.float64) for index in range(stacked.shape[1])
        )
        patch_batch = None if patch is None else patch[batch].to(torch.float64)
        return ClsReadoutSources(cls_layers=cls_layers, patch_pooled=patch_batch)

    def _labels(batch):
        return targets[torch.as_tensor(list(batch), dtype=torch.long)].to(device)

    from otuformer.utils.progress import progress

    val_stack = val_patch = val_cls = None

    def _load_val():
        nonlocal val_stack, val_patch, val_cls
        if val_stack is None:
            if online:
                val_patches = []
                with torch.no_grad():
                    for batch in val_batches():
                        images = batch[0].to(device)
                        support = batch[-1].to(device) if len(batch) == 3 else None
                        from otuformer.vision.cls_readout import capture_cls_readout_sources

                        sources = capture_cls_readout_sources(
                            online_encoder, contract, images, patch_support=support
                        )
                        fused = readout_module(sources)
                        val_patches.append(fused)
                val_cls = torch.cat(val_patches, dim=0)
            else:
                val_stack, val_patch = frozen_val_sources()
        if online:
            return val_cls
        return val_stack, val_patch

    def _val_predictions():
        with torch.no_grad():
            if online:
                features = _load_val()
            else:
                stack, patch = _load_val()
                sources = _frozen_batch_sources(
                    stack, patch, torch.arange(stack.shape[0])
                )
                features = readout_module(sources)
            logits = linear(features.to(linear.weight.dtype))
            return [classes[i] for i in logits.argmax(dim=1).tolist()]

    for epoch in progress(range(len(history) + 1, max_epochs + 1), desc="Classify train", unit="epoch"):
        epoch_started = time.monotonic()
        epoch_start_steps = completed_steps
        epoch_sources = None
        if not online:
            epoch_sources = frozen_train_sources(epoch)
        order = rng.permutation(len(train_labels))
        epoch_losses: list[float] = []
        if online:
            online_encoder.eval()
            for raw_batch in train_batches(epoch, order):
                images = raw_batch[0].to(device)
                batch_positions = list(raw_batch[1])
                support = raw_batch[-1].to(device) if len(raw_batch) == 3 else None
                batch = torch.as_tensor(batch_positions, dtype=torch.long)
                labels = targets[batch].to(device)
                optimizer.zero_grad(set_to_none=True)
                from otuformer.vision.cls_readout import capture_cls_readout_sources

                sources = capture_cls_readout_sources(
                    online_encoder, contract, images, patch_support=support
                )
                features = readout_module(sources).to(torch.float32)
                per_row = cross_entropy(linear(features), labels)
                if use_cb_drw:
                    last_lambda = drw_lambda(completed_steps, total_steps, fractions=schedule_fractions)
                    class_weights = 1.0 + last_lambda * (target_weights - 1.0)
                    used_non_uniform_any |= float(np.ptp(class_weights)) > 0.0
                    cpu_weights = torch.from_numpy(class_weights)
                    r_bar = cb_drw_r_bar(cpu_weights, training_counts)
                    loss = weighted_ce(per_row, labels, cpu_weights.to(device=per_row.device, dtype=per_row.dtype), r_bar)
                else:
                    loss = per_row.mean()
                epoch_losses.append(loss.item())
                loss.backward()
                if apply_ledger:
                    apply_group_lr(lr_state, optimizer)
                optimizer.step()
                lr_state["completed_updates"] += 1
                completed_steps += 1
        else:
            stack, patch = epoch_sources
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                labels = targets[torch.as_tensor(batch, dtype=torch.long)]
                sources = _frozen_batch_sources(stack, patch, torch.as_tensor(batch))
                features = readout_module(sources)
                per_row = cross_entropy(linear(features), labels)
                if use_cb_drw:
                    last_lambda = drw_lambda(completed_steps, total_steps, fractions=schedule_fractions)
                    class_weights = 1.0 + last_lambda * (target_weights - 1.0)
                    used_non_uniform_any |= float(np.ptp(class_weights)) > 0.0
                    class_weights = torch.from_numpy(class_weights)
                    r_bar = cb_drw_r_bar(class_weights, training_counts)
                    loss = weighted_ce(per_row, labels, class_weights, r_bar)
                else:
                    loss = per_row.mean()
                epoch_losses.append(loss.item())
                loss.backward()
                if apply_ledger:
                    apply_group_lr(lr_state, optimizer)
                optimizer.step()
                lr_state["completed_updates"] += 1
                completed_steps += 1
        predictions = _val_predictions()
        if len(predictions) != len(val_labels):
            raise ValueError(
                f"readout validation produced {len(predictions)} row(s) for {len(val_labels)} label(s)"
            )
        accuracy = float(np.mean([p == t for p, t in zip(predictions, val_labels)]))
        balanced = _balanced_accuracy(predictions, val_labels, classes)
        bands = _support_band_recalls(
            counts_by_class, _class_recalls(predictions, val_labels, classes), classes
        )
        score = accuracy if monitor == "accuracy" else balanced
        record = EpochRecord(
            epoch=epoch,
            balanced_accuracy=balanced,
            accuracy=accuracy,
            mean_loss=float(np.mean(epoch_losses)) if epoch_losses else None,
            validation_support={label: sum(1 for value in val_labels if value == label) for label in classes},
            mean_class_recall_1_9=bands["1-9"],
            mean_class_recall_10_19=bands["10-19"],
            mean_class_recall_20_plus=bands["20+"],
            completed_steps=completed_steps,
            last_lambda=last_lambda if use_cb_drw else None,
            total_epochs=max_epochs,
            selected_epoch=(
                epoch
                if score > best_score
                else (selected.epoch if selected is not None else epoch)
            ),
            monitor=monitor,
            monitor_value=score,
            best_value=score if score > best_score else best_score,
            elapsed_seconds=time.monotonic() - epoch_started,
            **_applied_group_lrs(
                descriptors, optimizer, updated=completed_steps > epoch_start_steps
            ),
        )
        history.append(record)
        if score > best_score:
            best_score = score
            stale_epochs = 0
            selected = record
            best_weights = linear.weight.detach().to("cpu", torch.float64).numpy().copy()
            best_bias = linear.bias.detach().to("cpu", torch.float64).numpy().copy()
            if online:
                best_backbone = {k: v.detach().to("cpu").clone() for k, v in online_encoder.backbone.state_dict().items()}
            best_readout = {k: v.detach().to("cpu").clone() for k, v in readout_module.state_dict().items()}
            best_completed_steps = completed_steps
            best_steps = completed_steps
            best_lambda = last_lambda
            best_non_uniform = used_non_uniform_any
        elif not use_cb_drw or uniform_class_weights or last_lambda == 1.0:
            stale_epochs += 1
            if patience is not None and stale_epochs >= patience:
                stop_reason = "patience"
        if on_epoch is not None:
            on_epoch(record)
        if on_snapshot is not None and (epoch % snapshot_interval == 0 or stop_reason == "patience" or epoch == max_epochs):
            state = dict(
                epoch=epoch,
                completed_steps=completed_steps,
                total_steps=total_steps,
                linear=linear.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=rng.bit_generator.state,
                history=[asdict(row) for row in history],
                selected_epoch=selected.epoch,
                best_score=best_score,
                best_weight=torch.from_numpy(best_weights),
                best_bias=torch.from_numpy(best_bias),
                used_non_uniform_any=used_non_uniform_any,
                best_non_uniform=best_non_uniform,
                stale_epochs=stale_epochs,
                stop_reason=stop_reason if stop_reason == "patience" or epoch == max_epochs else None,
                numeric_mode=numeric_mode,
                lr_schedule_state=copy.deepcopy(lr_state),
                augmentation_state=dict(requested.get("augmentation_state") or {}),
                readout={k: v.detach().to("cpu").clone() for k, v in readout_module.state_dict().items()},
                best_readout={k: v.detach().to("cpu").clone() for k, v in best_readout.items()},
                best_completed_steps=best_completed_steps,
                readout_binding=None,
                best_readout_binding=None,
                source_cache_identity=dict(source_cache_identity or {}),
            )
            if online:
                state["backbone"] = {k: v.detach().to("cpu").clone() for k, v in online_encoder.backbone.state_dict().items()}
                state["best_backbone"] = {k: v.to("cpu").clone() for k, v in best_backbone.items()}
                state["device_rng"] = _capture_device_rng(device)
            on_snapshot(state)
        if stop_reason == "patience":
            break

    assert selected is not None
    cb_drw = None
    if use_cb_drw:
        assert target_weights is not None
        final_weights = torch.from_numpy(1.0 + best_lambda * (target_weights - 1.0))
        r_bar = cb_drw_r_bar(final_weights, training_counts)
        cb_drw = CbDrwRecord(
            beta=CB_DRW_BETA,
            max_class_weight=CB_DRW_MAX_CLASS_WEIGHT,
            total_steps=total_steps,
            completed_steps=best_steps,
            pre_step_index=best_steps - 1,
            last_lambda=best_lambda,
            used_non_uniform_weights=best_non_uniform,
            any_non_uniform_weights=used_non_uniform_any,
            selected_before_effective_reweighting=not best_non_uniform,
            uniform_class_weights=uniform_class_weights,
            train_counts=tuple(int(v) for v in counts),
            target_weights=tuple(float(v) for v in target_weights),
            r_bar=r_bar,
        )
    effective = {
        "seed": seed,
        "device": str(device),
        "numeric_mode": numeric_mode,
        "optimizer": "adamw",
        "monitor": monitor,
        "best_score": best_score,
        "early_stopping_patience": patience,
        "stop_reason": stop_reason,
        "long_tail": str(requested.get("long_tail", "none")),
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps if use_cb_drw else None,
        "completed_steps": completed_steps,
        "epochs_run": len(history),
        "class_order": list(classes),
        "cb_drw_schedule": {"start_fraction": fractions[0], "ramp_fraction": fractions[1]} if use_cb_drw else None,
        "weighted_ce": use_cb_drw,
        "readout": True,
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
        best_backbone=best_backbone,
        readout_state={k: v.detach().to("cpu").clone() for k, v in readout_module.state_dict().items()},
        best_readout_state={k: v.detach().to("cpu").clone() for k, v in best_readout.items()},
        best_completed_steps=best_completed_steps,
    )



# --------------------------------------------------------------- save / load


def _encoder_binding_record(binding: Any) -> dict[str, Any]:
    """Validate a head encoder binding and copy it."""
    if not isinstance(binding, Mapping) or set(binding) != set(ENCODER_BINDING_FIELDS):
        raise ValueError(
            "head encoder binding must hold exactly "
            f"{sorted(ENCODER_BINDING_FIELDS)}, got "
            f"{sorted(binding) if isinstance(binding, Mapping) else binding!r}"
        )
    digest = binding["sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest.lower())
    ):
        raise ValueError("head encoder binding sha256 must be 64 hexadecimal characters")
    if not isinstance(binding["format"], str) or not binding["format"]:
        raise ValueError("head encoder binding format must be a non-empty string")
    epoch = binding["selected_epoch"]
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError(
            f"head encoder binding selected_epoch must be a non-negative integer, got {epoch!r}"
        )
    if not isinstance(binding["run_id"], str) or not binding["run_id"]:
        raise ValueError("head encoder binding run_id must be a non-empty string")
    return {
        "sha256": digest.lower(),
        "format": binding["format"],
        "selected_epoch": int(epoch),
        "run_id": binding["run_id"],
    }


def _readout_binding_record(
    binding: Any, identity: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate a head readout binding against the feature identity digest."""
    from otuformer.vision.readout_artifact import BINDING_FIELDS, READOUT_ARTIFACT_FORMAT

    if not isinstance(binding, Mapping) or set(binding) != set(BINDING_FIELDS):
        raise ValueError(
            "head readout_binding must hold exactly the approved binding fields"
        )
    record = dict(binding)
    if record.get("format") != READOUT_ARTIFACT_FORMAT:
        raise ValueError(
            f"head readout_binding format must be {READOUT_ARTIFACT_FORMAT!r}, got "
            f"{record.get('format')!r}"
        )
    digest = identity.get("cls_feature_contract_sha256")
    if not isinstance(digest, str) or not digest:
        raise ValueError(
            "a readout_binding requires a feature identity carrying "
            "cls_feature_contract_sha256"
        )
    if record.get("feature_contract_sha256") != digest:
        raise ValueError(
            "head readout_binding contract digest does not match the feature identity"
        )
    return record


def save_head(
    path: Path,
    result: HeadFitResult,
    *,
    feature_identity: Any,
    label_schema: Sequence[str],
    fit_roles: Mapping[str, Mapping[str, Any]] | None = None,
    encoder_binding: Mapping[str, Any] | None = None,
    readout_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write an independent head checkpoint and return its artifact record."""
    if tuple(label_schema) != result.classes:
        raise ValueError(
            "the declared label schema must match the fitted class order: "
            f"{list(label_schema)} != {list(result.classes)}"
        )
    identity = _identity_record(feature_identity)
    if "cls_feature_schema_version" in identity:
        raise ValueError(
            "the feature identity carries the removed cls_feature_schema_version "
            "field; regenerate the feature identity before writing a head"
        )
    adapted = identity.get("source_kind") == FINAL_CLS_SOURCE_KIND
    if adapted and encoder_binding is None:
        raise ValueError(
            "an adapted final-CLS feature source requires its encoder binding; "
            "a head cannot be written without the consumed encoder identity"
        )
    if encoder_binding is not None and not adapted:
        raise ValueError(
            "an encoder binding requires source_kind="
            f"{FINAL_CLS_SOURCE_KIND!r}; this feature source is not adapted"
        )
    binding_record = (
        None if encoder_binding is None else _encoder_binding_record(encoder_binding)
    )
    readout_digest = identity.get("cls_feature_contract_sha256")
    if readout_digest:
        if readout_binding is None:
            raise ValueError(
                "a feature identity carrying cls_feature_contract_sha256 requires "
                "its readout_binding"
            )
        readout_record = _readout_binding_record(readout_binding, identity)
    else:
        if readout_binding is not None:
            raise ValueError(
                "a readout_binding requires a feature identity carrying "
                "cls_feature_contract_sha256"
            )
        readout_record = None
    if identity.get("width") not in (None, result.weights.shape[1]):
        raise FeatureIdentityMismatch(
            f"feature identity declares width {identity['width']} but the fitted "
            f"head consumes {result.weights.shape[1]}"
        )
    import torch

    payload = {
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
        **({"encoder_binding": binding_record} if binding_record is not None else {}),
        **({"readout_binding": readout_record} if readout_record is not None else {}),
        "cb_drw": (
            {
                "beta": result.cb_drw.beta,
                "max_class_weight": result.cb_drw.max_class_weight,
                "total_steps": result.cb_drw.total_steps,
                "completed_steps": result.cb_drw.completed_steps,
                "pre_step_index": result.cb_drw.pre_step_index,
                "last_lambda": result.cb_drw.last_lambda,
                "used_non_uniform_weights": result.cb_drw.used_non_uniform_weights,
                "any_non_uniform_weights": result.cb_drw.any_non_uniform_weights,
                "uniform_class_weights": result.cb_drw.uniform_class_weights,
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
    from .snapshots import save_snapshot

    save_snapshot(path, payload)
    import hashlib

    record = {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selected_epoch": result.selected_epoch,
        "classes": len(result.classes),
    }
    if binding_record is not None:
        record["encoder_sha256"] = binding_record["sha256"]
    if readout_record is not None:
        record["readout_artifact_digest"] = readout_record["artifact_digest"]
    return record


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
    "source_kind",
    "width",
    "checkpoint_sha256",
    "branch",
    "model_name",
    "embedding_head",
    "layer",
    "norm",
    "image_size",
    "eval_transform",
    "cls_feature_contract_sha256",
    "readout_descriptor",
)


def same_source_kind(recorded: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Symmetric source-kind equality, including the legacy ``None`` side."""
    return recorded.get("source_kind") == expected.get("source_kind")


def _identity_record(identity: Any) -> dict[str, Any]:
    if hasattr(identity, "as_record"):
        return dict(identity.as_record())
    if isinstance(identity, Mapping):
        return dict(identity)
    raise TypeError(f"unsupported feature identity {type(identity).__name__}")


def compatible_legacy_branch(recorded, expected) -> bool:
    """Only aliases proved by the consumed non-SSL checkpoint layout are safe."""
    if (
        recorded.get("source_kind") is not None
        or expected.get("source_kind") is not None
    ):
        # An adapted source never participates in legacy branch aliases.
        return False
    digest = expected.get("checkpoint_sha256")
    return bool(
        digest and recorded.get("checkpoint_sha256") == digest
        and expected.get("branch") in ("model", "model_state_dict")
        and recorded.get("branch") in expected.get("legacy_branch_aliases", [])
        and recorded.get("branch") in ("teacher", "student")
    )


def load_head(
    path: Path,
    *,
    feature_identity: Any,
    encoder_binding: Mapping[str, Any] | None = None,
    readout_root: Path | None = None,
    readout_contract: Any | None = None,
    readout_context: Mapping[str, Any] | None = None,
) -> LinearHead:
    """Load a head and refuse a different feature space or class schema."""
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"head checkpoint not found: {path}")
    try:
        # Head payloads hold only tensors and plain JSON-like values, so a
        # restricted deserialization is enough and avoids pickle code execution.
        import hashlib
        import io

        raw = path.read_bytes()
        source_sha256 = hashlib.sha256(raw).hexdigest()
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any unreadable file is an input error
        raise ValueError(f"cannot read head checkpoint {path}: {exc}") from exc
    try:
        if not isinstance(payload, Mapping):
            raise ValueError(f"{path} is not a downstream head checkpoint")
        if "format_version" in payload:
            raise ValueError(
                "legacy versioned head checkpoint is not supported; retrain the "
                "head with the current unversioned structure"
            )
        required = {
            "classes",
            "linear",
            "feature_identity",
            "settings",
            "validation",
            "fit_roles",
        }
        missing = required - set(payload)
        if missing:
            raise ValueError(
                f"incomplete head checkpoint fields: {sorted(missing)}; retrain the "
                "head in the current unversioned structure"
            )
        if not isinstance(payload["fit_roles"], Mapping):
            raise ValueError("head fit_roles must be a mapping")
        if not isinstance(payload["linear"], Mapping):
            raise ValueError("invalid downstream head classifier state")
        try:
            if not isinstance(payload["classes"], (list, tuple)):
                raise ValueError("head classes must be a list or tuple")
            classes = tuple(payload["classes"])
            weight = payload["linear"]["weight"]
            bias = payload["linear"]["bias"]
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid downstream head classifier state") from exc
        if not classes or not all(isinstance(label, str) and label for label in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid downstream head class vocabulary")
        if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
            raise ValueError("downstream head classifier weights and bias must be tensors")
        if weight.ndim != 2 or weight.shape[0] != len(classes) or bias.shape != (len(classes),):
            raise ValueError("downstream head classifier tensor shape does not match its classes")
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError("downstream head classifier tensors must be finite")
        recorded = dict(payload["feature_identity"])
        if "cls_feature_schema_version" in recorded:
            raise ValueError(
                "head feature identity carries the removed cls_feature_schema_version "
                "field; retrain the head with the current unversioned identity"
            )
        expected = _identity_record(feature_identity)
        # Source kind is a bidirectional type check: matching width alone never
        # makes an adapted source interchangeable with a legacy one. It runs
        # before the permissive source merge so a type conflict is never
        # reported as ordinary field drift.
        if not same_source_kind(recorded, expected):
            raise FeatureIdentityMismatch(
                "the head was fitted on a different feature source kind: "
                f"recorded={recorded.get('source_kind')!r}, "
                f"requested={expected.get('source_kind')!r}"
            )
        adapted = recorded.get("source_kind") == FINAL_CLS_SOURCE_KIND
        stored_encoder_binding = payload.get("encoder_binding")
        if adapted:
            if stored_encoder_binding is None:
                raise FeatureIdentityMismatch(
                    "an adapted final-CLS head requires its encoder_binding"
                )
            if encoder_binding is None:
                raise FeatureIdentityMismatch(
                    "an adapted final-CLS head requires the encoder binding of the "
                    "consumed final-CLS encoder bytes"
                )
            if _encoder_binding_record(stored_encoder_binding) != (
                _encoder_binding_record(encoder_binding)
            ):
                raise FeatureIdentityMismatch(
                    "the head is bound to different encoder bytes"
                )
        else:
            if stored_encoder_binding is not None:
                raise FeatureIdentityMismatch(
                    "only an adapted final-CLS feature source may carry an "
                    "encoder_binding"
                )
            if encoder_binding is not None:
                raise FeatureIdentityMismatch(
                    "a non-adapted feature head cannot be paired with an adapted "
                    "encoder binding"
                )
        stored_readout_binding = payload.get("readout_binding")
        readout_digest = recorded.get("cls_feature_contract_sha256")
        if readout_digest:
            if stored_readout_binding is None:
                raise ValueError(
                    "a readout feature identity requires readout_binding; retrain "
                    "the head"
                )
            readout_binding_record = _readout_binding_record(
                stored_readout_binding, recorded
            )
        else:
            if stored_readout_binding is not None:
                raise ValueError(
                    "readout_binding requires a feature identity carrying "
                    "cls_feature_contract_sha256; retrain the head"
                )
            readout_binding_record = None
        if any(
            value is not None
            for value in (readout_root, readout_contract, readout_context)
        ):
            if readout_binding_record is None:
                raise ValueError(
                    "a non-readout head has no readout binding to validate"
                )
            if readout_root is None:
                raise ValueError("a readout head validation requires the run root")
            from otuformer.vision.readout_artifact import load_readout_artifact

            load_readout_artifact(
                readout_root,
                readout_binding_record,
                expected_contract=readout_contract,
                expected_context=readout_context,
            )
        from .data import merge_feature_sources

        merge_feature_sources([recorded, expected])
        width = int(weight.shape[1])
        # ``sha256`` is provenance of the consumed table, not comparability: a
        # different selection legitimately has different bytes (design §4.2).
        mismatches = [
            name
            for name in IDENTITY_FIELDS
            if expected.get(name) not in (None, recorded.get(name))
        ]
        if "branch" in mismatches and compatible_legacy_branch(recorded, expected):
            mismatches.remove("branch")
        if "width" not in mismatches and recorded.get("width") not in (None, width):
            mismatches.append("width")
        if expected.get("width") not in (None, width):
            mismatches.append("width")
        if mismatches:
            raise FeatureIdentityMismatch(
                "the head was fitted on a different feature space: "
                + ", ".join(sorted(set(mismatches)))
                + f" (recorded={recorded}, requested={expected}); retrain the head "
                "instead of reusing incompatible weights; legacy branch aliases require the original checkpoint with a provable weight layout"
            )
        return LinearHead(
            classes=classes,
            weights=weight.detach().numpy(),
            bias=bias.detach().numpy(),
            feature_identity=recorded,
            encoder_binding=(
                _encoder_binding_record(stored_encoder_binding)
                if adapted and stored_encoder_binding is not None
                else None
            ),
            readout_binding=readout_binding_record,
            settings=dict(payload["settings"]),
            validation=dict(payload["validation"]),
            fit_roles=dict(payload.get("fit_roles") or {}),
            source_sha256=source_sha256,
        )
    except FeatureIdentityMismatch:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        # Normalize checkpoint field/type errors at this input boundary.
        raise ValueError(f"invalid downstream head checkpoint {path}: {exc}") from exc


def peek_head_readout_binding(path: Path) -> dict[str, Any] | None:
    """Validate a head's single current structure and return its readout binding."""
    import io

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"head checkpoint not found: {path}")
    try:
        raw = path.read_bytes()
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"cannot read head checkpoint {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is not a downstream head checkpoint")
    if "format_version" in payload:
        raise ValueError(
            "legacy versioned head checkpoint is not supported; retrain the head "
            "with the current unversioned structure"
        )
    required = {
        "classes",
        "linear",
        "feature_identity",
        "settings",
        "validation",
        "fit_roles",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(
            f"incomplete head checkpoint fields: {sorted(missing)}; retrain the head"
        )
    identity = payload["feature_identity"]
    if not isinstance(identity, Mapping):
        raise ValueError("head feature_identity must be a mapping")
    if "cls_feature_schema_version" in identity:
        raise ValueError(
            "head feature identity carries the removed cls_feature_schema_version "
            "field; retrain the head"
        )
    binding = payload.get("readout_binding")
    digest = identity.get("cls_feature_contract_sha256")
    if digest:
        if not isinstance(binding, Mapping):
            raise ValueError(
                "a readout feature identity requires its readout_binding"
            )
        return _readout_binding_record(binding, identity)
    if binding is not None:
        raise ValueError("a non-readout head cannot carry readout_binding")
    return None
