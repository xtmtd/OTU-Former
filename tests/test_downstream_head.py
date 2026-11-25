"""Frozen linear head: fit, select, save and reload (design §5.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from downstream_fixtures import CENTRES, SPECIES
from otuformer.downstream.head import (
    CFG_DEFAULT_LEARNING_RATE,
    CFG_DEFAULT_MAX_EPOCHS,
    CFG_DEFAULT_WEIGHT_DECAY,
    HeadFitResult,
    FeatureIdentityMismatch,
    fit_linear_head,
    load_head,
    save_head,
)
from otuformer.downstream.features import FeatureIdentity, build_feature_table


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


def identity(width: int = 2, feature_id: str = "test-features") -> FeatureIdentity:
    return FeatureIdentity(
        mode="embedding_csv", feature_id=feature_id, width=width
    )


SETTINGS = {
    "max_epochs": CFG_DEFAULT_MAX_EPOCHS,
    "learning_rate": CFG_DEFAULT_LEARNING_RATE,
    "weight_decay": CFG_DEFAULT_WEIGHT_DECAY,
    "seed": 0,
}


# ------------------------------------------------------------------- fit shape

def test_fit_returns_one_affine_layer_over_the_ordered_vocabulary() -> None:
    features, labels = separable()

    result = fit_linear_head(features, labels, features, labels, SETTINGS)

    assert isinstance(result, HeadFitResult)
    assert result.classes == ("alpha", "beta", "gamma")
    assert result.weights.shape == (3, 2)
    assert result.bias.shape == (3,)
    assert result.selected_epoch >= 0
    assert np.isfinite(result.weights).all()


def test_class_order_follows_first_appearance_not_sorting() -> None:
    features, labels = separable()
    shuffled = list(labels)
    shuffled[0], shuffled[-1] = shuffled[-1], shuffled[0]

    result = fit_linear_head(features, shuffled, features, shuffled, SETTINGS)

    assert result.classes == tuple(dict.fromkeys(shuffled))
    assert set(result.classes) == set(SPECIES)


def test_support_band_recalls_are_hand_computed_and_never_zero_filled() -> None:
    """Design §5.1: bands come from training counts; no support means unavailable."""
    from otuformer.downstream.head import _support_band_recalls

    counts = {"low": 5, "mid": 15, "high": 25}
    recalls = {"low": 1.0, "mid": 0.5, "high": 0.0}

    assert _support_band_recalls(counts, recalls, ("low", "mid", "high")) == {
        "1-9": 1.0,
        "10-19": 0.5,
        "20+": 0.0,
    }
    missing = _support_band_recalls(
        counts, {"low": 1.0, "mid": None, "high": None}, ("low", "mid", "high")
    )
    assert missing["1-9"] == 1.0
    assert missing["10-19"] is None
    assert missing["20+"] is None
    empty_band = _support_band_recalls({"low": 3}, {"low": 0.7}, ("low",))
    assert empty_band == {"1-9": 0.7, "10-19": None, "20+": None}


def test_epoch_records_carry_bands_steps_and_a_ce_lambda_is_unavailable() -> None:
    features, labels = separable(rows_per_class=4)

    result = fit_linear_head(
        features, labels, features, labels, {**SETTINGS, "max_epochs": 3}
    )

    assert result.effective["steps_per_epoch"] == 1
    for index, row in enumerate(result.history):
        assert row.completed_steps == index + 1
        assert row.last_lambda is None  # plain CE applies no lambda
        assert row.mean_class_recall_1_9 is not None
        assert row.mean_class_recall_10_19 is None
        assert row.mean_class_recall_20_plus is None


def test_epoch_records_carry_the_lambda_used_by_their_last_update() -> None:
    features, labels = separable(rows_per_class=4)

    result = fit_linear_head(
        features,
        labels,
        features,
        labels,
        {**SETTINGS, "max_epochs": 4},
        long_tail="cb-drw",
    )

    lambdas = [row.last_lambda for row in result.history]
    assert all(value is not None for value in lambdas)
    assert lambdas == sorted(lambdas)  # nondecreasing along the ramp
    assert lambdas[-1] > 0.0
    assert [row.completed_steps for row in result.history] == [1, 2, 3, 4]


def test_fit_records_per_epoch_validation_metrics_and_support() -> None:
    features, labels = separable(rows_per_class=4)
    train_x, val_x = features[::2], features[1::2]
    train_y, val_y = labels[::2], labels[1::2]

    result = fit_linear_head(train_x, train_y, val_x, val_y, {**SETTINGS, "max_epochs": 4})

    assert len(result.history) == 4
    for row in result.history:
        assert row.epoch >= 0
        assert 0.0 <= row.balanced_accuracy <= 1.0
        assert row.validation_support
    assert result.validation_support["alpha"] >= 1
    assert result.support_bands


def test_balanced_accuracy_tie_selects_the_earlier_epoch(monkeypatch) -> None:
    """A frozen identical validation score must not move the selection later."""
    from otuformer.downstream import head as module

    features, labels = separable()
    calls: list[int] = []

    def constant(*args, **kwargs):
        calls.append(1)
        return 0.5

    monkeypatch.setattr(module, "_balanced_accuracy", constant)

    result = fit_linear_head(
        features, labels, features, labels, {**SETTINGS, "max_epochs": 3}
    )

    assert len(calls) == 3
    assert result.selected_epoch == result.history[0].epoch


def test_validation_must_not_introduce_classes() -> None:
    features, labels = separable()
    val_labels = list(labels)
    val_labels[0] = "delta"

    with pytest.raises(ValueError, match="delta"):
        fit_linear_head(features, labels, features, val_labels, SETTINGS)


def test_every_training_class_needs_support() -> None:
    features, labels = separable()
    train_labels = [label if label != "gamma" else "alpha" for label in labels]

    with pytest.raises(ValueError, match="gamma"):
        fit_linear_head(features, train_labels, features, labels, SETTINGS)


def test_requested_and_effective_settings_are_reported() -> None:
    features, labels = separable()

    result = fit_linear_head(features, labels, features, labels, SETTINGS)

    assert result.requested["max_epochs"] == CFG_DEFAULT_MAX_EPOCHS
    assert result.effective["seed"] == 0
    assert result.effective["device"] in {"cpu", "mps", "cuda"}
    assert result.effective["long_tail"] == "none"


# ------------------------------------------------------------------- CB-DRW

def test_cb_drw_records_the_lambda_used_by_the_selected_epoch() -> None:
    features, labels = separable(rows_per_class=4)

    result = fit_linear_head(
        features,
        labels,
        features,
        labels,
        {**SETTINGS, "max_epochs": 2},
        long_tail="cb-drw",
    )

    record = result.cb_drw
    assert record is not None
    # The record describes the selected epoch, so the step count can be at most
    # the full horizon and the lambda is the one that epoch actually applied.
    assert 1 <= record.completed_steps <= record.total_steps
    assert 0.0 <= record.last_lambda <= 1.0
    assert record.used_non_uniform_weights is (record.last_lambda > 0.0)
    assert record.pre_step_index == record.completed_steps - 1


def test_cb_drw_reports_uniform_weights_when_the_ramp_never_started() -> None:
    features, labels = separable(rows_per_class=4)

    result = fit_linear_head(
        features,
        labels,
        features,
        labels,
        {**SETTINGS, "max_epochs": 1},
        long_tail="cb-drw",
        steps_override=1000,
    )

    assert result.cb_drw is not None
    assert result.cb_drw.last_lambda == 0.0
    assert result.cb_drw.used_non_uniform_weights is False
    assert result.cb_drw.selected_before_effective_reweighting is True


def test_unknown_long_tail_mode_is_rejected() -> None:
    features, labels = separable()

    with pytest.raises(ValueError, match="long-tail"):
        fit_linear_head(features, labels, features, labels, SETTINGS, long_tail="focal")


# --------------------------------------------------------------- save / load

def test_head_round_trip_preserves_predictions(tmp_path: Path) -> None:
    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pt"

    save_head(path, result, feature_identity=identity(), label_schema=result.classes)
    head = load_head(path, feature_identity=identity())

    assert head.classes == result.classes
    assert np.allclose(head.weights, result.weights)
    assert head.predict(features)[:3] == result.predict(features)[:3]


def test_head_rejects_a_different_feature_identity(tmp_path: Path) -> None:
    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pt"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)

    with pytest.raises(FeatureIdentityMismatch):
        load_head(path, feature_identity=identity(feature_id="other-features"))


def test_head_rejects_a_different_checkpoint_branch(tmp_path: Path) -> None:
    """Design §4.2 binds a checkpoint head to its content, branch and size."""
    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pt"
    recorded = FeatureIdentity(
        mode="checkpoint",
        checkpoint_sha256="a" * 64,
        branch="teacher",
        model_name="vit_tiny_patch16_224",
        image_size=224,
        width=2,
    )
    save_head(path, result, feature_identity=recorded, label_schema=result.classes)

    with pytest.raises(FeatureIdentityMismatch, match="branch"):
        load_head(
            path,
            feature_identity=FeatureIdentity(
                mode="checkpoint",
                checkpoint_sha256="a" * 64,
                branch="student",
                model_name="vit_tiny_patch16_224",
                image_size=224,
                width=2,
            ),
        )


def test_head_rejects_a_different_feature_width(tmp_path: Path) -> None:
    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pt"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)

    with pytest.raises(FeatureIdentityMismatch):
        load_head(path, feature_identity=identity(width=3))


def test_head_rejects_a_mismatched_label_schema(tmp_path: Path) -> None:
    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pt"

    with pytest.raises(ValueError, match="label"):
        save_head(
            path, result, feature_identity=identity(), label_schema=result.classes[::-1]
        )


def test_head_file_records_requested_settings_and_provenance(tmp_path: Path) -> None:
    import torch

    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pt"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)

    payload = torch.load(path, map_location="cpu")

    assert payload["format_version"] == 1
    assert payload["classes"] == list(result.classes)
    assert payload["feature_identity"]["feature_id"] == "test-features"
    assert payload["settings"]["requested"]["max_epochs"] == CFG_DEFAULT_MAX_EPOCHS
    assert payload["settings"]["effective"]["long_tail"] == "none"
    assert payload["validation"]["selected_epoch"] == result.selected_epoch


def test_head_load_rejects_a_corrupt_payload(tmp_path: Path) -> None:
    path = tmp_path / "head.pt"
    path.write_bytes(b"not a checkpoint")

    with pytest.raises(ValueError):
        load_head(path, feature_identity=identity())


def test_defaults_match_the_approved_training_numbers() -> None:
    assert CFG_DEFAULT_MAX_EPOCHS == 50
    assert CFG_DEFAULT_LEARNING_RATE == 0.001
    assert CFG_DEFAULT_WEIGHT_DECAY == 0.0001


def test_fit_never_touches_a_backbone(monkeypatch) -> None:
    """A frozen-feature fit must not import or build any model."""
    from otuformer.downstream import head as module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the head fit built a model")

    import otuformer.training.model as model_module

    monkeypatch.setattr(model_module, "OTUFormerEncoder", forbidden)
    features, labels = separable()

    result = fit_linear_head(features, labels, features, labels, SETTINGS)

    assert result.weights.shape[0] == 3


def test_feature_table_can_back_a_fit(tmp_path: Path) -> None:
    features, labels = separable(rows_per_class=2)
    table = build_feature_table(features, [f"s{i}" for i in range(len(labels))], tmp_path / "f")

    result = fit_linear_head(
        table.matrix, labels, table.matrix, labels, SETTINGS
    )

    assert result.classes == tuple(dict.fromkeys(labels))

def test_saved_head_is_the_selected_epoch_not_the_last_one(monkeypatch) -> None:
    """The head must carry the weights that scored best, not the final epoch's."""
    from otuformer.downstream import head as module

    features, labels = separable(rows_per_class=4)
    train_x, val_x = features[::2], features[1::2]
    train_y, val_y = labels[::2], labels[1::2]

    # Epoch 0 scores best, later epochs score worse: selection must win.
    scores = iter([0.9, 0.5, 0.4, 0.3])
    monkeypatch.setattr(module, "_balanced_accuracy", lambda *a, **k: next(scores))

    result = fit_linear_head(
        train_x, train_y, val_x, val_y, {**SETTINGS, "max_epochs": 4}
    )

    assert result.selected_epoch == 0
    # Predicting with a head trained for four epochs would differ from epoch 0's
    # own logits; recompute epoch 0 by fitting exactly one epoch.
    monkeypatch.setattr(module, "_balanced_accuracy", lambda *a, **k: 0.9)
    reference = fit_linear_head(
        train_x,
        train_y,
        val_x,
        val_y,
        {**SETTINGS, "max_epochs": 1},
    )
    assert np.allclose(result.weights, reference.weights), (
        "the saved head is not the selected epoch's weights"
    )
    assert np.allclose(result.bias, reference.bias)


def test_head_round_trip_predicts_with_the_selected_epoch(monkeypatch, tmp_path: Path) -> None:
    from otuformer.downstream import head as module

    features, labels = separable(rows_per_class=4)
    scores = iter([0.9, 0.2, 0.1])
    monkeypatch.setattr(module, "_balanced_accuracy", lambda *a, **k: next(scores))

    result = fit_linear_head(
        features, labels, features, labels, {**SETTINGS, "max_epochs": 3}
    )
    path = tmp_path / "head.pt"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)
    head = load_head(path, feature_identity=identity())

    assert head.validation["selected_epoch"] == 0
    assert np.allclose(head.weights, result.weights)


def test_cb_drw_records_describe_the_selected_epoch_not_the_last(monkeypatch) -> None:
    """A head selected before the ramp must not report post-ramp weighting."""
    from otuformer.downstream import head as module

    features, labels = separable(rows_per_class=4)
    # Epoch 0 wins; the ramp only becomes effective in a later epoch.
    scores = iter([0.9, 0.1, 0.1, 0.1])
    monkeypatch.setattr(module, "_balanced_accuracy", lambda *a, **k: next(scores))

    result = fit_linear_head(
        features,
        labels,
        features,
        labels,
        {**SETTINGS, "max_epochs": 4},
        long_tail="cb-drw",
        steps_override=400,
    )

    record = result.cb_drw
    assert result.selected_epoch == 0
    # Epoch 0 ends well before start(0.5)*400 = 200, so it saw lambda 0 only.
    assert record.last_lambda == 0.0
    assert record.used_non_uniform_weights is False
    assert record.selected_before_effective_reweighting is True
    assert record.completed_steps < 400
