"""Frozen linear head: fit, select, save and reload (design §5.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.support.downstream import CENTRES, SPECIES
from otuformer.downstream.classify.head import (
    CFG_DEFAULT_LEARNING_RATE,
    CFG_DEFAULT_MAX_EPOCHS,
    CFG_DEFAULT_WEIGHT_DECAY,
    HeadFitResult,
    FeatureIdentityMismatch,
    fit_linear_head,
    load_head,
    save_head,
)
from otuformer.downstream.classify.features import FeatureIdentity, build_feature_table
from tests.downstream.support.helpers import SETTINGS, separable




def identity(width: int = 2, feature_id: str = "test-features") -> FeatureIdentity:
    return FeatureIdentity(
        mode="embedding_csv", feature_id=feature_id, width=width
    )




# ------------------------------------------------------------------- fit shape

def test_one_step_matches_pytorch_adamw(monkeypatch) -> None:
    import torch

    x, labels = separable(rows_per_class=2)
    settings = {**SETTINGS, "max_epochs": 1, "batch_size": len(x), "weight_decay": 0.2}
    features = torch.from_numpy(x)
    targets = torch.arange(3).repeat_interleave(2)
    reference = torch.nn.Linear(2, 3, dtype=torch.float64)
    with torch.no_grad():
        reference.weight.zero_()
        reference.bias.zero_()
    expected = torch.optim.AdamW(reference.parameters(), lr=settings["learning_rate"], weight_decay=0.2)
    order = np.random.default_rng(settings["seed"]).permutation(len(x))
    torch.nn.functional.cross_entropy(reference(features[order]), targets[order]).backward()
    expected.step()

    observed = []
    step = torch.optim.AdamW.step

    def observe(optimizer, *args, **kwargs):
        result = step(optimizer, *args, **kwargs)
        observed.append(optimizer.state_dict()["state"])
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", observe)
    fit = fit_linear_head(x, labels, x, labels, settings)

    np.testing.assert_allclose(fit.weights, reference.weight.detach().numpy(), rtol=0, atol=1e-15)
    np.testing.assert_allclose(fit.bias, reference.bias.detach().numpy(), rtol=0, atol=1e-15)
    assert len(observed) == 1
    for position, state in expected.state_dict()["state"].items():
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(observed[0][position][key], state[key])


def test_adamw_overfits_a_tiny_separable_set() -> None:
    features, labels = separable(rows_per_class=2)
    settings = {**SETTINGS, "max_epochs": 20, "learning_rate": 0.05, "batch_size": 2}
    fit = fit_linear_head(features, labels, features, labels, settings)
    assert fit.predict(features) == labels


def test_identical_features_do_not_separate_classes() -> None:
    features = np.ones((4, 2))
    labels = ["alpha", "alpha", "beta", "beta"]
    fit = fit_linear_head(features, labels, features, labels, {**SETTINGS, "max_epochs": 4})
    assert len(set(fit.predict(features))) == 1
    assert fit.history[-1].accuracy == 0.5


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
    from otuformer.downstream.classify.head import _support_band_recalls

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
    from otuformer.downstream.classify import head as module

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


def test_validation_must_cover_every_training_class() -> None:
    features, labels = separable(rows_per_class=2)
    keep = [index for index, label in enumerate(labels) if label != "gamma"]

    with pytest.raises(ValueError, match="cover every training class"):
        fit_linear_head(
            features,
            labels,
            features[keep],
            [labels[index] for index in keep],
            SETTINGS,
        )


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


def test_resume_replays_adamw_and_shuffle_under_same_horizon(monkeypatch) -> None:
    import copy
    import torch

    x, labels = separable(rows_per_class=3)
    labels[-1] = "alpha"
    settings = {**SETTINGS, "max_epochs": 5, "batch_size": 2}
    batches, updates = [], []
    forward, step = torch.nn.Linear.forward, torch.optim.AdamW.step

    def record_batch(linear, batch):
        if torch.is_grad_enabled():
            batches.append(batch.detach().clone())
        return forward(linear, batch)

    def record_update(optimizer):
        step(optimizer)
        updates.append([p.detach().clone() for p in optimizer.param_groups[0]["params"]])

    monkeypatch.setattr(torch.nn.Linear, "forward", record_batch)
    monkeypatch.setattr(torch.optim.AdamW, "step", record_update)
    states = {}
    full = fit_linear_head(x, labels, x, labels, settings, long_tail="cb-drw",
                           on_snapshot=lambda state: states.update({state["epoch"]: copy.deepcopy(state)}))
    next_step = states[2]["completed_steps"]
    expected_batch, expected_update = batches[next_step], updates[next_step]
    batches.clear()
    updates.clear()
    resumed_states = {}
    resumed = fit_linear_head(x, labels, x, labels, settings, long_tail="cb-drw", resume_state=states[2],
                              on_snapshot=lambda state: resumed_states.update({state["epoch"]: copy.deepcopy(state)}))
    torch.testing.assert_close(batches[0], expected_batch, rtol=0, atol=0)
    torch.testing.assert_close(updates[0], expected_update, rtol=0, atol=0)
    from dataclasses import replace

    assert [replace(record, elapsed_seconds=0.0) for record in resumed.history] == [
        replace(record, elapsed_seconds=0.0) for record in full.history
    ]
    assert resumed.selected_epoch == full.selected_epoch
    assert resumed.cb_drw == full.cb_drw
    np.testing.assert_array_equal(resumed.weights, full.weights)
    np.testing.assert_array_equal(resumed.bias, full.bias)
    for epoch in (3, 5):
        actual, expected = resumed_states[epoch], states[epoch]
        for key in ("rng", "completed_steps", "best_score", "stale_epochs", "stop_reason"):
            assert actual[key] == expected[key]
        for key, value in expected["linear"].items():
            torch.testing.assert_close(actual["linear"][key], value, rtol=0, atol=0)
        for position, moments in expected["optimizer"]["state"].items():
            for key, value in moments.items():
                torch.testing.assert_close(actual["optimizer"]["state"][position][key], value, rtol=0, atol=0)


@pytest.mark.parametrize(("monitor", "selected", "epochs"), [
    (None, 1, 2), ("balanced-accuracy", 2, 3),
])
def test_monitor_controls_both_best_epoch_and_patience(monkeypatch, monitor, selected, epochs):
    from otuformer.downstream.classify import head

    features, labels = separable(rows_per_class=2, jitter=0)
    scores = iter([0.2, 0.7, 0.7, 0.9])
    monkeypatch.setattr(head, "_balanced_accuracy", lambda *_: next(scores))
    settings = {**SETTINGS, "max_epochs": 4, "early_stopping_patience": 1}
    if monitor is not None:
        settings["monitor"] = monitor
    result = fit_linear_head(features, labels, features, labels, settings)
    assert result.selected_epoch == selected
    assert [row.epoch for row in result.history] == list(range(1, epochs + 1))
    assert result.effective["stop_reason"] == "patience"


@pytest.mark.parametrize(("start", "ramp", "expected"), [
    (0.8, 0.2, [1.0]),
    (0.5, 0.0, [0.0, 1.0, 1.0, 1.0]),
    (0.8, 0.2, [0.0, 0.0, 0.0, 0.0, 1.0]),
    (0.25, 0.5, [0.0, 0.0, 0.5, 1.0, 1.0]),
])
def test_cb_drw_uses_discrete_planned_endpoints(start, ramp, expected):
    features, labels = separable(rows_per_class=2)
    result = fit_linear_head(features, labels, features, labels, {
        **SETTINGS, "max_epochs": len(expected), "drw_start_fraction": start,
        "drw_ramp_fraction": ramp,
    }, long_tail="cb-drw")
    assert [row.last_lambda for row in result.history] == expected


# ------------------------------------------------------------------- CB-DRW

def test_cb_drw_decimal_endpoint_is_not_rounded_up_by_binary_float():
    from otuformer.training.class_weights import drw_lambda

    from fractions import Fraction

    expected = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    for fractions in ((0.2, 0.1), (Fraction("0.2"), Fraction("0.1"))):
        assert [drw_lambda(i, 11, fractions=fractions) for i in range(11)] == expected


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
    # Four rows per class give every class the same effective weight, so a
    # positive lambda still applies one weight to all classes.
    assert record.uniform_class_weights is True
    assert record.used_non_uniform_weights is False
    assert record.any_non_uniform_weights is False
    assert record.selected_before_effective_reweighting is True
    assert record.pre_step_index == record.completed_steps - 1


def test_cb_drw_does_not_claim_reweighting_for_balanced_counts(monkeypatch) -> None:
    """A positive lambda is not reweighting when every class weight is equal."""
    from otuformer.downstream.classify import head as module

    features, labels = separable(rows_per_class=4)
    scores = iter([0.1, 0.9])
    monkeypatch.setattr(module, "_balanced_accuracy", lambda *a, **k: next(scores))

    result = fit_linear_head(
        features,
        labels,
        features,
        labels,
        {**SETTINGS, "max_epochs": 2, "monitor": "balanced-accuracy"},
        long_tail="cb-drw",
        steps_override=2,
    )

    record = result.cb_drw
    assert result.selected_epoch == 2
    assert record.last_lambda > 0.0
    assert record.uniform_class_weights is True
    assert record.used_non_uniform_weights is False
    assert record.any_non_uniform_weights is False
    assert record.selected_before_effective_reweighting is True


def test_cb_drw_reports_actual_nonuniform_weights_for_imbalanced_counts() -> None:
    features, labels = separable(rows_per_class=2)
    extra = np.tile(features[:1], (8, 1))
    train_x = np.vstack([features, extra])
    train_y = list(labels) + ["alpha"] * 8

    result = fit_linear_head(
        train_x,
        train_y,
        train_x,
        train_y,
        {**SETTINGS, "max_epochs": 4},
        long_tail="cb-drw",
    )

    record = result.cb_drw
    assert record.uniform_class_weights is False
    assert record.any_non_uniform_weights is True  # the last updates are reweighted
    # The selected checkpoint reports the updates it received, not the run end.
    assert record.used_non_uniform_weights == (record.last_lambda > 0.0)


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


def test_head_loader_rejects_invalid_classifier_tensor_shape_and_values(tmp_path: Path) -> None:
    import torch

    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pth"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)
    original = torch.load(path, weights_only=True)
    mutations = (
        ("shape", lambda payload: payload["linear"].__setitem__("bias", torch.zeros(len(result.classes) + 1))),
        ("shape", lambda payload: payload["linear"].__setitem__("weight", torch.zeros(len(result.classes) + 1, 2))),
        ("finite", lambda payload: payload["linear"]["weight"].__setitem__((0, 0), float("nan"))),
    )
    for message, mutate in mutations:
        payload = dict(original)
        payload["linear"] = dict(original["linear"])
        mutate(payload)
        torch.save(payload, path)
        with pytest.raises(ValueError, match=message):
            load_head(path, feature_identity=identity())


def test_head_load_detaches_saved_tensors(tmp_path: Path) -> None:
    import torch

    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pth"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)
    payload = torch.load(path, weights_only=True)
    for tensor in payload["linear"].values():
        tensor.requires_grad_(True)
    torch.save(payload, path)

    head = load_head(path, feature_identity=identity())

    assert head.classes == result.classes
    np.testing.assert_array_equal(head.weights, result.weights)
    np.testing.assert_array_equal(head.bias, result.bias)
    assert head.predict(features) == result.predict(features)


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

    assert "format_version" not in payload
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
    from otuformer.downstream.classify import head as module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the head fit built a model")

    import otuformer.vision.model as model_module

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
    from otuformer.downstream.classify import head as module

    features, labels = separable(rows_per_class=4)
    train_x, val_x = features[::2], features[1::2]
    train_y, val_y = labels[::2], labels[1::2]

    # The first epoch scores best, later epochs score worse: selection must win.
    scores = iter([0.9, 0.5, 0.4, 0.3])
    monkeypatch.setattr(module, "_balanced_accuracy", lambda *a, **k: next(scores))

    result = fit_linear_head(
        train_x, train_y, val_x, val_y, {**SETTINGS, "max_epochs": 4, "monitor": "balanced-accuracy"}
    )

    assert result.selected_epoch == 1
    # Recompute the winning parameters by fitting exactly one epoch.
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
    from otuformer.downstream.classify import head as module

    features, labels = separable(rows_per_class=4)
    scores = iter([0.9, 0.2, 0.1])
    monkeypatch.setattr(module, "_balanced_accuracy", lambda *a, **k: next(scores))

    result = fit_linear_head(
        features, labels, features, labels, {**SETTINGS, "max_epochs": 3}
    )
    path = tmp_path / "head.pt"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)
    head = load_head(path, feature_identity=identity())

    assert head.validation["selected_epoch"] == 1
    assert np.allclose(head.weights, result.weights)


def test_cb_drw_records_describe_the_selected_epoch_not_the_last(monkeypatch) -> None:
    """A head selected before the ramp must not report post-ramp weighting."""
    from otuformer.downstream.classify import head as module

    features, labels = separable(rows_per_class=4)
    # The first epoch wins before the schedule can apply reweighting.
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
    assert result.selected_epoch == 1
    # The first epoch ends before reweighting starts, so it saw lambda 0 only.
    assert record.last_lambda == 0.0
    assert record.used_non_uniform_weights is False
    assert record.selected_before_effective_reweighting is True
    assert record.completed_steps < 400


def test_old_versioned_head_and_identity_fields_are_rejected(tmp_path: Path) -> None:
    import torch

    features, labels = separable()
    result = fit_linear_head(features, labels, features, labels, SETTINGS)
    path = tmp_path / "head.pt"
    save_head(path, result, feature_identity=identity(), label_schema=result.classes)
    payload = torch.load(path, map_location="cpu", weights_only=True)

    versioned = dict(payload, format_version=1)
    torch.save(versioned, path)
    with pytest.raises(ValueError, match="legacy versioned head"):
        load_head(path, feature_identity=identity())

    legacy_identity = dict(payload)
    legacy_identity["feature_identity"] = {
        **payload["feature_identity"],
        "cls_feature_schema_version": 2,
    }
    torch.save(legacy_identity, path)
    with pytest.raises(ValueError, match="cls_feature_schema_version"):
        load_head(path, feature_identity=identity())
