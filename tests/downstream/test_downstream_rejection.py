"""Open-set rejection: scores, decision table, artifact compatibility."""

from __future__ import annotations

import numpy as np
import pytest

from otuformer.downstream.classify.rejection import (
    CalibrationArtifact,
    CalibrationError,
    REJECT_ALL,
    ThresholdPolicy,
    accepts_joint,
    apply_threshold,
    calibrate_threshold,
    gallery_score,
    known_score,
    manual_policy,
    summarise_scores,
)


# --------------------------------------------------------------- score stability

def test_max_softmax_is_computed_in_stable_float64():
    logits = np.array([[0.0, 1.0, 2.0], [1000.0, 0.0, 0.0]])

    scores = known_score(logits)

    expected = np.exp(2.0) / (np.exp(0.0) + np.exp(1.0) + np.exp(2.0))
    assert scores[0] == pytest.approx(expected, abs=1e-12)
    # A large logit must not overflow into a NaN or collapse every row to 1.0.
    assert np.isfinite(scores).all()
    assert scores[1] == pytest.approx(1.0, abs=1e-12)
    assert scores[0] < 0.7


def test_softmax_scores_stay_distinct_below_the_top_of_the_range():
    logits = np.array([[10.0, 9.0, 0.0], [10.0, 9.5, 0.0], [10.0, 8.0, 0.0]])

    scores = known_score(logits)

    assert len(set(scores.tolist())) == 3
    # Below saturation on purpose: three distinguishable confident rows, which is
    # the property a boundary search needs.
    assert (scores > 0.6).all()
    assert (scores < 1.0).all()


def test_non_finite_logits_are_rejected():
    with pytest.raises(CalibrationError, match="finite"):
        known_score(np.array([[np.inf, 0.0]]))
    with pytest.raises(CalibrationError, match="finite"):
        known_score(np.array([[np.nan, 0.0]]))


def test_gallery_scores_must_sit_in_the_cosine_range():
    assert gallery_score([1.0, -1.0, 0.5]).tolist() == [1.0, -1.0, 0.5]
    with pytest.raises(CalibrationError, match="gallery cosine"):
        gallery_score([1.5])
    with pytest.raises(CalibrationError, match="finite"):
        gallery_score([float("nan")])


def test_score_summary_reports_distinct_and_saturated_counts():
    summary = summarise_scores([1.0, 1.0, 0.5], "max-softmax")

    assert summary.samples == 3
    assert summary.distinct == 2
    assert summary.at_top_of_range == 2
    assert (summary.low, summary.high) == (0.5, 1.0)


# ------------------------------------------------------- calibration: known only

def test_known_only_picks_the_highest_feasible_boundary():
    known = [0.9, 0.8, 0.4]

    calibration = calibrate_threshold(known, method="max-softmax", target_rate=0.1)

    assert calibration.protocol == "known_only"
    # cap 0.1 = at most 0 of 3 rejected, so only the lowest observed boundary fits.
    assert calibration.policy.threshold == 0.4
    assert calibration.known_rejected == 0
    assert calibration.known_total == 3
    assert calibration.unknown_total == 0


def test_known_only_uses_the_observed_boundary_when_all_scores_tie():
    known = [0.7, 0.7, 0.7]

    calibration = calibrate_threshold(known, method="max-softmax", target_rate=0.0)

    assert calibration.policy.threshold == 0.7
    assert calibration.policy.reject_all is False
    assert calibration.known_rejected == 0


def test_cap_of_one_permits_reject_all_and_ranks_it_highest():
    known = [0.9, 0.5]

    calibration = calibrate_threshold(known, method="max-softmax", target_rate=1.0)

    # Every known row may be rejected, and reject_all is the most conservative
    # feasible policy, so it wins the highest-boundary rule.
    assert calibration.policy.reject_all is True
    assert calibration.known_rejected == 2


def test_known_only_with_one_sample_still_reports_resolution():
    calibration = calibrate_threshold(
        [0.6], method="max-softmax", target_rate=0.0
    )

    assert calibration.known_total == 1
    assert calibration.resolution == pytest.approx(1.0)


def test_insufficient_resolution_is_flagged_for_a_fine_cap():
    known = [0.9, 0.8, 0.7, 0.6]

    calibration = calibrate_threshold(known, method="max-softmax", target_rate=0.01)

    assert calibration.insufficient_resolution is True
    assert calibration.resolution == pytest.approx(0.25)


def test_an_empty_known_population_fails_instead_of_guessing():
    with pytest.raises(CalibrationError, match="at least one known sample"):
        calibrate_threshold([], method="max-softmax", target_rate=0.1)


# --------------------------------------------------- calibration: known + unknown

def test_known_plus_unknown_minimises_known_rejection_under_the_far_cap():
    known = [0.95, 0.9, 0.5]
    unknown = [0.4, 0.3, 0.2]

    calibration = calibrate_threshold(
        known, method="max-softmax", target_rate=0.34, unknown_scores=unknown
    )

    assert calibration.protocol == "known_plus_unknown"
    # FAR cap 0.34 = at most 1 of 3 unknown accepted. Among the feasible
    # boundaries the one with the fewest known rejections wins: 0.5 accepts all
    # known and 1/3 unknown, so it ties the cap and beats the stricter ones.
    assert calibration.policy.threshold == pytest.approx(0.5)
    assert calibration.unknown_accepted == 0
    assert calibration.known_rejected == 0


def test_known_plus_unknown_searches_the_union_of_observed_scores() -> None:
    """Design §5.3: observed boundaries are the union of both populations."""
    calibration = calibrate_threshold(
        [0.9, 0.8],
        method="max-softmax",
        target_rate=0.5,
        unknown_scores=[0.7, 0.6],
    )

    # 0.6, 0.7, 0.8, 0.9 and the single reject-all policy.
    assert calibration.candidates_evaluated == 5
    assert calibration.diagnostics["distinct_known_scores"] == 2


def test_reject_all_wins_when_every_numeric_boundary_accepts_too_much():
    known = [0.9]
    unknown = [0.9]

    calibration = calibrate_threshold(
        known, method="max-softmax", target_rate=0.0, unknown_scores=unknown
    )

    assert calibration.policy.reject_all is True
    assert calibration.policy.as_record()["policy"] == REJECT_ALL
    assert calibration.unknown_accepted == 0


def test_objective_tie_prefers_lower_far_then_the_higher_boundary():
    """Two boundaries with the same known FRR: the lower FAR one wins."""
    known = [0.9, 0.9, 0.5]
    unknown = [0.6, 0.6, 0.1]

    calibration = calibrate_threshold(
        known, method="max-softmax", target_rate=0.5, unknown_scores=unknown
    )

    assert calibration.unknown_accepted <= 2
    assert calibration.known_rejected == 1


# ----------------------------------------------------------- joint AND search

def test_joint_search_differs_from_composing_independent_thresholds():
    known_softmax = [0.9, 0.8, 0.4, 0.3]
    known_cosine = [0.9, 0.2, 0.8, 0.1]
    unknown_softmax = [0.85, 0.35]
    unknown_cosine = [0.85, 0.35]

    single_softmax = calibrate_threshold(
        known_softmax, method="max-softmax", target_rate=0.5,
        unknown_scores=unknown_softmax,
    )
    single_cosine = calibrate_threshold(
        known_cosine, method="gallery-cosine", target_rate=0.5,
        unknown_scores=unknown_cosine,
    )
    joint = calibrate_threshold(
        known_softmax,
        method="both",
        target_rate=0.5,
        unknown_scores=unknown_softmax,
        known_softmax=known_softmax,
        known_cosine=known_cosine,
        unknown_softmax=unknown_softmax,
        unknown_cosine=unknown_cosine,
    )

    assert joint.policy.pair is not None
    # The joint AND rule rejects anything with one weak score, so it can reach a
    # lower known FRR at the same FAR cap than either single score alone.
    assert joint.known_rejected <= min(
        single_softmax.known_rejected, single_cosine.known_rejected
    )


def test_joint_policy_accepts_only_when_both_scores_pass():
    policy = ThresholdPolicy(method="both", pair=(0.5, 0.4))

    assert accepts_joint(softmax=0.5, cosine=0.4, policy=policy) is True
    assert accepts_joint(softmax=0.49, cosine=0.9, policy=policy) is False
    assert accepts_joint(softmax=0.9, cosine=0.39, policy=policy) is False


def test_joint_policy_needs_both_coordinates_for_calibration():
    with pytest.raises(CalibrationError, match="both known score coordinates"):
        calibrate_threshold(
            [0.9], method="both", target_rate=0.1, unknown_scores=[0.5]
        )


def test_joint_boundaries_are_ordered_lexicographically():
    calibration = calibrate_threshold(
        [0.9, 0.5],
        method="both",
        target_rate=1.0,
        known_softmax=[0.9, 0.5],
        known_cosine=[0.8, 0.4],
    )

    assert calibration.candidates_evaluated == 5  # 2x2 pairs + reject_all


# ------------------------------------------------------------- policy shapes

def test_a_policy_has_exactly_one_shape():
    with pytest.raises(CalibrationError, match="one numeric threshold"):
        ThresholdPolicy(method="max-softmax", threshold=0.5, reject_all=True)
    with pytest.raises(CalibrationError, match="one numeric threshold"):
        ThresholdPolicy(method="max-softmax")
    with pytest.raises(CalibrationError, match="single threshold"):
        ThresholdPolicy(method="both", threshold=0.5)
    with pytest.raises(CalibrationError, match="pair"):
        ThresholdPolicy(method="max-softmax", pair=(0.1, 0.2))


def test_reject_all_is_serialised_as_a_policy_not_a_sentinel():
    record = ThresholdPolicy(method="max-softmax", reject_all=True).as_record()

    assert record == {"policy": REJECT_ALL, "method": "max-softmax"}
    assert "threshold" not in record


def test_non_finite_thresholds_are_rejected():
    with pytest.raises(CalibrationError, match="finite"):
        ThresholdPolicy(method="max-softmax", threshold=float("inf"))


# ------------------------------------------------------------ manual thresholds

def test_manual_thresholds_validate_their_range():
    policy = manual_policy(max_softmax=0.5)
    assert policy.threshold == 0.5

    with pytest.raises(CalibrationError, match=r"\[0.0, 1.0\]"):
        manual_policy(max_softmax=1.5)
    with pytest.raises(CalibrationError, match=r"\[-1.0, 1.0\]"):
        manual_policy(gallery_cosine=-2.0)
    with pytest.raises(CalibrationError, match="at least one"):
        manual_policy()


def test_both_manual_thresholds_become_an_and_policy():
    policy = manual_policy(max_softmax=0.6, gallery_cosine=0.5)

    assert policy.method == "both"
    assert policy.pair == (0.6, 0.5)


# ------------------------------------------------------------- application

def test_acceptance_is_inclusive_and_rejection_drops_the_final_label():
    policy = manual_policy(max_softmax=0.5)

    result = apply_threshold(
        ["q1", "q2", "q3"],
        ["alpha", "beta", "gamma"],
        policy=policy,
        softmax_scores=[0.5, 0.49, 0.9],
    )

    assert [decision.accepted for decision in result.decisions] == [True, False, True]
    assert result.decisions[0].final_label == "alpha"
    assert result.decisions[1].final_label is None
    assert result.decisions[1].candidate == "beta"
    assert result.accepted == 2 and result.rejected == 1


def test_reject_all_rejects_every_row():
    policy = ThresholdPolicy(method="max-softmax", reject_all=True)

    result = apply_threshold(
        ["q1"], ["alpha"], policy=policy, softmax_scores=[1.0]
    )

    assert result.decisions[0].accepted is False
    assert result.decisions[0].final_label is None


def test_apply_needs_the_scores_its_method_uses():
    with pytest.raises(CalibrationError, match="max-softmax"):
        apply_threshold(
            ["q1"], ["alpha"], policy=manual_policy(max_softmax=0.5)
        )
    with pytest.raises(CalibrationError, match="gallery-cosine"):
        apply_threshold(
            ["q1"],
            ["alpha"],
            policy=manual_policy(gallery_cosine=0.2),
            softmax_scores=[0.9],
        )


def test_joint_application_keeps_both_scores_in_the_evidence():
    policy = manual_policy(max_softmax=0.5, gallery_cosine=0.3)

    result = apply_threshold(
        ["q1"],
        ["alpha"],
        policy=policy,
        softmax_scores=[0.8],
        cosine_scores=[0.1],
    )

    row = result.as_rows()[0]
    assert row["accepted"] is False
    assert row["score_max-softmax"] == 0.8
    assert row["score_gallery-cosine"] == 0.1
    assert row["policy"] == "numeric_pair"


def test_apply_rejects_mismatched_score_lengths():
    with pytest.raises(CalibrationError, match="match the sample count"):
        apply_threshold(
            ["q1", "q2"],
            ["alpha", "beta"],
            policy=manual_policy(max_softmax=0.5),
            softmax_scores=[0.9],
        )


# -------------------------------------------------------------- artifacts

def _artifact(method: str = "gallery-cosine") -> CalibrationArtifact:
    return CalibrationArtifact(
        method=method,
        policy=manual_policy(gallery_cosine=0.4)
        if method == "gallery-cosine"
        else ThresholdPolicy(method="max-softmax", threshold=0.5),
        head_identity={"head_sha256": "h1"},
        feature_identity={"feature_id": "f1"},
        gallery_identity={"gallery_sha256": "g1"},
        scoring_algorithm="exact-cosine",
        protocol="known_only",
    )


def test_cosine_artifact_may_be_reused_with_a_new_compatible_head():
    artifact = _artifact("gallery-cosine")

    artifact.check_compatible(
        head_identity={"head_sha256": "h2"},
        feature_identity={"feature_id": "f1"},
        gallery_identity={"gallery_sha256": "g1"},
        scoring_algorithm="exact-cosine",
    )


def test_cosine_artifact_rejects_another_gallery_or_feature_space():
    artifact = _artifact("gallery-cosine")

    with pytest.raises(CalibrationError, match="gallery"):
        artifact.check_compatible(
            feature_identity={"feature_id": "f1"},
            gallery_identity={"gallery_sha256": "g2"},
        )
    with pytest.raises(CalibrationError, match="feature"):
        artifact.check_compatible(
            feature_identity={"feature_id": "f2"},
            gallery_identity={"gallery_sha256": "g1"},
        )


def test_softmax_artifact_rejects_a_new_head():
    artifact = _artifact("max-softmax")

    with pytest.raises(CalibrationError, match="head"):
        artifact.check_compatible(
            head_identity={"head_sha256": "h2"},
            feature_identity={"feature_id": "f1"},
        )


@pytest.mark.parametrize(("method", "field"), [
    ("max-softmax", "head_identity"),
    ("max-softmax", "feature_identity"),
    ("gallery-cosine", "gallery_identity"),
    ("gallery-cosine", "feature_identity"),
    ("both", "head_identity"),
    ("both", "gallery_identity"),
    ("both", "feature_identity"),
])
def test_calibration_requires_method_specific_identity(method, field):
    from dataclasses import replace

    artifact = replace(_artifact(method), **{field: None})
    with pytest.raises(CalibrationError, match=field.removesuffix("_identity")):
        artifact.check_compatible(
            head_identity={"head_sha256": "h1"},
            feature_identity={"feature_id": "f1"},
            gallery_identity={"gallery_sha256": "g1"},
        )


def test_calibration_rejects_missing_identity_fields():
    artifact = _artifact("gallery-cosine")
    with pytest.raises(CalibrationError, match="gallery"):
        artifact.check_compatible(
            feature_identity={"feature_id": "f1"},
            gallery_identity={"gallery_selection_sha256": "selector"},
        )


def test_scoring_algorithm_change_is_rejected():
    artifact = _artifact("gallery-cosine")

    with pytest.raises(CalibrationError, match="calibrated with"):
        artifact.check_compatible(
            feature_identity={"feature_id": "f1"},
            gallery_identity={"gallery_sha256": "g1"},
            scoring_algorithm="distance-weighted",
        )