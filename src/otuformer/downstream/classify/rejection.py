"""Open-set rejection: stable scores, manual thresholds, calibrated policies.

Design §5.3 decides the search order, so this module implements exactly one
reading of it:

* numeric candidates are the sorted distinct observed scores (a Cartesian
  product for the joint ``both`` rule), plus one global ``reject_all`` policy;
* the *boundary rank* orders candidates from the lowest numeric threshold up to
  ``reject_all``, so a higher rank is the more conservative policy;
* the protocols filter by a cap first and only then apply their objectives.

Nothing here infers a split from a filename or tunes on a final test partition;
the caller owns which selections it passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

SCORE_METHODS = ("max-softmax", "gallery-cosine", "both")
SOFTMAX_RANGE = (0.0, 1.0)
COSINE_RANGE = (-1.0, 1.0)
REJECT_ALL = "reject_all"


class CalibrationError(ValueError):
    """A calibration request the decision table cannot answer."""


@dataclass(frozen=True)
class ScoreRange:
    method: str
    low: float
    high: float


def _score_range(method: str) -> ScoreRange:
    if method == "max-softmax":
        return ScoreRange(method, *SOFTMAX_RANGE)
    if method in ("gallery-cosine", "both"):
        # For the joint rule the softmax coordinate still lives in [0, 1]; the
        # cosine coordinate lives in [-1, 1]. ``both`` is checked per coordinate.
        return ScoreRange(method, *COSINE_RANGE)
    raise CalibrationError(
        f"unknown score method {method!r}; choose one of {', '.join(SCORE_METHODS)}"
    )


# ------------------------------------------------------------- stable scores


def known_score(logits: np.ndarray) -> np.ndarray:
    """Maximum softmax probability per row, computed in stable float64.

    Subtracting the row maximum before exponentiating is what keeps a confident
    row from saturating: without it, ``exp`` overflows and every top score
    collapses to 1.0, which would make every boundary above 1.0 indistinguishable.
    """
    matrix = np.asarray(logits, dtype=np.float64)
    if matrix.ndim != 2:
        raise CalibrationError("logits must be two-dimensional")
    if matrix.shape[1] < 1:
        raise CalibrationError("logits must have at least one class column")
    if not np.isfinite(matrix).all():
        raise CalibrationError("logits contain non-finite values")
    shifted = matrix - matrix.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    probabilities = exponentiated / exponentiated.sum(axis=1, keepdims=True)
    return probabilities.max(axis=1)


def gallery_score(scores: Sequence[float]) -> np.ndarray:
    """Maximum gallery cosine per query, validated against the score range."""
    values = np.asarray(list(scores), dtype=np.float64)
    if values.ndim != 1:
        raise CalibrationError("gallery scores must be one value per query")
    if not np.isfinite(values).all():
        raise CalibrationError(
            "gallery scores contain non-finite values; every query needs at least "
            "one gallery neighbor"
        )
    low, high = COSINE_RANGE
    if ((values < low) | (values > high)).any():
        raise CalibrationError(
            f"gallery cosine scores must lie in [{low}, {high}]; got "
            f"[{float(values.min())}, {float(values.max())}]"
        )
    return values


@dataclass(frozen=True)
class ScoreSummary:
    method: str
    samples: int
    distinct: int
    at_top_of_range: int
    low: float
    high: float


def summarise_scores(values: Sequence[float], method: str) -> ScoreSummary:
    """Distinct-score and saturation diagnostics the design asks to report."""
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise CalibrationError("no scores to summarise")
    _, high = (
        SOFTMAX_RANGE if method == "max-softmax" else COSINE_RANGE
    )
    return ScoreSummary(
        method=method,
        samples=int(array.size),
        distinct=int(np.unique(array).size),
        at_top_of_range=int(np.sum(array == high)),
        low=float(array.min()),
        high=float(array.max()),
    )


# ------------------------------------------------------------------ decisions


@dataclass(frozen=True)
class ThresholdPolicy:
    """A serializable decision boundary.

    Exactly one shape is valid: a single numeric ``threshold``, a numeric
    ``pair`` for the joint rule, or the ``reject_all`` policy. No sentinel float
    stands in for a policy.
    """

    method: str
    threshold: float | None = None
    pair: tuple[float, float] | None = None
    reject_all: bool = False
    rank: int = 0

    def __post_init__(self) -> None:
        shapes = [
            self.threshold is not None,
            self.pair is not None,
            self.reject_all,
        ]
        if sum(shapes) != 1:
            raise CalibrationError(
                "a threshold policy is either one numeric threshold, one numeric "
                "pair, or the reject_all policy"
            )
        if self.threshold is not None and self.method != "max-softmax" and self.method != "gallery-cosine":
            raise CalibrationError("a single threshold needs a single-score method")
        if self.pair is not None and self.method != "both":
            raise CalibrationError("a threshold pair needs the joint 'both' method")
        for value in filter(None, (self.threshold, *(self.pair or ()))):
            if not np.isfinite(value):
                raise CalibrationError("thresholds must be finite")

    def as_record(self) -> dict[str, Any]:
        if self.reject_all:
            return {"policy": REJECT_ALL, "method": self.method}
        if self.pair is not None:
            return {
                "policy": "numeric_pair",
                "method": self.method,
                "max_softmax": self.pair[0],
                "gallery_cosine": self.pair[1],
                "rank": self.rank,
            }
        return {
            "policy": "numeric",
            "method": self.method,
            "threshold": self.threshold,
            "rank": self.rank,
        }


def accepts(
    *, score: float, method: str, policy: ThresholdPolicy
) -> bool:
    """Inclusive acceptance rule shared by every threshold source."""
    if policy.reject_all:
        return False
    if policy.pair is None:
        assert policy.threshold is not None
        return float(score) >= policy.threshold
    softmax, cosine = policy.pair
    # ``score`` for a joint policy is supplied as a two-value tuple by callers;
    # a plain float is a programming error rather than a silently wrong answer.
    raise CalibrationError(
        "the joint 'both' policy needs both scores; use accepts_joint()"
    )


def accepts_joint(
    *, softmax: float, cosine: float, policy: ThresholdPolicy
) -> bool:
    """AND acceptance: every enabled score must meet its own threshold."""
    if policy.reject_all:
        return False
    if policy.pair is None:
        raise CalibrationError("accepts_joint needs a 'both' policy")
    return float(softmax) >= policy.pair[0] and float(cosine) >= policy.pair[1]


@dataclass(frozen=True)
class CandidateOutcome:
    policy: ThresholdPolicy
    known_rejected: int
    unknown_accepted: int
    known_total: int
    unknown_total: int
    feasible: bool

    @property
    def known_frr(self) -> float:
        return self.known_rejected / self.known_total if self.known_total else float("nan")

    @property
    def unknown_far(self) -> float:
        return (
            self.unknown_accepted / self.unknown_total
            if self.unknown_total
            else float("nan")
        )


def _acceptance_counts(
    policy: ThresholdPolicy,
    known: np.ndarray,
    unknown: np.ndarray | None,
    known_softmax: np.ndarray | None,
    unknown_softmax: np.ndarray | None,
    known_cosine: np.ndarray | None,
    unknown_cosine: np.ndarray | None,
) -> tuple[int, int]:
    def accepted(scores_softmax, scores_cosine) -> int:
        if policy.reject_all:
            return 0
        if policy.pair is None:
            assert policy.threshold is not None
            target = scores_cosine if policy.method == "gallery-cosine" else scores_softmax
            assert target is not None
            return int(np.sum(target >= policy.threshold))
        assert scores_softmax is not None and scores_cosine is not None
        return int(
            np.sum((scores_softmax >= policy.pair[0]) & (scores_cosine >= policy.pair[1]))
        )

    known_accepted = accepted(known_softmax, known_cosine)
    known_rejected = len(known) - known_accepted
    unknown_accepted = 0
    if unknown is not None:
        unknown_accepted = accepted(unknown_softmax, unknown_cosine)
    return known_rejected, unknown_accepted


def _observed(*arrays: np.ndarray | None) -> np.ndarray:
    """Sorted distinct observed scores across every supplied population."""
    present = [np.asarray(array, dtype=np.float64) for array in arrays if array is not None]
    present = [array for array in present if array.size]
    return np.unique(np.concatenate(present)) if present else np.asarray([], float)


def _candidates(
    *,
    method: str,
    known_softmax: np.ndarray | None,
    known_cosine: np.ndarray | None,
    unknown_softmax: np.ndarray | None = None,
    unknown_cosine: np.ndarray | None = None,
    counts: tuple[int, int],
) -> list[ThresholdPolicy]:
    """Every observed boundary in ascending order, then the global reject_all.

    With an unknown population the observed boundaries are the union of known
    and unknown scores (design §5.3), not the known scores alone.
    """
    policies: list[ThresholdPolicy] = []
    if method == "both":
        softmax_values = _observed(known_softmax, unknown_softmax)
        cosine_values = _observed(known_cosine, unknown_cosine)
        pairs = sorted(
            ((float(a), float(b)) for a in softmax_values for b in cosine_values)
        )
        for rank, pair in enumerate(pairs):
            policies.append(
                ThresholdPolicy(method="both", pair=pair, rank=rank)
            )
    else:
        values = _observed(
            known_cosine if method == "gallery-cosine" else known_softmax,
            unknown_cosine if method == "gallery-cosine" else unknown_softmax,
        )
        for rank, value in enumerate(sorted(float(v) for v in values)):
            policies.append(
                ThresholdPolicy(method=method, threshold=value, rank=rank)
            )
    policies.append(
        ThresholdPolicy(method=method, reject_all=True, rank=len(policies))
    )
    return policies


@dataclass(frozen=True)
class Calibration:
    policy: ThresholdPolicy
    protocol: str
    method: str
    requested_cap: float
    known_rejected: int
    known_total: int
    unknown_accepted: int
    unknown_total: int
    resolution: float
    insufficient_resolution: bool
    candidates_evaluated: int
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "method": self.method,
            "policy": self.policy.as_record(),
            "requested_cap": self.requested_cap,
            "counts": {
                "known_rejected": self.known_rejected,
                "known_total": self.known_total,
                "unknown_accepted": self.unknown_accepted,
                "unknown_total": self.unknown_total,
            },
            "achieved": {
                "known_false_rejection": (
                    self.known_rejected / self.known_total if self.known_total else None
                ),
                "unknown_false_acceptance": (
                    self.unknown_accepted / self.unknown_total
                    if self.unknown_total
                    else None
                ),
            },
            "resolution": self.resolution,
            "insufficient_resolution": self.insufficient_resolution,
            "candidates_evaluated": self.candidates_evaluated,
            "diagnostics": dict(self.diagnostics),
        }


def calibrate_threshold(
    known_scores: Sequence[float],
    *,
    method: str,
    target_rate: float,
    unknown_scores: Sequence[float] | None = None,
    known_softmax: Sequence[float] | None = None,
    unknown_softmax: Sequence[float] | None = None,
    known_cosine: Sequence[float] | None = None,
    unknown_cosine: Sequence[float] | None = None,
) -> Calibration:
    """Search one protocol's candidates and return the selected policy.

    ``method="both"`` needs both coordinate arrays for the known population and,
    when supplied, for the unknown population.
    """
    if method not in SCORE_METHODS:
        raise CalibrationError(
            f"unknown score method {method!r}; choose one of {', '.join(SCORE_METHODS)}"
        )
    if not np.isfinite(target_rate) or not (0.0 <= target_rate <= 1.0):
        raise CalibrationError(
            f"the requested cap must be a fraction in [0, 1]; got {target_rate!r}"
        )
    known = np.asarray(list(known_scores), dtype=np.float64)
    if known.size == 0:
        raise CalibrationError("calibration needs at least one known sample")
    unknown = (
        np.asarray(list(unknown_scores), dtype=np.float64)
        if unknown_scores is not None
        else None
    )
    if unknown is not None and unknown.size == 0:
        raise CalibrationError(
            "an unknown calibration selection was supplied but has no rows"
        )

    if method == "both":
        if known_softmax is None or known_cosine is None:
            raise CalibrationError(
                "the joint 'both' calibration needs both known score coordinates"
            )
        known_sm = np.asarray(list(known_softmax), dtype=np.float64)
        known_cs = np.asarray(list(known_cosine), dtype=np.float64)
        unknown_sm = (
            np.asarray(list(unknown_softmax), dtype=np.float64)
            if unknown_softmax is not None
            else None
        )
        unknown_cs = (
            np.asarray(list(unknown_cosine), dtype=np.float64)
            if unknown_cosine is not None
            else None
        )
    else:
        known_sm = known if method == "max-softmax" else None
        known_cs = known if method == "gallery-cosine" else None
        unknown_sm = (
            unknown if (unknown is not None and method == "max-softmax") else None
        )
        unknown_cs = (
            unknown if (unknown is not None and method == "gallery-cosine") else None
        )

    count_known = len(known)
    count_unknown = len(unknown) if unknown is not None else 0
    policies = _candidates(
        method=method,
        known_softmax=known_sm,
        known_cosine=known_cs,
        unknown_softmax=unknown_sm,
        unknown_cosine=unknown_cs,
        counts=(count_known, count_unknown),
    )
    outcomes: list[CandidateOutcome] = []
    for policy in policies:
        known_rejected, unknown_accepted = _acceptance_counts(
            policy,
            known,
            unknown,
            known_sm,
            unknown_sm,
            known_cs,
            unknown_cs,
        )
        if unknown is None:
            feasible = (known_rejected / count_known) <= target_rate
        else:
            feasible = (unknown_accepted / count_unknown) <= target_rate
        outcomes.append(
            CandidateOutcome(
                policy=policy,
                known_rejected=known_rejected,
                unknown_accepted=unknown_accepted,
                known_total=count_known,
                unknown_total=count_unknown,
                feasible=feasible,
            )
        )
    feasible = [outcome for outcome in outcomes if outcome.feasible]
    if not feasible:
        raise CalibrationError(
            "no candidate satisfies the requested cap; the cap is not attainable "
            f"for this population with method {method!r}"
        )

    if unknown is None:
        protocol = "known_only"
        # Highest boundary rank; ties cannot occur because rejection counts are
        # monotone along the rank, and reject_all is ranked above every number.
        selected = max(feasible, key=lambda outcome: outcome.policy.rank)
    else:
        protocol = "known_plus_unknown"
        # Lowest known FRR, then lowest unknown FAR, then the higher boundary.
        selected = min(
            feasible,
            key=lambda outcome: (
                outcome.known_rejected,
                outcome.unknown_accepted,
                -outcome.policy.rank,
            ),
        )

    resolution = (
        1.0 / count_unknown if unknown is not None else 1.0 / count_known
    )
    constrained_population = count_unknown if unknown is not None else count_known
    diagnostics = {
        "distinct_known_scores": int(np.unique(known).size),
        "boundary_policy": selected.policy.as_record(),
        "feasible_candidates": len(feasible),
        "known_only_frr": selected.known_frr,
        "unknown_far": selected.unknown_far if unknown is not None else None,
    }
    return Calibration(
        policy=selected.policy,
        protocol=protocol,
        method=method,
        requested_cap=float(target_rate),
        known_rejected=selected.known_rejected,
        known_total=count_known,
        unknown_accepted=selected.unknown_accepted,
        unknown_total=count_unknown,
        resolution=resolution,
        insufficient_resolution=bool(
            target_rate > 0 and target_rate < resolution / 2
        )
        or bool(target_rate < resolution),
        candidates_evaluated=len(outcomes),
        diagnostics=diagnostics,
    )


# --------------------------------------------------------------- application


@dataclass(frozen=True)
class RejectionDecision:
    sample_id: str
    candidate: str
    accepted: bool
    scores: dict[str, float]
    method: str
    policy: dict[str, Any]

    @property
    def final_label(self) -> str | None:
        """A rejected row has no final known label (design §5.3)."""
        return self.candidate if self.accepted else None


@dataclass(frozen=True)
class RejectionResult:
    decisions: tuple[RejectionDecision, ...]
    method: str

    @property
    def accepted(self) -> int:
        return sum(1 for decision in self.decisions if decision.accepted)

    @property
    def rejected(self) -> int:
        return len(self.decisions) - self.accepted

    def as_rows(self) -> list[dict[str, Any]]:
        rows = []
        for decision in self.decisions:
            row = {
                "sample_id": decision.sample_id,
                "candidate": decision.candidate,
                "accepted": decision.accepted,
                "final_label": decision.final_label,
                "method": decision.method,
                "policy": decision.policy.get("policy"),
            }
            for name, value in decision.scores.items():
                row[f"score_{name}"] = value
            rows.append(row)
        return rows


def manual_policy(
    *,
    max_softmax: float | None = None,
    gallery_cosine: float | None = None,
) -> ThresholdPolicy:
    """A manual threshold source: one score, or both as AND."""
    if max_softmax is None and gallery_cosine is None:
        raise CalibrationError("a manual rejection needs at least one threshold")
    for name, value, (low, high) in (
        ("max-softmax", max_softmax, SOFTMAX_RANGE),
        ("gallery-cosine", gallery_cosine, COSINE_RANGE),
    ):
        if value is None:
            continue
        if not np.isfinite(value) or not (low <= value <= high):
            raise CalibrationError(
                f"the manual {name} threshold must be finite and in [{low}, {high}]; "
                f"got {value!r}"
            )
    if max_softmax is not None and gallery_cosine is not None:
        return ThresholdPolicy(method="both", pair=(float(max_softmax), float(gallery_cosine)))
    if max_softmax is not None:
        return ThresholdPolicy(method="max-softmax", threshold=float(max_softmax))
    return ThresholdPolicy(method="gallery-cosine", threshold=float(gallery_cosine))


def apply_threshold(
    sample_ids: Sequence[str],
    candidates: Sequence[str],
    *,
    policy: ThresholdPolicy,
    softmax_scores: Sequence[float] | None = None,
    cosine_scores: Sequence[float] | None = None,
) -> RejectionResult:
    """Apply one policy to already-computed scores."""
    if len(sample_ids) != len(candidates):
        raise CalibrationError("every sample needs one candidate class")
    if policy.method in ("max-softmax", "both") and softmax_scores is None:
        raise CalibrationError(
            f"method {policy.method!r} needs max-softmax scores"
        )
    if policy.method in ("gallery-cosine", "both") and cosine_scores is None:
        raise CalibrationError(
            f"method {policy.method!r} needs gallery-cosine scores"
        )
    if softmax_scores is not None and len(softmax_scores) != len(sample_ids):
        raise CalibrationError("softmax scores must match the sample count")
    if cosine_scores is not None and len(cosine_scores) != len(sample_ids):
        raise CalibrationError("cosine scores must match the sample count")

    decisions: list[RejectionDecision] = []
    record = policy.as_record()
    for index, (sample_id, candidate) in enumerate(zip(sample_ids, candidates)):
        scores: dict[str, float] = {}
        if softmax_scores is not None:
            scores["max-softmax"] = float(softmax_scores[index])
        if cosine_scores is not None:
            scores["gallery-cosine"] = float(cosine_scores[index])
        if policy.pair is not None:
            accepted = accepts_joint(
                softmax=scores["max-softmax"],
                cosine=scores["gallery-cosine"],
                policy=policy,
            )
        else:
            assert policy.threshold is not None or policy.reject_all
            value = (
                scores.get("gallery-cosine")
                if policy.method == "gallery-cosine"
                else scores.get("max-softmax")
            )
            accepted = (
                False
                if policy.reject_all
                else float(value) >= float(policy.threshold)
            )
        decisions.append(
            RejectionDecision(
                sample_id=sample_id,
                candidate=candidate,
                accepted=accepted,
                scores=scores,
                method=policy.method,
                policy=record,
            )
        )
    return RejectionResult(decisions=tuple(decisions), method=policy.method)


# ------------------------------------------------------------- compatibility


@dataclass(frozen=True)
class CalibrationArtifact:
    """The identity a calibration artifact pins, for reuse checks."""

    method: str
    policy: ThresholdPolicy
    head_identity: dict[str, Any] | None
    feature_identity: dict[str, Any] | None
    gallery_identity: dict[str, Any] | None
    scoring_algorithm: str
    protocol: str
    record: dict[str, Any] = field(default_factory=dict)

    def check_compatible(
        self,
        *,
        head_identity: Mapping[str, Any] | None = None,
        feature_identity: Mapping[str, Any] | None = None,
        gallery_identity: Mapping[str, Any] | None = None,
        scoring_algorithm: str | None = None,
    ) -> None:
        """Reject stale score sources; identity is mandatory for consumed inputs."""
        if not self.feature_identity:
            raise CalibrationError("the calibration artifact is missing required feature identity")
        if self.method in ("max-softmax", "both") and not self.head_identity:
            raise CalibrationError("the calibration artifact is missing required head identity")
        if self.method in ("gallery-cosine", "both") and not self.gallery_identity:
            raise CalibrationError("the calibration artifact is missing required gallery identity")
        if scoring_algorithm is not None and scoring_algorithm != self.scoring_algorithm:
            raise CalibrationError(
                f"the artifact was calibrated with {self.scoring_algorithm!r} but "
                f"this run uses {scoring_algorithm!r}"
            )
        if self.method not in ("max-softmax", "gallery-cosine", "both"):
            raise CalibrationError(f"unsupported calibration method: {self.method!r}")
        if self.method in ("max-softmax", "both"):
            _require_same("head", self.head_identity, head_identity)
        if self.method in ("gallery-cosine", "both"):
            _require_same("gallery", self.gallery_identity, gallery_identity)
        _require_same("feature", self.feature_identity, feature_identity)


def _require_same(
    name: str, recorded: Mapping[str, Any] | None, requested: Mapping[str, Any] | None
) -> None:
    if not recorded or not requested:
        raise CalibrationError(f"the calibration artifact is missing required {name} identity")
    mismatch = {
        key: (recorded.get(key), requested.get(key))
        for key in requested
        if key != "sha256" and (key not in recorded or recorded[key] != requested[key])
    }
    if mismatch:
        kinds = ", ".join(sorted(mismatch))
        hint = (
            "; gallery binding includes selection-file bytes and row order; "
            "reuse the original file byte-for-byte, including formatting"
            if name == "gallery" else ""
        )
        raise CalibrationError(
            f"the calibration artifact is stale for a different {name} "
            f"({kinds}: recorded vs current = {mismatch}); a {name} change needs a "
            "new calibration or a manual threshold" + hint
        )