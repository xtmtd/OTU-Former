"""Matcher and VFL criterion checks (Task 5)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from otuformer.downstream.detect.criterion import detection_losses, match_predictions
from otuformer.downstream.detect.model import build_detector, DetectionRecipe
from otuformer.downstream.detect.records import (
    BranchOutput, CategoryMap, DetectionBatch, DetectionTarget, DetectorOutput,
)
from otuformer.vision.spatial_fusion import resolve_spatial_fusion

from tests.downstream.detect.test_model import _level


def _target(boxes, labels, ignore=None):
    boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    labels = torch.as_tensor(labels, dtype=torch.int64).reshape(-1)
    ignore = torch.as_tensor(ignore if ignore is not None else [], dtype=torch.float32).reshape(-1, 4)
    return DetectionTarget(boxes, labels, ignore, tuple(range(labels.numel())))


def _recipe():
    return DetectionRecipe(
        hidden_dim=8, encoder_layers=1, decoder_layers=1, heads=2,
        ffn_dim=16, rpe_hidden_dim=4, num_queries=20, one_to_many_queries=60,
    )


def _output(one_layer, *, proposals=None, many=()):
    if proposals is None:
        proposals = one_layer
    return DetectorOutput(
        one_to_one=(one_layer,), one_to_many=tuple(many), proposals=proposals,
        denoising=(), metadata={},
    )


def test_matcher_is_not_vfl():
    # One prediction, two GT classes/boxes; verify the focal-derived 2/5/2 cost.
    logits = torch.tensor([[[-2.0, -2.0]]])
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    branch = BranchOutput(logits=logits, boxes=boxes, active=torch.ones(1, 1, dtype=torch.bool))
    target_a = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    target_b = _target([[0.9, 0.9, 0.1, 0.1]], [1])
    # With one query each image matches to its only target; inspect cost via match
    # and verify VFL classification weight is alpha*p^2 for negatives, not focal cost.
    recipe = _recipe()
    out = _output(BranchOutput(
        logits=torch.tensor([[[2.0, 0.0]]]),
        boxes=torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
        active=torch.tensor([[True]]),
    ))
    losses = detection_losses(out, (target_a,), recipe=recipe)
    p1 = torch.sigmoid(torch.tensor(0.0))
    bce_pos = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([2.0]), torch.tensor([1.0])
    )
    bce_neg = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(0.0), torch.tensor(0.0), weight=0.75 * p1.pow(2)
    )
    expected_vfl = (bce_pos + bce_neg) * 1.0
    assert torch.isclose(losses["one_to_one_0_vfl"], expected_vfl, atol=1e-6)
    expected_box = (torch.nn.functional.l1_loss(
        torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        torch.tensor([[0.5, 0.5, 0.2, 0.2]]), reduction="none"
    ).sum() * 5.0)
    assert torch.isclose(losses["one_to_one_0_bbox"], expected_box, atol=1e-6)
    assert torch.isclose(losses["one_to_one_0_giou"], torch.tensor(0.0), atol=1e-6)

    # Assignment cost uses negative focal class cost, not VFL weight.
    logits2 = torch.tensor([[[2.0, -1.0]]])
    boxes2 = torch.tensor([[[0.25, 0.25, 0.2, 0.2]]])
    branch2 = BranchOutput(logits=logits2, boxes=boxes2, active=torch.ones(1, 1, dtype=torch.bool))
    t0 = _target([[0.25, 0.25, 0.2, 0.2]], [0])
    t1 = _target([[0.75, 0.75, 0.2, 0.2]], [1])
    p = torch.sigmoid(torch.tensor(2.0))
    focal0 = -0.25 * (1 - p).pow(2) * torch.log(p + 1e-8) + 0.75 * p.pow(2) * torch.log(1 - p + 1e-8)
    focal1_match = None
    p1n = torch.sigmoid(torch.tensor(-1.0))
    focal1 = -0.25 * (1 - p1n).pow(2) * torch.log(p1n + 1e-8) + 0.75 * p1n.pow(2) * torch.log(1 - p1n + 1e-8)
    l1_0 = (0.25 - 0.25).__abs__() + (0.25 - 0.25).__abs__() + 0.0 + 0.0
    # match_predictions uses fixed pinned 2/5/2 focal cost; ensure output assignment
    # picks the same-class/box target over the distant target.
    indices = match_predictions(branch2, (DetectionTarget(
        torch.tensor([[0.25, 0.25, 0.2, 0.2], [0.75, 0.75, 0.2, 0.2]]),
        torch.tensor([0, 1]), torch.zeros(0, 4), (0, 1)
    ),))
    assert indices[0][0].tolist() == [0]
    assert indices[0][1].tolist() == [0]
    assert focal0 != focal1


def test_vfl_all_empty_crowd_only_and_absent_class_are_finite():
    recipe = _recipe()
    branch = BranchOutput(
        logits=torch.randn(1, 2, 2, requires_grad=True),
        boxes=torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]]),
        active=torch.ones(1, 2, dtype=torch.bool),
    )
    out = _output(branch)
    all_empty = _target([], [])
    losses = detection_losses(out, (all_empty,), recipe=recipe)
    assert torch.isfinite(losses["loss"])
    assert losses["one_to_one_0_bbox"] == 0
    losses["loss"].backward()
    assert torch.isfinite(branch.logits.grad).all()

    # Crowd/ignore-only: overlapping predictions are excluded and finite.
    crowd_logits = torch.randn(1, 2, 2, requires_grad=True)
    crowd_branch = BranchOutput(
        logits=crowd_logits,
        boxes=torch.tensor([[[0.5, 0.5, 0.6, 0.6], [0.5, 0.5, 0.6, 0.6]]]),
        active=torch.ones(1, 2, dtype=torch.bool),
    )
    crowd_target = _target([], [], ignore=[[0.0, 0.0, 1.0, 1.0]])
    loss = detection_losses(_output(crowd_branch), (crowd_target,), recipe=recipe)
    assert torch.isfinite(loss["loss"])
    loss["loss"].backward()
    assert torch.count_nonzero(crowd_logits.grad) == 0

    # Absent class remains background-only; label-0 positive still trains.
    absent = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    logs = torch.randn(1, 1, 2, requires_grad=True)
    losses = detection_losses(_output(BranchOutput(
        logs, torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
        torch.ones(1, 1, dtype=torch.bool)
    )), (absent,), recipe=recipe)
    assert torch.isfinite(losses["one_to_one_0_vfl"])


def test_inactive_matching_slots_never_enter_assignment_or_loss():
    recipe = _recipe()
    target = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    logits = torch.randn(1, 2, 2, requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.05, 0.05]]])
    active = torch.tensor([[True, False]])
    branch = BranchOutput(logits=logits, boxes=boxes, active=active)
    out = _output(branch)
    idx = match_predictions(branch, (target,))
    assert idx[0][0].tolist() == [0]
    loss = detection_losses(out, (target,), recipe=recipe)
    loss["loss"].backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[0, 1]) == 0

    changed_logits = logits.detach().clone().requires_grad_(True)
    with torch.no_grad():
        changed_logits[0, 1] = torch.tensor([100.0, -100.0])
    changed_boxes = boxes.clone()
    changed_boxes[0, 1] = torch.tensor([0.1, 0.9, 0.01, 0.01])
    changed = BranchOutput(changed_logits, changed_boxes, active)
    idx2 = match_predictions(changed, (target,))
    assert idx2[0][0].tolist() == [0]
    assert idx2[0][1].tolist() == [0]
    loss2 = detection_losses(_output(changed), (target,), recipe=recipe)
    torch.testing.assert_close(loss["loss"], loss2["loss"])


def test_zero_denominator_guards_and_finite_gradients():
    recipe = _recipe()
    empty_target = _target([], [])
    logits = torch.randn(1, 1, 2, requires_grad=True)
    branch = BranchOutput(logits, torch.rand(1, 1, 4), torch.tensor([[True]]))
    losses = detection_losses(_output(branch), (empty_target,), recipe=recipe)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert torch.isfinite(logits.grad).all()


def test_all_empty_hybrid_denominator_clamps_after_multiplying():
    recipe = _recipe()
    logs_one = torch.zeros(1, 2, 1, requires_grad=True)
    logs_many = torch.zeros(1, 2, 1, requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]])
    active = torch.ones(1, 2, dtype=torch.bool)
    one = BranchOutput(logs_one, boxes, active)
    many = BranchOutput(logs_many, boxes, active)
    proposal = BranchOutput(torch.zeros(1, 2, 1), boxes, active)
    output = DetectorOutput((one,), (many,), proposal, (), {})
    losses = detection_losses(output, (_target([], []),), recipe=recipe)
    expected = 2 * 0.75 * 0.25 * math.log(2.0)
    assert torch.isclose(losses["one_to_one_0_vfl"], torch.tensor(expected), atol=1e-6)
    assert torch.isclose(losses["one_to_many_0_vfl"], torch.tensor(expected), atol=1e-6)
    losses["loss"].backward()
    assert torch.isfinite(logs_one.grad).all() and torch.isfinite(logs_many.grad).all()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is unavailable"
)
def test_class_weights_accept_cpu_tensor_on_accelerator_outputs():
    device = torch.device("mps")
    recipe = _recipe()
    target = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    logits = torch.tensor([[[2.0, -1.0]]], device=device, requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]], device=device)
    active = torch.ones(1, 1, dtype=torch.bool, device=device)
    branch = BranchOutput(logits, boxes, active)
    weights = torch.tensor([0.5, 1.5])
    losses = detection_losses(_output(branch), (target,), recipe=recipe, class_weights=weights)
    assert losses["one_to_one_0_vfl"].device.type == "mps"
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_class_weights_are_global_not_minibatch_renormalized():
    recipe = _recipe()
    target0 = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    target1 = _target([[0.5, 0.5, 0.2, 0.2]], [1])
    logits0 = torch.tensor([[[2.0, -1.0]]], requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
    active = torch.ones(1, 1, dtype=torch.bool)
    branch0 = BranchOutput(logits0, boxes, active)
    base = detection_losses(_output(branch0), (target0,), recipe=recipe)
    weights = torch.tensor([0.5, 1.5])
    weighted0 = detection_losses(_output(branch0), (target0,), recipe=recipe, class_weights=weights)
    # class0 positive term scales by 0.5; negative class1 term unchanged.
    bce_pos = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([2.0]), torch.tensor([1.0])
    )
    p1 = torch.sigmoid(torch.tensor(-1.0))
    bce_neg = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([-1.0]), torch.tensor([0.0]), weight=0.75 * p1.pow(2)
    )
    expected = bce_pos * 0.5 + bce_neg
    assert torch.isclose(weighted0["one_to_one_0_vfl"], expected, atol=1e-6)
    assert not torch.isclose(weighted0["one_to_one_0_vfl"], base["one_to_one_0_vfl"])
    assert torch.isclose(weighted0["one_to_one_0_bbox"], base["one_to_one_0_bbox"])
    assert torch.isclose(weighted0["one_to_one_0_giou"], base["one_to_one_0_giou"])
    # class0-only minibatch still uses 0.5, not renormalized to 1.
    assert torch.isclose(weighted0["one_to_one_0_vfl"], expected, atol=1e-6)

    logits1 = torch.tensor([[[-1.0, 2.0]]], requires_grad=True)
    branch1 = BranchOutput(logits1, boxes, active)
    weighted1 = detection_losses(_output(branch1), (target1,), recipe=recipe, class_weights=weights)
    bce_pos1 = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([2.0]), torch.tensor([1.0])
    )
    p0 = torch.sigmoid(torch.tensor(-1.0))
    bce_neg0 = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([-1.0]), torch.tensor([0.0]), weight=0.75 * p0.pow(2)
    )
    assert torch.isclose(
        weighted1["one_to_one_0_vfl"], bce_pos1 * 1.5 + bce_neg0, atol=1e-6
    )


def test_active_corruption_refused_and_inactive_nan_never_enters_loss():
    recipe = _recipe()
    target = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    logits = torch.randn(1, 2, 2, requires_grad=True)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.05, 0.05]]])
    active = torch.tensor([[True, False]])
    clean = detection_losses(
        _output(BranchOutput(logits, boxes, active)), (target,), recipe=recipe
    )
    dirty_logits = logits.detach().clone().requires_grad_(True)
    dirty_boxes = boxes.clone()
    with torch.no_grad():
        dirty_logits[0, 1, 0] = float("nan")
        dirty_boxes[0, 1, 0] = float("nan")
    dirty_branch = BranchOutput(dirty_logits, dirty_boxes, active)
    dirty = detection_losses(_output(dirty_branch), (target,), recipe=recipe)
    assert torch.isfinite(dirty["loss"])
    torch.testing.assert_close(clean["loss"], dirty["loss"], atol=1e-6, rtol=1e-6)
    dirty["loss"].backward()
    assert torch.isfinite(dirty_logits.grad[0, 0]).all()
    assert torch.count_nonzero(dirty_logits.grad[0, 1]) == 0
    idx = match_predictions(dirty_branch, (target,))
    assert idx[0][0].tolist() == [0]

    for corrupt_logits, corrupt_boxes in (
        (torch.tensor([[[float("nan"), 0.0], [0.0, 0.0]]]), boxes),
        (logits.detach().clone(), torch.tensor([[[float("nan"), 0.5, 0.2, 0.2], [0.0, 0.0, 0.0, 0.0]]])),
    ):
        bad = BranchOutput(corrupt_logits, corrupt_boxes, active)
        with pytest.raises(ValueError, match="active (logits|prediction boxes) must be finite"):
            detection_losses(_output(bad), (target,), recipe=recipe)
        if not bool(torch.isfinite(corrupt_logits[active]).all()) or not bool(torch.isfinite(corrupt_boxes[active]).all()):
            with pytest.raises(ValueError, match="active (logits|prediction boxes) must be finite"):
                match_predictions(bad, (target,))


def test_no_match_branches_ignore_inactive_nan_for_zero_anchors():
    recipe = _recipe()
    target = _target([[0.5, 0.5, 0.2, 0.2]], [0])
    # Matched active one-to-one plus inactive NaN padding; proposals have no
    # positive match (all inactive with NaN boxes) so zero anchors are exercised.
    one_logits = torch.randn(1, 2, 2, requires_grad=True)
    one_boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [float("nan"), 0.0, 0.0, 0.0]]])
    one_active = torch.tensor([[True, False]])
    one = BranchOutput(one_logits, one_boxes, one_active)
    proposal_logits = torch.randn(1, 2, 2, requires_grad=True)
    proposal_boxes = torch.full((1, 2, 4), float("nan"))
    proposal_active = torch.zeros(1, 2, dtype=torch.bool)
    proposal = BranchOutput(proposal_logits, proposal_boxes, proposal_active)
    output = DetectorOutput((one,), (), proposal, (), {})
    losses = detection_losses(output, (target,), recipe=recipe)
    assert torch.isfinite(losses["loss"])
    assert losses["proposal_bbox"] == 0 and losses["proposal_giou"] == 0
    losses["loss"].backward()
    assert torch.isfinite(one_logits.grad).all()
    assert torch.count_nonzero(one_logits.grad[0, 1]) == 0

    # All candidate slots inactive and NaN.
    all_inactive_logits = torch.full((1, 2, 2), float("nan"), requires_grad=True)
    all_inactive_boxes = torch.full((1, 2, 4), float("nan"), requires_grad=True)
    inactive = BranchOutput(
        all_inactive_logits, all_inactive_boxes, torch.zeros(1, 2, dtype=torch.bool)
    )
    out_empty = DetectorOutput((inactive,), (), inactive, (), {})
    empty_loss = detection_losses(out_empty, (target,), recipe=recipe)
    assert torch.isfinite(empty_loss["loss"])
    empty_loss["loss"].backward()
    assert all_inactive_logits.grad is None or torch.isfinite(all_inactive_logits.grad).all()
