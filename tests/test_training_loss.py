import math

import torch
import torch.nn.functional as F
import pytest

from otuformer.training.loss import (
    ArcFaceLoss,
    GlobalDistillationLoss,
    LOSS_REGISTRY,
    LocalToGlobalLoss,
    SupConLoss,
    SubCenterArcFaceLoss,
    dino_distillation_loss,
    ibot_patch_loss,
    ibot_selected_patch_loss,
    koleo_loss,
    masked_patch_cosine_loss,
    selected_patch_cosine_loss,
    sinkhorn_knopp_targets,
)


def test_global_distillation_loss_shape():
    student = torch.randn(4, 128)
    teacher = torch.randn(4, 128)
    center = torch.zeros(128)
    loss_fn = GlobalDistillationLoss(out_dim=128)
    loss = loss_fn(student, teacher, center, teacher_temp=0.07, student_temp=0.1)
    assert loss.ndim == 0


def test_local_to_global_loss_shape():
    local_student = [torch.randn(4, 128), torch.randn(4, 128)]
    teacher = torch.randn(4, 128)
    center = torch.zeros(128)
    loss_fn = LocalToGlobalLoss()
    loss = loss_fn(local_student, teacher, center, teacher_temp=0.07, student_temp=0.1)
    assert loss.ndim == 0


def _reference_cosine(student, teacher, mask):
    s = F.normalize(student[mask], dim=-1)
    t = F.normalize(teacher[mask].detach(), dim=-1)
    return (2 - 2 * (s * t).sum(-1)).mean()


def test_masked_patch_cosine_loss_matches_reference():
    torch.manual_seed(0)
    student = torch.randn(3, 7, 5)
    teacher = torch.randn(3, 7, 5)
    mask = torch.zeros(3, 7, dtype=torch.bool)
    mask[:, :3] = True

    loss = masked_patch_cosine_loss(student, teacher, mask)

    assert loss.ndim == 0
    assert torch.allclose(loss, _reference_cosine(student, teacher, mask))


def test_masked_patch_cosine_loss_ignores_unselected_positions():
    student = torch.randn(2, 6, 4)
    teacher = torch.randn(2, 6, 4)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[0, 1] = True
    mask[1, 4] = True

    perturbed_student = student.clone()
    perturbed_teacher = teacher.clone()
    perturbed_student[~mask] = 100.0
    perturbed_teacher[~mask] = -100.0

    base = masked_patch_cosine_loss(student, teacher, mask)
    assert torch.allclose(base, _reference_cosine(student, teacher, mask))
    assert torch.allclose(
        base, masked_patch_cosine_loss(perturbed_student, perturbed_teacher, mask)
    )


def test_masked_patch_cosine_loss_is_teacher_detached():
    student = torch.randn(2, 4, 3, requires_grad=True)
    teacher = torch.randn(2, 4, 3, requires_grad=True)
    mask = torch.ones(2, 4, dtype=torch.bool)

    masked_patch_cosine_loss(student, teacher, mask).backward()

    assert student.grad is not None
    assert teacher.grad is None


@pytest.mark.parametrize(
    "mask",
    [
        torch.zeros(2, 4, dtype=torch.bool),
        torch.zeros(2, 5, dtype=torch.bool),
        torch.zeros(2, 4, dtype=torch.float32),
    ],
)
def test_masked_patch_cosine_loss_rejects_invalid_masks(mask):
    with pytest.raises(ValueError, match="mask"):
        masked_patch_cosine_loss(torch.randn(2, 4, 3), torch.randn(2, 4, 3), mask)


def _reference_ibot(student_logits, teacher_logits, mask, center, s_temp, t_temp):
    teacher_probs = F.softmax(
        (teacher_logits[mask].detach() - center) / t_temp, dim=-1
    )
    student_log_probs = F.log_softmax(student_logits[mask] / s_temp, dim=-1)
    return -(teacher_probs * student_log_probs).sum(-1).mean(), teacher_probs


def test_ibot_patch_loss_matches_reference_without_log_k_scaling():
    torch.manual_seed(0)
    k = 5
    student_logits = torch.randn(2, 6, k)
    teacher_logits = torch.randn(2, 6, k)
    center = torch.randn(1, k)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[:, 2:5] = True

    loss, probs = ibot_patch_loss(
        student_logits, teacher_logits, mask, center, 0.1, 0.04
    )
    expected, expected_probs = _reference_ibot(
        student_logits, teacher_logits, mask, center, 0.1, 0.04
    )

    assert loss.ndim == 0
    assert torch.allclose(loss, expected)
    assert torch.allclose(probs, expected_probs)
    assert not probs.requires_grad
    assert probs.shape == (int(mask.sum()), k)


def test_ibot_patch_loss_uses_only_masked_positions():
    torch.manual_seed(1)
    student_logits = torch.randn(2, 5, 4)
    teacher_logits = torch.randn(2, 5, 4)
    center = torch.zeros(1, 4)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 3] = True

    perturbed = teacher_logits.clone()
    perturbed[~mask] = 50.0

    base, _ = ibot_patch_loss(student_logits, teacher_logits, mask, center, 0.1, 0.04)
    other, _ = ibot_patch_loss(student_logits, perturbed, mask, center, 0.1, 0.04)

    assert torch.allclose(base, other)


def test_ibot_patch_loss_rejects_invalid_masks():
    with pytest.raises(ValueError, match="mask"):
        ibot_patch_loss(
            torch.randn(2, 4, 3),
            torch.randn(2, 4, 3),
            torch.zeros(2, 4, dtype=torch.bool),
            torch.zeros(1, 3),
            0.1,
            0.04,
        )


def test_arcface_loss_forward():
    loss_fn = ArcFaceLoss(embed_dim=64, num_classes=5)
    x = torch.randn(8, 64)
    labels = torch.randint(0, 5, (8,))
    loss = loss_fn(x, labels)
    assert loss.ndim == 0
    assert loss.item() > 0


def test_loss_registry_contains_arcface():
    assert "arcface" in LOSS_REGISTRY


def test_loss_registry_has_exactly_the_four_v080_modes():
    assert set(LOSS_REGISTRY) == {
        "arcface",
        "supcon",
        "subcenter-arcface",
        "subcenter-arcface-compact",
    }


# --- Sub-center ArcFace -----------------------------------------------------


def test_subcenter_loss_k1_matches_arcface_loss_and_gradients():
    torch.manual_seed(0)
    labels = torch.tensor([0, 2, 1, 1])
    arc = ArcFaceLoss(embed_dim=8, num_classes=3, s=16.0, m=0.25)
    sub = SubCenterArcFaceLoss(embed_dim=8, num_classes=3, k=1, s=16.0, m=0.25)
    with torch.no_grad():
        sub.head.weight.copy_(arc.head.weight.unsqueeze(1))

    x_arc = torch.randn(4, 8, requires_grad=True)
    x_sub = x_arc.detach().clone().requires_grad_(True)
    arc_loss = arc(x_arc, labels)
    sub_loss = sub(x_sub, labels)

    assert torch.allclose(arc_loss, sub_loss, atol=1e-6)
    arc_loss.backward()
    sub_loss.backward()
    assert torch.allclose(x_arc.grad, x_sub.grad, atol=1e-6)
    assert torch.allclose(
        arc.head.weight.grad, sub.head.weight.grad.squeeze(1), atol=1e-6
    )


def _set_centers(loss_fn, centers):
    with torch.no_grad():
        loss_fn.head.weight.copy_(F.normalize(centers, dim=-1))


def _two_centers(second_cosine):
    """One class, two centers whose cosine similarity is ``second_cosine``."""
    centers = torch.zeros(1, 2, 4)
    centers[0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    centers[0, 1] = torch.tensor(
        [second_cosine, math.sqrt(1.0 - second_cosine**2), 0.0, 0.0]
    )
    return centers


def test_compact_zero_weight_is_plain_subcenter_ce():
    torch.manual_seed(0)
    x = torch.randn(2, 4)
    labels = torch.tensor([0, 0])
    loss_fn = SubCenterArcFaceLoss(
        embed_dim=4, num_classes=1, k=2, compact_weight=0.0, cap=0.5
    )
    _set_centers(loss_fn, _two_centers(0.7))

    expected = F.cross_entropy(loss_fn.head(x, labels), labels)
    assert torch.allclose(loss_fn(x, labels), expected, atol=1e-6)


def test_compact_hinge_is_inactive_below_cap():
    torch.manual_seed(0)
    x = torch.randn(2, 4)
    labels = torch.tensor([0, 0])
    plain = SubCenterArcFaceLoss(
        embed_dim=4, num_classes=1, k=2, compact_weight=0.0, cap=0.5
    )
    _set_centers(plain, _two_centers(0.7))  # cosine distance 0.3 < cap
    penalized = SubCenterArcFaceLoss(
        embed_dim=4, num_classes=1, k=2, compact_weight=0.3, cap=0.5
    )
    _set_centers(penalized, _two_centers(0.7))

    assert torch.allclose(penalized(x, labels), plain(x, labels), atol=1e-6)


def test_compact_hinge_adds_weight_times_excess_distance():
    torch.manual_seed(0)
    x = torch.randn(2, 4, requires_grad=True)
    labels = torch.tensor([0, 0])
    plain = SubCenterArcFaceLoss(
        embed_dim=4, num_classes=1, k=2, compact_weight=0.0, cap=0.5
    )
    _set_centers(plain, _two_centers(0.2))  # cosine distance 0.8 > cap
    penalized = SubCenterArcFaceLoss(
        embed_dim=4, num_classes=1, k=2, compact_weight=0.3, cap=0.5
    )
    _set_centers(penalized, _two_centers(0.2))

    penalty = penalized(x, labels) - plain(x, labels)
    assert torch.allclose(penalty, torch.tensor(0.3 * (0.8 - 0.5)), atol=1e-5)

    penalized(x, labels).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(penalized.head.weight.grad).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},
        {"k": -1},
        {"compact_weight": -0.1},
        {"compact_weight": float("nan")},
        {"compact_weight": float("inf")},
        {"cap": 0.0},
        {"cap": 2.5},
        {"cap": float("nan")},
    ],
)
def test_subcenter_loss_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SubCenterArcFaceLoss(embed_dim=4, num_classes=2, **kwargs)


def test_subcenter_loss_accepts_cap_two_as_noop_boundary():
    loss_fn = SubCenterArcFaceLoss(
        embed_dim=4, num_classes=2, k=2, compact_weight=0.5, cap=2.0
    )
    x = torch.randn(2, 4)
    labels = torch.tensor([0, 1])
    loss = loss_fn(x, labels)
    assert torch.isfinite(loss)


# --- Supervised contrastive -------------------------------------------------


def _reference_supcon(z, labels, temperature):
    zn = F.normalize(z, dim=-1)
    logits = zn @ zn.T / temperature
    n = z.shape[0]
    self_mask = ~torch.eye(n, dtype=torch.bool)
    pos_mask = labels[:, None].eq(labels[None, :]) & self_mask
    logsumexp = torch.logsumexp(
        logits.masked_fill(~self_mask, float("-inf")), dim=1
    )
    pos_counts = pos_mask.sum(dim=1)
    pos_mean = (logits * pos_mask).sum(dim=1) / pos_counts.clamp(min=1)
    valid = pos_counts > 0
    return (logsumexp[valid] - pos_mean[valid]).mean()


def test_supcon_loss_matches_reference_forward_and_backward():
    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 1, 1])
    z_loss = torch.randn(4, 6, requires_grad=True)
    z_ref = z_loss.detach().clone().requires_grad_(True)
    loss_fn = SupConLoss(temperature=0.07)

    loss = loss_fn(z_loss, labels)
    expected = _reference_supcon(z_ref, labels, 0.07)

    assert loss is not None
    assert torch.allclose(loss, expected, atol=1e-6)
    assert loss_fn.last_valid_anchors == 4
    loss.backward()
    expected.backward()
    assert torch.allclose(z_loss.grad, z_ref.grad, atol=1e-6)


def test_supcon_skips_batches_without_positives_or_negatives():
    loss_fn = SupConLoss(temperature=0.1)

    assert loss_fn(torch.randn(3, 4), torch.tensor([0, 1, 2])) is None
    assert loss_fn.last_valid_anchors == 0

    assert loss_fn(torch.randn(3, 4), torch.tensor([0, 0, 0])) is None
    assert loss_fn.last_valid_anchors == 0

    loss = loss_fn(torch.randn(3, 4), torch.tensor([0, 0, 1]))
    assert loss is not None
    assert loss_fn.last_valid_anchors == 2


@pytest.mark.parametrize("temperature", [0.0, -0.1, float("nan"), float("inf")])
def test_supcon_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        SupConLoss(temperature=temperature)


def test_arcface_unreduced_mean_matches_forward():
    loss = ArcFaceLoss(embed_dim=8, num_classes=3)
    embeddings = torch.randn(5, 8)
    labels = torch.tensor([0, 1, 2, 0, 1])

    assert torch.allclose(loss.unreduced(embeddings, labels).mean(), loss(embeddings, labels))


def test_compact_penalty_equivalence_preserves_pair_normalization():
    loss = SubCenterArcFaceLoss(
        embed_dim=8, num_classes=4, k=3, compact_weight=0.1, cap=0.5
    )
    embeddings = torch.randn(6, 8)
    labels = torch.tensor([0, 1, 2, 3, 0, 1])

    expected = loss.unreduced(embeddings, labels).mean() + loss.compact_penalty()

    assert torch.allclose(loss(embeddings, labels), expected)


def test_plain_subcenter_compact_penalty_is_zero():
    loss = SubCenterArcFaceLoss(embed_dim=8, num_classes=3, k=2, compact_weight=0.0)

    assert loss.compact_penalty().item() == 0.0


def test_effective_number_weights_reference_example_and_r_bar():
    from otuformer.training.finetune_support import (
    _cb_drw_class_weights,
    _cb_drw_r_bar,
    _effective_number_class_weights,
)

    counts = torch.tensor([10.0, 128.0])
    target = _effective_number_class_weights(counts)

    assert target[0].item() == pytest.approx(3.0, abs=1e-6)
    assert target[1].item() == pytest.approx(0.677499, abs=1e-4)

    final = _cb_drw_class_weights(target, completed_steps=1000, total_steps=1000)
    r_bar = _cb_drw_r_bar(final, counts)

    assert r_bar == pytest.approx(0.845792, abs=1e-5)
    assert final[0].item() / r_bar == pytest.approx(3.546971, abs=1e-4)


def test_drw_lambda_boundaries_and_zero_ramp():
    from otuformer.training.finetune_support import _drw_lambda

    assert _drw_lambda(0, 1) == 1.0  # T=1 applies the target from the first step
    assert _drw_lambda(50, 100) == 0.0
    assert _drw_lambda(55, 100) == 0.5
    assert _drw_lambda(60, 100) == 1.0
    assert _drw_lambda(3, 9) == 0.0  # start=4, ramp=0 -> step switch
    assert _drw_lambda(4, 9) == 1.0


def test_weighted_ce_all_ones_is_ordinary_mean_and_uses_batch_size():
    from otuformer.training.finetune_support import _weighted_ce

    per_row = torch.tensor([1.0, 2.0, 3.0])
    labels = torch.tensor([0, 1, 2])
    assert _weighted_ce(per_row, labels, torch.ones(3), 1.0).item() == pytest.approx(2.0)

    partial = torch.tensor([1.0, 3.0])
    partial_labels = torch.tensor([0, 1])
    weights = torch.tensor([2.0, 4.0])
    # (2*1 + 4*3) / (2 rows * r_bar 1) = 7
    assert _weighted_ce(partial, partial_labels, weights, 1.0).item() == pytest.approx(7.0)


def test_prefilled_loss_params_need_the_explicit_marker():
    """A pre-filled arg is only honoured when marked explicit (pseudo mode)."""
    import argparse

    from otuformer.training.finetune_support import _resolve_finetune_loss_config

    args = argparse.Namespace(
        loss="subcenter-arcface",
        subcenters=3,
        compact_weight=None,
        supcon_temperature=None,
    )

    # Documented direct-caller semantics: a pre-filled value is not a choice.
    defaulted = _resolve_finetune_loss_config(args, None, explicit_options=frozenset())
    assert defaulted["subcenters"] == 2

    # Pseudo-mode inheritance marks the applicable inherited keys explicit.
    inherited = _resolve_finetune_loss_config(
        args, None, explicit_options=frozenset({"subcenters"})
    )
    assert inherited["loss"] == "subcenter-arcface"
    assert inherited["subcenters"] == 3


def test_effective_number_class_weights_stay_on_cpu_float64():
    """MPS has no float64, so the class-weight vector must stay on the CPU."""
    from otuformer.training.finetune_support import _effective_number_class_weights

    weights = _effective_number_class_weights(torch.tensor([10.0, 128.0]))

    assert weights.device.type == "cpu"
    assert weights.dtype == torch.float64


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)
def test_cb_drw_r_bar_moves_counts_to_the_weights_device():
    from otuformer.training.finetune_support import (
    _cb_drw_r_bar,
    _effective_number_class_weights,
)

    weights = _effective_number_class_weights(
        torch.tensor([10.0, 128.0], device="mps")
    )
    assert weights.device.type == "cpu"

    # The only accelerator hop is the per-step float32 cast; r_bar must move
    # its counts tensor to the same device instead of mixing MPS and CPU.
    mps_weights = weights.to("mps", dtype=torch.float32)
    r_bar = _cb_drw_r_bar(mps_weights, torch.tensor([10.0, 128.0]))

    assert r_bar == pytest.approx(0.845792, abs=1e-4)


# ---------------------------------------------------------------------------
# DINO CLS objective mathematics (CLS distillation, Task 2)
# ---------------------------------------------------------------------------


def _reference_sinkhorn(logits, teacher_temp, iterations=3):
    q = torch.exp(logits / teacher_temp).t()
    q = q / q.sum()
    prototypes, samples = q.shape
    for _ in range(iterations):
        q = q / q.sum(dim=1, keepdim=True)
        q = q / prototypes
        q = q / q.sum(dim=0, keepdim=True)
        q = q / samples
    return (q * samples).t()


def test_dino_ce_uses_cached_detached_targets():
    torch.manual_seed(0)
    student_logits = torch.randn(6, 11, requires_grad=True)
    teacher_logits = torch.randn(6, 11, requires_grad=True)
    teacher_probs = torch.softmax(teacher_logits, dim=-1)

    actual = dino_distillation_loss(student_logits, teacher_probs, 0.1)
    expected = -(
        teacher_probs.detach() * F.log_softmax(student_logits.float() / 0.1, -1)
    ).sum(-1).mean()
    torch.testing.assert_close(actual, expected)

    actual.backward()
    assert teacher_logits.grad is None
    with pytest.warns(
        UserWarning, match=r"The \.grad attribute of a Tensor that is not a leaf Tensor"
    ):
        assert teacher_probs.grad is None
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert student_logits.grad.abs().sum() > 0


def test_dino_singleton_ce_has_student_gradient():
    torch.manual_seed(1)
    student_logits = torch.randn(1, 5, requires_grad=True)
    teacher_probs = torch.softmax(torch.randn(1, 5), dim=-1)

    loss = dino_distillation_loss(student_logits, teacher_probs, 0.1)
    assert loss.ndim == 0
    loss.backward()

    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    # A one-sample batch must still learn: the loss is not a constant.
    assert student_logits.grad.abs().sum() > 0


def test_sk_matches_three_iteration_reference():
    torch.manual_seed(2)
    logits = torch.randn(8, 7)
    actual = sinkhorn_knopp_targets(logits, teacher_temp=0.07)

    reference = _reference_sinkhorn(logits, 0.07)
    assert actual.shape == (8, 7)
    assert actual.dtype == torch.float32
    assert actual.requires_grad is False
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual.sum(-1), torch.ones(8))

    # Prototype marginals are approximately, not exactly, balanced, and the
    # balance reachable in three iterations depends on the logit scale versus
    # the temperature: a moderate temperature converges tightly, a sharply
    # peaked one does not yet.
    balanced = sinkhorn_knopp_targets(logits, teacher_temp=1.0)
    marginal = balanced.sum(0)
    assert (marginal - marginal.mean()).abs().max() < 0.05 * marginal.mean()
    raw = torch.softmax(logits / 1.0, dim=-1).sum(0)
    assert (marginal - marginal.mean()).abs().max() < (
        raw - raw.mean()
    ).abs().max()

    # Inputs are not modified and no gradient is created.
    assert actual.grad_fn is None


def test_sk_extreme_and_identical_inputs_are_finite():
    extreme = torch.tensor(
        [[1e4, -1e4, 0.0], [-1e4, 1e4, 0.0], [0.0, 0.0, 5e3], [5e3, 0.0, -5e3]]
    )
    targets = sinkhorn_knopp_targets(extreme, teacher_temp=0.04)
    assert targets.shape == (4, 3)
    assert torch.isfinite(targets).all()
    torch.testing.assert_close(targets.sum(-1), torch.ones(4))

    identical = torch.zeros(6, 4)
    uniform = sinkhorn_knopp_targets(identical, teacher_temp=0.07)
    assert torch.isfinite(uniform).all()
    torch.testing.assert_close(uniform.sum(-1), torch.ones(6))
    # Identical inputs give uniform assignments; that is not evidence of a
    # learned partition, only of a degenerate batch.
    torch.testing.assert_close(uniform, torch.full((6, 4), 0.25))


def test_sk_large_k_small_batch():
    torch.manual_seed(3)
    logits = torch.randn(4, 257)
    targets = sinkhorn_knopp_targets(logits, teacher_temp=0.07)

    assert targets.shape == (4, 257)
    assert targets.dtype == torch.float32
    assert torch.isfinite(targets).all()
    torch.testing.assert_close(targets.sum(-1), torch.ones(4))


def _available_accelerators():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if getattr(torch.backends, "mps", None) is not None and (
        torch.backends.mps.is_available()
    ):
        devices.append("mps")
    return devices


@pytest.mark.parametrize("device", _available_accelerators())
def test_sk_available_accelerators_preserve_float32_targets(device):
    torch.manual_seed(4)
    logits = torch.randn(6, 9, dtype=torch.float32, device=device)
    targets = sinkhorn_knopp_targets(logits, teacher_temp=0.07)

    assert targets.device.type == torch.device(device).type
    assert targets.dtype == torch.float32
    assert targets.requires_grad is False
    assert torch.isfinite(targets).all()
    torch.testing.assert_close(
        targets.sum(-1),
        torch.ones(6, device=targets.device),
        rtol=1e-4,
        atol=1e-5,
    )


def _koleo_reference(features, eps=1e-8):
    normalized = F.normalize(features, dim=-1, eps=eps)
    dots = normalized @ normalized.T
    dots.fill_diagonal_(float("-inf"))
    nearest = dots.argmax(dim=-1)
    distances = torch.nn.PairwiseDistance(2, eps=eps)(
        normalized, normalized[nearest]
    )
    return -torch.log(distances + eps).mean()


def test_koleo_selected_pairs_match_reference():
    torch.manual_seed(5)
    features = torch.randn(5, 6, requires_grad=True)

    actual = koleo_loss(features)
    expected = _koleo_reference(features)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    actual.backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    # Both endpoints of every selected pair receive gradient.
    normalized = F.normalize(features.detach(), dim=-1)
    dots = normalized @ normalized.T
    dots.fill_diagonal_(float("-inf"))
    touched = set(dots.argmax(dim=-1).tolist())
    for index in range(features.shape[0]):
        assert features.grad[index].abs().sum() > 0
    assert len(touched) >= 2

    # Self exclusion is exact: a duplicated row still pairs with another index.
    duplicated = torch.cat([features.detach()[:1], features.detach()[:1]])
    assert torch.isfinite(koleo_loss(duplicated))

    # Orthogonal features are far apart, so the signed loss is negative.
    orthogonal = torch.eye(4)
    assert koleo_loss(orthogonal) < 0


def test_koleo_coincident_vectors_match_eps_reference():
    width = 16
    base = torch.randn(1, width)
    coincident = base.repeat(3, 1).requires_grad_(True)

    loss = koleo_loss(coincident)
    expected = -torch.log(torch.tensor(1e-8 * width**0.5 + 1e-8))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    assert loss.item() > 0

    loss.backward()
    assert coincident.grad is not None
    assert torch.isfinite(coincident.grad).all()

    # Two crops are summed by the caller, so the crop-level losses add up.
    assert koleo_loss(coincident.detach()) + koleo_loss(
        coincident.detach()
    ) == pytest.approx(2 * loss.item(), rel=1e-6)


def test_koleo_singleton_batch_returns_differentiable_zero():
    features = torch.randn(1, 8, requires_grad=True)
    loss = koleo_loss(features)
    assert loss.item() == 0.0
    loss.backward()
    assert features.grad is not None


def _irregular_patch_mask(rows=3, patches=7, device=None):
    mask = torch.zeros(rows, patches, dtype=torch.bool, device=device)
    mask[0, 0] = True
    mask[0, 5] = True
    mask[1, 3] = True
    if rows > 2:
        mask[2, 6] = True
    return mask


def test_selected_patch_losses_match_the_masked_reference():
    torch.manual_seed(3)
    mask = _irregular_patch_mask()
    student = torch.randn(3, 7, 4)
    teacher = torch.randn(3, 7, 4)

    torch.testing.assert_close(
        selected_patch_cosine_loss(student[mask], teacher[mask]),
        masked_patch_cosine_loss(student, teacher, mask),
    )

    k = 5
    student_logits = torch.randn(3, 7, k)
    teacher_logits = torch.randn(3, 7, k)
    center = torch.randn(1, k)
    loss, probs = ibot_selected_patch_loss(
        student_logits[mask], teacher_logits[mask], center, 0.1, 0.04
    )
    reference_loss, reference_probs = ibot_patch_loss(
        student_logits, teacher_logits, mask, center, 0.1, 0.04
    )

    torch.testing.assert_close(loss, reference_loss)
    torch.testing.assert_close(probs, reference_probs)
    assert not probs.requires_grad
    assert probs.shape == (int(mask.sum()), k)


def test_patch_head_is_pointwise_so_row_selection_commutes():
    from otuformer.training.model import _build_patch_head

    torch.manual_seed(4)
    head = _build_patch_head(8, 5)
    tokens = torch.randn(2, 7, 8)
    mask = _irregular_patch_mask(rows=2)

    torch.testing.assert_close(head(tokens)[mask], head(tokens[mask]))


@pytest.mark.parametrize(
    "completed,total,expected",
    [
        (0, 1000, 0.0),
        (499, 1000, 0.0),
        (500, 1000, 0.0),
        (550, 1000, 0.5),
        (599, 1000, 0.99),
        (600, 1000, 1.0),
        (1000, 1000, 1.0),
    ],
)
def test_cb_drw_lambda_ramp_points(completed, total, expected):
    """The ramp is evaluated at the pre-update index the update will use."""
    from otuformer.training.class_weights import drw_lambda

    assert drw_lambda(completed, total) == pytest.approx(expected, abs=1e-6)


def test_cb_drw_shared_helper_matches_the_finetune_exports():
    """One implementation: the finetune names must be the same objects."""
    from otuformer.training import class_weights, finetune_support

    for name in (
        "_cb_drw_class_weights",
        "_cb_drw_r_bar",
        "_effective_number_class_weights",
        "_drw_lambda",
        "_weighted_ce",
    ):
        assert getattr(finetune_support, name) is getattr(class_weights, name), name
    for name in (
        "CB_DRW_BETA",
        "CB_DRW_MAX_CLASS_WEIGHT",
        "CB_DRW_START_FRACTION",
        "CB_DRW_RAMP_FRACTION",
    ):
        assert getattr(finetune_support, name) == getattr(class_weights, name), name


def test_cb_drw_cap_bounds_the_target_not_the_effective_weight():
    """The cap applies before the denominator, so an effective weight may exceed it."""
    from otuformer.training.class_weights import (
        CB_DRW_MAX_CLASS_WEIGHT,
        cb_drw_class_weights,
        cb_drw_r_bar,
        effective_number_class_weights,
    )

    counts = torch.tensor([1.0, 400.0])
    target = effective_number_class_weights(counts)
    assert float(target.max()) <= CB_DRW_MAX_CLASS_WEIGHT + 1e-9

    final = cb_drw_class_weights(target, completed_steps=1000, total_steps=1000)
    r_bar = cb_drw_r_bar(final, counts)
    assert float(final[0] / r_bar) > CB_DRW_MAX_CLASS_WEIGHT


def test_compact_terms_are_displayed_only_when_weighted():
    """Terminal loss split exists only for the compact loss mode."""
    from otuformer.training.finetune_support import (
        _compact_penalty_value,
        _compact_postfix,
        _has_compact_penalty,
    )

    embeddings = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    labels = torch.tensor([0, 1, 0, 1])

    plain = SubCenterArcFaceLoss(embed_dim=8, num_classes=2, k=2, compact_weight=0.0)
    compact = SubCenterArcFaceLoss(embed_dim=8, num_classes=2, k=2, compact_weight=0.1)
    arcface = ArcFaceLoss(embed_dim=8, num_classes=2)

    assert _has_compact_penalty(compact) is True
    assert _has_compact_penalty(plain) is False
    assert _has_compact_penalty(arcface) is False

    value = _compact_penalty_value(compact)
    assert value >= 0.0
    assert _compact_penalty_value(plain) == 0.0
    assert _compact_penalty_value(arcface) == 0.0
    # The displayed split must add back up to the reported total.
    total = float(compact(embeddings, labels).item())
    main = float(compact.unreduced(embeddings, labels).mean().item())
    assert total == pytest.approx(main + value, rel=1e-6)

    assert _compact_postfix(0.0123, True) == {"compact": "0.0123"}
    assert _compact_postfix(0.0, False) == {}


def test_loss_report_lines_show_the_split_only_when_it_exists():
    from otuformer.training.finetune_support import _loss_report_lines

    total_only = _loss_report_lines(
        epoch=2, total_epochs=5, mean_loss=0.4, mean_compact=0.0, has_compact=False
    )
    assert total_only == ["[Finetune] Epoch 2/5 - Avg Loss: 0.4000"]

    split = _loss_report_lines(
        epoch=2, total_epochs=5, mean_loss=0.4, mean_compact=0.1, has_compact=True
    )
    assert split == [
        "[Finetune] Epoch 2/5 - Avg Loss: 0.4000",
        "[Finetune] Epoch 2 loss split: main=0.3000 compact=0.1000",
    ]
