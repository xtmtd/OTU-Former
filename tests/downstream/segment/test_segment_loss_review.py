"""Loss review: foreground inner bands, eligibility and composed CE weights."""

import pytest
import torch
import torch.nn.functional as F

from otuformer.downstream.segment.head import boundary_pixels, semantic_loss


@pytest.mark.parametrize("width", [8, 2])
def test_inner_band_width_thin_leg_and_unobserved_edges(width):
    labels = torch.zeros((25, 33), dtype=torch.long)
    labels[2:23, 2:23] = 1
    labels[11:14, 23:31] = 1  # thin leg, narrower than one patch
    eligible = torch.ones_like(labels, dtype=torch.bool)
    eligible[6:9, 8:11] = False  # void inside foreground
    eligible[:, 31:] = False  # padding
    band = boundary_pixels(labels, eligible, width=width).reshape_as(labels)
    # Independent per-pixel erosion: unknown neighbours never create a boundary.
    remaining = (labels > 0) & eligible
    expected = torch.zeros_like(remaining)
    for _ in range(width):
        removed = torch.zeros_like(remaining)
        for y in range(labels.shape[0]):
            for x in range(labels.shape[1]):
                if not remaining[y, x]:
                    continue
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < labels.shape[0] and 0 <= nx < labels.shape[1]
                            and eligible[ny, nx]
                            and (labels[ny, nx] != labels[y, x] or expected[ny, nx])):
                        removed[y, x] = True
        remaining &= ~removed
        expected |= removed
    assert torch.equal(band, expected)
    assert not band[labels == 0].any()
    assert not band[~eligible].any()
    assert band[12, 27]  # the thin leg remains supervised
    assert band[12, 2:2 + width].all()
    assert not band[12, 2 + width]


def test_inner_band_keeps_both_foreground_classes_at_their_shared_edge():
    labels = torch.ones((3, 12), dtype=torch.long)
    labels[:, 6:] = 2
    valid = torch.ones_like(labels, dtype=torch.bool)
    band = boundary_pixels(labels, valid, width=2).reshape_as(labels)
    expected = torch.zeros_like(valid)
    expected[:, 4:8] = True
    assert torch.equal(band, expected)


def test_void_padding_and_canvas_alone_never_form_a_boundary():
    labels = torch.ones((9, 9), dtype=torch.long)
    eligible = torch.ones_like(labels, dtype=torch.bool)
    eligible[3:5, 3:5] = False
    labels[:, 8] = 0
    eligible[:, 8] = False
    assert not boundary_pixels(labels, eligible, width=8).any()


@pytest.mark.parametrize("boundary_weight", [0.0, 3.0])
def test_ce_normalizes_by_composed_class_and_boundary_weights(boundary_weight):
    logits = torch.tensor([[1., -2., .5, 0.], [-1., 2., -.5, 1.]], requires_grad=True)
    labels = torch.tensor([0, 1, 1, 0])
    eligible = torch.tensor([True, True, True, False])
    band = torch.tensor([False, True, False, True])
    classes = torch.tensor([.25, 2.])
    _, parts = semantic_loss(logits, labels, eligible, ce_weights=classes,
                             boundary=band, boundary_weight=boundary_weight)
    combined = classes[labels[:3]] * (1 + boundary_weight * band[:3])
    expected = (F.cross_entropy(logits[:, :3].T, labels[:3], reduction="none") * combined).sum() / combined.sum()
    assert parts["ce"].item() == pytest.approx(expected.item())
    parts["ce"].backward()
    assert torch.equal(logits.grad[:, 3], torch.zeros(2))


@pytest.mark.parametrize("options, affected", [
    ({}, False), ({"boundary_weight": 2.0}, True),
    ({"long_tail": "ce"}, True), ({"long_tail": "ce", "boundary_weight": 2.0}, True),
])
def test_loss_identity_rejects_affected_legacy_resume_but_keeps_default_compatible(tmp_path, options, affected):
    from tests.downstream.segment.support.segment_training_review import _fit_inputs
    from tests.downstream.segment.support.segment_head import _FakeSource
    from otuformer.downstream.segment.head import fit_head

    train, val = _fit_inputs(tmp_path)
    settings = {"max_epochs": 1, "learning_rate": 0.01, "batch_size": 1, **options}
    out = tmp_path / "fit"
    fit_head(_FakeSource(), train, val, out_dir=out, settings=settings)
    state = torch.load(out / "head_latest.pth", weights_only=True)
    identity_settings = state["identity"]["settings"]
    if affected:
        assert identity_settings.get("loss_version") == "eligible-inner-band-composed-ce-v1"
    else:
        assert "loss_version" not in identity_settings
    # Current snapshots continue with the same loss and preserve the identity.
    fit_head(_FakeSource(), train, val, out_dir=tmp_path / "current", settings={**settings, "max_epochs": 2},
             resume=out / "head_epoch_0001.pth")
    identity_settings.pop("loss_version", None)
    legacy = tmp_path / "legacy.pth"
    torch.save(state, legacy)
    if affected:
        with pytest.raises(ValueError, match="loss_version"):
            fit_head(_FakeSource(), train, val, out_dir=tmp_path / "legacy_resume",
                     settings={**settings, "max_epochs": 2}, resume=legacy)
        assert not (tmp_path / "legacy_resume").exists()
    else:
        result = fit_head(_FakeSource(), train, val, out_dir=tmp_path / "legacy_resume",
                          settings={**settings, "max_epochs": 2}, resume=legacy)
        assert result["status"] == "completed"
