"""Exposed-boundary queries must match independent pixel-square sampling."""
import numpy as np
import pytest
from otuformer.downstream.measure.geometry import (
    reference_axes, sample_sections, iter_intervals_at_offsets,
)


@pytest.mark.parametrize('angle',[0.,.001,17.,45.,89.999,90.])
def test_boundary_queries_match_square_sampler(angle):
    rng=np.random.default_rng(892)
    mask=rng.random((13,17))>.35
    frame=reference_axes(mask,override_angle_deg=angle)
    for axis in (1,2):
        p=sample_sections(mask,frame,axis_id=axis,step_px=.37)
        for i,parts in iter_intervals_at_offsets(mask,frame,axis_id=axis,offsets_px=p.offsets_px):
            np.testing.assert_allclose(parts,p.intervals_px[i],atol=1e-10)


def test_boundary_query_scratch_is_bounded(monkeypatch):
    import otuformer.downstream.measure.geometry as g
    mask=np.ones((100,120),bool)
    frame=reference_axes(mask,override_angle_deg=17.)
    original=g.np.full
    shapes=[]
    def checked(shape,*a,**kw):
        if isinstance(shape,tuple) and len(shape)==2:
            shapes.append(shape)
            assert shape[0]*shape[1] <= max(131072,2*(100+120))
        return original(shape,*a,**kw)
    monkeypatch.setattr(g.np,'full',checked)
    for _ in g.iter_intervals_at_offsets(mask,frame,axis_id=1,offsets_px=np.linspace(-20,20,1000)):pass
    assert shapes
    assert max(width for _, width in shapes) < 2*(100+120)  # not the entire perimeter


def test_query_blocks_preserve_order_duplicates_and_half_open_edges():
    mask = np.ones((5, 7), bool)
    mask[1:4, 2:5] = False
    frame = reference_axes(mask, override_angle_deg=0.)
    offsets = np.tile([2.5, -2.5, 1.5, 0., -1.5, -3., 0.], 80)
    # Lower boundary included, upper boundary excluded, including the hole's edges.
    full = [[-3.5, 3.5]]
    split = [[-3.5, -1.5], [1.5, 3.5]]
    expected = [[], full, full, split, split, [], split]
    seen = []
    for i, parts in iter_intervals_at_offsets(mask, frame, axis_id=1, offsets_px=offsets):
        np.testing.assert_array_equal(parts, np.array(expected[i % 7]).reshape(-1, 2))
        seen.append(i)
    assert seen == list(range(len(offsets)))


def test_centre_queries_do_not_slice_each_foreground_square(monkeypatch):
    import otuformer.downstream.measure.geometry as g
    mask=np.ones((30,40),bool)
    frame=reference_axes(mask,override_angle_deg=17.)
    def forbidden(*a,**k):
        raise AssertionError('centre queries must use exposed boundary events')
    monkeypatch.setattr(g,'_section_intervals',forbidden)
    parts=list(g.iter_intervals_at_offsets(mask,frame,axis_id=1,offsets_px=np.arange(-5.,5.)))
    assert len(parts)==10 and all(len(x)==1 for _,x in parts)
