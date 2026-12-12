"""Source-aware diagnostics never fill outer-span gaps as foreground."""
from dataclasses import replace
import numpy as np
import matplotlib.pyplot as plt
from tests.downstream.measure.support.helpers import make_ref, options
from otuformer.downstream.measure.runtime import measure_object
from otuformer.downstream.measure.visualization import (
    histogram, figure_names, _overlay_figure, _diagnostics_figure,
)


def measured(**kw):
    mask=np.zeros((16,20),bool);mask[2:14,2:18]=True;mask[5:10,7:12]=False
    return mask,measure_object(make_ref(),mask,replace(options(),**kw),override_angle_deg=17.)


def test_render_shares_one_outline_between_figures(tmp_path, monkeypatch):
    from otuformer.downstream.measure import visualization as v
    from unittest.mock import Mock

    mask, result = measured(section_cross_axis_policy='either', filter_low_valley_ratio=.3,
                            filter_high_valley_ratio=.3)
    extract = Mock(wraps=v._outline_segments)
    monkeypatch.setattr(v, '_outline_segments', extract)
    outcomes = v.render_object(None, mask, result, out_dir=tmp_path, pixel_size_um=None)
    assert len(outcomes) == 6 and all(p.status == 'saved' for p in outcomes)
    extract.assert_called_once_with(mask)


def test_diagnostics_text_panels_skip_images_but_keep_layout(monkeypatch):
    from matplotlib.axes import Axes

    mask, result = measured(section_cross_axis_policy='either')
    drawn = []
    original = Axes.imshow
    def record(axis, *args, **kwargs):
        drawn.append(axis)
        return original(axis, *args, **kwargs)
    monkeypatch.setattr(Axes, 'imshow', record)
    fig = _diagnostics_figure(None, mask, result, None)
    try:
        for axis in fig.axes[-2:]:
            assert axis not in drawn and axis.get_aspect() == 1.0 and not axis.axison
    finally:
        plt.close(fig)


def test_refined_histogram_and_no_min_overlay():
    assert len(histogram(np.arange(200.))[1])==64
    assert len(histogram(np.arange(20.))[1])==10
    mask,result=measured()
    fig=_overlay_figure(None,mask,result,None)
    text=' '.join(t.get_text() for t in fig.texts)+ ' '.join(t.get_text() for a in fig.axes for t in a.texts)
    assert 'min ' not in text
    plt.close(fig)


def test_source_rows_and_outer_span_gap_segments():
    mask,result=measured(section_cross_axis_policy='both',filter_low_valley_ratio=.3)
    fig=_diagnostics_figure(None,mask,result,None)
    titles=' '.join(a.get_title() for a in fig.axes)
    assert 'original axis 1' in titles and 'joint axis 1' in titles
    assert 'support' in titles
    plt.close(fig)
    mask,result=measured(section_interval_policy='outer-span',section_cross_axis_policy='diagnose')
    fig=_diagnostics_figure(None,mask,result,None)
    assert any('not_applicable' in a.get_title() for a in fig.axes)
    plt.close(fig)
    assert 'diagnostics.png' in figure_names()
