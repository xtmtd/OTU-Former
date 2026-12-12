"""Overlay representatives must identify and match exported source summaries."""
import numpy as np
import pytest
from dataclasses import replace
from tests.downstream.measure.support.helpers import measure, options, figure_texts
from otuformer.downstream.measure import visualization as v
from types import SimpleNamespace
from otuformer.downstream.measure.artifacts import MeasurementTables


@pytest.mark.parametrize('cross',['none','diagnose','either','both'])
def test_overlay_source_stage_prefixes_and_exact_representatives(cross,tmp_path):
    mask=np.zeros((160,220),bool);mask[5:150,60:160]=True;mask[75:80,10:210]=True
    result=measure(mask,options=options(section_cross_axis_policy=cross,filter_high_valley_ratio=.3),override_angle_deg=0.)
    fig=v._overlay_figure(None,mask,result,None)
    tables=MeasurementTables(tmp_path/'tables',skeleton_enabled=False,save_sections=False)
    try:
        csv_row=tables._metric_row(SimpleNamespace(view=None,view_source=None,pixel_size_um=None,scale_source=None),result)
        sources=[('',result.profiles,(result.raw_summaries,result.filtered_summaries,tuple(s.summary for s in result.screens)))]
        if cross in ('either','both'):
            sources.append(('joint_',result.joint.profiles,(result.joint.raw_summaries,result.joint.filtered_summaries,tuple(s.summary for s in result.joint_screens))))
        assert len(fig.axes)==3*len(sources)
        text=figure_texts(fig)
        assert f'cross-axis: {cross}' in text
        assert 'low' in text and 'high' in text
        for row,(source,profiles,stages) in enumerate(sources):
            for col,(kind,summaries) in enumerate(zip(('raw','filtered','screened'),stages)):
                axis=fig.axes[row*3+col]
                for p,s in zip(profiles,summaries):
                    prefix=f'a{p.axis_id}_{source}{kind}'
                    assert prefix+'_*' in text
                    for stat,value in [('max',s.maximum),('mean',s.mean),('median',s.median)]:
                        assert csv_row[prefix+'_'+stat+'_px']==value
                    for stat,index in [('max',s.max_index),('median',s.median_index)]:
                        lines=[l for l in axis.lines if l.get_gid()==prefix+'_'+stat]
                        assert bool(lines)==(index is not None and s.status=='available')
                        if lines:
                            np.testing.assert_array_equal(lines[0].get_xydata(),p.endpoints_xy[index])
        assert result.screens[0].high.excluded.sum()==5
    finally:
        tables.close()
        v.plt.close(fig)


@pytest.mark.parametrize('shape',[(300,160),(300,300)])
@pytest.mark.parametrize('cross,scale',[('none',None),('none',2.5),('both',2.5)])
def test_rendered_statistics_inside_canvas_and_clear_of_legend(shape,cross,scale):
    mask=np.zeros(shape,bool);mask[20:280,30:130]=True;mask[145:150,10:150]=True
    result=measure(mask,options=options(section_filter='none',section_cross_axis_policy=cross,filter_high_valley_ratio=.3),override_angle_deg=0.)
    fig=v._overlay_figure(None,mask,result,scale)
    try:
        fig.set_dpi(140);fig.canvas.draw();renderer=fig.canvas.get_renderer()
        captions=[t for a in fig.axes for t in a.texts if '_*:' in t.get_text()]+[t for t in fig.texts if '_*:' in t.get_text()]
        assert captions
        canvas=fig.bbox
        for text in captions:
            bounds=text.get_window_extent(renderer)
            assert bounds.x0>=canvas.x0 and bounds.y0>=canvas.y0
            assert bounds.x1<=canvas.x1 and bounds.y1<=canvas.y1
            for legend in fig.legends:
                assert not bounds.overlaps(legend.get_window_extent(renderer))
    finally:v.plt.close(fig)


def test_overlay_screened_even_without_continuity_and_joint_unavailable():
    mask=np.zeros((10,10),bool);mask[2:5,[1,3]]=True
    result=measure(mask,options=options(section_filter='none',section_cross_axis_policy='either',filter_low_valley_ratio=.3),override_angle_deg=.001)
    result=replace(result,joint=replace(result.joint,derived_status='unavailable',derived_reason='test_derived_failure',profiles=(),raw_summaries=(),filtered_summaries=()),joint_screens=())
    fig=v._overlay_figure(None,mask,result,None)
    try:
        text=figure_texts(fig)
        assert 'test_derived_failure' in text
        assert 'a1_screened_*' in text and 'insufficient_finite_samples' in text
        assert not any('continuity-only' in a.get_title() for a in fig.axes)
        assert not any(l.get_gid() and 'joint_' in l.get_gid() for a in fig.axes for l in a.lines)
    finally:v.plt.close(fig)
