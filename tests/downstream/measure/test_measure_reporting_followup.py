"""Summary diagnostic coverage and rendered annotations stay outside data panels."""
import numpy as np
import pytest
from tests.downstream.measure.support.helpers import measure, options, fragmented_mask
from otuformer.downstream.measure import visualization as v
from otuformer.downstream.measure.artifacts import _summary_metric_plan


def test_summary_new_metrics_match_actual_finite_object_counts():
    from otuformer.downstream.measure.artifacts import summarize_metrics
    from pathlib import Path
    import csv
    # A compact independent table pins count=objects, rather than sum of excluded scans.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'metrics.csv'
        columns=['source_id','category_id','status','pixel_size_um','view','joint_retained_px2','joint_retained_um2','a1_high_excluded_count','a1_high_status']
        with path.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
            for area,excluded in [(12,2),(20,4)]:
                writer.writerow(dict(source_id='s',category_id='',status='measured',pixel_size_um='',view='unknown',joint_retained_px2=area,a1_high_excluded_count=excluded,a1_high_status='assessable'))
        rows=summarize_metrics(path,[{'source_id':'s','annotated_image_keys':['a','b']}],2)
    by={r['metric']:r for r in rows}
    assert by['joint_retained_px2']['count']==2 and by['joint_retained_px2']['mean']==16
    assert by['a1_high_excluded_count']['count']==2 and by['a1_high_excluded_count']['mean']==3
    assert by['joint_retained_um2']['count']==0 and by['joint_retained_um2']['mean'] is None


def test_summary_includes_support_and_screen_diagnostics_with_units():
    plan=dict(_summary_metric_plan())
    assert plan['joint_retained_px2']=='px2' and plan['joint_retained_um2']=='um2'
    for prefix in ['a1_','a2_joint_']:
        assert plan[prefix+'high_excluded_count']=='count'
        assert plan[prefix+'low_candidate_count']=='count'
        assert plan[prefix+'high_cutoff_px']=='px'
        assert plan[prefix+'high_cutoff_um']=='um'
        assert plan[prefix+'screened_count']=='count'


@pytest.mark.parametrize('kind',['profile','histogram'])
def test_legend_below_data_and_inside_saved_canvas(kind):
    mask=np.zeros((160,220),bool);mask[5:150,60:160]=True;mask[75:80,10:210]=True
    r=measure(mask,options=options(section_cross_axis_policy='both',filter_low_valley_ratio=.3,filter_high_valley_ratio=.3),override_angle_deg=0.)
    fig=(v._profile_figure(r.profiles[0],r.filters[0],r,2.) if kind=='profile' else v._histogram_figure(r.profiles[0],r,2.))
    try:
        fig.set_dpi(140);fig.canvas.draw();renderer=fig.canvas.get_renderer()
        legends=list(fig.legends)+[a.get_legend() for a in fig.axes if a.get_legend() is not None]
        assert legends
        for legend in legends:
            box=legend.get_window_extent(renderer)
            assert box.y0>=0 and box.x0>=0 and box.x1<=fig.bbox.x1
            assert box.y1<min(a.get_window_extent(renderer).y0 for a in fig.axes)
    finally:v.plt.close(fig)


def test_overlay_captions_centered_under_actual_image_panels():
    mask=np.zeros((300,160),bool);mask[10:280,20:140]=True
    r=measure(mask,options=options(filter_high_valley_ratio=.3))
    fig=v._overlay_figure(None,mask,r,None)
    try:
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        captions=[t for t in fig.texts if '_*:' in t.get_text()]
        assert len(captions)==len(fig.axes)
        for axis,text in zip(fig.axes,captions):
            box=axis.get_window_extent(renderer);tb=text.get_window_extent(renderer)
            assert (tb.x0+tb.x1)/2==pytest.approx((box.x0+box.x1)/2,abs=1.)
    finally:v.plt.close(fig)
