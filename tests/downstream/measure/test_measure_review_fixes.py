"""Concrete post-implementation review counterexamples."""
from dataclasses import replace
import json
import numpy as np
import pytest
import matplotlib.pyplot as plt
from tests.downstream.measure.support.helpers import make_ref, options
from tests.downstream.measure.support.helpers import scalar_codes
from tests.downstream.measure.support.helpers import mask_run, run, two_mask_dir
from otuformer.downstream.measure import runtime, visualization
from otuformer.downstream.measure.geometry import sample_sections, reference_axes
from otuformer.downstream.measure.artifacts import MeasurementTables, PROVENANCE_FILE


@pytest.mark.parametrize('policy',['diagnose','either','both'])
def test_equal_rotated_bars_choose_first_consistently(policy):
    mask=np.zeros((10,10),bool);mask[2:5,[1,3]]=True
    result=runtime.measure_object(make_ref(),mask,replace(options(),section_cross_axis_policy=policy),override_angle_deg=.001)
    j=result.joint
    full=np.zeros(mask.shape,np.uint8);x,y=j.support_origin_xy;h,w=j.support_codes.shape
    full[y:y+h,x:x+w]=j.support_codes
    np.testing.assert_array_equal(full,scalar_codes(mask,result.frame))
    assert j.retained_count=={'diagnose':6,'either':3,'both':6}[policy]
    assert j.derived_status==('not_requested' if policy=='diagnose' else 'available')
    # At the central horizontal scan the first of equal-width strips wins.
    frame=reference_axes(mask,override_angle_deg=.001)
    profile=sample_sections(mask,frame,axis_id=1,step_px=1.)
    i=int(np.argmin(abs(profile.offsets_px)))
    first=profile.intervals_px[i][0]
    np.testing.assert_allclose(profile.endpoints_xy[i,0],frame.centroid_xy+first[0]*frame.vectors_xy[0]+profile.offsets_px[i]*frame.vectors_xy[1])


def test_tie_roundoff_does_not_hide_a_real_length_difference():
    from otuformer.downstream.measure.geometry import longest_interval_index
    near=np.array([[-200.,-199.],[10.,11.+1e-13]])
    assert longest_interval_index(near)==0
    distinct=near.copy();distinct[1,1]+=1e-8
    assert longest_interval_index(distinct)==1


def test_default_none_never_queries_support(tmp_path,monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('default must skip joint queries')
    monkeypatch.setattr(runtime,'joint_support',forbidden)
    prepared=mask_run(tmp_path,two_mask_dir(tmp_path),'none',cpus=1)
    assert prepared.options.section_cross_axis_policy=='none'
    outcome=run(prepared)
    assert outcome.exit_code==0
    joint=outcome.record['diagnostics']['section_diagnostics'][0]['joint']
    assert joint['support_status']=='disabled' and joint['policy']=='none'


@pytest.mark.parametrize('name',['metrics.csv','sections.csv'])
@pytest.mark.parametrize('failure',['write','flush'])
def test_partial_row_write_invalidates_table(tmp_path,name,failure):
    masks=two_mask_dir(tmp_path);prepared=mask_run(tmp_path,masks,'prepared',cpus=1,section_cross_axis_policy='diagnose')
    job=prepared.jobs[0];image=runtime.measure_image(job,prepared.options)
    tables=MeasurementTables(tmp_path/'tables',skeleton_enabled=False,save_sections=True)
    handle=tables._handles[name]
    class BrokenWriter:
        def writerow(self,*a,**k):
            handle.write('partial');raise OSError('injected mid-row failure')
    if failure == 'write':
        tables._writers[name]=BrokenWriter()
    else:
        class BrokenFlush:
            failed=False
            def flush(self):
                if not self.failed:
                    self.failed=True
                    raise OSError('first flush failed')
                handle.flush()
            def close(self):handle.close()
        tables._handles[name]=BrokenFlush()
    with pytest.raises(OSError):tables.append_image(job,image)
    artifacts=tables.close()
    assert tables.publication['tables'][name]['validity']=='invalid'
    assert name not in {a['path'] for a in artifacts}


def test_saved_png_final_hash_failure_writes_failed_terminal_record(tmp_path,monkeypatch):
    prepared=mask_run(tmp_path,two_mask_dir(tmp_path),'hash-fail',cpus=1,visualise=True)
    original=runtime._artifact_entry
    def broken(root,path,*a,**kw):
        if str(path).endswith('diagnostics.png'):raise OSError('saved PNG unreadable')
        return original(root,path,*a,**kw)
    monkeypatch.setattr(runtime,'_artifact_entry',broken)
    outcome=run(prepared)
    assert outcome.status=='failed' and outcome.exit_code==1
    record=json.loads((prepared.options.out_dir/PROVENANCE_FILE).read_text())
    assert record['status']=='failed'
    assert not any(a['path'].endswith('diagnostics.png') for a in record['artifacts'])
    assert any(a['path']=='metrics.csv' for a in record['artifacts'])
    assert any(e.get('stage')=='artifact_hash' and e.get('artifact','').endswith('diagnostics.png') for e in record['diagnostics']['finalization_errors'])


@pytest.mark.parametrize('name',['write_summary','write_definitions'])
def test_partial_final_table_not_registered(tmp_path,monkeypatch,name):
    def partial(path,*args):
        path.write_text('source_id,c');raise OSError('partial final table')
    monkeypatch.setattr(runtime,name,partial)
    prepared=mask_run(tmp_path,two_mask_dir(tmp_path),'partial-final',cpus=1)
    outcome=run(prepared)
    target='metrics_summary.csv' if name=='write_summary' else 'metric_definitions.csv'
    assert outcome.status=='failed'
    assert target not in {a['path'] for a in outcome.record['artifacts']}
    assert 'metrics.csv' in {a['path'] for a in outcome.record['artifacts']}


def test_partial_row_interrupt_invalidates_but_stays_interrupted(tmp_path,monkeypatch):
    original=MeasurementTables._open
    def opened(self,name,columns):
        original(self,name,columns)
        if name=='metrics.csv':
            handle=self._handles[name]
            class Interrupt:
                def writerow(self,*a,**k):
                    handle.write('partial');raise KeyboardInterrupt()
            self._writers[name]=Interrupt()
    monkeypatch.setattr(MeasurementTables,'_open',opened)
    outcome=run(mask_run(tmp_path,two_mask_dir(tmp_path),'interrupt-table',cpus=1))
    assert outcome.status=='interrupted' and outcome.exit_code==130
    assert 'metrics.csv' not in {a['path'] for a in outcome.record['artifacts']}
    assert outcome.record['diagnostics']['publication']['tables']['metrics.csv']['validity']=='invalid'


@pytest.mark.parametrize('symlink',[False,True])
def test_expected_saved_plot_missing_or_symlink_is_error(tmp_path,symlink):
    if symlink:
        (tmp_path/'target').write_text('x');(tmp_path/'expected.png').symlink_to(tmp_path/'target')
    errors=[]
    entries=runtime._closed_artifacts(tmp_path,[],saved_plots=['expected.png'],errors=errors)
    assert not entries and errors
    assert errors[0]['artifact']=='expected.png' and errors[0]['stage']=='artifact_hash'


def test_deleted_saved_png_forces_failed_terminal_provenance(tmp_path,monkeypatch):
    original=runtime._closed_artifacts
    def deleted(out_dir,artifacts,**kwargs):
        saved=list(kwargs['saved_plots'])
        assert saved
        (out_dir/saved[0]).unlink()
        kwargs['saved_plots']=saved
        return original(out_dir,artifacts,**kwargs)
    monkeypatch.setattr(runtime,'_closed_artifacts',deleted)
    prepared=mask_run(tmp_path,two_mask_dir(tmp_path),'deleted-png',cpus=1,visualise=True)
    outcome=run(prepared)
    assert outcome.status=='failed'
    record=json.loads((prepared.options.out_dir/PROVENANCE_FILE).read_text())
    assert record['status']=='failed'
    assert any(e['stage']=='artifact_hash' and 'missing' in e['message'] for e in record['diagnostics']['finalization_errors'])
    assert any(a['path']=='metrics.csv' for a in record['artifacts'])


def test_builder_failure_closes_only_new_figures(tmp_path):
    existing=plt.figure()
    before=set(plt.get_fignums())
    def broken():
        plt.subplots();raise ValueError('artist construction failure')
    outcome=visualization._render_figure(tmp_path/'bad.png',broken,diagnostics={})
    assert outcome.status=='error'
    assert set(plt.get_fignums())==before
    plt.close(existing)


def test_joint_profile_labels_both_density_cutoffs():
    mask=np.zeros((25,25),bool);mask[3:22,5:20]=True
    result=runtime.measure_object(make_ref(),mask,replace(options(),section_cross_axis_policy='both'),override_angle_deg=0.)
    screen=result.joint_screens[0]
    tail=replace(screen.low,cutoff_px=7.,check_cutoff_px=7.1,status='assessable')
    result=replace(result,joint_screens=(replace(screen,low=tail),result.joint_screens[1]))
    fig=visualization._profile_figure(result.profiles[0],result.filters[0],result,None)
    labels={l.get_label():l for l in fig.axes[0].lines}
    assert 'joint low cutoff' in labels and 'joint low check cutoff' in labels
    assert list(labels['joint low cutoff'].get_ydata())==[7.,7.]
    assert list(labels['joint low check cutoff'].get_ydata())==[7.1,7.1]
    plt.close(fig)


def test_real_high_tail_runtime_excludes_short_internal_bulge():
    mask=np.zeros((160,220),bool)
    mask[5:150,60:160]=True
    mask[75:80,10:210]=True
    result=runtime.measure_object(make_ref(),mask,replace(options(),section_filter='none',
        filter_high_valley_ratio=.3),override_angle_deg=0.)
    p=result.profiles[0];tail=result.screens[0].high
    ids=np.flatnonzero(tail.excluded)
    assert tail.reason=='stable_consensus' and len(ids)==5
    assert result.screens[0].low.status=='disabled'
    assert result.joint.support_status=='disabled'
    assert np.all(p.section_length_px[ids]==200.)
    fig=visualization._profile_figure(p,result.filters[0],result,None)
    artist=next(l for l in fig.axes[0].lines if l.get_label()=='original high excluded')
    np.testing.assert_array_equal(artist.get_xdata(),p.offsets_px[ids])
    np.testing.assert_array_equal(artist.get_ydata(),p.section_length_px[ids])
    plt.close(fig)
