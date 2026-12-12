"""Fault injection pins publication, flush/close and partial-image accounting."""
from dataclasses import replace
import io
import json
import sys
from pathlib import Path
import numpy as np
import pytest
from tests.downstream.measure.support.helpers import mask_run, run, read_csv
from tests.downstream.measure.support.fixtures import write_mask
from otuformer.downstream.measure import runtime
from otuformer.downstream.measure.publication import publish_support, PublicationError
from otuformer.downstream.measure.artifacts import PROVENANCE_FILE
from otuformer.downstream.measure.diagnostics import compact_support


def labelled(tmp_path, **kwargs):
    masks=tmp_path/'masks';a=np.zeros((12,16),np.uint8)
    a[1:6,1:6]=1;a[7:11,10:15]=2
    write_mask(masks/'one.png',a)
    return mask_run(tmp_path,masks,'out',mask_kind='labels',cpus=1,save_sections=True, **kwargs)


@pytest.mark.parametrize('mutation',['tamper','truncate'])
def test_second_object_corruption_preserves_first_and_counts(tmp_path,monkeypatch,mutation):
    prepared=labelled(tmp_path,visualise=True)
    original=runtime.compact_support
    seen=[]
    def corrupt(result,*args):
        r=original(result,*args);seen.append(r.ref.object_key)
        if len(seen)==2:
            p=prepared.options.out_dir/'.joint-spools'/r.joint.support_spool.relative_path
            data=p.read_bytes();p.write_bytes(data[:-2] if mutation=='truncate' else data.replace(b'"runs"',b'"ruNs"'))
        return r
    monkeypatch.setattr(runtime,'compact_support',corrupt)
    terminal=sys.stdout
    outcome=run(prepared)
    assert sys.stdout is terminal
    assert outcome.status=='failed'
    assert [r['object_key'] for r in read_csv(prepared.options.out_dir/'metrics.csv')]==seen
    support=[json.loads(x) for x in (prepared.options.out_dir/'joint_support.jsonl').read_text().splitlines()]
    assert [r['object_key'] for r in support]==seen[:1]
    d=outcome.record['diagnostics']
    assert d['successful_measurement_object_count']==2
    assert d['publication']['tables']['metrics.csv']['valid_published_rows']==2
    assert d['publication']['tables']['joint_support.jsonl']['valid_published_rows']==1
    assert d['publication']['images_fully_published']==0
    assert d['plot_count']==12 and all(p['status']=='saved' for p in d['plots'])
    assert all((prepared.options.out_dir/p['path']).is_file() for p in d['plots'])
    assert outcome.record['failure']['object_key']==seen[1]
    assert outcome.record['failure']['stage']=='joint_support_publication'
    assert not list((prepared.options.out_dir/'.joint-spools').glob('*'))


def test_plot_only_failure_retains_rle_and_computation(tmp_path,monkeypatch):
    from otuformer.downstream.measure import visualization
    prepared=labelled(tmp_path,visualise=True)
    original=visualization.Figure.savefig
    def fail(self,path,*a,**kw):
        if str(path).endswith('diagnostics.png'):raise OSError('injected plot error')
        return original(self,path,*a,**kw)
    monkeypatch.setattr(visualization.Figure,'savefig',fail)
    outcome=run(prepared)
    assert outcome.record['outcome']=='partial' and outcome.exit_code==1
    assert len((prepared.options.out_dir/'joint_support.jsonl').read_text().splitlines())==2
    assert len(read_csv(prepared.options.out_dir/'metrics.csv'))==2
    assert outcome.record['diagnostics']['plot_error_count']==2


class FaultFile:
    def __init__(self,wrapped,*,flush=False,close=False,write=False,rollback=False):
        self.wrapped=wrapped;self.flush_fault=flush;self.close_fault=close
        self.write_fault=write;self.rollback_fault=rollback;self.written=False
    def __getattr__(self,name):return getattr(self.wrapped,name)
    def write(self,data):
        if self.write_fault and self.written:raise OSError('copy interrupted')
        self.written=True
        return self.wrapped.write(data[:7] if self.write_fault else data)
    def flush(self):
        if self.flush_fault:raise OSError('late flush failed')
        return self.wrapped.flush()
    def close(self):
        self.wrapped.close()
        if self.close_fault:raise OSError('late close failed')
    def truncate(self,*args):
        if self.rollback_fault:raise OSError('rollback failed')
        return self.wrapped.truncate(*args)


@pytest.mark.parametrize('kind',['flush','close'])
def test_finalization_restores_stdout_and_failed_record(tmp_path,monkeypatch,kind):
    prepared=labelled(tmp_path)
    tables=runtime.MeasurementTables
    class BrokenTables(tables):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self._handles['joint_support.jsonl']=FaultFile(self._handles['joint_support.jsonl'],flush=kind=='flush',close=kind=='close')
    monkeypatch.setattr(runtime,'MeasurementTables',BrokenTables)
    terminal=sys.stdout
    outcome=run(prepared)
    assert sys.stdout is terminal and outcome.status=='failed'
    assert json.loads((prepared.options.out_dir/PROVENANCE_FILE).read_text())['status']=='failed'
    assert not any(e['path']=='joint_support.jsonl' for e in outcome.record['artifacts'])
    assert any(e['path']=='metrics.csv' for e in outcome.record['artifacts'])
    assert outcome.record['diagnostics']['publication']['tables']['joint_support.jsonl']['valid_published_rows']==0


@pytest.mark.parametrize('rollback',[False,True])
def test_interrupted_copy_rolls_back_record(tmp_path,rollback):
    prepared=labelled(tmp_path);job=prepared.jobs[0]
    from otuformer.downstream.measure.inputs import decode_job
    ref,mask=next(iter(decode_job(job)))
    r=runtime.measure_object(ref,mask,prepared.options)
    r=compact_support(r,prepared.options.out_dir,mask.shape,True)
    target=io.BytesIO(b'prior\n');target.seek(6)
    faulty=FaultFile(target,write=True,rollback=rollback)
    state={'provisional_committed_rows':1,'validity':'pending'}
    with pytest.raises(PublicationError):
        publish_support(prepared.options.out_dir,faulty,r.joint.support_spool,object_key=ref.object_key,
            image_key=job.image_key,width=job.width,height=job.height,joint=r.joint,state=state)
    if not rollback:
        assert target.getvalue()==b'prior\n' and state['provisional_committed_rows']==1
    else: assert state['validity']=='invalid'
