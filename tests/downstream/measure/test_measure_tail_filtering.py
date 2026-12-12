"""Tail proposals preserve both fits, require consensus and never force trimming."""
from dataclasses import replace
import numpy as np
import pytest
from tests.downstream.measure.support.helpers import profile_of
from otuformer.downstream.measure.filtering import (
    tail_decisions, screen_profile, filter_profile, _tail_spatial_ok, _combine_tail,
)


def none(p):
    return filter_profile(p,mode='none',window_fraction=.1,mad_multiplier=3.,max_excursion_fraction=.05)


@pytest.mark.parametrize('ratio',[.15,.3])
def test_locked_rare_high_indices_survive_density_estimation(ratio):
    import json
    from pathlib import Path
    data=json.loads((Path(__file__).resolve().parents[3]/'tests'/'fixtures'/'measure_rare_high.json').read_text())
    p=profile_of(data['lengths_px'],offsets=data['offsets_px'],support_span=data['support_upper_px']-data['support_lower_px'])
    p=replace(p,support_lower_px=data['support_lower_px'],support_upper_px=data['support_upper_px'])
    low,high=tail_decisions(p,low_ratio=None,high_ratio=ratio)
    assert low.status=='disabled'
    assert np.flatnonzero(high.excluded).tolist()==data['expected_high_indices']
    assert high.reason=='stable_consensus'
    assert high.diagnostics['primary']['method']=='smoothed_histogram'
    assert high.diagnostics['primary']['bins']==64
    assert high.diagnostics['check']['bins']==128
    assert high.cutoff_px==pytest.approx(208.62929510507948)


def test_disabled_and_invalid_controls():
    p=profile_of(np.arange(40.))
    lo,hi=tail_decisions(p,low_ratio=None,high_ratio=None)
    assert lo.status==hi.status=='disabled'
    assert screen_profile(p,none(p),low_ratio=None,high_ratio=None).summary.status=='disabled'
    for value in [0,1,-1,float('nan'),float('inf')]:
        with pytest.raises(ValueError): tail_decisions(p,low_ratio=value,high_ratio=None)


@pytest.mark.parametrize('values',[np.ones(30),np.arange(19.),np.full(25,np.nan)])
def test_unavailable_not_fabricated(values):
    p=profile_of(values)
    lo,hi=tail_decisions(p,low_ratio=.3,high_ratio=.3)
    assert lo.status==hi.status=='unavailable'
    assert not lo.excluded.any()
    assert screen_profile(p,none(p),low_ratio=.3,high_ratio=.3).summary.status=='unavailable'


def test_singular_density_retains_unavailable_evidence(monkeypatch):
    import otuformer.downstream.measure.filtering as f
    def singular(*a,**k):raise np.linalg.LinAlgError('singular')
    monkeypatch.setattr(f,'_density_proposals',singular)
    p=profile_of(np.arange(40.))
    low,high=f.tail_decisions(p,low_ratio=.3,high_ratio=.3)
    assert low.reason=='singular_density' and low.status=='unavailable'
    assert not low.excluded.any()
    assert high.status=='assessable'  # independent histogram must not inherit KDE failure


def test_strict_tail_cutoff_equality_and_no_valley():
    from otuformer.downstream.measure.filtering import _density_proposals
    p=profile_of(np.linspace(10,20,100),support_span=100)
    low,high=tail_decisions(p,low_ratio=.15,high_ratio=.15)
    assert not low.excluded.any() and not high.excluded.any()
    p=profile_of(np.r_[np.full(30,2.),np.full(100,100.)],support_span=130)
    proposal=_density_proposals(p,.5,None,1.)['low']
    if proposal is not None:
        assert np.all(p.section_length_px[proposal['mask']] < proposal['cutoff'])


def test_asymmetric_continuous_window():
    p=profile_of([1,2,3,4,5],offsets=[-16,-8,0,8,16],support_span=42,step=8)
    p=replace(p,support_lower_px=-23.5,support_upper_px=18.5)
    proposed=np.array([False,False,False,True,False])
    assert _tail_spatial_ok(p,proposed,'low')
    assert not _tail_spatial_ok(p,np.array([False,True,False,False,False]),'low')


@pytest.mark.parametrize('pids,cids,stable,expected',[
    ([0,1],[],False,[]),([], [0,1],False,[]),([0,1],[0,1,2],False,[]),
    (list(range(20)),list(range(21)),True,list(range(20))),
])
def test_consensus_exact_indices(pids,cids,stable,expected):
    p=profile_of(np.r_[np.full(30,2.),np.full(100,100.),np.full(30,2.)],support_span=160)
    a=np.zeros(160,bool);b=a.copy();a[pids]=True;b[cids]=True
    first=None if not pids else {'cutoff':20.,'mask':a}
    check=None if not cids else {'cutoff':20.1 if stable else 40.,'mask':b}
    r=_combine_tail(p,'low',first,check,{})
    assert np.flatnonzero(r.candidate).tolist()==sorted(set(pids)|set(cids))
    assert np.flatnonzero(r.excluded).tolist()==expected


def test_real_kde_low_tail_and_independence():
    p=profile_of(np.r_[np.full(40,2.),np.linspace(90,110,100),np.full(40,2.)],support_span=180)
    lo,hi=tail_decisions(p,low_ratio=.3,high_ratio=None)
    assert lo.status=='assessable' and hi.status=='disabled'
    assert lo.candidate.any() and lo.excluded.any()
    assert np.all(lo.excluded <= lo.candidate)
    assert len(lo.diagnostics['primary']['grid'])==512
    import json
    json.dumps(lo.diagnostics)


def test_histogram_short_high_and_broad_boundary_plateau():
    p=profile_of(np.r_[np.linspace(95,105,70),np.full(5,200.),np.linspace(95,105,70)],support_span=145)
    lo,hi=tail_decisions(p,low_ratio=None,high_ratio=.3)
    assert lo.status=='disabled' and hi.excluded.sum()==5
    broad=profile_of(np.r_[np.full(70,100.),np.full(50,200.)],support_span=120)
    _,hi=tail_decisions(broad,low_ratio=None,high_ratio=.5)
    assert not hi.excluded.any()


def test_gap_breaks_high_spatial_support():
    p=profile_of(np.r_[np.full(30,100.),np.nan,np.full(3,200.),np.full(30,100.)],support_span=64)
    proposed=np.zeros(64,bool);proposed[31:34]=True
    assert not _tail_spatial_ok(p,proposed,'high')


def test_all_screens_union_preserves_overlap(monkeypatch):
    import otuformer.downstream.measure.filtering as f
    p=profile_of(np.linspace(2,100,40),support_span=40)
    continuity=none(p)
    mask=np.zeros(40,bool);mask[0]=True
    continuity=replace(continuity,excluded=mask,assessable=np.ones(40,bool),coverage='complete')
    tail=f._combine_tail(p,'low',{'cutoff':10.,'mask':mask},{'cutoff':10.,'mask':mask},{})
    monkeypatch.setattr(f,'tail_decisions',lambda *a,**k:(tail,tail))
    s=f.screen_profile(p,continuity,low_ratio=.3,high_ratio=.3)
    assert s.excluded.sum()==1
    assert s.reasons[0]==('continuity','low_tail','high_tail')


def test_screened_summary_unavailable_below_half(monkeypatch):
    import otuformer.downstream.measure.filtering as f
    p=profile_of(np.r_[np.full(60,2.),np.full(40,100.)],support_span=100)
    low,high=f.tail_decisions(p,low_ratio=None,high_ratio=None)
    masks=np.arange(100)<60
    low=replace(low,status='assessable',reason='test',candidate=masks,excluded=masks)
    monkeypatch.setattr(f,'tail_decisions',lambda *a,**k:(low,high))
    s=f.screen_profile(p,none(p),low_ratio=.3,high_ratio=None)
    assert s.summary.status=='unavailable' and s.summary.reason=='retained_fraction_below_half'
    assert s.summary.count==40 and s.excluded.sum()==60


def test_source_specific_retention_and_overlap():
    p=profile_of(np.linspace(10,11,40),support_span=100)
    s=screen_profile(p,none(p),low_ratio=.3,high_ratio=None)
    assert s.summary.status=='available' and s.summary.count==40
    assert s.summary.minimum==10
    assert not any('runs' in k for k in s.low.diagnostics)


def test_spatial_public_branch_not_bypassed_by_sample_minimum(monkeypatch):
    import otuformer.downstream.measure.filtering as f
    p=profile_of(np.arange(40.)+10,support_span=42)
    p=replace(p,support_lower_px=-23.5,support_upper_px=18.5,
              offsets_px=np.linspace(-20,18,40))
    calls=[]
    original=f._tail_spatial_ok
    def checked(*args):
        calls.append(True);return original(*args)
    monkeypatch.setattr(f,'_tail_spatial_ok',checked)
    def fit(*args,**kwargs):
        mask=np.zeros(40,bool);mask[0]=True
        return {'low':{'cutoff':11.,'mask':mask},'high':None,'diagnostics':{}}
    monkeypatch.setattr(f,'_density_proposals',fit)
    tail_decisions(p,low_ratio=.3,high_ratio=None)
    assert calls
