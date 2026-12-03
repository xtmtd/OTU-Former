"""Joint support is exact geometry, not an anatomical body classifier."""
import numpy as np
import pytest
from otuformer.downstream.measure.geometry import reference_axes, sample_sections
from otuformer.downstream.measure.joint import joint_support


def fixture(angle=0., step=1.):
    mask = np.zeros((14, 17), bool)
    mask[3:11, 5:13] = True
    mask[1:3, 1:3] = True
    mask[5:7, 7:9] = False
    frame = reference_axes(mask, override_angle_deg=angle)
    profiles = tuple(sample_sections(mask, frame, axis_id=a, step_px=step) for a in (1, 2))
    return mask, frame, profiles


def scalar_codes(mask, frame):
    """Independent scalar slab intersections of each square at each centre."""
    coords = np.argwhere(mask)
    result = np.zeros(mask.shape, np.uint8)
    for row, col in coords:
        chosen = []
        point = np.array([col+.5, row+.5])
        for a in range(2):
            u, v = frame.vectors_xy[a], frame.vectors_xy[1-a]
            parts = []
            for r, c in coords:
                lo, hi = -np.inf, np.inf
                for axis, base in enumerate((c, r)):
                    if u[axis] == 0:
                        if not base <= point[axis] < base+1:
                            lo, hi = 1., 0.
                            break
                    else:
                        ends = sorted(((base-point[axis])/u[axis], (base+1-point[axis])/u[axis]))
                        lo, hi = max(lo, ends[0]), min(hi, ends[1])
                if hi > lo:
                    parts.append((lo, hi))
            merged=[]
            for lo,hi in sorted(parts):
                if merged and lo <= merged[-1][1] + 1e-9:
                    merged[-1][1]=max(hi,merged[-1][1])
                else: merged.append([lo,hi])
            winner=max(merged,key=lambda t:t[1]-t[0])
            chosen.append(winner[0] <= 0 <= winner[1])
        result[row,col] = 1 if all(chosen) else 2 if chosen[0] else 3 if chosen[1] else 4
    return result


@pytest.mark.parametrize('angle', [0., .001, 17.])
def test_near_axis_hole_queries_match_independent_centres(angle):
    mask, frame, profiles = fixture(angle)
    result=joint_support(mask,frame,policy='diagnose',interval_policy='longest',profiles=profiles)
    full=np.zeros(mask.shape,np.uint8)
    x,y=result.support_origin_xy
    h,w=result.support_codes.shape
    full[y:y+h,x:x+w]=result.support_codes
    np.testing.assert_array_equal(full,scalar_codes(mask,frame))
    assert sum(result.support_counts)==mask.sum()
    assert result.support_status=='available'
    assert result.derived_status=='not_requested'
    assert not result.profiles


def test_exact_centre_partition_step_independent():
    mask, frame, profiles=fixture(17.)
    a=joint_support(mask,frame,policy='diagnose',interval_policy='longest',profiles=profiles)
    coarse=tuple(sample_sections(mask,frame,axis_id=i,step_px=8.) for i in (1,2))
    b=joint_support(mask,frame,policy='diagnose',interval_policy='longest',profiles=coarse)
    np.testing.assert_array_equal(a.support_codes,b.support_codes)


@pytest.mark.parametrize('policy,codes',[('either',(1,)),('both',(1,2,3))])
def test_policy_either_both_single_pass(policy,codes):
    mask,frame,profiles=fixture(17.)
    r=joint_support(mask,frame,policy=policy,interval_policy='longest',profiles=profiles)
    assert r.retained_count==np.isin(r.support_codes,codes).sum()
    for old,new in zip(profiles,r.profiles):
        np.testing.assert_array_equal(old.offsets_px,new.offsets_px)
        assert (old.support_lower_px,old.support_upper_px)==(new.support_lower_px,new.support_upper_px)
    assert frame is not None


def test_outer_span_not_applicable():
    mask,frame,profiles=fixture()
    r=joint_support(mask,frame,policy='diagnose',interval_policy='outer-span',profiles=profiles)
    assert r.support_status=='not_applicable' and r.support_counts is None
    with pytest.raises(ValueError):
        joint_support(mask,frame,policy='either',interval_policy='outer-span',profiles=profiles)


def test_derived_profile_uses_original_frame_and_offsets():
    mask,frame,profiles=fixture(17.,8.)
    r=joint_support(mask,frame,policy='both',interval_policy='longest',profiles=profiles)
    assert r.derived_status=='available'
    for p,q in zip(profiles,r.profiles):
        np.testing.assert_array_equal(p.offsets_px,q.offsets_px)
        assert p.support_span_px==q.support_span_px


def test_solo_appendage_is_not_proven_body():
    mask=np.zeros((9,9),bool);mask[1:3,1:3]=True;mask[5:8,5:8]=True
    frame=reference_axes(mask,override_angle_deg=0.)
    profiles=tuple(sample_sections(mask,frame,axis_id=i,step_px=1.) for i in (1,2))
    r=joint_support(mask,frame,policy='either',interval_policy='longest',profiles=profiles)
    assert r.retained_count==mask.sum()


def test_support_failure_distinct_from_derived_failure(monkeypatch):
    import otuformer.downstream.measure.joint as module
    mask,frame,profiles=fixture()
    def bad(*a,**k):
        raise FloatingPointError('injected')
    monkeypatch.setattr(module,'sample_sections',bad)
    r=joint_support(mask,frame,policy='both',interval_policy='longest',profiles=profiles)
    assert r.support_status=='available' and sum(r.support_counts)==mask.sum()
    assert r.derived_status=='unavailable'
    monkeypatch.setattr(module,'iter_intervals_at_offsets',bad)
    r=joint_support(mask,frame,policy='both',interval_policy='longest',profiles=profiles)
    assert r.support_status=='unavailable' and r.support_counts is None


def test_successful_support_survives_zero_or_one_retained(monkeypatch):
    import otuformer.downstream.measure.joint as module
    mask,frame,profiles=fixture()
    def empty_choices(mask,frame,*,axis_id,offsets_px):
        for i in range(len(offsets_px)): yield i,np.array([[1e6,1e6+1.]])
    monkeypatch.setattr(module,'iter_intervals_at_offsets',empty_choices)
    r=joint_support(mask,frame,policy='either',interval_policy='longest',profiles=profiles)
    assert r.support_status=='available'
    assert r.retained_count==0 and sum(r.support_counts)==mask.sum()
    assert r.derived_reason=='joint_support_empty_or_degenerate'


def test_cross_axis_disagreement_maps_same_pixel():
    mask,frame,profiles=fixture(17.)
    r=joint_support(mask,frame,policy='diagnose',interval_policy='longest',profiles=profiles)
    assert r.support_counts[1] + r.support_counts[2] > 0
    assert r.retained_count==mask.sum()


def test_diagnose_available_support_not_requested_profile():
    mask,frame,profiles=fixture()
    r=joint_support(mask,frame,policy='diagnose',interval_policy='longest',profiles=profiles)
    assert (r.support_status,r.derived_status,r.derived_reason)==('available','not_requested','diagnose_only')


def test_one_retained_preserves_classification(monkeypatch):
    import otuformer.downstream.measure.joint as module
    mask=np.zeros((4,4),bool);mask[1,1:3]=True
    frame=reference_axes(mask,override_angle_deg=0.)
    profiles=tuple(sample_sections(mask,frame,axis_id=i,step_px=1.) for i in (1,2))
    # Force one exactly selected centre in each axis family.
    def unique_choice(mask,frame,*,axis_id,offsets_px):
        for i in range(len(offsets_px)):
            yield i,np.array([[-10.,10.]]) if axis_id==1 or i==0 else np.array([[1e6,1e6+1.]])
    monkeypatch.setattr(module,'iter_intervals_at_offsets',unique_choice)
    r=joint_support(mask,frame,policy='either',interval_policy='longest',profiles=profiles)
    assert r.support_status=='available' and r.retained_count==1
    assert r.derived_status=='unavailable' and sum(r.support_counts)==2
