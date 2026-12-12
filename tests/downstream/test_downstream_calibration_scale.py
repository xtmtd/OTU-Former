"""Exact calibration selection against a deliberately small exhaustive oracle."""
import numpy as np
import pytest
from otuformer.downstream.classify.rejection import calibrate_threshold


@pytest.mark.parametrize('unknown_present', [False, True])
@pytest.mark.parametrize('cap', [0., 0.25, 1.])
def test_joint_search_matches_exhaustive_ties(unknown_present, cap):
    for seed in range(8):
        rng=np.random.default_rng(seed)
        ks=rng.integers(0,5,7)/4; kc=rng.integers(-2,3,7)/2
        us=rng.integers(0,5,6)/4 if unknown_present else None
        uc=rng.integers(-2,3,6)/2 if unknown_present else None
        sm=np.unique(np.concatenate([ks,us]) if unknown_present else ks)
        cs=np.unique(np.concatenate([kc,uc]) if unknown_present else kc)
        outcomes=[]
        for i,a in enumerate(sm):
            for j,b in enumerate(cs):
                kr=int(np.sum(~((ks>=a)&(kc>=b))))
                ua=int(np.sum((us>=a)&(uc>=b))) if unknown_present else 0
                outcomes.append((i*len(cs)+j,kr,ua,(a,b)))
        outcomes.append((len(sm)*len(cs),len(ks),0,None))
        feasible=[r for r in outcomes if (r[2]/len(us) if unknown_present else r[1]/len(ks))<=cap]
        expected=min(feasible,key=lambda r:(r[1],r[2],-r[0])) if unknown_present else max(feasible,key=lambda r:r[0])
        actual=calibrate_threshold(ks, method='both', target_rate=cap, unknown_scores=us,
                                   known_softmax=ks,known_cosine=kc,unknown_softmax=us,unknown_cosine=uc)
        assert (actual.policy.rank,actual.known_rejected,actual.unknown_accepted)==expected[:3]
        assert actual.policy.pair==expected[3]
        assert actual.candidates_evaluated==len(outcomes)
        assert actual.diagnostics['feasible_candidates']==len(feasible)


def test_joint_thousand_boundaries_are_not_materialized():
    # 2,000 distinct values on both coordinates yield 4,000,001 candidates.
    scores=np.linspace(0,1,1000)
    unknown=np.linspace(.0001,.9999,1000)
    result=calibrate_threshold(scores,method='both',target_rate=.05,unknown_scores=unknown,
                               known_softmax=scores,known_cosine=scores,
                               unknown_softmax=unknown,unknown_cosine=unknown)
    assert result.candidates_evaluated==4_000_001
    assert result.unknown_accepted<=50
