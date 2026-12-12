"""Integration keeps original fields and transports verified bounded support spools."""
import json
import hashlib
import numpy as np
import pytest
from tests.downstream.measure.support.helpers import mask_run, run, two_mask_dir, read_csv
from otuformer.downstream.measure.records import MeasureOptions
from otuformer.downstream.measure.inputs import prepare_measure, MeasureInputError


def test_joint_diagnose_and_derived_export(tmp_path):
    masks=two_mask_dir(tmp_path)
    for policy in ['diagnose','either','both']:
        prepared=mask_run(tmp_path,masks,policy,cpus=1,save_sections=True,
                          section_cross_axis_policy=policy,filter_low_valley_ratio=.3)
        outcome=run(prepared)
        assert outcome.exit_code==0
        rows=read_csv(prepared.options.out_dir/'metrics.csv')
        assert all(r['joint_support_status']=='available' for r in rows)
        assert rows[0]['joint_derived_status']==('not_requested' if policy=='diagnose' else 'available')
        support=[json.loads(x) for x in (prepared.options.out_dir/'joint_support.jsonl').read_text().splitlines()]
        assert len(support)==2 and support[0]['runs']
        assert support[0]['support_counts']==[32,0,0,0]
        assert not list((prepared.options.out_dir/'.joint-spools').glob('*'))
        joint=read_csv(prepared.options.out_dir/'joint_sections.csv')
        assert bool(joint)==(policy!='diagnose')
        for record in map(json.loads,(prepared.options.out_dir/'tail_runs.jsonl').read_text().splitlines()):
            table=read_csv(prepared.options.out_dir/('sections.csv' if record['source']=='original' else 'joint_sections.csv'))
            selected=[r for r in table if r['object_key']==record['object_key'] and int(r['axis_id'])==record['axis_id']]
            for name,runs in record['runs'].items():
                actual={i for first,last,_,_ in runs for i in range(first,last+1)}
                expected={int(r['section_index']) for r in selected if r[record['side']+'_'+name] in ('True','true','1')}
                assert actual==expected


def test_outer_span_compatibility_and_ratios(tmp_path):
    masks=two_mask_dir(tmp_path)
    for mode in ['either','both']:
        with pytest.raises(MeasureInputError):
            prepare_measure(MeasureOptions(mask_dir=masks,out_dir=tmp_path/mode,
                section_interval_policy='outer-span',section_cross_axis_policy=mode))
    for ratio in [0,1,float('nan')]:
        with pytest.raises(MeasureInputError):
            prepare_measure(MeasureOptions(mask_dir=masks,out_dir=tmp_path/'invalid',filter_high_valley_ratio=ratio))


def test_worker_compacts_pixel_maps_and_tail_candidate_runs(tmp_path,monkeypatch):
    from otuformer.downstream.measure import runtime
    from dataclasses import replace
    from otuformer.downstream.measure.diagnostics import tail_runs, aggregate_evidence
    from tests.downstream.measure.support.helpers import profile_of
    from otuformer.downstream.measure.filtering import filter_profile, screen_profile, _combine_tail
    import otuformer.downstream.measure.filtering as filtering
    masks=two_mask_dir(tmp_path)
    prepared=mask_run(tmp_path,masks,'compact',cpus=1)
    image=runtime.measure_image(prepared.jobs[0],prepared.options)
    assert all(o.joint.support_codes is None and o.joint.support_spool is None for o in image.objects)
    p=profile_of(np.arange(40.)+2,support_span=40)
    mask=np.zeros(40,bool);mask[:2]=True
    tail=_combine_tail(p,'low',{'cutoff':5.,'mask':mask},None,{})
    _,disabled=filtering.tail_decisions(p,low_ratio=None,high_ratio=None)
    monkeypatch.setattr(filtering,'tail_decisions',lambda *a,**k:(tail,disabled))
    f=filter_profile(p,mode='none',window_fraction=.1,mad_multiplier=3.,max_excursion_fraction=.05)
    screen=screen_profile(p,f,low_ratio=.3,high_ratio=None)
    result=replace(image.objects[0],profiles=(p,),screens=(screen,),joint=None,joint_screens=())
    record=next(tail_runs(result))
    assert record['runs']['primary_candidate']==[[0,1,0.,1.]]
    assert record['runs']['candidate']==record['runs']['primary_candidate']
    assert record['runs']['check_candidate']==record['runs']['excluded']==[]
    evidence=aggregate_evidence(result)
    assert 'runs' not in json.dumps(evidence)


def test_joint_docs_cover_live_options_and_outputs():
    from pathlib import Path
    from otuformer.cli_schema import export_cli_schema
    # Live schema is the source of option names, not a second count constant.
    schema=export_cli_schema('downstream measure')
    parameters={p['name'] for p in schema['commands']['downstream measure']['parameters']}
    expected={'section_cross_axis_policy','filter_low_valley_ratio','filter_high_valley_ratio'}
    assert expected <= parameters
    for language in ('', '.cn'):
        text=Path(f'docs/commands/downstream-measure{language}.md').read_text()
        for option in expected:assert '--'+option.replace('_','-') in text
        for artifact in ('diagnostics.png','joint_support.jsonl','tail_runs.jsonl'):assert artifact in text
    for name in ('README.md','README.cn.md'):
        assert 'downstream measure' in Path(name).read_text()
    for name in ('SKILL.md','references/workflow.md','references/troubleshooting.md','references/dialog-templates.md','references/teaching-playbook.md'):
        text=Path('skills/otuformer-workflow',name).read_text()
        assert 'diagnos' in text.lower()


def test_real_density_provenance_and_serial_spawn_identity(tmp_path):
    import numpy as np
    from tests.downstream.measure.support.fixtures import write_mask
    masks=tmp_path/'density-masks'
    mask=np.zeros((100,70),np.uint8);mask[10:90,20:50]=255
    mask[1:10,34:36]=255;mask[90:99,34:36]=255
    write_mask(masks/'a.png',mask);write_mask(masks/'b.png',mask)
    results=[]
    for cpus in (1,2):
        prepared=mask_run(tmp_path,masks,f'cpus-{cpus}',mask_kind='binary',cpus=cpus,
            save_sections=True,filter_low_valley_ratio=.3,filter_high_valley_ratio=.3,
            section_cross_axis_policy='both')
        outcome=run(prepared)
        assert outcome.exit_code==0
        evidence=outcome.record['diagnostics']['section_diagnostics']
        assert any(a['low_density'].get('primary') for e in evidence for a in e['sources']['original'])
        results.append((prepared,outcome))
    for name in ('metrics.csv','sections.csv','joint_sections.csv','joint_intervals.jsonl','joint_support.jsonl','tail_runs.jsonl'):
        assert (results[0][0].options.out_dir/name).read_bytes()==(results[1][0].options.out_dir/name).read_bytes()


def test_final_hash_is_bounded(tmp_path,monkeypatch):
    from otuformer.downstream.measure.artifacts import _artifact_entry
    p=tmp_path/'large.jsonl';data=b'1234567890\n'*200000;p.write_bytes(data)
    from pathlib import Path
    monkeypatch.setattr(Path,'read_bytes',lambda *a: (_ for _ in ()).throw(AssertionError('whole file read')))
    entry=_artifact_entry(tmp_path,p)
    assert entry['bytes']==len(data) and entry['sha256']==hashlib.sha256(data).hexdigest()
