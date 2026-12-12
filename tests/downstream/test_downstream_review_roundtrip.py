"""Regression checks for producer/consumer agreement and evidence composition."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize('rejection', [False, True])
def test_predict_roundtrip_preserves_sub_softmax_logit_order(tmp_path, rejection):
    from otuformer.downstream.classify.commands import run_predict
    from otuformer.downstream.classify.data import FeatureTable, Selection
    from otuformer.downstream.classify.head import LinearHead
    from otuformer.downstream.classify.evaluation import evaluate_artifact
    sel=Selection(tmp_path/'selection.csv','input',('x',),{'x':'B'},'id','digest',1)
    table=FeatureTable(tmp_path/'features.csv',('x',),np.array([[1.]]),1)
    head=LinearHead(('A','B'),np.array([[0.],[1e-17]]),np.zeros(2),{'width':1},{},{})
    values={'head':tmp_path/'head.pth','embeddings':[table.path],'feature_id':'f','input_data':sel.path,
            '_head':head,'_prepared_roles':{'input_data':sel},'_prepared_feature_table':table}
    if rejection:
        values['reject_max_softmax']=.4
    run_predict(values,tmp_path)
    result=evaluate_artifact(tmp_path/'predictions.csv',truth=sel)
    assert result['metrics']['top1_accuracy']==result['metrics']['top5_accuracy']==1


def test_legacy_knn_evidence_restores_unique_candidates(tmp_path):
    from otuformer.downstream.classify.evaluation import _candidate_lists
    with (tmp_path/'evidence.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['query_id','label','candidate_rank'])
        writer.writeheader()
        writer.writerows([{'query_id':'q','label':'A','candidate_rank':1}]*5+[
            {'query_id':'q','label':'B','candidate_rank':2}])
    rows=[{'sample_id':'q','predicted':'A'}]
    candidates=_candidate_lists(tmp_path/'predictions.csv',rows)
    assert candidates==[['A','B']]
    from otuformer.downstream.classify.evaluation import _top5
    assert _top5(rows,{'q':'B'},candidates)[0]==1


def test_legacy_knn_conflicting_candidate_rank_is_rejected(tmp_path):
    from otuformer.downstream.classify.evaluation import _candidate_lists,EvaluationError
    (tmp_path/'evidence.csv').write_text('query_id,label,candidate_rank\nq,A,1\nq,B,1\n')
    with pytest.raises(EvaluationError,match='candidate rank'):
        _candidate_lists(tmp_path/'predictions.csv',[{'sample_id':'q','predicted':'A'}])


@pytest.mark.parametrize('same_classes', [False, True])
def test_conflicting_class_inventories_are_rejected(tmp_path, same_classes):
    from otuformer.downstream.classify.evaluation import _recorded_classes,EvaluationError
    (tmp_path/'summary.json').write_text(json.dumps({'classes':['A','B'] if same_classes else ['A','B','U'],'head_identity':{'sha':'other'}}))
    (tmp_path/'run_provenance.json').write_text(json.dumps({'status':'completed','task_head':{'class_order':['A','B'],'identity':{'sha':'real'}}}))
    with pytest.raises(EvaluationError,match='inventory|inventories'):_recorded_classes(tmp_path/'predictions.csv')


def test_unknown_current_csv_cannot_hide_head_calibration_conflict(tmp_path):
    import torch
    from tests.support.downstream import write_downstream_fixture
    from otuformer.downstream.classify.operations import prepare
    from otuformer.downstream.classify.head import HEAD_FORMAT_VERSION
    from otuformer.downstream.classify.data import load_feature_tables,validate_selection
    from otuformer.downstream.classify.context import gallery_identity
    fx=write_downstream_fixture(tmp_path/'fx')
    table=load_feature_tables([fx['train_features'],fx['test_features']])
    gallery=validate_selection(fx['train'],role='gallery')
    identity={'mode':'embedding_csv','feature_id':'f','width':table.dimensions}
    head=tmp_path/'head.pth'
    torch.save(dict(format_version=HEAD_FORMAT_VERSION,classes=['alpha','beta'],
        linear={'weight':torch.zeros(2,table.dimensions),'bias':torch.zeros(2)},
        feature_identity={**identity,'source':{'checkpoint_sha256':'A'}},settings={},validation={}),head)
    calibration=tmp_path/'calibration.json'
    calibration.write_text(json.dumps({'method':'gallery-cosine','policy':{'method':'gallery-cosine','policy':'numeric','threshold':.5},
        'feature_identity':{**identity,'source':{'checkpoint_sha256':'B'}},'gallery_identity':gallery_identity(table,gallery),
        'scoring_algorithm':'exact-cosine'}))
    with pytest.raises(ValueError,match='feature source'):
        prepare('predict',{'head':head,'embeddings':[fx['train_features'],fx['test_features']],
            'feature_id':'f','input_data':fx['test'],'gallery_data':fx['train'],'calibration':calibration})


@pytest.mark.parametrize('field,value', [('source_key',None),('model_name',''),('input_size',None),
    ('input_size',True),('feature_chain',{}),('feature_chain',{'ops':None}),
    ('preprocessing',{}),('input_normalization',{'mean':[],'std':[]})])
def test_null_extract_fields_cannot_verify_source(tmp_path,field,value):
    from tests.downstream.support.helpers import feature
    from otuformer.downstream.classify.data import load_feature_table
    path=feature(tmp_path/'features.csv','a','aaa')
    sidecar=path.parent/'run_provenance.json'
    record=json.loads(sidecar.read_text())
    target=record['effective']['checkpoint'] if field in ('source_key','model_name') else record['effective']
    target[field]=value
    sidecar.write_text(json.dumps(record))
    assert load_feature_table(path).identity['source_verification']=='user_declared_unverified'


def test_resumed_snapshot_and_head_keep_known_source(tmp_path):
    import torch
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from tests.support.downstream import write_downstream_fixture
    fx=write_downstream_fixture(tmp_path/'fx');runner=CliRunner()
    args=['downstream','classify','train','--embeddings',str(fx['train_features']),
          '--embeddings',str(fx['val_features']),'--feature-id','f','--train-data',str(fx['train']),'--val-data',str(fx['val'])]
    original=tmp_path/'train'
    result=runner.invoke(app,[*args,'--max-epochs','1','--out-dir',str(original)])
    assert result.exit_code==0,result.output
    snapshot=original/'head_latest.pth';payload=torch.load(snapshot,weights_only=True)
    payload['binding']['feature_identity']['source']={'checkpoint_sha256':'A'}
    torch.save(payload,snapshot)
    branch=tmp_path/'branch'
    result=runner.invoke(app,[*args,'--resume',str(snapshot),'--max-epochs','2','--out-dir',str(branch)])
    assert result.exit_code==0,result.output
    assert torch.load(branch/'head_latest.pth',weights_only=True)['binding']['feature_identity']['source']['checkpoint_sha256']=='A'
    assert torch.load(branch/'head.pth',weights_only=True)['feature_identity']['source']['checkpoint_sha256']=='A'
    # Attach authenticated source B without changing either consumed feature CSV.
    import hashlib
    sidecar=fx['train_features'].parent/'run_provenance.json'
    sidecar.write_text(json.dumps({'command':'extract',
        'requested':{'checkpoint':str(tmp_path/'B.pth')},
        'used_files':[{'path':str(tmp_path/'B.pth'),'sha256':'B'}],
        'effective':{'checkpoint':{'source_key':'teacher','model_name':'tiny'}},
        'artifacts':[{'path':fx[key].name,'sha256':hashlib.sha256(fx[key].read_bytes()).hexdigest()}
                     for key in ('train_features','val_features')]}))
    before={p.relative_to(branch):p.read_bytes() for p in branch.rglob('*') if p.is_file()}
    for destination in (branch,tmp_path/'conflicting-branch'):
        result=runner.invoke(app,[*args,'--resume',str(branch/'head_latest.pth'),
            '--max-epochs','3','--out-dir',str(destination)])
        assert result.exit_code==2 and 'feature source' in result.output
        assert before=={p.relative_to(branch):p.read_bytes() for p in branch.rglob('*') if p.is_file()}
    assert not (tmp_path/'conflicting-branch').exists()


def test_resume_binding_retains_known_source_facts():
    from otuformer.downstream.classify.snapshots import _merge_binding
    known={'feature_identity':{'mode':'embedding_csv','feature_id':'f','sha256':'same','width':2,'source':{'checkpoint_sha256':'A'}},'classes':['a','b']}
    unknown={'feature_identity':{k:v for k,v in known['feature_identity'].items() if k!='source'},'classes':['a','b']}
    merged=_merge_binding(known,unknown)
    assert merged['feature_identity']['source']['checkpoint_sha256']=='A'
    other={**unknown,'feature_identity':{**unknown['feature_identity'],'source':{'checkpoint_sha256':'B'}}}
    with pytest.raises(ValueError,match='feature source'):_merge_binding(merged,other)


def test_group_overlap_survives_missing_id_evidence():
    from otuformer.downstream.classify.context import overlap_report
    report=overlap_report(['test'],['specimen'],{'rows':1,'groups':['specimen'],'group_column':'specimen'},group_column='specimen')
    assert not report['verified_by_id']
    assert report['overlap_groups']==1


def test_empty_groups_cannot_verify_nonempty_role():
    from otuformer.downstream.classify.context import overlap_report
    report=overlap_report(['test'],['specimen'],{'ids':['train'],'rows':1,'groups':[],'group_column':'specimen'},group_column='specimen')
    assert not report['verified_by_group']


def test_each_distinct_policy_text_is_strictly_parsed():
    from otuformer.downstream.classify.evaluation import _rejection_metrics,EvaluationError
    rows=[dict(sample_id='a',candidate='A',accepted='true',method='max-softmax',policy='numeric',max_softmax=1.,
        threshold_policy=json.dumps({'method':'max-softmax','policy':'numeric','threshold':value})) for value in (1.,True)]
    rows[1]['sample_id']='b'
    with pytest.raises(EvaluationError):_rejection_metrics(rows,{'a':'A','b':'A'},{'A'})


def test_all_candidates_must_belong_to_inventory(tmp_path):
    from otuformer.downstream.classify.evaluation import _candidate_lists,EvaluationError
    (tmp_path/'summary.json').write_text(json.dumps({'classes':['A','B']}))
    with pytest.raises(EvaluationError,match='vocabulary'):
        _candidate_lists(tmp_path/'predictions.csv',[{'candidate':'A','top5':'["A","Z"]','candidate_encoding':'json'}])
