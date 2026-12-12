"""Follow-up audit: compatibility, source proof and malformed saved evidence."""
import json
from pathlib import Path

import pytest

from tests.downstream.support.helpers import feature
from tests.support.downstream import write_downstream_fixture


def test_old_checkpoint_head_predict_workflow(tmp_path):
    import torch
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    fx=write_downstream_fixture(tmp_path/'fx')
    runner=CliRunner();trained=tmp_path/'train'
    features=['--checkpoint',str(fx['checkpoint']),'--input-images-dir',str(fx['images']),'--device','cpu','--num-workers','0']
    result=runner.invoke(app,['downstream','classify','train',*features,'--train-data',str(fx['train']),
        '--val-data',str(fx['val']),'--max-epochs','1','--out-dir',str(trained)])
    assert result.exit_code==0,result.output
    path=trained/'head.pth';payload=torch.load(path,weights_only=True)
    payload['feature_identity'].pop('legacy_branch_aliases',None)
    payload['feature_identity']['branch']='teacher'
    torch.save(payload,path)
    result=runner.invoke(app,['downstream','classify','predict',*features,'--head',str(path),
        '--input-data',str(fx['test']),'--out-dir',str(tmp_path/'predict')])
    assert result.exit_code==0,result.output
    assert (tmp_path/'predict'/'predictions.csv').is_file()


def test_old_checkpoint_head_branch_alias_requires_layout_proof(tmp_path):
    import torch
    from otuformer.downstream.classify.features import prepare_encoder
    from otuformer.downstream.classify.head import load_head, FeatureIdentityMismatch, HEAD_FORMAT_VERSION
    fx=write_downstream_fixture(tmp_path/'fx')
    identity=prepare_encoder(fx['checkpoint'],branch='teacher',eval_transform='center-crop',model_name='vit_tiny_patch16_224',image_size=None)[-1].as_record()
    old={k:v for k,v in identity.items() if k!='legacy_branch_aliases'}
    old['branch']='teacher'
    path=tmp_path/'old-head.pth'
    torch.save(dict(format_version=HEAD_FORMAT_VERSION,classes=['A','B'],linear={'weight':torch.zeros(2,identity['width']),'bias':torch.zeros(2)},feature_identity=old,settings={},validation={}),path)
    head=load_head(path,feature_identity=identity)
    assert head.feature_identity['branch']=='teacher'
    from otuformer.downstream.classify.rejection import _require_same
    _require_same('feature',old,identity)
    no_proof={k:v for k,v in identity.items() if k!='legacy_branch_aliases'}
    with pytest.raises(FeatureIdentityMismatch):load_head(path,feature_identity=no_proof)
from otuformer.downstream.classify.data import load_feature_table, load_feature_tables


@pytest.mark.parametrize('policy', [
    {'method':'max-softmax','policy':'numeric','threshold':2.},
    {'method':'max-softmax','policy':'mystery','threshold':.5},
    {'method':'gallery-cosine','policy':'numeric','threshold':.5},
    {'method':'max-softmax','policy':'reject_all','threshold':.5},
    {'method':'max-softmax','policy':'numeric','threshold':True},
])
def test_calibration_loader_rejects_invalid_policy(tmp_path, policy):
    from otuformer.downstream.classify.commands import _calibration_artifact
    path=tmp_path/'calibration.json'
    path.write_text(json.dumps({'method':'max-softmax','policy':policy}))
    with pytest.raises(ValueError):_calibration_artifact(path)


def test_bad_calibration_policy_rejected_before_overwrite(tmp_path):
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    calibration=tmp_path/'bad.json'
    calibration.write_text(json.dumps({'method':'max-softmax','policy':{'method':'max-softmax','policy':'numeric','threshold':2.}}))
    fx=write_downstream_fixture(tmp_path/'fx')
    runner=CliRunner()
    trained=tmp_path/'train'
    result=runner.invoke(app,['downstream','classify','train','--embeddings',str(fx['train_features']),
        '--embeddings',str(fx['val_features']),'--feature-id','f','--train-data',str(fx['train']),
        '--val-data',str(fx['val']),'--max-epochs','1','--out-dir',str(trained)])
    assert result.exit_code==0,result.output
    out=tmp_path/'out';out.mkdir();(out/'keep').write_bytes(b'unchanged')
    result=runner.invoke(app,['downstream','classify','predict','--head',str(trained/'head.pth'),
        '--embeddings',str(fx['test_features']),'--feature-id','f','--input-data',str(fx['test']),
        '--calibration',str(calibration),'--out-dir',str(out),'--overwrite'])
    assert result.exit_code==2 and 'threshold' in result.output
    assert (out/'keep').read_bytes()==b'unchanged'


def test_candidate_first_must_match_prediction():
    from otuformer.downstream.classify.evaluation import _candidate_lists, EvaluationError
    with pytest.raises(EvaluationError,match='candidate'):
        _candidate_lists(Path('unused.csv'),[{'candidate':'A','top5':'["B"]','candidate_encoding':'json'}])


def test_rejected_final_label_cannot_claim_class():
    from otuformer.downstream.classify.evaluation import _rejection_metrics, EvaluationError
    row=dict(sample_id='a',candidate='A',accepted='false',final_label='A',method='max-softmax',policy='numeric',max_softmax=.1,
             threshold_policy=json.dumps({'method':'max-softmax','policy':'numeric','threshold':.5}))
    with pytest.raises(EvaluationError,match='final_label'):_rejection_metrics([row],{'a':'A'},{'A'})


def test_missing_val_role_does_not_hide_known_training_overlap(tmp_path):
    from types import SimpleNamespace
    from otuformer.downstream.classify.commands import _role_reuse_checks
    from otuformer.downstream.classify.data import Selection
    head=SimpleNamespace(fit_roles={'train':{'ids':['a'],'rows':1}})
    known=Selection(tmp_path/'known','known',('a',),{'a':'A'},'id','',1)
    with pytest.raises(ValueError,match='overlaps'):_role_reuse_checks(head,known,None)


@pytest.mark.parametrize('role', [ {'ids':[],'rows':1}, {'ids':['x','x'],'rows':2}, {'ids':['x'],'rows':2}, {'ids':[''],'rows':1} ])
def test_invalid_prior_inventory_cannot_verify_independence(tmp_path, role):
    from otuformer.downstream.classify.commands import _held_out_check
    from otuformer.downstream.classify.data import Selection
    sel=Selection(tmp_path/'truth','truth',('t',),{'t':'A'},'id','',1)
    report=_held_out_check([('truth',sel)],{'head:train':role,'head:val':{'ids':['v'],'rows':1}},[])
    assert report['independence']=='unverified'


def test_truncated_single_species_retrieval_does_not_copy_reference_sets():
    import tracemalloc
    from otuformer.downstream.classify.evaluation import _retrieval_metrics
    gallery=[f'g{i}' for i in range(1500)]
    labels=dict.fromkeys(gallery,'A')
    truth={f'q{i}':'A' for i in range(1500)}
    ranking={query:[(1,'g0',1.)] for query in truth}
    tracemalloc.start()
    try:
        metrics,*_=_retrieval_metrics(ranking,truth,labels,gallery,depths=[1],complete=False)
        _,peak=tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert metrics['hit@1']==1
    assert peak<12_000_000  # Per-query copies of 1,500-element sets exceed 90 MB.


def alter_record(path, **fields):
    sidecar = path.parent / 'run_provenance.json'
    record = json.loads(sidecar.read_text())
    record['effective'].update(fields)
    sidecar.write_text(json.dumps(record))


def test_extract_selected_layers_are_distinct_sources(tmp_path):
    a = feature(tmp_path/'a/features.csv', 'a', 'aaa')
    b = feature(tmp_path/'b/features.csv', 'b', 'aaa')
    chain = {'token_mode':'cls', 'ops':['selected_complete_block','backbone_final_norm','cls_token_index_0']}
    alter_record(a, feature_layer='blocks.4', feature_chain=chain)
    alter_record(b, feature_layer='blocks.5', feature_chain=chain)
    with pytest.raises(ValueError, match='feature_layer'):
        load_feature_tables([a,b])


@pytest.mark.parametrize('fields', [
    {'feature_output':'attention_pooled_patch_tokens', 'feature_chain':{'token_mode':'attention-pool','ops':['attention_pool_forward']}},
    {'feature_chain':{'token_mode':'patch-topk','ops':['flatten','standard_scaler','pca']}, 'patch_topk_pca':{'mode':'fit_transform'}},
])
def test_unbound_learned_transform_cannot_be_verified(tmp_path, fields):
    p = feature(tmp_path/'features.csv', 'a', 'aaa')
    alter_record(p, **fields)
    assert load_feature_table(p).identity['source_verification'] == 'user_declared_unverified'


def test_feature_settings_expose_source_verification(tmp_path):
    from otuformer.downstream.classify.context import load_features
    from otuformer.downstream.classify.data import Selection
    p=feature(tmp_path/'features.csv', 'a', 'aaa')
    sel=Selection(tmp_path/'sel','query',('a',),{},'id','',1)
    _, settings=load_features({'embeddings':[p],'feature_id':'f'},role_selection=sel)
    assert settings['feature_identity']['source_verification']=='verified'


def test_old_csv_snapshot_requires_branch_but_retains_original_binding(tmp_path):
    import torch
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    fx=write_downstream_fixture(tmp_path/'fx')
    source=tmp_path/'source'
    runner=CliRunner()
    args=['downstream','classify','train','--embeddings',str(fx['train_features']),
          '--embeddings',str(fx['val_features']),'--feature-id','fx','--train-data',str(fx['train']),
          '--val-data',str(fx['val'])]
    result=runner.invoke(app,[*args,'--max-epochs','2','--out-dir',str(source)])
    assert result.exit_code==0,result.output
    latest=source/'head_latest.pth'
    payload=torch.load(latest,weights_only=True)
    for key in ('source','source_verification','legacy_branch_aliases'):
        payload['binding']['feature_identity'].pop(key,None)
    torch.save(payload,latest)
    (source/'training_run.json').write_text(json.dumps({'run_id':payload['run_id']}))
    before={p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    result=runner.invoke(app,[*args,'--resume',str(latest),'--max-epochs','3','--out-dir',str(source)])
    assert result.exit_code==2 and 'latest' in result.output
    assert before=={p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()}
    result=runner.invoke(app,[*args,'--resume',str(latest),'--max-epochs','3','--out-dir',str(tmp_path/'branch')])
    assert result.exit_code==0,result.output
    altered={**payload['binding'], 'classes':['bad']}
    from otuformer.downstream.classify.snapshots import _compatible_binding
    assert not _compatible_binding(altered,payload['binding'])


def test_source_sidecar_symlink_hops_are_protected_before_overwrite(tmp_path):
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    fx=write_downstream_fixture(tmp_path/'fx')
    out=tmp_path/'out';out.mkdir()
    target=out/'source.json';target.write_text('{}')
    middle=out/'middle.json';middle.symlink_to(target)
    sidecar=fx['train_features'].parent/'run_provenance.json';sidecar.symlink_to(middle)
    result=CliRunner().invoke(app,['downstream','classify','train','--embeddings',str(fx['train_features']),
        '--embeddings',str(fx['val_features']),'--feature-id','fx','--train-data',str(fx['train']),
        '--val-data',str(fx['val']),'--max-epochs','1','--out-dir',str(out),'--overwrite'])
    assert result.exit_code==2,result.output
    assert target.read_text()=='{}' and middle.is_symlink()
    assert any(message in result.output for message in ('protected input','holds the input','is reached through'))
