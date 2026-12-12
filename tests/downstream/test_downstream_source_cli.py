"""CLI artifact regressions for inherited source facts and neighbor evaluation."""
import csv
import json

import pytest
import torch
from typer.testing import CliRunner

from tests.support.downstream import write_downstream_fixture
from otuformer.cli.main import app


@pytest.mark.parametrize('method', ['max-softmax', 'gallery-cosine', 'both'])
def test_calibrate_publishes_inherited_head_source(tmp_path, method):
    fx = write_downstream_fixture(tmp_path/'fx')
    runner = CliRunner()
    features = ['--embeddings',str(fx['train_features']),'--embeddings',str(fx['val_features']),
                '--embeddings',str(fx['test_features']),'--feature-id','f']
    train = tmp_path/'train'
    result = runner.invoke(app,['downstream','classify','train',*features,'--train-data',str(fx['train']),
        '--val-data',str(fx['val']),'--max-epochs','1','--out-dir',str(train)])
    assert result.exit_code == 0, result.output
    head = train/'head.pth'
    payload = torch.load(head,weights_only=True)
    payload['feature_identity']['source'] = {'checkpoint_sha256':'A'}
    torch.save(payload,head)
    out = tmp_path/'calibrate'
    gallery = ['--gallery-data',str(fx['train'])] if method != 'max-softmax' else []
    result = runner.invoke(app,['downstream','classify','calibrate',*features,'--head',str(head),
        '--known-data',str(fx['val']),'--score-method',method,'--max-known-frr','0.1',
        *gallery,'--out-dir',str(out)])
    assert result.exit_code == 0, result.output
    artifact = json.loads((out/'calibration.json').read_text())
    record = json.loads((out/'run_provenance.json').read_text())
    assert artifact['feature_identity']['source']['checkpoint_sha256'] == 'A'
    assert record['effective']['feature']['feature_identity'] == artifact['feature_identity']
    # Cosine permits another candidate head, but never an incompatible source.
    payload['feature_identity']['source'] = {'checkpoint_sha256':'B'}
    torch.save(payload,head)
    predict = tmp_path/'predict';predict.mkdir();(predict/'keep').write_text('unchanged')
    result = runner.invoke(app,['downstream','classify','predict',*features,'--head',str(head),
        '--input-data',str(fx['test']),'--calibration',str(out/'calibration.json'),*gallery,
        '--out-dir',str(predict),'--overwrite'])
    assert result.exit_code == 2 and 'feature source' in result.output
    assert (predict/'keep').read_text() == 'unchanged'


def test_knn_to_evaluate_scores_second_unique_candidate(tmp_path):
    runner = CliRunner()
    gallery = tmp_path/'gallery.csv';gallery.write_text('id,label\ng1,A\ng2,A\ng3,A\ng4,A\ng5,A\ng6,B\n')
    query = tmp_path/'query.csv';query.write_text('id,label\nq,B\n')
    features = tmp_path/'features.csv'
    features.write_text('id,dim_0,dim_1\ng1,1,0\ng2,1,0\ng3,1,0\ng4,1,0\ng5,1,0\ng6,0,1\nq,1,0\n')
    out = tmp_path/'knn'
    result = runner.invoke(app,['downstream','classify','knn','--embeddings',str(features),'--feature-id','f',
        '--gallery-data',str(gallery),'--query-data',str(query),'--k','6','--out-dir',str(out)])
    assert result.exit_code == 0, result.output
    with (out/'predictions.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]['predicted'] == 'A'
    evaluated = tmp_path/'evaluation'
    args = ['downstream','classify','evaluate','--predictions',str(out/'predictions.csv'),
            '--gallery-data',str(gallery),'--query-data',str(query)]
    result = runner.invoke(app,[*args,'--out-dir',str(evaluated)])
    assert result.exit_code == 0, result.output
    metrics = json.loads((evaluated/'metrics.json').read_text())
    assert metrics['top1_accuracy'] == 0 and metrics['top5_accuracy'] == 1
    # Exercise the documented legacy evidence fallback with real generated evidence.
    import shutil
    shutil.rmtree(out / '.batch-resume')
    with (out/'predictions.csv').open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=['sample_id','predicted','candidates'])
        writer.writeheader();writer.writerow({key:rows[0][key] for key in writer.fieldnames})
    legacy = tmp_path/'legacy-evaluation'
    result = runner.invoke(app,[*args,'--out-dir',str(legacy)])
    assert result.exit_code == 0, result.output
    assert json.loads((legacy/'metrics.json').read_text())['top5_accuracy'] == 1
