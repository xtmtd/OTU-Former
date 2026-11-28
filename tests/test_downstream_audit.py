"""Regression checks for the downstream artifact and independence audit."""
import hashlib
import json
from pathlib import Path

import pytest

from otuformer.downstream.classify.data import load_feature_table, load_feature_tables


def feature(path, sample, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'id,dim_0,dim_1\n{sample},1,2\n')
    checkpoint = hashlib.sha256(checkpoint.encode()).hexdigest()
    record = {'command': 'extract', 'artifacts': [{'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}],
              'effective': {'checkpoint': {'source_key': 'teacher', 'model_name': 'tiny'}, 'input_size': 224,
                            'preprocessing': {'eval_transform': 'center-crop'}, 'feature_output': 'backbone_cls_token',
                            'input_normalization': {'mean': [0.5], 'std': [0.5]},
                            'vector_normalization': {'status': 'none'}, 'feature_chain': {'token_mode': 'cls', 'ops': ['cls_token_index_0'], 'input_dim': 2, 'output_dim': 2},
                            'backbone_output_norm': {'status': 'applied'}},
              'requested': {'checkpoint': 'ssl.pth'}, 'used_files': [{'path': 'ssl.pth', 'sha256': checkpoint}]}
    (path.parent / 'run_provenance.json').write_text(json.dumps(record))
    return path


def test_authenticated_feature_sources_conflict(tmp_path):
    a = feature(tmp_path/'a/features.csv', 'a', 'aaa')
    b = feature(tmp_path/'b/features.csv', 'b', 'bbb')
    with pytest.raises(ValueError, match='feature source'):
        load_feature_tables([a,b])


def test_authenticated_sources_allow_different_selection_bytes(tmp_path):
    a = feature(tmp_path/'a/features.csv', 'a', 'aaa')
    b = feature(tmp_path/'b/features.csv', 'b', 'aaa')
    table = load_feature_tables([a,b])
    assert table.identity['source_verification'] == 'verified'


def test_unbound_feature_record_is_only_user_declared(tmp_path):
    p = feature(tmp_path/'features.csv', 'a', 'aaa')
    p.write_text('id,dim_0,dim_1\na,2,1\n')
    assert load_feature_table(p).identity['source_verification'] == 'user_declared_unverified'


def test_selector_drift_during_resolution_is_rejected(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from otuformer.downstream.classify import data
    p = tmp_path / "selection.csv"
    p.write_text("id,image,label\na,a.png,alpha\n")
    monkeypatch.setattr(data, "_check_references", lambda *a: None)
    monkeypatch.setattr(data, "read_dataset", lambda *a, **k: SimpleNamespace(selector=SimpleNamespace(sha256="different")))
    with pytest.raises(ValueError, match="changed while resolving"):
        data.validate_selection(p, role="train", image_root=tmp_path)


def test_head_digest_is_of_consumed_bytes(tmp_path):
    import io
    import torch
    from otuformer.downstream.classify.head import load_head
    # The existing head fixture format is intentionally exercised through its public loader.
    from otuformer.downstream.classify.head import HEAD_FORMAT_VERSION
    payload = dict(format_version=HEAD_FORMAT_VERSION, classes=["a","b"],
                   linear={"weight":torch.zeros(2,2),"bias":torch.zeros(2)},
                   feature_identity={"width":2}, settings={}, validation={})
    stream=io.BytesIO();torch.save(payload, stream);raw=stream.getvalue()
    p=tmp_path/"head.pth";p.write_bytes(raw)
    head=load_head(p, feature_identity={"width":2})
    p.write_bytes(b"replaced")
    from otuformer.downstream.classify.commands import _head_identity
    assert _head_identity(p,head)["head_sha256"]==hashlib.sha256(raw).hexdigest()


def test_identical_vectors_cosine_is_bounded():
    import numpy as np
    from otuformer.downstream.classify.data import FeatureTable, Selection
    from otuformer.downstream.classify.neighbors import rank_gallery
    a=Selection(Path("a"),"gallery",("a",),{},"id","",1)
    b=Selection(Path("b"),"query",("b",),{},"id","",1)
    def table(ids):return FeatureTable(Path("f"),ids,np.array([[1.,1.,1.]]),3)
    ranking=rank_gallery(table(a.ids),a,table(b.ids),b)
    score=ranking.queries[0].neighbors[0].similarity
    assert score<=1


@pytest.mark.parametrize("change", [{"accepted":"nonsense"}, {"method":"gallery-cosine"}, {"threshold_policy":'{"policy":"numeric","method":"max-softmax","threshold":0.8}'}, {"max_softmax":"nan"}])
def test_rejection_rows_validate_one_operating_point(change):
    from otuformer.downstream.classify.evaluation import _rejection_metrics, EvaluationError
    policy=json.dumps({"policy":"numeric","method":"max-softmax","threshold":0.5},sort_keys=True)
    rows=[dict(sample_id="a",candidate="A",accepted="true",method="max-softmax",policy="numeric",threshold_policy=policy,max_softmax=0.9),
          dict(sample_id="b",candidate="A",accepted="false",method="max-softmax",policy="numeric",threshold_policy=policy,max_softmax=0.2)]
    rows[1].update(change)
    with pytest.raises(EvaluationError):_rejection_metrics(rows,{"a":"A","b":"U"},{"A"})


def test_cosine_only_does_not_report_auxiliary_softmax_auroc():
    from otuformer.downstream.classify.evaluation import _rejection_metrics
    policy=json.dumps({"policy":"numeric","method":"gallery-cosine","threshold":0.5})
    rows=[dict(sample_id="a",candidate="A",accepted="true",method="gallery-cosine",policy="numeric",threshold_policy=policy,max_softmax=0.9,gallery_cosine=0.9),
          dict(sample_id="b",candidate="A",accepted="false",method="gallery-cosine",policy="numeric",threshold_policy=policy,max_softmax=0.2,gallery_cosine=0.2)]
    metrics,*_= _rejection_metrics(rows,{"a":"A","b":"U"},{"A"})
    assert "auroc_max_softmax" not in metrics
    assert "auroc_gallery_cosine" in metrics


def test_candidate_labels_round_trip_delimiters():
    import numpy as np
    from otuformer.downstream.classify.commands import _top_labels
    from otuformer.downstream.classify.evaluation import _candidate_lists
    encoded = _top_labels(["A|B", "C"], np.array([[0.9,0.1]]),0)
    assert _candidate_lists(Path("unused.csv"), [{"top5":encoded,"candidate_encoding":"json"}]) == [["A|B","C"]]


@pytest.mark.parametrize("role", ["query", "gallery"])
def test_retrieval_evaluation_requires_every_label(tmp_path, role):
    from otuformer.downstream.classify.data import Selection
    from otuformer.downstream.classify.evaluation import _evaluate_ranking, EvaluationError
    query=Selection(tmp_path/"q", "query", ("q1","q2"), {"q1":"A","q2":"A"}, "id","",2)
    gallery=Selection(tmp_path/"g", "gallery", ("g1","g2"), {"g1":"A","g2":"B"}, "id","",2)
    (query if role=="query" else gallery).labels.pop("q2" if role=="query" else "g2")
    rows=[{"query_id":q,"gallery_id":g,"rank":str(i+1),"similarity":1-i*.1} for q in query.ids for i,g in enumerate(gallery.ids)]
    with pytest.raises(EvaluationError, match="label"):
        _evaluate_ranking("ranking",rows,query,gallery,tmp_path/"ranking.csv")


def test_retrieval_reports_per_depth_species_denominators(tmp_path):
    from otuformer.downstream.classify.evaluation import _evaluate_ranking
    from otuformer.downstream.classify.data import Selection
    q=Selection(tmp_path/"q","query",("q1","q2"),{"q1":"A","q2":"U"},"id","",2)
    g=Selection(tmp_path/"g","gallery",("g1","g2"),{"g1":"A","g2":"B"},"id","",2)
    rows=[dict(query_id=qid,gallery_id=gid,rank=i+1,similarity=1-i*.1) for qid in q.ids for i,gid in enumerate(g.ids)]
    result=_evaluate_ranking("ranking",rows,q,g,tmp_path/"ranking.csv")
    a=next(row for row in result["per_species"] if row["label"]=="A")
    u=next(row for row in result["per_species"] if row["label"]=="U")
    assert a["mean_AP@1"]==1
    assert a["eligible_queries@2"]==1
    assert u["queries"]==1 and u["eligible_queries@1"]==0
    assert result["metrics"]["species_equal_recall@1"]==1


def test_head_rejects_conflicting_authenticated_source(tmp_path):
    import torch
    from otuformer.downstream.classify.head import HEAD_FORMAT_VERSION, load_head
    p=tmp_path/"head.pth"
    torch.save(dict(format_version=HEAD_FORMAT_VERSION, classes=["A","B"],
                    linear={"weight":torch.zeros(2,2),"bias":torch.zeros(2)},
                    feature_identity={"width":2,"mode":"embedding_csv","feature_id":"f","source":{"checkpoint_sha256":"aaa"}},
                    settings={},validation={}),p)
    with pytest.raises(ValueError,match="feature source"):
        load_head(p,feature_identity={"width":2,"mode":"embedding_csv","feature_id":"f","source":{"checkpoint_sha256":"bbb"}})


def test_legacy_pipe_label_ambiguity_is_unavailable():
    from otuformer.downstream.classify.evaluation import _candidate_lists
    assert _candidate_lists(Path("unused.csv"),[{"candidate":"A|B","top5":"A|B|C"}]) is None


def test_rejection_rejects_out_of_range_threshold():
    from otuformer.downstream.classify.evaluation import _rejection_metrics,EvaluationError
    rows=[dict(sample_id="a",candidate="A",accepted="false",method="max-softmax",policy="numeric",max_softmax=.9,
               threshold_policy=json.dumps({"method":"max-softmax","policy":"numeric","threshold":2.}))]
    with pytest.raises(EvaluationError):_rejection_metrics(rows,{"a":"A"},{"A"})


def test_invalid_rejection_boolean_rejected_without_inventory(tmp_path):
    from otuformer.downstream.classify.data import Selection
    from otuformer.downstream.classify.evaluation import _evaluate_classification,EvaluationError
    truth=Selection(tmp_path/"truth","truth",("a",),{"a":"A"},"id","",1)
    rows=[dict(sample_id="a",candidate="A",accepted="nonsense",method="max-softmax",policy="numeric",max_softmax=.9,
               threshold_policy=json.dumps({"method":"max-softmax","policy":"numeric","threshold":.5}))]
    with pytest.raises(EvaluationError):_evaluate_classification("with_rejection",rows,truth,tmp_path/"predictions.csv")
