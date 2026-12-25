"""Private batch recovery invariants shared by downstream consumers."""
from pathlib import Path

import pytest

from otuformer.downstream.batch_resume import BatchJournal


def journal(root, *, resume=False, binding=None):
    return BatchJournal.open(root, operation="test", binding=binding or {"ids": ["a", "b"]}, resume=resume)


def test_journal_units_and_immutable_binding(tmp_path):
    state = journal(tmp_path)
    payload = tmp_path / ".batch-resume" / "payload.json"
    payload.write_text('{"value": 1}')
    state.commit_unit("result", "a", {"score": 1}, files=[payload])
    recovered = journal(tmp_path, resume=True)
    assert recovered.read_unit("result", "a") == {"score": 1}
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="binding"):
        journal(tmp_path, resume=True, binding={"ids": ["b", "a"]})
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    payload.write_text("broken")
    assert recovered.read_unit("result", "a") is None


def test_journal_rejects_foreign_keys_and_corrupt_record_before_reuse(tmp_path):
    state = journal(tmp_path)
    with pytest.raises(ValueError, match="key"):
        state.commit_unit("result", "foreign", {}, files=[])
    state.commit_unit("result", "a", {}, files=[])
    record = state._record_path("result", "a")
    record.write_text("{")
    with pytest.raises(ValueError, match="malformed"):
        journal(tmp_path, resume=True)


def test_journal_accepts_equivalent_root_spelling_but_not_inner_symlink(tmp_path):
    actual = tmp_path / "actual"; actual.mkdir()
    alias = tmp_path / "alias"; alias.symlink_to(actual, target_is_directory=True)
    root = alias / "run"
    state = journal(root)
    payload = root / ".batch-resume/payload.json"
    payload.write_text("{}")
    state.commit_unit("result", "a", {"ok": True}, files=[payload])
    assert state.read_unit("result", "a") == {"ok": True}
    record = root / "run.json"; record.write_text("{}")
    state.commit_publication(record=record, files=[record])
    assert state.require_publication()["record"] == "run.json"
    canonical = journal(actual / "run", resume=True)
    assert canonical.read_unit("result", "a") == {"ok": True}
    linked = root / ".batch-resume/linked.json"
    linked.symlink_to(payload.resolve())
    with pytest.raises(ValueError, match="symlink"):
        state.commit_unit("result", "b", {}, files=[linked])
    with pytest.raises(ValueError, match="symlink"):
        state.commit_publication(record=linked, files=[linked])


def test_journal_refuses_pre_checksum_private_format(tmp_path):
    import json
    state = journal(tmp_path)
    path = state.directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["format"] = "downstream-batch-resume-v1"
    path.write_text(json.dumps(manifest))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="version.*new output directory"):
        journal(tmp_path, resume=True)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_journal_sources_and_publication(tmp_path):
    state = journal(tmp_path)
    state.bind_source("a", "a" * 64)
    state.bind_source("a", "a" * 64)
    with pytest.raises(ValueError, match="source"):
        state.bind_source("a", "b" * 64)
    with pytest.raises(ValueError, match="key"):
        state.bind_source("foreign", "a" * 64)
    record = tmp_path / "provenance.json"
    record.write_text("{}")
    state.commit_publication(record=record, files=[record])
    assert state.require_publication()["record_sha256"]
    state.invalidate_publication()
    with pytest.raises(ValueError, match="publication"):
        state.require_publication()


@pytest.mark.parametrize("operation", ["predict", "retrieve", "knn"])
def test_classify_cli_resume_only_scores_missing_query(tmp_path, monkeypatch, operation):
    from typer.testing import CliRunner
    from otuformer.cli.main import app
    from tests.support.downstream import write_downstream_fixture
    from otuformer.downstream.classify import recovery
    fx = write_downstream_fixture(tmp_path / "fx")
    runner = CliRunner()
    physical = tmp_path / "physical"; physical.mkdir()
    alias = tmp_path / "alias"; alias.symlink_to(physical, target_is_directory=True)
    out = alias / operation
    if operation == "predict":
        trained = tmp_path / "train"
        result = runner.invoke(app, ["downstream", "classify", "train", "--embeddings", str(fx["train_features"]), "--embeddings", str(fx["val_features"]), "--feature-id", "fx", "--train-data", str(fx["train"]), "--val-data", str(fx["val"]), "--out-dir", str(trained), "--max-epochs", "2"])
        assert result.exit_code == 0, result.output
        role_args = ["--head", str(trained / "head.pth"), "--input-data", str(fx["test"])]
    else:
        role_args = ["--gallery-data", str(fx["train"]), "--query-data", str(fx["test"])]
        if operation == "knn":
            role_args += ["--k", "2"]
    args = ["downstream", "classify", operation, "--embeddings", str(fx["test_features"]), "--embeddings", str(fx["train_features"]), "--feature-id", "fx", "--out-dir", str(out), *role_args]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, (first.output, first.exception)
    outputs = {p.name: p.read_bytes() for p in out.glob("*.csv")}
    calls = []
    original = recovery.cached
    def tracked(journal, stage, key, dependencies, compute):
        def counted():
            calls.append((stage, key))
            return compute()
        return original(journal, stage, key, dependencies, counted)
    monkeypatch.setattr(recovery, "cached", tracked)
    second = runner.invoke(app, [*args, "--resume", "--batch-size", "1"])
    assert second.exit_code == 0, (second.output, second.exception)
    assert calls == []
    assert outputs == {p.name: p.read_bytes() for p in out.glob("*.csv")}
    state = BatchJournal._load(out / ".batch-resume/manifest.json")
    journal = BatchJournal.open(out, operation=operation, binding=state["binding"], resume=True)
    stage = "logits" if operation == "predict" else "ranking"
    unit = next(p for p in (out / ".batch-resume/units").glob("*.json") if BatchJournal._load(p)["stage"] == stage)
    key = BatchJournal._load(unit)["key"]
    if operation == "retrieve":
        import json
        record = json.loads(unit.read_text())
        record["value"]["result"][0]["similarity"] = -0.875
        unit.write_text(json.dumps(record))
    else:
        unit.unlink()
    repaired = runner.invoke(app, [*args, "--resume"])
    assert repaired.exit_code == 0, (repaired.output, repaired.exception)
    assert calls == [(stage, key)]
    assert outputs == {p.name: p.read_bytes() for p in out.glob("*.csv")}
    journal.invalidate_publication()
    if operation == "predict":
        for entry in [out, out / "predictions.csv"]:
            result = runner.invoke(app, ["downstream", "classify", "evaluate", "--predictions", str(entry), "--truth-data", str(fx["test"]), "--out-dir", str(tmp_path / "evaluation")])
            assert result.exit_code == 2 and "publication" in result.output


def test_full_gallery_tie_order_survives_recovered_vote(tmp_path):
    import numpy as np
    from tests.downstream.support.helpers import selection_with, table
    from otuformer.downstream.classify.neighbors import rank_gallery, predict_knn, knn_from_ranking
    ga = selection_with(tmp_path / "ga.csv", [["g0", "A"], ["g1", "A"], ["g2", "B"]], "gallery")
    gb = selection_with(tmp_path / "gb.csv", [["g0", "B"], ["g1", "A"], ["g2", "B"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q"]], "query")
    gt = table([[-1., 0.], [1., 0.], [1., 0.]], ["g0", "g1", "g2"], tmp_path / "g")
    qt = table([[1., 0.]], ["q"], tmp_path / "q")
    ra = rank_gallery(gt, ga, qt, query, requested_k=2)
    rb = rank_gallery(gt, gb, qt, query, requested_k=2)
    assert ra == rb
    for gallery, expected in [(ga, ["A", "B"]), (gb, ["B", "A"])]:
        restored = knn_from_ranking(ra, gallery=gallery)
        assert restored == predict_knn(gt, gallery, qt, query, requested_k=2)
        assert [c.label for c in restored.predictions[0].candidates] == expected
        assert restored.predictions[0].predicted == expected[0]


def test_query_and_gallery_feature_generations_invalidate_only_dependents(tmp_path, monkeypatch):
    from tests.downstream.support.helpers import selection_with, table
    from otuformer.downstream.classify import recovery, neighbors
    gallery = selection_with(tmp_path / "g.csv", [["g1", "A"], ["g2", "B"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q1"], ["q2"]], "query")
    gt = table([[1., 0.], [0., 1.]], ["g1", "g2"], tmp_path / "g")
    qt = table([[1., 0.], [0., 1.]], ["q1", "q2"], tmp_path / "q")
    state = BatchJournal.open(tmp_path / "run", operation="retrieve", binding={"roles": {"query_data": {"ids": list(query.ids)}, "gallery_data": {"ids": list(gallery.ids)}}}, resume=False)
    values = {"_batch_resume": state}
    recovery.recovered_ranking(values, gt, gallery, qt, query, requested_k=1)
    calls = []
    original = neighbors.rank_gallery
    def counted(*args, **kwargs):
        calls.extend(args[3].ids)
        return original(*args, **kwargs)
    monkeypatch.setattr(neighbors, "rank_gallery", counted)
    qt2 = table([[0., 1.], [0., 1.]], ["q1", "q2"], tmp_path / "q")
    changed = recovery.recovered_ranking(values, gt, gallery, qt2, query, requested_k=1)
    assert calls == ["q1"] and changed.queries[0].neighbors[0].sample_id == "g2"
    calls.clear()
    gt2 = table([[0., 1.], [1., 0.]], ["g1", "g2"], tmp_path / "g")
    changed = recovery.recovered_ranking(values, gt2, gallery, qt2, query, requested_k=1)
    assert calls == ["q1", "q2"]
    assert all(q.neighbors[0].sample_id == "g1" for q in changed.queries)
    calls.clear()
    recovery.recovered_ranking(values, gt2, gallery, qt2, query, requested_k=1)
    assert calls == []


@pytest.mark.parametrize("method", ["gallery-cosine", "both"])
def test_saved_calibration_rejects_changed_feature_repair_without_live_writes(tmp_path, monkeypatch, method):
    from typer.testing import CliRunner
    from tests.support.downstream import write_downstream_fixture
    from otuformer.cli.main import app
    from otuformer.downstream.classify import recovery
    from dataclasses import replace
    fx = write_downstream_fixture(tmp_path / "fx")
    runner = CliRunner()
    feature_args = ["--checkpoint", str(fx["checkpoint"]), "--input-images-dir", str(fx["images"]), "--num-workers", "0", "--device", "cpu", "--batch-size", "3"]
    trained = tmp_path / "trained"
    result = runner.invoke(app, ["downstream", "classify", "train", *feature_args, "--train-data", str(fx["train"]), "--val-data", str(fx["val"]), "--max-epochs", "1", "--out-dir", str(trained)])
    assert result.exit_code == 0, (result.output, result.exception)
    calibration = tmp_path / "calibration"
    result = runner.invoke(app, ["downstream", "classify", "calibrate", *feature_args, "--head", str(trained / "head.pth"), "--known-data", str(fx["val"]), "--gallery-data", str(fx["train"]), "--score-method", method, "--max-known-frr", "0.2", "--out-dir", str(calibration)])
    assert result.exit_code == 0, (result.output, result.exception)
    output = tmp_path / "predict"
    args = ["downstream", "classify", "predict", *feature_args, "--head", str(trained / "head.pth"), "--input-data", str(fx["test"]), "--gallery-data", str(fx["train"]), "--calibration", str(calibration / "calibration.json"), "--out-dir", str(output)]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, (first.output, first.exception)
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    original = recovery.load_feature_rows
    def changed(values, selection, journal, **kwargs):
        table, settings = original(values, selection, journal, **kwargs)
        if selection.role == "gallery":
            matrix = table.matrix.copy(); matrix[0] += 0.25
            table = replace(table, matrix=matrix)
        return table, settings
    monkeypatch.setattr(recovery, "load_feature_rows", changed)
    refused = runner.invoke(app, [*args, "--resume"])
    assert refused.exit_code == 2, (refused.output, refused.exception)
    assert "gallery" in refused.output.lower()
    assert before == {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}


def test_checkpoint_resume_does_not_reencode_healthy_feature_rows(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from tests.support.downstream import write_downstream_fixture
    from otuformer.cli.main import app
    from otuformer.downstream.classify import features
    fx = write_downstream_fixture(tmp_path / "fx")
    args = ["downstream", "classify", "retrieve", "--checkpoint", str(fx["checkpoint"]), "--input-images-dir", str(fx["images"]),
            "--gallery-data", str(fx["train"]), "--query-data", str(fx["test"]), "--num-workers", "0", "--device", "cpu", "--batch-size", "2", "--out-dir", str(tmp_path / "run")]
    runner = CliRunner()
    first = runner.invoke(app, args)
    assert first.exit_code == 0, (first.output, first.exception)
    calls = []
    original = features.extract_final_cls
    def counted(checkpoint, selection, **kwargs):
        calls.extend(selection.ids)
        return original(checkpoint, selection, **kwargs)
    monkeypatch.setattr(features, "extract_final_cls", counted)
    # context imports the extractor directly.
    from otuformer.downstream.classify import context
    monkeypatch.setattr(context, "extract_final_cls", counted)
    second = runner.invoke(app, [*args, "--resume", "--batch-size", "1"])
    assert second.exit_code == 0, (second.output, second.exception)
    assert calls == []
    state = tmp_path / "run/.batch-resume"
    payload = next((state / "payloads").glob("*.npy"))
    payload.unlink()
    repaired = runner.invoke(app, [*args, "--resume", "--batch-size", "1"])
    assert repaired.exit_code == 0, (repaired.output, repaired.exception)
    assert len(calls) == 1


def test_five_row_single_shape_scoring_repairs_one_without_encoding(tmp_path):
    import numpy as np
    from otuformer.downstream.classify.recovery import cached_logits
    from tests.downstream.support.helpers import selection_with, table
    selection = selection_with(tmp_path / "q.csv", [[f"q{i}"] for i in range(5)], "query")
    features = table([[1., 0.]] * 5, list(selection.ids), tmp_path / "features")
    state = BatchJournal.open(tmp_path / "run", operation="predict", binding={"roles": {"query_data": {"ids": list(selection.ids)}}}, resume=False)
    class ShapeSensitiveHead:
        classes = ("A", "B")
        calls = []
        def logits(self, values):
            self.calls.append(values.shape)
            # A batch-sensitive near-tie backend must always see one row.
            return np.tile([0., np.nextafter(0., 1.)] if len(values) == 1 else [np.nextafter(0., 1.), 0.], (len(values), 1))
    head = ShapeSensitiveHead()
    original = cached_logits({"_batch_resume": state}, head, features, selection)
    assert head.calls == [(1, 2)] * 5
    assert np.argmax(original, axis=1).tolist() == [1] * 5
    state.invalidate_unit("logits", "q2")
    head.calls.clear()
    repaired = cached_logits({"_batch_resume": state}, head, features, selection)
    assert head.calls == [(1, 2)]
    np.testing.assert_array_equal(repaired, original)


def test_retrieval_interrupt_commits_queries_before_final_tables(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from tests.support.downstream import write_downstream_fixture
    from otuformer.cli.main import app
    from otuformer.downstream.classify import recovery
    fx = write_downstream_fixture(tmp_path / "fx")
    out = tmp_path / "retrieve"
    args = ["downstream", "classify", "retrieve", "--embeddings", str(fx["train_features"]), "--embeddings", str(fx["test_features"]),
            "--feature-id", "fx", "--gallery-data", str(fx["train"]), "--query-data", str(fx["test"]), "--out-dir", str(out)]
    runner = CliRunner()
    original = recovery.cached
    completed = []
    def interrupted(journal, stage, key, dependencies, compute):
        if stage == "ranking" and completed:
            raise KeyboardInterrupt()
        value = original(journal, stage, key, dependencies, compute)
        completed.append(key)
        return value
    monkeypatch.setattr(recovery, "cached", interrupted)
    first = runner.invoke(app, args)
    assert first.exit_code != 0
    assert len(completed) == 1
    assert not (out / ".batch-resume/final.json").exists()
    computed = []
    def tracked(journal, stage, key, dependencies, compute):
        def counted():
            computed.append(key)
            return compute()
        return original(journal, stage, key, dependencies, counted)
    monkeypatch.setattr(recovery, "cached", tracked)
    result = runner.invoke(app, [*args, "--resume"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert completed[0] not in computed and len(computed) == 2
    assert (out / ".batch-resume/final.json").is_file()


def test_journal_corrupt_inline_result_is_not_reused(tmp_path):
    import json
    state = journal(tmp_path)
    state.commit_unit("result", "a", {"result": [{"similarity": 0.94}]}, files=[])
    path = state._record_path("result", "a")
    record = json.loads(path.read_text())
    record["value"]["result"][0]["similarity"] = -0.875
    path.write_text(json.dumps(record))
    recovered = journal(tmp_path, resume=True)
    assert recovered.read_unit("result", "a") is None
    with pytest.raises(ValueError, match="integrity"):
        recovered.unit_value("result", "a")


@pytest.mark.parametrize("tie", [False, True])
def test_recovered_ranking_rejects_nonmonotone_or_wrong_tie_order(tmp_path, tie):
    from tests.downstream.support.helpers import selection_with, table
    from otuformer.downstream.classify.recovery import recovered_ranking
    gallery = selection_with(tmp_path / "g.csv", [["g1", "A"], ["g2", "B"]], "gallery")
    query = selection_with(tmp_path / "q.csv", [["q"]], "query")
    gt = table([[1., 0.], [1., 0.] if tie else [0.9, 0.1]], ["g1", "g2"], tmp_path / "g")
    qt = table([[1., 0.]], ["q"], tmp_path / "q")
    state = BatchJournal.open(tmp_path / "run", operation="retrieve", binding={"roles": {"query_data": {"ids": ["q"]}, "gallery_data": {"ids": list(gallery.ids)}}}, resume=False)
    values = {"_batch_resume": state}
    recovered_ranking(values, gt, gallery, qt, query, requested_k=2)
    unit = state.read_unit("ranking", "q")
    if tie:
        unit["result"].reverse()
    else:
        unit["result"][0]["similarity"] = -0.875
    # Even a well-checksummed unit must satisfy the public rank semantics.
    state.commit_unit("ranking", "q", unit, files=[])
    with pytest.raises(ValueError, match="order"):
        recovered_ranking(values, gt, gallery, qt, query, requested_k=2)


def test_feature_generations_are_row_local():
    import numpy as np
    from otuformer.downstream.classify.recovery import feature_row_generation
    vector = np.array([1., 2.])
    assert feature_row_generation("query", "a", vector) == feature_row_generation("query", "a", vector.copy())
    assert feature_row_generation("query", "a", vector) != feature_row_generation("query", "b", vector)
    assert feature_row_generation("query", "a", vector) != feature_row_generation("query", "a", vector + 1)


def test_journal_rejects_missing_state_and_escaping_payload(tmp_path):
    with pytest.raises(ValueError, match="new output directory"):
        journal(tmp_path, resume=True)
    state = journal(tmp_path)
    with pytest.raises(ValueError, match="path"):
        state.commit_unit("result", "a", {}, files=[tmp_path / ".." / "outside"])
    payload = tmp_path / ".batch-resume" / "bad.json"
    payload.write_text("{}")
    with pytest.raises(ValueError, match="finite"):
        state.commit_unit("result", "a", {"bad": float("nan")}, files=[payload])


def test_classify_log_is_canonical_and_appends_on_resume(tmp_path):
    """Shared classify runner log contract: canonical request block, saved
    artifacts, status as the final record, and a new segment on resume."""
    import re

    from typer.testing import CliRunner

    from tests.support.downstream import write_downstream_fixture
    from otuformer.cli.main import app

    fx = write_downstream_fixture(tmp_path / "fx")
    out = tmp_path / "retrieve"
    args = [
        "downstream", "classify", "retrieve",
        "--embeddings", str(fx["test_features"]),
        "--embeddings", str(fx["train_features"]),
        "--feature-id", "fx",
        "--gallery-data", str(fx["train"]),
        "--query-data", str(fx["test"]),
        "--out-dir", str(out),
    ]
    runner = CliRunner()
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output

    log_path = out / "logs" / "downstream-classify-retrieve.log"
    log = log_path.read_text(encoding="utf-8")
    plain = [re.sub(r"^\[[^\]]*\] ", "", line) for line in log.splitlines()]
    assert plain.count("Parameters:") == 1
    assert plain[plain.index("Parameters:") + 1] == "{"
    assert "Parameters: {" not in log
    saved = [i for i, line in enumerate(plain) if line.startswith("[Saved] ")]
    status = [i for i, line in enumerate(plain) if line.startswith("[Stage] completed")]
    assert saved and status and status[0] > max(saved)

    second = runner.invoke(app, [*args, "--resume"])
    assert second.exit_code == 0, second.output
    appended = log_path.read_text(encoding="utf-8")
    assert appended.startswith(log)
    assert appended.count("Command: ") == 2


def test_feature_encoding_is_one_pass_with_per_batch_journal(tmp_path, monkeypatch):
    """Encode all missing rows in one pass, journaling each finished batch.

    The encoder must run once (not once per ``--batch-size``), while a crash can
    still lose at most one loader batch and every image is hashed exactly once.
    """
    from types import SimpleNamespace

    import numpy as np

    from otuformer.downstream.classify import context as context_mod
    from otuformer.downstream.classify import recovery
    from otuformer.downstream.classify.data import FeatureTable, Selection

    ids = tuple(f"img{i}" for i in range(600))
    selection = Selection(
        path=tmp_path / "sel.csv",
        role="test",
        ids=ids,
        labels={},
        id_policy="image",
        source_sha256="source",
        row_count=len(ids),
    )
    calls = {"encode": [], "verify": 0, "verified_rows": 0, "commit": 0}
    identity = SimpleNamespace(as_record=lambda: {"sha256": "identity"})

    class FakeJournal:
        def read_unit(self, kind, key):
            return None

    def fake_load_features(values, *, role_selection, epoch=None, on_batch=None):
        calls["encode"].append(role_selection.row_count)
        for start in range(0, role_selection.row_count, 32):
            keys = list(role_selection.ids[start:start + 32])
            on_batch(
                keys,
                np.zeros((len(keys), 4), dtype=np.float64),
                {"feature_mode": "checkpoint"},
                identity,
            )
        matrix = np.zeros((role_selection.row_count, 4), dtype=np.float64)
        table = FeatureTable(
            path=tmp_path / "features.npy",
            ids=role_selection.ids,
            matrix=matrix,
            dimensions=4,
            identity={"sha256": "identity"},
        )
        return table, {"feature_mode": "checkpoint"}

    def fake_verify(*args, **kwargs):
        calls["verify"] += 1
        calls["verified_rows"] += len(kwargs.get("keys") or ())

    monkeypatch.setattr(context_mod, "load_features", fake_load_features)
    monkeypatch.setattr(recovery, "verify_sources", fake_verify)
    monkeypatch.setattr(
        recovery,
        "commit_feature",
        lambda *args, **kwargs: calls.__setitem__("commit", calls["commit"] + 1),
    )

    table, _ = recovery.load_feature_rows(
        {"batch_size": 32, "checkpoint": str(tmp_path / "ckpt.pth")},
        selection,
        FakeJournal(),
    )
    # A re-encoded table must keep the encoder identity, not degrade to None.
    assert table.identity == {"sha256": "identity"}

    assert calls["encode"] == [len(ids)]  # one pass over the whole selection
    assert calls["verify"] == 19  # per loader batch (600 / 32 rounded up)
    assert calls["verified_rows"] == len(ids)  # each image hashed exactly once
    assert calls["commit"] == len(ids)  # resume granularity stays per row


def test_retrieval_progress_is_one_bar_per_role_not_per_query(tmp_path, monkeypatch):
    """Per-query ranking calls must not each draw a single-row progress bar."""
    import numpy as np

    from otuformer.downstream.classify import recovery
    from otuformer.downstream.classify.data import FeatureTable, Selection
    from otuformer.utils import progress as progress_mod

    gallery_ids = ("g1", "g2", "g3")
    query_ids = ("q1", "q2", "q3", "q4")

    def table(ids, role):
        matrix = np.tile(np.array([1.0, 0.5]), (len(ids), 1)).astype(np.float64)
        table_obj = FeatureTable(
            path=tmp_path / f"{role}.csv",
            ids=ids,
            matrix=matrix,
            dimensions=2,
            sha256=role,
        )
        selection = Selection(
            path=tmp_path / f"{role}.csv",
            role=role,
            ids=ids,
            labels={key: "A" for key in ids},
            id_policy="image",
            source_sha256=role,
            row_count=len(ids),
        )
        return table_obj, selection

    gallery_table, gallery = table(gallery_ids, "gallery")
    query_table, query = table(query_ids, "query")

    calls = []

    def spy(iterable=None, **kwargs):
        calls.append(len(tuple(iterable)) if iterable is not None else None)
        return iterable

    monkeypatch.setattr(progress_mod, "progress", spy)
    ranking = recovery.recovered_ranking(
        {}, gallery_table, gallery, query_table, query, requested_k=2
    )

    assert len(ranking.queries) == len(query_ids)
    assert calls == [len(query_ids)]


def test_mixed_recovery_refuses_a_different_feature_identity(tmp_path, monkeypatch):
    """Recovered rows and a fresh encode must not be silently mixed."""
    from types import SimpleNamespace

    import numpy as np

    from otuformer.downstream.classify import context as context_mod
    from otuformer.downstream.classify import recovery
    from otuformer.downstream.classify.data import FeatureTable, Selection

    ids = ("a", "b")
    selection = Selection(
        path=tmp_path / "s.csv",
        role="test",
        ids=ids,
        labels={},
        id_policy="image",
        source_sha256="s",
        row_count=2,
    )
    recovered_vector = np.array([0.5, 0.5], dtype=np.float64)
    np.save(tmp_path / "a.npy", recovered_vector)
    generation = recovery.feature_row_generation("test", "a", recovered_vector)

    class FakeJournal:
        def read_unit(self, kind, key):
            if key.split(":", 1)[-1] != "a":
                return None
            return {
                "path": "a.npy",
                "width": 2,
                "generation": generation,
                "settings": {"feature_mode": "checkpoint"},
                "identity": {"sha256": "old-encoder"},
            }

        def _safe_path(self, value):
            return tmp_path / value

    encoded_identity = SimpleNamespace(as_record=lambda: {"sha256": "new-encoder"})

    def fake_load_features(values, *, role_selection, epoch=None, on_batch=None):
        on_batch(
            list(role_selection.ids),
            np.zeros((role_selection.row_count, 2), dtype=np.float64),
            {"feature_mode": "checkpoint"},
            encoded_identity,
        )
        table = FeatureTable(
            path=tmp_path / "f.npy",
            ids=role_selection.ids,
            matrix=np.zeros((role_selection.row_count, 2), dtype=np.float64),
            dimensions=2,
            identity={"sha256": "new-encoder"},
        )
        return table, {"feature_mode": "checkpoint"}

    monkeypatch.setattr(context_mod, "load_features", fake_load_features)
    monkeypatch.setattr(recovery, "verify_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(recovery, "commit_feature", lambda *args, **kwargs: None)

    commits = []
    monkeypatch.setattr(recovery, "commit_feature", lambda *args, **kwargs: commits.append(args))
    with pytest.raises(ValueError, match="different feature identity"):
        recovery.load_feature_rows(
            {"batch_size": 1, "checkpoint": str(tmp_path / "ckpt.pth")},
            selection,
            FakeJournal(),
        )
    assert commits == []


def test_classify_unexpected_failure_keeps_traceback_in_the_run_log(tmp_path, monkeypatch):
    """Unexpected execution exceptions must be diagnosable from the log."""
    from typer.testing import CliRunner

    from tests.support.downstream import write_downstream_fixture
    from otuformer.cli.main import app
    from otuformer.downstream.classify import operations

    fx = write_downstream_fixture(tmp_path / "fx")

    def boom(*_args, **_kwargs):
        raise RuntimeError("internal boom")

    monkeypatch.setattr(operations, "execute", boom)
    out = tmp_path / "retrieve"
    result = CliRunner().invoke(
        app,
        [
            "downstream", "classify", "retrieve",
            "--embeddings", str(fx["test_features"]),
            "--embeddings", str(fx["train_features"]),
            "--feature-id", "fx",
            "--gallery-data", str(fx["train"]),
            "--query-data", str(fx["test"]),
            "--out-dir", str(out),
        ],
    )
    assert result.exit_code != 0
    log = (out / "logs" / "downstream-classify-retrieve.log").read_text()
    assert "Traceback (most recent call last)" in log
    assert "internal boom" in log
    # The terminal state stays the final record.
    assert "[Stage] failed after" in log.splitlines()[-1]


def test_calibrated_strict_resume_repairs_features_inside_strict_context(tmp_path, monkeypatch):
    import torch
    from typer.testing import CliRunner

    from tests.support.downstream import write_downstream_fixture
    from otuformer.cli.main import app
    from otuformer.downstream.classify import context

    fx = write_downstream_fixture(tmp_path / "fx")
    runner = CliRunner()
    feature_args = [
        "--checkpoint", str(fx["checkpoint"]),
        "--input-images-dir", str(fx["images"]),
        "--num-workers", "0",
        "--device", "cpu",
        "--batch-size", "3",
        "--deterministic",
    ]
    trained = tmp_path / "trained"
    result = runner.invoke(
        app,
        [
            "downstream", "classify", "train", *feature_args,
            "--train-data", str(fx["train"]),
            "--val-data", str(fx["val"]),
            "--max-epochs", "1",
            "--out-dir", str(trained),
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    calibration = tmp_path / "calibration"
    result = runner.invoke(
        app,
        [
            "downstream", "classify", "calibrate", *feature_args,
            "--head", str(trained / "head.pth"),
            "--known-data", str(fx["val"]),
            "--gallery-data", str(fx["train"]),
            "--score-method", "gallery-cosine",
            "--max-known-frr", "0.2",
            "--out-dir", str(calibration),
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    output = tmp_path / "predict"
    args = [
        "downstream", "classify", "predict", *feature_args,
        "--head", str(trained / "head.pth"),
        "--input-data", str(fx["test"]),
        "--gallery-data", str(fx["train"]),
        "--calibration", str(calibration / "calibration.json"),
        "--out-dir", str(output),
    ]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, (first.output, first.exception)
    payloads = list((output / ".batch-resume" / "payloads").glob("*.npy"))
    assert payloads
    for payload in payloads:
        payload.unlink()

    original = context.extract_final_cls
    seen = []

    def strict_encoder(*call_args, **call_kwargs):
        seen.append(
            (
                torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
            )
        )
        return original(*call_args, **call_kwargs)

    monkeypatch.setattr(context, "extract_final_cls", strict_encoder)
    resumed = runner.invoke(app, [*args, "--resume"])
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    assert seen
    assert all(enabled and not warn_only for enabled, warn_only in seen)
