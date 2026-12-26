"""Identity-bound descriptor recipe and table compatibility contracts."""

from __future__ import annotations

import subprocess

import pytest

from otuformer.downstream.classify.data import merge_feature_sources
from otuformer.downstream.classify.features import FeatureIdentity
from tests.support.downstream import write_downstream_fixture

RECIPE = {
    "kind": "descriptor",
    "base_size": 32,
    "sizes": [32, 64],
    "reduction": "mean-l2",
    "eval_transform": "center-crop",
}


def test_feature_identity_omits_single_view_recipe_and_validates_multiview():
    legacy = FeatureIdentity(mode="embedding_csv")
    assert "inference_recipe" not in legacy.as_record()
    multi = FeatureIdentity(mode="embedding_csv", inference_recipe=RECIPE)
    assert multi.as_record()["inference_recipe"] == RECIPE
    with pytest.raises(ValueError, match="base_size"):
        FeatureIdentity(
            mode="embedding_csv", inference_recipe={**RECIPE, "base_size": True}
        ).as_record()
    with pytest.raises(ValueError, match="must start with base_size"):
        FeatureIdentity(
            mode="embedding_csv", inference_recipe={**RECIPE, "sizes": [64, 32]}
        ).as_record()


def test_merge_feature_sources_compares_recipe_presence_and_values():
    nested = {"source_verification": "verified", "source": {"inference_recipe": RECIPE}}
    top = {"source_verification": "verified", "inference_recipe": RECIPE}
    legacy = {"source_verification": "verified", "source": {}}
    merged = merge_feature_sources([nested, top])
    assert merged["inference_recipe"] == RECIPE
    assert merged["source"]["inference_recipe"] == RECIPE
    with pytest.raises(ValueError, match="inference_recipe"):
        merge_feature_sources([nested, legacy])
    with pytest.raises(ValueError, match="inference_recipe"):
        merge_feature_sources(
            [
                nested,
                {
                    "source_verification": "verified",
                    "inference_recipe": {**RECIPE, "sizes": [32, 96]},
                },
            ]
        )
    with pytest.raises(ValueError, match="inference_recipe"):
        merge_feature_sources(
            [
                nested,
                {
                    "source_verification": "verified",
                    "source": {
                        "inference_recipe": {**RECIPE, "sizes": [32, 96]}
                    },
                },
            ]
        )


def _run(*args):
    return subprocess.run(["otuformer", *map(str, args)], capture_output=True, text=True)


def test_extract_tables_retrieve_roundtrip_and_mixing_rejection(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    for split in ("train", "test"):
        result = _run(
            "extract",
            "--checkpoint", paths["checkpoint"],
            "--input-images-dir", paths["images"],
            "--label-csv", paths[split],
            "--out-dir", tmp_path / f"{split}_multi",
            "--device", "cpu",
            "--num-workers", "0",
            "--tta-scales", "64",
        )
        assert result.returncode == 0, result.stderr
    single = _run(
        "extract",
        "--checkpoint", paths["checkpoint"],
        "--input-images-dir", paths["images"],
        "--label-csv", paths["train"],
        "--out-dir", tmp_path / "train_single",
        "--device", "cpu",
        "--num-workers", "0",
    )
    assert single.returncode == 0, single.stderr
    common = (
        "downstream",
        "classify",
        "retrieve",
        "--query-data", paths["test"],
        "--gallery-data", paths["train"],
        "--feature-id", "ms",
        "--device", "cpu",
    )
    ok = _run(
        *common,
        "--embeddings", tmp_path / "test_multi" / "embeddings.csv",
        "--embeddings", tmp_path / "train_multi" / "embeddings.csv",
        "--out-dir", tmp_path / "ok",
    )
    assert ok.returncode == 0, ok.stderr
    mixed = _run(
        *common,
        "--embeddings", tmp_path / "test_multi" / "embeddings.csv",
        "--embeddings", tmp_path / "train_single" / "embeddings.csv",
        "--out-dir", tmp_path / "mixed",
    )
    assert mixed.returncode != 0
    assert "inference_recipe" in (mixed.stderr + mixed.stdout)
    assert not (tmp_path / "mixed" / "ranking.csv").exists()


def test_directory_only_multiscale_identity_survives_table_loading(tmp_path):
    from otuformer.downstream.classify.data import load_feature_table

    paths = write_downstream_fixture(tmp_path)
    outputs = []
    for scale in (64, 96):
        out = tmp_path / f"directory_{scale}"
        result = _run(
            "extract", "--checkpoint", paths["checkpoint"],
            "--input-images-dir", paths["images"], "--out-dir", out,
            "--device", "cpu", "--num-workers", "0", "--tta-scales", scale,
        )
        assert result.returncode == 0, result.stderr
        outputs.append(out / "embeddings.csv")
    identities = [load_feature_table(path).identity for path in outputs]
    assert all(identity and identity.get("source", {}).get("inference_recipe") for identity in identities)
    with pytest.raises(ValueError, match="inference_recipe"):
        merge_feature_sources(identities)


def _run_cli(*args):
    return _run(*args)


def test_readout_multiscale_identity_binds_fitted_state(tmp_path):
    import torch
    from otuformer.downstream.classify.data import load_feature_table, load_feature_tables
    from otuformer.vision.readout_artifact import (
        build_readout_artifact,
        load_readout_artifact_path,
        save_readout_artifact,
    )
    from tests.embedding.test_cls_readout_extract import _train_and_artifact

    paths, artifact_path = _train_and_artifact(tmp_path)
    artifact = load_readout_artifact_path(artifact_path)
    assert "layer_weight_logits" in artifact.fitted_state
    changed_state = {
        key: value.detach().clone()
        for key, value in artifact.fitted_state.items()
    }
    changed_state["layer_weight_logits"][0] += 7.0
    changed = build_readout_artifact(
        artifact.contract,
        run_id=artifact.run_id,
        selected_epoch=artifact.selected_epoch,
        update_count=artifact.update_count,
        feature_context=artifact.feature_context,
        fitted_state=changed_state,
    )
    changed_path, _ = save_readout_artifact(tmp_path / "changed", changed)
    outputs = []
    for label, source in (("original", artifact_path), ("changed", changed_path)):
        out_dir = tmp_path / f"extract_{label}"
        result = _run(
            "extract",
            "--checkpoint", paths["checkpoint"],
            "--input-images-dir", paths["images"],
            "--readout-artifact", source,
            "--extract-size", "32",
            "--tta-scales", "64",
            "--out-dir", out_dir,
            "--device", "cpu",
            "--num-workers", "0",
        )
        assert result.returncode == 0, result.stderr
        outputs.append(out_dir / "fused_readout.csv")
    first = load_feature_table(outputs[0])
    second = load_feature_table(outputs[1])
    import numpy as np
    from otuformer.data.reader import read_dataset
    from otuformer.downstream.classify.features import _view_cls_readout_contract
    from otuformer.embedding.cls_readout_extractor import extract_fused_readout
    from otuformer.embedding.extractor import _load_model
    from otuformer.vision.global_multiscale import mean_l2_descriptors

    bundle = read_dataset(paths["images"])
    model, _ = _load_model(
        paths["checkpoint"],
        "vit_tiny_patch16_224",
        torch.device("cpu"),
    )
    base_matrix, ids_base, _ = extract_fused_readout(
        model, artifact.contract, artifact, bundle, eval_transform="center-crop"
    )
    extra_matrix, ids_extra, _ = extract_fused_readout(
        model,
        _view_cls_readout_contract(artifact.contract, 64),
        artifact,
        bundle,
        eval_transform="center-crop",
    )
    assert ids_base == ids_extra
    expected = mean_l2_descriptors(
        [torch.from_numpy(base_matrix), torch.from_numpy(extra_matrix)]
    ).numpy()
    np.testing.assert_allclose(first.matrix, expected, atol=1e-6)
    assert first.identity["source"]["readout_binding"] != second.identity["source"]["readout_binding"]
    assert first.identity["source"]["inference_recipe"] == second.identity["source"]["inference_recipe"]
    matrix_first = first.matrix
    matrix_second = second.matrix
    assert not torch.allclose(
        torch.from_numpy(matrix_first), torch.from_numpy(matrix_second)
    )
    with pytest.raises(ValueError, match="readout_binding"):
        load_feature_tables([outputs[0], outputs[1]])
    assert load_feature_table(outputs[0]).identity["source"]["inference_recipe"][
        "sizes"
    ] == [32, 64]


def test_online_knn_multiscale_matches_precomputed_tables(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    for split in ("train", "test"):
        result = _run(
            "extract",
            "--checkpoint", paths["checkpoint"],
            "--input-images-dir", paths["images"],
            "--label-csv", paths[split],
            "--out-dir", tmp_path / f"{split}_knn_extract",
            "--device", "cpu",
            "--num-workers", "0",
            "--tta-scales", "64",
        )
        assert result.returncode == 0, result.stderr
    offline = _run(
        "downstream", "classify", "knn",
        "--query-data", paths["test"],
        "--gallery-data", paths["train"],
        "--embeddings", tmp_path / "test_knn_extract" / "embeddings.csv",
        "--embeddings", tmp_path / "train_knn_extract" / "embeddings.csv",
        "--feature-id", "ms",
        "--k", "3",
        "--out-dir", tmp_path / "offline_knn",
        "--device", "cpu",
    )
    assert offline.returncode == 0, offline.stderr
    online = _run(
        "downstream", "classify", "knn",
        "--query-data", paths["test"],
        "--gallery-data", paths["train"],
        "--checkpoint", paths["checkpoint"],
        "--input-images-dir", paths["images"],
        "--tta-scales", "64",
        "--k", "3",
        "--out-dir", tmp_path / "online_knn",
        "--device", "cpu",
        "--num-workers", "0",
    )
    assert online.returncode == 0, online.stderr
    assert (tmp_path / "online_knn" / "predictions.csv").read_bytes() == (
        tmp_path / "offline_knn" / "predictions.csv"
    ).read_bytes()


def test_head_on_multiscale_tables_rejects_online_single_view(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    for split in ("train", "val", "test"):
        result = _run(
            "extract",
            "--checkpoint", paths["checkpoint"],
            "--input-images-dir", paths["images"],
            "--label-csv", paths[split],
            "--out-dir", tmp_path / f"{split}_head_extract",
            "--device", "cpu",
            "--num-workers", "0",
            "--tta-scales", "64",
        )
        assert result.returncode == 0, result.stderr
    fit = _run(
        "downstream", "classify", "train",
        "--train-data", paths["train"],
        "--val-data", paths["val"],
        "--embeddings", tmp_path / "train_head_extract" / "embeddings.csv",
        "--embeddings", tmp_path / "val_head_extract" / "embeddings.csv",
        "--feature-id", "ms",
        "--out-dir", tmp_path / "head_fit",
        "--device", "cpu",
        "--num-workers", "0",
        "--max-epochs", "1",
    )
    assert fit.returncode == 0, fit.stderr
    head = tmp_path / "head_fit" / "head.pth"
    table_predict = _run(
        "downstream", "classify", "predict",
        "--head", head,
        "--input-data", paths["test"],
        "--embeddings", tmp_path / "test_head_extract" / "embeddings.csv",
        "--feature-id", "ms",
        "--out-dir", tmp_path / "table_predict",
        "--device", "cpu",
    )
    assert table_predict.returncode == 0, table_predict.stderr
    online_single = _run(
        "downstream", "classify", "predict",
        "--head", head,
        "--input-data", paths["test"],
        "--checkpoint", paths["checkpoint"],
        "--input-images-dir", paths["images"],
        "--out-dir", tmp_path / "online_single_predict",
        "--device", "cpu",
        "--num-workers", "0",
    )
    assert online_single.returncode != 0
    assert "inference_recipe" in (online_single.stderr + online_single.stdout)
    assert not (tmp_path / "online_single_predict" / "predictions.csv").exists()


def test_multiscale_retrieve_resume_reuses_and_rejects_changed_recipe(tmp_path):
    paths = write_downstream_fixture(tmp_path)
    out_dir = tmp_path / "resume_retrieve"
    base = (
        "downstream", "classify", "retrieve",
        "--query-data", paths["test"],
        "--gallery-data", paths["train"],
        "--checkpoint", paths["checkpoint"],
        "--input-images-dir", paths["images"],
        "--out-dir", out_dir,
        "--device", "cpu",
        "--num-workers", "0",
    )
    first = _run(*base, "--tta-scales", "64")
    assert first.returncode == 0, first.stderr
    ranking = (out_dir / "ranking.csv").read_bytes()
    for name in ("ranking.csv", "summary.json", "run_provenance.json"):
        (out_dir / name).unlink(missing_ok=True)
    resumed = _run(*base, "--tta-scales", "64", "--resume")
    assert resumed.returncode == 0, resumed.stderr
    assert (out_dir / "ranking.csv").read_bytes() == ranking
    changed = _run(*base, "--tta-scales", "96", "--resume")
    assert changed.returncode != 0
    assert "binding" in (changed.stderr + changed.stdout)
    assert (out_dir / "ranking.csv").read_bytes() == ranking
