from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import click
import pandas as pd
import pytest
import otuformer.delineation.annotate as annotate_mod
from typer.testing import CliRunner

from otuformer.cli.main import app


runner = CliRunner()


def _write_cluster_like_layout(base: Path) -> tuple[Path, Path, Path, Path]:
    runs_dir = base / "runs"
    cluster_dir = runs_dir / "cluster"
    tables_dir = cluster_dir / "UPGMA" / "partitions" / "tables"
    logs_dir = cluster_dir / "logs"
    distance_dir = cluster_dir / "distance_statistics"
    extract_dir = runs_dir / "extract3"
    annotate_dir = runs_dir / "annotate"

    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    distance_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    annotate_dir.mkdir(parents=True, exist_ok=True)

    ids = ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]
    raw_df = pd.DataFrame(
        {
            "id": ids,
            "cluster": ["OTU_1", "OTU_1", "OTU_2", "OTU_2"],
            "sample": ["S1", "S1", "S2", "S2"],
        }
    )
    raw_path = tables_dir / "partition_0.2_assignments.csv"
    raw_df.to_csv(raw_path, index=False)

    raw_df.to_csv(tables_dir / "partition_0.25_assignments.csv", index=False)

    emb_df = pd.DataFrame(
        {
            "id": ids,
            "dim_0": [0.1, 0.1, 0.9, 0.8],
            "dim_1": [0.1, 0.2, 0.8, 0.9],
        }
    )
    emb_path = extract_dir / "embeddings.csv"
    emb_df.to_csv(emb_path, index=False)

    distance_df = pd.DataFrame(
        {
            "id": ids,
            "img1.jpg": [0.0, 0.1, 0.8, 0.9],
            "img2.jpg": [0.1, 0.0, 0.7, 0.8],
            "img3.jpg": [0.8, 0.7, 0.0, 0.2],
            "img4.jpg": [0.9, 0.8, 0.2, 0.0],
        }
    )
    distance_df.set_index("id").to_csv(distance_dir / "distance_matrix.csv")

    log_text = "\n".join(
        [
            "[2026-04-01 08:56:19] Parameters:",
            "[2026-04-01 08:56:19] {",
            '[2026-04-01 08:56:19]   "distance": "cosine",',
            '[2026-04-01 08:56:19]   "embeddings": "runs/extract3/embeddings.csv",',
            '[2026-04-01 08:56:19]   "pca_whitening": false,',
            '[2026-04-01 08:56:19]   "pca_components": 256,',
            '[2026-04-01 08:56:19]   "local_scaling": false,',
            '[2026-04-01 08:56:19]   "local_k": 0,',
            '[2026-04-01 08:56:19]   "local_k_strategy": "adaptive"',
            "[2026-04-01 08:56:19] }",
        ]
    )
    (logs_dir / "cluster.log").write_text(log_text, encoding="utf-8")

    corr_path = annotate_dir / "correction.csv"
    pd.DataFrame(
        {
            "id": ["img2.jpg", "img3.jpg"],
            "cluster": ["OTU_3", "OTU_3"],
            "sample": ["S1", "S2"],
        }
    ).to_csv(corr_path, index=False)

    return raw_path, corr_path, annotate_dir / "out", emb_path


def _log_block(text: str, title: str) -> dict:
    """Return the JSON object of the ``title:`` block, timestamps stripped."""
    lines = [re.sub(r"^\[[^\]]*\] ", "", line) for line in text.splitlines()]
    start = next(i for i, line in enumerate(lines) if line == f"{title}:")
    body, depth = [], 0
    for line in lines[start + 1:]:
        body.append(line)
        depth += line.count("{") - line.count("}")
        if depth == 0:
            break
    return json.loads("\n".join(body))


def test_annotate_rejects_nonstandard_raw_assignments_path(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("id,cluster\na,OTU_1\n", encoding="utf-8")
    corr = tmp_path / "corr.csv"
    corr.write_text("id,cluster\na,OTU_2\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments",
            str(raw),
            "--corrections",
            str(corr),
            "--out-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code != 0
    assert "partition_<cutoff>_assignments.csv" in click.unstyle(result.output)


def test_annotate_happy_path_outputs(tmp_path):
    raw, corr, out_dir, emb_path = _write_cluster_like_layout(tmp_path)
    result = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments",
            str(raw),
            "--corrections",
            str(corr),
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0

    assert (out_dir / "partition_0.2_assignments.csv").exists()
    assert (out_dir / "partition_0.2_assignments_changed_only.csv").exists()
    assert (out_dir / "otu_table.csv").exists()
    assert (out_dir / "pairwise_distance_summary_intra-class.csv").exists()
    assert (out_dir / "UPGMA_tree_partitions_annotated.pdf").exists()
    assert (out_dir / "annotation_summary.json").exists()


def test_annotate_strict_mode_fails_when_correction_id_missing(tmp_path):
    raw, corr, out_dir, emb_path = _write_cluster_like_layout(tmp_path)
    corr_df = pd.read_csv(corr)
    corr_df.loc[0, "id"] = "unknown.jpg"
    corr_df.to_csv(corr, index=False)

    result = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments",
            str(raw),
            "--corrections",
            str(corr),
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code != 0
    assert "not found in --raw-assignments" in result.output


def test_annotate_without_embeddings_skips_intra_summary(tmp_path):
    raw, corr, out_dir, _emb_path = _write_cluster_like_layout(tmp_path)
    (
        tmp_path / "runs" / "cluster" / "distance_statistics" / "distance_matrix.csv"
    ).unlink()
    result = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments",
            str(raw),
            "--corrections",
            str(corr),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0
    assert not (out_dir / "pairwise_distance_summary_intra-class.csv").exists()
    assert not (out_dir / "UPGMA_tree_partitions_annotated.pdf").exists()


def test_annotate_partitioning_bar_flag_defaults_off_and_can_enable(
    tmp_path, monkeypatch
):
    raw, corr, out_dir, emb_path = _write_cluster_like_layout(tmp_path)
    calls: list[bool] = []

    def _fake_render(*, out_path, show_partitioning_bars, **kwargs):
        calls.append(bool(show_partitioning_bars))
        out_path.write_bytes(b"%PDF-1.4\n")

    monkeypatch.setattr(annotate_mod, "render_annotated_partitions_pdf", _fake_render)

    default_run = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments",
            str(raw),
            "--corrections",
            str(corr),
            "--embeddings",
            str(emb_path),
            "--out-dir",
            str(out_dir / "default"),
        ],
    )
    assert default_run.exit_code == 0

    enabled_run = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments",
            str(raw),
            "--corrections",
            str(corr),
            "--embeddings",
            str(emb_path),
            "--show-partitioning-bars",
            "--out-dir",
            str(out_dir / "enabled"),
        ],
    )
    assert enabled_run.exit_code == 0
    assert calls == [False, True]


@pytest.mark.parametrize("save_distances", ["true", "false"])
def test_annotate_summary_matches_the_cluster_product(tmp_path, save_distances):
    """Real artifacts: cluster's intra-class summary feeds the same statistic.

    This is the cross-command parity check: run ``cluster`` on an embeddings
    file, then read both products and compare the same-named within-group
    columns for one shared label used in both commands.
    """
    from otuformer.cli.main import app as cli_app

    cluster_out = tmp_path / "cluster_real"
    emb_path = tmp_path / "embeddings.csv"
    ids = ["1", "01", "001", "0001"]
    pd.DataFrame(
        {
            "id": ids,
            "dim_0": [0.1, 0.1, 0.9, 0.8],
            "dim_1": [0.1, 0.2, 0.8, 0.9],
        }
    ).to_csv(emb_path, index=False)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"id": ids, "label": ["S"] * 4}).to_csv(labels, index=False)

    result = runner.invoke(
        cli_app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(cluster_out),
            "--labels", str(labels),
            "--custom-cutoffs", "0.5",
            "--save-distances", save_distances,
        ],
    )
    assert result.exit_code == 0, result.output
    cluster_summary = pd.read_csv(
        cluster_out
        / "distance_statistics"
        / "pairwise_distance_summary_intra-class_raw.csv"
    )

    # annotate on the same distance product, using the cluster assignments.
    tables = cluster_out / "UPGMA" / "partitions" / "tables"
    assignments = tables / "partition_0.5_assignments.csv"
    corrections = tmp_path / "corrections.csv"
    assigned = pd.read_csv(assignments, dtype={"id": str})
    assert assigned["id"].tolist() == ids
    assigned[["id", "cluster"]].rename(columns={"id": "image"}).to_csv(
        corrections, index=False
    )
    annotate_out = tmp_path / "annotate_real"
    result = runner.invoke(
        cli_app,
        [
            "annotate",
            "--raw-assignments", str(assignments),
            "--corrections", str(corrections),
            "--embeddings", str(emb_path),
            "--out-dir", str(annotate_out),
        ],
    )
    assert result.exit_code == 0, result.output
    annotate_summary = pd.read_csv(
        annotate_out / "pairwise_distance_summary_intra-class.csv"
    )

    shared = ["n_samples", "n_pairs", "mean", "median", "std", "min", "max", "q25", "q75"]
    cluster_row = cluster_summary[cluster_summary["class"] == "S"].iloc[0]
    annotate_row = annotate_summary.iloc[0]
    for column in shared:
        assert annotate_row[column] == pytest.approx(cluster_row[column]), column
    assert annotate_row["n_samples"] == cluster_row["n_samples"] == 4


def test_cluster_log_parameters_block_is_canonical_and_request_only(tmp_path):
    """The producer side of the annotate contract: one canonical request block.

    ``local_k=0`` is the auto sentinel and stays in the log as a request value;
    cluster's effective k is computed per run and never substituted here.
    """
    ids = ["1", "2", "3", "4"]
    emb_path = tmp_path / "embeddings.csv"
    pd.DataFrame(
        {
            "id": ids,
            "dim_0": [0.1, 0.2, 0.9, 0.8],
            "dim_1": [0.1, 0.2, 0.8, 0.9],
        }
    ).to_csv(emb_path, index=False)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"id": ids, "label": ["S"] * 4}).to_csv(labels, index=False)
    out_dir = tmp_path / "cluster"
    result = runner.invoke(
        app,
        [
            "cluster",
            "--embeddings", str(emb_path),
            "--out-dir", str(out_dir),
            "--labels", str(labels),
            "--custom-cutoffs", "0.5",
        ],
    )
    assert result.exit_code == 0, result.output

    log = (out_dir / "logs" / "cluster.log").read_text(encoding="utf-8")
    plain = [re.sub(r"^\[[^\]]*\] ", "", line) for line in log.splitlines()]
    assert plain.count("Parameters:") == 1
    assert plain[plain.index("Parameters:") + 1] == "{"
    params = _log_block(log, "Parameters")
    consumed = {
        key: params[key]
        for key in (
            "distance",
            "pca_whitening",
            "pca_components",
            "local_scaling",
            "local_k",
            "local_k_strategy",
        )
    }
    assert consumed == {
        "distance": "cosine",
        "pca_whitening": False,
        "pca_components": 256,
        "local_scaling": False,
        "local_k": 0,
        "local_k_strategy": "adaptive",
    }
    assert params["embeddings"] == str(emb_path)
    tokens = shlex.split(
        next(line for line in plain if line.startswith("Command: ")).split(
            "Command: ", 1
        )[1]
    )
    assert tokens[:2] == ["otuformer", "cluster"]
    assert tokens[tokens.index("--embeddings") + 1] == str(emb_path)
    assert "--local-k" not in tokens and "--local-k-strategy" not in tokens


def test_annotate_recomputes_from_requested_values_without_the_matrix(
    tmp_path, monkeypatch
):
    """Without cluster's distance matrix, annotate recomputes from request values."""
    import numpy as np

    raw, corr, out_dir, emb_path = _write_cluster_like_layout(tmp_path)
    (
        tmp_path / "runs" / "cluster" / "distance_statistics" / "distance_matrix.csv"
    ).unlink()
    captured: dict = {}

    def fake_matrix(**kwargs):
        captured.update(kwargs)
        return np.array(
            [
                [0.0, 0.1, 0.8, 0.9],
                [0.1, 0.0, 0.7, 0.8],
                [0.8, 0.7, 0.0, 0.2],
                [0.9, 0.8, 0.2, 0.0],
            ]
        )

    monkeypatch.setattr(annotate_mod, "compute_distance_matrix_for_ids", fake_matrix)
    result = runner.invoke(
        app,
        [
            "annotate",
            "--raw-assignments", str(raw),
            "--corrections", str(corr),
            "--embeddings", str(emb_path),
            "--out-dir", str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Distance mode: cosine" in result.output
    # The consumer reads request semantics: 0 stays auto and is not replaced by
    # cluster's effective k.
    assert captured["local_k"] == 0
    assert captured["local_k_strategy"] == "adaptive"
    assert captured["pca_whitening"] is False
    assert captured["pca_components"] == 256
    assert captured["local_scaling"] is False
    assert (out_dir / "pairwise_distance_summary_intra-class.csv").exists()
