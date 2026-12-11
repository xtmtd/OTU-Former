"""cluster command stub with full options."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Literal

import typer

from otuformer.cli import docs_url, format_user_command
from otuformer.cli.constraints import validate_bool_literal
from otuformer.delineation.tree_plot import _plot_upgma_partition_tree_panel

app = typer.Typer(
    help=(
        "Cluster embeddings into morphOTUs via UPGMA hierarchical clustering.\n\n"
        "Builds a distance matrix from embeddings, constructs a UPGMA dendrogram,\n"
        "and partitions it at multiple distance cutoffs. Supports PCA whitening,\n"
        "local scaling, and bootstrap support estimation.\n\n"
        "Quick example:\n\n"
        "  otuformer cluster --embeddings runs/extract/embeddings.csv\n"
        "  otuformer cluster --embeddings embeddings.csv --pca-whitening true --local-scaling true --support-replicates 100\n"
        "\nDocs:\n"
        f"  {docs_url('cluster')}\n"
    )
)


def _read_label_table(label_csv: Path):
    """Parse, validate and deduplicate a label table before any output is cleared.

    One row per id drives both metrics: a repeated identical label is the same
    assignment, while two labels for one id are ambiguous and rejected here so a
    run cannot delete an earlier result and only then discover the conflict.
    """
    import pandas as pd

    lbl_df = pd.read_csv(label_csv, dtype=str, keep_default_na=False)
    if "label" not in lbl_df.columns:
        raise ValueError("--label-csv must contain a 'label' column.")
    if "id" in lbl_df.columns:
        key_col = "id"
    elif "image" in lbl_df.columns:
        key_col = "image"
    else:
        key_candidates = [c for c in lbl_df.columns if c != "label"]
        if not key_candidates:
            raise ValueError(
                "--label-csv must contain either 'id' or 'image' plus 'label'."
            )
        key_col = key_candidates[0]

    labels_aligned = lbl_df[[key_col, "label"]].copy()
    labels_aligned.rename(columns={key_col: "id"}, inplace=True)
    # A blank label is unlabeled; the remaining text is a literal class name.
    labels_aligned = labels_aligned[labels_aligned["label"].str.strip().ne("")]

    duplicates = labels_aligned["id"].duplicated(keep=False)
    if duplicates.any():
        repeated = labels_aligned[duplicates].drop_duplicates()
        conflicts = repeated["id"][repeated["id"].duplicated()]
        if len(conflicts):
            raise ValueError(
                "--label-csv assigns more than one label to the same id: "
                + ", ".join(sorted(set(conflicts))[:3])
            )
    return labels_aligned.drop_duplicates(subset=["id", "label"]).reset_index(drop=True)


def _distance_stats_frame(dist_matrix, name: str):
    import numpy as np
    import pandas as pd

    values = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
    row = {
        "name": name,
        "n_samples": int(dist_matrix.shape[0]),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }
    return pd.DataFrame([row])


def _intra_class_distance_stats(
    dist_matrix,
    ids: list[str],
    id_to_label: dict[str, str],
):
    import numpy as np
    import pandas as pd

    idx_and_label = [(i, id_to_label[s]) for i, s in enumerate(ids) if s in id_to_label]
    if not idx_and_label:
        return pd.DataFrame(
            columns=[
                "class",
                "n_samples",
                "n_pairs",
                "mean",
                "median",
                "std",
                "min",
                "max",
                "q25",
                "q75",
            ]
        )

    rows = []
    labels = sorted({label for _, label in idx_and_label})
    for label in labels:
        label_idx = np.array([i for i, l in idx_and_label if l == label], dtype=int)
        n_samples = int(len(label_idx))
        if n_samples < 2:
            rows.append(
                {
                    "class": label,
                    "n_samples": n_samples,
                    "n_pairs": 0,
                    "mean": np.nan,
                    "median": np.nan,
                    "std": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                }
            )
            continue
        class_dist = dist_matrix[np.ix_(label_idx, label_idx)]
        from otuformer.delineation.distance import within_group_summary

        rows.append(
            {
                "class": label,
                "n_samples": n_samples,
                **within_group_summary(class_dist),
            }
        )
    return pd.DataFrame(rows)


def _plot_distance_distributions(dist_matrix, label: str, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    values = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(values, bins=60)
    ax.set_title(f"Distance distribution ({label})")
    ax.set_xlabel("distance")
    ax.set_ylabel("frequency")
    fig.tight_layout()
    fig.savefig(out_dir / f"distance_hist_{label}.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sorted_vals = np.sort(values)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
    ax.plot(sorted_vals, cdf)
    ax.set_title(f"Cumulative distribution ({label})")
    ax.set_xlabel("distance")
    ax.set_ylabel("cumulative frequency")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"distance_cum_{label}.pdf")
    plt.close(fig)

    positive = values[values > 0]
    if len(positive) > 0:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(positive, bins=60)
        ax.set_yscale("log")
        ax.set_title(f"Distance distribution ({label}, log scale)")
        ax.set_xlabel("distance")
        ax.set_ylabel("frequency")
        fig.tight_layout()
        fig.savefig(out_dir / f"distance_hist_{label}_log.pdf")
        plt.close(fig)


def _plot_partition_scan(scan_df, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(scan_df["threshold"], scan_df["clusters"], marker="o")
    ax.set_xlabel("Distance cutoff")
    ax.set_ylabel("Number of clusters")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_metrics_dashboard(metrics_df, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    # An unavailable metric is an empty field, not a missing column: a cohort
    # that cannot produce a score must still plot the ones it has.
    for name in (
        "n_OTUs",
        "ARI",
        "NMI",
        "AMI",
        "BCubed_fscore",
        "splitting_index",
        "lumping_index",
        "silhouette_species",
        "silhouette_cluster",
        "homogeneity",
        "completeness",
        "v_measure",
        "WSS",
        "purity",
    ):
        if name not in metrics_df.columns:
            metrics_df[name] = float("nan")

    fig, axes = plt.subplots(3, 3, figsize=(18, 14))

    axes[0, 0].plot(metrics_df["cutoff"], metrics_df["n_OTUs"], "o-", color="#1f77b4")
    if "n_true_species" in metrics_df.columns:
        axes[0, 0].axhline(
            y=metrics_df["n_true_species"].iloc[0],
            color="red",
            linestyle="--",
            label="True species",
        )
        axes[0, 0].legend()
    axes[0, 0].set_xlabel("Distance cutoff")
    axes[0, 0].set_ylabel("Number of OTUs")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(
        metrics_df["cutoff"], metrics_df["ARI"], "o-", color="#2ca02c", label="ARI"
    )
    axes[0, 1].plot(
        metrics_df["cutoff"], metrics_df["NMI"], "s-", color="#ff7f0e", label="NMI"
    )
    axes[0, 1].plot(
        metrics_df["cutoff"], metrics_df["AMI"], "^-", color="#d62728", label="AMI"
    )
    axes[0, 1].set_xlabel("Distance cutoff")
    axes[0, 1].set_ylabel("Score")
    axes[0, 1].set_title("Clustering Agreement")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(
        metrics_df["cutoff"], metrics_df["BCubed_fscore"], "o-", color="#9467bd"
    )
    axes[0, 2].set_xlabel("Distance cutoff")
    axes[0, 2].set_ylabel("BCubed F-score")
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 0].plot(
        metrics_df["cutoff"], metrics_df["splitting_index"], "o-", color="#8c564b"
    )
    axes[1, 0].axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    axes[1, 0].set_xlabel("Distance cutoff")
    axes[1, 0].set_ylabel("Splitting index")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(
        metrics_df["cutoff"], metrics_df["lumping_index"], "o-", color="#e377c2"
    )
    axes[1, 1].axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    axes[1, 1].set_xlabel("Distance cutoff")
    axes[1, 1].set_ylabel("Lumping index")
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(
        metrics_df["cutoff"],
        metrics_df["silhouette_species"],
        "o-",
        color="#7f7f7f",
        label="Species-level",
    )
    axes[1, 2].plot(
        metrics_df["cutoff"],
        metrics_df["silhouette_cluster"],
        "s-",
        color="#bcbd22",
        label="Cluster-level",
    )
    axes[1, 2].set_xlabel("Distance cutoff")
    axes[1, 2].set_ylabel("Silhouette score")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    axes[2, 0].plot(
        metrics_df["cutoff"],
        metrics_df["homogeneity"],
        "o-",
        color="#17becf",
        label="Homogeneity",
    )
    axes[2, 0].plot(
        metrics_df["cutoff"],
        metrics_df["completeness"],
        "s-",
        color="#ff9896",
        label="Completeness",
    )
    axes[2, 0].plot(
        metrics_df["cutoff"],
        metrics_df["v_measure"],
        "^-",
        color="#98df8a",
        label="V-measure",
    )
    axes[2, 0].set_xlabel("Distance cutoff")
    axes[2, 0].set_ylabel("Score")
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    axes[2, 1].plot(metrics_df["n_OTUs"], metrics_df["WSS"], "o-", color="#c5b0d5")
    axes[2, 1].set_xlabel("Number of OTUs")
    axes[2, 1].set_ylabel("WSS")
    axes[2, 1].set_title("WSS Elbow")
    axes[2, 1].grid(True, alpha=0.3)

    axes[2, 2].plot(
        metrics_df["cutoff"], metrics_df["purity"], "o-", color="#1f77b4", linewidth=2
    )
    axes[2, 2].set_xlabel("Distance cutoff")
    axes[2, 2].set_ylabel("Cluster Purity")
    axes[2, 2].set_title("Cluster Purity")
    axes[2, 2].grid(True, alpha=0.3)
    axes[2, 2].set_ylim([0, 1.05])

    fig.suptitle("Partition Quality Metrics Dashboard", fontsize=16, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _parse_bool_option(name: str, value: str) -> bool:
    try:
        return validate_bool_literal(name, value)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


def _l2_normalize_rows(x):
    import numpy as np

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


@app.callback(invoke_without_command=True)
def cluster(
    ctx: typer.Context,
    embeddings: Path = typer.Option(..., "--embeddings", help="Embeddings CSV.", rich_help_panel="Input and identity"),
    label_csv: Path | None = typer.Option(
        None,
        "--label-csv",
        "--labels",
        help="Optional label CSV for partition metrics (supports id/label or image/label).",
        rich_help_panel="Input and identity",
    ),
    distance: str = typer.Option(
        "cosine",
        "--distance",
        help="Distance metric for pairwise matrix: cosine or euclidean.",
        rich_help_panel="Clustering",
    ),
    prefix: str = typer.Option(
        "OTU", "--prefix", help="Cluster prefix used in partition table labels.",
        rich_help_panel="Clustering",
    ),
    pca_whitening: str = typer.Option(
        "false",
        "--pca-whitening",
        help="Enable PCA whitening before distance computation (true|false).",
        rich_help_panel="Clustering",
    ),
    pca_components: int = typer.Option(256, "--pca-components", help="PCA components.", rich_help_panel="Clustering"),
    local_scaling: str = typer.Option(
        "false",
        "--local-scaling",
        help="Enable Mutual-Proximity style local scaling on distance matrix (true|false).",
        rich_help_panel="Clustering",
    ),
    local_k: int = typer.Option(
        0, "--local-k", help="Fixed k for local scaling (0=auto).",
        rich_help_panel="Clustering",
    ),
    local_k_strategy: Literal["adaptive", "sqrt", "log", "fixed"] = typer.Option(
        "adaptive",
        "--local-k-strategy",
        help="Auto-k strategy when --local-k=0: adaptive | sqrt | log | fixed.",
        rich_help_panel="Clustering",
    ),
    cutoff_min: float = typer.Option(0.05, "--cutoff-min", help="Minimum cutoff.", rich_help_panel="Clustering"),
    cutoff_max: float = typer.Option(
        1.0, "--cutoff-max", help="Maximum cutoff (inclusive).",
        rich_help_panel="Clustering",
    ),
    cutoff_step: float = typer.Option(
        0.05,
        "--cutoff-step",
        help="Cutoff step for linear scan when --custom-cutoffs is not provided.",
        rich_help_panel="Clustering",
    ),
    custom_cutoffs: str | None = typer.Option(
        None,
        "--custom-cutoffs",
        help="Comma-separated cutoffs (overrides min/max/step scan).",
        rich_help_panel="Clustering",
    ),
    support_mode: Literal["subsample", "bootstrap"] = typer.Option(
        "subsample",
        "--support-mode",
        help="Support estimation mode: subsample (without replacement) or bootstrap (with replacement).",
        rich_help_panel="Support estimation",
    ),
    num_replicates: int = typer.Option(
        0,
        "--support-replicates",
        "--num-replicates",
        help="Number of support estimation replicates (0 disables).",
        rich_help_panel="Support estimation",
    ),
    subsample_ratio: float = typer.Option(
        0.8,
        "--subsample-ratio",
        help="Feature fraction for subsample mode (ignored in bootstrap mode).",
        rich_help_panel="Support estimation",
    ),
    support_display_cutoff: float = typer.Option(
        50.0,
        "--support-display-cutoff",
        help="Display threshold for support labels on tree visualizations.",
        rich_help_panel="Support estimation",
    ),
    max_distance_pairs: int = typer.Option(
        1000000, "--max-distance-pairs", help="Max pairs to store.",
        rich_help_panel="Support estimation",
    ),
    metrics_sample_size: int = typer.Option(
        10000, "--metrics-sample-size", help="Max samples for metrics.",
        rich_help_panel="Support estimation",
    ),
    cpus: int = typer.Option(
        8,
        "--cpus",
        help="Thread-pool workers for support estimation; 1 runs serially.",
        rich_help_panel="Runtime and reproducibility",
    ),
    random_state: int = typer.Option(
        42,
        "--seed",
        "--random-state",
        help="Random seed.",
        rich_help_panel="Runtime and reproducibility",
    ),
    out_dir: Path = typer.Option(
        Path("runs/cluster"),
        "--out-dir",
        help="Output directory.",
        rich_help_panel="Output and safety",
    ),
    save_bootstrap_trees: str = typer.Option(
        "false",
        "--save-bootstrap-trees",
        help="Save all bootstrap replicate trees to UPGMA/bootstrap_trees.nwk (true|false).",
        rich_help_panel="Output and safety",
    ),
    save_distances: str = typer.Option(
        "false",
        "--save-distances",
        help="Save full pairwise distance matrix to distance_statistics/distance_matrix.csv (true|false).",
        rich_help_panel="Output and safety",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Clear an existing non-empty output directory.",
        rich_help_panel="Output and safety",
    ),
) -> None:
    if ctx.invoked_subcommand is not None:
        return

    import numpy as np

    from otuformer.delineation.distance import (
        apply_local_scaling,
        apply_pca_whitening,
        auto_select_k,
        compute_cosine_distances,
        compute_euclidean_distances,
    )
    import pandas as pd

    from otuformer.delineation.partition import (
        build_partitions_from_linkage,
        compute_monophyly_proportion,
        compute_partition_metrics,
        export_partition_tables,
        select_labeled_cohort,
        validate_cutoff_tags,
    )
    from otuformer.delineation.tree import (
        build_upgma,
        compute_bootstrap_support,
        upgma_to_newick,
    )
    from otuformer.utils.io import read_csv
    from otuformer.utils.io import prepare_output_dir
    from otuformer.utils.logging import TeeLogger, log_block

    pca_whitening_enabled = _parse_bool_option("pca-whitening", pca_whitening)
    local_scaling_enabled = _parse_bool_option("local-scaling", local_scaling)
    save_bootstrap_trees_enabled = _parse_bool_option(
        "save-bootstrap-trees", save_bootstrap_trees
    )
    save_distances_enabled = _parse_bool_option("save-distances", save_distances)

    # Resolve and validate cutoffs before any output is created or cleared: a
    # colliding tag set must not destroy an earlier result or leave residue.
    if custom_cutoffs:
        try:
            cutoffs = [
                float(v.strip()) for v in custom_cutoffs.split(",") if v.strip()
            ]
        except ValueError as exc:
            raise typer.BadParameter(
                f"could not parse a cutoff from {custom_cutoffs!r}: {exc}",
                param_hint="--custom-cutoffs",
            ) from exc
        cutoff_hint = "--custom-cutoffs"
    else:
        # Validate the scan before numpy builds it: a zero/negative/non-finite
        # step either raises a bare exception or silently yields no scan.
        for name, value in (
            ("--cutoff-min", cutoff_min),
            ("--cutoff-max", cutoff_max),
            ("--cutoff-step", cutoff_step),
        ):
            if not np.isfinite(value):
                raise typer.BadParameter(
                    f"{name} must be a finite number, got {value!r}.",
                    param_hint=name,
                )
        if cutoff_step <= 0:
            raise typer.BadParameter(
                f"--cutoff-step must be positive, got {cutoff_step!r}.",
                param_hint="--cutoff-step",
            )
        if cutoff_min > cutoff_max:
            raise typer.BadParameter(
                f"--cutoff-min ({cutoff_min!r}) must not exceed --cutoff-max "
                f"({cutoff_max!r}).",
                param_hint="--cutoff-min",
            )
        try:
            cutoffs = np.round(
                np.arange(cutoff_min, cutoff_max + 1e-9, cutoff_step), 6
            ).tolist()
        except ValueError as exc:
            raise typer.BadParameter(
                f"--cutoff-step cannot generate a usable scan: {exc}",
                param_hint="--cutoff-step",
            ) from exc
        cutoff_hint = "--cutoff-min/--cutoff-max/--cutoff-step"
    try:
        validate_cutoff_tags(cutoffs)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint=cutoff_hint) from exc

    # Read and validate the label table before --overwrite can clear anything: a
    # conflicting or malformed label file must not destroy an earlier result.
    try:
        label_table = _read_label_table(label_csv) if label_csv is not None else None
        emb_df = read_csv(embeddings, converters={"id": str})
        if "id" not in emb_df or emb_df["id"].str.strip().eq("").any():
            raise ValueError("Embeddings must contain nonempty IDs in the 'id' column.")
        if emb_df["id"].duplicated().any():
            raise ValueError("Found a duplicate embedding ID; each embedding must have a unique ID.")
        ids = emb_df["id"].tolist()
        dim_cols = [c for c in emb_df.columns if c.startswith("dim_")]
        if not dim_cols:
            raise ValueError("No embedding dimensions found. Expected columns prefixed with 'dim_'.")
        n = len(ids)
        if n < 2:
            raise ValueError("Clustering requires at least two embeddings.")
        n_pairs = n * (n - 1) // 2
        if n_pairs > max_distance_pairs:
            raise ValueError(
                f"Pair count {n_pairs} exceeds --max-distance-pairs={max_distance_pairs}. "
                "Increase --max-distance-pairs or reduce input size."
            )
        x = emb_df[dim_cols].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Embedding dimensions must contain only finite values.")
        prepare_output_dir(
            out_dir, overwrite=overwrite, protected_paths=[embeddings, label_csv],
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    tee = TeeLogger(out_dir / "logs" / "cluster.log")
    original_stderr = sys.stderr
    sys.stdout = tee
    sys.stderr = tee
    try:
        params = {
            "embeddings": str(embeddings),
            "out_dir": str(out_dir),
            "overwrite": overwrite,
            "distance": distance,
            "prefix": prefix,
            "pca_whitening": pca_whitening_enabled,
            "pca_components": pca_components,
            "local_scaling": local_scaling_enabled,
            "local_k": local_k,
            "local_k_strategy": local_k_strategy,
            "cutoff_min": cutoff_min,
            "cutoff_max": cutoff_max,
            "cutoff_step": cutoff_step,
            "custom_cutoffs": custom_cutoffs or "",
            "support_mode": support_mode,
            "num_replicates": num_replicates,
            "subsample_ratio": subsample_ratio,
            "support_display_cutoff": support_display_cutoff,
            "save_bootstrap_trees": save_bootstrap_trees_enabled,
            "save_distances": save_distances_enabled,
            "max_distance_pairs": max_distance_pairs,
            "label_csv": str(label_csv) if label_csv is not None else "",
            "metrics_sample_size": metrics_sample_size,
            "cpus": cpus,
            "random_state": random_state,
        }
        print(f"Command: {format_user_command(ctx, params, 'cluster')}")
        log_block("Parameters", params)
        print("-" * 80)

        print("[1/7] Loaded embeddings")
        id_to_sample = (
            dict(zip(ids, emb_df["sample"].astype(str)))
            if "sample" in emb_df.columns
            else None
        )

        if pca_whitening_enabled:
            n_comp = min(pca_components, x.shape[1], x.shape[0])
            x, _ = apply_pca_whitening(x, n_components=n_comp)
            print("[2/7] PCA whitening applied")
        else:
            print("[2/7] SKIP PCA whitening")

        if distance == "euclidean":
            x_for_distance = _l2_normalize_rows(x)
            d = compute_euclidean_distances(x_for_distance)
            print(
                "[3/7] Distance matrix computed (euclidean on L2-normalized embeddings)"
            )
        else:
            d = compute_cosine_distances(x)
            print("[3/7] Distance matrix computed")

        if local_scaling_enabled:
            k = (
                local_k
                if local_k > 0
                else auto_select_k(len(ids), strategy=local_k_strategy)
            )
            d, _ = apply_local_scaling(d, k=k)
            print(f"[4/7] Local scaling applied (k={k})")
        else:
            print("[4/7] SKIP local scaling")

        distance_stats_dir = out_dir / "distance_statistics"
        upgma_dir = out_dir / "UPGMA"
        partitions_dir = upgma_dir / "partitions"
        tables_dir = partitions_dir / "tables"
        distance_stats_dir.mkdir(parents=True, exist_ok=True)
        upgma_dir.mkdir(parents=True, exist_ok=True)
        partitions_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)

        distance_name = f"raw_{distance.lower()}"
        _distance_stats_frame(d, distance_name).to_csv(
            distance_stats_dir / "distance_stats.csv", index=False
        )
        _plot_distance_distributions(d, distance_name, distance_stats_dir)
        print("[5/7] Distance statistics and plots saved")

        if save_distances_enabled:
            pd.DataFrame(d, index=ids, columns=ids).to_csv(
                distance_stats_dir / "distance_matrix.csv"
            )

        z = build_upgma(d)
        tree_name = f"UPGMA_{distance.capitalize()}.nwk"
        upgma_to_newick(z, ids, upgma_dir / tree_name)
        print("[6/7] UPGMA tree built")

        true_labels_arr = None
        id_to_label = None
        x_for_metrics = None
        d_for_metrics = d
        z_metrics = z
        if label_table is not None:
            id_to_label = dict(zip(label_table["id"], label_table["label"]))
            final_idx, final_labels = select_labeled_cohort(
                ids, label_table, max_samples=metrics_sample_size, seed=random_state
            )
            if len(final_idx) >= 2:
                true_labels_arr = final_labels
                x_for_metrics = x[final_idx]
                d_for_metrics = d[np.ix_(final_idx, final_idx)]
                z_metrics = build_upgma(d_for_metrics)
            elif len(final_idx):
                typer.echo(
                    "[Warning] Fewer than two labeled embeddings; skipping "
                    "partition metrics."
                )
            else:
                typer.echo(
                    "[Warning] No overlapping IDs between embeddings and --label-csv."
                )

        if custom_cutoffs:
            cutoffs = [float(v.strip()) for v in custom_cutoffs.split(",") if v.strip()]
        else:
            cutoffs = np.arange(cutoff_min, cutoff_max + 1e-9, cutoff_step)
            cutoffs = np.round(cutoffs, 6).tolist()

        partitions = build_partitions_from_linkage(z, cutoffs)
        partition_scan_rows = [
            {"threshold": float(th), "clusters": int(len(np.unique(labels)))}
            for th, labels in partitions.items()
        ]
        partition_scan_df = pd.DataFrame(partition_scan_rows)
        partition_scan_df.to_csv(partitions_dir / "partition_scan.csv", index=False)
        _plot_partition_scan(partition_scan_df, partitions_dir / "partition_scan.pdf")

        export_partition_tables(
            ids,
            partitions,
            tables_dir,
            prefix=prefix,
            id_to_sample=id_to_sample,
        )
        support = {}
        if num_replicates > 0:
            if support_mode == "subsample" and subsample_ratio >= 1.0:
                print(
                    "  [WARNING] --subsample-ratio >= 1 uses all embedding dimensions; "
                    "bootstrap supports can become trivially high (often 100)."
                )
            if support_mode == "bootstrap":
                print("  Support mode: bootstrap (with replacement over dimensions)")
            else:
                print("  Support mode: subsample (without replacement over dimensions)")
            print(f"  Running {num_replicates} support replicates...")
            support = compute_bootstrap_support(
                x,
                ids,
                z,
                distance=distance,
                support_mode=support_mode,
                n_replicates=num_replicates,
                subsample_ratio=subsample_ratio,
                random_state=random_state,
                save_trees_path=(
                    upgma_dir / "bootstrap_trees.nwk"
                    if save_bootstrap_trees_enabled
                    else None
                ),
                n_jobs=cpus,
            )
            upgma_to_newick(
                z,
                ids,
                upgma_dir / f"UPGMA_{distance.capitalize()}_bootstrap.nwk",
                support_dict=support,
            )

        _plot_upgma_partition_tree_panel(
            z,
            ids,
            partitions,
            partitions_dir / "UPGMA_tree_partitions.pdf",
            support_dict=support,
            bootstrap_cutoff=support_display_cutoff,
        )
        print("[7/7] Partition tables and tree panels saved")

        if true_labels_arr is not None:
            # Monophyly is a property of the fixed output topology and the
            # labels, independent of --metrics-sample-size and the cutoff. The
            # partition metrics below keep their own aligned cohort linkage.
            monophyly_prop = compute_monophyly_proportion(
                z,
                ids,
                id_to_label or {},
            )
            parts_for_metrics = build_partitions_from_linkage(z_metrics, cutoffs)
            metrics = compute_partition_metrics(
                parts_for_metrics,
                true_labels_arr,
                x=x_for_metrics,
                monophyly_proportion=monophyly_prop,
            )
            metrics_rows = [{"cutoff": th, **vals} for th, vals in metrics.items()]
            metrics_df = pd.DataFrame(metrics_rows).sort_values("cutoff")
            metrics_df.to_csv(upgma_dir / "metrics.csv", index=False)
            _plot_metrics_dashboard(metrics_df, upgma_dir / "metrics_dashboard.pdf")

            if id_to_label is not None:
                intra_df = _intra_class_distance_stats(d, ids, id_to_label)
                if not intra_df.empty:
                    intra_df.to_csv(
                        distance_stats_dir
                        / "pairwise_distance_summary_intra-class_raw.csv",
                        index=False,
                    )
            typer.echo(f"Partition metrics saved to: {upgma_dir / 'metrics.csv'}")

        typer.echo(f"Cluster outputs written to: {out_dir}")
    except Exception:
        traceback.print_exc(file=tee)
        raise
    finally:
        sys.stdout = tee.terminal
        sys.stderr = original_stderr
        tee.close()
