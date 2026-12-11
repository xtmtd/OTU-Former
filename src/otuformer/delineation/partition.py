"""Partition scanning, export, and quality metrics for UPGMA linkage trees."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy


def compute_monophyly_proportion(
    z: np.ndarray, ids: list[str], id_to_label: dict[str, str]
) -> float | None:
    """Monophyly of labeled species on this exact topology.

    Only labeled tips are scored: a represented species is monophyletic when its
    labeled tips are exactly the labeled descendants of some clade, so an
    unlabeled tip neither joins nor breaks it. The denominator is the number of
    species represented by a labeled tip in this tree. A represented singleton
    counts as monophyletic (existing convention).
    """
    present = [tip for tip in ids if tip in id_to_label]
    if not present:
        return None
    present_set = set(present)
    species = {id_to_label[tip] for tip in present}

    root = hierarchy.to_tree(z, rd=False)
    clades: list[set[str]] = []

    def _collect(node) -> set[str]:
        if node.left is None and node.right is None:
            tip = ids[node.id]
            return {tip} if tip in present_set else set()
        labeled = _collect(node.left) | _collect(node.right)
        clades.append(labeled)
        return labeled

    _collect(root)

    monophyletic = 0
    for name in species:
        tips = {tip for tip in present_set if id_to_label[tip] == name}
        if len(tips) <= 1 or any(clade == tips for clade in clades):
            monophyletic += 1
    return monophyletic / len(species)


def select_labeled_cohort(
    ids: list[str], labels: pd.DataFrame, *, max_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Match the validated label table to embedding rows, then apply the cap."""
    from otuformer.embedding.sampling import sorted_sample_indices

    merged = pd.DataFrame({"id": ids, "row": np.arange(len(ids))}).merge(
        labels, on="id", how="inner"
    )
    selected = sorted_sample_indices(len(merged), max_samples, seed)
    return merged["row"].to_numpy()[selected], merged["label"].to_numpy()[selected]


def build_partitions_from_linkage(
    z: np.ndarray,
    thresholds: list[float],
) -> OrderedDict[float, np.ndarray]:
    parts: OrderedDict[float, np.ndarray] = OrderedDict()
    for th in sorted(thresholds):
        parts[float(th)] = hierarchy.fcluster(z, t=th, criterion="distance")
    return parts


def cutoff_tag(value: float) -> str:
    """Filename tag for one cutoff: six decimals, trailing zeros stripped."""
    return f"{value:.6f}".rstrip("0").rstrip(".")


def validate_cutoff_tags(cutoffs) -> None:
    """Reject cutoff sets that cannot be written as distinct partition tables.

    Cutoffs are distance thresholds, so the set must be non-empty, every value
    finite and non-negative, and two distinct values must not share one filename
    tag. An upper bound is not enforced because the selected metric sets it.
    """
    values = [float(value) for value in cutoffs]
    if not values:
        raise ValueError("at least one cutoff is required.")
    for value in values:
        if not np.isfinite(value):
            raise ValueError(f"cutoff {value!r} is not a finite number.")
        if value < 0:
            raise ValueError(
                f"cutoff {value!r} is negative; distance cutoffs must be >= 0."
            )
    seen: dict[str, float] = {}
    for value in values:
        tag = cutoff_tag(value)
        other = seen.get(tag)
        if other is not None and other != value:
            raise ValueError(
                f"cutoffs {other!r} and {value!r} both map to the file tag "
                f"{tag!r}; space custom cutoffs at least 1e-6 apart."
            )
        seen[tag] = value


def export_partition_tables(
    ids: list[str],
    partitions: OrderedDict[float, np.ndarray],
    out_dir: Path,
    prefix: str = "OTU",
    id_to_sample: Optional[dict[str, str]] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_cutoff_tags(partitions)

    for th, labels in partitions.items():
        clusters: dict[int, list[str]] = defaultdict(list)
        for lab, tip in zip(labels, ids):
            clusters[int(lab)].append(tip)

        sorted_clusters = sorted(clusters.items(), key=lambda x: (-len(x[1]), x[1][0]))

        rows_summary = []
        rows_assign = []
        for idx, (_, tips) in enumerate(sorted_clusters, start=1):
            cname = f"{prefix}_{idx}" if prefix else f"OTU_{idx}"
            if id_to_sample:
                sample_to_members: dict[str, list[str]] = defaultdict(list)
                for tip in tips:
                    sample_to_members[id_to_sample.get(tip, "")].append(tip)
                for sample, members in sorted(
                    sample_to_members.items(), key=lambda x: x[0]
                ):
                    rows_summary.append(
                        {
                            "cluster": cname,
                            "sample": sample,
                            "size": len(members),
                            "members": ";".join(members),
                        }
                    )
            else:
                rows_summary.append(
                    {"cluster": cname, "size": len(tips), "members": ";".join(tips)}
                )
            for tip in tips:
                row = {"id": tip, "cluster": cname}
                if id_to_sample:
                    row["sample"] = id_to_sample.get(tip, "")
                rows_assign.append(row)

        th_tag = cutoff_tag(th)
        pd.DataFrame(rows_summary).to_csv(
            out_dir / f"partition_{th_tag}_summary.csv", index=False
        )
        pd.DataFrame(rows_assign).to_csv(
            out_dir / f"partition_{th_tag}_assignments.csv", index=False
        )


def _bcubed_f(true: np.ndarray, pred: np.ndarray) -> float:
    """Legacy scalar BCubed-F (kept for backward compat; prefers vectorised version)."""
    _, _, f = _bcubed_f_full(true, pred)
    return f


def _splitting_lumping(true: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """Mean OTUs per true species (splitting) and true species per OTU (lumping)."""
    from collections import defaultdict

    species_to_otus: dict = defaultdict(set)
    otu_to_species: dict = defaultdict(set)
    for t, p in zip(true, pred):
        species_to_otus[t].add(p)
        otu_to_species[p].add(t)
    splitting = float(np.mean([len(v) for v in species_to_otus.values()]))
    lumping = float(np.mean([len(v) for v in otu_to_species.values()]))
    return splitting, lumping


def _wss(x: np.ndarray, labels: np.ndarray) -> float:
    """Within-cluster sum of squares."""
    total = 0.0
    for c in np.unique(labels):
        cluster = x[labels == c]
        if len(cluster) > 0:
            total += float(np.sum((cluster - cluster.mean(axis=0)) ** 2))
    return total


def _silhouette_cluster(
    x: np.ndarray, pred: np.ndarray, max_per_cluster: int = 1000
) -> float:
    """Approximate silhouette score using cluster-stratified sampling."""
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import normalize

    x = normalize(x, norm="l2")
    unique = np.unique(pred)
    if len(unique) < 2:
        return 0.0

    if len(x) <= 5000 or len(unique) <= 5:
        try:
            return float(silhouette_score(x, pred, metric="cosine"))
        except Exception:
            return 0.0

    rng = np.random.default_rng(42)
    idx: list[int] = []
    for c in unique:
        ci = np.where(pred == c)[0]
        n = min(len(ci), max_per_cluster)
        idx.extend(rng.choice(ci, size=n, replace=False).tolist())
    idx_arr = np.array(idx)
    try:
        return float(silhouette_score(x[idx_arr], pred[idx_arr], metric="cosine"))
    except Exception:
        return 0.0


def compute_partition_metrics(
    partitions: OrderedDict[float, np.ndarray],
    labels_true: np.ndarray,
    x: Optional[np.ndarray] = None,
    monophyly_proportion: Optional[float] = None,
) -> dict[float, dict[str, float]]:
    """Compute full set of partition quality metrics matching ref/embeddings_tree*.py.

    Metrics computed (all per cutoff):
    - NMI, ARI, AMI, v_measure (homogeneity/completeness/v)
    - BCubed_fscore, BCubed_precision, BCubed_recall
    - purity, n_OTUs, OTU_species_ratio
    - splitting_index, lumping_index
    - silhouette_cluster (if *x* provided)
    - WSS (if *x* provided)
    - silhouette_species (computed once, same for all cutoffs, if *x* provided)
    """
    from sklearn.metrics import (
        adjusted_mutual_info_score,
        adjusted_rand_score,
        homogeneity_completeness_v_measure,
        normalized_mutual_info_score,
    )

    _, labels_true_codes = np.unique(labels_true, return_inverse=True)
    n_true_species = len(np.unique(labels_true_codes))

    # silhouette_species: computed once on true labels (same for all cutoffs)
    sil_species: Optional[float] = None
    if x is not None:
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import normalize as sk_normalize

        if len(x) > 1 and n_true_species >= 2:
            try:
                x_norm = sk_normalize(x, norm="l2")
                sil_species = float(
                    silhouette_score(x_norm, labels_true, metric="cosine")
                )
            except Exception:
                sil_species = 0.0

    results: dict[float, dict[str, float]] = {}
    for th, pred in partitions.items():
        h, c, v = homogeneity_completeness_v_measure(labels_true, pred)
        bcubed_p, bcubed_r, bcubed_f = _bcubed_f_full(labels_true, pred)
        splitting, lumping = _splitting_lumping(labels_true, pred)
        n_otus = int(len(np.unique(pred)))

        row: dict[str, float] = {
            "NMI": float(normalized_mutual_info_score(labels_true, pred)),
            "ARI": float(adjusted_rand_score(labels_true, pred)),
            "AMI": float(adjusted_mutual_info_score(labels_true, pred)),
            "v_measure": float(v),
            "homogeneity": float(h),
            "completeness": float(c),
            "BCubed_precision": float(bcubed_p),
            "BCubed_recall": float(bcubed_r),
            "BCubed_fscore": float(bcubed_f),
            "purity": float(
                sum(
                    np.bincount(labels_true_codes[pred == c2]).max()
                    for c2 in np.unique(pred)
                )
                / len(labels_true_codes)
            ),
            "n_OTUs": float(n_otus),
            "n_true_species": float(n_true_species),
            "OTU_species_ratio": float(n_otus / max(1, n_true_species)),
            "splitting_index": splitting,
            "lumping_index": lumping,
        }
        if x is not None:
            row["silhouette_cluster"] = _silhouette_cluster(x, pred)
            row["WSS"] = _wss(x, pred)
        if sil_species is not None:
            row["silhouette_species"] = sil_species
        row["monophyly_proportion"] = (
            float(monophyly_proportion)
            if monophyly_proportion is not None
            else float("nan")
        )
        results[th] = row
    return results


def _bcubed_f_full(true: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    """BCubed precision, recall, F-score (vectorised)."""
    true = np.asarray(true)
    pred = np.asarray(pred)
    true_pairs = true[:, None] == true[None, :]
    pred_pairs = pred[:, None] == pred[None, :]
    intersection = true_pairs & pred_pairs
    prec = (intersection.sum(axis=1) / pred_pairs.sum(axis=1)).mean()
    rec = (intersection.sum(axis=1) / true_pairs.sum(axis=1)).mean()
    fscore = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(prec), float(rec), float(fscore)


def two_stage_threshold_scan(
    z: np.ndarray,
    labels_true: Optional[np.ndarray] = None,
    coarse_min: float = 0.05,
    coarse_max: float = 1.0,
    coarse_step: float = 0.05,
    fine_step: float = 0.01,
    window_expand: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    coarse = np.arange(coarse_min, coarse_max + 1e-9, coarse_step)
    coarse = np.round(coarse, 6)

    if labels_true is None:
        return coarse, coarse

    parts_coarse = build_partitions_from_linkage(z, coarse.tolist())
    metrics = compute_partition_metrics(parts_coarse, labels_true)

    metric_keys = ["NMI", "ARI", "AMI", "BCubed_fscore", "v_measure"]
    optima = []
    for key in metric_keys:
        best_th = max(metrics.keys(), key=lambda t: metrics[t].get(key, 0.0))
        optima.append(best_th)

    window_low = max(coarse_min, min(optima) - window_expand)
    window_high = min(coarse_max, max(optima) + window_expand)
    fine = np.arange(window_low, window_high + 1e-9, fine_step)
    fine = np.round(fine, 6)
    return coarse, fine
