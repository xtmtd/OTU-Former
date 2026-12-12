import numpy as np
import pandas as pd
import pytest
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from otuformer.delineation.partition import (
    build_partitions_from_linkage,
    cutoff_tag,
    compute_partition_metrics,
    export_partition_tables,
    two_stage_threshold_scan,
    validate_cutoff_tags,
)


def simple_linkage():
    d = np.array(
        [
            [0.0, 0.1, 0.8, 0.9],
            [0.1, 0.0, 0.7, 0.8],
            [0.8, 0.7, 0.0, 0.1],
            [0.9, 0.8, 0.1, 0.0],
        ]
    )
    return hierarchy.linkage(squareform(d, checks=False), method="average"), [
        "A",
        "B",
        "C",
        "D",
    ]


def test_partitions_returned():
    z, ids = simple_linkage()
    parts = build_partitions_from_linkage(z, [0.3, 0.5])
    assert len(parts) == 2
    for _, labels in parts.items():
        assert len(labels) == len(ids)


def test_export_creates_files(tmp_path):
    z, ids = simple_linkage()
    parts = build_partitions_from_linkage(z, [0.5])
    export_partition_tables(ids, parts, tmp_path, prefix="OTU")
    files = list(tmp_path.glob("*.csv"))
    assert len(files) >= 2


def test_partition_tags_keep_cutoff_precision(tmp_path):
    z, ids = simple_linkage()
    parts = build_partitions_from_linkage(z, [0.3, 0.00001, 0.00004])
    export_partition_tables(ids, parts, tmp_path, prefix="OTU")
    assert sorted(p.name for p in tmp_path.glob("*_assignments.csv")) == [
        "partition_0.00001_assignments.csv",
        "partition_0.00004_assignments.csv",
        "partition_0.3_assignments.csv",
    ]


def test_colliding_cutoff_tags_are_rejected(tmp_path):
    z, ids = simple_linkage()
    parts = build_partitions_from_linkage(z, [0.0000001, 0.0000002])
    with pytest.raises(ValueError, match="both map to the file tag"):
        export_partition_tables(ids, parts, tmp_path, prefix="OTU")
    assert list(tmp_path.glob("*.csv")) == []
    # Repeating one cutoff is not a collision; it is the same table.
    validate_cutoff_tags([0.3, 0.3])


def test_zero_cutoff_keeps_a_named_tag():
    assert cutoff_tag(0.0) == "0"


@pytest.mark.parametrize(
    "cutoffs, message",
    [
        ([], "at least one cutoff"),
        ([float("nan")], "not a finite number"),
        ([float("inf")], "not a finite number"),
        ([-0.1], "must be >= 0"),
    ],
)
def test_invalid_cutoffs_are_rejected(cutoffs, message):
    with pytest.raises(ValueError, match=message):
        validate_cutoff_tags(cutoffs)


def test_assignment_table_header_and_row_order(tmp_path):
    z, ids = simple_linkage()
    parts = build_partitions_from_linkage(z, [0.5])
    export_partition_tables(ids, parts, tmp_path, prefix="OTU", id_to_sample={"A": "S1", "B": "S1", "C": "S2", "D": "S2"})
    assignments = pd.read_csv(tmp_path / "partition_0.5_assignments.csv")
    assert list(assignments.columns) == ["id", "cluster", "sample"]
    # Clusters descend by size, ties by first member; members keep embedding order.
    assert assignments["cluster"].tolist() == ["OTU_1", "OTU_1", "OTU_2", "OTU_2"]
    assert assignments["id"].tolist() == ["A", "B", "C", "D"]
    summary = pd.read_csv(tmp_path / "partition_0.5_summary.csv")
    assert list(summary.columns) == ["cluster", "sample", "size", "members"]
    assert summary["size"].tolist() == [2, 2]


def test_partition_prefix_applied(tmp_path):
    z, ids = simple_linkage()
    parts = build_partitions_from_linkage(z, [0.5])
    export_partition_tables(ids, parts, tmp_path, prefix="Dun2024")
    summary = pd.read_csv(next(tmp_path.glob("*summary*")))
    assert all(summary["cluster"].str.startswith("Dun2024"))


def test_partition_metrics_keys():
    z, _ = simple_linkage()
    labels_true = np.array([0, 0, 1, 1])
    parts = build_partitions_from_linkage(z, [0.5])
    metrics = compute_partition_metrics(parts, labels_true)
    assert 0.5 in metrics
    row = metrics[0.5]
    for k in ["NMI", "ARI", "AMI", "BCubed_fscore", "v_measure"]:
        assert k in row
    # The snake_case spellings are the only names; the legacy duplicates are gone.
    for k in ["BCubed_F", "V_measure"]:
        assert k not in row


def test_two_stage_threshold_scan_shapes():
    z, _ = simple_linkage()
    labels_true = np.array([0, 0, 1, 1])
    coarse, fine = two_stage_threshold_scan(
        z,
        labels_true=labels_true,
        coarse_min=0.05,
        coarse_max=1.0,
        coarse_step=0.05,
        fine_step=0.01,
        window_expand=0.15,
    )
    assert len(coarse) > 0
    assert len(fine) > 0


# --- Fixed-output-tree monophyly -----------------------------------------------------

_MONOPHYLY_IDS = [f"e{i}" for i in range(6)]
_MONOPHYLY_LABELS = ["A", "A", "B", "B", "C", "D"]
_MONOPHYLY_DISTANCES = np.array(
    [
        [0.0, 0.9, 0.8, 0.7, 0.6, 0.5],
        [0.9, 0.0, 0.85, 0.75, 0.65, 0.55],
        [0.8, 0.85, 0.0, 0.2, 0.9, 0.95],
        [0.7, 0.75, 0.2, 0.0, 0.88, 0.93],
        [0.6, 0.65, 0.9, 0.88, 0.0, 0.1],
        [0.5, 0.55, 0.95, 0.93, 0.1, 0.0],
    ]
)


def _monophyly_mapping():
    return dict(zip(_MONOPHYLY_IDS, _MONOPHYLY_LABELS))


def _old_monophyly(z, ids, true_labels):
    """The pre-fix algorithm, reimplemented here as an independent reference.

    It scored whatever topology it was given while reading leaf positions with
    the caller's unsampled id list, so a sampled tree misaddressed specimens.
    """
    from scipy.cluster import hierarchy

    id_to_label = {ids[i]: true_labels[i] for i in range(len(ids))}
    unique_species = set(true_labels)
    clades = []

    def collect(node):
        if node.left is None and node.right is None:
            return {ids[node.id]}
        clade = collect(node.left) | collect(node.right)
        clades.append(clade)
        return clade

    collect(hierarchy.to_tree(z, rd=False))
    hits = 0
    for species in unique_species:
        tips = {tip for tip, label in id_to_label.items() if label == species}
        if len(tips) <= 1 or any(clade == tips for clade in clades):
            hits += 1
    return hits / len(unique_species)


def test_monophyly_is_measured_on_the_fixed_output_tree():
    from otuformer.delineation.partition import compute_monophyly_proportion
    from otuformer.delineation.tree import build_upgma

    fixed = compute_monophyly_proportion(
        build_upgma(_MONOPHYLY_DISTANCES), _MONOPHYLY_IDS, _monophyly_mapping()
    )
    assert fixed == 0.75  # A is not a clade on this topology

    # Characterization of the pre-fix call: the sampled linkage was scored with
    # the unsampled id/label list, so leaf positions addressed other specimens.
    # 0.5 is that old wrong value, not expected behavior.
    sample = [2, 4, 5]
    # Pin it only with the independent reference, not the corrected scorer.
    assert (
        _old_monophyly(
            build_upgma(_MONOPHYLY_DISTANCES[np.ix_(sample, sample)]),
            _MONOPHYLY_IDS,
            _MONOPHYLY_LABELS,
        )
        == 0.5
    )
    assert (
        _old_monophyly(
            build_upgma(_MONOPHYLY_DISTANCES), _MONOPHYLY_IDS, _MONOPHYLY_LABELS
        )
        == 0.75
    )


def test_monophyly_scores_only_labeled_tips_and_singletons():
    from otuformer.delineation.partition import compute_monophyly_proportion
    from otuformer.delineation.tree import build_upgma

    mapping = {key: value for key, value in _monophyly_mapping().items() if key != "e2"}
    # B is now a represented singleton and still counts as monophyletic.
    partial = compute_monophyly_proportion(
        build_upgma(_MONOPHYLY_DISTANCES), _MONOPHYLY_IDS, mapping
    )
    assert partial == 0.75

    # No labels at all: there is no score.
    assert (
        compute_monophyly_proportion(
            build_upgma(_MONOPHYLY_DISTANCES), _MONOPHYLY_IDS, {}
        )
        is None
    )


def test_monophyly_ignores_an_unlabeled_tip_inside_a_pure_clade():
    from otuformer.delineation.partition import compute_monophyly_proportion

    linkage = np.array([[0, 1, 0.1, 2], [2, 4, 0.2, 3], [3, 5, 0.3, 4]])
    ids = ["first", "unknown", "second", "singleton"]
    assert compute_monophyly_proportion(
        linkage, ids, {"first": "A", "second": "A", "singleton": "B"}
    ) == 1.0


def test_monophyly_ignores_a_rebuilt_labeled_tree_topology():
    from otuformer.delineation.partition import compute_monophyly_proportion
    from otuformer.delineation.tree import build_upgma

    labeled = [0, 1, 2, 3]
    subset = _MONOPHYLY_DISTANCES[np.ix_(labeled, labeled)]
    # The rebuilt labeled-only tree resolves differently (A stops being a
    # clade), so scoring it would report another value. The fixed output tree is
    # the one that is scored.
    assert compute_monophyly_proportion(
        build_upgma(subset), [_MONOPHYLY_IDS[i] for i in labeled], _monophyly_mapping()
    ) == 0.5
    assert compute_monophyly_proportion(
        build_upgma(_MONOPHYLY_DISTANCES), _MONOPHYLY_IDS, _monophyly_mapping()
    ) == 0.75
