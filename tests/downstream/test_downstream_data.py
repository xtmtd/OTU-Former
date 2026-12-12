"""Downstream selection and feature-table contracts (design §4.1, §4.2)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from tests.support.downstream import VAL_IDS, write_downstream_fixture
from otuformer.downstream.classify.data import (
    Selection,
    check_role_pair,
    inspect_role_pair,
    load_feature_table,
    validate_selection,
)


# ------------------------------------------------------------------ helpers

def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def feature_csv(path: Path, rows: list[tuple[str, tuple[float, float]]]) -> Path:
    body = [[name, repr(float(x)), repr(float(y))] for name, (x, y) in rows]
    return write_csv(path, ["id", "dim_0", "dim_1"], body)


# ------------------------------------------------------- feature-table shape

def test_feature_table_reads_contiguous_dimensions(tmp_path: Path) -> None:
    path = feature_csv(tmp_path / "f.csv", [("a", (1.0, 2.0)), ("b", (3.0, 4.0))])

    table = load_feature_table(path)

    assert list(table.ids) == ["a", "b"]
    assert table.dimensions == 2
    assert table.matrix.shape == (2, 2)
    assert table.matrix[1].tolist() == [3.0, 4.0]
    assert table.sha256 and len(table.sha256) == 64


def test_feature_table_keeps_sample_as_metadata_not_feature(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path / "f.csv",
        ["id", "sample", "dim_0", "dim_1"],
        [["a", "alpha", "1", "2"]],
    )

    table = load_feature_table(path)

    assert list(table.ids) == ["a"]
    assert table.dimensions == 2
    assert table.metadata["a"] == {"sample": "alpha"}
    assert table.matrix.tolist() == [[1.0, 2.0]]


@pytest.mark.parametrize(
    "header, rows, reason",
    [
        (["id", "dim_0", "dim_2"], [["a", "1", "2"]], "dimension_gap"),
        (["id", "dim_1", "dim_0"], [["a", "1", "2"]], "dimension_order"),
        (["id", "dim_0", "dim_x"], [["a", "1", "2"]], "dimension_name"),
        (["id", "dim_0", "dim_1"], [["a", "1"]], "row_width"),
        (["id", "dim_0", "dim_1"], [["a", "1", "2"], ["a", "3", "4"]], "duplicate_id"),
        (["id", "dim_0", "dim_1"], [["", "1", "2"]], "blank_id"),
        (["sample", "dim_0", "dim_1"], [["s", "1", "2"]], "missing_id_column"),
        (["id", "dim_0", "dim_1"], [["a", "nan", "2"]], "non_finite"),
        (["id", "dim_0", "dim_1"], [["a", "1", "inf"]], "non_finite"),
        (["id", "dim_0", "dim_1"], [["a", "x", "2"]], "not_numeric"),
    ],
)
def test_feature_table_rejects_invalid_tables(
    tmp_path: Path, header: list[str], rows: list[list[str]], reason: str
) -> None:
    path = write_csv(tmp_path / "f.csv", header, rows)

    with pytest.raises(ValueError) as caught:
        load_feature_table(path)

    message = str(caught.value).lower().replace("-", " ").replace("_", " ")
    assert reason.replace("_", " ") in message


# ----------------------------------------------------------- selection basics

def test_selection_uses_image_cell_as_id_and_hashes_consumed_bytes(
    tmp_path: Path,
) -> None:
    path = write_csv(
        tmp_path / "sel.csv", ["image", "label"], [["x.png", "alpha"], ["y.png", "beta"]]
    )

    selection = validate_selection(path, role="train")

    assert list(selection.ids) == ["x.png", "y.png"]
    assert selection.labels == {"x.png": "alpha", "y.png": "beta"}
    assert selection.id_policy == "image"
    assert selection.row_count == 2
    assert selection.path == path
    assert selection.source_sha256 and len(selection.source_sha256) == 64


def test_selection_prefers_explicit_id_column(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path / "sel.csv",
        ["id", "image", "label"],
        [["s1", "x.png", "alpha"]],
    )

    selection = validate_selection(path, role="train")

    assert list(selection.ids) == ["s1"]
    assert selection.id_policy == "id"


def test_selection_rejects_duplicate_and_blank_ids(tmp_path: Path) -> None:
    duplicate = write_csv(
        tmp_path / "dup.csv", ["image", "label"], [["x.png", "a"], ["x.png", "b"]]
    )
    blank = write_csv(tmp_path / "blank.csv", ["image", "label"], [["", "a"]])

    with pytest.raises(ValueError, match="duplicate"):
        validate_selection(duplicate, role="train")
    with pytest.raises(ValueError, match="blank"):
        validate_selection(blank, role="train")


def test_labeled_roles_require_a_label(tmp_path: Path) -> None:
    missing = write_csv(tmp_path / "sel.csv", ["image", "label"], [["x.png", ""]])

    with pytest.raises(ValueError, match="label"):
        validate_selection(missing, role="train")


def test_prediction_role_does_not_require_a_label(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "pred.csv", ["image"], [["x.png"]])

    selection = validate_selection(path, role="input")

    assert list(selection.ids) == ["x.png"]
    assert selection.labels == {}


# ------------------------------------------------------- CSV-only mode joins

def test_csv_mode_joins_by_exact_id_without_opening_images(tmp_path: Path) -> None:
    table = load_feature_table(
        feature_csv(tmp_path / "f.csv", [("x.png", (1.0, 0.0)), ("y.png", (0.0, 1.0))])
    )
    selection_csv = write_csv(
        tmp_path / "sel.csv", ["image", "label"], [["x.png", "alpha"]]
    )

    selection = validate_selection(
        selection_csv, role="train", feature_table=table, image_root=None
    )

    assert list(selection.ids) == ["x.png"]
    assert selection.image_root is None


def test_csv_mode_rejects_a_missing_feature_row(tmp_path: Path) -> None:
    table = load_feature_table(feature_csv(tmp_path / "f.csv", [("x.png", (1.0, 0.0))]))
    selection_csv = write_csv(
        tmp_path / "sel.csv", ["image", "label"], [["y.png", "alpha"]]
    )

    with pytest.raises(ValueError, match="missing"):
        validate_selection(selection_csv, role="train", feature_table=table)


def test_basename_and_nested_path_are_different_ids(tmp_path: Path) -> None:
    table = load_feature_table(feature_csv(tmp_path / "f.csv", [("x.png", (1.0, 0.0))]))
    selector = write_csv(
        tmp_path / "sel.csv", ["image", "label"], [["alpha/x.png", "alpha"]]
    )

    with pytest.raises(ValueError, match="missing"):
        validate_selection(selector, role="train", feature_table=table)


def test_two_same_named_images_from_different_directories_fail_the_join(
    tmp_path: Path,
) -> None:
    # The extractor wrote one basename ID; two directory-qualified selections
    # cannot both bind to it, and the join must fail instead of guessing.
    table = load_feature_table(feature_csv(tmp_path / "f.csv", [("x.png", (1.0, 0.0))]))
    selector = write_csv(
        tmp_path / "sel.csv",
        ["image", "label"],
        [["alpha/x.png", "alpha"], ["beta/x.png", "beta"]],
    )

    with pytest.raises(ValueError, match="missing"):
        validate_selection(selector, role="train", feature_table=table)


def test_sample_column_is_never_an_id_or_label(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path / "sel.csv",
        ["sample", "label"],
        [["alpha", "alpha"]],
    )

    with pytest.raises(ValueError, match="id"):
        validate_selection(path, role="train")


# ------------------------------------------------- checkpoint-mode image path

def test_checkpoint_mode_requires_an_image_root_and_resolves_relative_paths(
    tmp_path: Path,
) -> None:
    fixtures = write_downstream_fixture(tmp_path / "fx")

    selection = validate_selection(
        fixtures["train"], role="train", image_root=fixtures["images"]
    )

    assert selection.image_root == fixtures["images"].resolve()
    assert len(selection.ids) == 9


def test_checkpoint_mode_rejects_an_escaping_reference(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (tmp_path / "outside.png").write_bytes(b"x")
    selector = write_csv(
        tmp_path / "sel.csv", ["image", "label"], [["../outside.png", "alpha"]]
    )

    with pytest.raises(ValueError):
        validate_selection(selector, role="train", image_root=images)


def test_checkpoint_mode_rejects_resolved_image_aliases(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "real.png").write_bytes(b"x")
    (images / "alias.png").symlink_to(images / "real.png")
    selector = write_csv(
        tmp_path / "sel.csv",
        ["image", "label"],
        [["real.png", "alpha"], ["alias.png", "alpha"]],
    )

    with pytest.raises(ValueError, match="alias"):
        validate_selection(selector, role="train", image_root=images)


# ------------------------------------------------------------ group handling

def test_group_column_requires_nonempty_values(tmp_path: Path) -> None:
    selector = write_csv(
        tmp_path / "sel.csv",
        ["image", "label", "specimen"],
        [["x.png", "alpha", ""]],
    )

    with pytest.raises(ValueError, match="specimen"):
        validate_selection(selector, role="train", group_column="specimen")


def test_group_column_must_exist_in_the_selection(tmp_path: Path) -> None:
    selector = write_csv(tmp_path / "sel.csv", ["image", "label"], [["x.png", "alpha"]])

    with pytest.raises(ValueError, match="group"):
        validate_selection(selector, role="train", group_column="specimen")


def test_grouping_is_unverified_when_no_group_column_is_supplied(
    tmp_path: Path,
) -> None:
    selector = write_csv(
        tmp_path / "sel.csv", ["image", "label"], [["x.png", "alpha"], ["y.png", "beta"]]
    )

    selection = validate_selection(selector, role="train")

    assert selection.group_column is None
    assert selection.groups == {}
    assert selection.grouping_verified is False


def test_populated_sample_column_does_not_enable_grouping(tmp_path: Path) -> None:
    selector = write_csv(
        tmp_path / "sel.csv",
        ["image", "label", "sample"],
        [["x.png", "alpha", "spec_a1"]],
    )

    selection = validate_selection(selector, role="train")

    assert selection.grouping_verified is False
    assert selection.groups == {}


# -------------------------------------------------------- role-pair leakage

def test_shared_id_is_a_leak_even_without_grouping(tmp_path: Path) -> None:
    first = validate_selection(
        write_csv(tmp_path / "a.csv", ["image", "label"], [["x.png", "alpha"]]),
        role="train",
    )
    second = validate_selection(
        write_csv(tmp_path / "b.csv", ["image", "label"], [["x.png", "alpha"]]),
        role="val",
    )

    check = inspect_role_pair(first, second)

    assert check.verified_by_id is False
    assert list(check.overlap_ids) == ["x.png"]
    assert check.verified_by_group is False


def test_distinct_ids_in_one_explicit_group_are_a_leak(tmp_path: Path) -> None:
    first = validate_selection(
        write_csv(
            tmp_path / "a.csv",
            ["image", "label", "specimen"],
            [["x.png", "alpha", "spec_1"]],
        ),
        role="train",
        group_column="specimen",
    )
    second = validate_selection(
        write_csv(
            tmp_path / "b.csv",
            ["image", "label", "specimen"],
            [["y.png", "alpha", "spec_1"]],
        ),
        role="val",
        group_column="specimen",
    )

    check = inspect_role_pair(first, second)

    assert check.verified_by_id is True
    # ``verified_by_group`` records that the group sets were compared; the
    # leak itself is in ``overlap_groups``.
    assert check.verified_by_group is True
    assert list(check.overlap_groups) == ["spec_1"]
    with pytest.raises(ValueError, match="disjoint"):
        check_role_pair(first, second)


def test_a_disjoint_pair_passes_both_checks(tmp_path: Path) -> None:
    first = validate_selection(
        write_csv(
            tmp_path / "a.csv",
            ["image", "label", "specimen"],
            [["x.png", "alpha", "spec_1"]],
        ),
        role="train",
        group_column="specimen",
    )
    second = validate_selection(
        write_csv(
            tmp_path / "b.csv",
            ["image", "label", "specimen"],
            [["y.png", "alpha", "spec_2"]],
        ),
        role="val",
        group_column="specimen",
    )

    check = check_role_pair(first, second)

    assert check.verified_by_id is True
    assert check.verified_by_group is True
    assert list(check.overlap_ids) == []
    assert list(check.overlap_groups) == []


def test_grouping_is_only_reported_unverified_when_one_side_lacks_it(
    tmp_path: Path,
) -> None:
    grouped = validate_selection(
        write_csv(
            tmp_path / "a.csv",
            ["image", "label", "specimen"],
            [["x.png", "alpha", "spec_1"]],
        ),
        role="train",
        group_column="specimen",
    )
    ungrouped = validate_selection(
        write_csv(tmp_path / "b.csv", ["image", "label"], [["y.png", "alpha"]]),
        role="val",
    )

    check = check_role_pair(grouped, ungrouped)

    assert check.verified_by_id is True
    assert check.verified_by_group is False
    assert set(check.unverified) == {"group", "resolved_image"}


def test_intentional_train_gallery_reuse_is_allowed(tmp_path: Path) -> None:
    first = validate_selection(
        write_csv(tmp_path / "a.csv", ["image", "label"], [["x.png", "alpha"]]),
        role="train",
    )
    same = validate_selection(
        write_csv(tmp_path / "b.csv", ["image", "label"], [["x.png", "alpha"]]),
        role="gallery",
    )

    check = check_role_pair(first, same, allow_reuse=True)

    assert list(check.overlap_ids) == ["x.png"]
    assert check.reused is True
    assert check.verified_by_id is False


def test_prediction_and_truth_rows_are_a_join_not_a_leak(tmp_path: Path) -> None:
    prediction = validate_selection(
        write_csv(tmp_path / "p.csv", ["image"], [["x.png"]]), role="input"
    )
    truth = validate_selection(
        write_csv(tmp_path / "t.csv", ["image", "label"], [["x.png", "alpha"]]),
        role="truth",
    )

    check = check_role_pair(prediction, truth, kind="join")

    assert check.verified_by_id is True
    assert list(check.overlap_ids) == ["x.png"]


def test_join_rejects_mismatched_ids(tmp_path: Path) -> None:
    prediction = validate_selection(
        write_csv(tmp_path / "p.csv", ["image"], [["x.png"]]), role="input"
    )
    truth = validate_selection(
        write_csv(tmp_path / "t.csv", ["image", "label"], [["y.png", "alpha"]]),
        role="truth",
    )

    with pytest.raises(ValueError, match="truth"):
        check_role_pair(prediction, truth, kind="join")


def test_selection_is_immutable(tmp_path: Path) -> None:
    selection = validate_selection(
        write_csv(tmp_path / "sel.csv", ["image", "label"], [["x.png", "alpha"]]),
        role="train",
    )

    assert isinstance(selection, Selection)
    with pytest.raises(Exception):
        selection.ids = []


def test_val_fixture_ids_differ_from_train_ids(tmp_path: Path) -> None:
    fixtures = write_downstream_fixture(tmp_path / "fx")

    train = validate_selection(fixtures["train"], role="train")
    val = validate_selection(fixtures["val"], role="val")

    assert set(train.ids).isdisjoint(val.ids)
    assert f"{VAL_IDS['alpha']}.png" in val.ids
    assert set(train.labels.values()) == {"alpha", "beta", "gamma"}

def test_cross_role_resolved_image_alias_rejected(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    image = tmp_path / "same.png"
    image.write_bytes(b"image")
    a = Selection(tmp_path / "train.csv", "train", ("train_1",), {}, "id", "", 1,
                  records=(SimpleNamespace(access_path=image),))
    b = replace(a, role="val", ids=("val_1",))
    with pytest.raises(ValueError, match="resolved-image"):
        check_role_pair(a, b)
