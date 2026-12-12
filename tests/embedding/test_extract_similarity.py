"""Global all-pairs cosine similarity products for embedding extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from otuformer.embedding import similarity


def make_frame(ids, vectors) -> pd.DataFrame:
    data: dict[str, list] = {"id": list(ids)}
    for index in range(len(vectors[0])):
        data[f"dim_{index}"] = [row[index] for row in vectors]
    return pd.DataFrame(data)


def test_cosine_matrix_matches_known_values_and_keeps_id_order() -> None:
    frame = make_frame(
        ["b", "a", "c"],
        [[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]],
    )

    ids, matrix = similarity.compute_cosine_similarity(frame)

    assert ids == ["b", "a", "c"]
    assert matrix.shape == (3, 3)
    assert matrix[0, 1] == pytest.approx(0.0)
    assert matrix[0, 2] == pytest.approx(1.0 / np.sqrt(2))
    assert matrix[1, 2] == pytest.approx(1.0 / np.sqrt(2))


def test_duplicate_ids_do_not_publish_ambiguous_matrix(tmp_path):
    frame = make_frame(["001.jpg", "001.jpg"], [[1., 0.], [0., 1.]])
    status = similarity.write_similarity_outputs(tmp_path, frame, max_images=2)
    assert status["status"] == "unavailable"
    assert "duplicate" in status["reason"]
    assert not list(tmp_path.iterdir())


def test_cosine_matrix_is_symmetric_with_unit_diagonal() -> None:
    frame = make_frame(
        ["x", "y", "z"],
        [[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0], [0.2, -4.0, 1.0]],
    )

    _, matrix = similarity.compute_cosine_similarity(frame)

    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.isfinite(matrix).all()


@pytest.mark.parametrize(
    "vector",
    [[0.0, 0.0], [np.nan, 1.0], [np.inf, 1.0]],
)
def test_invalid_selected_vector_is_reported_unavailable(vector) -> None:
    frame = make_frame(["ok", "bad"], [[1.0, 0.0], vector])

    with pytest.raises(similarity.SimilarityUnavailable) as error:
        similarity.compute_cosine_similarity(frame)

    assert "bad" in str(error.value)


def test_bound_is_checked_before_dense_allocation(tmp_path, monkeypatch) -> None:
    frame = make_frame(["a", "b", "c"], [[1.0, 0.0]] * 3)
    calls: list[str] = []
    monkeypatch.setattr(
        similarity,
        "compute_cosine_similarity",
        lambda *args, **kwargs: calls.append("computed"),
    )
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(out, frame, max_images=2)

    assert status["status"] == "unavailable"
    assert calls == []
    assert "3" in status["reason"] and "2" in status["reason"]
    assert status["samples"] == 3
    assert status["max_images"] == 2
    assert not (out / "similarity_matrix.npy").exists()
    assert not (out / "similarity_heatmap.pdf").exists()


def test_matrix_csv_and_npy_round_trip(tmp_path) -> None:
    frame = make_frame(["b", "a"], [[1.0, 0.0], [0.0, 1.0]])
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(out, frame, max_images=2000)

    assert status["status"] == "written"
    matrix = np.load(out / "similarity_matrix.npy")
    table = pd.read_csv(out / "similarity_matrix.csv", index_col="id")
    assert table.index.tolist() == ["b", "a"]
    assert table.columns.tolist() == ["b", "a"]
    assert matrix.shape == (2, 2)
    assert matrix[0, 1] == pytest.approx(0.0)
    assert np.allclose(table.to_numpy(), matrix, atol=1e-6)
    # The CSV keeps the float64 values, not a six-decimal rendering.
    rows = ["b", "a"]
    similarity._write_matrix_csv(out / "exact.csv", rows, np.array([[1.0, 1.0 / 3.0], [0.0, 1.0]]))
    exact = pd.read_csv(out / "exact.csv", index_col="id")
    assert exact.iloc[0, 1] == pytest.approx(1.0 / 3.0, abs=1e-15)
    # The CSV carries the axes; a separate ids file is redundant.
    assert not (out / "similarity_ids.csv").exists()
    assert {"similarity_matrix.csv", "similarity_matrix.npy"} <= set(status["files"])
    assert status["matrix"]["csv"] == "similarity_matrix.csv"
    assert status["matrix"]["path"] == "similarity_matrix.npy"


def test_similarity_is_opt_in_by_default(tmp_path) -> None:
    frame = make_frame(["a", "b"], [[1.0, 0.0], [0.0, 1.0]])
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(out, frame)

    assert status["status"] == "not_requested"
    assert "similarity-max-images" in status["reason"]
    assert list(out.iterdir()) == []


def test_matrix_records_the_observed_value_range(tmp_path) -> None:
    frame = make_frame(
        ["a", "b", "c"], [[1.0, 0.0], [0.0, 2.0], [-3.0, 3.0]]
    )
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(out, frame, max_images=2000)

    _, matrix = similarity.compute_cosine_similarity(frame)
    observed = status["matrix"]["observed"]
    assert observed["min"] == pytest.approx(float(matrix.min()))
    assert observed["max"] == pytest.approx(float(matrix.max()))
    assert observed["mean"] == pytest.approx(float(matrix.mean()))
    assert observed["min"] < 0.0  # a cosine matrix is not clamped to [0, 1]


def test_heatmap_default_order_is_input_order(tmp_path) -> None:
    frame = make_frame(["c", "a", "b"], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(out, frame, max_images=2000)

    order = pd.read_csv(out / "similarity_heatmap_order.csv")
    assert order["id"].tolist() == ["c", "a", "b"]
    assert (out / "similarity_heatmap.pdf").is_file()
    assert status["heatmap"]["status"] == "written"
    assert status["heatmap"]["order"] == "input"


def test_hierarchical_order_is_deterministic_with_tied_vectors(tmp_path) -> None:
    # Two exact duplicate vectors per group: linkage ties must not reorder
    # leaves differently between runs, and tied groups keep input-ID order.
    frame = make_frame(
        ["d", "c", "b", "a"],
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
    )
    orders = []
    for run in range(3):
        out = tmp_path / f"run{run}"
        out.mkdir()
        status = similarity.write_similarity_outputs(
            out, frame, heatmap_order="hierarchical", max_images=2000
        )
        assert status["heatmap"]["status"] == "written"
        orders.append(pd.read_csv(out / "similarity_heatmap_order.csv")["id"].tolist())

    assert orders[0] == orders[1] == orders[2]
    assert orders[0] == ["d", "c", "b", "a"]
    # Reordering is display only: the matrix keeps embeddings.csv order.
    table = pd.read_csv(tmp_path / "run0" / "similarity_matrix.csv", index_col="id")
    assert table.index.tolist() == ["d", "c", "b", "a"]
    assert table.columns.tolist() == ["d", "c", "b", "a"]


def test_heatmap_renders_at_cap_and_is_skipped_above_it(tmp_path) -> None:
    frame = make_frame(
        ["a", "b", "c", "d"],
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]],
    )
    at = tmp_path / "at"
    at.mkdir()

    status = similarity.write_similarity_outputs(at, frame, heatmap_max_images=4, max_images=2000)

    assert status["heatmap"]["status"] == "written"
    assert (at / "similarity_heatmap.pdf").is_file()

    over = tmp_path / "over"
    over.mkdir()
    status = similarity.write_similarity_outputs(over, frame, heatmap_max_images=3, max_images=2000)

    assert status["status"] == "written"
    assert status["heatmap"] == {
        "status": "skipped",
        "reason": status["heatmap"]["reason"],
        "count": 4,
        "cap": 3,
        "order": "input",
    }
    assert status["heatmap"]["reason"]
    assert np.load(over / "similarity_matrix.npy").shape == (4, 4)
    assert not (over / "similarity_heatmap.pdf").exists()
    assert not (over / "similarity_heatmap_order.csv").exists()


def test_boundary_at_the_limit_is_written(tmp_path) -> None:
    frame = make_frame(["a", "b"], [[1.0, 0.0], [0.0, 1.0]])
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(out, frame, max_images=2)

    assert status["status"] == "written"
    assert np.load(out / "similarity_matrix.npy").shape == (2, 2)


def test_hierarchical_heatmap_records_its_linkage_and_distance(tmp_path) -> None:
    frame = make_frame(["a", "b", "c"], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(
        out, frame, heatmap_order="hierarchical", max_images=2000
    )

    assert status["heatmap"]["linkage"] == "average"
    assert status["heatmap"]["distance"] == "1 - cosine similarity"


def test_single_image_writes_matrix_and_skips_the_heatmap(tmp_path) -> None:
    frame = make_frame(["only"], [[1.0, 0.0]])
    out = tmp_path / "out"
    out.mkdir()

    status = similarity.write_similarity_outputs(out, frame, max_images=2000)

    assert status["status"] == "written"
    assert np.load(out / "similarity_matrix.npy").shape == (1, 1)
    assert status["heatmap"]["status"] == "skipped"
    assert status["heatmap"]["count"] == 1
    assert "two images" in status["heatmap"]["reason"]
    assert not (out / "similarity_heatmap.pdf").exists()


def test_unknown_heatmap_order_is_rejected_before_writing(tmp_path) -> None:
    frame = make_frame(["a", "b"], [[1.0, 0.0], [0.0, 1.0]])
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(ValueError, match="similarity-heatmap-order"):
        similarity.write_similarity_outputs(out, frame, heatmap_order="clustered")

    assert list(out.iterdir()) == []
