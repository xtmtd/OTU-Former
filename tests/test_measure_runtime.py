"""Image runtime: ordered tables, bounded parallelism and safe publication."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from measure_fixtures import (
    coco_annotation,
    rectangle,
    write_coco_case,
    write_json,
    write_mask,
)
from otuformer.downstream.measure import runtime as runtime_module
from otuformer.downstream.measure.artifacts import (
    METRICS_FILE,
    PROVENANCE_FILE,
    SECTIONS_FILE,
    SKELETON_FILE,
    SUMMARY_FILE,
)
from otuformer.downstream.measure.inputs import MeasureInputError, prepare_measure
from otuformer.downstream.measure.records import MeasureOptions
from otuformer.downstream.measure.runtime import run_measure


def mask_run(tmp_path, masks: Path, name: str, **kwargs):
    options = MeasureOptions(mask_dir=masks, out_dir=tmp_path / name, **kwargs)
    prepared = prepare_measure(options, requested={"name": name})
    return prepared


def run(prepared, name: str = "run"):
    return run_measure(
        prepared, command_line="otuformer downstream measure", requested_settings={}, effective_settings={}
    )


def two_mask_dir(tmp_path) -> Path:
    """RGBA cutouts with binary alpha: the default --mask-kind."""
    masks = tmp_path / "masks"
    first = np.zeros((6, 10, 4), dtype=np.uint8)
    first[1:5, 1:9, 3] = 255
    write_mask(masks / "a.png", first)
    second = np.zeros((8, 8, 4), dtype=np.uint8)
    second[2:6, 2:6, 3] = 255
    write_mask(masks / "b.png", second)
    return masks


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_image_directory_keeps_long_name_and_separates_same_basenames(tmp_path):
    import hashlib

    stem = "Lucanidae_Asealini_male_IMG_20260313_00001_dor_Aesalus_qiaoweipengi"
    keys = [f"{stem}.png", f"nested/{stem}.png", f"{stem}_another.png"]
    names = [runtime_module._image_directory_name(tmp_path, key) for key in keys]
    assert names[0] == f"{stem}__{hashlib.sha256(keys[0].encode()).hexdigest()[:12]}"
    assert len(set(names)) == len(keys)
    for name in names:
        (tmp_path / name).mkdir()


def test_image_directory_sanitized_names_keep_distinct_identities(tmp_path):
    keys = ["parent/a b.png", "parent/a_b.png", "parent/a_b.jpg"]
    names = [runtime_module._image_directory_name(tmp_path, key) for key in keys]
    assert all(name.startswith("a_b__") for name in names)
    assert len(set(names)) == len(keys)
    assert runtime_module._image_directory_name(tmp_path, "甲虫.png").startswith("甲虫__")


def test_image_directory_truncates_utf8_to_filesystem_byte_limit(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(runtime_module.os, "pathconf", lambda path, name: 80)
    key = "nested/" + "甲虫" * 100 + ".png"
    name = runtime_module._image_directory_name(tmp_path / "absent", key)
    suffix = "__" + hashlib.sha256(key.encode()).hexdigest()[:12]
    assert name.endswith(suffix)
    assert 77 <= len(name.encode("utf-8")) <= 80
    assert name.startswith("甲虫")
    (tmp_path / name).mkdir()


def test_visualisation_name_collision_is_rejected_before_overwrite(tmp_path, monkeypatch):
    masks = two_mask_dir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("existing")
    prepared = mask_run(tmp_path, masks, "out", visualise=True, overwrite=True)
    monkeypatch.setattr(runtime_module, "_image_directory_name", lambda *args: "collision")
    with pytest.raises(MeasureInputError, match="collision"):
        run(prepared)
    assert sentinel.read_text() == "existing"
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("policy", ["longest", "outer-span"])
def test_serial_and_spawn_equal_and_ordered(tmp_path, policy):
    masks = two_mask_dir(tmp_path)
    serial = run(mask_run(tmp_path, masks, "serial", cpus=1, save_sections=True, section_interval_policy=policy))
    parallel = run(mask_run(tmp_path, masks, "parallel", cpus=2, save_sections=True, section_interval_policy=policy))
    assert serial.exit_code == 0 and parallel.exit_code == 0
    for name in (METRICS_FILE, SECTIONS_FILE, "section_intervals.jsonl", "axes.csv"):
        one = (tmp_path / "serial" / name).read_text()
        two = (tmp_path / "parallel" / name).read_text()
        assert one == two, name
    serial_rows = read_csv(tmp_path / "serial" / METRICS_FILE)
    assert [row["image_key"] for row in serial_rows] == ["a.png", "b.png"]
    assert serial.record["diagnostics"]["successful_measurement_object_count"] == 2
    assert serial.record["outcome"] == "complete"
    summary = read_csv(tmp_path / "serial" / SUMMARY_FILE)
    assert summary[0]["metric"] == "coverage"
    assert Path(tmp_path / "serial" / PROVENANCE_FILE).is_file()
    assert (tmp_path / "serial" / "logs" / "downstream-measure.log").is_file()
    assert (tmp_path / "serial" / "metric_definitions.csv").is_file()


def test_worker_owns_all_same_image_objects(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(1, category_id=1, segmentation=[rectangle(0, 0, 5, 5)]),
            coco_annotation(2, category_id=2, segmentation=[rectangle(6, 6, 9, 9)]),
        ],
        categories=[{"id": 1, "name": "Head"}, {"id": 2, "name": "Pronotum"}],
    )
    prepared = prepare_measure(
        MeasureOptions(
            input_images_dir=images, coco_instances=source, out_dir=tmp_path / "out"
        ),
        requested={},
    )
    assert len(prepared.jobs) == 1
    assert len(prepared.jobs[0].objects) == 2
    outcome = run(prepared)
    assert outcome.exit_code == 0
    rows = read_csv(tmp_path / "out" / METRICS_FILE)
    assert len(rows) == 2
    assert {row["category_name"] for row in rows} == {"Head", "Pronotum"}
    assert len({row["object_key"] for row in rows}) == 2


def test_preflight_and_alias_overlap_preserve_sentinel(tmp_path):
    masks = two_mask_dir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("existing")
    prepared = mask_run(tmp_path, masks, "out")
    with pytest.raises(MeasureInputError):
        run(prepared)
    assert sentinel.read_text() == "existing"

    # An output inside the mask root is refused during preflight, even without
    # --overwrite, and the directory is never created.
    with pytest.raises(MeasureInputError):
        mask_run(tmp_path, masks, "masks/inside")
    assert not (masks / "inside").exists()


def test_unselected_geometry_error_is_warning_only(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(1, category_id=1, segmentation=[rectangle(0, 0, 5, 5)]),
            coco_annotation(2, category_id=2, segmentation=[]),
        ],
        categories=[{"id": 1, "name": "Head"}, {"id": 2, "name": "Elytron"}],
    )
    head = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "head",
            categories=("Head",),
        ),
        requested={},
    )
    outcome = run(head)
    assert outcome.exit_code == 0
    assert outcome.record["outcome"] == "complete"
    assert outcome.record["diagnostics"]["failed_object_count"] == 0
    assert outcome.record["diagnostics"]["source_issue_count"] == 1

    everything = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "all",
        ),
        requested={},
    )
    outcome = run(everything)
    assert outcome.exit_code == 1
    assert outcome.record["outcome"] == "partial"
    assert outcome.record["diagnostics"]["failed_object_count"] == 1
    assert outcome.record["diagnostics"]["successful_measurement_object_count"] == 1
    errors = outcome.record["diagnostics"]["object_error_rows"]
    assert [row["status"] for row in errors] == ["error"]
    assert errors[0]["reason_codes"] == ["empty_segmentation"]


def test_partial_plots_and_objects_publish_nonzero(tmp_path, monkeypatch):
    masks = two_mask_dir(tmp_path)
    original = runtime_module.render_object

    def failing_render(*args, **kwargs):
        outcomes = original(*args, **kwargs)
        first = outcomes[0]
        from otuformer.downstream.measure.records import PlotOutcome

        return (PlotOutcome(path=first.path, status="error", reason="render failed"),) + outcomes[1:]

    monkeypatch.setattr(runtime_module, "render_object", failing_render)
    prepared = mask_run(tmp_path, masks, "plots", visualise=True, cpus=1)
    outcome = run(prepared)
    assert outcome.exit_code == 1
    assert outcome.record["outcome"] == "partial"
    assert outcome.record["diagnostics"]["plot_error_count"] == 2
    assert outcome.record["diagnostics"]["successful_measurement_object_count"] == 2
    assert (tmp_path / "plots" / METRICS_FILE).is_file()
    assert (tmp_path / "plots" / PROVENANCE_FILE).is_file()


def test_unexpected_worker_failure_cancels_and_closes(tmp_path, monkeypatch):
    masks = two_mask_dir(tmp_path)
    original = runtime_module.measure_image
    calls = {"count": 0}

    def failing(job, options):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("worker exploded")
        return original(job, options)

    monkeypatch.setattr(runtime_module, "measure_image", failing)
    prepared = mask_run(tmp_path, masks, "failure", cpus=1)
    outcome = run(prepared)
    assert outcome.status == "failed"
    assert outcome.exit_code == 1
    assert outcome.record["status"] == "failed"
    assert outcome.record["failure"]["code"] == "RuntimeError"
    assert outcome.record["outcome"] is None
    # Completed first-image evidence survives; the log is closed.
    rows = read_csv(tmp_path / "failure" / METRICS_FILE)
    assert len(rows) == 1
    log = (tmp_path / "failure" / "logs" / "downstream-measure.log").read_text()
    assert "worker exploded" in log
    # Unexpected execution failures keep the stack in the persistent log.
    assert "Traceback (most recent call last)" in log


def test_success_with_valid_crowd_is_complete(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(1, segmentation=[rectangle(0, 0, 5, 5)]),
            coco_annotation(2, segmentation=[rectangle(6, 6, 9, 9)], iscrowd=1),
        ],
    )
    prepared = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "out",
        ),
        requested={},
    )
    outcome = run(prepared)
    assert outcome.exit_code == 0
    assert outcome.record["outcome"] == "complete"
    diagnostics = outcome.record["diagnostics"]
    assert diagnostics["successful_measurement_object_count"] == 1
    assert diagnostics["unsupported_crowd_count"] == 1
    assert diagnostics["failed_object_count"] == 0


class _FakeFuture:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error
        self.cancelled = False

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value

    def cancel(self):
        self.cancelled = True


def test_map_bounded_limits_and_cancels_queued_work():
    state = {"pending": 0, "peak": 0, "submitted": [], "consumed": []}

    def submit(item):
        future = _FakeFuture(value=item)
        state["pending"] += 1
        state["peak"] = max(state["peak"], state["pending"])
        state["submitted"].append(future)
        return future

    def consume(item, value):
        state["pending"] -= 1
        state["consumed"].append(value)
        if item == 1:
            raise RuntimeError("consume failed")

    with pytest.raises(RuntimeError):
        runtime_module._map_bounded(
            list(range(10)), workers=2, submit=submit, consume=consume
        )
    # The queue never exceeds 2 * workers submitted-but-unconsumed jobs.
    assert state["peak"] <= 4
    # Consume failed on item 1, so items 2 and later were queued; all are cancelled.
    unconsumed = [
        future for future in state["submitted"] if future.value not in state["consumed"]
    ]
    assert unconsumed
    assert all(future.cancelled for future in unconsumed)
    # Nothing was consumed after the failure.
    assert state["consumed"] == [0, 1]


def test_parallel_worker_failure_stops_and_reports(tmp_path, monkeypatch):
    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(1, segmentation=[rectangle(0, 0, 4, 4)]),
            coco_annotation(
                2,
                image_id=2,
                segmentation=[rectangle(0, 0, 4, 4)],
            ),
        ],
        images=[
            {"id": 1, "file_name": "a.png", "width": 20, "height": 20},
            {"id": 2, "file_name": "b.png", "width": 20, "height": 20},
        ],
    )
    from measure_fixtures import write_image

    write_image(images / "b.png")
    prepared = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "out",
            cpus=2,
        ),
        requested={},
    )
    assert len(prepared.jobs) == 2
    # Drift after the pre-output check must still be rejected by the worker.
    verify = runtime_module._verify_sources
    def change_after_check(value):
        verify(value)
        (images / 'b.png').unlink()
    monkeypatch.setattr(runtime_module, '_verify_sources', change_after_check)
    outcome = run(prepared)
    assert outcome.status == "failed"
    assert outcome.exit_code == 1
    assert outcome.record["outcome"] is None
    assert outcome.record["failure"]["code"] in (
        "FileNotFoundError",
        "SnapshotDriftError",
    )


def test_sections_are_optional(tmp_path):
    masks = two_mask_dir(tmp_path)
    default = run(mask_run(tmp_path, masks, "plain", cpus=1))
    assert default.exit_code == 0
    assert not (tmp_path / "plain" / SECTIONS_FILE).exists()
    assert not (tmp_path / "plain" / "section_intervals.jsonl").exists()
    assert default.record["diagnostics"]["sections_saved"] is False
    paths = {item["path"] for item in default.record["artifacts"]}
    assert SECTIONS_FILE not in paths

    saved = run(mask_run(tmp_path, masks, "with-sections", cpus=1, save_sections=True))
    assert saved.exit_code == 0
    assert (tmp_path / "with-sections" / SECTIONS_FILE).is_file()
    assert (tmp_path / "with-sections" / "section_intervals.jsonl").is_file()
    assert saved.record["diagnostics"]["sections_saved"] is True
    paths = {item["path"] for item in saved.record["artifacts"]}
    assert SECTIONS_FILE in paths


def test_consumed_image_results_are_released(tmp_path, monkeypatch):
    import gc
    import weakref

    masks = tmp_path / "many"
    for index in range(3):
        block = np.zeros((6, 8, 4), dtype=np.uint8)
        block[1:5, 1:7, 3] = 255
        write_mask(masks / f"m{index}.png", block)

    refs: list[weakref.ref] = []
    alive_after_absorb: list[int] = []
    real_measure = runtime_module.measure_image
    real_absorb = runtime_module._absorb

    def tracking_measure(job, options):
        result = real_measure(job, options)
        refs.append(weakref.ref(result))
        return result

    def tracking_absorb(aggregate, result):
        real_absorb(aggregate, result)
        gc.collect()
        alive_after_absorb.append(sum(1 for ref in refs if ref() is not None))

    monkeypatch.setattr(runtime_module, "measure_image", tracking_measure)
    monkeypatch.setattr(runtime_module, "_absorb", tracking_absorb)
    outcome = run(mask_run(tmp_path, masks, "release", cpus=1))
    assert outcome.exit_code == 0
    assert len(refs) == 3
    # Each image's evidence is released once its tables are written; only the
    # image being absorbed may still be alive.
    assert max(alive_after_absorb) <= 2


def test_failed_run_reports_the_evidence_that_completed(tmp_path, monkeypatch):
    masks = two_mask_dir(tmp_path)
    prepared = mask_run(tmp_path, masks, "partial", visualise=True, cpus=1)
    # The second image disappears after the pre-output recheck, failing mid-run.
    verify = runtime_module._verify_sources
    def change_after_check(value):
        verify(value)
        (masks / 'b.png').unlink()
    monkeypatch.setattr(runtime_module, '_verify_sources', change_after_check)
    outcome = run(prepared)
    assert outcome.status == "failed"
    assert outcome.exit_code == 1
    diagnostics = outcome.record["diagnostics"]
    assert diagnostics["image_job_count"] == 1
    assert diagnostics["successful_measurement_object_count"] == 1
    from otuformer.downstream.measure.visualization import figure_names
    assert diagnostics["plot_count"] == len(figure_names())
    assert diagnostics["plot_error_count"] == 0
    assert len(diagnostics["worker_policies"]) == 1
    # The record describes the attempt, not only the completed prefix.
    assert diagnostics["cpus_requested"] == 1
    assert diagnostics["cpus_effective"] == 1
    assert diagnostics["duration_seconds"] > 0.0
    # The completed tables and figures survive and are consistent with the record.
    rows = read_csv(tmp_path / "partial" / METRICS_FILE)
    assert len(rows) == 1
    saved = [item["path"] for item in diagnostics["plots"]]
    assert all((tmp_path / "partial" / path).is_file() for path in saved)
    artifacts = {item["path"] for item in outcome.record["artifacts"]}
    assert set(saved) <= artifacts


def test_figure_directory_failure_keeps_measurements(tmp_path, monkeypatch):
    from pathlib import Path as _Path

    masks = two_mask_dir(tmp_path)
    real_mkdir = _Path.mkdir

    def failing_mkdir(self, *args, **kwargs):
        if self.name == "visualisations":
            raise PermissionError("figure directory denied")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(_Path, "mkdir", failing_mkdir)
    prepared = mask_run(tmp_path, masks, "figfail", visualise=True, cpus=1)
    outcome = run(prepared)
    assert outcome.status == "completed"
    assert outcome.exit_code == 1
    assert outcome.record["outcome"] == "partial"
    diagnostics = outcome.record["diagnostics"]
    assert diagnostics["successful_measurement_object_count"] == 2
    from otuformer.downstream.measure.visualization import figure_names
    assert diagnostics["plot_error_count"] == 2 * len(figure_names())
    assert all(item["status"] == "error" for item in diagnostics["plots"])
    # Numerical evidence is written even though no figure could be.
    assert len(read_csv(tmp_path / "figfail" / METRICS_FILE)) == 2
    assert not (tmp_path / "figfail" / "visualisations").exists()
    # A failed figure never appears as a published artifact.
    assert not any(
        item["path"].startswith("visualisations/")
        for item in outcome.record["artifacts"]
    )


def test_saved_figures_are_hashed_artifacts(tmp_path):
    import hashlib

    masks = two_mask_dir(tmp_path)
    prepared = mask_run(tmp_path, masks, "plots-ok", visualise=True, cpus=1)
    outcome = run(prepared)
    assert outcome.exit_code == 0
    saved = [
        item["path"]
        for item in outcome.record["diagnostics"]["plots"]
        if item["status"] == "saved"
    ]
    from otuformer.downstream.measure.visualization import figure_names
    assert len(saved) == 2 * len(figure_names())
    artifacts = {item["path"]: item for item in outcome.record["artifacts"]}
    for relative in saved:
        entry = artifacts[relative]
        data = (tmp_path / "plots-ok" / relative).read_bytes()
        assert entry["bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["bytes"] > 0


def test_no_objects_or_valid_crowd_only(tmp_path):
    masks = tmp_path / "empty"
    write_mask(masks / "empty.png", np.zeros((5, 5), dtype=np.uint8))
    outcome = run(mask_run(tmp_path, masks, "empty-out"))
    assert outcome.exit_code == 1
    assert outcome.record["outcome"] == "no_measurable_objects"
    assert outcome.record["diagnostics"]["failed_object_count"] == 1
    assert outcome.record["diagnostics"]["successful_measurement_object_count"] == 0

    images, source = write_coco_case(
        tmp_path,
        [
            coco_annotation(
                1, segmentation=[rectangle(0, 0, 5, 5)], iscrowd=1
            )
        ],
    )
    crowd = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "crowd",
        ),
        requested={},
    )
    outcome = run(crowd)
    assert outcome.exit_code == 1
    assert outcome.record["outcome"] == "no_measurable_objects"
    assert outcome.record["diagnostics"]["unsupported_crowd_count"] == 1
    assert outcome.record["diagnostics"]["failed_object_count"] == 0
    assert outcome.record["diagnostics"]["object_error_rows"][0]["status"] == (
        "unsupported_crowd_individual_measurement"
    )


def test_crowd_only_skeleton_request_manifest(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [coco_annotation(1, segmentation=[rectangle(0, 0, 5, 5)], iscrowd=1)],
    )
    off = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "off",
        ),
        requested={},
    )
    outcome = run(off)
    assert outcome.exit_code == 1
    assert not (tmp_path / "off" / SKELETON_FILE).exists()

    on = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "on",
            skeleton_prune_length_px=2.0,
        ),
        requested={},
    )
    outcome = run(on)
    assert outcome.exit_code == 1
    assert (tmp_path / "on" / SKELETON_FILE).is_file()
    assert (tmp_path / "on" / SKELETON_FILE).read_text() == ""


def test_snapshot_drift(tmp_path):
    masks = two_mask_dir(tmp_path)
    prepared = mask_run(tmp_path, masks, "drift", cpus=1)
    changed = np.zeros((6, 10), dtype=np.uint8)
    changed[2:4, 2:4] = 1
    write_mask(masks / "a.png", changed)
    with pytest.raises(MeasureInputError, match='changed after preflight'):
        run(prepared)
    assert not (tmp_path / 'drift').exists()


def test_source_file_drift_is_rejected_before_output(tmp_path):
    images, source = write_coco_case(
        tmp_path,
        [coco_annotation(1, segmentation=[rectangle(0, 0, 5, 5)])],
    )
    prepared = prepare_measure(
        MeasureOptions(
            input_images_dir=images,
            coco_instances=source,
            out_dir=tmp_path / "out",
        ),
        requested={},
    )
    payload = json.loads(source.read_text())
    payload["annotations"][0]["area"] = 12.0
    write_json(source, payload)
    with pytest.raises(MeasureInputError):
        run(prepared)
    assert not (tmp_path / "out").exists()


def test_supported_threadpools_limited_during_compute(tmp_path):
    masks = two_mask_dir(tmp_path)
    outcome = run(mask_run(tmp_path, masks, "threads", cpus=1))
    assert outcome.exit_code == 0
    policies = outcome.record["diagnostics"]["worker_policies"]
    assert policies
    for policy in policies:
        assert policy["all_single_threaded"] is True
        for pool in policy["threadpools"]:
            assert pool["num_threads"] == 1
    # Discovery that finds nothing is recorded as such, not claimed as a one-thread pool.
    if not policies[0]["threadpools"]:
        assert policies[0]["supported_pools"] == 0


@pytest.mark.parametrize("interactive", [False, True])
def test_progress_is_terminal_only_and_not_saved(tmp_path, monkeypatch, capsys, interactive):
    monkeypatch.setattr(runtime_module, "show_progress_bar", lambda: interactive)
    masks = two_mask_dir(tmp_path)
    outcome = run(mask_run(tmp_path, masks, "out", cpus=1))
    assert outcome.exit_code == 0
    log = (tmp_path / "out" / "logs" / "downstream-measure.log").read_text()
    assert "progress 1/2 images" not in log
    assert "progress 2/2 images" not in log
    assert "Measure:" not in log
    assert "\r" not in log
    assert "measuring 2 image(s)" in log
    assert "measurement results: 2 measured" in log
    captured = capsys.readouterr()
    assert ("Measure:" in captured.err) == interactive


def test_progress_bar_requires_an_interactive_terminal(monkeypatch):
    class _NotATerminal:
        def isatty(self):
            return False

    class _Terminal:
        def isatty(self):
            return True

    monkeypatch.setattr(runtime_module.sys, "stderr", _NotATerminal())
    assert runtime_module.show_progress_bar() is False
    monkeypatch.setattr(runtime_module.sys, "stderr", _Terminal())
    assert runtime_module.show_progress_bar() is True
    # A logger-wrapped stream without isatty is treated as non-interactive.
    monkeypatch.setattr(runtime_module.sys, "stderr", object())
    assert runtime_module.show_progress_bar() is False


@pytest.mark.parametrize("cpus", [1, 2])
def test_visualisation_paths_are_run_relative(tmp_path, cpus):
    import hashlib

    masks = two_mask_dir(tmp_path)
    prepared = mask_run(tmp_path, masks, "plots", visualise=True, cpus=cpus)
    outcome = run(prepared)
    assert outcome.exit_code == 0
    paths = [item["path"] for item in outcome.record["diagnostics"]["plots"]]
    assert paths and all(path.startswith("visualisations/") for path in paths)
    assert all((tmp_path / "plots" / path).is_file() for path in paths)
    from otuformer.downstream.measure.visualization import figure_names
    assert len(paths) == 2 * len(figure_names())
    expected = {
        Path(key).stem + "__" + hashlib.sha256(key.encode()).hexdigest()[:12]
        for key in ("a.png", "b.png")
    }
    assert {Path(path).parts[1] for path in paths} == expected
