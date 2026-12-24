"""Per-image measurement core, bounded execution and publication lifecycle.

Object outcome precedence is error, then valid-crowd-unsupported, then measured.
Workers own their image's masks and figures; the parent owns ordering, tables,
progress, logging and the final run record.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import traceback
import time
import shutil
from dataclasses import replace
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from otuformer.utils.progress import progress as _progress

from otuformer.data.provenance import SnapshotDriftError, read_verified_bytes
from otuformer.utils.io import (
    check_output_dir,
    prepare_output_dir,
    write_json_atomic,
)
from otuformer.utils.logging import TeeLogger, log_block

from .artifacts import (
    AXES_FILE,
    DEFINITIONS_FILE,
    INTERVALS_FILE,
    LOG_FILE,
    METRICS_FILE,
    PROVENANCE_FILE,
    SECTIONS_FILE,
    SKELETON_FILE,
    SUMMARY_FILE,
    MeasurementTables,
    _artifact_entry,
    build_measure_record,
    summarize_metrics,
    write_definitions,
    write_summary,
)
from .filtering import filter_profile, profile_summaries, screen_profile
from .joint import joint_support
from .diagnostics import compact_support, aggregate_evidence
from .geometry import GeometryError, measure_region, reference_axes, sample_sections
from .inputs import MeasureInputError, decode_job, validate_output_separation
from .records import (
    STATUS_ERROR,
    STATUS_MEASURED,
    STATUS_UNSUPPORTED_CROWD,
    ImageJob,
    ImageResult,
    MeasureOptions,
    ObjectRef,
    ObjectResult,
    PlotOutcome,
    PreparedRun,
    RunOutcome,
)
from .skeleton import measure_skeleton
from .visualization import render_object

VISUALISATION_DIR = "visualisations"

_THREAD_LIMITER = None


# --- per-object core -------------------------------------------------------


def _error_result(ref: ObjectRef, codes: tuple[str, ...]) -> ObjectResult:
    return ObjectResult(
        ref=ref,
        status=STATUS_ERROR,
        reason_codes=codes,
        metrics={},
        frame=None,
        profiles=(),
        filters=(),
        raw_summaries=(),
        filtered_summaries=(),
        skeleton=None,
    )


def measure_object(
    ref: ObjectRef,
    mask: np.ndarray | None,
    options: MeasureOptions,
    *,
    override_angle_deg: float | None = None,
    pixel_size_um: float | None = None,
) -> ObjectResult:
    """Classify one object and compute its evidence in the original pixel frame."""
    if ref.issues:
        return _error_result(ref, tuple(issue.code for issue in ref.issues))
    if mask is None:
        return _error_result(ref, ("missing_mask",))
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return _error_result(ref, ("empty_mask",))
    if ref.iscrowd == 1:
        # Valid crowd masks describe several individuals; no individual geometry.
        return ObjectResult(
            ref=ref,
            status=STATUS_UNSUPPORTED_CROWD,
            reason_codes=("crowd_individual_measurement_unsupported",),
            metrics={},
            frame=None,
            profiles=(),
            filters=(),
            raw_summaries=(),
            filtered_summaries=(),
            skeleton=None,
        )
    try:
        metrics = measure_region(mask)
        frame = reference_axes(mask, override_angle_deg=override_angle_deg)
    except GeometryError as exc:
        return _error_result(ref, (exc.code,))

    profiles = []
    filters = []
    raw_summaries = []
    filtered_summaries = []
    for axis_id in (1, 2):
        profile = sample_sections(
            mask, frame, axis_id=axis_id, step_px=options.section_step_px,
            interval_policy=options.section_interval_policy,
        )
        result = filter_profile(
            profile,
            mode=options.section_filter,
            window_fraction=options.filter_window_fraction,
            mad_multiplier=options.filter_mad_multiplier,
            max_excursion_fraction=options.filter_max_excursion_fraction,
        )
        raw, filtered = profile_summaries(profile, result)
        profiles.append(profile)
        filters.append(result)
        raw_summaries.append(raw)
        filtered_summaries.append(filtered)

    if options.section_cross_axis_policy == 'none':
        from .records import JointResult
        joint = JointResult('disabled', 'disabled', 'not_requested', 'disabled', 'none')
    else:
        joint = joint_support(mask, frame, policy=options.section_cross_axis_policy,
                              interval_policy=options.section_interval_policy, profiles=tuple(profiles))
    screens = tuple(screen_profile(p, f, low_ratio=options.filter_low_valley_ratio,
                                   high_ratio=options.filter_high_valley_ratio) for p, f in zip(profiles, filters))
    joint_filters = tuple(filter_profile(p, mode=options.section_filter,
        window_fraction=options.filter_window_fraction, mad_multiplier=options.filter_mad_multiplier,
        max_excursion_fraction=options.filter_max_excursion_fraction) for p in joint.profiles)
    joint_summaries = tuple(profile_summaries(p, f) for p, f in zip(joint.profiles, joint_filters))
    joint = replace(joint, filters=joint_filters, raw_summaries=tuple(s[0] for s in joint_summaries),
                    filtered_summaries=tuple(s[1] for s in joint_summaries))
    joint_screens = tuple(screen_profile(p, f, low_ratio=options.filter_low_valley_ratio,
                                       high_ratio=options.filter_high_valley_ratio) for p, f in zip(joint.profiles, joint_filters))
    skeleton = None
    if options.skeleton_enabled:
        skeleton = measure_skeleton(
            mask,
            prune_length_px=options.skeleton_prune_length_px,
            pixel_size_um=pixel_size_um,
        )
    return ObjectResult(
        ref=ref,
        status=STATUS_MEASURED,
        reason_codes=(),
        metrics=metrics,
        frame=frame,
        profiles=tuple(profiles),
        joint=joint,
        screens=screens,
        joint_screens=joint_screens,
        filters=tuple(filters),
        raw_summaries=tuple(raw_summaries),
        filtered_summaries=tuple(filtered_summaries),
        skeleton=skeleton,
    )


# --- per-image core --------------------------------------------------------


def measure_image(job: ImageJob, options: MeasureOptions) -> ImageResult:
    """Decode one image once, then measure and optionally draw its objects."""
    decoded = decode_job(job)
    photo = _load_photo(job) if options.visualise and job.background is not None else None
    results: list[ObjectResult] = []
    plots: list[PlotOutcome] = []
    for ref, mask in decoded:
        result = measure_object(
            ref,
            mask,
            options,
            override_angle_deg=job.overrides.get(ref.object_key),
            pixel_size_um=job.pixel_size_um,
        )
        if options.visualise and result.status == STATUS_MEASURED and mask is not None:
            directory = _object_directory(Path(options.out_dir), job, result)
            outcomes = render_object(
                photo,
                mask,
                result,
                out_dir=directory,
                pixel_size_um=job.pixel_size_um,
            )
            for outcome in outcomes:
                plots.append(
                    PlotOutcome(
                        path=(
                            Path(directory.relative_to(Path(options.out_dir)))
                            / outcome.path
                        ).as_posix(),
                        status=outcome.status,
                        reason=outcome.reason,
                        diagnostics=outcome.diagnostics,
                    )
                )
        if result.status == STATUS_MEASURED and mask is not None:
            result = compact_support(result, options.out_dir, mask.shape, options.save_sections)
        results.append(result)
    return ImageResult(
        image_key=job.image_key,
        objects=tuple(results),
        plots=tuple(plots),
        used_files=_used_files(job),
        worker_policy=worker_policy(),
    )


def _used_files(job: ImageJob) -> tuple[Any, ...]:
    files = [job.snapshot]
    if job.background is not None and job.background != job.snapshot:
        files.append(job.background)
    return tuple(files)


def _load_photo(job: ImageJob) -> np.ndarray | None:
    """Optional co-registered background; a decode failure never gates measurement."""
    from PIL import Image

    try:
        data = read_verified_bytes(job.background)
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return np.asarray(image.convert("RGB"))
    except (OSError, ValueError):
        return None


def _safe_stem(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    cleaned = cleaned.lstrip("._-")[:48]
    return cleaned or fallback


def _image_directory_name(out_dir: Path, image_key: str) -> str:
    stem = re.sub(r"[^\w.-]+", "_", Path(image_key).stem).lstrip("._-") or "image"
    suffix = "__" + hashlib.sha256(image_key.encode("utf-8")).hexdigest()[:12]
    ancestor = out_dir / VISUALISATION_DIR
    while not ancestor.exists():
        ancestor = ancestor.parent
    # Windows has no pathconf; use the usual 255-byte component ceiling there.
    limit = os.pathconf(ancestor, "PC_NAME_MAX") if hasattr(os, "pathconf") else 255
    if limit <= len(suffix):
        raise MeasureInputError("visualisation_name_limit", "image directory byte limit is too small")
    prefix = stem.encode("utf-8")[: limit - len(suffix)].decode("utf-8", errors="ignore")
    return prefix + suffix


def _object_directory(out_dir: Path, job: ImageJob, result: ObjectResult) -> Path:
    image_stem = _image_directory_name(out_dir, job.image_key)
    ref = result.ref
    if ref.category_name:
        label = f"{_safe_stem(ref.category_name, 'category')}__ann-{ref.annotation_id}"
    else:
        label = f"unlabelled__label-{ref.label_id}"
    digest = hashlib.sha256(ref.object_key.encode("utf-8")).hexdigest()
    return out_dir / VISUALISATION_DIR / image_stem / f"{label}__{digest}"


# --- numerical thread policy ----------------------------------------------


def _load_numerical_backends() -> None:
    """Import and touch the backends a measurement actually uses."""
    import scipy.ndimage  # noqa: F401
    import scipy.sparse.csgraph  # noqa: F401
    from skimage.measure import regionprops  # noqa: F401
    from skimage.morphology import skeletonize  # noqa: F401

    numpy_probe = np.array([[1.0, 0.5], [0.5, 2.0]])
    np.linalg.eigh(numpy_probe)
    np.histogram(np.array([0.0, 1.0]), bins=2)


def _apply_thread_limits() -> None:
    """Clamp every observable native pool to one thread for this process."""
    global _THREAD_LIMITER
    if _THREAD_LIMITER is not None:
        return
    from threadpoolctl import threadpool_limits

    _THREAD_LIMITER = threadpool_limits(limits=1)
    _THREAD_LIMITER.__enter__()


def _worker_initializer() -> None:
    _load_numerical_backends()
    _apply_thread_limits()


def worker_policy() -> dict[str, Any]:
    """Observed process and native-thread state, never part of numeric equality."""
    try:
        from threadpoolctl import threadpool_info

        pools = [
            {
                "user_api": entry.get("user_api"),
                "internal_api": entry.get("internal_api"),
                "num_threads": int(entry.get("num_threads", 0)),
            }
            for entry in threadpool_info()
        ]
    except Exception:  # pragma: no cover - defensive
        pools = []
    return {
        "pid": os.getpid(),
        "threadpools": pools,
        "supported_pools": len(pools),
        "all_single_threaded": all(pool["num_threads"] == 1 for pool in pools),
    }


# --- execution -------------------------------------------------------------


def _effective_cpus(options: MeasureOptions, job_count: int) -> int:
    return max(1, min(int(options.cpus), max(1, job_count)))


def _map_bounded(
    items: Iterable[Any],
    *,
    workers: int,
    submit,
    consume,
) -> None:
    """Run ``items`` with at most ``2 * workers`` submitted-but-unconsumed jobs.

    On any failure the queued futures are cancelled before the exception leaves,
    so unattempted work never starts another figure or table write.
    """
    pending: deque[tuple[Any, Any]] = deque()
    try:
        for item in items:
            while len(pending) >= 2 * workers:
                queued, future = pending.popleft()
                consume(queued, future.result())
            pending.append((item, submit(item)))
        while pending:
            queued, future = pending.popleft()
            consume(queued, future.result())
    except BaseException:
        for _queued, future in pending:
            future.cancel()
        pending.clear()
        raise


def _new_aggregate() -> dict[str, Any]:
    return {
        "cpus_requested": 0,
        "cpus_effective": 0,
        "duration_seconds": 0.0,
        "image_job_count": 0,
        "successful_measurement_object_count": 0,
        "failed_object_count": 0,
        "unsupported_crowd_count": 0,
        "plot_count": 0,
        "plot_error_count": 0,
        "plots": [],
        "object_error_rows": [],
        "worker_policies": [],
        "section_diagnostics": [],
    }


def _absorb(aggregate: dict[str, Any], result: ImageResult) -> None:
    """Keep only the lightweight facts diagnostics need, not the evidence arrays."""
    aggregate["image_job_count"] += 1
    aggregate["worker_policies"].append(result.worker_policy)
    for item in result.objects:
        if item.status == STATUS_MEASURED:
            aggregate["section_diagnostics"].append(aggregate_evidence(item))
            aggregate["successful_measurement_object_count"] += 1
            continue
        if item.status == STATUS_ERROR:
            aggregate["failed_object_count"] += 1
        elif item.status == STATUS_UNSUPPORTED_CROWD:
            aggregate["unsupported_crowd_count"] += 1
        aggregate["object_error_rows"].append(
            {
                "object_key": item.ref.object_key,
                "image_key": item.ref.image_key,
                "status": item.status,
                "reason_codes": list(item.reason_codes),
            }
        )
    for plot in result.plots:
        aggregate["plot_count"] += 1
        if plot.status == "error":
            aggregate["plot_error_count"] += 1
        aggregate["plots"].append(
            {
                "path": plot.path,
                "status": plot.status,
                "reason": plot.reason,
                "diagnostics": plot.diagnostics,
            }
        )


def _execute(
    prepared: PreparedRun,
    tables: MeasurementTables,
    aggregate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    options = prepared.options
    jobs = list(prepared.jobs)
    total = len(jobs)
    workers = _effective_cpus(options, total)
    print(
        f"measuring {total} image(s) with {workers} worker(s)"
        + (" (serial)" if workers == 1 else "")
    )
    started = time.monotonic()
    if aggregate is None:
        aggregate = _new_aggregate()
    aggregate["cpus_requested"] = int(options.cpus)
    aggregate["cpus_effective"] = workers

    def consume(job: ImageJob, result: ImageResult) -> None:
        _absorb(aggregate, result)
        tables.append_image(job, result)
        bar.update(1)

    # Progress stays on stderr, outside the stdout run log.
    bar = _progress(
        total=total,
        desc="Measure",
        ncols=120,
        disable=not show_progress_bar(),
        file=sys.stderr,
    )
    try:
        if workers == 1:
            _load_numerical_backends()
            _apply_thread_limits()
            for job in jobs:
                consume(job, measure_image(job, options))
        else:
            context = get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=context,
                initializer=_worker_initializer,
            ) as pool:
                try:
                    _map_bounded(
                        jobs,
                        workers=workers,
                        submit=lambda job: pool.submit(_worker_measure, job, options),
                        consume=consume,
                    )
                except BaseException:
                    # Already-running workers cannot be killed safely; queued work
                    # is cancelled and the pool shuts down without new submissions.
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
    finally:
        bar.close()
        # The elapsed time and worker settings describe the attempt, so a failed
        # or interrupted run reports them too.
        aggregate["duration_seconds"] = round(time.monotonic() - started, 3)
    print(f"measured {total} image(s) in {aggregate['duration_seconds']:.2f} s")
    return aggregate


def _worker_measure(job: ImageJob, options: MeasureOptions) -> ImageResult:
    """Picklable worker entry point; the initializer already limited threads."""
    return measure_image(job, options)


def show_progress_bar() -> bool:
    """Only an interactive terminal gets a bar; redirected output stays clean."""
    terminal = getattr(sys.stderr, "terminal", sys.stderr)
    return bool(getattr(terminal, "isatty", lambda: False)())


def _diagnostics(prepared: PreparedRun, aggregate: dict[str, Any]) -> dict[str, Any]:
    coverage = [
        {
            "source_id": entry["source_id"],
            "category_id": entry["category_id"],
            "category_name": entry["category_name"],
            "category_annotation_count": entry["annotation_count"],
            "category_annotated_image_count": len(entry["annotated_image_keys"]),
            "category_coverage_fraction": (
                len(entry["annotated_image_keys"]) / prepared.selected_image_count
                if prepared.selected_image_count
                else None
            ),
        }
        for entry in prepared.category_inventory
    ]
    return {
        "selected_image_count": prepared.selected_image_count,
        "image_job_count": aggregate["image_job_count"],
        "successful_measurement_object_count": aggregate[
            "successful_measurement_object_count"
        ],
        "failed_object_count": aggregate["failed_object_count"],
        "unsupported_crowd_count": aggregate["unsupported_crowd_count"],
        "sections_saved": bool(prepared.options.save_sections),
        "plot_count": aggregate["plot_count"],
        "plot_error_count": aggregate["plot_error_count"],
        "plots": aggregate["plots"],
        "object_error_rows": aggregate["object_error_rows"],
        "coverage": coverage,
        "view_warnings": [
            issue.message
            for issue in prepared.source_diagnostics
            if issue.code in ("invalid_view_metadata", "conflicting_view_metadata")
        ],
        "source_issue_count": len(prepared.source_diagnostics),
        "cpus_requested": aggregate["cpus_requested"],
        "cpus_effective": aggregate["cpus_effective"],
        "duration_seconds": aggregate["duration_seconds"],
        "worker_policies": aggregate["worker_policies"],
        "section_diagnostics": aggregate["section_diagnostics"],
    }


ENCODING_CODES = frozenset(
    {
        "unsupported_mask_mode",
        "unsupported_mask_format",
        "nonbinary_mask",
        "nonbinary_alpha",
        "unsupported_label_depth",
    }
)


def _encoding_mismatch_only(diagnostics: dict[str, Any]) -> bool:
    rows = diagnostics.get("object_error_rows") or ()
    return bool(rows) and all(
        set(row.get("reason_codes") or ()) <= ENCODING_CODES for row in rows
    )


def _outcome(
    prepared: PreparedRun, diagnostics: dict[str, Any]
) -> tuple[str, str | None, int]:
    measured = diagnostics["successful_measurement_object_count"]
    failed = diagnostics["failed_object_count"]
    plot_errors = diagnostics["plot_error_count"]
    if measured == 0:
        return "completed", "no_measurable_objects", 1
    # Valid crowds are warning-only beside measurable objects; only local object
    # errors and requested-figure failures make a run partial.
    if failed > 0 or plot_errors > 0:
        return "completed", "partial", 1
    return "completed", "complete", 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _verify_sources(prepared: PreparedRun) -> None:
    snapshots = list(prepared.source_snapshots)
    for job in prepared.jobs:
        snapshots.append(job.snapshot)
        if prepared.options.visualise and job.background is not None:
            snapshots.append(job.background)
    seen = set()
    for snapshot in snapshots:
        key = (snapshot.path.resolve(), snapshot.sha256)
        if key in seen:
            continue
        seen.add(key)
        try:
            read_verified_bytes(snapshot)
        except SnapshotDriftError as exc:
            raise MeasureInputError(
                "input_changed", f"an input changed after preflight: {exc}"
            ) from exc


def run_measure(
    prepared: PreparedRun,
    *,
    command_line: str,
    requested_settings: dict[str, Any],
    effective_settings: dict[str, Any],
) -> RunOutcome:
    """Execute the prepared run and publish ordered artifacts atomically."""
    options = prepared.options
    out_dir = Path(options.out_dir)
    validate_output_separation(out_dir, input_roots=prepared.protected_paths)
    _verify_sources(prepared)
    if options.visualise:
        names: dict[str, str] = {}
        for job in prepared.jobs:
            name = _image_directory_name(out_dir, job.image_key)
            if name in names and names[name] != job.image_key:
                raise MeasureInputError(
                    "visualisation_name_collision",
                    f"visualisation directory collision: {names[name]!r} and {job.image_key!r}",
                )
            names[name] = job.image_key
    try:
        check_output_dir(
            out_dir, overwrite=options.overwrite, protected_paths=prepared.protected_paths
        )
    except FileExistsError as exc:
        raise MeasureInputError("output_exists", str(exc)) from exc
    except ValueError as exc:
        raise MeasureInputError("output_overlap", str(exc)) from exc
    prepare_output_dir(
        out_dir, overwrite=options.overwrite, protected_paths=prepared.protected_paths
    )

    started_at = _utc_now()
    logger = TeeLogger(out_dir / LOG_FILE)
    terminal = sys.stdout
    sys.stdout = logger
    tables: MeasurementTables | None = None
    artifacts: list[dict[str, Any]] = []
    # Created before work starts so a failure still reports what did complete.
    aggregate = _new_aggregate()
    diagnostics: dict[str, Any] = {}
    status, outcome, exit_code = "completed", "complete", 0
    failure: dict[str, Any] | None = None
    publication = {}
    finalization_errors = []
    try:
        print(command_line)
        log_block("Requested settings", requested_settings)
        log_block("Effective settings", effective_settings)
        _write_record(
            prepared,
            out_dir,
            status="running",
            outcome=None,
            started_at=started_at,
            ended_at=None,
            artifacts=(),
            diagnostics={},
            failure=None,
        )
        tables = MeasurementTables(
            out_dir,
            skeleton_enabled=options.skeleton_enabled,
            save_sections=options.save_sections,
        )
        _execute(prepared, tables, aggregate)
        artifacts.extend(tables.close())
        publication = tables.publication
        finalization_errors.extend(tables.close_errors)
        if tables.close_errors:
            raise OSError('measurement output finalization failed')
        for entry in artifacts:
            print(f"[Saved] {out_dir / entry['path']}")
        summary_rows = summarize_metrics(
            out_dir / METRICS_FILE,
            prepared.category_inventory,
            prepared.selected_image_count,
        )
        _publish_final_table(out_dir / SUMMARY_FILE, write_summary, summary_rows)
        _publish_final_table(out_dir / DEFINITIONS_FILE, write_definitions)
        for final_table in (SUMMARY_FILE, DEFINITIONS_FILE):
            print(f"[Saved] {out_dir / final_table}")
        diagnostics = _diagnostics(prepared, aggregate)
        status, outcome, exit_code = _outcome(prepared, diagnostics)
        print(
            "measurement results: "
            f"{diagnostics['successful_measurement_object_count']} measured, "
            f"{diagnostics['failed_object_count']} failed, "
            f"{diagnostics['unsupported_crowd_count']} unsupported crowd, "
            f"{diagnostics['plot_error_count']} plot error(s)"
        )
        if (
            diagnostics["successful_measurement_object_count"] == 0
            and _encoding_mismatch_only(diagnostics)
        ):
            print(
                "every mask was rejected for its PNG encoding: --mask-kind "
                "defaults to alpha (RGBA with binary alpha); pass --mask-kind "
                "binary for 0/1 or 0/255 grayscale masks, or --mask-kind labels "
                "for integer ids"
            )
    except KeyboardInterrupt:
        status, outcome, exit_code = "interrupted", None, 130
        failure = {"code": "interrupted", "message": "measurement was interrupted"}
        print("interrupted: no success record is published")
    except Exception as exc:  # unexpected work failure: abort, keep partial evidence
        status, outcome, exit_code = "failed", None, 1
        failure = {"code": type(exc).__name__, "message": str(exc)}
        for key in ('object_key', 'image_key', 'artifact', 'stage'):
            if getattr(exc, key, None) is not None:
                failure[key] = getattr(exc, key)
        print(f"measurement failed: {type(exc).__name__}: {exc}")
        sys.stdout.write(traceback.format_exc())
    finally:
        try:
            if tables is not None:
                artifacts.extend(tables.close())
                publication = tables.publication
                for error in tables.close_errors:
                    if error not in finalization_errors:
                        finalization_errors.append(error)
        except Exception as exc:
            finalization_errors.append({'stage': 'tables_close', 'message': str(exc)})
        finally:
            sys.stdout = terminal
            try:
                logger.close()
            except Exception as exc:
                finalization_errors.append({'stage': 'log_close', 'message': str(exc)})
        shutil.rmtree(out_dir / '.joint-spools', ignore_errors=True)
    if finalization_errors:
        status, outcome, exit_code = 'failed', None, 1
        if failure is None:
            failure = {'code': 'finalization_failed', 'message': 'output finalization failed'}
    if status != "completed":
        # Keep the evidence that did complete before the failure.
        diagnostics = _diagnostics(prepared, aggregate)
    diagnostics['publication'] = publication
    diagnostics['finalization_errors'] = finalization_errors
    artifacts = _closed_artifacts(
        out_dir,
        artifacts,
        invalid_artifacts={name for name, state in publication.get('tables', {}).items() if state['validity'] == 'invalid'},
        errors=finalization_errors,
        saved_plots=[
            entry["path"]
            for entry in diagnostics.get("plots", ())
            if entry.get("status") == "saved"
        ],
    )
    if finalization_errors:
        status, outcome, exit_code = 'failed', None, 1
        if failure is None:
            failure = {'code': 'finalization_failed', 'message': 'output finalization failed'}
    ended_at = _utc_now()
    record = build_measure_record(
        prepared,
        status=status,
        outcome=outcome,
        started_at=started_at,
        ended_at=ended_at,
        artifacts=artifacts,
        diagnostics=diagnostics,
        failure=failure,
    )
    try:
        write_json_atomic(record, out_dir / PROVENANCE_FILE)
    except Exception as exc:
        print(f'measurement failed: terminal provenance could not be saved: {exc}', file=terminal)
        raise
    if status == "completed":
        print(_completion_message(outcome, diagnostics, out_dir))
    return RunOutcome(status=status, exit_code=exit_code, record=record)


def _completion_message(
    outcome: str | None, diagnostics: dict[str, Any], out_dir: Path
) -> str:
    if outcome == "complete":
        return f"measurement complete: {diagnostics.get('successful_measurement_object_count', 0)} object(s) written to {out_dir}"
    if outcome == "partial":
        message = (
            f"measurement partial: measurements were saved to {out_dir}, "
            "but some objects or requested visualisations failed"
        )
        if diagnostics.get("plot_error_count"):
            message += "; failed figures are listed in the run record"
        return message
    return (
        f"measurement finished without measurable objects: "
        f"see diagnostics in {out_dir / PROVENANCE_FILE}"
    )


def _write_record(prepared, out_dir, **kwargs) -> None:
    write_json_atomic(
        build_measure_record(prepared, **kwargs), Path(out_dir) / PROVENANCE_FILE
    )


def _publish_final_table(path: Path, writer, *args) -> None:
    temporary = path.with_name('.' + path.name + '.tmp')
    try:
        writer(temporary, *args)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _closed_artifacts(
    out_dir: Path,
    artifacts: Iterable[dict[str, Any]],
    saved_plots: Iterable[str] = (),
    invalid_artifacts: Iterable[str] = (),
    errors: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Hash the closed artifacts once, including the log and the new tables."""
    names = {
        METRICS_FILE,
        SECTIONS_FILE,
        INTERVALS_FILE,
        AXES_FILE,
        SKELETON_FILE,
        SUMMARY_FILE,
        DEFINITIONS_FILE,
        LOG_FILE,
    }
    collected = list(artifacts)
    existing = {entry["path"] for entry in collected}
    def collect(relative, *, expected=False):
        path = out_dir / relative
        try:
            if path.is_file() and not path.is_symlink():
                collected.append(_artifact_entry(out_dir, path))
            elif expected:
                raise OSError('saved artifact missing, symlink or not a regular file')
        except Exception as exc:
            if errors is None:
                raise
            errors.append({'artifact': relative, 'stage': 'artifact_hash', 'message': str(exc)})

    for name in sorted(names - existing - set(invalid_artifacts)):
        collect(name)
    # Only figures reported as saved are deliverables; a failed figure must not
    # appear as a published artifact.
    for relative in saved_plots:
        if relative in existing:
            continue
        collect(relative, expected=True)
    return sorted(collected, key=lambda entry: entry["path"])
