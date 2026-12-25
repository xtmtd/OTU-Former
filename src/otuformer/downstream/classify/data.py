"""Downstream selections, exact feature joins and role disjointness.

Design contract: ``2026-11-24-downstream-classification-design.md`` §4.1.
The rule this module exists for is that a *sample id* is one exact string. A
basename, a relative path and a ``sample`` value are three different things, and
no join may guess which one a table meant.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from otuformer.data.paths import ReferenceError, resolve_reference
from otuformer.data.reader import (
    LEGACY_SELECTION,
    read_dataset,
)
from otuformer.data.records import DataValidationError

#: Roles whose rows must carry a nonempty label.
LABELED_ROLES = frozenset({"train", "val", "known", "unknown", "truth"})
#: Roles that consume a model/feature source but are not themselves labeled.
PREDICTION_ROLES = frozenset({"input", "query", "gallery"})


@dataclass(frozen=True)
class FeatureTable:
    """One feature CSV: ordered ids, contiguous dims and their consumed hash."""

    path: Path
    ids: tuple[str, ...]
    matrix: "Any"  # numpy.ndarray, shape (len(ids), dimensions)
    dimensions: int
    metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    sha256: str = ""
    #: Feature-source identity when the table was extracted (checkpoint mode).
    identity: dict[str, Any] | None = None
    source_paths: tuple[Path, ...] = ()

    def row_index(self) -> dict[str, int]:
        return {sample_id: index for index, sample_id in enumerate(self.ids)}


@dataclass(frozen=True)
class Selection:
    """One validated role selection."""

    path: Path
    role: str
    ids: tuple[str, ...]
    labels: dict[str, str]
    id_policy: str
    source_sha256: str
    row_count: int
    image_root: Path | None = None
    group_column: str | None = None
    groups: dict[str, str] = field(default_factory=dict)
    records: tuple[Any, ...] = ()
    data_content_sha256: str | None = None
    selection_metadata_sha256: str | None = None
    bundle: Any = None
    input_metadata: dict[str, dict[str, str]] = field(default_factory=dict)

    def records_bundle(self) -> Any:
        """The shared reader's bundle, needed by checkpoint-mode encoding."""
        from otuformer.data.records import DataBundle

        if not isinstance(self.bundle, DataBundle):
            raise ValueError(
                f"selection {self.path} was validated without an image root; an "
                "image bundle is required for checkpoint feature mode"
            )
        if list(self.bundle.records) and len(self.bundle.records) != len(self.ids):
            raise ValueError(
                f"selection {self.path} bound {len(self.ids)} ids but the image "
                f"reader resolved {len(self.bundle.records)} records"
            )
        return self.bundle

    @property
    def grouping_verified(self) -> bool:
        return self.group_column is not None

    @property
    def ordered_labels(self) -> tuple[str, ...]:
        """Label vocabulary in first-appearance order."""
        seen: dict[str, None] = {}
        for sample_id in self.ids:
            label = self.labels.get(sample_id)
            if label:
                seen.setdefault(label, None)
        return tuple(seen)


@dataclass(frozen=True)
class RolePairCheck:
    """Outcome of one role-pair comparison (design §4.1 matrix)."""

    verified_by_id: bool
    verified_by_group: bool
    overlap_ids: tuple[str, ...] = ()
    overlap_groups: tuple[str, ...] = ()
    overlap_images: tuple[str, ...] = ()
    unverified: tuple[str, ...] = ()
    reused: bool = False


# --------------------------------------------------------------- feature CSV


def _dim_column_index(name: str) -> int | None:
    if not name.startswith("dim_"):
        return None
    suffix = name[len("dim_") :]
    return int(suffix) if suffix.isdigit() else None


def _feature_source(path: Path, digest: str) -> dict[str, Any]:
    """Trust adjacent extract metadata only when it authenticates these CSV bytes."""
    unknown = {"source_verification": "user_declared_unverified"}
    try:
        # A per-representation table lives under layers/<block>/; the run record
        # stays at the run root, so it is searched upward rather than assumed
        # adjacent.
        candidates = [path.parent, path.parent.parent, path.parent.parent.parent]
        record_path = next(
            (item for item in candidates if (item / "run_provenance.json").is_file()),
            None,
        )
        if record_path is None:
            return unknown
        record = json.loads((record_path / "run_provenance.json").read_text())
        try:
            relative = path.resolve().relative_to(record_path.resolve()).as_posix()
        except (OSError, ValueError):
            return unknown
        if record.get("command") != "extract" or not any(
            item.get("path") == relative and item.get("sha256") == digest
            for item in record.get("artifacts", [])
        ):
            return unknown
        effective = record.get("effective") or {}
        checkpoint = effective.get("checkpoint") or {}
        requested_path = (record.get("requested") or {}).get("checkpoint")
        hashes = {item["sha256"] for item in record.get("used_files", [])
                  if requested_path and item.get("path")
                  and Path(item["path"]).resolve() == Path(requested_path).resolve()
                  and item.get("sha256")}
        source = {key: effective[key] for key in (
            "input_size", "preprocessing", "input_normalization", "feature_output",
            "vector_normalization", "feature_chain", "post_feature_ops", "backbone_output_norm",
            "feature_layer", "feature_layer_norm", "patch_topk_pca", "attention_pooling",
            "inference_recipe",
        ) if key in effective}
        if isinstance(effective.get("inference_recipe"), dict):
            from otuformer.vision.global_multiscale import (
                validate_descriptor_inference_recipe,
            )

            try:
                source["inference_recipe"] = validate_descriptor_inference_recipe(
                    effective["inference_recipe"]
                )
            except ValueError:
                return unknown
            source.update({
                key: effective[key]
                for key in (
                    "readout_binding", "readout_artifact_digest",
                    "cls_feature_contract_sha256", "readout_descriptor", "readout",
                )
                if key in effective
            })
        elif "inference_recipe" in effective:
            return unknown
        source.update(_table_feature_identity(effective, record_path, path))
        source.update({key: checkpoint[key] for key in ("source_key", "model_name", "embedding_head") if key in checkpoint})
        if len(hashes) == 1:
            source["checkpoint_sha256"] = hashes.pop()
        required = {"checkpoint_sha256", "source_key", "model_name", "input_size", "preprocessing",
                    "input_normalization", "feature_output", "vector_normalization", "feature_chain", "backbone_output_norm"}
        ops = (effective.get("feature_chain") or {}).get("ops") or []
        learned = (effective.get("feature_output") == "attention_pooled_patch_tokens"
                   or "attention_pool_forward" in ops or "pca" in ops or "standard_scaler" in ops)
        layer_bound = "selected_complete_block" not in ops or (
            isinstance(effective.get("feature_layer"), str) and bool(effective["feature_layer"].strip())
        )
        # Extract does not yet bind fitted PCA/pooling parameters in its source identity.
        def text(value):
            return isinstance(value, str) and bool(value.strip())

        preprocessing = source.get("preprocessing")
        normalization = source.get("input_normalization")
        chain = source.get("feature_chain")
        structure = (
            all(text(source.get(key)) for key in ("checkpoint_sha256", "source_key", "model_name", "feature_output"))
            and len(source["checkpoint_sha256"]) == 64
            and all(char in "0123456789abcdef" for char in source["checkpoint_sha256"].lower())
            and type(source.get("input_size")) is int and source["input_size"] > 0
            and isinstance(preprocessing, dict) and text(preprocessing.get("eval_transform"))
            and isinstance(normalization, dict)
            and isinstance(chain, dict) and text(chain.get("token_mode"))
            and isinstance(chain.get("ops"), list) and bool(chain["ops"]) and all(text(op) for op in chain["ops"])
            and all(type(chain.get(key)) is int and chain[key] > 0 for key in ("input_dim", "output_dim"))
            and all(isinstance(source.get(key), dict) and source[key].get("status") in ("applied", "none", "not_applied")
                    for key in ("vector_normalization", "backbone_output_norm"))
        )
        if structure:
            mean, std = normalization.get("mean"), normalization.get("std")
            structure = (isinstance(mean, list) and isinstance(std, list) and bool(mean) and len(mean) == len(std)
                         and all(type(x) in (int, float) and math.isfinite(x) for x in mean + std)
                         and all(x > 0 for x in std))
        verified = required <= source.keys() and layer_bound and not learned and structure
        result = {"source_verification": "verified" if verified else "user_declared_unverified"}
        if source:
            result["source"] = source
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return unknown


def _table_feature_identity(effective: dict, run_root: Path, table: Path) -> dict[str, Any]:
    """Resolve the supplied table's own identity from ``feature_outputs``.

    A multi-table run records one entry per published table; the global
    ``feature_layer``/``feature_chain`` are single-representation facts and must
    not be stretched to describe several outputs.
    """
    outputs = effective.get("feature_outputs")
    if not isinstance(outputs, dict) or not outputs:
        return {}
    if effective.get("feature_chain"):
        # A single-table run records its own verified global chain already.
        return {}
    try:
        relative = table.resolve().relative_to(run_root.resolve()).as_posix()
    except (OSError, ValueError):
        return {}
    match = next(
        (
            (identifier, entry)
            for identifier, entry in outputs.items()
            if isinstance(entry, dict) and entry.get("table") == relative
        ),
        None,
    )
    if match is None:
        return {}
    identifier, entry = match
    sources = entry.get("sources") or []
    identity: dict[str, Any] = {}
    if len(sources) == 1:
        identity["feature_layer"] = sources[0]
        identity["feature_layer_norm"] = (
            "backbone.norm"
            if (entry.get("stages") or {}).get("feature_norm") == "backbone"
            else "none"
        )
        ops = ["selected_complete_block", "cls_token_index_0"]
    else:
        identity.pop("feature_layer", None)
        ops = [f"{identifier}_aggregation", "cls_token_index_0"]
    identity["feature_chain"] = {
        "token_mode": "cls",
        "ops": ops,
        "output_dim": entry.get("channels"),
        "input_dim": None,
    }
    recipe = entry.get("inference_recipe")
    if recipe is None:
        recipe = effective.get("inference_recipe")
    if recipe is not None:
        from otuformer.vision.global_multiscale import (
            validate_descriptor_inference_recipe,
        )

        identity["inference_recipe"] = validate_descriptor_inference_recipe(
            recipe
        )
    return identity


def merge_feature_sources(identities) -> dict[str, Any]:
    source: dict[str, Any] = {}
    verified = True
    recipe_states: list[tuple[bool, Any]] = []
    has_top_recipe = False
    has_source_recipe = False
    for identity in identities:
        identity = identity or {}
        verified &= identity.get("source_verification") == "verified"
        values: list[Any] = []
        if "inference_recipe" in identity:
            values.append(identity["inference_recipe"])
            has_top_recipe = True
        other_source = identity.get("source") or {}
        if "inference_recipe" in other_source:
            values.append(other_source["inference_recipe"])
            has_source_recipe = True
        if values:
            if any(value != values[0] for value in values[1:]):
                raise ValueError("incompatible feature source: inference_recipe")
            recipe_states.append((True, values[0]))
        else:
            recipe_states.append((False, None))
        for key, value in other_source.items():
            if key == "inference_recipe":
                continue
            if key in source and source[key] != value:
                raise ValueError(f"incompatible feature source: {key}")
            source[key] = value
    if any(present for present, _ in recipe_states):
        if any(not present for present, _ in recipe_states):
            raise ValueError("incompatible feature source: inference_recipe")
        recipe = recipe_states[0][1]
        if any(value != recipe for _, value in recipe_states):
            raise ValueError("incompatible feature source: inference_recipe")
    else:
        recipe = None
    result = {"source_verification": "verified" if verified else "user_declared_unverified"}
    if has_top_recipe:
        result["inference_recipe"] = recipe
    if has_source_recipe:
        source["inference_recipe"] = recipe
    if source:
        result["source"] = source
    return result


def load_feature_table(path: Path) -> FeatureTable:
    """Read ``id,dim_*`` or ``id,sample,dim_*`` into an ordered feature table."""
    import numpy as np

    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read feature table {path}: {exc}") from exc
    sha256 = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"feature table {path} is not UTF-8: {exc}") from exc
    rows = [row for row in csv.reader(io.StringIO(text, newline=""))]
    if not rows:
        raise ValueError(f"feature table {path} has no header row")
    header = [column.strip() for column in rows[0]]
    if any(not column for column in header):
        raise ValueError(f"feature table {path} has a blank column name")
    duplicated = sorted({name for name in header if header.count(name) > 1})
    if duplicated:
        raise ValueError(
            f"feature table {path} repeats column(s): {', '.join(duplicated)}"
        )
    if "id" not in header:
        raise ValueError(
            f"feature table {path} has no 'id' column; an explicit unique id is "
            "required (missing id column)"
        )

    dim_positions: list[tuple[int, int]] = []
    for position, column in enumerate(header):
        index = _dim_column_index(column)
        if index is None:
            if column.startswith("dim_"):
                raise ValueError(
                    f"feature table {path} has a non-numeric dimension name {column!r}"
                )
            continue
        dim_positions.append((index, position))
    if not dim_positions:
        raise ValueError(f"feature table {path} has no dim_* columns")
    dim_positions.sort()
    indices = [index for index, _ in dim_positions]
    if indices != list(range(len(indices))):
        raise ValueError(
            f"feature table {path} does not use contiguous dim_0..dim_N: it has a "
            f"dimension gap (found dim_0..dim_{indices[-1]} with {len(indices)} "
            "columns)"
        )
    if [position for _, position in dim_positions] != sorted(
        position for _, position in dim_positions
    ):
        raise ValueError(
            f"feature table {path} has a dimension order problem: its dim_* "
            "columns are not in ascending numeric order"
        )

    id_position = header.index("id")
    extra_columns = [
        name for name in header if name != "id" and _dim_column_index(name) is None
    ]
    body = rows[1:]
    if not body:
        raise ValueError(f"feature table {path} has no data rows")
    ids: list[str] = []
    seen: set[str] = set()
    vectors: list[list[float]] = []
    metadata: dict[str, dict[str, str]] = {}
    width = len(dim_positions)
    for row_number, row in enumerate(body, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"feature table {path} row {row_number} has {len(row)} cells, "
                f"expected {len(header)} (row width)"
            )
        sample_id = row[id_position].strip()
        if not sample_id:
            raise ValueError(f"feature table {path} row {row_number} has a blank id")
        if sample_id in seen:
            raise ValueError(
                f"feature table {path} repeats id {sample_id!r} (duplicate id); a "
                "table that cannot distinguish two images must not be joined by "
                "guessing"
            )
        seen.add(sample_id)
        ids.append(sample_id)
        values: list[float] = []
        for _index, position in dim_positions:
            cell = row[position].strip()
            try:
                value = float(cell)
            except ValueError as exc:
                raise ValueError(
                    f"feature table {path} row {row_number} column "
                    f"{header[position]!r} is not numeric: {cell!r}"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(
                    f"feature table {path} row {row_number} column "
                    f"{header[position]!r} has a non-finite value: {cell!r}"
                )
            values.append(value)
        vectors.append(values)
        if extra_columns:
            metadata[sample_id] = {
                name: row[header.index(name)] for name in extra_columns
            }
    matrix = np.asarray(vectors, dtype=np.float64)
    assert matrix.shape == (len(ids), width), "feature table width mismatch"
    return FeatureTable(
        path=path,
        ids=tuple(ids),
        matrix=matrix,
        dimensions=width,
        metadata=metadata,
        sha256=sha256,
        identity=_feature_source(path, sha256),
        source_paths=(path.parent / "run_provenance.json",) if (path.parent / "run_provenance.json").is_file() else (),
    )


def load_feature_tables(paths: Iterable[Path]) -> FeatureTable:
    """Read one or more feature tables into a single table, by exact id.

    The design allows "one CSV covering multiple requested selections or separate
    CSVs in the same feature space"; either way the run binds one identity, and a
    repeated id across files is an error rather than a silent overwrite.
    """
    import numpy as np

    listed = [Path(path) for path in paths]
    if not listed:
        raise ValueError("at least one --embeddings feature table is required")
    tables = [load_feature_table(path) for path in listed]
    widths = {table.dimensions for table in tables}
    if len(widths) > 1:
        raise ValueError(
            "feature tables disagree on width: "
            + ", ".join(f"{table.path}={table.dimensions}" for table in tables)
        )
    source_identity = merge_feature_sources(table.identity for table in tables)
    ids: list[str] = []
    seen: set[str] = set()
    vectors: list["Any"] = []
    metadata: dict[str, dict[str, str]] = {}
    for table in tables:
        repeated = seen & set(table.ids)
        if repeated:
            raise ValueError(
                "feature tables repeat id(s) "
                + ", ".join(sorted(repeated)[:3])
                + "; one run binds one row per sample id"
            )
        seen.update(table.ids)
        ids.extend(table.ids)
        vectors.extend(table.matrix)
        metadata.update(table.metadata)
    return FeatureTable(
        path=listed[0],
        ids=tuple(ids),
        matrix=np.asarray(vectors, dtype=np.float64),
        dimensions=widths.pop(),
        metadata=metadata,
        identity=source_identity,
        source_paths=tuple(dict.fromkeys(path for table in tables for path in table.source_paths)),
        sha256=hashlib.sha256(
            "|".join(table.sha256 for table in tables).encode("utf-8")
        ).hexdigest(),
    )


# ------------------------------------------------------------------ selection


def _read_selection_csv(path: Path) -> tuple[list[str], list[list[str]], str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read selection {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"selection {path} is not UTF-8: {exc}") from exc
    rows = [row for row in csv.reader(io.StringIO(text, newline=""))]
    if not rows:
        raise ValueError(f"selection {path} has no header row")
    header = [column.strip() for column in rows[0]]
    if any(not column for column in header):
        raise ValueError(f"selection {path} has a blank column name")
    duplicated = sorted({name for name in header if header.count(name) > 1})
    if duplicated:
        raise ValueError(
            f"selection {path} repeats column(s): {', '.join(duplicated)}"
        )
    if not {"image", "id"} & set(header):
        raise ValueError(
            f"selection {path} needs an 'image' column or an explicit 'id' column; "
            "a 'sample' column is metadata, not a sample id"
        )
    body = rows[1:]
    if not body:
        raise ValueError(f"selection {path} has no data rows")
    return header, body, hashlib.sha256(raw).hexdigest()


def validate_selection(
    path: Path,
    *,
    role: str,
    feature_table: FeatureTable | None = None,
    image_root: Path | None = None,
    group_column: str | None = None,
    input_columns: Sequence[str] | None = None,
) -> Selection:
    """Validate one role selection and optionally bind it to a feature table."""
    path = Path(path)
    header, body, source_sha256 = _read_selection_csv(path)

    id_policy = "id" if "id" in header else "image"
    id_position = header.index(id_policy)
    image_position = header.index("image") if "image" in header else None
    label_position = header.index("label") if "label" in header else None
    metadata_columns: dict[str, int] = {}
    if input_columns is not None:
        columns = (["label"] if label_position is not None else []) + list(input_columns)
        for name in columns:
            output_name = f"input_{name}"
            if output_name in metadata_columns:
                raise ValueError(f"duplicate or reserved input metadata column: {name!r}")
            if name not in header:
                raise ValueError(f"selection {path} has no input metadata column {name!r}")
            metadata_columns[output_name] = header.index(name)

    if group_column is not None:
        if group_column not in header:
            raise ValueError(
                f"selection {path} has no group column {group_column!r}; the "
                "grouping cannot be verified"
            )
        group_position: int | None = header.index(group_column)
    else:
        group_position = None

    ids: list[str] = []
    seen: set[str] = set()
    labels: dict[str, str] = {}
    groups: dict[str, str] = {}
    references: list[str] = []
    input_metadata: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(body, start=2):
        if len(row) != len(header):
            raise ValueError(
                f"selection {path} row {row_number} has {len(row)} cells, "
                f"expected {len(header)}"
            )
        sample_id = row[id_position].strip()
        if not sample_id:
            raise ValueError(
                f"selection {path} row {row_number} has a blank {id_policy!r} value "
                "(blank id is not a sample)"
            )
        if sample_id in seen:
            raise ValueError(
                f"selection {path} repeats {id_policy} {sample_id!r} (duplicate id); "
                "within a selection every sample id must be unique"
            )
        seen.add(sample_id)
        ids.append(sample_id)
        if metadata_columns:
            input_metadata[sample_id] = {name: row[position] for name, position in metadata_columns.items()}
        if label_position is not None:
            label = row[label_position].strip()
            if label:
                labels[sample_id] = label
        if image_position is not None:
            references.append(row[image_position].strip())
        if group_position is not None:
            value = row[group_position].strip()
            if not value:
                raise ValueError(
                    f"selection {path} row {row_number} has an empty "
                    f"{group_column!r} value; a supplied group column must be "
                    "populated in every participating row"
                )
            groups[sample_id] = value

    if role in LABELED_ROLES:
        missing = [sample_id for sample_id in ids if not labels.get(sample_id)]
        if missing:
            raise ValueError(
                f"selection {path} is a labeled {role!r} role but "
                f"{len(missing)} row(s) have no label (e.g. {missing[0]!r})"
            )

    if feature_table is not None:
        available = feature_table.row_index()
        missing = [sample_id for sample_id in ids if sample_id not in available]
        if missing:
            raise ValueError(
                f"selection {path} requests {len(missing)} sample id(s) that the "
                f"feature table {feature_table.path} does not contain "
                f"(missing: {', '.join(missing[:3])}); ids match exactly, so a "
                "basename and a relative path are different ids"
            )

    resolved_root: Path | None = None
    data_content: str | None = None
    metadata_digest: str | None = None
    records: tuple[Any, ...] = ()
    resolved_bundle: Any = None
    if image_root is not None:
        resolved_root = Path(image_root).expanduser().resolve()
        if not resolved_root.is_dir():
            raise ValueError(f"image root is not a directory: {resolved_root}")
        _check_references(resolved_root, references, path, id_policy)
        bundle = read_dataset(
            resolved_root,
            manifest=path,
            selection_policy=LEGACY_SELECTION,
        )
        if bundle.selector is None or bundle.selector.sha256 != source_sha256:
            raise ValueError(f"selection {path} changed while resolving image records")
        try:
            bundle.raise_for_errors()
        except DataValidationError as exc:
            raise ValueError(str(exc)) from exc
        warnings = [
            issue.message
            for issue in bundle.validation.by_severity("warning")
            if issue.code == "physical_alias"
        ]
        if warnings:
            raise ValueError(
                f"selection {path} resolved-image alias: {warnings[0]}"
            )
        from otuformer.data.provenance import (
            data_content_digest,
            selection_metadata_digest,
        )

        records = tuple(bundle.records)
        data_content = data_content_digest(bundle)
        metadata_digest = selection_metadata_digest(bundle)
        resolved_bundle = bundle
        if len(records) != len(ids):
            raise ValueError(
                f"selection {path} selected {len(ids)} rows but the image reader "
                f"resolved {len(records)}"
            )
        if tuple(record.output_id for record in records) != tuple(references):
            raise ValueError(f"selection {path} and image records do not align in row order")

    return Selection(
        path=path,
        role=role,
        ids=tuple(ids),
        labels=labels,
        id_policy=id_policy,
        source_sha256=source_sha256,
        row_count=len(ids),
        image_root=resolved_root,
        group_column=group_column,
        groups=groups,
        records=records,
        data_content_sha256=data_content,
        selection_metadata_sha256=metadata_digest,
        bundle=resolved_bundle,
        input_metadata=input_metadata,
    )


def _check_references(
    root: Path, references: Sequence[str], path: Path, id_policy: str
) -> None:
    """Resolve every reference before the reader runs, to fail fast and clearly."""
    identities: dict[object, str] = {}
    for index, reference in enumerate(references):
        if not reference:
            raise ValueError(
                f"selection {path} row {index + 2} has a blank image reference"
            )
        try:
            _key, resolved = resolve_reference(
                root, reference, basename_fallback=True, resolved_root=root
            )
        except ReferenceError as exc:
            raise ValueError(
                f"selection {path}: {exc}"
            ) from exc
        from otuformer.utils.paths import path_identity

        identity = path_identity(resolved)
        other = identities.get(identity)
        if other is not None and other != reference:
            raise ValueError(
                f"selection {path} resolved-image alias: {other!r} and "
                f"{reference!r} resolve to the same physical file; a "
                f"{id_policy!r} id must identify one image"
            )
        identities[identity] = reference


# ------------------------------------------------------------ role pairs


def inspect_role_pair(
    first: Selection,
    second: Selection,
    *,
    kind: str = "disjoint",
    allow_reuse: bool = False,
) -> RolePairCheck:
    """Compare two roles and *report* the outcome without raising.

    Provenance needs the outcome even for a rejected pair (design §4.1 records
    which identity type could not be checked), so the raising policy lives in
    :func:`check_role_pair` and this function only measures.
    """
    if kind not in ("disjoint", "join"):
        raise ValueError(f"unknown role-pair kind {kind!r}")
    first_ids = set(first.ids)
    second_ids = set(second.ids)

    if kind == "join":
        missing = sorted(second_ids - first_ids)
        extra = sorted(first_ids - second_ids)
        return RolePairCheck(
            verified_by_id=not missing and not extra,
            verified_by_group=False,
            overlap_ids=tuple(sorted(first_ids & second_ids)),
        )

    shared = tuple(sorted(first_ids & second_ids))
    from otuformer.utils.paths import path_identity

    first_images = {path_identity(r.access_path): str(r.access_path) for r in first.records}
    second_images = {path_identity(r.access_path) for r in second.records}
    shared_images = tuple(sorted(first_images[key] for key in first_images.keys() & second_images))
    unverified: list[str] = []
    if not first.records or not second.records:
        unverified.append("resolved_image")
    shared_groups: tuple[str, ...] = ()
    if first.grouping_verified and second.grouping_verified:
        verified_by_group = True
        namespaces = {first.group_column, second.group_column}
        if len(namespaces) > 1:
            raise ValueError(
                f"group columns differ between roles ({sorted(namespaces)}); a "
                "shared group namespace is required to compare them"
            )
        shared_groups = tuple(
            sorted(set(first.groups.values()) & set(second.groups.values()))
        )
    else:
        verified_by_group = False
        unverified.append("group")

    return RolePairCheck(
        verified_by_id=not shared,
        verified_by_group=verified_by_group,
        overlap_ids=shared,
        overlap_groups=shared_groups,
        overlap_images=shared_images,
        unverified=tuple(unverified),
        reused=bool(allow_reuse and (shared or shared_groups or shared_images)),
    )


def check_role_pair(
    first: Selection,
    second: Selection,
    *,
    kind: str = "disjoint",
    allow_reuse: bool = False,
) -> RolePairCheck:
    """Enforce the design §4.1 matrix for one role pair."""
    check = inspect_role_pair(
        first, second, kind=kind, allow_reuse=allow_reuse
    )
    if kind == "join":
        if not check.verified_by_id:
            missing = sorted(set(second.ids) - set(first.ids))
            extra = sorted(set(first.ids) - set(second.ids))
            raise ValueError(
                f"prediction rows and truth rows must match by id: "
                f"{len(missing)} truth id(s) have no prediction "
                f"(e.g. {missing[0] if missing else '-'}) and {len(extra)} "
                f"prediction id(s) have no truth row "
                f"(e.g. {extra[0] if extra else '-'})"
            )
        return check
    if check.overlap_images and not allow_reuse:
        raise ValueError(
            f"selection {first.path} ({first.role}) and {second.path} ({second.role}) "
            f"share a resolved-image alias ({check.overlap_images[0]!r}); these roles must be disjoint"
        )
    if check.overlap_ids and not allow_reuse:
        raise ValueError(
            f"selection {first.path} ({first.role}) and {second.path} "
            f"({second.role}) share {len(check.overlap_ids)} sample id(s) "
            f"(e.g. {check.overlap_ids[0]!r}); these roles must be disjoint"
        )
    if check.overlap_groups and not allow_reuse:
        raise ValueError(
            f"selection {first.path} ({first.role}) and {second.path} "
            f"({second.role}) share {len(check.overlap_groups)} specimen "
            f"group(s) (e.g. {check.overlap_groups[0]!r}); these roles must be "
            "disjoint"
        )
    return check


def check_role_pairs(
    pairs: Iterable[tuple[Selection, Selection]],
) -> list[RolePairCheck]:
    """Apply :func:`check_role_pair` to every configured pair."""
    return [check_role_pair(first, second) for first, second in pairs]


def assert_feature_identity(
    tables: Mapping[str, FeatureTable], expected_feature_id: str
) -> None:
    """All roles of one run must declare the same user-supplied feature identity."""
    if not expected_feature_id or not expected_feature_id.strip():
        raise ValueError("a nonempty --feature-id is required for CSV feature input")
    widths = {name: table.dimensions for name, table in tables.items()}
    if len(set(widths.values())) > 1:
        raise ValueError(
            f"feature tables disagree on width under feature-id "
            f"{expected_feature_id!r}: {widths}"
        )