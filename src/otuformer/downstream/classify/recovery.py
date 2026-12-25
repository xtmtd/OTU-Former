"""Classification-specific feature and query units for private batch recovery."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import io
from pathlib import Path
from typing import Mapping

import numpy as np

from ..batch_resume import BatchJournal, atomic_bytes, digest_file, json_bytes
from .features import build_feature_table

EXECUTION = {"resume", "overwrite", "out_dir", "device", "batch_size", "num_workers", "cpus"}


def feature_row_generation(role, sample_id, vector):
    array = np.asarray(vector, dtype="<f8")
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("feature rows must be finite vectors")
    return hashlib.sha256(json_bytes(["feature-row-v1", role, sample_id, len(array)]) + array.tobytes()).hexdigest()


def gallery_feature_generation(table, gallery):
    index = table.row_index()
    return hashlib.sha256(json_bytes([(key, feature_row_generation("gallery", key, table.matrix[index[key]])) for key in gallery.ids])).hexdigest()


def binding(values, roles, *, operation=None, inference_recipe=None):
    def encode(value):
        if isinstance(value, Path):
            return str(value.resolve())
        if isinstance(value, (tuple, list)):
            return [encode(v) for v in value]
        return value
    options = {
        k: encode(v)
        for k, v in values.items()
        if not k.startswith("_")
        and k not in EXECUTION
        and not (k == "tta_scales" and not v)
    }
    sources = {}
    for key, value in values.items():
        if key.startswith("_") or key in EXECUTION or key == "input_images_dir":
            continue
        for item in value if isinstance(value, (tuple, list)) else [value]:
            if isinstance(item, (Path, str)) and Path(item).is_file():
                path = Path(item).resolve()
                sources[str(path)] = digest_file(path)
                if key == "embeddings" and (path.parent / "run_provenance.json").is_file():
                    sidecar = path.parent / "run_provenance.json"
                    sources[str(sidecar)] = digest_file(sidecar)
    role_records = {}
    for key, sel in roles.items():
        role_records[key] = {"ids": list(sel.ids), "selection": sel.source_sha256,
                             "labels": sel.labels, "images": {key: {"path": str(r.access_path), "sha256": digest_file(r.access_path)} for key, r in zip(sel.ids, sel.records)}}
    result = {"options": options, "roles": role_records, "sources": sources, "algorithm": "classify-single-row-v1"}
    inferred = operation or (
        "predict" if "input_data" in values and "query_data" not in values else None
    )
    if inferred == "predict":
        result["score_product_contract"] = "probabilities-and-log-probabilities"
        result["inference_recipe"] = (
            dict(inference_recipe) if isinstance(inference_recipe, Mapping) else None
        )
    return result


def validate_prediction_journal(journal, inference_recipe):
    """Reject incompatible prediction state; legacy result units are recomputed."""
    expected_contract = "probabilities-and-log-probabilities"
    expected_recipe = (
        dict(inference_recipe) if isinstance(inference_recipe, Mapping) else None
    )
    recorded_binding = journal.manifest.get("binding") or {}
    if (
        recorded_binding.get("score_product_contract") != expected_contract
        or recorded_binding.get("inference_recipe") != expected_recipe
    ):
        raise ValueError(
            "legacy prediction recovery state lacks the normalized "
            "probability/log-probability product contract or has a different "
            "inference recipe; use a new output directory or explicit --overwrite"
        )
    units = journal.directory / "units"
    if not units.is_dir():
        return
    for path in sorted(units.glob("*.json")):
        record = journal._load(path)
        if record.get("stage") != "prediction":
            continue
        value = record.get("value") or {}
        result = value.get("result") if isinstance(value, Mapping) else None
        if not isinstance(result, Mapping):
            raise ValueError("malformed prediction recovery result")
        recorded = result.get("score_product_contract")
        if recorded is None and "logits" in result:
            # Historical raw-logit result: leave it pending for recomputation;
            # verified feature/logit caches stay available.
            continue
        if recorded != expected_contract:
            raise ValueError(
                "prediction recovery result has an ambiguous score-product contract; "
                "use a new output directory or explicit --overwrite"
            )
        recipe_recorded = result.get("inference_recipe")
        if recipe_recorded != expected_recipe:
            raise ValueError(
                "prediction recovery result has a different inference recipe; "
                "use a new output directory or explicit --overwrite"
            )


def verify_sources(journal, *, role=None, key=None, keys=None):
    binding = journal.manifest["binding"]
    if role is None:
        for path, digest in binding.get("sources", {}).items():
            if not Path(path).is_file() or digest_file(Path(path)) != digest:
                raise ValueError("bound classification source changed during execution")
    for role_name, evidence in binding.get("roles", {}).items():
        if role is not None and role_name.removesuffix("_data") != role:
            continue
        images = evidence.get("images", {})
        if keys is not None:
            entries = [images[item] for item in keys if item in images]
        elif key is not None:
            entries = [images[key]] if key in images else []
        else:
            entries = images.values()
        for entry in entries:
            path, digest = entry["path"], entry["sha256"]
            if not Path(path).is_file() or digest_file(Path(path)) != digest:
                raise ValueError("bound classification image changed during execution")


def subset(selection, ids):
    positions = {key: i for i, key in enumerate(selection.ids)}
    records = tuple(selection.records[positions[key]] for key in ids) if selection.records else ()
    bundle = replace(selection.bundle, records=list(records)) if selection.bundle is not None else None
    return replace(selection, ids=tuple(ids), row_count=len(ids), records=records, bundle=bundle,
                   labels={k: selection.labels[k] for k in ids if k in selection.labels})


def load_feature_rows(values, selection, journal, *, staged=None):
    from .context import load_features
    recovered = {}
    settings = None
    identity = None
    expected_recipe = values.get("_inference_recipe")
    if expected_recipe is None:
        prepared_identity = values.get("_feature_identity")
        if isinstance(prepared_identity, dict):
            expected_recipe = prepared_identity.get("inference_recipe")
            if expected_recipe is None:
                expected_recipe = (prepared_identity.get("source") or {}).get(
                    "inference_recipe"
                )

    def _identity_recipe(record):
        if not isinstance(record, dict):
            return None
        if "inference_recipe" in record:
            return record["inference_recipe"]
        return (record.get("source") or {}).get("inference_recipe")

    for key in selection.ids:
        value = journal.read_unit("feature", f"{selection.role}:{key}")
        if value:
            cached_recipe = _identity_recipe(value.get("identity"))
            if expected_recipe is not None:
                if cached_recipe != expected_recipe:
                    raise ValueError(
                        "recovered feature rows were encoded with a different "
                        "multi-scale inference recipe than this run; remove the "
                        "batch-resume cache or rerun without --resume"
                    )
            elif cached_recipe is not None:
                raise ValueError(
                    "recovered feature rows were encoded with a multi-scale "
                    "inference recipe but this run is single-view; remove the "
                    "batch-resume cache or rerun without --resume"
                )
            try:
                vector = np.load(journal._safe_path(value["path"]), allow_pickle=False)
                if vector.ndim != 1 or not np.isfinite(vector).all() or vector.dtype.kind != "f":
                    raise ValueError("invalid recovered feature")
                if vector.shape[0] != int(value["width"]) or feature_row_generation(selection.role, key, vector) != value["generation"]:
                    raise ValueError("recovered feature identity mismatch")
                recovered[key] = vector
                settings, identity = value["settings"], value["identity"]
            except (ValueError, OSError, KeyError):
                pass
    missing = [key for key in selection.ids if key not in recovered]
    encoded_identity = None
    if missing:
        clean = {k: v for k, v in values.items() if k not in {"_batch_resume", "_recovered_features"}}

        if clean.get("tta_scales"):
            table, settings = load_features(
                clean, role_selection=subset(selection, missing)
            )
            encoded_identity = table.identity
            by_id = {
                str(key): vector
                for key, vector in zip(table.ids, table.matrix)
            }
            if set(by_id) != set(missing):
                raise ValueError(
                    "multi-scale encoder returned feature rows for the wrong selection"
                )
            for key in missing:
                vector = np.asarray(by_id[key], dtype=np.float64)
                if not np.isfinite(vector).all():
                    raise ValueError("multi-scale encoder returned a nonfinite feature")
                recovered[key] = vector
                value = {"settings": settings, "identity": encoded_identity}
                if staged is not None:
                    staged.append((selection.role, key, vector, value))
                else:
                    commit_feature(journal, selection.role, key, vector, value)
        else:

            def record_batch(keys, vectors, settings, feature_identity):
                # Verify and journal each finished loader batch: one encoding pass,
                # but a crash still loses at most one batch of work.
                identity_record = feature_identity.as_record()
                if identity is not None and identity != identity_record:
                    raise ValueError(
                        "recovered feature rows were encoded with a different feature "
                        "identity than this run; remove the batch-resume cache or rerun "
                        "without --resume"
                    )
                verify_sources(journal, role=selection.role, keys=keys)
                for key, vector in zip(keys, vectors):
                    recovered[key] = vector
                    value = {"settings": settings, "identity": identity_record}
                    if staged is not None:
                        staged.append((selection.role, key, vector, value))
                    else:
                        commit_feature(journal, selection.role, key, vector, value)

            table, settings = load_features(
                clean,
                role_selection=subset(selection, missing),
                on_batch=record_batch,
            )
            # The rebuilt table must keep the encoder/checkpoint origin, otherwise
            # a resumed run degrades to a provenance record without feature identity.
            encoded_identity = table.identity
    if encoded_identity is not None:
        if identity is not None and identity != encoded_identity:
            raise ValueError(
                "recovered feature rows were encoded with a different feature "
                "identity than this run; remove the batch-resume cache or rerun "
                "without --resume"
            )
        identity = encoded_identity
    table = build_feature_table(np.stack([recovered[key] for key in selection.ids]), list(selection.ids), Path(values["checkpoint"]), identity=identity)
    return table, settings


def commit_feature(journal, role, key, vector, value, *, stage="feature"):
    # Callers verify the bound sources per encoding chunk; per-row verification
    # re-read every image and doubled encode I/O.
    path = journal.unit_path(stage, f"{role}:{key}", ".npy")
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(vector, dtype=np.float64), allow_pickle=False)
    atomic_bytes(path, buffer.getvalue())
    metadata = {**value, "path": path.relative_to(journal.root).as_posix(), "width": int(len(vector)),
                "generation": feature_row_generation(role, key, vector)}
    journal.commit_unit(stage, f"{role}:{key}", metadata, files=[path])


def cached(journal, stage, key, dependencies, compute):
    if journal is None:
        return compute()
    value = journal.read_unit(stage, key)
    if value is not None and value.get("dependencies") == dependencies:
        return value["result"]
    result = compute()
    journal.commit_unit(stage, key, {"dependencies": dependencies, "result": result}, files=[])
    return result


def cached_logits(values, head, table, selection):
    from .context import rows_for
    matrix = rows_for(table, selection)
    journal = values.get("_batch_resume")
    rows = []
    for key, vector in zip(selection.ids, matrix):
        dep = {"row": feature_row_generation(selection.role, key, vector)}
        logits = cached(journal, "logits", key, dep, lambda vector=vector: head.logits(np.ascontiguousarray(vector[None], dtype=np.float64))[0].tolist())
        if np.asarray(logits).shape != (len(head.classes),) or not np.isfinite(logits).all():
            raise ValueError("invalid recovered logits")
        rows.append(logits)
    return np.asarray(rows)


def normalized_gallery(table, gallery):
    from .neighbors import normalized_rows
    from .data import FeatureTable
    index = table.row_index()
    matrix = table.matrix[[index[key] for key in gallery.ids]]
    return np.ascontiguousarray(normalized_rows(FeatureTable(table.path, tuple(gallery.ids), matrix, table.dimensions)), dtype=np.float64)


def cached_view_logits(values, head, tables, selection):
    from .context import rows_for

    journal = values.get("_batch_resume")
    outputs = []
    for view_index, table in enumerate(tables):
        matrix = rows_for(table, selection)
        rows = []
        for key, vector in zip(selection.ids, matrix):
            dep = {"row": feature_row_generation(selection.role, key, vector)}
            logits = cached(
                journal,
                f"logits:view:{view_index}",
                key,
                dep,
                lambda vector=vector: head.logits(
                    np.ascontiguousarray(vector[None], dtype=np.float64)
                )[0].tolist(),
            )
            if (
                np.asarray(logits).shape != (len(head.classes),)
                or not np.isfinite(logits).all()
            ):
                raise ValueError("invalid recovered view logits")
            rows.append(logits)
        outputs.append(np.asarray(rows))
    return outputs


def cached_cosine(values, gallery, gallery_table, selection, table):
    from .context import rows_for
    from .neighbors import rank_gallery, gallery_scores
    generation = gallery_feature_generation(gallery_table, gallery)
    gallery_matrix = normalized_gallery(gallery_table, gallery)
    rows = rows_for(table, selection)
    journal = values.get("_batch_resume")
    from otuformer.utils.progress import progress

    result = []
    # One bar for the whole role: the ranking calls below are per query and
    # must not draw their own single-row bars.
    for key, vector in zip(progress(selection.ids, desc="Score", unit="query"), rows):
        dep = {"row": feature_row_generation(selection.role, key, vector), "gallery": generation}
        def compute(key=key):
            ranking = rank_gallery(gallery_table, gallery, table, subset(selection, [key]), requested_k=1, show_progress=False, _gallery_matrix=gallery_matrix)
            return gallery_scores(ranking)[key]
        result.append(cached(journal, "cosine", key, dep, compute))
    return np.asarray(result)


def recovered_knn(values, ranking, gallery):
    from dataclasses import asdict
    from .neighbors import knn_from_ranking, Ranking, KNNResult, KNNPrediction, Candidate, Neighbor
    journal = values.get("_batch_resume")
    predictions = []
    gallery_identity = hashlib.sha256(json_bytes([(key, gallery.labels.get(key)) for key in gallery.ids])).hexdigest()
    for query in ranking.queries:
        rank_unit = journal.read_unit("ranking", query.query_id) if journal is not None else None
        dependencies = {"ranking": hashlib.sha256(json_bytes(asdict(query))).hexdigest(), "gallery": gallery_identity,
                        "features": rank_unit["dependencies"] if rank_unit is not None else {}}
        def compute(query=query):
            single = replace(ranking, queries=(query,))
            return asdict(knn_from_ranking(single, gallery=gallery).predictions[0])
        item = cached(journal, "vote", query.query_id, dependencies, compute)
        predictions.append(KNNPrediction(item["query_id"], tuple(Candidate(**c) for c in item["candidates"]), tuple(Neighbor(**n) for n in item["neighbors"])))
    return KNNResult(tuple(predictions), ranking.gallery_ids, ranking.requested_k, ranking.effective_k,
                     dict(gallery.labels), ranking.gallery_feature_sha256, ranking.query_feature_sha256)


def recovered_ranking(values, gallery_table, gallery, query_table, query, *, requested_k, full=False, gallery_labels=None):
    from .neighbors import rank_gallery, Ranking, QueryRanking, Neighbor
    gallery_generation = gallery_feature_generation(gallery_table, gallery)
    gallery_matrix = normalized_gallery(gallery_table, gallery)
    journal = values.get("_batch_resume")
    from otuformer.utils.progress import progress

    queries = []
    index = query_table.row_index()
    for key in progress(query.ids, desc="Retrieve", unit="query"):
        dep = {"row": feature_row_generation(query.role, key, query_table.matrix[index[key]]), "gallery": gallery_generation}
        def compute(key=key):
            item = rank_gallery(gallery_table, gallery, query_table, subset(query, [key]), requested_k=requested_k, full=full, gallery_labels=gallery_labels, show_progress=False, _gallery_matrix=gallery_matrix).queries[0]
            return [{"sample_id": n.sample_id, "similarity": n.similarity, "label": n.label} for n in item.neighbors]
        neighbors = cached(journal, "ranking", key, dep, compute)
        expected = len(gallery.ids) if full else min(requested_k, len(gallery.ids))
        ids = [n.get("sample_id") for n in neighbors]
        if len(ids) != expected or len(set(ids)) != len(ids) or any(i not in gallery.ids for i in ids):
            raise ValueError("invalid recovered ranking IDs")
        labels = gallery.labels if gallery_labels is None else gallery_labels
        for neighbor in neighbors:
            if neighbor.get("label") != labels.get(neighbor["sample_id"]) or not np.isfinite(neighbor.get("similarity", np.nan)) or not -1 <= neighbor["similarity"] <= 1:
                raise ValueError("invalid recovered neighbor evidence")
        order = [(-n["similarity"], n["sample_id"]) for n in neighbors]
        if order != sorted(order):
            raise ValueError("invalid recovered ranking order")
        queries.append(QueryRanking(key, tuple(Neighbor(**n) for n in neighbors)))
    return Ranking(tuple(queries), tuple(gallery.ids), requested_k, len(gallery.ids) if full else min(requested_k, len(gallery.ids)), full, gallery_table.sha256, query_table.sha256)
