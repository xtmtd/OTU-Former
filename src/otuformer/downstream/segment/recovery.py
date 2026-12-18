"""Per-image recovery adapter for the existing segment product writer."""
from pathlib import Path
from typing import Mapping

from ..batch_resume import BatchJournal, atomic_bytes, digest_file, json_bytes
from .artifacts import _artifact_stem, _exports, commit_exports, export_files, open_predictions, read_saved_prediction

_EXECUTION = {"resume", "overwrite", "out_dir", "device", "batch_size", "num_workers", "cpus"}
_EVALUATION_REPORTS = ("coco_id_map.json", "coco_metrics.csv", "confusion.pdf", "confusion_matrix.csv",
                       "confusion_matrix_normalized.csv", "metrics.csv", "per_class.csv", "per_image.csv",
                       "per_image_boundaries.csv", "per_object_coverage.csv", "run_provenance.json")


def request_binding(request, keys):
    def encode(value):
        if isinstance(value, Path):
            return str(value.resolve())
        if isinstance(value, Mapping):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [encode(item) for item in value]
        return value
    options = {key: encode(value) for key, value in request.items() if key not in _EXECUTION}
    inputs = {}
    for key in ("checkpoint", "head", "input_data", "truth_data", "coco_instances", "counts_reference", "spatial_input", "reference_data", "prototypes", "coco_foreground"):
        value = request.get(key)
        if value and isinstance(value, (str, Path)):
            path = Path(value)
            if path.is_file():
                inputs[key] = digest_file(path)
            elif path.is_dir():
                inputs[key] = {p.relative_to(path).as_posix(): digest_file(p) for p in sorted(path.rglob("*")) if p.is_file()}
    if request.get("truth_data"):
        from .inputs import _read_csv, _strict_reference
        selection = Path(request["truth_data"])
        rows, _, _ = _read_csv(selection)
        inputs["void_masks"] = {}
        for row in rows:
            reference = (row.get("void_mask") or "").strip()
            if reference:
                _, path = _strict_reference(selection.parent, reference, what="void_mask")
                inputs["void_masks"][row["image"]] = {"path": str(path.resolve()), "sha256": digest_file(path)}
    return {"requested_keys": list(keys), "options": options, "inputs": inputs, "algorithm": "segment-resume-v1"}


def _published_source_digests(journal):
    """A successful row without a receipt proves prior use, but cannot restore an identity."""
    authenticated = journal._safe_path(".batch-resume/final.json").is_file()
    joint = journal.manifest["operation"] == "discover" and journal.manifest["binding"].get("options", {}).get("truth_data")
    relative = "predictions/prediction_manifest.json" if joint else "prediction_manifest.json"
    if authenticated and journal.publication_record()["record"] != relative:
        raise ValueError("unexpected published segmentation record")
    path = journal._safe_path(relative)
    rows = journal._load(path)["images"] if path.is_file() else ()
    return {row["image_key"]: row.get("image_sha256") if authenticated else None
            for row in rows if row["status"] == "success"}


def verify_source(journal, key, digest, published_sources=None):
    previous = journal.source_digest(key)
    if previous is not None and previous != digest:
        raise ValueError(f"source bytes changed for {key!r}; use a new output directory")
    keys = (key, *journal.aliases_for(key))
    has_numeric = False
    for numeric_key in keys:
        numeric = journal.unit_value("segment-numeric", numeric_key)
        if numeric is not None:
            has_numeric = True
            if numeric.get("source_key") != key or numeric.get("source_sha256") != digest:
                raise ValueError(f"numeric source identity cannot be verified for {key!r}; use a new output directory")
    if previous is not None or has_numeric:
        return

    # A lost private record must not turn an already published source into a new input.
    published_sources = {} if published_sources is None else published_sources
    if "digests" not in published_sources:
        published_sources["digests"] = _published_source_digests(journal)
    digests = published_sources["digests"]
    known = [digests[k] for k in keys if k in digests]
    if known:
        if any(prior != digest for prior in known):
            raise ValueError(f"published source identity cannot be verified for {key!r}; use a new output directory")
        return
    if any(journal.unit_value("segment-exports", numeric_key) is not None for numeric_key in keys):
        raise ValueError(f"missing source evidence for previously processed {key!r}")


def preflight_resume(request, operation):
    """Reject changed requests/source bytes before constructing any encoder."""
    if not request.get("resume"):
        return
    from .inputs import load_prediction_inventory
    root = Path(request["out_dir"])
    path = root / ".batch-resume/manifest.json"
    if not path.is_file():
        raise ValueError("missing recovery state; use a new output directory")
    manifest = BatchJournal._load(path)
    if operation == "predict" and request.get("semantic_fusion_binding") is not None:
        options = (manifest.get("binding") or {}).get("options") or {}
        if options.get("semantic_fusion_binding") != request.get("semantic_fusion_binding"):
            raise ValueError(
                "prediction recovery binding does not match the current contract; "
                "use a fresh output directory"
            )
    keys = manifest.get("binding", {}).get("requested_keys", [])
    journal = BatchJournal.open(root, operation=operation, binding=request_binding(request, keys), resume=True)
    for name in ("labels", "regions", "crops", "masked", "overlay", "predictions", "evaluation", "logs", "prediction_manifest.json", "per_image.csv", "objects.csv", "class_map.json", "run_provenance.json"):
        journal._safe_path(name)
    for prefix in ("", "predictions/"):
        for name in ("coco_instances.merged.json", "coco_instances.components.json"):
            journal._safe_path(prefix + name)
    if request.get("input_images_dir") and not request.get("spatial_input"):
        observed = {}
        if operation == "regions":
            selection = Path(request["input_data"]) if request.get("input_data") else None
        else:
            selection = Path(request.get("input_data") or request["truth_data"]) if request.get("input_data") or request.get("truth_data") else None
        inventory = load_prediction_inventory(
            image_root=Path(request["input_images_dir"]),
            selection=selection,
            on_source_bytes=lambda key, digest: observed.__setitem__(key, digest))
        if list(inventory.requested_keys) != keys:
            raise ValueError("batch resume input inventory changed")
        published_sources = {}
        for key, digest in observed.items():
            verify_source(journal, key, digest, published_sources)


def prepare(request, inventory, observed, operation):
    binding = request_binding(request, inventory.requested_keys)
    journal = None
    if request.get("resume"):
        journal = BatchJournal.open(Path(request["out_dir"]), operation=operation, binding=binding, resume=True)
        published_sources = {}
        for key, digest in observed.items():
            verify_source(journal, key, digest, published_sources)
    return binding, journal


def invalidate_evaluation(journal):
    """Revoke only evaluator-owned reports, preserving unrelated user files."""
    summary = journal._safe_path("evaluation/summary.json")
    # Revoke public completion before removing any old numerical report.
    atomic_bytes(summary, json_bytes({"status": "incomplete", "reason": "batch recovery in progress"}))
    for name in _EVALUATION_REPORTS:
        journal._safe_path(f"evaluation/{name}").unlink(missing_ok=True)


def invalidate_region_evaluation(journal):
    """Revoke region Gate A evaluation reports on a resumed output."""
    provenance = journal._safe_path("evaluation/evaluation_provenance.json")
    atomic_bytes(
        provenance,
        json_bytes(
            {
                "format": "segment-region-evaluation",
                "status": "failed",
                "reason": "batch recovery in progress",
            }
        ),
    )
    for name in ("metrics.csv", "per_image.csv", "per_class.csv"):
        journal._safe_path(f"evaluation/{name}").unlink(missing_ok=True)


def activate(request, binding, journal, observed, operation):
    resumed = journal is not None
    if journal is None:
        journal = BatchJournal.open(Path(request["out_dir"]), operation=operation, binding=binding, resume=False)
    journal.invalidate_publication()
    if operation == "discover" and request.get("truth_data"):
        invalidate_evaluation(journal)
    if operation == "regions" and request.get("truth_data") and resumed:
        invalidate_region_evaluation(journal)
    for key, digest in observed.items():
        journal.bind_source(key, digest)
    return journal


def reuse(writer, journal, key, *, rgb, export_options):
    aliases = journal.aliases_for(key)
    if aliases:
        return all(reuse(writer, journal, alias, rgb=rgb, export_options=export_options) for alias in aliases)
    numeric = journal.read_unit("segment-numeric", key)
    if numeric is None:
        return False
    source_key = journal.alias_source(key) or key
    if numeric.get("source_key") != source_key or numeric.get("source_sha256") != journal.source_digest(source_key):
        raise ValueError("numeric prediction source identity does not match its binding")
    # Reader checks RLE, dimensions, support, and class map, beyond file hashes.
    try:
        prediction = read_saved_prediction(writer.root, numeric, schema=writer.schema)
    except (ValueError, OSError, KeyError):
        return False
    generation = [numeric[k] for k in ("mask_sha256", "support_sha256", "regions_sha256")]
    exports = journal.read_unit("segment-exports", key)
    if exports is None or exports.get("generation") != generation:
        rendered = _exports(writer.root, prediction, key_id=_artifact_stem(key), rgb=rgb,
                            **{k: v for k, v in export_options.items() if k != "output_bbox_format"})
        exports = commit_exports(journal, writer.root, key, numeric, rendered)
    writer.add_saved(key, numeric=numeric, exports=exports)
    return True


def finalize(writer, journal, *, status, failures, coco_representation="both", coco_mask_format="rle"):
    requested = set(writer.requested_keys)
    aliases = {key: journal.alias_source(key) for key in writer.rows if key not in requested}
    return writer.finalize(
        status=status,
        failures=failures,
        alias_sources=aliases,
        coco_representation=coco_representation,
        coco_mask_format=coco_mask_format,
    )


def publish(journal, product_dir, *, complete):
    if not complete:
        return
    product_dir = Path(product_dir)
    record = product_dir / "prediction_manifest.json"
    record_digest = digest_file(record)
    product = open_predictions(product_dir)
    if product.status != "complete" or set(product.keys) != set(product.manifest["requested_keys"]):
        raise ValueError("cannot publish an incomplete prediction inventory")
    expected = {record: record_digest,
                product_dir / "class_map.json": product.manifest["provenance"]["class_map_sha256"],
                product_dir / "per_image.csv": product.manifest["per_image_sha256"],
                product_dir / "objects.csv": product.manifest["objects_sha256"]}
    files = list(expected)
    for entry in ((product.manifest.get("coco_exports") or {}).get("exports") or {}).values():
        path = product_dir / entry["path"]
        files.append(path)
        expected[path] = entry["sha256"]
    if product.manifest.get("retry"):
        files.append(product_dir / "retry.csv")
    for key in product.keys:
        row = product.index[key]
        for name in ("mask", "support", "regions"):
            path = product_dir / row[f"{name}_path"]
            files.append(path)
            expected[path] = row[f"{name}_sha256"]
        export_record = journal.unit_record("segment-exports", key)
        generation = [row[name] for name in ("mask_sha256", "support_sha256", "regions_sha256")]
        if export_record is None:
            raise ValueError("cannot publish missing or corrupt export metadata")
        exports = export_record["value"]
        if exports.get("generation") != generation or exports.get("exports") != row.get("exports"):
            raise ValueError("cannot publish unverified managed exports")
        paths = {journal.relative_path(p) for p in export_files(product_dir, exports["exports"])}
        if paths != export_record["files"].keys():
            raise ValueError("managed export inventory differs from the committed files")
        for relative, digest in export_record["files"].items():
            path = journal._safe_path(relative)
            files.append(path)
            expected[path] = digest
    if product_dir.resolve() == journal.root and journal.manifest.get("operation") == "regions":
        provenance = product.manifest.get("provenance") or {}
        if provenance.get("prototype_mode") == "reference-fit":
            if provenance.get("prototypes_path") != "prototypes.npz":
                raise ValueError("cannot publish unverified prototypes artifact")
            prototypes_file = journal._safe_path("prototypes.npz")
            prototypes_digest = provenance.get("prototypes_sha256")
            if (
                not isinstance(prototypes_digest, str)
                or len(prototypes_digest) != 64
                or not prototypes_file.is_file()
                or digest_file(prototypes_file) != prototypes_digest
            ):
                raise ValueError("cannot publish unverified prototypes artifact")
            files.append(prototypes_file)
            expected[prototypes_file] = prototypes_digest
        binding_options = (journal.manifest.get("binding") or {}).get("options") or {}
        if binding_options.get("truth_data"):
            evaluation_names = (
                "metrics.csv",
                "per_image.csv",
                "per_class.csv",
                "evaluation_provenance.json",
            )
            for name in evaluation_names:
                path = journal._safe_path(f"evaluation/{name}")
                if not path.is_file():
                    raise ValueError("cannot publish incomplete attached region evaluation")
                files.append(path)
            evaluation_provenance = journal._load(
                journal._safe_path("evaluation/evaluation_provenance.json")
            )
            if (
                evaluation_provenance.get("format") != "segment-region-evaluation"
                or evaluation_provenance.get("status") != "complete"
                or evaluation_provenance.get("prediction_manifest_sha256") != record_digest
            ):
                raise ValueError("cannot publish incomplete attached region evaluation")
    if product_dir.resolve() != journal.root:
        summary = journal._load(journal._safe_path("evaluation/summary.json"))
        if summary.get("status") != "complete":
            raise ValueError("cannot publish an incomplete attached evaluation")
        # COCO evaluation can be inapplicable, or run and produce undefined AP.
        provenance = journal._load(journal._safe_path("evaluation/run_provenance.json"))
        for name in (*_EVALUATION_REPORTS, "summary.json"):
            if name == "coco_id_map.json" and "coco" not in provenance and summary["coco"]["status"] != "reported":
                continue
            files.append(journal._safe_path(f"evaluation/{name}"))
    journal.commit_publication(record=record, files=files, expected_digests=expected)
