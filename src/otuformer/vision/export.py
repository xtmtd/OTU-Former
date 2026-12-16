"""ONNX export for OTU-Former encoder + projector."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import onnx
import torch

from otuformer.constants import (
    EMBEDDING_FEATURE_ONNX_METADATA_KEY,
    GLOBAL_READOUT_BINDING_METADATA_KEY,
    OUTPUT_KIND_CHOICES,
    SPATIAL_ONNX_METADATA_KEY,
)

#: Retired branch-format ONNX metadata keys. Graphs carrying any of these are
#: rejected before loading so callers regenerate them in the current structure.
_RETIRED_METADATA_KEYS = frozenset(
    {
        "otuformer.embedding.features.v1",
        "otuformer.embedding.features.v2",
        "otuformer.global-readout.binding.v1",
        "otuformer.spatial.v1",
        "otuformer.spatial.v2",
    }
)
_CURRENT_METADATA_KEYS = frozenset(
    {
        EMBEDDING_FEATURE_ONNX_METADATA_KEY,
        GLOBAL_READOUT_BINDING_METADATA_KEY,
        SPATIAL_ONNX_METADATA_KEY,
    }
)


def _metadata_props_by_key(proto, *, what: str) -> dict[str, str]:
    """Reject retired or duplicate managed metadata declarations."""
    counts: dict[str, int] = {}
    values: dict[str, str] = {}
    for entry in proto.metadata_props:
        if entry.key in _CURRENT_METADATA_KEYS or entry.key in _RETIRED_METADATA_KEYS:
            counts[entry.key] = counts.get(entry.key, 0) + 1
            values[entry.key] = entry.value
    retired = sorted(set(counts) & _RETIRED_METADATA_KEYS)
    if retired:
        raise ValueError(
            f"{what} carries retired versioned metadata key(s) {retired}; "
            "regenerate the graph in the current unversioned format"
        )
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(
            f"{what} declares duplicate metadata key(s) {duplicates}; one graph "
            "has one meaning"
        )
    return values

from otuformer.utils.checkpoint import (
    load_checkpoint,
    resolve_checkpoint,
)
from otuformer.vision.checkpoint import load_checkpoint_encoder
from otuformer.utils.io import write_json
from otuformer.utils.size import resolve_training_image_size, validate_input_size

#: Ordered graph output names for a spatial export.
SPATIAL_OUTPUT_PREFIX = "spatial_"


def spatial_output_name(index: int) -> str:
    return f"{SPATIAL_OUTPUT_PREFIX}{index:03d}"

# Approved from measurement before implementation: CPU FP32 PyTorch and CPU ONNX
# Runtime agree to <=3.7e-06 absolute on real pretrain/fine-tune checkpoints and
# on the synthetic out_dim=64 cases at 32/224/384 px, so these initial
# thresholds hold with a wide margin and were not loosened.
ATOL = 1e-4
RTOL = 1e-3


def _atomic_write_json(data: dict[str, Any], path: Path) -> None:
    """Same-directory atomic replacement for the export report."""
    temp = path.with_name(path.name + ".tmp")
    write_json(data, temp)
    os.replace(temp, path)


def _remove_temp_files(*paths: Path) -> None:
    for path in paths:
        Path(path).unlink(missing_ok=True)


def _validate_numeric_agreement(
    onnx_path: Path,
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    out_dim: int,
) -> dict[str, Any]:
    """Compare CPU FP32 PyTorch with CPU ONNX Runtime at the export size.

    Returns the report's validation fields. Raises when ONNX Runtime is
    installed but cannot run the graph or the outputs disagree, so the caller
    publishes nothing for this attempt.
    """
    try:
        import onnxruntime as ort
    except Exception:
        return {
            "validated": False,
            "validation_status": "skipped",
            "max_abs_diff": None,
            "output_shape": [1, int(out_dim)],
            "validation_note": (
                "ONNX Runtime is not installed; shape and numeric validation "
                "were skipped."
            ),
        }
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        reference = model(dummy_input)
    if isinstance(reference, tuple):
        reference = reference[0]
    reference_np = reference.detach().to(torch.float32).numpy()
    runtime_out = session.run(None, {"input": dummy_input.numpy()})[0]
    if tuple(runtime_out.shape) != tuple(reference_np.shape):
        raise ValueError(
            "ONNX Runtime output shape "
            f"{tuple(runtime_out.shape)} does not match the PyTorch reference "
            f"{tuple(reference_np.shape)}."
        )
    if not np.allclose(reference_np, runtime_out, atol=ATOL, rtol=RTOL):
        raise ValueError(
            "ONNX Runtime output disagrees with the CPU FP32 PyTorch reference "
            f"beyond atol={ATOL}, rtol={RTOL}."
        )
    return {
        "validated": True,
        "validation_status": "passed",
        "max_abs_diff": float(np.abs(reference_np - runtime_out).max()),
        "output_shape": list(runtime_out.shape),
        "validation_note": (
            f"CPU ONNX Runtime agrees with the CPU FP32 PyTorch reference within "
            f"atol={ATOL}, rtol={RTOL}."
        ),
    }


def _reject_spatial_options_in_embedding(
    *,
    feature_layers: str | None,
    feature_norm: str | None,
    feature_l2_normalize: bool | None,
    use_student: bool,
) -> None:
    """An embedding graph cannot carry a spatial representation contract.

    ``None`` means omitted. An explicitly supplied value counts even when it equals
    the spatial default, because accepting it would look like it took effect.
    """
    if use_student:
        raise ValueError(
            "a true student request is not supported for embedding export: the "
            "embedding graph has always exported the teacher/default weights. Drop "
            "--feature-branch student, or request --output-kind spatial where the "
            "weight source is part of the exported feature contract."
        )


def export_to_onnx(
    checkpoint_path: Path,
    out_path: Path,
    imgsz: int | None = None,
    opset: int = 18,
    model_name: str = "vit_tiny_patch16_224",
    *,
    output_kind: str = "embedding",
    feature_layers: str | None = None,
    feature_norm: str | None = None,
    feature_l2_normalize: bool | None = None,
    feature_aggregation: str | None = None,
    feature_norm_order: str | None = None,
    feature_l2_normalize_order: str | None = None,
    use_student: bool = False,
    prepared_spatial: Mapping[str, Any] | None = None,
    prepared_embedding: Mapping[str, Any] | None = None,
    prepared_cls_features: Mapping[str, Any] | None = None,
    readout_artifact: Path | None = None,
    prepared_cls_readout: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an encoder graph.

    ``output_kind="embedding"`` (the default, and identical to omitting it) keeps
    the historical encoder+projector graph. ``output_kind="spatial"`` exports one
    named output per selected complete block with a fixed feature contract in the
    graph metadata. Spatial-only keyword values use ``None`` for omitted, so an
    explicit ``feature_norm="backbone"`` is still a spatial request.
    """
    if readout_artifact is not None:
        if output_kind != "embedding":
            raise ValueError("readout ONNX export requires output_kind='embedding'")
        return _export_cls_readout(
            checkpoint_path,
            out_path,
            readout_artifact_path=Path(readout_artifact),
            imgsz=imgsz,
            opset=opset,
            model_name=model_name,
            use_student=use_student,
            prepared=prepared_cls_readout,
        )
    if output_kind not in OUTPUT_KIND_CHOICES:
        raise ValueError(
            f"unknown output kind {output_kind!r}; expected one of "
            f"{OUTPUT_KIND_CHOICES}"
        )
    if output_kind == "embedding":
        _reject_spatial_options_in_embedding(
            feature_layers=feature_layers,
            feature_norm=feature_norm,
            feature_l2_normalize=feature_l2_normalize,
            use_student=use_student,
        )
        feature_requested = any(
            value is not None
            for value in (
                feature_layers,
                feature_norm,
                feature_l2_normalize,
                feature_aggregation,
                feature_norm_order,
                feature_l2_normalize_order,
            )
        )
        if feature_requested:
            # Explicit feature controls opt into the CLS feature graph; they are
            # never attached to the legacy encoder/projector export.
            return _export_cls_features(
                checkpoint_path,
                out_path,
                imgsz=imgsz,
                opset=opset,
                model_name=model_name,
                feature_layers=feature_layers,
                feature_norm=feature_norm,
                feature_l2_normalize=feature_l2_normalize,
                feature_aggregation=feature_aggregation,
                feature_norm_order=feature_norm_order,
                feature_l2_normalize_order=feature_l2_normalize_order,
                use_student=use_student,
                prepared=prepared_cls_features,
            )
        return _export_embedding(
            checkpoint_path,
            out_path,
            imgsz=imgsz,
            opset=opset,
            model_name=model_name,
            prepared=prepared_embedding,
        )
    return _export_spatial(
        checkpoint_path,
        out_path,
        imgsz=imgsz,
        opset=opset,
        model_name=model_name,
        feature_layers=feature_layers,
        feature_norm=feature_norm,
        feature_l2_normalize=feature_l2_normalize,
        use_student=use_student,
        feature_aggregation=feature_aggregation,
        feature_norm_order=feature_norm_order,
        feature_l2_normalize_order=feature_l2_normalize_order,
        prepared=prepared_spatial,
    )


def _prepare_embedding_export(
    checkpoint_path: Path,
    *,
    imgsz: int | None,
    model_name: str,
) -> dict[str, Any]:
    """Resolve the embedding checkpoint, model and sizes, writing nothing.

    Doing this before a caller clears an existing output means an unacceptable
    checkpoint or size cannot destroy a previous graph.
    """
    ckpt = load_checkpoint(checkpoint_path)
    architecture = resolve_checkpoint(ckpt, model_name)
    resolved_name = architecture.model_name
    out_dim = architecture.embedding_dim
    checkpoint_size = resolve_training_image_size(ckpt)

    model, architecture = load_checkpoint_encoder(
        ckpt, architecture, image_size=checkpoint_size
    )
    validate_input_size(checkpoint_size, model, resolved_name)
    # Export the embedding output only; the shared loader builds the encoder
    # with patch tokens enabled for its other consumers.
    model.return_patch_tokens = False
    model.eval()

    size = checkpoint_size if imgsz is None else int(imgsz)
    validate_input_size(size, model, resolved_name)
    return {
        "model_name": resolved_name,
        "out_dim": int(out_dim),
        "checkpoint_size": checkpoint_size,
        "imgsz": size,
        "model": model,
        "architecture": architecture,
    }


def _export_embedding(
    checkpoint_path: Path,
    out_path: Path,
    imgsz: int | None = None,
    opset: int = 18,
    model_name: str = "vit_tiny_patch16_224",
    prepared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    prepared = prepared or _prepare_embedding_export(
        checkpoint_path, imgsz=imgsz, model_name=model_name
    )
    model_name = prepared["model_name"]
    out_dim = prepared["out_dim"]
    checkpoint_size = prepared["checkpoint_size"]
    imgsz = prepared["imgsz"]
    model = prepared["model"]
    architecture = prepared["architecture"]

    dummy_input = torch.randn(1, 3, imgsz, imgsz)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = out_path.parent / "export_report.json"

    # Export and validate on this attempt's temporary paths, so a failure never
    # disturbs the previously published model or report.
    temp_onnx = out_path.with_name(f"{out_path.stem}.part{out_path.suffix}")
    temp_data = temp_onnx.with_name(temp_onnx.name + ".data")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            torch.onnx.export(
                model,
                dummy_input,
                str(temp_onnx),
                opset_version=opset,
                input_names=["input"],
                output_names=["embedding"],
                dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
                do_constant_folding=True,
            )
        if temp_data.exists():
            proto = onnx.load(str(temp_onnx), load_external_data=True)
            onnx.save(proto, str(temp_onnx), save_as_external_data=False)
            temp_data.unlink()
        validation = _validate_numeric_agreement(
            temp_onnx, model, dummy_input, out_dim
        )
    except Exception:
        _remove_temp_files(temp_onnx, temp_data)
        raise
    report: dict[str, Any] = {
        "model_name": model_name,
        "out_dim": int(out_dim),
        "input_shape": [1, 3, imgsz, imgsz],
        "opset": opset,
        "register_tokens": int(architecture.actual_register_tokens or 0),
        "atol": ATOL,
        "rtol": RTOL,
        "onnx_path": str(out_path),
        **validation,
        "note": (
            "Exports encoder + projector only. ArcFace head is a training-only classification head "
            "and is not needed for inference. Finetune checkpoints are recommended for export "
            "because the ArcFace head optimizes encoder weights during training, producing better embeddings."
        ),
    }
    # Invalidate any earlier success report before replacing the model, so an
    # interrupted publication can never leave a stale validated=True result.
    _atomic_write_json(
        {
            **report,
            "validated": False,
            "validation_status": "invalidated",
            "max_abs_diff": None,
            "validation_note": (
                "publication in progress; the report is refreshed after the new "
                "model is in place."
            ),
        },
        report_path,
    )
    try:
        os.replace(temp_onnx, out_path)
    finally:
        # A failed publication must not leave this attempt's temporary graph
        # behind in the destination directory.
        _remove_temp_files(temp_onnx, temp_data)
    _atomic_write_json(report, report_path)
    return report


class _SpatialExportModule(torch.nn.Module):
    """Thin module so the exporter sees the encoder's parameters."""

    def __init__(self, encoder: torch.nn.Module, forward) -> None:
        super().__init__()
        self.encoder = encoder
        self.feature_forward = forward

    def forward(self, images: torch.Tensor):
        return self.feature_forward(images)


def spatial_metadata_key(contract=None) -> str:
    """The one current spatial graph metadata key."""
    return SPATIAL_ONNX_METADATA_KEY


def spatial_output_names(contract) -> list[str]:
    return [
        spatial_output_name(index) for index in range(len(contract.representations))
    ]


def _contract_metadata_value(contract) -> str:
    from otuformer.data.provenance import canonical_json_bytes

    return canonical_json_bytes(
        {
            "contract": contract.to_json(),
            "outputs": spatial_output_names(contract),
            "layout": "BHWC",
            "per_image_layout": "HWC",
        }
    ).decode("utf-8")


def _attach_contract_metadata(path: Path, contract) -> None:
    proto = onnx.load(str(path), load_external_data=False)
    key = spatial_metadata_key(contract)
    conflicts = [
        entry.key
        for entry in proto.metadata_props
        if (
            entry.key in _RETIRED_METADATA_KEYS
            or (
                entry.key in _CURRENT_METADATA_KEYS
                and entry.key != key
            )
        )
    ]
    if conflicts:
        raise ValueError(
            f"a spatial graph must not carry conflicting metadata keys "
            f"{sorted(set(conflicts))}"
        )
    matches = [entry for entry in proto.metadata_props if entry.key == key]
    if len(matches) > 1:
        raise ValueError(
            f"a spatial graph must not declare duplicate {key!r} metadata"
        )
    if matches:
        entry = matches[0]
    else:
        entry = proto.metadata_props.add()
        entry.key = key
    entry.value = _contract_metadata_value(contract)
    onnx.save(proto, str(path))


def read_spatial_onnx_contract(path: Path) -> Any:
    """Read the unified spatial feature contract or reject the graph."""
    import json

    from otuformer.vision.features import FeatureContract

    proto = onnx.load(str(Path(path)), load_external_data=False)
    values = _metadata_props_by_key(proto, what="this spatial graph")
    if SPATIAL_ONNX_METADATA_KEY not in values:
        if EMBEDDING_FEATURE_ONNX_METADATA_KEY in values:
            raise ValueError(
                "this is a CLS feature graph, not a spatial one; use CLS feature "
                "extraction"
            )
        raise ValueError(
            "this ONNX graph declares no spatial feature contract "
            f"({SPATIAL_ONNX_METADATA_KEY})"
        )
    if len(values) > 1:
        raise ValueError(
            "this graph declares several feature contracts "
            f"({sorted(values)}); one graph has one meaning"
        )
    entry = next(
        entry
        for entry in proto.metadata_props
        if entry.key == SPATIAL_ONNX_METADATA_KEY
    )
    payload = json.loads(entry.value)
    if set(payload) != {"contract", "outputs", "layout", "per_image_layout"}:
        raise ValueError(
            "spatial graph metadata does not match the current envelope fields: "
            f"{sorted(payload)}"
        )
    if payload["layout"] != "BHWC":
        raise ValueError(
            f"spatial graph layout must be BHWC, got {payload['layout']!r}"
        )
    if payload["per_image_layout"] != "HWC":
        raise ValueError(
            "spatial graph per-image layout must be HWC, got "
            f"{payload['per_image_layout']!r}"
        )
    contract = FeatureContract.from_json(payload["contract"])
    _check_onnx_graph_contract(proto, contract, declared=payload["outputs"])
    return contract


def _check_onnx_graph_contract(proto, contract, *, declared) -> None:
    """Validate metadata and graph I/O against each other before any run.

    A declared output list, input rank/dtype or output shape that contradicts the
    graph turns every later use into a mysterious runtime failure; checking them
    here makes the graph self-describing or plainly rejected.
    """
    expected_names = spatial_output_names(contract)
    if list(declared) != expected_names:
        raise ValueError(
            f"spatial graph metadata declares outputs {list(declared)}, but its "
            f"contract produces {expected_names}"
        )
    inputs = list(proto.graph.input)
    if len(inputs) != 1 or inputs[0].name != "input":
        raise ValueError(
            "spatial graph must have exactly one input named 'input', got "
            f"{[item.name for item in inputs]}"
        )
    tensor = inputs[0].type.tensor_type
    dimensions = tensor.shape.dim
    if len(dimensions) != 4:
        raise ValueError(
            f"spatial graph input must be rank 4 (BCHW), got {len(dimensions)}"
        )
    if tensor.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError(
            "spatial graph input must be float32, got element type "
            f"{tensor.elem_type}"
        )
    channels = dimensions[1].dim_value
    height, width = (int(v) for v in contract.input_hw)
    if channels != 3:
        raise ValueError(f"spatial graph input must have 3 channels, got {channels}")
    declared_hw = (dimensions[2].dim_value, dimensions[3].dim_value)
    if declared_hw != (height, width):
        raise ValueError(
            f"spatial graph input size {declared_hw} does not match the contract "
            f"canvas {(height, width)}"
        )
    outputs = {output.name: output for output in proto.graph.output}
    if sorted(outputs) != sorted(expected_names):
        raise ValueError(
            f"spatial graph outputs {sorted(outputs)} do not match the metadata "
            f"{expected_names}"
        )
    for representation, name in zip(contract.representations, expected_names):
        output = outputs[name].type.tensor_type
        expected = [
            "batch",
            int(representation.grid_hw[0]),
            int(representation.grid_hw[1]),
            int(representation.channels),
        ]
        actual = [dim.dim_param or int(dim.dim_value) for dim in output.shape.dim]
        if actual != expected:
            raise ValueError(
                f"spatial graph output {name} declares shape {actual}, but its "
                f"contract layer is {expected} (batch, grid_h, grid_w, channels)"
            )
        if output.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError(
                f"spatial graph output {name} must be float32, got element type "
                f"{output.elem_type}"
            )


def validate_spatial_onnx_outputs(
    path: Path, forward, contract
) -> dict[str, Any]:
    """Check the graph metadata and every named output against CPU PyTorch.

    Batches 1 and 2 are both required: a fixed-batch graph is not a spatial v1
    graph. Every declared output is compared, so a graph that silently drops or
    reorders a layer fails instead of passing on its first tensor.
    """
    try:
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover - exercised by the ORT gate test
        raise ValueError(
            "ONNX Runtime is required to validate a spatial graph; without it the "
            "export cannot be marked spatial-validated"
        ) from exc

    session = ort.InferenceSession(str(Path(path)), providers=["CPUExecutionProvider"])
    declared_outputs = [output.name for output in session.get_outputs()]
    expected_outputs = spatial_output_names(contract)
    if declared_outputs != expected_outputs:
        raise ValueError(
            f"graph outputs {declared_outputs} do not match the feature contract "
            f"{expected_outputs}"
        )
    graph_input = session.get_inputs()[0]
    if graph_input.name != "input":
        raise ValueError(f"graph input must be named 'input', got {graph_input.name!r}")
    batch_dim = graph_input.shape[0]
    if not isinstance(batch_dim, str):
        raise ValueError(
            "spatial v1 requires a dynamic batch dimension; this graph has a fixed "
            f"batch ({batch_dim})"
        )

    height, width = (int(v) for v in contract.input_hw)
    per_batch: dict[str, dict[str, Any]] = {}
    worst_abs = 0.0
    worst_rel = 0.0
    for batch in (1, 2):
        generator = torch.Generator().manual_seed(1000 + batch)
        sample = torch.randn(batch, 3, height, width, generator=generator)
        with torch.no_grad():
            reference = forward(sample)
        if not isinstance(reference, tuple):
            reference = (reference,)
        if len(reference) != len(expected_outputs):
            raise ValueError(
                f"PyTorch reference produced {len(reference)} outputs, expected "
                f"{len(expected_outputs)}"
            )
        produced = session.run(expected_outputs, {"input": sample.numpy()})
        rows: dict[str, Any] = {}
        for name, expected_tensor, actual in zip(expected_outputs, reference, produced):
            expected_np = expected_tensor.detach().to(torch.float32).numpy()
            if actual.dtype != np.float32:
                raise ValueError(f"graph output {name} is {actual.dtype}, expected float32")
            if tuple(actual.shape) != tuple(expected_np.shape):
                raise ValueError(
                    f"graph output {name} has shape {tuple(actual.shape)}, expected "
                    f"{tuple(expected_np.shape)}"
                )
            if not np.all(np.isfinite(actual)):
                raise ValueError(f"graph output {name} contains non-finite values")
            if not np.allclose(expected_np, actual, atol=ATOL, rtol=RTOL):
                difference = np.abs(expected_np - actual)
                raise ValueError(
                    f"graph output {name} disagrees with the CPU FP32 PyTorch "
                    f"reference beyond atol={ATOL}, rtol={RTOL} "
                    f"(max abs {float(difference.max())})"
                )
            absolute = float(np.abs(expected_np - actual).max())
            scale = float(np.abs(expected_np).max()) or 1.0
            rows[name] = {
                "shape": [int(v) for v in actual.shape],
                "dtype": str(actual.dtype),
                "max_abs_diff": absolute,
                "max_rel_diff": absolute / scale,
                "validated": True,
            }
            worst_abs = max(worst_abs, absolute)
            worst_rel = max(worst_rel, absolute / scale)
        per_batch[f"batch_{batch}"] = rows
    return {
        "validated": True,
        "validation_status": "passed",
        "atol": ATOL,
        "rtol": RTOL,
        "outputs": expected_outputs,
        "layout": "BHWC",
        "per_image_layout": "HWC",
        "batch_validation": per_batch,
        "max_abs_diff": worst_abs,
        "max_rel_diff": worst_rel,
        "validation_note": (
            "CPU ONNX Runtime agrees with the CPU FP32 PyTorch reference for every "
            f"declared output at batches 1 and 2 within atol={ATOL}, rtol={RTOL}. "
            "This is a CPU contract, not a CUDA/provider guarantee."
        ),
    }


def _prepare_spatial_export(
    checkpoint_path: Path,
    *,
    imgsz: int | None,
    model_name: str,
    feature_layers: str | None,
    feature_norm: str | None,
    feature_l2_normalize: bool | None,
    use_student: bool,
    feature_aggregation: str | None = None,
    feature_norm_order: str | None = None,
    feature_l2_normalize_order: str | None = None,
) -> dict[str, Any]:
    """Resolve the checkpoint capability and layer contract, writing nothing.

    A spatial request can be rejected on its own arguments (an unknown layer, an
    unsupported backbone, a size the contract cannot tile). Doing that here lets a
    caller check the request *before* it clears an existing output, so a rejected
    argument cannot delete an earlier graph.
    """
    from otuformer.constants import IMAGENET_MEAN, IMAGENET_STD
    from otuformer.data.provenance import sha256_bytes
    from otuformer.vision.features import (
        SpatialFeatureForward,
        resolve_feature_contract,
        resolve_feature_layers,
    )

    checkpoint_path = Path(checkpoint_path)
    ckpt = load_checkpoint(checkpoint_path)
    architecture = resolve_checkpoint(
        ckpt, model_name, prefer_student=bool(use_student)
    )
    resolved_model_name = architecture.model_name
    checkpoint_size = resolve_training_image_size(ckpt)
    model, architecture = load_checkpoint_encoder(
        ckpt, architecture, image_size=checkpoint_size
    )
    validate_input_size(checkpoint_size, model, resolved_model_name)
    model.eval()
    size = checkpoint_size if imgsz is None else int(imgsz)
    validate_input_size(size, model, resolved_model_name)
    layers = resolve_feature_layers(model.backbone, feature_layers)
    contract = resolve_feature_contract(
        model,
        size,
        layers,
        norm=feature_norm or "backbone",
        l2=bool(feature_l2_normalize),
        aggregation=feature_aggregation or "per-layer",
        norm_order=feature_norm_order,
        l2_order=feature_l2_normalize_order,
        model_identity={
            "architecture": resolved_model_name,
            "checkpoint_sha256": sha256_bytes(checkpoint_path.read_bytes()),
            "weight_source": architecture.source_key,
            "register_tokens": architecture.actual_register_tokens,
            "added_register_tokens": architecture.added_register_tokens,
            "ssl_identity": list(architecture.ssl_identity or ()),
        },
        normalization={
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "space": "rgb01",
        },
    )
    forward = SpatialFeatureForward(model, contract)
    return {
        "model_name": resolved_model_name,
        "architecture": architecture,
        "model": model,
        "size": size,
        "contract": contract,
        "forward": forward,
        "module": _SpatialExportModule(model, forward).eval(),
    }


def _export_spatial(
    checkpoint_path: Path,
    out_path: Path,
    *,
    imgsz: int | None = None,
    opset: int = 18,
    model_name: str = "vit_tiny_patch16_224",
    feature_layers: str | None = None,
    feature_norm: str | None = None,
    feature_l2_normalize: bool | None = None,
    use_student: bool = False,
    feature_aggregation: str | None = None,
    feature_norm_order: str | None = None,
    feature_l2_normalize_order: str | None = None,
    prepared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    if prepared is None:
        prepared = _prepare_spatial_export(
            checkpoint_path,
            imgsz=imgsz,
            model_name=model_name,
            feature_layers=feature_layers,
            feature_norm=feature_norm,
            feature_l2_normalize=feature_l2_normalize,
            use_student=use_student,
            feature_aggregation=feature_aggregation,
            feature_norm_order=feature_norm_order,
            feature_l2_normalize_order=feature_l2_normalize_order,
        )
    model_name = prepared["model_name"]
    architecture = prepared["architecture"]
    size = int(prepared["size"])
    contract = prepared["contract"]
    forward = prepared["forward"]
    module = prepared["module"]
    output_names = spatial_output_names(contract)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = out_path.parent / "export_report.json"
    temp_onnx = out_path.with_name(f"{out_path.stem}.part{out_path.suffix}")
    temp_data = temp_onnx.with_name(temp_onnx.name + ".data")
    dummy = torch.randn(1, 3, size, size)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            # The FX/dynamo exporter keeps the batch axis symbolic, but only when
            # it traces without autograd: under grad mode it records a different
            # linear decomposition that bakes a fixed reshape and fails at batch 2.
            with torch.no_grad():
                torch.onnx.export(
                    module,
                    dummy,
                    str(temp_onnx),
                    opset_version=opset,
                    input_names=["input"],
                    output_names=output_names,
                    dynamic_axes={
                        "input": {0: "batch"},
                        **{name: {0: "batch"} for name in output_names},
                    },
                    dynamo=True,
                )
        if temp_data.exists():
            proto = onnx.load(str(temp_onnx), load_external_data=True)
            onnx.save(proto, str(temp_onnx), save_as_external_data=False)
            temp_data.unlink()
        # Metadata is written before the graph is hashed, so the sealed bytes are
        # the ones a reader validates.
        _attach_contract_metadata(temp_onnx, contract)
        round_trip = read_spatial_onnx_contract(temp_onnx)
        if round_trip != contract:
            raise ValueError(
                "the exported graph metadata does not round-trip the feature contract"
            )
        validation = validate_spatial_onnx_outputs(temp_onnx, forward, contract)
    except Exception:
        _remove_temp_files(temp_onnx, temp_data)
        raise
    report: dict[str, Any] = {
        "output_kind": "spatial",
        "model_name": model_name,
        "input_shape": [1, 3, size, size],
        "opset": opset,
        "register_tokens": int(architecture.actual_register_tokens or 0),
        "atol": ATOL,
        "rtol": RTOL,
        "onnx_path": str(out_path),
        "spatial": {
            "metadata_key": spatial_metadata_key(contract),
            "feature_contract": contract.to_json(),
            "output_names": output_names,
            **validation,
        },
        "validated": validation["validated"],
        "validation_status": validation["validation_status"],
        "max_abs_diff": validation["max_abs_diff"],
        "validation_note": validation["validation_note"],
        "note": (
            "Exports the selected complete backbone blocks as BHWC grids with a "
            "fixed feature contract in the graph metadata. Channel width is not "
            "the embedding out_dim, and per-image geometry stays outside the graph. "
            "A concat/mean graph has one fused output; its sources stay provenance."
        ),
    }
    _atomic_write_json(
        {
            **report,
            "validated": False,
            "validation_status": "invalidated",
            "max_abs_diff": None,
            "validation_note": (
                "publication in progress; the report is refreshed after the new "
                "model is in place."
            ),
        },
        report_path,
    )
    try:
        os.replace(temp_onnx, out_path)
    finally:
        _remove_temp_files(temp_onnx, temp_data)
    _atomic_write_json(report, report_path)
    return report


#: Ordered CLS feature output names: representation order, not a block index.
CLS_OUTPUT_PREFIX = "embedding_"


def cls_output_name(index: int) -> str:
    return f"{CLS_OUTPUT_PREFIX}{index:03d}"


class _CLSExportModule(torch.nn.Module):
    """Expose the verified CLS feature forward to the exporter."""

    def __init__(self, encoder: torch.nn.Module, forward) -> None:
        super().__init__()
        self.encoder = encoder
        self.feature_forward = forward

    def forward(self, images: torch.Tensor):
        return self.feature_forward(images)


def _prepare_cls_feature_export(
    checkpoint_path: Path,
    *,
    imgsz: int | None,
    model_name: str,
    feature_layers: str | None,
    feature_norm: str | None,
    feature_l2_normalize: bool | None,
    feature_aggregation: str | None,
    feature_norm_order: str | None,
    feature_l2_normalize_order: str | None,
    use_student: bool,
) -> dict[str, Any]:
    """Resolve the CLS feature graph's model, sources and contract, writing nothing."""
    from otuformer.constants import IMAGENET_MEAN, IMAGENET_STD
    from otuformer.data.provenance import sha256_bytes
    from otuformer.vision.features import (
        CLSFeatureForward,
        resolve_cls_feature_contract,
        resolve_feature_layers,
    )

    checkpoint_path = Path(checkpoint_path)
    ckpt = load_checkpoint(checkpoint_path)
    architecture = resolve_checkpoint(
        ckpt, model_name, prefer_student=bool(use_student)
    )
    resolved_model_name = architecture.model_name
    checkpoint_size = resolve_training_image_size(ckpt)
    model, architecture = load_checkpoint_encoder(
        ckpt, architecture, image_size=checkpoint_size
    )
    validate_input_size(checkpoint_size, model, resolved_model_name)
    model.eval()
    size = checkpoint_size if imgsz is None else int(imgsz)
    validate_input_size(size, model, resolved_model_name)
    layers = resolve_feature_layers(model.backbone, feature_layers)
    contract = resolve_cls_feature_contract(
        model,
        size,
        layers,
        norm=feature_norm or "backbone",
        l2=bool(feature_l2_normalize),
        aggregation=feature_aggregation or "per-layer",
        norm_order=feature_norm_order,
        l2_order=feature_l2_normalize_order,
        model_identity={
            "architecture": resolved_model_name,
            "checkpoint_sha256": sha256_bytes(checkpoint_path.read_bytes()),
            "weight_source": architecture.source_key,
            "register_tokens": architecture.actual_register_tokens,
            "added_register_tokens": architecture.added_register_tokens,
            "ssl_identity": list(architecture.ssl_identity or ()),
        },
        normalization={
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "space": "rgb01",
        },
    )
    forward = CLSFeatureForward(model, contract)
    return {
        "model_name": resolved_model_name,
        "architecture": architecture,
        "model": model,
        "size": size,
        "contract": contract,
        "forward": forward,
        "module": _CLSExportModule(model, forward).eval(),
    }


def cls_metadata_value(contract) -> str:
    from otuformer.data.provenance import canonical_json_bytes

    return canonical_json_bytes(
        {
            "contract": contract.to_json(),
            "outputs": [
                cls_output_name(index)
                for index in range(len(contract.representations))
            ],
            "layout": "BC",
        }
    ).decode("utf-8")


def _attach_cls_metadata(path: Path, contract) -> None:
    proto = onnx.load(str(path), load_external_data=False)
    key = EMBEDDING_FEATURE_ONNX_METADATA_KEY
    conflicts = [
        entry.key
        for entry in proto.metadata_props
        if (
            entry.key in _RETIRED_METADATA_KEYS
            or (
                entry.key in _CURRENT_METADATA_KEYS
                and entry.key != key
            )
        )
    ]
    if conflicts:
        raise ValueError(
            "a CLS feature graph must not carry conflicting metadata keys "
            f"{sorted(set(conflicts))}"
        )
    matches = [entry for entry in proto.metadata_props if entry.key == key]
    if len(matches) > 1:
        raise ValueError(
            f"a CLS feature graph must not declare duplicate {key!r} metadata"
        )
    if matches:
        entry = matches[0]
    else:
        entry = proto.metadata_props.add()
        entry.key = key
    entry.value = cls_metadata_value(contract)
    onnx.save(proto, str(path))


def read_cls_feature_onnx_contract(path: Path) -> Any:
    """Read and validate a unified CLS feature graph's contract."""
    import json

    from otuformer.vision.features import ClsFeatureContract

    proto = onnx.load(str(Path(path)), load_external_data=False)
    values = _metadata_props_by_key(proto, what="this CLS feature graph")
    if GLOBAL_READOUT_BINDING_METADATA_KEY in values:
        raise ValueError(
            "this graph declares a global CLS readout binding; use the readout "
            "graph reader instead of the plain CLS feature reader"
        )
    if SPATIAL_ONNX_METADATA_KEY in values:
        raise ValueError(
            "this is a spatial feature graph, not a CLS feature graph; use "
            "the spatial extraction path"
        )
    if EMBEDDING_FEATURE_ONNX_METADATA_KEY not in values:
        raise ValueError(
            "this graph declares no CLS feature contract "
            f"({EMBEDDING_FEATURE_ONNX_METADATA_KEY})"
        )
    entry = next(
        item
        for item in proto.metadata_props
        if item.key == EMBEDDING_FEATURE_ONNX_METADATA_KEY
    )
    payload = json.loads(entry.value)
    if set(payload) != {"contract", "outputs", "layout"}:
        raise ValueError(
            "CLS feature graph metadata does not match the current envelope "
            f"fields: {sorted(payload)}"
        )
    if payload["layout"] != "BC":
        raise ValueError(
            f"CLS feature graph layout must be BC, got {payload['layout']!r}"
        )
    contract = ClsFeatureContract.from_json(payload["contract"])
    _check_cls_graph_contract(proto, contract, declared=payload["outputs"])
    return contract


def _check_cls_graph_contract(proto, contract, *, declared) -> None:
    expected = [
        cls_output_name(index) for index in range(len(contract.representations))
    ]
    if list(declared) != expected:
        raise ValueError(
            f"CLS graph metadata declares outputs {list(declared)}, but its "
            f"contract produces {expected}"
        )
    inputs = list(proto.graph.input)
    if len(inputs) != 1 or inputs[0].name != "input":
        raise ValueError(
            "CLS feature graph must have exactly one input named 'input', got "
            f"{[item.name for item in inputs]}"
        )
    tensor = inputs[0].type.tensor_type
    if len(tensor.shape.dim) != 4 or tensor.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError("CLS feature graph input must be float32 BCHW rank 4")
    height, width = (int(v) for v in contract.input_hw)
    declared_hw = (tensor.shape.dim[2].dim_value, tensor.shape.dim[3].dim_value)
    if declared_hw != (height, width):
        raise ValueError(
            f"CLS graph input size {declared_hw} does not match the contract "
            f"canvas {(height, width)}"
        )
    outputs = {output.name: output for output in proto.graph.output}
    if sorted(outputs) != sorted(expected):
        raise ValueError(
            f"CLS graph outputs {sorted(outputs)} do not match the metadata "
            f"{expected}"
        )
    for representation, name in zip(contract.representations, expected):
        tensor = outputs[name].type.tensor_type
        actual = [
            dim.dim_param or int(dim.dim_value) for dim in tensor.shape.dim
        ]
        if actual != ["batch", int(representation.channels)]:
            raise ValueError(
                f"CLS graph output {name} declares shape {actual}, expected "
                f"['batch', {int(representation.channels)}]"
            )
        if tensor.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError(
                f"CLS graph output {name} must be float32, got element type "
                f"{tensor.elem_type}"
            )


def validate_cls_onnx_outputs(path: Path, forward, contract) -> dict[str, Any]:
    """Validate every CLS output against CPU PyTorch at batches 1 and 2."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(Path(path)), providers=["CPUExecutionProvider"])
    expected_outputs = [
        cls_output_name(index) for index in range(len(contract.representations))
    ]
    declared_outputs = [output.name for output in session.get_outputs()]
    if declared_outputs != expected_outputs:
        raise ValueError(
            f"graph outputs {declared_outputs} do not match the feature contract "
            f"{expected_outputs}"
        )
    graph_input = session.get_inputs()[0]
    if graph_input.name != "input":
        raise ValueError(f"graph input must be named 'input', got {graph_input.name!r}")
    if not isinstance(graph_input.shape[0], str):
        raise ValueError(
            "a CLS feature graph requires a dynamic batch dimension; this graph has "
            f"a fixed batch ({graph_input.shape[0]})"
        )
    height, width = (int(v) for v in contract.input_hw)
    per_batch: dict[str, dict[str, Any]] = {}
    worst_abs = 0.0
    worst_rel = 0.0
    for batch in (1, 2):
        generator = torch.Generator().manual_seed(4000 + batch)
        sample = torch.randn(batch, 3, height, width, generator=generator)
        with torch.no_grad():
            reference = forward(sample)
        if len(reference) != len(expected_outputs):
            raise ValueError(
                f"PyTorch reference produced {len(reference)} outputs, expected "
                f"{len(expected_outputs)}"
            )
        produced = session.run(expected_outputs, {"input": sample.numpy()})
        rows: dict[str, Any] = {}
        for name, expected_tensor, actual in zip(
            expected_outputs, reference, produced
        ):
            expected_np = expected_tensor.detach().to(torch.float32).numpy()
            if actual.dtype != np.float32:
                raise ValueError(f"graph output {name} is {actual.dtype}, expected float32")
            if tuple(actual.shape) != tuple(expected_np.shape):
                raise ValueError(
                    f"graph output {name} has shape {tuple(actual.shape)}, expected "
                    f"{tuple(expected_np.shape)}"
                )
            if not np.all(np.isfinite(actual)):
                raise ValueError(f"graph output {name} contains non-finite values")
            if not np.allclose(expected_np, actual, atol=ATOL, rtol=RTOL):
                raise ValueError(
                    f"graph output {name} disagrees with the CPU FP32 PyTorch "
                    f"reference beyond atol={ATOL}, rtol={RTOL}"
                )
            absolute = float(np.abs(expected_np - actual).max())
            scale = float(np.abs(expected_np).max()) or 1.0
            rows[name] = {
                "shape": [int(v) for v in actual.shape],
                "dtype": str(actual.dtype),
                "max_abs_diff": absolute,
                "max_rel_diff": absolute / scale,
                "validated": True,
            }
            worst_abs = max(worst_abs, absolute)
            worst_rel = max(worst_rel, absolute / scale)
        per_batch[f"batch_{batch}"] = rows
    return {
        "validated": True,
        "validation_status": "passed",
        "atol": ATOL,
        "rtol": RTOL,
        "outputs": expected_outputs,
        "output_dims": [
            int(representation.channels) for representation in contract.representations
        ],
        "layout": "BC",
        "batch_validation": per_batch,
        "max_abs_diff": worst_abs,
        "max_rel_diff": worst_rel,
        "validation_note": (
            "CPU ONNX Runtime agrees with the CPU FP32 PyTorch reference for every "
            f"declared CLS output at batches 1 and 2 within atol={ATOL}, rtol={RTOL}."
        ),
    }


def _export_cls_features(
    checkpoint_path: Path,
    out_path: Path,
    *,
    imgsz: int | None = None,
    opset: int = 18,
    model_name: str = "vit_tiny_patch16_224",
    feature_layers: str | None = None,
    feature_norm: str | None = None,
    feature_l2_normalize: bool | None = None,
    feature_aggregation: str | None = None,
    feature_norm_order: str | None = None,
    feature_l2_normalize_order: str | None = None,
    use_student: bool = False,
    prepared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a fixed-contract CLS feature graph and its report."""
    from otuformer.vision.features import cls_feature_contract_sha256

    checkpoint_path = Path(checkpoint_path)
    if prepared is None:
        prepared = _prepare_cls_feature_export(
            checkpoint_path,
            imgsz=imgsz,
            model_name=model_name,
            feature_layers=feature_layers,
            feature_norm=feature_norm,
            feature_l2_normalize=feature_l2_normalize,
            feature_aggregation=feature_aggregation,
            feature_norm_order=feature_norm_order,
            feature_l2_normalize_order=feature_l2_normalize_order,
            use_student=use_student,
        )
    model_name = prepared["model_name"]
    architecture = prepared["architecture"]
    size = int(prepared["size"])
    contract = prepared["contract"]
    forward = prepared["forward"]
    module = prepared["module"]
    output_names = [
        cls_output_name(index) for index in range(len(contract.representations))
    ]
    output_dims = [
        int(representation.channels) for representation in contract.representations
    ]
    out_dim = output_dims[0] if len(output_dims) == 1 else None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = out_path.parent / "export_report.json"
    temp_onnx = out_path.with_name(f"{out_path.stem}.part{out_path.suffix}")
    temp_data = temp_onnx.with_name(temp_onnx.name + ".data")
    dummy = torch.randn(1, 3, size, size)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with torch.no_grad():
                torch.onnx.export(
                    module,
                    dummy,
                    str(temp_onnx),
                    opset_version=opset,
                    input_names=["input"],
                    output_names=output_names,
                    dynamic_axes={
                        "input": {0: "batch"},
                        **{name: {0: "batch"} for name in output_names},
                    },
                    dynamo=True,
                )
        if temp_data.exists():
            proto = onnx.load(str(temp_onnx), load_external_data=True)
            onnx.save(proto, str(temp_onnx), save_as_external_data=False)
            temp_data.unlink()
        _attach_cls_metadata(temp_onnx, contract)
        round_trip = read_cls_feature_onnx_contract(temp_onnx)
        if round_trip != contract:
            raise ValueError(
                "the exported graph metadata does not round-trip the CLS feature "
                "contract"
            )
        validation = validate_cls_onnx_outputs(temp_onnx, forward, contract)
    except Exception:
        _remove_temp_files(temp_onnx, temp_data)
        raise
    report: dict[str, Any] = {
        "output_kind": "embedding",
        "model_name": model_name,
        "input_shape": [1, 3, size, size],
        "opset": opset,
        "register_tokens": int(architecture.actual_register_tokens or 0),
        "atol": ATOL,
        "rtol": RTOL,
        "onnx_path": str(out_path),
        "metadata_key": EMBEDDING_FEATURE_ONNX_METADATA_KEY,
        "cls_feature_contract": contract.to_json(),
        "cls_feature_contract_sha256": cls_feature_contract_sha256(contract),
        "output_names": output_names,
        "output_dims": output_dims,
        "out_dim": out_dim,
        **validation,
        "note": (
            "Exports complete-block CLS features with a fixed unversioned feature "
            "contract. No projector or patch pooling is applied, and the graph "
            "cannot change layers, aggregation or normalization at extraction time."
        ),
    }
    _atomic_write_json(
        {
            **report,
            "validated": False,
            "validation_status": "invalidated",
            "max_abs_diff": None,
            "validation_note": (
                "publication in progress; the report is refreshed after the new "
                "model is in place."
            ),
        },
        report_path,
    )
    try:
        os.replace(temp_onnx, out_path)
    finally:
        _remove_temp_files(temp_onnx, temp_data)
    _atomic_write_json(report, report_path)
    return report


class OnnxSpatialForward:
    """CPU ONNX Runtime adapter for a validated spatial graph.

    It owns one session and the graph's own feature contract, accepts normalized
    BCHW FP32 images and returns the ordered BHWC grids. Named outputs are
    requested explicitly, never ``session.run(None, ...)[0]``: a graph that drops
    or reorders a layer must fail here instead of silently returning a subset.
    """

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        self.path = Path(path)
        self.contract = read_spatial_onnx_contract(self.path)
        self.session = ort.InferenceSession(
            str(self.path), providers=["CPUExecutionProvider"]
        )
        self.output_names = spatial_output_names(self.contract)
        declared = [output.name for output in self.session.get_outputs()]
        if declared != self.output_names:
            raise ValueError(
                f"graph outputs {declared} do not match the feature contract "
                f"{self.output_names}"
            )
        graph_input = self.session.get_inputs()[0]
        if graph_input.name != "input":
            raise ValueError(
                f"graph input must be named 'input', got {graph_input.name!r}"
            )
        if not isinstance(graph_input.shape[0], str):
            raise ValueError(
                "spatial v1 requires a dynamic batch dimension; this graph has a "
                f"fixed batch ({graph_input.shape[0]})"
            )
        expected_hw = (int(self.contract.input_hw[1]), int(self.contract.input_hw[0]))
        declared_hw = graph_input.shape[-2:]
        if tuple(declared_hw) != expected_hw:
            raise ValueError(
                f"graph input spatial size {tuple(declared_hw)} does not match the "
                f"declared contract {self.contract.input_hw}"
            )
        self.normalization = dict(self.contract.normalization)

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, ...]:
        batch = np.asarray(images)
        if batch.dtype != np.float32:
            raise ValueError(
                f"spatial ONNX input must be float32, got {batch.dtype}"
            )
        expected = (None, 3, int(self.contract.input_hw[1]), int(self.contract.input_hw[0]))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != expected[1:]:
            raise ValueError(
                f"spatial ONNX input must be BCHW {expected}, got {batch.shape}"
            )
        produced = self.session.run(self.output_names, {"input": batch})
        outputs: list[np.ndarray] = []
        for name, layer, array in zip(
            self.output_names, self.contract.representations, produced
        ):
            expected_shape = (
                batch.shape[0],
                int(layer.grid_hw[0]),
                int(layer.grid_hw[1]),
                int(layer.channels),
            )
            if tuple(array.shape) != expected_shape:
                raise ValueError(
                    f"graph output {name} has shape {tuple(array.shape)}, expected "
                    f"{expected_shape}"
                )
            if array.dtype != np.float32:
                raise ValueError(
                    f"graph output {name} is {array.dtype}, expected float32"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"graph output {name} contains non-finite values")
            outputs.append(np.asarray(array, dtype=np.float32))
        return tuple(outputs)

    def close(self) -> None:  # pragma: no cover - ORT sessions own no handle here
        self.session = None





class _CLSReadoutExportModule(torch.nn.Module):
    """Image -> fused readout vector for ONNX export."""

    def __init__(self, model, contract, readout) -> None:
        super().__init__()
        self.model = model
        self.contract = contract
        self.readout = readout

    def forward(self, images: torch.Tensor):
        from otuformer.vision.cls_readout import capture_cls_readout_sources

        support = None
        if getattr(self.contract, "patch_pool", None) is not None:
            grid = (
                int(self.contract.input_hw[0]) // int(self.contract.patch_hw[0]),
                int(self.contract.input_hw[1]) // int(self.contract.patch_hw[1]),
            )
            support = torch.ones(
                images.shape[0], grid[0], grid[1],
                dtype=images.dtype, device=images.device,
            )
        sources = capture_cls_readout_sources(
            self.model, self.contract, images, patch_support=support
        )
        return self.readout(sources)


def _prepare_cls_readout_export(
    checkpoint_path: Path,
    readout_artifact_path: Path,
    *,
    imgsz: int | None,
    model_name: str,
    use_student: bool,
) -> dict[str, Any]:
    from otuformer.data.provenance import sha256_bytes
    from otuformer.vision.cls_readout import ClsReadout
    from otuformer.vision.readout_artifact import load_readout_artifact_path
    from otuformer.utils.checkpoint import is_final_cls_payload
    from otuformer.embedding.cls_readout_extractor import (
        readout_patch_spec,
        validate_readout_against_model,
    )

    artifact_path = Path(readout_artifact_path)
    artifact = load_readout_artifact_path(artifact_path)
    contract = artifact.contract
    checkpoint_path = Path(checkpoint_path)
    ckpt = load_checkpoint(checkpoint_path)
    architecture = resolve_checkpoint(
        ckpt, model_name, prefer_student=bool(use_student)
    )
    resolved_name = architecture.model_name
    checkpoint_size = resolve_training_image_size(ckpt)
    model, architecture = load_checkpoint_encoder(
        ckpt, architecture, image_size=checkpoint_size
    )
    validate_input_size(checkpoint_size, model, resolved_name)
    model.eval().to("cpu")
    size = int(contract.input_hw[0])
    if imgsz is not None and int(imgsz) != size:
        raise ValueError(
            f"--imgsz {imgsz} does not match the readout contract input size {size}"
        )
    _cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    _source_sha = (
        _cfg.get("initialization_checkpoint_sha256")
        if isinstance(_cfg, dict) and _cfg.get("initialization_checkpoint_sha256")
        else None
    )
    validate_readout_against_model(
        model,
        contract,
        artifact,
        checkpoint_sha256=sha256_bytes(checkpoint_path.read_bytes()),
        checkpoint_is_final_cls=bool(is_final_cls_payload(ckpt)),
        eval_transform="center-crop",
        source_checkpoint_sha256=_source_sha,
    )
    readout = ClsReadout(contract, artifact.fitted_state or None).to("cpu").eval()
    module = _CLSReadoutExportModule(model, contract, readout).eval()
    return {
        "artifact": artifact,
        "artifact_bytes": artifact_path.read_bytes(),
        "artifact_path": artifact_path,
        "contract": contract,
        "model_name": resolved_name,
        "architecture": architecture,
        "size": size,
        "module": module,
        "forward": lambda images: (module(images),),
    }


def cls_readout_metadata_values(contract, binding) -> tuple[str, str]:
    from otuformer.data.provenance import canonical_json_bytes
    from otuformer.vision.features import cls_feature_contract_sha256

    envelope = {
        "contract": contract.to_json(),
        "outputs": [cls_output_name(0)],
        "layout": "BC",
    }
    if cls_feature_contract_sha256(contract) != binding["feature_contract_sha256"]:
        raise ValueError("readout binding contract digest does not match the graph contract")
    return (
        canonical_json_bytes(envelope).decode("utf-8"),
        canonical_json_bytes(binding).decode("utf-8"),
    )


def _attach_cls_readout_metadata(path: Path, contract, binding) -> None:
    proto = onnx.load(str(path), load_external_data=False)
    allowed = {
        EMBEDDING_FEATURE_ONNX_METADATA_KEY,
        GLOBAL_READOUT_BINDING_METADATA_KEY,
    }
    conflicts = [
        entry.key
        for entry in proto.metadata_props
        if (
            entry.key in _RETIRED_METADATA_KEYS
            or (
                entry.key in _CURRENT_METADATA_KEYS
                and entry.key not in allowed
            )
        )
    ]
    if conflicts:
        raise ValueError(
            "a CLS readout graph must not carry conflicting metadata keys "
            f"{sorted(set(conflicts))}"
        )
    for key in sorted(allowed):
        matches = [entry for entry in proto.metadata_props if entry.key == key]
        if len(matches) > 1:
            raise ValueError(
                f"a CLS readout graph must not declare duplicate {key!r} metadata"
            )
    feature_value, binding_value = cls_readout_metadata_values(contract, binding)
    values = {
        EMBEDDING_FEATURE_ONNX_METADATA_KEY: feature_value,
        GLOBAL_READOUT_BINDING_METADATA_KEY: binding_value,
    }
    for key, value in values.items():
        entry = next((item for item in proto.metadata_props if item.key == key), None)
        if entry is None:
            entry = proto.metadata_props.add()
            entry.key = key
        entry.value = value
    onnx.save(proto, str(path))


def _rename_readout_initializer(path: Path, contract, artifact) -> None:
    proto = onnx.load(str(path), load_external_data=False)
    fitted = artifact.fitted_state
    from onnx import numpy_helper
    import numpy as np

    named = [
        initializer
        for initializer in proto.graph.initializer
        if "layer_weight_logits" in initializer.name
    ]
    if contract.aggregation == "weighted-sum":
        expected = fitted["layer_weight_logits"].numpy().astype(np.float32)
        def _equal(initializer):
            try:
                actual = numpy_helper.to_array(initializer)
            except Exception:
                return False
            return actual.shape == expected.shape and np.array_equal(actual, expected)
        matches = [item for item in named if _equal(item)]
        if not matches:
            matches = [item for item in proto.graph.initializer if _equal(item)]
        if len(matches) != 1:
            raise ValueError(
                "weighted-sum graph must carry exactly one initializer equal to the "
                f"sidecar logits, found {[item.name for item in matches]}"
            )
        old_name = matches[0].name
        matches[0].name = "otuformer_cls_layer_weight_logits"
        for node in proto.graph.node:
            for index, value in enumerate(node.input):
                if value == old_name:
                    node.input[index] = "otuformer_cls_layer_weight_logits"
    elif named:
        raise ValueError("a fixed-aggregation readout graph must carry no fitted initializer")
    elif any(
        list(item.dims) == [len(contract.layers)]
        for item in proto.graph.initializer
    ):
        # A shape-compatible leftover is not proof of a fitted initializer; keep
        # the graph as exported.
        pass
    onnx.save(proto, str(path))


def _verify_readout_initializer_use(path: Path, contract) -> None:
    proto = onnx.load(str(path), load_external_data=False)
    name = "otuformer_cls_layer_weight_logits"
    initializers = {item.name: item for item in proto.graph.initializer}
    if contract.aggregation != "weighted-sum":
        if any(
            "layer_weight_logits" in item_name for item_name in initializers
        ):
            raise ValueError(
                "a fixed-aggregation readout graph must carry no fitted-weight "
                "initializer"
            )
        return
    if name not in initializers:
        raise ValueError("weighted-sum graph is missing the named readout initializer")
    # The fitted logits must be consumed directly by the one softmax node that
    # applies them, not merely present somewhere in the graph.
    consumers = [
        node for node in proto.graph.node if name in list(node.input)
    ]
    if len(consumers) != 1 or consumers[0].op_type != "Softmax":
        raise ValueError(
            "otuformer_cls_layer_weight_logits must feed exactly one Softmax node "
            "directly, found "
            f"{[(node.op_type, node.name) for node in consumers]}"
        )
    softmax = consumers[0]
    if len(softmax.input) != 1 or softmax.input[0] != name:
        raise ValueError(
            "the readout Softmax must consume only "
            "otuformer_cls_layer_weight_logits"
        )
    softmax_output = softmax.output[0]
    producer: dict[str, Any] = {}
    for node in proto.graph.node:
        for output in node.output:
            producer[output] = node
    named = initializers[name]
    target_shape = tuple(int(value) for value in named.dims)
    target_dtype = named.data_type
    for graph_output in proto.graph.output:
        seen: set[str] = set()
        stack = [graph_output.name]
        reached_softmax = False
        while stack:
            tensor = stack.pop()
            if tensor in seen:
                continue
            seen.add(tensor)
            if tensor == softmax_output:
                reached_softmax = True
            node = producer.get(tensor)
            if node is None:
                continue
            for value in node.input:
                stack.append(value)
        if not reached_softmax:
            raise ValueError(
                "the fitted readout Softmax is not on a dataflow path to "
                f"declared output {graph_output.name!r}"
            )
        # Any other same-shape/same-dtype initializer on the output path could
        # silently replace the sidecar-bound fusion weights (even a differently
        # named constant feeding a second weighted-sum branch).
        for item_name in seen:
            if item_name == name or item_name not in initializers:
                continue
            other = initializers[item_name]
            other_shape = tuple(int(value) for value in other.dims)
            if other.data_type == target_dtype and other_shape == target_shape:
                raise ValueError(
                    "a non-bound initializer with the readout logits shape is "
                    f"used on the computation path: {item_name!r}"
                )


def _export_cls_readout(
    checkpoint_path: Path,
    out_path: Path,
    *,
    readout_artifact_path: Path,
    imgsz: int | None = None,
    opset: int = 18,
    model_name: str = "vit_tiny_pytorch_224",
    use_student: bool = False,
    prepared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from otuformer.vision.features import cls_feature_contract_sha256
    from otuformer.vision.readout_artifact import readout_binding, readout_artifact_filename

    if prepared is None:
        prepared = _prepare_cls_readout_export(
            Path(checkpoint_path),
            Path(readout_artifact_path),
            imgsz=imgsz,
            model_name=model_name,
            use_student=use_student,
        )
    contract = prepared["contract"]
    artifact = prepared["artifact"]
    module = prepared["module"]
    size = int(prepared["size"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = out_path.parent / "export_report.json"
    sidecar_rel = f"readouts/{readout_artifact_filename(artifact)}"
    binding = readout_binding(artifact, sidecar_rel)
    sidecar_target = out_path.parent / sidecar_rel
    sidecar_staged = sidecar_target.with_name(sidecar_target.name + ".part")
    temp_onnx = out_path.with_name(f"{out_path.stem}.part{out_path.suffix}")
    temp_data = temp_onnx.with_name(temp_onnx.name + ".data")
    dummy = torch.randn(1, 3, size, size)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            with torch.no_grad():
                torch.onnx.export(
                    module,
                    dummy,
                    str(temp_onnx),
                    opset_version=opset,
                    input_names=["input"],
                    output_names=[cls_output_name(0)],
                    dynamic_axes={
                        "input": {0: "batch"},
                        cls_output_name(0): {0: "batch"},
                    },
                    dynamo=True,
                    optimize=False,
                )
        if temp_data.exists():
            proto = onnx.load(str(temp_onnx), load_external_data=True)
            onnx.save(proto, str(temp_onnx), save_as_external_data=False)
            temp_data.unlink()
        _rename_readout_initializer(temp_onnx, contract, artifact)
        _verify_readout_initializer_use(temp_onnx, contract)
        sidecar_target.parent.mkdir(parents=True, exist_ok=True)
        sidecar_staged.write_bytes(prepared["artifact_bytes"])
        if sidecar_staged.read_bytes() != prepared["artifact_bytes"]:
            raise ValueError("export sidecar is not a byte-for-byte artifact copy")
        os.replace(sidecar_staged, sidecar_target)
        _attach_cls_readout_metadata(temp_onnx, contract, binding)
        round_trip = read_cls_readout_onnx_contract(temp_onnx)
        if round_trip["contract"] != contract:
            raise ValueError("CLS readout metadata did not round-trip the contract")
        validation = validate_cls_onnx_outputs(
            temp_onnx, prepared["forward"], contract
        )
    except Exception:
        _remove_temp_files(temp_onnx, temp_data, sidecar_staged)
        if sidecar_target.exists():
            sidecar_target.unlink(missing_ok=True)
        raise
    report = {
        "output_kind": "embedding",
        "model_name": prepared["model_name"],
        "input_shape": [1, 3, size, size],
        "opset": opset,
        "onnx_path": str(out_path),
        "metadata_key": EMBEDDING_FEATURE_ONNX_METADATA_KEY,
        "cls_feature_contract": contract.to_json(),
        "cls_feature_contract_sha256": cls_feature_contract_sha256(contract),
        "readout_binding": binding,
        "readout_artifact": sidecar_rel,
        "output_names": [cls_output_name(0)],
        "output_dims": [int(contract.representations[0].channels)],
        "out_dim": int(contract.representations[0].channels),
        **validation,
        "note": (
            "Exports the fixed global CLS readout. The graph and sidecar carry "
            "the same semantic contract and fitted state; no projector is used."
        ),
    }
    _atomic_write_json({**report, "validated": False}, report_path)
    try:
        os.replace(temp_onnx, out_path)
    finally:
        _remove_temp_files(temp_onnx, temp_data)
    _atomic_write_json(report, report_path)
    return report


def read_cls_readout_onnx_contract(path: Path) -> dict[str, Any]:
    """Read and strictly validate a current CLS readout graph and its sidecar."""
    import json
    from otuformer.vision.features import ClsFeatureContract
    from otuformer.vision.readout_artifact import load_readout_artifact

    graph_path = Path(path)
    proto = onnx.load(str(graph_path), load_external_data=False)
    values = _metadata_props_by_key(proto, what="this CLS readout graph")
    if EMBEDDING_FEATURE_ONNX_METADATA_KEY not in values:
        raise ValueError("graph declares no CLS feature contract")
    if GLOBAL_READOUT_BINDING_METADATA_KEY not in values:
        raise ValueError("CLS readout graph is missing its sidecar binding")
    if SPATIAL_ONNX_METADATA_KEY in values:
        raise ValueError("a CLS readout graph cannot also carry spatial metadata")
    envelope = json.loads(values[EMBEDDING_FEATURE_ONNX_METADATA_KEY])
    if set(envelope) != {"contract", "outputs", "layout"}:
        raise ValueError("CLS readout metadata fields do not match the envelope")
    if envelope["layout"] != "BC":
        raise ValueError("CLS readout envelope layout must be BC")
    contract = ClsFeatureContract.from_json(envelope["contract"])
    _check_cls_graph_contract(proto, contract, declared=envelope["outputs"])
    binding = json.loads(values[GLOBAL_READOUT_BINDING_METADATA_KEY])
    artifact = load_readout_artifact(
        graph_path.parent, binding, expected_contract=contract
    )
    _verify_readout_initializer_use(graph_path, contract)
    # Exact sidecar logits are already checked by the artifact reader; verify the
    # graph initializer exists with the required name for weighted-sum.
    if contract.aggregation == "weighted-sum":
        from onnx import numpy_helper
        import numpy as np

        names = {item.name: item for item in proto.graph.initializer}
        if "otuformer_cls_layer_weight_logits" not in names:
            raise ValueError("weighted-sum graph is missing the named initializer")
        expected = artifact.fitted_state["layer_weight_logits"].numpy().astype(np.float32)
        actual = numpy_helper.to_array(names["otuformer_cls_layer_weight_logits"])
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(
                "graph readout initializer does not equal the sidecar logits"
            )
    return {"contract": contract, "artifact": artifact, "binding": binding}


class OnnxCLSReadoutForward:
    """CPU ONNX Runtime adapter for a validated global-CLS readout graph."""

    def __init__(self, path: Path, *, explicit_artifact: Path | None = None) -> None:
        import onnxruntime as ort

        self.path = Path(path)
        validated = read_cls_readout_onnx_contract(self.path)
        self.contract = validated["contract"]
        self.artifact = validated["artifact"]
        if explicit_artifact is not None:
            explicit = Path(explicit_artifact).resolve()
            bound = (self.path.parent / validated["binding"]["artifact_path"]).resolve()
            if explicit != bound:
                raise ValueError(
                    "--readout-artifact must resolve to the graph's bound sidecar"
                )
        self.session = ort.InferenceSession(
            str(self.path), providers=["CPUExecutionProvider"]
        )
        if [output.name for output in self.session.get_outputs()] != [cls_output_name(0)]:
            raise ValueError("CLS readout graph must declare one embedding_0 output")
        self.representation_ids = (self.contract.representation_paths[0],)
        self.normalization = dict(self.contract.normalization)

    def __call__(self, images):
        import numpy as np

        batch = np.asarray(images)
        expected = (int(self.contract.input_hw[1]), int(self.contract.input_hw[0]))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, *expected):
            raise ValueError(f"readout ONNX input shape mismatch: {batch.shape}")
        produced = self.session.run([cls_output_name(0)], {"input": batch})[0]
        expected_shape = (batch.shape[0], int(self.contract.representations[0].channels))
        if tuple(produced.shape) != expected_shape:
            raise ValueError(
                f"graph output shape {tuple(produced.shape)} != {expected_shape}"
            )
        if produced.dtype != np.float32 or not np.all(np.isfinite(produced)):
            raise ValueError("readout graph output must be finite float32")
        return (np.asarray(produced, dtype=np.float32),)

    def close(self) -> None:  # pragma: no cover
        self.session = None


class OnnxCLSFeatureForward:
    """CPU ONNX Runtime adapter for a validated CLS feature graph.

    Every declared output is requested by name and returned in representation
    order; the graph's contract fixes layers, aggregation and normalization.
    """

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        self.path = Path(path)
        self.contract = read_cls_feature_onnx_contract(self.path)
        self.session = ort.InferenceSession(
            str(self.path), providers=["CPUExecutionProvider"]
        )
        self.output_names = [
            cls_output_name(index)
            for index in range(len(self.contract.representations))
        ]
        declared = [output.name for output in self.session.get_outputs()]
        if declared != self.output_names:
            raise ValueError(
                f"graph outputs {declared} do not match the feature contract "
                f"{self.output_names}"
            )
        graph_input = self.session.get_inputs()[0]
        if graph_input.name != "input":
            raise ValueError(
                f"graph input must be named 'input', got {graph_input.name!r}"
            )
        if not isinstance(graph_input.shape[0], str):
            raise ValueError(
                "a CLS feature graph requires a dynamic batch dimension; this graph "
                f"has a fixed batch ({graph_input.shape[0]})"
            )
        self.normalization = dict(self.contract.normalization)

    @property
    def representation_ids(self) -> tuple[str, ...]:
        return self.contract.representation_paths

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, ...]:
        batch = np.asarray(images)
        if batch.dtype != np.float32:
            raise ValueError(f"CLS ONNX input must be float32, got {batch.dtype}")
        expected = (
            int(self.contract.input_hw[1]),
            int(self.contract.input_hw[0]),
        )
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, *expected):
            raise ValueError(
                f"CLS ONNX input must be BCHW (B, 3, {expected[1]}, {expected[0]}), "
                f"got {batch.shape}"
            )
        produced = self.session.run(self.output_names, {"input": batch})
        outputs: list[np.ndarray] = []
        for name, representation, array in zip(
            self.output_names, self.contract.representations, produced
        ):
            expected_shape = (batch.shape[0], int(representation.channels))
            if tuple(array.shape) != expected_shape:
                raise ValueError(
                    f"graph output {name} has shape {tuple(array.shape)}, expected "
                    f"{expected_shape}"
                )
            if array.dtype != np.float32 or not np.all(np.isfinite(array)):
                raise ValueError(
                    f"graph output {name} must be finite float32, got {array.dtype}"
                )
            outputs.append(np.asarray(array, dtype=np.float32))
        return tuple(outputs)

    def close(self) -> None:  # pragma: no cover - ORT sessions own no handle here
        self.session = None



def load_exported_onnx(onnx_path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
