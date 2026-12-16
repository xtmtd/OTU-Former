"""v2 global CLS readout ONNX export/read tests (Task 7)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import onnx
from onnx import numpy_helper
import pandas as pd

from tests.support.downstream import write_downstream_fixture

OTUF = str(Path(sys.executable).with_name("otuformer"))


def _run(*args: str):
    return subprocess.run([OTUF, *args], capture_output=True, text=True, check=False)


def _artifact(tmp_path: Path, aggregation="weighted-sum", patch=True):
    paths = write_downstream_fixture(tmp_path)
    run = tmp_path / "run"
    extra = ["--feature-layer-preset", "last4", "--feature-aggregation", aggregation]
    if patch:
        extra.append("--feature-patch-pool")
    result = _run(
        "downstream", "classify", "train",
        "--checkpoint", str(paths["checkpoint"]),
        "--input-images-dir", str(paths["images"]),
        "--train-data", str(paths["train"]),
        "--val-data", str(paths["val"]),
        "--out-dir", str(run),
        "--device", "cpu", "--num-workers", "0",
        "--max-epochs", "1", "--batch-size", "4",
        *extra,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    artifact = next((run / "readouts").glob("readout_*e0001_*.pth"))
    return paths, artifact


def test_weighted_patch_export_metadata_sidecar_parity_and_moved_root(tmp_path):
    paths, artifact = _artifact(tmp_path)
    out = tmp_path / "export"
    result = _run(
        "export",
        "--checkpoint", str(paths["checkpoint"]),
        "--readout-artifact", str(artifact),
        "--out-dir", str(out),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr[-2500:]
    proto = onnx.load(str(out / "encoder.onnx"), load_external_data=False)
    keys = {entry.key: entry.value for entry in proto.metadata_props}
    assert set(keys) >= {
        "otuformer.embedding.features.v2",
        "otuformer.global-readout.binding.v1",
    }
    envelope = json.loads(keys["otuformer.embedding.features.v2"])
    assert envelope["schema_version"] == 2
    assert envelope["layout"] == "BC"
    assert envelope["contract"]["aggregation"] == "weighted-sum"
    binding = json.loads(keys["otuformer.global-readout.binding.v1"])
    sidecar = out / binding["artifact_path"]
    assert sidecar.read_bytes() == artifact.read_bytes()
    assert binding["artifact_digest"] == binding["artifact_digest"]
    initializer = next(
        item for item in proto.graph.initializer
        if item.name == "otuformer_cls_layer_weight_logits"
    )
    expected = __import__("torch").load(
        artifact, map_location="cpu", weights_only=True
    )["fitted_state"]["layer_weight_logits"].numpy()
    assert (numpy_helper.to_array(initializer) == expected).all()
    report = json.loads((out / "export_report.json").read_text())
    assert report["validated"] is True
    assert report["metadata_key"] == "otuformer.embedding.features.v2"
    assert set(report["batch_validation"]) == {"batch_1", "batch_2"}

    # Complete export directory moves and stays usable.
    moved = tmp_path / "moved"
    shutil.move(str(out), str(moved))
    extracted = tmp_path / "fused"
    ext = _run(
        "extract",
        "--onnx-path", str(moved / "encoder.onnx"),
        "--input-images-dir", str(paths["images"]),
        "--extract-size", "32",
        "--out-dir", str(extracted),
        "--device", "cpu", "--num-workers", "0",
    )
    assert ext.returncode == 0, ext.stderr[-2000:]
    frame = pd.read_csv(extracted / "fused_readout.csv")
    assert frame.shape[1] == 385
    assert len(frame) == 15


def test_export_moving_only_graph_fails_and_explicit_wrong_artifact_rejected(tmp_path):
    paths, artifact = _artifact(tmp_path)
    out = tmp_path / "export"
    result = _run(
        "export",
        "--checkpoint", str(paths["checkpoint"]),
        "--readout-artifact", str(artifact),
        "--out-dir", str(out),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    lonely = tmp_path / "lonely"
    lonely.mkdir()
    shutil.copyfile(out / "encoder.onnx", lonely / "encoder.onnx")
    ext = _run(
        "extract",
        "--onnx-path", str(lonely / "encoder.onnx"),
        "--input-images-dir", str(paths["images"]),
        "--extract-size", "32",
        "--out-dir", str(tmp_path / "ext_bad"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert ext.returncode != 0
    assert not (tmp_path / "ext_bad" / "fused_readout.csv").exists()
    # Explicit path pointing at the old run artifact is not the export sidecar.
    ext2 = _run(
        "extract",
        "--onnx-path", str(out / "encoder.onnx"),
        "--input-images-dir", str(paths["images"]),
        "--readout-artifact", str(artifact),
        "--extract-size", "32",
        "--out-dir", str(tmp_path / "ext_bad2"),
        "--device", "cpu", "--num-workers", "0",
    )
    assert ext2.returncode != 0


def test_fixed_aggregation_export_has_no_fitted_initializer(tmp_path):
    paths, artifact = _artifact(tmp_path, aggregation="mean", patch=False)
    out = tmp_path / "export_mean"
    result = _run(
        "export",
        "--checkpoint", str(paths["checkpoint"]),
        "--readout-artifact", str(artifact),
        "--out-dir", str(out),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    proto = onnx.load(str(out / "encoder.onnx"), load_external_data=False)
    names = {item.name for item in proto.graph.initializer}
    assert "otuformer_cls_layer_weight_logits" not in names
    sidecar = out / json.loads(
        {e.key: e.value for e in proto.metadata_props}[
            "otuformer.global-readout.binding.v1"
        ]
    )["artifact_path"]
    assert sidecar.read_bytes() == artifact.read_bytes()


def test_altered_or_bypassed_weighted_initializer_rejected_by_reader(tmp_path):
    paths, artifact = _artifact(tmp_path)
    out = tmp_path / "export"
    result = _run(
        "export",
        "--checkpoint", str(paths["checkpoint"]),
        "--readout-artifact", str(artifact),
        "--out-dir", str(out),
        "--overwrite",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    from otuformer.vision.export import read_cls_readout_onnx_contract
    import numpy as np

    # Keep the named initializer on a dataflow path to the output (so the old
    # reachability-only check would pass) while the actual softmax consumes a
    # differently valued bypass initializer.
    tampered = tmp_path / "tampered.onnx"
    proto = onnx.load(str(out / "encoder.onnx"), load_external_data=False)
    original = next(
        item for item in proto.graph.initializer
        if item.name == "otuformer_cls_layer_weight_logits"
    )
    clone = onnx.TensorProto()
    clone.CopyFrom(original)
    clone.name = "bypass_constant"
    arr = numpy_helper.to_array(original).copy()
    arr[0] += 1.0
    clone.CopyFrom(numpy_helper.from_array(arr, name="bypass_constant"))
    proto.graph.initializer.append(clone)
    replaced = False
    for node in proto.graph.node:
        if node.op_type == "Softmax" and "otuformer_cls_layer_weight_logits" in node.input:
            node.input[:] = ["bypass_constant"]
            replaced = True
    assert replaced
    # Add a zero-valued dataflow dependency on the correct named initializer so
    # old reachability-only verification would still see it on the output path.
    final_output = proto.graph.output[0].name
    final_node = next(
        node for node in proto.graph.node if final_output in node.output
    )
    old_output_index = list(final_node.output).index(final_output)
    old_output = "pre_tamper_output"
    final_node.output[old_output_index] = old_output
    proto.graph.initializer.append(
        numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name="zero_scalar")
    )
    proto.graph.node.extend([
        onnx.helper.make_node(
            "ReduceSum", ["otuformer_cls_layer_weight_logits"], ["named_sum"]
        ),
        onnx.helper.make_node("Mul", ["named_sum", "zero_scalar"], ["zero_corr"]),
        onnx.helper.make_node("Add", [old_output, "zero_corr"], [final_output]),
    ])
    onnx.save(proto, str(tampered))
    # Copy the sidecar to the tampered graph root.
    shutil.copytree(out / "readouts", tmp_path / "readouts")
    binding = json.loads(
        {e.key: e.value for e in proto.metadata_props}[
            "otuformer.global-readout.binding.v1"
        ]
    )
    import torch

    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    changed = tmp_path / "changed.onnx"
    proto2 = onnx.load(str(out / "encoder.onnx"), load_external_data=False)
    init = next(
        item for item in proto2.graph.initializer
        if item.name == "otuformer_cls_layer_weight_logits"
    )
    arr = numpy_helper.to_array(init).copy()
    arr[0] += 1.0
    init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
    onnx.save(proto2, str(changed))
    for path in (tampered, changed):
        shutil.copytree(
            out / "readouts", path.parent / "readouts", dirs_exist_ok=True
        )
        try:
            read_cls_readout_onnx_contract(path)
        except ValueError:
            continue
        raise AssertionError(f"tampered graph was accepted: {path.name}")
