"""Shared embedding test helpers."""

from __future__ import annotations

from pathlib import Path


def _function_default_onnx(tmp_path, data_dir, location="default.data"):
    """A model whose local function carries an external tensor as a default attribute."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(np.array([6.0, 9.0], dtype=np.float32), "w")
    payload = weight.raw_data
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "default.data").write_bytes(payload)
    weight.ClearField("raw_data")
    weight.data_location = TensorProto.EXTERNAL
    for key, value in (("location", location), ("length", str(len(payload)))):
        entry = weight.external_data.add()
        entry.key = key
        entry.value = value

    default = onnx.AttributeProto()
    default.name = "w"
    default.type = onnx.AttributeProto.TENSOR
    default.t.CopyFrom(weight)

    constant = helper.make_node("Constant", [], ["weights"])
    reference = onnx.AttributeProto()
    reference.name = "value"
    reference.type = onnx.AttributeProto.TENSOR
    reference.ref_attr_name = "w"
    constant.attribute.extend([reference])

    function = helper.make_function(
        "custom",
        "Scale",
        ["input"],
        ["output"],
        [constant, helper.make_node("Mul", ["input", "weights"], ["output"])],
        [helper.make_opsetid("", 17)],
    )
    function.attribute_proto.extend([default])
    function.attribute.extend(["w"])

    graph = helper.make_graph(
        [helper.make_node("Scale", ["input"], ["output"], domain="custom")],
        "function-default",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom", 1)],
    )
    model.ir_version = 9
    model.functions.extend([function])
    # The graph sits beside its payload: an external location is graph-relative.
    path = data_dir / "fn.onnx"
    onnx.save_model(model, str(path))
    return path, data_dir / "default.data"
