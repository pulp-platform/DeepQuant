# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import AttributeProto, TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from DeepQuant.QuantManipulation import IntegerReference
from DeepQuant.QuantManipulation.IntegerOps import (
    DOMAIN,
    ONNX_TRANSLATIONS,
    VERSION,
    RequantShift,
)

QUANT_CASES = {
    "halvesAwayFromZero": ([2.5, -2.5, 1.5, -0.5], 1.0, 0.0, 8, True, [3, -3, 2, -1]),
    "addsHalfInFloat32": ([0.49999997, -0.49999997], 1.0, 0.0, 8, True, [1, -1]),
    "int8Saturation": ([127.6, -200.0, 0.3], 1.0, 0.0, 8, True, [127, -128, 0]),
    "uint8": ([-3.2, 255.4, 3.5, 128.0], 1.0, 0.0, 8, False, [0, 255, 4, 128]),
    "scaleAndZeroPoint": ([0.25, -0.25, 1.0], 10.0, 3.0, 8, True, [6, 1, 13]),
}

DEQUANT_CASES = {
    "zeroPointZero": ([-128, 0, 127], 0.5, 0.0, [-64.0, 0.0, 63.5]),
    "integerZeroPoint": ([0, 3, 10], 0.25, 3.0, [-0.75, 0.0, 1.75]),
}

REQUANT_SHIFT_CASES = {
    "halvesRoundUp": ([5, -5, 3, -3], 1, 0, 2, True, 256, [3, -2, 2, -1]),
    "nearest": ([5, -5, 7, -7], 1, 0, 4, True, 256, [1, -1, 2, -2]),
    "int8Saturation": (
        [1000, -1000, 127, -128],
        1,
        0,
        1,
        True,
        256,
        [127, -128, 127, -128],
    ),
    "uint8Saturation": ([300, -5, 255, 128], 1, 0, 1, False, 256, [255, 0, 255, 128]),
    "perChannel": (
        [[[[10, 20]], [[10, 20]]]],
        [[[[3]], [[5]]]],
        [[[[-7]], [[11]]]],
        8,
        True,
        256,
        [[[[3, 7]], [[8, 14]]]],
    ),
    "largestShift": ([805306368, -536870912], 1, 0, 2**30, True, 256, [1, 0]),
}


def singleNodeModel(op, shape, elemType, attributes, constants=()) -> onnx.ModelProto:
    node = helper.make_node(
        op, ["x"] + [name for name, _ in constants], ["y"], domain=DOMAIN, **attributes
    )
    graph = helper.make_graph(
        [node],
        op,
        [helper.make_tensor_value_info("x", elemType, shape)],
        [helper.make_tensor_value_info("y", elemType, shape)],
        [numpy_helper.from_array(value, name) for name, value in constants],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 20),
            helper.make_opsetid(DOMAIN, VERSION),
        ],
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def requantShiftModel(shape, mul, add, div, signed, nLevels) -> onnx.ModelProto:
    attributes = {
        name: numpy_helper.from_array(np.array(value, dtype=np.int64), name)
        for name, value in (
            ("div", div),
            ("signed", int(signed)),
            ("n_levels_out", nLevels),
        )
    }
    constants = [
        ("mul", np.asarray(mul, dtype=np.int32)),
        ("add", np.asarray(add, dtype=np.int32)),
    ]
    return singleNodeModel(
        "RequantShift", shape, TensorProto.DOUBLE, attributes, constants
    )


def runReference(model: onnx.ModelProto, x: np.ndarray) -> np.ndarray:
    return ReferenceEvaluator(model, new_ops=IntegerReference.OPS).run(None, {"x": x})[
        0
    ]


@pytest.mark.SingleLayerTests
@pytest.mark.parametrize("case", QUANT_CASES)
def deepQuantTestQuant(case: str) -> None:
    x, scale, zeroPoint, bits, signed, expected = QUANT_CASES[case]
    x, expected = np.array(x, dtype=np.float32), np.array(expected, dtype=np.float32)
    attributes = {
        "scale": scale,
        "zero_point": zeroPoint,
        "bit_width": bits,
        "signed": int(signed),
    }
    model = singleNodeModel("Quant", x.shape, TensorProto.FLOAT, attributes)
    torchOut = torch.ops.deepquant.quant(
        torch.from_numpy(x), scale, zeroPoint, bits, signed
    )
    np.testing.assert_array_equal(torchOut.numpy(), expected)
    np.testing.assert_array_equal(runReference(model, x), expected)


@pytest.mark.SingleLayerTests
@pytest.mark.parametrize("case", DEQUANT_CASES)
def deepQuantTestDequant(case: str) -> None:
    x, scale, zeroPoint, expected = DEQUANT_CASES[case]
    x, expected = np.array(x, dtype=np.float32), np.array(expected, dtype=np.float32)
    attributes = {"scale": scale, "zero_point": zeroPoint, "bit_width": 8, "signed": 1}
    model = singleNodeModel("Dequant", x.shape, TensorProto.FLOAT, attributes)
    torchOut = torch.ops.deepquant.dequant(
        torch.from_numpy(x), scale, zeroPoint, 8, True
    )
    np.testing.assert_array_equal(torchOut.numpy(), expected)
    np.testing.assert_array_equal(runReference(model, x), expected)


@pytest.mark.SingleLayerTests
@pytest.mark.parametrize("case", REQUANT_SHIFT_CASES)
def deepQuantTestRequantShift(case: str) -> None:
    x, mul, add, div, signed, nLevels, expected = REQUANT_SHIFT_CASES[case]
    x, expected = np.array(x, dtype=np.float64), np.array(expected, dtype=np.float64)
    torchOut = RequantShift(mul, add, div, signed, nLevels)(torch.from_numpy(x))
    model = requantShiftModel(x.shape, mul, add, div, signed, nLevels)
    np.testing.assert_array_equal(torchOut.numpy(), expected)
    np.testing.assert_array_equal(runReference(model, x), expected)


@pytest.mark.SingleLayerTests
def deepQuantTestRequantShiftOverflow() -> None:
    x = np.array([2**30], dtype=np.float64)
    with pytest.raises(OverflowError):
        RequantShift(2, 0, 2, True, 256)(torch.from_numpy(x))
    with pytest.raises(OverflowError):
        runReference(requantShiftModel(x.shape, 2, 0, 2, True, 256), x)


class IntegerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weight = torch.randint(
            -128, 128, (3, 4, 3, 3), generator=torch.Generator().manual_seed(0)
        )
        self.register_buffer("weight", weight.double())
        self.requant = RequantShift(
            [[[3]], [[5]], [[7]]], [[[-100]], [[0]], [[100]]], 2**14, True, 256
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        codes = torch.ops.deepquant.quant(x, 20.0, 0.0, 8, True)
        requantised = self.requant(F.conv2d(codes, self.weight, padding=1))
        return torch.ops.deepquant.dequant(requantised, 0.05, 0.0, 8, True)


@pytest.mark.SingleLayerTests
def deepQuantTestIntegerExport() -> None:
    model = IntegerBlock().eval()
    x = torch.randn((1, 4, 6, 6), generator=torch.Generator().manual_seed(1)).double()
    with contextlib.redirect_stdout(io.StringIO()):
        program = torch.onnx.export(
            model, (x,), dynamo=True, custom_translation_table=ONNX_TRANSLATIONS
        )
    proto = program.model_proto
    onnx.checker.check_model(proto, full_check=True)

    nodes = {node.op_type: node for node in proto.graph.node if node.domain == DOMAIN}
    assert sorted(nodes) == ["Dequant", "Quant", "RequantShift"]
    kinds = {
        op: {a.name: AttributeProto.AttributeType.Name(a.type) for a in node.attribute}
        for op, node in nodes.items()
    }
    grid = {"zero_point": "FLOAT", "bit_width": "INT", "signed": "INT"}
    assert kinds["Quant"] == kinds["Dequant"] == {"scale": "FLOAT", **grid}
    assert kinds["RequantShift"] == dict.fromkeys(
        ("div", "signed", "n_levels_out"), "TENSOR"
    )
    attributes = {
        a.name: (numpy_helper.to_array(a.t).dtype, numpy_helper.to_array(a.t).item())
        for a in nodes["RequantShift"].attribute
    }
    assert attributes == {
        "div": (np.int64, 2**14),
        "signed": (np.int64, 1),
        "n_levels_out": (np.int64, 256),
    }
    initializers = {init.name: init.data_type for init in proto.graph.initializer}
    assert [initializers[name] for name in nodes["RequantShift"].input[1:]] == [
        TensorProto.INT32
    ] * 2

    reference = ReferenceEvaluator(proto, new_ops=IntegerReference.OPS)
    out = reference.run(None, {proto.graph.input[0].name: x.numpy()})[0]
    np.testing.assert_array_equal(out, model(x).numpy())
