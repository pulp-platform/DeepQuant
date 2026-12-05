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
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from DeepQuant.QuantManipulation import IntegerReference
from DeepQuant.QuantManipulation.IntegerOps import (
    DOMAIN,
    ONNX_TRANSLATIONS,
    VERSION,
    RequantShift,
)

CASES = {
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


def requantShiftModel(shape, mul, add, div, signed, nLevels) -> onnx.ModelProto:
    attributes = {
        name: numpy_helper.from_array(np.array(value, dtype=np.int64), name)
        for name, value in (
            ("div", div),
            ("signed", int(signed)),
            ("n_levels_out", nLevels),
        )
    }
    node = helper.make_node(
        "RequantShift", ["x", "mul", "add"], ["y"], domain=DOMAIN, **attributes
    )
    graph = helper.make_graph(
        [node],
        "requantShift",
        [helper.make_tensor_value_info("x", TensorProto.DOUBLE, shape)],
        [helper.make_tensor_value_info("y", TensorProto.DOUBLE, shape)],
        [
            numpy_helper.from_array(np.asarray(mul, dtype=np.int32), "mul"),
            numpy_helper.from_array(np.asarray(add, dtype=np.int32), "add"),
        ],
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


@pytest.mark.SingleLayerTests
@pytest.mark.parametrize("case", CASES)
def deepQuantTestRequantShift(case: str) -> None:
    x, mul, add, div, signed, nLevels, expected = CASES[case]
    x, expected = np.array(x, dtype=np.float64), np.array(expected, dtype=np.float64)
    torchOut = RequantShift(mul, add, div, signed, nLevels)(torch.from_numpy(x))
    model = requantShiftModel(x.shape, mul, add, div, signed, nLevels)
    reference = ReferenceEvaluator(model, new_ops=IntegerReference.OPS)
    np.testing.assert_array_equal(torchOut.numpy(), expected)
    np.testing.assert_array_equal(reference.run(None, {"x": x})[0], expected)


@pytest.mark.SingleLayerTests
def deepQuantTestRequantShiftOverflow() -> None:
    x = np.array([2**30], dtype=np.float64)
    with pytest.raises(OverflowError):
        RequantShift(2, 0, 2, True, 256)(torch.from_numpy(x))
    reference = ReferenceEvaluator(
        requantShiftModel(x.shape, 2, 0, 2, True, 256), new_ops=IntegerReference.OPS
    )
    with pytest.raises(OverflowError):
        reference.run(None, {"x": x})


class ConvRequant(nn.Module):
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
        return self.requant(F.conv2d(x, self.weight, padding=1))


@pytest.mark.SingleLayerTests
def deepQuantTestRequantShiftExport() -> None:
    model = ConvRequant().eval()
    x = torch.randint(
        -128, 128, (1, 4, 6, 6), generator=torch.Generator().manual_seed(1)
    )
    x = x.double()
    with contextlib.redirect_stdout(io.StringIO()):
        program = torch.onnx.export(
            model, (x,), dynamo=True, custom_translation_table=ONNX_TRANSLATIONS
        )
    proto = program.model_proto
    onnx.checker.check_model(proto, full_check=True)

    nodes = [node for node in proto.graph.node if node.domain == DOMAIN]
    assert [node.op_type for node in nodes] == ["RequantShift"]
    attributes = {
        a.name: (numpy_helper.to_array(a.t).dtype, numpy_helper.to_array(a.t).item())
        for a in nodes[0].attribute
        if a.type == onnx.AttributeProto.TENSOR
    }
    assert attributes == {
        "div": (np.int64, 2**14),
        "signed": (np.int64, 1),
        "n_levels_out": (np.int64, 256),
    }
    initializers = {init.name: init.data_type for init in proto.graph.initializer}
    assert [initializers[name] for name in nodes[0].input[1:]] == [
        TensorProto.INT32
    ] * 2

    reference = ReferenceEvaluator(proto, new_ops=IntegerReference.OPS)
    out = reference.run(None, {proto.graph.input[0].name: x.numpy()})[0]
    np.testing.assert_array_equal(out, model(x).numpy())
