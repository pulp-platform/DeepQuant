# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

import collections
import contextlib
import io
from pathlib import Path

import brevitas.nn as qnn
import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from brevitas.graph.calibrate import calibration_mode
from brevitas.quant.scaled_int import (
    Int8ActPerTensorFloat,
    Int8WeightPerChannelFloat,
    Int32Bias,
)
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator

from DeepQuant.ExportBrevitas import exportBrevitas
from DeepQuant.QuantManipulation import IntegerReference
from DeepQuant.QuantManipulation.IntegerLowering import integerGraph, lowerToInteger
from DeepQuant.QuantManipulation.IntegerOps import DOMAIN


class UpstreamQuantCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputQuant = qnn.QuantIdentity(return_quant_tensor=True)
        self.conv = qnn.QuantConv2d(
            1, 8, 3, padding=1, bias=True, return_quant_tensor=True
        )
        self.relu = qnn.QuantReLU(return_quant_tensor=True)
        self.pool = nn.MaxPool2d(2)
        self.poolQuant = qnn.QuantIdentity(return_quant_tensor=True)
        self.linearQuant = qnn.QuantIdentity(return_quant_tensor=True)
        self.classifier = qnn.QuantLinear(8 * 4 * 4, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.poolQuant(self.pool(self.relu(self.conv(self.inputQuant(x)))))
        x = self.linearQuant(x.view(x.size(0), -1))
        return self.classifier(x)


class PerChannelCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputQuant = qnn.QuantIdentity(return_quant_tensor=True)
        self.conv = qnn.QuantConv2d(
            1,
            8,
            3,
            padding=1,
            bias=True,
            weight_quant=Int8WeightPerChannelFloat,
            bias_quant=Int32Bias,
            return_quant_tensor=True,
        )
        self.relu = qnn.QuantReLU(return_quant_tensor=True)
        self.classifier = qnn.QuantLinear(
            8 * 8 * 8,
            10,
            bias=True,
            weight_quant=Int8WeightPerChannelFloat,
            input_quant=Int8ActPerTensorFloat,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(self.inputQuant(x)))
        return self.classifier(x.view(x.size(0), -1))


class RepeatedQuantCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputQuant = qnn.QuantIdentity(return_quant_tensor=True)
        self.conv = qnn.QuantConv2d(
            1,
            8,
            3,
            padding=1,
            bias=True,
            bias_quant=Int32Bias,
            output_quant=Int8ActPerTensorFloat,
            return_quant_tensor=True,
        )
        self.requant = qnn.QuantIdentity(
            act_quant=Int8ActPerTensorFloat, return_quant_tensor=True
        )
        self.classifier = qnn.QuantLinear(
            8 * 8 * 8, 10, bias=True, bias_quant=Int32Bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.requant(self.conv(self.inputQuant(x)))
        return self.classifier(x.view(x.size(0), -1))


def exportInteger(
    model: nn.Module,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    calibrate: bool = True,
) -> onnx.ModelProto:
    torch.manual_seed(0)
    model.eval()
    if calibrate:
        with torch.no_grad(), calibration_mode(model):
            for _ in range(4):
                model(torch.randn(4, 1, 8, 8))
    x = torch.randn(1, 1, 8, 8)
    with torch.no_grad():
        fakeQuantised = getattr(model(x), "value", model(x)).numpy()
    monkeypatch.chdir(folder)
    with contextlib.redirect_stdout(io.StringIO()):
        fxModel = exportBrevitas(model, x)
    proto = onnx.load(folder / "5_model_integer.onnx")
    onnx.checker.check_model(proto, full_check=True)
    integerModel = lowerToInteger(integerGraph(fxModel, x))
    with torch.no_grad():
        expected = integerModel(x).numpy()
    reference = ReferenceEvaluator(proto, new_ops=IntegerReference.OPS)
    np.testing.assert_array_equal(
        reference.run(None, {"input": x.numpy()})[0], expected
    )
    np.testing.assert_allclose(
        expected, fakeQuantised, rtol=0, atol=0.02 * np.abs(fakeQuantised).max()
    )
    return proto


def requantisationsAreFused(proto: onnx.ModelProto) -> bool:
    producers = {out: node for node in proto.graph.node for out in node.output}
    return not any(
        node.op_type == "Quant"
        and node.input[0] in producers
        and producers[node.input[0]].op_type == "Dequant"
        for node in proto.graph.node
    )


def identityRequantShifts(proto: onnx.ModelProto) -> int:
    initializers = {i.name: numpy_helper.to_array(i) for i in proto.graph.initializer}
    count = 0
    for node in proto.graph.node:
        if node.op_type == "RequantShift":
            div = next(a.t for a in node.attribute if a.name == "div")
            count += bool(
                np.all(initializers[node.input[1]] == numpy_helper.to_array(div))
            )
    return count


@pytest.mark.SingleLayerTests
def deepQuantTestIntegerLowering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proto = exportInteger(UpstreamQuantCNN(), tmp_path, monkeypatch)
    ops = collections.Counter(
        (node.domain == DOMAIN, node.op_type) for node in proto.graph.node
    )
    assert ops[(True, "Quant")] == 1 and ops[(True, "Dequant")] == 1
    assert ops[(True, "RequantShift")] >= 2 and ops[(False, "MatMul")] == 1
    assert requantisationsAreFused(proto)


@pytest.mark.SingleLayerTests
def deepQuantTestPerChannelRequant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proto = exportInteger(PerChannelCNN(), tmp_path, monkeypatch)
    initializers = {i.name: numpy_helper.to_array(i) for i in proto.graph.initializer}
    conv = next(node for node in proto.graph.node if node.op_type == "Conv")
    requant = next(node for node in proto.graph.node if node.op_type == "RequantShift")
    assert len(conv.input) == 2 and requant.input[0] == conv.output[0]
    assert len(np.unique(initializers[requant.input[1]])) > 1
    assert requantisationsAreFused(proto)


@pytest.mark.SingleLayerTests
def deepQuantTestIdentityRequantRemoved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proto = exportInteger(RepeatedQuantCNN(), tmp_path, monkeypatch, calibrate=False)
    assert identityRequantShifts(proto) == 0
    assert requantisationsAreFused(proto)
