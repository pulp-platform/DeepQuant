# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0


from pathlib import Path

import onnx
import pytest

import torch
import torch.nn as nn
from torch.onnx._constants import ONNX_MAX_OPSET

import brevitas.nn as qnn
from brevitas.quant.scaled_int import (
    Int8ActPerTensorFloat,
    Int32Bias,
    Int8WeightPerTensorFloat,
)

from DeepQuant.ExportBrevitas import exportBrevitas


class QuantBlockNet(nn.Module):

    quantParams = {
        "bias": True,
        "bias_quant": Int32Bias,
        "input_quant": Int8ActPerTensorFloat,
        "weight_quant": Int8WeightPerTensorFloat,
        "output_quant": Int8ActPerTensorFloat,
        "return_quant_tensor": True,
    }

    def __init__(self, dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.inputQuant = qnn.QuantIdentity(return_quant_tensor=True)
        self.linear1 = qnn.QuantLinear(dim, hidden, **QuantBlockNet.quantParams)
        self.norm = nn.LayerNorm(hidden)
        self.act = nn.GELU()
        self.linear2 = qnn.QuantLinear(hidden, dim, **QuantBlockNet.quantParams)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inputQuant(x)
        x = self.linear1(x)
        x = self.act(self.norm(x))
        return self.linear2(x)


def exportOps(opsetVersion: int, folder: Path, monkeypatch: pytest.MonkeyPatch) -> set:
    torch.manual_seed(42)
    monkeypatch.chdir(folder)
    model = QuantBlockNet().eval()
    exportBrevitas(model, torch.randn(1, 4, 16), debug=True, opsetVersion=opsetVersion)
    onnxModel = onnx.load(folder / "4_model_dequant_moved.onnx")
    assert [o.version for o in onnxModel.opset_import if o.domain == ""] == [
        opsetVersion
    ]
    return {node.op_type for node in onnxModel.graph.node}


@pytest.mark.SingleLayerTests
def deepQuantTestOpset17(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ops = exportOps(17, tmp_path, monkeypatch)
    assert "LayerNormalization" in ops
    assert "Gelu" not in ops and "Erf" in ops


@pytest.mark.SingleLayerTests
@pytest.mark.skipif(
    ONNX_MAX_OPSET < 20,
    reason=f"torch {torch.__version__} exports ONNX opsets up to {ONNX_MAX_OPSET}",
)
def deepQuantTestOpset20(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ops = exportOps(20, tmp_path, monkeypatch)
    assert {"LayerNormalization", "Gelu"} <= ops


@pytest.mark.SingleLayerTests
def deepQuantTestUnsupportedOpset() -> None:
    with pytest.raises(ValueError, match=f"opset {ONNX_MAX_OPSET + 1}"):
        exportBrevitas(
            QuantBlockNet().eval(),
            torch.randn(1, 4, 16),
            opsetVersion=ONNX_MAX_OPSET + 1,
        )
