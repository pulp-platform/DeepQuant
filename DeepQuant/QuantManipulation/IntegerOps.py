# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""
Integer operators of DeepQuant's integer export.

The operators are exported in the ONNX domain ``DOMAIN`` at version ``VERSION``. Each
one is a torch custom op, so the integer graph runs in torch, and an ONNX schema, which
documents its semantics and lets ``onnx.checker`` validate exported files. Their
arithmetic is that of Deeploy's kernels. ``IntegerReference`` runs exported files with
NumPy.
"""

from typing import Tuple

import numpy as np
import onnx
import onnxscript
import torch
import torch.nn as nn
from onnx.defs import OpSchema
from onnxscript import ir

DOMAIN = "deeploy"
VERSION = 1

QUANT_DOC = """\
data_out = clip(round(data_in * scale + zero_point), lo, hi) in float32, where scale is
the reciprocal of the quantiser's step, round rounds halves away from zero (it adds 0.5
or -0.5 in float32 and truncates), and lo, hi are the limits of a bit_width-bit signed
or unsigned integer.
"""

DEQUANT_DOC = """\
data_out = (data_in - zero_point) * scale in float32, where scale is the quantiser's
step; with an integer zero_point the subtraction is exact.
"""

REQUANT_SHIFT_DOC = """\
data_out = clip(floor((data_in * mul + add + div // 2) / div), lo, hi), where
lo, hi = -n_levels_out // 2, n_levels_out // 2 - 1 if signed, else 0, n_levels_out - 1.
data_in holds integers. mul and add are int32 and broadcast to data_in: one value, or
one per channel of the layer before (axis 1 after a Conv, the last axis after a MatMul
or Gemm). add excludes the rounding term div // 2. div is a power of two. The product
data_in * mul and both partial sums stay inside int32, so int32 arithmetic computes
data_out exactly.
"""


def outputRange(signed: bool, nLevels: int) -> Tuple[int, int]:
    """Return the smallest and the largest output code."""
    return (-(nLevels // 2), nLevels // 2 - 1) if signed else (0, nLevels - 1)


def _float32(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float32)


def _floating(x: torch.Tensor) -> torch.dtype:
    return x.dtype if x.is_floating_point() else torch.float32


@torch.library.custom_op("deepquant::quant", mutates_args=())
def quant(
    x: torch.Tensor, scale: float, zeroPoint: float, bitWidth: int, signed: bool
) -> torch.Tensor:
    """Quantise as Deeploy's Quant kernel does, see ``QUANT_DOC``."""
    shifted = x.float() * _float32(scale) + _float32(zeroPoint)
    rounded = torch.trunc(shifted + torch.where(shifted >= 0, 0.5, -0.5))
    lo, hi = outputRange(signed, 2**bitWidth)
    return rounded.clamp(lo, hi).to(_floating(x))


@quant.register_fake
def _(x, scale, zeroPoint, bitWidth, signed):
    return torch.empty_like(x, dtype=_floating(x))


@torch.library.custom_op("deepquant::dequant", mutates_args=())
def dequant(
    x: torch.Tensor, scale: float, zeroPoint: float, bitWidth: int, signed: bool
) -> torch.Tensor:
    """Dequantise as Deeploy's Dequant kernel does, see ``DEQUANT_DOC``."""
    if float(zeroPoint).is_integer():
        shifted = (x.double() - zeroPoint).float()
    else:
        shifted = x.float() - _float32(zeroPoint)
    return (shifted * _float32(scale)).to(_floating(x))


@dequant.register_fake
def _(x, scale, zeroPoint, bitWidth, signed):
    return torch.empty_like(x, dtype=_floating(x))


@torch.library.custom_op("deepquant::requant_shift", mutates_args=())
def requantShift(
    x: torch.Tensor,
    mul: torch.Tensor,
    add: torch.Tensor,
    div: int,
    signed: bool,
    nLevels: int,
) -> torch.Tensor:
    """Compute RequantShift in float64, which holds int32 values exactly."""
    product = x.double() * mul.double()
    partials = (product, product + add.double(), product + add.double() + div // 2)
    if max(float(p.abs().max()) for p in partials) >= 2**31:
        raise OverflowError("RequantShift leaves the int32 range Deeploy computes in")
    lo, hi = outputRange(signed, nLevels)
    return torch.floor(partials[-1] / div).clamp(lo, hi).to(x.dtype)


@requantShift.register_fake
def _(x, mul, add, div, signed, nLevels):
    return torch.empty_like(x)


def _registerSchema(name, doc, inputs, typeConstraints, attributes) -> None:
    if onnx.defs.has(name, DOMAIN):
        return
    onnx.defs.register_schema(
        OpSchema(
            name,
            DOMAIN,
            VERSION,
            doc=doc,
            inputs=[OpSchema.FormalParameter(n, t) for n, t in inputs],
            outputs=[OpSchema.FormalParameter("data_out", "T")],
            type_constraints=typeConstraints,
            attributes=[OpSchema.Attribute(n, kind, d) for n, kind, d in attributes],
        )
    )


_VALUES = (
    "T",
    ["tensor(float)", "tensor(double)"],
    "Values, integers where quantised.",
)
_FLOAT, _INT, _TENSOR = (
    OpSchema.AttrType.FLOAT,
    OpSchema.AttrType.INT,
    OpSchema.AttrType.TENSOR,
)
_GRID = [
    ("zero_point", _FLOAT, "Zero point."),
    ("bit_width", _INT, "Bits of the integer codes."),
    ("signed", _INT, "1 for signed codes, 0 for unsigned ones."),
]

# Deeploy reads RequantShift's attributes as tensors and the others as numbers.
_registerSchema(
    "Quant",
    QUANT_DOC,
    [("data_in", "T")],
    [_VALUES],
    [("scale", _FLOAT, "Reciprocal of the step.")] + _GRID,
)
_registerSchema(
    "Dequant",
    DEQUANT_DOC,
    [("data_in", "T")],
    [_VALUES],
    [("scale", _FLOAT, "Step.")] + _GRID,
)
_registerSchema(
    "RequantShift",
    REQUANT_SHIFT_DOC,
    [("data_in", "T"), ("mul", "T1"), ("add", "T1")],
    [_VALUES, ("T1", ["tensor(int32)"], "Integer constants.")],
    [
        ("div", _TENSOR, "Power of two, int64 scalar."),
        ("signed", _TENSOR, "0 or 1, int64 scalar."),
        ("n_levels_out", _TENSOR, "Number of output codes, int64 scalar."),
    ],
)

_opset = onnxscript.values.Opset(DOMAIN, VERSION)


def _int64(value: int) -> ir.Tensor:
    return ir.tensor(np.array(value, dtype=np.int64))


def _quantOnnx(x, scale: float, zeroPoint: float, bitWidth: int, signed: bool):
    return _opset.Quant(
        x, scale=scale, zero_point=zeroPoint, bit_width=bitWidth, signed=int(signed)
    )


def _dequantOnnx(x, scale: float, zeroPoint: float, bitWidth: int, signed: bool):
    return _opset.Dequant(
        x, scale=scale, zero_point=zeroPoint, bit_width=bitWidth, signed=int(signed)
    )


def _requantShiftOnnx(x, mul, add, div: int, signed: bool, nLevels: int):
    return _opset.RequantShift(
        x,
        mul,
        add,
        div=_int64(div),
        signed=_int64(int(signed)),
        n_levels_out=_int64(nLevels),
    )


ONNX_TRANSLATIONS = {
    torch.ops.deepquant.quant.default: _quantOnnx,
    torch.ops.deepquant.dequant.default: _dequantOnnx,
    torch.ops.deepquant.requant_shift.default: _requantShiftOnnx,
}


class RequantShift(nn.Module):
    """Integer requantisation, exported as one ``deeploy::RequantShift`` node."""

    def __init__(self, mul, add, div: int, signed: bool, nLevels: int) -> None:
        super().__init__()
        if div < 1 or div & (div - 1):
            raise ValueError(f"div must be a power of two, got {div}")
        self.register_buffer("mul", torch.as_tensor(mul, dtype=torch.int32))
        self.register_buffer("add", torch.as_tensor(add, dtype=torch.int32))
        self.div, self.signed, self.nLevels = int(div), bool(signed), int(nLevels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return requantShift(x, self.mul, self.add, self.div, self.signed, self.nLevels)
