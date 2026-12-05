# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""
Integer operators of DeepQuant's integer export.

The operators are exported in the ONNX domain ``DOMAIN`` at version ``VERSION``. Each
one is a torch custom op, so the integer FX graph runs in torch, and an ONNX schema,
which documents its semantics and lets ``onnx.checker`` validate exported files.
``IntegerReference`` runs exported files with NumPy.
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

REQUANT_SHIFT_DOC = """\
data_out = clip(floor((data_in * mul + add + div // 2) / div), lo, hi), where
lo, hi = -n_levels_out // 2, n_levels_out // 2 - 1 if signed, else 0, n_levels_out - 1.
data_in holds integers. mul and add are int32, broadcast to data_in and vary at most
along axis 1 (channels), and add excludes the rounding term div // 2. div is a power of
two. The product data_in * mul and both partial sums stay inside int32, so int32
arithmetic computes data_out exactly.
"""


def outputRange(signed: bool, nLevels: int) -> Tuple[int, int]:
    """Return the smallest and the largest output code."""
    return (-(nLevels // 2), nLevels // 2 - 1) if signed else (0, nLevels - 1)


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


if not onnx.defs.has("RequantShift", DOMAIN):
    onnx.defs.register_schema(
        OpSchema(
            "RequantShift",
            DOMAIN,
            VERSION,
            doc=REQUANT_SHIFT_DOC,
            inputs=[
                OpSchema.FormalParameter("data_in", "T"),
                OpSchema.FormalParameter("mul", "T1"),
                OpSchema.FormalParameter("add", "T1"),
            ],
            outputs=[OpSchema.FormalParameter("data_out", "T")],
            type_constraints=[
                ("T", ["tensor(float)", "tensor(double)"], "Integer values."),
                ("T1", ["tensor(int32)"], "Integer constants."),
            ],
            # Deeploy reads these attributes as tensors (attrs[name].values).
            attributes=[
                OpSchema.Attribute(name, OpSchema.AttrType.TENSOR, description)
                for name, description in (
                    ("div", "Power of two, int64 scalar."),
                    ("signed", "0 or 1, int64 scalar."),
                    ("n_levels_out", "Number of output codes, int64 scalar."),
                )
            ],
        )
    )

_opset = onnxscript.values.Opset(DOMAIN, VERSION)


def _int64(value: int) -> ir.Tensor:
    return ir.tensor(np.array(value, dtype=np.int64))


def _requantShiftOnnx(x, mul, add, div: int, signed: bool, nLevels: int):
    return _opset.RequantShift(
        x,
        mul,
        add,
        div=_int64(div),
        signed=_int64(int(signed)),
        n_levels_out=_int64(nLevels),
    )


ONNX_TRANSLATIONS = {torch.ops.deepquant.requant_shift.default: _requantShiftOnnx}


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
