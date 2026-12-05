# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""
NumPy reference of DeepQuant's integer operators, for ``onnx.reference``.

``ReferenceEvaluator(model, new_ops=OPS)`` runs an exported integer file without Deeploy
or onnxruntime. Results are exact as long as the file's float tensors hold its integers
exactly, which float32 does only up to 2^24.
"""

import numpy as np
from onnx.reference.op_run import OpRun

from DeepQuant.QuantManipulation.IntegerOps import DOMAIN, outputRange

f32 = np.float32


class Quant(OpRun):
    op_domain = DOMAIN

    def _run(self, data_in, scale=None, zero_point=None, bit_width=None, signed=None):
        shifted = data_in.astype(f32) * f32(scale) + f32(zero_point)
        rounded = np.trunc(shifted + np.where(shifted >= 0, f32(0.5), f32(-0.5)))
        lo, hi = outputRange(bool(signed), 2 ** int(bit_width))
        floating = np.issubdtype(data_in.dtype, np.floating)
        return (np.clip(rounded, lo, hi).astype(data_in.dtype if floating else f32),)


class Dequant(OpRun):
    op_domain = DOMAIN

    def _run(self, data_in, scale=None, zero_point=None, bit_width=None, signed=None):
        if float(zero_point).is_integer():
            shifted = (data_in.astype(np.float64) - zero_point).astype(f32)
        else:
            shifted = data_in.astype(f32) - f32(zero_point)
        return ((shifted * f32(scale)).astype(data_in.dtype),)


class RequantShift(OpRun):
    op_domain = DOMAIN

    def _run(self, data_in, mul, add, div=None, signed=None, n_levels_out=None):
        if not np.array_equal(data_in, np.round(data_in)):
            raise ValueError("RequantShift expects integer inputs")
        div = int(div)
        product = data_in.astype(np.int64) * mul.astype(np.int64)
        partials = (product, product + add, product + add + div // 2)
        if max(int(np.abs(p).max()) for p in partials) >= 2**31:
            raise OverflowError(
                "RequantShift leaves the int32 range Deeploy computes in"
            )
        lo, hi = outputRange(bool(signed), int(n_levels_out))
        return (np.clip(partials[-1] // div, lo, hi).astype(data_in.dtype),)


OPS = [Quant, Dequant, RequantShift]
