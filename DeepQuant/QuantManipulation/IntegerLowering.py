# Copyright 2026 ETH Zurich and University of Bologna.
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0

"""
Lowering of DeepQuant's fake-quantised graph to the integer graph that Deeploy runs.

``integerGraph`` folds the quantised weights and biases of the graph after the Dequant
move, turns its other Quant and Dequant modules into the integer custom ops of
``IntegerOps``, and captures it with torch.export, which spells every layer as a plain
aten op. ``lowerToInteger`` then lifts Quants over shape ops, ReLUs and positive
scalings, runs activation MatMuls in integer, and replaces each Dequant, Quant pair,
with an optional bias Add between them, by one RequantShift whose multiplier and shift
keep int32 arithmetic exact.
"""

import collections
import copy
from pathlib import Path
from typing import Optional

import numpy as np
import onnx
import torch
import torch.fx as fx
import torch.nn as nn
from onnxscript import opset20 as op

from DeepQuant.QuantManipulation.IntegerOps import ONNX_TRANSLATIONS
from DeepQuant.QuantManipulation.QuantDequantNodes import Dequant, Quant

aten = torch.ops.aten
QUANT = torch.ops.deepquant.quant.default
DEQUANT = torch.ops.deepquant.dequant.default
REQUANT = torch.ops.deepquant.requant_shift.default


@torch.library.custom_op("deepquant::dequant_channels", mutates_args=())
def dequantChannels(
    x: torch.Tensor, scale: torch.Tensor, zeroPoint: torch.Tensor
) -> torch.Tensor:
    """Dequantise per channel in float32, until a RequantShift absorbs it."""
    dtype = x.dtype if x.is_floating_point() else torch.float32
    return ((x.float() - zeroPoint.float()) * scale.float()).to(dtype)


@dequantChannels.register_fake
def _(x, scale, zeroPoint):
    return torch.empty_like(
        x, dtype=x.dtype if x.is_floating_point() else torch.float32
    )


DEQUANT_CHANNELS = torch.ops.deepquant.dequant_channels.default
DEQUANTS = (DEQUANT, DEQUANT_CHANNELS)

CONVS = (aten.conv1d.default, aten.conv2d.default)
LINEAR = aten.linear.default
MATMULS = (aten.matmul.default, aten.mm.default, aten.bmm.default)
RELU = aten.relu.default
PADS = (aten.constant_pad_nd.default, aten.pad.default)
ADD = aten.add.Tensor
FACTORS = (aten.mul.Tensor, aten.mul.Scalar, aten.div.Tensor, aten.div.Scalar)
ORDER_PRESERVING = (
    aten.view.default,
    aten.reshape.default,
    aten._unsafe_view.default,
    aten.flatten.using_ints,
    aten.permute.default,
    aten.transpose.int,
    aten.t.default,
    aten.squeeze.dim,
    aten.squeeze.dims,
    aten.squeeze.default,
    aten.unsqueeze.default,
    aten.max_pool1d.default,
    aten.max_pool2d.default,
    aten.clone.default,
)


def _float32(value: float) -> float:
    return float(np.float32(value))


def _isScalar(value) -> bool:
    return torch.as_tensor(value).numel() == 1


def _scalarOf(value) -> float:
    value = torch.as_tensor(value).detach()
    if value.numel() != 1:
        raise NotImplementedError("the integer export supports per-tensor scales only")
    return float(value)


def integerGraph(fxModel: fx.GraphModule, exampleInput: torch.Tensor) -> fx.GraphModule:
    """Return the integer-op graph of ``fxModel``, captured with torch.export."""
    graphModule = next(c for c in type(fxModel).__mro__ if c.__name__ == "GraphModule")
    gm = graphModule(fxModel, copy.deepcopy(fxModel.graph))
    graph = gm.graph
    for node in list(graph.nodes):
        if node.op != "call_module":
            continue
        module = gm.get_submodule(node.target)
        if not isinstance(module, (Quant, Dequant)):
            continue
        source = node.args[0]
        if module.scale is None or module.zero_point is None:
            node.replace_all_uses_with(source)
        elif getattr(source, "op", None) == "get_attr":
            with torch.no_grad():
                folded = module(_fetch(gm, source.target).detach())
            name = f"{node.name}_folded"
            gm.register_buffer(name, folded.detach().clone())
            with graph.inserting_before(node):
                node.replace_all_uses_with(graph.get_attr(name))
        elif isinstance(module, Dequant) and not (
            _isScalar(module.scale) and _isScalar(module.zero_point)
        ):
            names = (f"{node.name}_scale", f"{node.name}_zero_point")
            for name, value in zip(names, (module.scale, module.zero_point)):
                gm.register_buffer(
                    name, torch.as_tensor(value, dtype=torch.float32).clone()
                )
            with graph.inserting_before(node):
                args = (source,) + tuple(graph.get_attr(name) for name in names)
                node.replace_all_uses_with(graph.call_function(DEQUANT_CHANNELS, args))
        else:
            step = _scalarOf(module.scale)
            zeroPoint = _float32(_scalarOf(module.zero_point))
            if isinstance(module, Quant):
                placeholder = getattr(source, "op", None) == "placeholder"
                if placeholder and not exampleInput.is_floating_point():
                    with graph.inserting_before(node):
                        source = graph.call_method("float", (source,))
                args = (source, _float32(1.0 / _float32(step)), zeroPoint)
                args += (int(module.bit_width), bool(module.signed))
                target = QUANT
            else:
                args = (source, _float32(step), zeroPoint, 8, True)
                target = DEQUANT
            with graph.inserting_before(node):
                node.replace_all_uses_with(graph.call_function(target, args))
        graph.erase_node(node)
    graph.lint()
    gm.delete_all_unused_submodules()
    gm.recompile()
    return torch.export.export(gm, (exampleInput,)).module()


def _fetch(gm: nn.Module, target: str) -> torch.Tensor:
    value = gm
    for atom in target.split("."):
        value = getattr(value, atom)
    return value


def _isOp(node, *targets) -> bool:
    return (
        isinstance(node, fx.Node)
        and node.op == "call_function"
        and node.target in targets
    )


def _isOutput(node: fx.Node) -> bool:
    return any(user.op == "output" for user in node.users)


def _alive(node: fx.Node) -> bool:
    return not getattr(node, "_erased", False)


def _single(node: fx.Node) -> bool:
    return len(node.users) == 1 and not _isOutput(node)


def _const(gm: fx.GraphModule, arg) -> Optional[np.ndarray]:
    if isinstance(arg, (int, float)) and not isinstance(arg, bool):
        return np.asarray(arg, dtype=np.float64)
    if isinstance(arg, fx.Node) and arg.op == "get_attr":
        return _fetch(gm, arg.target).detach().cpu().double().numpy()
    return None


def _constAndVariable(gm: fx.GraphModule, node: fx.Node):
    a, b = node.args[0], node.args[1]
    if _const(gm, b) is not None and _const(gm, a) is None:
        return _const(gm, b), a
    if node.target in (ADD, aten.mul.Tensor) and _const(gm, a) is not None:
        return _const(gm, a), b
    return None, None


def _isLayer(gm: fx.GraphModule, node) -> bool:
    if _isOp(node, *CONVS, LINEAR):
        return _const(gm, node.args[1]) is not None
    return _isOp(node, *MATMULS) and _const(gm, node.args[1]) is not None


def _signedRows(gm: fx.GraphModule, layer: fx.Node) -> np.ndarray:
    w = _const(gm, layer.args[1])
    if layer.target in MATMULS:
        w = w.T
    return w.reshape(w.shape[0], -1)


def _layerBias(gm: fx.GraphModule, layer: fx.Node) -> Optional[np.ndarray]:
    if layer.target in CONVS + (LINEAR,) and len(layer.args) > 2:
        return _const(gm, layer.args[2])
    return None


def _skipBiasAdd(gm: fx.GraphModule, node):
    if _isOp(node, ADD):
        const, variable = _constAndVariable(gm, node)
        if const is not None:
            return variable
    return node


def _layerChannels(gm: fx.GraphModule, node) -> Optional[int]:
    layer = _skipBiasAdd(gm, node)
    return _signedRows(gm, layer).shape[0] if _isLayer(gm, layer) else None


def _levels(bits: int, signed: bool):
    n = 2.0**bits
    return (-n / 2, n / 2 - 1) if signed else (0.0, n - 1)


def _range(gm: fx.GraphModule, node):
    if not isinstance(node, fx.Node) or node.op != "call_function":
        return -(2.0**31), 2.0**31 - 1
    if node.target == QUANT:
        return _levels(node.args[3], node.args[4])
    if node.target == REQUANT:
        n = float(node.args[5])
        return (-n / 2, n / 2 - 1) if node.args[4] else (0.0, n - 1)
    if node.target in ORDER_PRESERVING + PADS + (RELU,):
        lo, hi = _range(gm, node.args[0])
        lo, hi = float(np.min(lo)), float(np.max(hi))
        if node.target == RELU:
            return max(lo, 0.0), max(hi, 0.0)
        if node.target in PADS:
            return min(lo, 0.0), max(hi, 0.0)
        return lo, hi
    if node.target == ADD:
        const, variable = _constAndVariable(gm, node)
        if const is not None:
            lo, hi = _range(gm, variable)
            b = const.reshape(-1)
            if b.size not in (1, np.size(lo)) or np.size(lo) != np.size(hi):
                return float(np.min(lo)) + b.min(), float(np.max(hi)) + b.max()
            return lo + b, hi + b
    if _isLayer(gm, node):
        lo, hi = _range(gm, node.args[0])
        lo, hi = float(np.min(lo)), float(np.max(hi))
        w = _signedRows(gm, node)
        down = np.minimum(w * lo, w * hi).sum(axis=1)
        up = np.maximum(w * lo, w * hi).sum(axis=1)
        bias = _layerBias(gm, node)
        if bias is not None:
            down, up = down + bias.reshape(-1), up + bias.reshape(-1)
        return down, up
    if node.target in MATMULS:
        (alo, ahi), (blo, bhi) = (
            (float(np.min(lo)), float(np.max(hi)))
            for lo, hi in (_range(gm, node.args[0]), _range(gm, node.args[1]))
        )
        corners = [x * y for x in (alo, ahi) for y in (blo, bhi)]
        depth = node.args[0].meta["val"].shape[-1]
        return depth * min(corners), depth * max(corners)
    return -(2.0**24), 2.0**24


def _fixedPoint(M, zIn, zOut: int, xRange, offset: np.ndarray):
    lo, hi = (np.asarray(v, dtype=np.float64) for v in xRange)
    for log2D in range(31, 0, -1):
        if np.ndim(M) == 0:
            mul = int(round(M * 2**log2D))
        else:
            mul = np.round(M * 2**log2D).astype(np.int64)
        add = zOut * 2**log2D - zIn * mul + np.round(offset * 2**log2D).astype(np.int64)
        rnd = 2 ** (log2D - 1)
        partials = [x * mul + a for x in (lo, hi) for a in (0, add, add + rnd)]
        peak = max(float(np.abs(p).max()) for p in partials + [add + rnd])
        if np.all(np.asarray(mul) > 0) and peak < 2**31:
            return mul, add, log2D
    return None


def _fitsLevels(gm: fx.GraphModule, node, bits: int, signed: bool) -> bool:
    lo, hi = _range(gm, node)
    levelLo, levelHi = _levels(bits, signed)
    return levelLo <= float(np.min(lo)) and float(np.max(hi)) <= levelHi


class _Constants:
    def __init__(self, gm: fx.GraphModule):
        self.gm, self.count = gm, 0

    def __call__(self, value: np.ndarray, before: fx.Node) -> fx.Node:
        name = f"_integer_constant_{self.count}"
        self.count += 1
        self.gm.register_buffer(name, torch.from_numpy(np.ascontiguousarray(value)))
        with self.gm.graph.inserting_before(before):
            return self.gm.graph.get_attr(name)


def _replaceWithRequantShift(gm, constants, dq, q, add=None, bias=None) -> bool:
    x = dq.args[0]
    if dq.target == DEQUANT:
        step, zIn = dq.args[1], dq.args[2]
    else:
        step, zIn = (_const(gm, arg).reshape(-1) for arg in dq.args[1:3])
    zOut = q.args[2]
    if np.any(np.asarray(zIn) != np.round(zIn)) or zOut != round(zOut):
        return False
    zIn = int(zIn) if np.ndim(zIn) == 0 else np.round(zIn).astype(np.int64)

    M = step * q.args[1]
    bits, signed = int(q.args[3]), bool(q.args[4])
    C = _layerChannels(gm, x)
    if np.size(M) not in (1, C or 1) or np.size(zIn) not in (1, C or 1):
        return False
    offset = np.zeros(C or 1)
    if bias is not None:
        values = bias.reshape(-1)
        if values.size not in (1, C or 1):
            return False
        offset = offset + values * q.args[1]

    fp = _fixedPoint(M, zIn, int(zOut), _range(gm, x), offset)
    if fp is None:
        return False
    mul, addVec, log2D = fp

    removed = [n for n in (q, add, dq) if n is not None]
    identity = np.ndim(mul) == 0 and mul == 2**log2D
    if (
        bias is None
        and identity
        and not np.any(addVec)
        and _fitsLevels(gm, x, bits, signed)
    ):
        q.replace_all_uses_with(x)
        for node in removed:
            gm.graph.erase_node(node)
        return True

    # Without a layer to merge into, only Deeploy's signed 8-bit uniform requant tiles
    if C is None and not (signed and bits <= 8):
        return False

    if _isOp(x, *CONVS) and len(x.users) == 1 and _layerBias(gm, x) is not None:
        convBias = np.round(_layerBias(gm, x).reshape(-1)).astype(np.int64)
        addVec = addVec + mul * convBias
        x.args = x.args[:2] + (None,) + x.args[3:]

    shape = (C or 1,)
    if C is not None and _isOp(x, *CONVS):
        shape = (1, C) + (1,) * (len(x.meta["val"].shape) - 2)
    mulNode = constants(
        np.broadcast_to(mul, (C or 1,)).astype(np.int32).reshape(shape), q
    )
    addNode = constants(
        np.broadcast_to(addVec, (C or 1,)).astype(np.int32).reshape(shape), q
    )
    with gm.graph.inserting_before(q):
        rqs = gm.graph.call_function(
            REQUANT, (x, mulNode, addNode, 2**log2D, signed, 2**bits)
        )
    rqs.meta = dict(q.meta)
    q.replace_all_uses_with(rqs)
    for node in removed:
        gm.graph.erase_node(node)
    return True


def _requantShifts(gm: fx.GraphModule, constants: _Constants) -> None:
    for dq in [n for n in gm.graph.nodes if _isOp(n, *DEQUANTS)]:
        if not _alive(dq) or not _single(dq):
            continue
        user = next(iter(dq.users))
        if _isOp(user, QUANT):
            _replaceWithRequantShift(gm, constants, dq, user)
    for dq in [n for n in gm.graph.nodes if _isOp(n, *DEQUANTS)]:
        if not _alive(dq) or not _single(dq):
            continue
        add = next(iter(dq.users))
        if not _isOp(add, ADD) or not _single(add):
            continue
        bias, variable = _constAndVariable(gm, add)
        q = next(iter(add.users))
        if bias is not None and variable is dq and _isOp(q, QUANT):
            _replaceWithRequantShift(gm, constants, dq, q, add, bias)


def _positiveFactor(gm: fx.GraphModule, node) -> Optional[float]:
    if not _isOp(node, *FACTORS):
        return None
    const, variable = _constAndVariable(gm, node)
    division = node.target in (aten.div.Tensor, aten.div.Scalar)
    if const is None or const.size != 1 or (division and variable is not node.args[0]):
        return None
    value = float(const.reshape(-1)[0])
    if value <= 0:
        return None
    return value if node.target in (aten.mul.Tensor, aten.mul.Scalar) else 1.0 / value


def _hoistQuant(gm: fx.GraphModule, q: fx.Node) -> bool:
    # With zero point 0, Quant(Relu(x)) is Relu(Quant(x)); an unsigned Quant clamps at 0
    relu = RELU if q.args[2] == 0 else None
    signed = bool(q.args[4])
    chain, factor, tensor = [], 1.0, q.args[0]
    while True:
        node = tensor
        if (
            not isinstance(node, fx.Node)
            or node.op != "call_function"
            or not _single(node)
        ):
            break
        f = _positiveFactor(gm, node)
        if f is not None:
            factor *= f
            tensor = _constAndVariable(gm, node)[1]
        elif node.target in ORDER_PRESERVING or (
            relu is not None and node.target == relu
        ):
            tensor = node.args[0]
        else:
            break
        chain.append(node)
    if not chain:
        return False

    kept = [
        n
        for n in reversed(chain)
        if n.target in ORDER_PRESERVING or (n.target == RELU and signed)
    ]
    with gm.graph.inserting_after(tensor):
        hoisted = gm.graph.call_function(
            QUANT, (tensor, _float32(q.args[1] * factor)) + q.args[2:]
        )
    hoisted.meta = dict(tensor.meta)
    previous = hoisted
    for node in kept:
        node.args = (previous,) + node.args[1:]
        previous = node
    q.replace_all_uses_with(previous)
    gm.graph.erase_node(q)
    for node in chain:
        if node not in kept:
            gm.graph.erase_node(node)
    return True


def _quantHoist(gm: fx.GraphModule) -> None:
    for q in [n for n in gm.graph.nodes if _isOp(n, QUANT)]:
        _hoistQuant(gm, q)


def _codes(gm: fx.GraphModule, node):
    lo, hi = _range(gm, node)
    lo, hi = float(np.min(lo)), float(np.max(hi))
    if lo >= -128 and hi <= 127:
        return "int8"
    if lo >= 0 and hi <= 255:
        return "uint8"
    return None


def _feedsQuant(gm: fx.GraphModule, node: fx.Node) -> bool:
    while _single(node):
        user = next(iter(node.users))
        if _isOp(user, QUANT):
            return True
        if not _isOp(user, *ORDER_PRESERVING) and _positiveFactor(gm, user) is None:
            return False
        node = user
    return False


def _integerMatMul(gm: fx.GraphModule, mm: fx.Node) -> bool:
    if not _isOp(mm, *MATMULS):
        return False
    dqs = mm.args[:2]
    if any(not _isOp(d, DEQUANT) or d.args[2] != 0 for d in dqs):
        return False
    if any(not _single(d) for d in dqs):
        return False
    # Without a following requant, PULPOpen only has the int8 x int8 integer MatMul
    a, b = (_codes(gm, d.args[0]) for d in dqs)
    if (
        b != "int8"
        or a not in ("int8", "uint8")
        or (a == "uint8" and not _feedsQuant(gm, mm))
    ):
        return False
    scale = dqs[0].args[1] * dqs[1].args[1]
    mm.args = (dqs[0].args[0], dqs[1].args[0]) + mm.args[2:]
    with gm.graph.inserting_after(mm):
        dequant = gm.graph.call_function(DEQUANT, (mm, scale, 0.0, 32, True))
    dequant.meta = dict(mm.meta)
    mm.replace_all_uses_with(dequant, delete_user_cb=lambda user: user is not dequant)
    for d in dqs:
        gm.graph.erase_node(d)
    return True


def _dequantMatMul(gm: fx.GraphModule) -> None:
    for mm in [n for n in gm.graph.nodes if _isOp(n, *MATMULS)]:
        _integerMatMul(gm, mm)


def _biasFreeLinearsToMatMul(gm: fx.GraphModule, constants: _Constants) -> None:
    # Deeploy maps an integer MatMul without a requant after it, but no such Gemm
    for node in [n for n in gm.graph.nodes if _isOp(n, LINEAR)]:
        weight = _const(gm, node.args[1])
        if weight is None or (len(node.args) > 2 and node.args[2] is not None):
            continue
        dtype = _fetch(gm, node.args[1].target).dtype
        transposed = constants(
            torch.from_numpy(weight.T.copy()).to(dtype).numpy(), node
        )
        with gm.graph.inserting_before(node):
            matmul = gm.graph.call_function(
                aten.matmul.default, (node.args[0], transposed)
            )
        matmul.meta = dict(node.meta)
        node.replace_all_uses_with(matmul)
        gm.graph.erase_node(node)


def lowerToInteger(gm: fx.GraphModule) -> fx.GraphModule:
    """Lower ``gm`` from ``integerGraph`` in place, in the order of Deeploy's passes."""
    constants = _Constants(gm)
    _quantHoist(gm)
    _dequantMatMul(gm)
    _quantHoist(gm)
    _requantShifts(gm, constants)
    _biasFreeLinearsToMatMul(gm, constants)
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    return gm


def _adaptiveAvgPool(x, output_size):
    if all(int(size) == 1 for size in output_size):
        return op.GlobalAveragePool(x)
    spatial = [int(size) for size in x.shape[2:]]
    if any(i % int(o) for i, o in zip(spatial, output_size)):
        raise NotImplementedError("adaptive average pooling with uneven windows")
    kernel = [i // int(o) for i, o in zip(spatial, output_size)]
    return op.AveragePool(x, kernel_shape=kernel, strides=kernel)


def _dequantChannels(x, scale, zeroPoint):
    return op.Mul(op.Sub(x, zeroPoint), scale)


EXPORT_TRANSLATIONS = {
    **ONNX_TRANSLATIONS,
    DEQUANT_CHANNELS: _dequantChannels,
    aten.adaptive_avg_pool1d.default: _adaptiveAvgPool,
    aten.adaptive_avg_pool2d.default: _adaptiveAvgPool,
}


def _unshareInitializers(model: onnx.ModelProto) -> None:
    initializers = {init.name: init for init in model.graph.initializer}
    uses = collections.Counter(
        i for n in model.graph.node for i in n.input if i in initializers
    )
    seen = collections.Counter()
    for node in model.graph.node:
        for k, name in enumerate(node.input):
            if uses.get(name, 0) > 1:
                seen[name] += 1
                if seen[name] > 1:
                    copied = onnx.TensorProto()
                    copied.CopyFrom(initializers[name])
                    copied.name = f"{name}_{seen[name]}"
                    model.graph.initializer.append(copied)
                    node.input[k] = copied.name


def exportIntegerOnnx(
    gm: fx.GraphModule, exampleInput: torch.Tensor, path: Path, opsetVersion: int
) -> None:
    """Write the lowered graph ``gm`` to ``path`` as an integer ONNX file."""
    torch.onnx.export(
        gm,
        (exampleInput,),
        path,
        dynamo=True,
        opset_version=opsetVersion,
        custom_translation_table=EXPORT_TRANSLATIONS,
        input_names=["input"],
        output_names=["output"],
    )
    model = onnx.shape_inference.infer_shapes(onnx.load(path))
    _unshareInitializers(model)
    onnx.save(model, path)
