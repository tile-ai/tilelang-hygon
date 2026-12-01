"""Prepare arithmetic output dimensions once, before kernel invocation."""

import ast

from tilelang import tvm
from tvm import tirx


def compile_shape_expression(expression, symbolic_map):
    """Bind input dimensions/strides to an integer expression evaluator.

    Common shape arithmetic becomes Python bytecode with direct input reads.
    No TIR traversal, substitution or analyzer is needed when it is called.
    Uncommon TIR operations retain the general substitution-based evaluator.
    """
    binary_ops = {
        tirx.Add: ast.Add,
        tirx.Sub: ast.Sub,
        tirx.Mul: ast.Mult,
        tirx.FloorDiv: ast.FloorDiv,
        tirx.FloorMod: ast.Mod,
    }

    def symbol_source(symbol):
        if symbol not in symbolic_map:
            # Cached KernelParams can deserialize Vars separately from PrimFunc.
            matches = [key for key in symbolic_map if str(key) == str(symbol)]
            if len(matches) != 1:
                raise ValueError(f"Cannot resolve symbolic dimension {symbol} in output shape {expression}.")
            symbol = matches[0]
        kind, buffer_index, dimension, scale = symbolic_map[symbol]
        # Only adapter-owned integer indices enter this source; symbol names do
        # not become Python identifiers or executable text.
        if kind == 0:
            source = f"tensors[{buffer_index}].shape[{dimension}]"
        elif kind == 1:
            source = f"tensors[{buffer_index}].stride({dimension})"
        else:
            source = f"int(tensors[{buffer_index}])"
        if scale != 1:
            source = f"({source} * {scale})"
        return ast.parse(source, mode="eval").body

    def emit(node):
        if isinstance(node, tirx.IntImm):
            return ast.Constant(int(node))
        if isinstance(node, tirx.Var):
            return symbol_source(node)
        if type(node) in binary_ops:
            value = ast.BinOp(emit(node.a), binary_ops[type(node)](), emit(node.b))
            dtype = tvm.DataType(node.dtype)
            if dtype.lanes != 1 or not str(dtype).startswith(("int", "uint")):
                raise NotImplementedError
            # Python integers are unbounded. Normalize each intermediate,
            # before a later division/min/max can observe an overflowed value.
            mask = (1 << dtype.bits) - 1
            if str(dtype).startswith("uint"):
                return ast.BinOp(value, ast.BitAnd(), ast.Constant(mask))
            sign = 1 << (dtype.bits - 1)
            return ast.BinOp(
                ast.BinOp(ast.BinOp(value, ast.Add(), ast.Constant(sign)), ast.BitAnd(), ast.Constant(mask)),
                ast.Sub(),
                ast.Constant(sign),
            )
        if isinstance(node, (tirx.Min, tirx.Max)):
            return ast.Call(ast.Name("min" if isinstance(node, tirx.Min) else "max", ast.Load()), [emit(node.a), emit(node.b)], [])
        if isinstance(node, tirx.Cast):
            source_type, dest_type = tvm.DataType(node.value.dtype), tvm.DataType(node.dtype)
            if (
                source_type.type_code == dest_type.type_code
                and str(source_type).startswith(("int", "uint"))
                and source_type.bits <= dest_type.bits
            ):
                return emit(node.value)
        raise NotImplementedError

    def compile_node(node):
        function = ast.Lambda(
            ast.arguments(posonlyargs=[], args=[ast.arg(arg="tensors")], kwonlyargs=[], kw_defaults=[], defaults=[]),
            node,
        )
        code = compile(ast.fix_missing_locations(ast.Expression(function)), "<output-shape>", "eval")
        return eval(code, {"__builtins__": {}, "int": int, "min": min, "max": max})

    try:
        return compile_node(emit(expression))
    except NotImplementedError:
        symbols = []
        tirx.stmt_functor.post_order_visit(
            expression,
            lambda node: symbols.append(node) if isinstance(node, tirx.Var) else None,
        )
        readers = [(symbol, compile_node(symbol_source(symbol))) for symbol in symbols]
        analyzer = tvm.arith.Analyzer()

        def evaluate(tensors):
            substitutions = {symbol: tirx.IntImm(symbol.dtype, read(tensors)) for symbol, read in readers}
            value = analyzer.simplify(tirx.stmt_functor.substitute(expression, substitutions))
            if not isinstance(value, tirx.IntImm):
                raise ValueError(f"Cannot resolve output shape expression {expression} to an integer: {value}.")
            return int(value)

        return evaluate
