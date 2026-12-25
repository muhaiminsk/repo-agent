"""Mutation operators used to measure how well generated tests catch bugs.

Each mutant is the original module with exactly one small change, the kind of
slip a person makes: a flipped comparison, a wrong arithmetic operator, an
off-by-one constant, ``and`` for ``or``, or a forgotten return value.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
       ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
ARITH = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.Div: ast.Mult,
         ast.FloorDiv: ast.Mult, ast.Mod: ast.Mult}


@dataclass
class Mutant:
    index: int
    operator: str
    function: str | None
    line: int
    source: str


def _sites(tree: ast.Module) -> list[tuple[str, ast.AST, str | None]]:
    sites: list[tuple[str, ast.AST, str | None]] = []

    def walk(node: ast.AST, func: str | None, in_annotation: bool = False):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if func is None:
                func = node.name
            for child in node.body:
                walk(child, func)
            return
        if func is not None:
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP:
                sites.append(("comparison", node, func))
            elif isinstance(node, ast.BinOp) and type(node.op) in ARITH:
                is_format = isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) \
                    and isinstance(node.left.value, str)
                if not is_format:
                    sites.append(("arithmetic", node, func))
            elif isinstance(node, ast.BoolOp):
                sites.append(("boolean", node, func))
            elif isinstance(node, ast.Constant) and type(node.value) is int:
                sites.append(("constant", node, func))
            elif isinstance(node, ast.Return) and node.value is not None and not (
                isinstance(node.value, ast.Constant) and node.value.value is None
            ):
                sites.append(("return", node, func))
        for child in ast.iter_child_nodes(node):
            if isinstance(node, ast.Expr) and isinstance(child, ast.Constant) \
                    and isinstance(child.value, str):
                continue  # docstring
            walk(child, func)

    walk(tree, None)
    return sites


def count_sites(source: str) -> int:
    return len(_sites(ast.parse(source)))


def make_mutant(source: str, index: int) -> Mutant:
    tree = ast.parse(source)
    kind, node, func = _sites(tree)[index]
    line = getattr(node, "lineno", 0)
    if kind == "comparison":
        node.ops = [CMP[type(node.ops[0])]()]
    elif kind == "arithmetic":
        node.op = ARITH[type(node.op)]()
    elif kind == "boolean":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif kind == "constant":
        node.value = node.value + 1
    elif kind == "return":
        node.value = ast.Constant(value=None)
    ast.fix_missing_locations(tree)
    return Mutant(index, kind, func, line, ast.unparse(tree) + "\n")


def mutants(source: str, limit: int | None = None) -> list[Mutant]:
    n = count_sites(source)
    indices = list(range(n))
    if limit is not None and n > limit:
        step = (n - 1) / (limit - 1)
        indices = sorted({round(i * step) for i in range(limit)})
    return [make_mutant(source, i) for i in indices]
