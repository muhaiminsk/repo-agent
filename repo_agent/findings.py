"""Static bug detectors for Python source (AST based, no execution)."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from .mapper import is_test_file, iter_files

FIXABLE = {"mutable-default", "eq-none", "is-literal", "bare-except", "index-overrun"}


@dataclass
class Finding:
    rule: str
    file: str
    line: int
    message: str
    severity: str = "warning"
    function: str | None = None

    @property
    def fixable(self) -> bool:
        return self.rule in FIXABLE


def _is_none(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (str, bytes, int, float))
        and not isinstance(node.value, bool)
    )


def _is_len_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
    )


def is_mutable_default(node: ast.AST) -> bool:
    if isinstance(node, (ast.List, ast.Dict, ast.Set)):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"list", "dict", "set"}
        and not node.args
        and not node.keywords
    )


def overrun_stop(node: ast.For) -> ast.BinOp | None:
    """Return the ``len(x) + k`` stop expression if the loop indexes x[i] past the end."""
    it = node.iter
    if not (
        isinstance(it, ast.Call)
        and isinstance(it.func, ast.Name)
        and it.func.id == "range"
        and it.args
        and isinstance(node.target, ast.Name)
    ):
        return None
    stop = it.args[0] if len(it.args) == 1 else it.args[1]
    if not (
        isinstance(stop, ast.BinOp)
        and isinstance(stop.op, ast.Add)
        and _is_len_call(stop.left)
        and isinstance(stop.right, ast.Constant)
        and isinstance(stop.right.value, int)
        and stop.right.value >= 1
    ):
        return None
    seq = ast.unparse(stop.left.args[0])
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Subscript)
            and ast.unparse(sub.value) == seq
            and isinstance(sub.slice, ast.Name)
            and sub.slice.id == node.target.id
        ):
            return stop
    return None


class _Visitor(ast.NodeVisitor):
    def __init__(self, file: str):
        self.file = file
        self.out: list[Finding] = []
        self.stack: list[str] = []

    def add(self, rule: str, node: ast.AST, message: str, severity: str = "warning"):
        self.out.append(
            Finding(rule, self.file, getattr(node, "lineno", 0), message, severity,
                    self.stack[-1] if self.stack else None)
        )

    def visit(self, node: ast.AST):
        for fld in ("body", "orelse", "finalbody"):
            stmts = getattr(node, fld, None)
            if isinstance(stmts, list):
                for i, stmt in enumerate(stmts[:-1]):
                    if isinstance(stmt, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                        self.add("unreachable", stmts[i + 1],
                                 "code after return/raise/break never runs")
                        break
        return super().visit(node)

    def _visit_function(self, node):
        defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
        self.stack.append(node.name)
        for d in defaults:
            if is_mutable_default(d):
                self.add("mutable-default", d,
                         "mutable default argument is shared between calls", "error")
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_ExceptHandler(self, node: ast.ExceptHandler):
        if node.type is None:
            self.add("bare-except", node,
                     "bare except also catches KeyboardInterrupt and SystemExit")
        elif (
            isinstance(node.type, ast.Name)
            and node.type.id in {"Exception", "BaseException"}
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Pass)
        ):
            self.add("swallowed-exception", node, "exception is caught and ignored")
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare):
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            if isinstance(op, (ast.Eq, ast.NotEq)) and (_is_none(left) or _is_none(right)):
                self.add("eq-none", node, "compare to None with 'is' / 'is not'")
            if isinstance(op, (ast.Is, ast.IsNot)) and (_is_literal(left) or _is_literal(right)):
                self.add("is-literal", node,
                         "'is' compares identity, not value; use '==' for literals", "error")
            if not isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)) and ast.dump(
                left
            ) == ast.dump(right):
                self.add("self-compare", node, "expression is compared with itself")
            left = right
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert):
        if isinstance(node.test, ast.Tuple) and node.test.elts:
            self.add("assert-tuple", node, "assert on a non-empty tuple is always true", "error")
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict):
        seen = set()
        for key in node.keys:
            if isinstance(key, ast.Constant):
                marker = (type(key.value).__name__, key.value)
                if marker in seen:
                    self.add("duplicate-dict-key", key,
                             f"key {key.value!r} appears twice; the first value is lost")
                seen.add(marker)
        self.generic_visit(node)

    def visit_For(self, node: ast.For):
        stop = overrun_stop(node)
        if stop is not None:
            self.add("index-overrun", stop,
                     "loop runs past the end of the sequence it indexes", "error")
        self.generic_visit(node)


def scan_source(source: str, file: str = "<string>") -> list[Finding]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [Finding("syntax-error", file, exc.lineno or 0, str(exc.msg), "error")]
    visitor = _Visitor(file)
    visitor.visit(tree)
    return sorted(visitor.out, key=lambda f: (f.file, f.line, f.rule))


def scan_repo(root: str | Path) -> list[Finding]:
    root = Path(root).resolve()
    out: list[Finding] = []
    for path in iter_files(root, ".py"):
        rel = path.relative_to(root)
        if is_test_file(rel):
            continue
        out += scan_source(path.read_text(encoding="utf-8", errors="replace"), str(rel))
    return out
