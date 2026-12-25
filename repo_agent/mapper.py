"""Static code map: modules, symbols and internal dependencies.

Python is parsed with the standard ``ast`` module. Java is parsed with
``javalang`` (structure only: classes, methods, and which project classes
each class refers to).
"""
from __future__ import annotations

import ast
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

SKIP_DIRS = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__", "build",
    "dist", ".tox", ".mypy_cache", ".pytest_cache", "target", "site-packages",
}


@dataclass
class Symbol:
    name: str
    kind: str  # function | class | method
    file: str
    lineno: int
    end_lineno: int
    params: list[dict] = field(default_factory=list)
    returns: str | None = None
    doc: str | None = None
    calls: list[str] = field(default_factory=list)
    parent: str | None = None


@dataclass
class Module:
    path: str
    name: str
    imports: list[str]
    symbols: list[Symbol]


@dataclass
class RepoMap:
    root: str
    language: str
    modules: list[Module]
    deps: dict[str, list[str]]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def summary(self) -> dict:
        syms = [s for m in self.modules for s in m.symbols]
        return {
            "language": self.language,
            "modules": len(self.modules),
            "classes": sum(s.kind == "class" for s in syms),
            "functions": sum(s.kind == "function" for s in syms),
            "methods": sum(s.kind == "method" for s in syms),
            "internal_dependency_edges": sum(len(v) for v in self.deps.values()),
        }


def iter_files(root: str | Path, suffix: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        )
        for name in sorted(filenames):
            if name.endswith(suffix):
                yield Path(dirpath) / name


def is_test_file(path: Path) -> bool:
    name = path.name
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or "tests" in path.parts
        or "test" in path.parts
    )


def module_name(root: Path, path: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[dict]:
    a = fn.args
    positional = a.posonlyargs + a.args
    n_def = len(a.defaults)
    out = []
    for i, arg in enumerate(positional):
        d_idx = i - (len(positional) - n_def)
        default = a.defaults[d_idx] if d_idx >= 0 else None
        out.append(_param(arg, default, "positional"))
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        out.append(_param(arg, default, "keyword"))
    if a.vararg:
        out.append({"name": a.vararg.arg, "annotation": None, "default": None, "kind": "vararg"})
    if a.kwarg:
        out.append({"name": a.kwarg.arg, "annotation": None, "default": None, "kind": "kwarg"})
    return out


def _param(arg: ast.arg, default: ast.AST | None, kind: str) -> dict:
    return {
        "name": arg.arg,
        "annotation": ast.unparse(arg.annotation) if arg.annotation else None,
        "default": ast.unparse(default) if default is not None else None,
        "kind": kind,
    }


def _function_symbol(fn, rel: str, kind: str, parent: str | None) -> Symbol:
    calls = sorted(
        {
            name
            for node in ast.walk(fn)
            if isinstance(node, ast.Call) and (name := _call_name(node.func))
        }
    )
    return Symbol(
        name=fn.name,
        kind=kind,
        file=rel,
        lineno=fn.lineno,
        end_lineno=fn.end_lineno or fn.lineno,
        params=_params(fn),
        returns=ast.unparse(fn.returns) if fn.returns else None,
        doc=(ast.get_docstring(fn) or None),
        calls=calls,
        parent=parent,
    )


def map_python(root: str | Path, include_tests: bool = False) -> RepoMap:
    root = Path(root).resolve()
    modules: list[Module] = []
    for path in iter_files(root, ".py"):
        if not include_tests and is_test_file(path.relative_to(root)):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        rel = str(path.relative_to(root))
        imports: list[str] = []
        symbols: list[Symbol] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = "." * node.level + (node.module or "")
                imports.append(base)
                sep = "" if base.endswith(".") or not base else "."
                imports += [f"{base}{sep}{a.name}" for a in node.names if a.name != "*"]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(_function_symbol(node, rel, "function", None))
            elif isinstance(node, ast.ClassDef):
                symbols.append(
                    Symbol(
                        name=node.name, kind="class", file=rel, lineno=node.lineno,
                        end_lineno=node.end_lineno or node.lineno,
                        doc=ast.get_docstring(node) or None,
                    )
                )
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(_function_symbol(sub, rel, "method", node.name))
        modules.append(Module(rel, module_name(root, path), imports, symbols))

    names = {m.name for m in modules if m.name}
    deps: dict[str, list[str]] = {}
    for m in modules:
        found = set()
        pkg = m.name.rsplit(".", 1)[0] if "." in m.name else ""
        for imp in m.imports:
            if imp.startswith("."):
                level = len(imp) - len(imp.lstrip("."))
                base_parts = m.name.split(".")[: max(0, len(m.name.split(".")) - level)]
                target = ".".join(base_parts + ([imp.lstrip(".")] if imp.lstrip(".") else []))
            else:
                target = imp
            for cand in (target, f"{pkg}.{target}" if pkg else target):
                prefixes = [n for n in names if n == cand or cand.startswith(n + ".")]
                hit = max(prefixes, key=len, default=None)  # the most specific module
                if hit and hit != m.name:
                    found.add(hit)
        deps[m.name] = sorted(found)
    return RepoMap(str(root), "python", modules, deps)


def map_java(root: str | Path) -> RepoMap:
    import javalang

    root = Path(root).resolve()
    modules: list[Module] = []
    class_refs: dict[str, set[str]] = {}
    simple_to_fq: dict[str, str] = {}
    for path in iter_files(root, ".java"):
        try:
            tree = javalang.parse.parse(path.read_text(encoding="utf-8", errors="replace"))
        except Exception:  # javalang raises several parser error types
            continue
        rel = str(path.relative_to(root))
        package = tree.package.name if tree.package else ""
        imports = [imp.path for imp in tree.imports]
        symbols: list[Symbol] = []
        decl_types = (
            javalang.tree.ClassDeclaration,
            javalang.tree.InterfaceDeclaration,
            javalang.tree.EnumDeclaration,
        )
        for _, node in tree:
            if not isinstance(node, decl_types):
                continue
            fq = f"{package}.{node.name}" if package else node.name
            simple_to_fq[node.name] = fq
            line = node.position.line if node.position else 0
            symbols.append(Symbol(node.name, "class", rel, line, line, doc=node.documentation))
            for method in getattr(node, "methods", []):
                mline = method.position.line if method.position else line
                symbols.append(
                    Symbol(
                        name=method.name, kind="method", file=rel, lineno=mline,
                        end_lineno=mline,
                        params=[
                            {"name": p.name, "annotation": p.type.name, "default": None,
                             "kind": "positional"}
                            for p in method.parameters
                        ],
                        returns=method.return_type.name if method.return_type else "void",
                        parent=node.name,
                    )
                )
            refs = {
                t.name for _, t in node.filter(javalang.tree.ReferenceType)
            }
            if getattr(node, "extends", None) is not None:
                ext = node.extends if isinstance(node.extends, list) else [node.extends]
                refs |= {e.name for e in ext}
            for impl in getattr(node, "implements", None) or []:
                refs.add(impl.name)
            class_refs[fq] = refs
        modules.append(Module(rel, f"{package}.{path.stem}" if package else path.stem,
                              imports, symbols))
    deps = {
        fq: sorted(simple_to_fq[r] for r in refs if r in simple_to_fq and simple_to_fq[r] != fq)
        for fq, refs in class_refs.items()
    }
    return RepoMap(str(root), "java", modules, deps)


def detect_language(root: str | Path) -> str:
    py = sum(1 for _ in iter_files(root, ".py"))
    java = sum(1 for _ in iter_files(root, ".java"))
    return "java" if java > py else "python"


def map_repo(root: str | Path) -> RepoMap:
    return map_java(root) if detect_language(root) == "java" else map_python(root)
