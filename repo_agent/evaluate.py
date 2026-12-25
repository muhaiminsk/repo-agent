"""Mutation-score evaluation of the generated tests.

For every module that got characterization tests, plant one small bug at a
time and check whether the generated tests notice. The score is reported
twice: over mutants inside functions the tests cover (how sharp the tests
are) and over all mutants (how much of the code the tests reach).
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

from . import sandbox
from .mapper import map_python
from .mutate import mutants
from .testgen import characterize


def mutation_eval(repo: str | Path, out_dir: str | Path, limit_per_module: int = 80) -> dict:
    repo = Path(repo).resolve()
    out_dir = Path(out_dir)
    tests_dir = out_dir / "tests_generated"
    repo_map = map_python(repo)
    char = characterize(repo, repo_map, tests_dir)
    covered = char.covered_functions()
    files_by_module: dict[str, list[str]] = {}
    for path in char.value_files + char.crash_files:
        stem = Path(path).stem.removeprefix("test_char_").removesuffix("_crashes")
        files_by_module.setdefault(stem, []).append(path)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        copy = sandbox.copy_repo(repo, Path(tmp) / "repo")
        for mod in repo_map.modules:
            test_files = files_by_module.get(mod.name.replace(".", "_"))
            if not test_files:
                continue
            target = copy / mod.path
            original = target.read_text()
            for m in mutants(original, limit_per_module):
                target.write_text(m.source)
                run = sandbox.run_pytest(copy, test_files, timeout=30)
                killed = run.timed_out or run.failed > 0 or run.errors > 0 or run.total == 0
                rows.append({
                    "module": mod.name, "function": m.function, "operator": m.operator,
                    "line": m.line, "killed": killed,
                    "covered": f"{mod.name}.{m.function}" in covered,
                })
            target.write_text(original)

    def score(items):
        return round(100 * sum(r["killed"] for r in items) / len(items), 1) if items else None

    cov_rows = [r for r in rows if r["covered"]]
    by_op = {}
    for op in sorted({r["operator"] for r in rows}):
        sub = [r for r in cov_rows if r["operator"] == op]
        by_op[op] = {"mutants": len(sub), "killed": sum(r["killed"] for r in sub),
                     "score": score(sub)}
    result = {
        "repo": str(repo),
        "functions_total": sum(s.kind == "function" for m in repo_map.modules for s in m.symbols),
        "functions_with_tests": len(covered),
        "tests_generated": len(char.cases),
        "skip_reasons": dict(Counter(char.skipped.values()).most_common()),
        "mutants_total": len(rows),
        "mutants_in_covered_functions": len(cov_rows),
        "score_covered": score(cov_rows),
        "score_all": score(rows),
        "by_operator": by_op,
        "survivors": [r for r in cov_rows if not r["killed"]][:40],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mutation_eval.json").write_text(json.dumps(result, indent=2))
    return result


def as_markdown(result: dict) -> str:
    lines = [
        "| Measure | Value |", "| --- | --- |",
        f"| Top-level functions | {result['functions_total']} |",
        f"| Functions that got tests | {result['functions_with_tests']} |",
        f"| Tests generated | {result['tests_generated']} |",
        f"| Mutants planted | {result['mutants_total']} |",
        f"| Mutants in tested functions | {result['mutants_in_covered_functions']} |",
        f"| Caught, tested functions | {result['score_covered']}% |",
        f"| Caught, all mutants | {result['score_all']}% |",
        "",
        "| Mutation operator | Mutants | Caught | Score |", "| --- | --- | --- | --- |",
    ]
    for op, row in result["by_operator"].items():
        lines.append(f"| {op} | {row['mutants']} | {row['killed']} | {row['score']}% |")
    return "\n".join(lines)
