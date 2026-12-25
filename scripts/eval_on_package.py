"""Mutation-score the generated tests on an installed pure-Python package.

    python scripts/eval_on_package.py humanize --out out/humanize

The package is copied to a scratch folder first, so nothing installed is touched.
"""
import argparse
import importlib
import shutil
import tempfile
from pathlib import Path

from repo_agent import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package")
    parser.add_argument("--out", default="out/package-eval")
    args = parser.parse_args()
    src = Path(importlib.import_module(args.package).__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        shutil.copytree(src, repo / args.package,
                        ignore=shutil.ignore_patterns("__pycache__", "locale", "tests"))
        print(evaluate.as_markdown(evaluate.mutation_eval(repo, args.out)))


if __name__ == "__main__":
    main()
