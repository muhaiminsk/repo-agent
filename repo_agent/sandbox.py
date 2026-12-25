"""Run target code and tests in a child process with a stripped environment.

The child gets no inherited environment variables (so no tokens or proxies),
a CPU-time limit, a memory limit and a wall-clock timeout. This limits
accidents; it is not a security boundary against hostile code, because the
network and filesystem are not isolated. Run the agent inside a container or
VM when the repository is not trusted.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

COPY_IGNORE = shutil.ignore_patterns(
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", "*.pyc"
)


@dataclass
class Failure:
    nodeid: str
    kind: str  # failure | error
    message: str
    text: str


@dataclass
class TestRun:
    total: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    failures: list[Failure] = field(default_factory=list)
    returncode: int = 0
    timed_out: bool = False
    duration: float = 0.0
    output_tail: str = ""

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.failed == 0 and self.errors == 0 and self.total > 0


def _limits():  # pragma: no cover - runs in the child process
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    except (ImportError, ValueError, OSError):
        pass


def clean_env(pythonpath: list[str], home: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": home,
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(pythonpath),
    }


def default_pythonpath(repo: str | Path) -> list[str]:
    repo = Path(repo)
    paths = [str(repo)]
    if (repo / "src").is_dir():
        paths.insert(0, str(repo / "src"))
    return paths


def run_python(args: list[str], cwd: str | Path, timeout: float = 60,
               pythonpath: list[str] | None = None):
    """Run ``python <args>``; returns (returncode, stdout, stderr, timed_out)."""
    with tempfile.TemporaryDirectory() as home:
        env = clean_env(pythonpath or default_pythonpath(cwd), home)
        try:
            proc = subprocess.run(
                [sys.executable, *args], cwd=str(cwd), env=env, capture_output=True,
                text=True, timeout=timeout,
                preexec_fn=_limits if os.name == "posix" else None,
            )
            return proc.returncode, proc.stdout, proc.stderr, False
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return -1, out, "timeout", True


def run_pytest(cwd: str | Path, test_paths: list[str], timeout: float = 120,
               pythonpath: list[str] | None = None) -> TestRun:
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "junit.xml"
        rc, out, err, timed_out = run_python(
            ["-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", "--no-header",
             f"--rootdir={cwd}", f"--junitxml={xml_path}", "-o", "junit_family=xunit1", *test_paths],
            cwd, timeout, pythonpath,
        )
        run = TestRun(returncode=rc, timed_out=timed_out, duration=time.time() - start,
                      output_tail=(out + err)[-2000:])
        if xml_path.exists():
            _parse_junit(xml_path, run)
        return run


def _parse_junit(xml_path: Path, run: TestRun) -> None:
    root = ET.parse(xml_path).getroot()
    for case in root.iter("testcase"):
        run.total += 1
        # Tests outside the rootdir (the generated ones) have no classname; use the file stem.
        owner = case.get("classname") or Path(case.get("file", "")).stem
        nodeid = f"{owner}::{case.get('name', '')}"
        failure, error, skipped = case.find("failure"), case.find("error"), case.find("skipped")
        if failure is not None:
            run.failed += 1
            run.failures.append(
                Failure(nodeid, "failure", failure.get("message", ""), failure.text or "")
            )
        elif error is not None:
            run.errors += 1
            run.failures.append(Failure(nodeid, "error", error.get("message", ""), error.text or ""))
        elif skipped is not None:
            run.skipped += 1
        else:
            run.passed += 1


def copy_repo(repo: str | Path, dest: str | Path) -> Path:
    dest = Path(dest)
    shutil.copytree(repo, dest, ignore=COPY_IGNORE, dirs_exist_ok=True)
    return dest
