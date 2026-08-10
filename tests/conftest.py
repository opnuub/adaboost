from __future__ import annotations

import json
import os
import secrets
import stat
import sys
from pathlib import Path

import pytest

from owned_cleanup import capture_identity_at, quarantine_remove_at


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "runs"
CONTROL_PREFIX = ".test-control-"
CONTROL_ENVIRONMENT = "BUDOUX_TEST_CONTROL_DIR"
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _read_owned_marker(root_fd: int, *, description: str) -> bytes:
    descriptor = os.open(
        "OWNERSHIP.json",
        os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
        dir_fd=root_fd,
    )
    try:
        observed = os.fstat(descriptor)
        if (
            not stat.S_ISREG(observed.st_mode)
            or observed.st_uid != os.getuid()
            or stat.S_IMODE(observed.st_mode) != 0o600
            or observed.st_size > 64 * 1024
        ):
            raise AssertionError(f"{description} marker has unsafe metadata")
        pieces: list[bytes] = []
        remaining = observed.st_size
        while remaining:
            block = os.read(descriptor, min(remaining, 64 * 1024))
            if not block:
                raise AssertionError(f"{description} marker was truncated")
            pieces.append(block)
            remaining -= len(block)
        return b"".join(pieces)
    finally:
        os.close(descriptor)


def _validate_test_control(config: pytest.Config) -> None:
    raw = os.environ.get(CONTROL_ENVIRONMENT)
    if not raw:
        raise pytest.UsageError(
            "tests must be launched through tests/run_tests.py so every "
            "cache and temporary path is marker-owned"
        )
    root = Path(os.path.abspath(raw))
    nonce = root.name.removeprefix(CONTROL_PREFIX)
    if (
        root.parent != RUNS_ROOT
        or not root.name.startswith(CONTROL_PREFIX)
        or len(nonce) != 24
        or any(character not in "0123456789abcdef" for character in nonce)
    ):
        raise pytest.UsageError("pytest test-control path is invalid")
    observed = os.lstat(root)
    if (
        stat.S_ISLNK(observed.st_mode)
        or not stat.S_ISDIR(observed.st_mode)
        or observed.st_uid != os.getuid()
        or stat.S_IMODE(observed.st_mode) != 0o700
    ):
        raise pytest.UsageError("pytest test-control root has unsafe metadata")
    root_fd = os.open(
        root,
        os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
    )
    try:
        marker = {
            "schema_version": 1,
            "kind": "pytest_test_control",
            "nonce": nonce,
            "uid": os.getuid(),
            "resolved_target": str(root),
        }
        if _read_owned_marker(
            root_fd,
            description="pytest test-control",
        ) != _canonical_json(marker):
            raise pytest.UsageError(
                "pytest test-control ownership marker changed"
            )
        expected_directories = {
            "ccache": Path(os.environ.get("CCACHE_DIR", "")),
            "cuda-cache": Path(os.environ.get("CUDA_CACHE_PATH", "")),
            "pytest-cache": Path(config.getini("cache_dir")),
            "pytest-temp": Path(config.option.basetemp),
            "pytest-debug": Path(
                os.environ.get("PYTEST_DEBUG_TEMPROOT", "")
            ),
            "tmp": Path(os.environ.get("TMPDIR", "")),
            "cache": Path(os.environ.get("XDG_CACHE_HOME", "")),
            "pycache": Path(os.environ.get("PYTHONPYCACHEPREFIX", "")),
            "jax-cache": Path(os.environ.get("JAX_CACHE_DIR", "")),
            "jax-compilation-cache": Path(
                os.environ.get("JAX_COMPILATION_CACHE_DIR", "")
            ),
            "matplotlib": Path(os.environ.get("MPLCONFIGDIR", "")),
            "numba-cache": Path(os.environ.get("NUMBA_CACHE_DIR", "")),
            "pip-cache": Path(os.environ.get("PIP_CACHE_DIR", "")),
        }
        if (
            Path(os.environ.get("TEMP", "")) != expected_directories["tmp"]
            or Path(os.environ.get("TMP", "")) != expected_directories["tmp"]
        ):
            raise pytest.UsageError(
                "pytest temporary environment is not contained"
            )
        for name, configured_path in expected_directories.items():
            expected = root / name
            if Path(os.path.abspath(configured_path)) != expected:
                raise pytest.UsageError(
                    f"pytest {name} path is outside its test-control root"
                )
            child = os.stat(
                name,
                dir_fd=root_fd,
                follow_symlinks=False,
            )
            if (
                stat.S_ISLNK(child.st_mode)
                or not stat.S_ISDIR(child.st_mode)
                or child.st_uid != os.getuid()
                or stat.S_IMODE(child.st_mode) != 0o700
            ):
                raise pytest.UsageError(
                    f"pytest {name} directory has unsafe metadata"
                )
    finally:
        os.close(root_fd)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-manual",
        action="store_true",
        default=False,
        help="run opt-in slow or process-disruption manual tests",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "manual: opt-in slow or process-disruption test (requires --run-manual)",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--run-manual"):
        return
    skipped = pytest.mark.skip(reason="manual test; pass --run-manual to run")
    for item in items:
        if "manual" in item.keywords:
            item.add_marker(skipped)


def pytest_sessionstart(session: pytest.Session) -> None:
    if Path(sys.prefix).name != "ada":
        raise pytest.UsageError("tests must run in the existing ada conda environment")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise pytest.UsageError("PYTHONDONTWRITEBYTECODE=1 is required")
    _validate_test_control(session.config)


@pytest.fixture
def demo_workspace() -> Path:
    nonce = secrets.token_hex(12)
    root = RUNS_ROOT / f".test-session-{nonce}"
    runs_fd = os.open(
        RUNS_ROOT,
        os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
    )
    os.mkdir(root.name, mode=0o700, dir_fd=runs_fd)
    identity = capture_identity_at(
        runs_fd,
        root.name,
        description="test demo workspace",
    )
    marker = {
        "schema_version": 1,
        "kind": "test_demo_workspace",
        "nonce": nonce,
        "uid": os.getuid(),
        "resolved_target": str(root.resolve()),
    }
    marker_path = root / "OWNERSHIP.json"
    marker_path.write_bytes(_canonical_json(marker))
    os.chmod(marker_path, 0o600)
    try:
        yield root
    finally:
        def validate_workspace(descriptor: int) -> None:
            observed = os.fstat(descriptor)
            if (
                not identity.matches(observed)
                or stat.S_IMODE(observed.st_mode) != 0o700
                or _read_owned_marker(
                    descriptor,
                    description="test demo workspace",
                )
                != _canonical_json(marker)
            ):
                raise AssertionError("test workspace ownership changed")

        try:
            quarantine_remove_at(
                runs_fd,
                root.name,
                identity,
                description="test demo workspace",
                validate_opened=validate_workspace,
            )
        finally:
            os.close(runs_fd)
