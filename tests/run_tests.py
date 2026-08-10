"""Create one owned test-control root, run pytest, then remove it safely."""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import stat
import subprocess
import sys
from typing import Sequence


sys.dont_write_bytecode = True

from owned_cleanup import capture_identity_at, quarantine_remove_at


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "runs"
CONTROL_PREFIX = ".test-control-"
CONTROL_ENVIRONMENT = "BUDOUX_TEST_CONTROL_DIR"
THREAD_ENVIRONMENT = (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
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


def _write_marker(root_fd: int, marker: dict[str, object]) -> None:
    descriptor = os.open(
        "OWNERSHIP.json",
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | _O_NOFOLLOW
        | _O_CLOEXEC,
        0o600,
        dir_fd=root_fd,
    )
    try:
        payload = _canonical_json(marker)
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("test-control marker write made no progress")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.fsync(root_fd)


def _read_marker(root_fd: int) -> bytes:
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
            raise AssertionError("test-control ownership marker is unsafe")
        pieces: list[bytes] = []
        remaining = observed.st_size
        while remaining:
            block = os.read(descriptor, min(remaining, 64 * 1024))
            if not block:
                raise AssertionError("test-control ownership marker was truncated")
            pieces.append(block)
            remaining -= len(block)
        return b"".join(pieces)
    finally:
        os.close(descriptor)


def _child_environment(root: Path) -> dict[str, str]:
    environment = dict(os.environ)
    if environment.get(CONTROL_ENVIRONMENT):
        raise RuntimeError(
            f"{CONTROL_ENVIRONMENT} is already set; refusing to adopt it"
        )
    pytest_cache = root / "pytest-cache"
    pytest_temp = root / "pytest-temp"
    temporary = root / "tmp"
    cache = root / "cache"
    pycache = root / "pycache"
    jax_cache = root / "jax-cache"
    jax_compilation_cache = root / "jax-compilation-cache"
    environment.update(
        {
            "CCACHE_DIR": str(root / "ccache"),
            CONTROL_ENVIRONMENT: str(root),
            "CUDA_CACHE_PATH": str(root / "cuda-cache"),
            "JAX_CACHE_DIR": str(jax_cache),
            "JAX_COMPILATION_CACHE_DIR": str(jax_compilation_cache),
            "JAX_ENABLE_X64": "0",
            "JAX_PLATFORM_NAME": "cpu",
            "JAX_PLATFORMS": "cpu",
            "MPLCONFIGDIR": str(root / "matplotlib"),
            "NUMBA_CACHE_DIR": str(root / "numba-cache"),
            "PIP_CACHE_DIR": str(root / "pip-cache"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONPYCACHEPREFIX": str(pycache),
            "PYTEST_DEBUG_TEMPROOT": str(root / "pytest-debug"),
            "PYTEST_ADDOPTS": (
                f"-o cache_dir={pytest_cache} --basetemp={pytest_temp}"
            ),
            "TEMP": str(temporary),
            "TMP": str(temporary),
            "TMPDIR": str(temporary),
            "XDG_CACHE_HOME": str(cache),
            "XLA_FLAGS": (
                "--xla_cpu_multi_thread_eigen=false "
                "intra_op_parallelism_threads=1"
            ),
        }
    )
    for key in THREAD_ENVIRONMENT:
        environment[key] = "1"
    return environment


def run_pytest(arguments: Sequence[str]) -> int:
    if Path(sys.prefix).name != "ada":
        raise RuntimeError("tests must run in the existing ada conda environment")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise RuntimeError("PYTHONDONTWRITEBYTECODE=1 is required")
    runs_fd = os.open(
        RUNS_ROOT,
        os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
    )
    nonce = secrets.token_hex(12)
    name = f"{CONTROL_PREFIX}{nonce}"
    root = RUNS_ROOT / name
    marker = {
        "schema_version": 1,
        "kind": "pytest_test_control",
        "nonce": nonce,
        "uid": os.getuid(),
        "resolved_target": str(root),
    }
    root_fd: int | None = None
    result = 1
    try:
        os.mkdir(name, mode=0o700, dir_fd=runs_fd)
        root_fd = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=runs_fd,
        )
        identity = capture_identity_at(
            runs_fd,
            name,
            description="pytest test-control root",
        )
        for child in (
            "pytest-cache",
            "pytest-temp",
            "tmp",
            "cache",
            "pycache",
            "jax-cache",
            "jax-compilation-cache",
            "ccache",
            "cuda-cache",
            "matplotlib",
            "numba-cache",
            "pip-cache",
            "pytest-debug",
        ):
            os.mkdir(child, mode=0o700, dir_fd=root_fd)
        _write_marker(root_fd, marker)
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", *arguments],
            cwd=PROJECT_ROOT,
            env=_child_environment(root),
            stdin=None,
            check=False,
        )
        result = completed.returncode

        def validate_control(descriptor: int) -> None:
            observed = os.fstat(descriptor)
            if (
                not identity.matches(observed)
                or stat.S_IMODE(observed.st_mode) != 0o700
                or _read_marker(descriptor) != _canonical_json(marker)
            ):
                raise AssertionError(
                    "pytest test-control ownership changed before cleanup"
                )

        quarantine_remove_at(
            runs_fd,
            name,
            identity,
            description="pytest test-control root",
            validate_opened=validate_control,
        )
        return result
    except BaseException as exc:
        print(f"test-control runner failed: {exc}", file=sys.stderr)
        return result if result != 0 else 1
    finally:
        if root_fd is not None:
            os.close(root_fd)
        os.close(runs_fd)


def main() -> int:
    return run_pytest(tuple(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
