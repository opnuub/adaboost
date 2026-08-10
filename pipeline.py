#!/usr/bin/env python3
"""Standard-library-only public launcher for the BudouX pipeline."""

from __future__ import annotations

import os
import sys
import argparse
import errno
import fcntl
import importlib
import json
import math
import re
import resource
import secrets
import shlex
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn


# This is established before any product or numerical-runtime import.  All
# imports above are launcher-only standard-library modules.
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

_RUNS_ROOT = Path(os.path.abspath(Path(__file__).parent / "runs"))
_TOP_LEVEL_KEYS = {
    "schema_version",
    "source",
    "output",
    "preparation",
    "training",
    "resources",
}
_CACHE_ENV_KEYS = (
    "CCACHE_DIR",
    "CUDA_CACHE_PATH",
    "JAX_CACHE_DIR",
    "JAX_COMPILATION_CACHE_DIR",
    "MPLCONFIGDIR",
    "NUMBA_CACHE_DIR",
    "PIP_CACHE_DIR",
    "PYTHONPYCACHEPREFIX",
    "PYTEST_DEBUG_TEMPROOT",
    "TMP",
    "TEMP",
    "TMPDIR",
    "XDG_CACHE_HOME",
)
_THREAD_ENV_KEYS = (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_MAX_OWNERSHIP_BYTES = 64 * 1024
_OWNED_NAME = re.compile(r"^\.(invoke|stage)-(.+)-([0-9a-f]{32})$")
_OWNED_COMMANDS = {
    "invoke": frozenset({"train", "resume", "verify", "benchmark"}),
    "stage": frozenset({"train", "benchmark"}),
}
_BOOTSTRAP_RSS_INTERVAL_SECONDS = 0.1
# One hour of nonfinal 10 Hz samples plus one reserved final sample.  Normal
# bootstrap takes seconds; exhausting this bound is an instrumentation failure.
_BOOTSTRAP_RSS_MAX_SAMPLES = 36_002


class _BootstrapFailure(Exception):
    def __init__(self, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class _DuplicateKey(ValueError):
    pass


class _BootstrapRssSampler:
    """Standard-library RSS sampling before product modules may be imported."""

    def __init__(
        self,
        *,
        interval_seconds: float = _BOOTSTRAP_RSS_INTERVAL_SECONDS,
        max_samples: int = _BOOTSTRAP_RSS_MAX_SAMPLES,
    ) -> None:
        if not (0 < interval_seconds <= 1.0):
            raise ValueError(
                "bootstrap RSS sampling interval must be in (0, 1]"
            )
        if type(max_samples) is not int or max_samples < 2:
            raise ValueError(
                "bootstrap RSS sample capacity must be at least 2"
            )
        self._interval = interval_seconds
        self._max_samples = max_samples
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[int, int, int, bool]] = []
        self._error: BaseException | None = None
        self._handed_off = False
        self._closed = False

    def _sample(self, *, final: bool) -> None:
        raw_rss = int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
        if raw_rss < 0:
            raise _BootstrapFailure(
                "bootstrap RSS sampler observed a negative high-water value",
                exit_code=5,
            )
        sample = (
            os.getpid(),
            raw_rss,
            time.monotonic_ns(),
            final,
        )
        with self._lock:
            limit = self._max_samples if final else self._max_samples - 1
            if len(self._samples) >= limit:
                raise _BootstrapFailure(
                    "bootstrap RSS sampler exhausted its bounded sample "
                    "capacity",
                    exit_code=5,
                )
            self._samples.append(sample)

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._interval):
                self._sample(final=False)
        except BaseException as exc:
            self._error = exc
            self._stop.set()

    def start(self) -> "_BootstrapRssSampler":
        if self._thread is not None or self._closed or self._handed_off:
            raise RuntimeError("bootstrap RSS sampler was already used")
        self._sample(final=False)
        try:
            thread = threading.Thread(
                target=self._run,
                name="bootstrap-rss-reporter",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        except BaseException as exc:
            self._thread = None
            final_error: BaseException | None = None
            try:
                self._sample(final=True)
            except BaseException as final_exc:
                final_error = final_exc
            self._closed = True
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                if final_error is not None:
                    exc.add_note(
                        "final bootstrap RSS sample after thread startup "
                        f"failure also failed: {type(final_error).__name__}: "
                        f"{final_error}"
                    )
                raise
            failure = _BootstrapFailure(
                "cannot start the bootstrap RSS sampler",
                exit_code=5,
            )
            if final_error is not None:
                failure.add_note(
                    "final bootstrap RSS sample after thread startup "
                    f"failure also failed: {type(final_error).__name__}: "
                    f"{final_error}"
                )
            raise failure from exc
        return self

    def _stop_thread(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=max(2.0, self._interval * 2))
        if thread.is_alive():
            raise _BootstrapFailure(
                "bootstrap RSS sampler did not stop",
                exit_code=5,
            )
        self._thread = None
        if self._error is not None:
            raise _BootstrapFailure(
                "bootstrap RSS sampler failed",
                exit_code=5,
            ) from self._error

    def handoff(self) -> tuple[tuple[int, int, int, bool], ...]:
        """Stop without a final sample so the runtime reporter can continue."""

        if self._handed_off or self._closed:
            raise RuntimeError("bootstrap RSS sampler was already finalized")
        self._stop_thread()
        with self._lock:
            samples = tuple(self._samples)
        if not samples:
            raise _BootstrapFailure(
                "bootstrap RSS sampler produced no samples",
                exit_code=5,
            )
        self._handed_off = True
        return samples

    def close(self) -> None:
        if self._handed_off or self._closed:
            return
        primary: BaseException | None = None
        try:
            self._stop_thread()
        except BaseException as exc:
            primary = exc
        try:
            self._sample(final=True)
        except BaseException as exc:
            if primary is None:
                primary = exc
            else:
                primary.add_note(
                    "final bootstrap RSS sample also failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        self._closed = True
        if primary is not None:
            raise primary


def _duplicate_rejector(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"nonfinite JSON number {value!r} is forbidden")


def _check_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise _BootstrapFailure(f"configuration contains a nonfinite number at {path}")
    if isinstance(value, str):
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise _BootstrapFailure(
                f"configuration contains an invalid Unicode scalar value at {path}"
            ) from exc
    if isinstance(value, dict):
        for key, child in value.items():
            _check_finite(key, f"{path}.<key>")
            _check_finite(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _check_finite(child, f"{path}[{index}]")


def _read_bootstrap_config(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise _BootstrapFailure(f"cannot read configuration {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _BootstrapFailure(f"configuration is not strict UTF-8: {exc}") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_duplicate_rejector,
            parse_constant=_reject_constant,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise _BootstrapFailure(f"invalid configuration JSON: {exc}") from exc
    _check_finite(value)
    if not isinstance(value, dict):
        raise _BootstrapFailure("configuration must be a JSON object")
    missing = sorted(_TOP_LEVEL_KEYS - set(value))
    unknown = sorted(set(value) - _TOP_LEVEL_KEYS)
    if missing:
        raise _BootstrapFailure(f"configuration is missing required fields: {', '.join(missing)}")
    if unknown:
        raise _BootstrapFailure(f"configuration contains unknown fields: {', '.join(unknown)}")
    if (
        type(value["schema_version"]) is not int
        or value["schema_version"] not in {1, 2}
    ):
        raise _BootstrapFailure(
            "schema_version must be the integer 1 or 2"
        )
    output = value["output"]
    if not isinstance(output, dict):
        raise _BootstrapFailure("output must be a JSON object")
    if set(output) != {"run_dir", "model_scale"}:
        raise _BootstrapFailure("output must contain exactly run_dir and model_scale")
    run_dir = output["run_dir"]
    if not isinstance(run_dir, str) or not run_dir or "\x00" in run_dir:
        raise _BootstrapFailure("output.run_dir must be a nonempty path string")
    return value


def _absolute(path: os.PathLike[str] | str, *, base: Path | None = None) -> Path:
    raw = os.fspath(path)
    if "\x00" in raw:
        raise _BootstrapFailure("path contains a NUL byte")
    if not os.path.isabs(raw):
        raw = os.path.join(os.fspath(base or Path.cwd()), raw)
    return Path(os.path.abspath(raw))


def _same_object(left: os.stat_result, right: os.stat_result) -> bool:
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


def _open_child_directory(parent_fd: int, name: str, *, display: Path) -> int:
    """Open one child relative to a trusted parent and bind it to its inode."""

    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot inspect run path component {display}: {exc}"
        ) from exc
    if stat.S_ISLNK(before.st_mode):
        raise _BootstrapFailure(f"run path contains a symlink: {display}")
    if not stat.S_ISDIR(before.st_mode):
        raise _BootstrapFailure(f"run path component is not a directory: {display}")
    try:
        child_fd = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot safely open run path component {display}: {exc}"
        ) from exc
    try:
        opened = os.fstat(child_fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or not _same_object(before, opened)
            or not _same_object(opened, after)
        ):
            raise _BootstrapFailure(
                f"run path component changed while it was opened: {display}"
            )
    except BaseException:
        os.close(child_fd)
        raise
    return child_fd


def _open_absolute_directory(path: Path) -> int:
    """Walk an absolute directory from an already-open filesystem root."""

    absolute = _absolute(path)
    flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC
    try:
        current_fd = os.open(os.path.abspath(os.sep), flags)
    except OSError as exc:
        raise _BootstrapFailure(f"cannot open the filesystem root: {exc}") from exc
    try:
        if not stat.S_ISDIR(os.fstat(current_fd).st_mode):
            raise _BootstrapFailure("filesystem root is not a directory")
        current_path = Path(os.path.abspath(os.sep))
        for component in absolute.parts[1:]:
            current_path = current_path / component
            child_fd = _open_child_directory(
                current_fd,
                component,
                display=current_path,
            )
            os.close(current_fd)
            current_fd = child_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _open_runs_directory(path: Path) -> int:
    """Open an existing directory beneath the anchored RUNS_ROOT."""

    directory = _absolute(path)
    try:
        contained = os.path.commonpath(
            (str(_RUNS_ROOT), str(directory))
        ) == str(_RUNS_ROOT)
    except ValueError as exc:
        raise _BootstrapFailure(
            "run directory is on a different volume from the runs root"
        ) from exc
    if not contained:
        raise _BootstrapFailure(
            f"run directory must be contained by {_RUNS_ROOT}: {directory}"
        )
    current_fd = _open_absolute_directory(_RUNS_ROOT)
    current_path = _RUNS_ROOT
    try:
        for component in directory.relative_to(_RUNS_ROOT).parts:
            current_path = current_path / component
            child_fd = _open_child_directory(
                current_fd,
                component,
                display=current_path,
            )
            os.close(current_fd)
            current_fd = child_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _verify_named_object(
    parent_fd: int,
    name: str,
    opened_fd: int,
    *,
    description: str,
) -> os.stat_result:
    try:
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot inspect {description} {name!r}: {exc}",
            exit_code=4,
        ) from exc
    opened = os.fstat(opened_fd)
    if stat.S_ISLNK(named.st_mode) or not _same_object(named, opened):
        raise _BootstrapFailure(
            f"{description} changed while it was open: {name!r}",
            exit_code=4,
        )
    return named


def _verify_runs_directory(path: Path, opened_fd: int, *, description: str) -> None:
    """Require the anchored RUNS_ROOT namespace to still name ``opened_fd``."""

    check_fd: int | None = None
    try:
        check_fd = _open_runs_directory(path)
        if not _same_object(os.fstat(check_fd), os.fstat(opened_fd)):
            raise _BootstrapFailure(
                f"{description} changed beneath the runs root",
                exit_code=4,
            )
    except _BootstrapFailure as exc:
        if exc.exit_code == 4:
            raise
        raise _BootstrapFailure(
            f"{description} is no longer safely reachable beneath the runs root",
            exit_code=4,
        ) from exc
    finally:
        if check_fd is not None:
            os.close(check_fd)


def _validate_target(path: Path, *, final_may_be_missing: bool) -> Path:
    target = _absolute(path)
    try:
        contained = os.path.commonpath(
            (str(_RUNS_ROOT), str(target))
        ) == str(_RUNS_ROOT)
    except ValueError as exc:
        raise _BootstrapFailure(
            "run directory is on a different volume from the runs root"
        ) from exc
    if not contained or target == _RUNS_ROOT:
        raise _BootstrapFailure(
            f"run directory must be a strict descendant of {_RUNS_ROOT}: {target}"
        )
    parent_fd: int | None = None
    target_fd: int | None = None
    try:
        try:
            parent_fd = _open_runs_directory(target.parent)
        except _BootstrapFailure as exc:
            raise _BootstrapFailure(
                f"run directory parent does not exist or is unsafe: {target.parent}"
            ) from exc
        try:
            entry_stat = os.stat(
                target.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            if final_may_be_missing:
                return target
            raise _BootstrapFailure(f"run directory does not exist: {target}") from None
        except OSError as exc:
            raise _BootstrapFailure(f"cannot inspect run path {target}: {exc}") from exc
        if stat.S_ISLNK(entry_stat.st_mode):
            raise _BootstrapFailure(f"run path contains a symlink: {target}")
        if not stat.S_ISDIR(entry_stat.st_mode):
            raise _BootstrapFailure(f"run path component is not a directory: {target}")
        target_fd = _open_child_directory(parent_fd, target.name, display=target)
        return target
    finally:
        if target_fd is not None:
            os.close(target_fd)
        if parent_fd is not None:
            os.close(parent_fd)


def _open_parent(path: Path) -> int:
    return _open_runs_directory(path)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        try:
            written = os.write(fd, view[offset:])
        except InterruptedError:
            continue
        if written <= 0:
            raise OSError("write returned no progress")
        offset += written


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _acquire_lock(target: Path, *, shared: bool, command: str) -> tuple[int, Path]:
    parent_fd = _open_parent(target.parent)
    lock_name = f"{target.name}.lock"
    try:
        lock_fd = os.open(
            lock_name,
            os.O_RDWR | os.O_CREAT | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        os.close(parent_fd)
        raise _BootstrapFailure(f"cannot safely open sibling lock {lock_name}: {exc}") from exc
    lock_stat = os.fstat(lock_fd)
    try:
        named_lock = os.stat(
            lock_name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except OSError as exc:
        os.close(lock_fd)
        os.close(parent_fd)
        raise _BootstrapFailure(f"cannot verify sibling lock {lock_name}: {exc}") from exc
    if (
        not stat.S_ISREG(lock_stat.st_mode)
        or lock_stat.st_nlink != 1
        or lock_stat.st_uid != os.getuid()
        or not _same_object(lock_stat, named_lock)
    ):
        os.close(lock_fd)
        os.close(parent_fd)
        raise _BootstrapFailure("sibling lock must be a same-UID regular single-link file")
    try:
        os.fsync(parent_fd)
        _verify_runs_directory(
            target.parent,
            parent_fd,
            description="sibling-lock parent",
        )
    except BaseException:
        os.close(lock_fd)
        os.close(parent_fd)
        raise
    os.close(parent_fd)
    try:
        operation = (
            fcntl.LOCK_SH
            if shared
            else fcntl.LOCK_EX | fcntl.LOCK_NB
        )
        try:
            fcntl.flock(lock_fd, operation)
        except OSError as exc:
            if (
                not shared
                and exc.errno in {errno.EACCES, errno.EAGAIN}
            ):
                raise _BootstrapFailure(
                    "sibling writer lock is already held; "
                    f"concurrent {command} is rejected",
                    exit_code=4,
                ) from exc
            raise
        if not shared:
            diagnostics = _canonical_json(
                {
                    "command": command,
                    "host": os.uname().nodename,
                    "pid": os.getpid(),
                    "start_time_ns": time.time_ns(),
                    "target": str(target),
                }
            )
            os.ftruncate(lock_fd, 0)
            os.lseek(lock_fd, 0, os.SEEK_SET)
            _write_all(lock_fd, diagnostics)
            os.fsync(lock_fd)
    except BaseException:
        os.close(lock_fd)
        raise
    return lock_fd, target.with_name(lock_name)


def _require_state(target: Path, *, must_exist: bool) -> None:
    parent_fd = _open_parent(target.parent)
    try:
        try:
            target_stat = os.stat(
                target.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            if must_exist:
                raise _BootstrapFailure(f"run directory does not exist: {target}") from None
            return
        except OSError as exc:
            raise _BootstrapFailure(f"cannot inspect run directory {target}: {exc}") from exc
        if not must_exist:
            raise _BootstrapFailure(f"run directory already exists: {target}")
        if stat.S_ISLNK(target_stat.st_mode) or not stat.S_ISDIR(target_stat.st_mode):
            raise _BootstrapFailure(
                f"run directory is not a nonsymlinked directory: {target}"
            )
        target_fd = _open_child_directory(parent_fd, target.name, display=target)
        os.close(target_fd)
    finally:
        os.close(parent_fd)


def _create_invocation(
    target: Path,
    *,
    command: str,
) -> tuple[Path, Path, str]:
    parent_fd = _open_parent(target.parent)
    nonce = secrets.token_hex(16)
    name = f".invoke-{target.name}-{nonce}"
    invocation_fd: int | None = None
    directory_created = False
    created_stat: os.stat_result | None = None
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        directory_created = True
        created_stat = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(created_stat.st_mode):
            raise _BootstrapFailure(
                "invocation-control directory was replaced during creation",
                exit_code=4,
            )
        invocation_fd = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        if not _same_object(created_stat, os.fstat(invocation_fd)):
            raise _BootstrapFailure(
                "invocation-control directory changed while it was opened",
                exit_code=4,
            )
        os.fchmod(invocation_fd, 0o700)
        marker = {
            "command": command,
            "created_time_ns": time.time_ns(),
            "nonce": nonce,
            "purpose": "invoke",
            "resolved_target": str(target),
            "schema_version": 1,
            "uid": os.getuid(),
        }
        marker_fd = os.open(
            "OWNERSHIP.json",
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=invocation_fd,
        )
        try:
            os.fchmod(marker_fd, 0o600)
            _write_all(marker_fd, _canonical_json(marker))
            os.fsync(marker_fd)
        finally:
            os.close(marker_fd)
        os.mkdir("scratch", mode=0o700, dir_fd=invocation_fd)
        scratch_stat = os.stat(
            "scratch",
            dir_fd=invocation_fd,
            follow_symlinks=False,
        )
        scratch_fd = os.open(
            "scratch",
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=invocation_fd,
        )
        try:
            if not _same_object(scratch_stat, os.fstat(scratch_fd)):
                raise _BootstrapFailure(
                    "invocation scratch directory changed while it was opened",
                    exit_code=4,
                )
            os.fchmod(scratch_fd, 0o700)
            os.fsync(scratch_fd)
            _verify_named_object(
                invocation_fd,
                "scratch",
                scratch_fd,
                description="invocation scratch directory",
            )
        finally:
            os.close(scratch_fd)
        os.fsync(invocation_fd)
        _verify_named_object(
            parent_fd,
            name,
            invocation_fd,
            description="invocation-control directory",
        )
        _verify_runs_directory(
            target.parent,
            parent_fd,
            description="invocation-control parent",
        )
        os.fsync(parent_fd)
    except BaseException as exc:
        safe_to_remove_name = False
        if invocation_fd is not None:
            try:
                _verify_named_object(
                    parent_fd,
                    name,
                    invocation_fd,
                    description="invocation-control directory",
                )
                _remove_tree_fd(invocation_fd)
                _verify_named_object(
                    parent_fd,
                    name,
                    invocation_fd,
                    description="invocation-control directory",
                )
                safe_to_remove_name = True
            except BaseException:
                safe_to_remove_name = False
            os.close(invocation_fd)
            invocation_fd = None
        elif directory_created and created_stat is not None:
            try:
                named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                safe_to_remove_name = _same_object(created_stat, named)
            except OSError:
                pass
        if safe_to_remove_name:
            try:
                os.rmdir(name, dir_fd=parent_fd)
                os.fsync(parent_fd)
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise _BootstrapFailure(
                f"cannot create stable invocation-control directory {name}: {exc}",
                exit_code=5,
            ) from exc
        raise
    finally:
        if invocation_fd is not None:
            os.close(invocation_fd)
        os.close(parent_fd)
    invocation = target.parent / name
    return invocation, invocation / "scratch", nonce


def _open_invocation_pins(
    invocation: Path,
    target: Path,
    command: str,
    nonce: str,
) -> tuple[int, int]:
    """Authenticate and retain the invocation and scratch directory inodes."""

    expected_name = f".invoke-{target.name}-{nonce}"
    if invocation.parent != target.parent or invocation.name != expected_name:
        raise _BootstrapFailure(
            "refusing mismatched invocation-control directory",
            exit_code=4,
        )
    parent_fd = _open_parent(target.parent)
    invocation_fd: int | None = None
    scratch_fd: int | None = None
    try:
        invocation_stat = os.stat(
            invocation.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(invocation_stat.st_mode)
            or stat.S_ISLNK(invocation_stat.st_mode)
            or invocation_stat.st_uid != os.getuid()
            or stat.S_IMODE(invocation_stat.st_mode) != 0o700
        ):
            raise _BootstrapFailure(
                "invocation-control directory has unsafe metadata",
                exit_code=4,
            )
        invocation_fd = os.open(
            invocation.name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        if not _same_object(invocation_stat, os.fstat(invocation_fd)):
            raise _BootstrapFailure(
                "invocation-control directory changed while it was opened",
                exit_code=4,
            )
        marker = _read_canonical_ownership(invocation_fd)
        expected = {
            "command": command,
            "nonce": nonce,
            "purpose": "invoke",
            "resolved_target": str(target),
            "schema_version": 1,
            "uid": os.getuid(),
        }
        if (
            set(marker)
            != {
                "command",
                "created_time_ns",
                "nonce",
                "purpose",
                "resolved_target",
                "schema_version",
                "uid",
            }
            or type(marker.get("created_time_ns")) is not int
            or marker["created_time_ns"] <= 0
            or type(marker.get("schema_version")) is not int
            or type(marker.get("uid")) is not int
            or any(marker.get(key) != value for key, value in expected.items())
        ):
            raise _BootstrapFailure(
                "invocation ownership marker mismatch",
                exit_code=4,
            )
        scratch_stat = os.stat(
            "scratch",
            dir_fd=invocation_fd,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(scratch_stat.st_mode)
            or stat.S_ISLNK(scratch_stat.st_mode)
            or scratch_stat.st_uid != os.getuid()
            or stat.S_IMODE(scratch_stat.st_mode) != 0o700
        ):
            raise _BootstrapFailure(
                "invocation scratch directory has unsafe metadata",
                exit_code=4,
            )
        scratch_fd = os.open(
            "scratch",
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=invocation_fd,
        )
        if not _same_object(scratch_stat, os.fstat(scratch_fd)):
            raise _BootstrapFailure(
                "invocation scratch directory changed while it was opened",
                exit_code=4,
            )
        _verify_named_object(
            invocation_fd,
            "scratch",
            scratch_fd,
            description="invocation scratch directory",
        )
        _verify_named_object(
            parent_fd,
            invocation.name,
            invocation_fd,
            description="invocation-control directory",
        )
        _verify_runs_directory(
            target.parent,
            parent_fd,
            description="invocation-control parent",
        )
        result = (invocation_fd, scratch_fd)
        invocation_fd = None
        scratch_fd = None
        return result
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot pin invocation-control directories: {exc}",
            exit_code=4,
        ) from exc
    finally:
        if scratch_fd is not None:
            os.close(scratch_fd)
        if invocation_fd is not None:
            os.close(invocation_fd)
        os.close(parent_fd)


def _verify_invocation_pins(
    invocation: Path,
    target: Path,
    invocation_fd: int,
    scratch_fd: int,
) -> None:
    parent_fd = _open_parent(target.parent)
    try:
        _verify_named_object(
            parent_fd,
            invocation.name,
            invocation_fd,
            description="invocation-control directory",
        )
        _verify_named_object(
            invocation_fd,
            "scratch",
            scratch_fd,
            description="invocation scratch directory",
        )
        _verify_runs_directory(
            target.parent,
            parent_fd,
            description="invocation-control parent",
        )
    finally:
        os.close(parent_fd)


def _remove_tree_fd(directory_fd: int) -> None:
    with os.scandir(directory_fd) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        entry_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISDIR(entry_stat.st_mode):
            child_fd = os.open(
                name,
                os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                dir_fd=directory_fd,
            )
            try:
                if not _same_object(entry_stat, os.fstat(child_fd)):
                    raise _BootstrapFailure(
                        f"cleanup directory entry changed while opened: {name!r}",
                        exit_code=4,
                    )
                _remove_tree_fd(child_fd)
                _verify_named_object(
                    directory_fd,
                    name,
                    child_fd,
                    description="cleanup directory entry",
                )
                os.rmdir(name, dir_fd=directory_fd)
            finally:
                os.close(child_fd)
        else:
            if stat.S_ISREG(entry_stat.st_mode):
                item_fd = os.open(
                    name,
                    os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=directory_fd,
                )
                try:
                    if not _same_object(entry_stat, os.fstat(item_fd)):
                        raise _BootstrapFailure(
                            f"cleanup file changed while opened: {name!r}",
                            exit_code=4,
                        )
                    _verify_named_object(
                        directory_fd,
                        name,
                        item_fd,
                        description="cleanup file",
                    )
                    os.unlink(name, dir_fd=directory_fd)
                finally:
                    os.close(item_fd)
                continue
            os.unlink(name, dir_fd=directory_fd)


def _read_canonical_ownership(directory_fd: int) -> dict[str, Any]:
    try:
        marker_fd = os.open(
            "OWNERSHIP.json",
            os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=directory_fd,
        )
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot safely open crash-cleanup ownership marker: {exc}",
            exit_code=4,
        ) from exc
    try:
        marker_stat = os.fstat(marker_fd)
        if (
            not stat.S_ISREG(marker_stat.st_mode)
            or marker_stat.st_nlink != 1
            or marker_stat.st_uid != os.getuid()
            or stat.S_IMODE(marker_stat.st_mode) != 0o600
            or marker_stat.st_size <= 0
            or marker_stat.st_size > _MAX_OWNERSHIP_BYTES
        ):
            raise _BootstrapFailure(
                "crash-cleanup ownership marker has unsafe metadata",
                exit_code=4,
            )
        chunks: list[bytes] = []
        total = 0
        while total <= _MAX_OWNERSHIP_BYTES:
            block = os.read(
                marker_fd,
                min(8192, _MAX_OWNERSHIP_BYTES + 1 - total),
            )
            if not block:
                break
            chunks.append(block)
            total += len(block)
        marker_data = b"".join(chunks)
    finally:
        os.close(marker_fd)
    if len(marker_data) > _MAX_OWNERSHIP_BYTES:
        raise _BootstrapFailure(
            "crash-cleanup ownership marker is too large",
            exit_code=4,
        )
    try:
        marker = json.loads(
            marker_data.decode("utf-8"),
            object_pairs_hook=_duplicate_rejector,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise _BootstrapFailure(
            f"invalid crash-cleanup ownership marker: {exc}",
            exit_code=4,
        ) from exc
    if not isinstance(marker, dict) or _canonical_json(marker) != marker_data:
        raise _BootstrapFailure(
            "crash-cleanup ownership marker is not canonical JSON",
            exit_code=4,
        )
    return marker


def _validate_crash_tree(directory_fd: int) -> bool:
    """Validate a cleanup tree and report whether it contains a worker registry."""

    has_worker_registry = False
    with os.scandir(directory_fd) as entries:
        names = sorted(entry.name for entry in entries)
    for name in names:
        try:
            entry_stat = os.stat(
                name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise _BootstrapFailure(
                f"cannot inspect crash-cleanup entry {name!r}: {exc}",
                exit_code=4,
            ) from exc
        if entry_stat.st_uid != os.getuid():
            raise _BootstrapFailure(
                f"crash-cleanup entry is not owned by the current UID: {name!r}",
                exit_code=4,
            )
        if stat.S_ISLNK(entry_stat.st_mode):
            raise _BootstrapFailure(
                f"crash-cleanup tree contains a symlink: {name!r}",
                exit_code=4,
            )
        if stat.S_ISDIR(entry_stat.st_mode):
            try:
                child_fd = os.open(
                    name,
                    os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=directory_fd,
                )
            except OSError as exc:
                raise _BootstrapFailure(
                    f"cannot safely open crash-cleanup directory {name!r}: {exc}",
                    exit_code=4,
                ) from exc
            try:
                opened = os.fstat(child_fd)
                if (
                    opened.st_dev != entry_stat.st_dev
                    or opened.st_ino != entry_stat.st_ino
                ):
                    raise _BootstrapFailure(
                        f"crash-cleanup directory changed while inspected: {name!r}",
                        exit_code=4,
                    )
                has_worker_registry = (
                    _validate_crash_tree(child_fd) or has_worker_registry
                )
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(entry_stat.st_mode):
            if name == "worker-registry.json":
                has_worker_registry = True
        else:
            raise _BootstrapFailure(
                f"crash-cleanup tree contains an unsafe special entry: {name!r}",
                exit_code=4,
            )
    return has_worker_registry


def _validate_crash_candidate_fd(
    directory_fd: int,
    *,
    name: str,
    purpose: str,
    nonce: str,
    target: Path,
) -> bool:
    marker = _read_canonical_ownership(directory_fd)
    expected = {
        "nonce": nonce,
        "purpose": purpose,
        "resolved_target": str(target),
        "schema_version": 1,
        "uid": os.getuid(),
    }
    if (
        set(marker)
        != {
            "command",
            "created_time_ns",
            "nonce",
            "purpose",
            "resolved_target",
            "schema_version",
            "uid",
        }
        or type(marker.get("created_time_ns")) is not int
        or marker["created_time_ns"] <= 0
        or type(marker.get("command")) is not str
        or type(marker.get("schema_version")) is not int
        or type(marker.get("uid")) is not int
        or marker["command"] not in _OWNED_COMMANDS[purpose]
        or any(marker.get(key) != value for key, value in expected.items())
    ):
        raise _BootstrapFailure(
            f"crash-cleanup ownership marker does not match {name!r}",
            exit_code=4,
        )
    return _validate_crash_tree(directory_fd)


def _open_crash_candidate(
    parent_fd: int,
    *,
    name: str,
    purpose: str,
    nonce: str,
    target: Path,
    expected_identity: tuple[int, int] | None = None,
) -> tuple[int, bool, tuple[int, int]]:
    """Open and validate one exact candidate, returning the validated descriptor."""

    expected_name = f".{purpose}-{target.name}-{nonce}"
    if name != expected_name:
        raise _BootstrapFailure(
            "refusing ambiguous crash-cleanup directory name",
            exit_code=4,
        )
    try:
        path_stat = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot inspect crash-cleanup directory {name!r}: {exc}",
            exit_code=4,
        ) from exc
    identity = (path_stat.st_dev, path_stat.st_ino)
    if (
        not stat.S_ISDIR(path_stat.st_mode)
        or stat.S_ISLNK(path_stat.st_mode)
        or path_stat.st_uid != os.getuid()
        or stat.S_IMODE(path_stat.st_mode) != 0o700
    ):
        raise _BootstrapFailure(
            f"crash-cleanup candidate has unsafe type, owner, or mode: {name!r}",
            exit_code=4,
        )
    if expected_identity is not None and identity != expected_identity:
        raise _BootstrapFailure(
            f"validated crash-cleanup directory changed before removal: {name!r}",
            exit_code=4,
        )
    try:
        directory_fd = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot safely open crash-cleanup directory {name!r}: {exc}",
            exit_code=4,
        ) from exc
    try:
        opened = os.fstat(directory_fd)
        if not _same_object(opened, path_stat):
            raise _BootstrapFailure(
                f"crash-cleanup directory changed while inspected: {name!r}",
                exit_code=4,
            )
        has_registry = _validate_crash_candidate_fd(
            directory_fd,
            name=name,
            purpose=purpose,
            nonce=nonce,
            target=target,
        )
        _verify_named_object(
            parent_fd,
            name,
            directory_fd,
            description="crash-cleanup directory",
        )
    except BaseException:
        os.close(directory_fd)
        raise
    return directory_fd, has_registry, identity


def _validate_crash_candidate(
    parent_fd: int,
    *,
    name: str,
    purpose: str,
    nonce: str,
    target: Path,
) -> tuple[bool, tuple[int, int]]:
    """Validate one exact same-parent candidate without deleting it."""

    directory_fd, has_registry, identity = _open_crash_candidate(
        parent_fd,
        name=name,
        purpose=purpose,
        nonce=nonce,
        target=target,
    )
    os.close(directory_fd)
    return has_registry, identity


def _registered_worker_state_present(target: Path) -> bool:
    """Conservatively detect every public location for a worker registry."""

    parent_fd = _open_parent(target.parent)
    try:
        try:
            target_stat = os.stat(
                target.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise _BootstrapFailure(
                f"cannot inspect worker-registration target {target}: {exc}",
                exit_code=4,
            ) from exc
        if stat.S_ISLNK(target_stat.st_mode) or not stat.S_ISDIR(target_stat.st_mode):
            raise _BootstrapFailure(
                "cannot prove worker absence for an unsafe target",
                exit_code=4,
            )
        try:
            target_fd = os.open(
                target.name,
                os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                dir_fd=parent_fd,
            )
        except OSError as exc:
            raise _BootstrapFailure(
                f"cannot safely inspect worker-registration target: {exc}",
                exit_code=4,
            ) from exc
        opened_target = os.fstat(target_fd)
        if (
            not _same_object(opened_target, target_stat)
            or opened_target.st_uid != os.getuid()
        ):
            os.close(target_fd)
            raise _BootstrapFailure(
                "worker-registration target changed or is owned by another UID",
                exit_code=4,
            )
    finally:
        os.close(parent_fd)
    # The public topology has one registry in a training run, or one in each
    # deterministic benchmark child.  Do not search arbitrary paths.
    locations = (
        ("scratch", "worker-registry.json"),
        ("one-worker", "scratch", "worker-registry.json"),
        ("configured-workers", "scratch", "worker-registry.json"),
    )
    try:
        for components in locations:
            current_fd = os.dup(target_fd)
            try:
                for index, component in enumerate(components):
                    final = index == len(components) - 1
                    try:
                        item_stat = os.stat(
                            component,
                            dir_fd=current_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        break
                    except OSError as exc:
                        raise _BootstrapFailure(
                            "cannot inspect worker-registration state",
                            exit_code=4,
                        ) from exc
                    if stat.S_ISLNK(item_stat.st_mode):
                        raise _BootstrapFailure(
                            "worker-registration path contains a symlink",
                            exit_code=4,
                        )
                    if final:
                        # Any extant registry is conservatively treated as
                        # registered worker state.  The authenticated recovery
                        # path removes it; this bootstrap never guesses or
                        # signals by PID.
                        return True
                    if not stat.S_ISDIR(item_stat.st_mode):
                        raise _BootstrapFailure(
                            "worker-registration parent is not a directory",
                            exit_code=4,
                        )
                    if item_stat.st_uid != os.getuid():
                        raise _BootstrapFailure(
                            "worker-registration parent is owned by another UID",
                            exit_code=4,
                        )
                    try:
                        child_fd = os.open(
                            component,
                            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                            dir_fd=current_fd,
                        )
                    except OSError as exc:
                        raise _BootstrapFailure(
                            "cannot safely open worker-registration directory",
                            exit_code=4,
                        ) from exc
                    opened_child = os.fstat(child_fd)
                    if (
                        opened_child.st_dev != item_stat.st_dev
                        or opened_child.st_ino != item_stat.st_ino
                    ):
                        os.close(child_fd)
                        raise _BootstrapFailure(
                            "worker-registration directory changed while inspected",
                            exit_code=4,
                        )
                    os.close(current_fd)
                    current_fd = child_fd
            finally:
                os.close(current_fd)
    finally:
        os.close(target_fd)
    return False


def _remove_validated_crash_candidate(
    parent_fd: int,
    *,
    name: str,
    purpose: str,
    nonce: str,
    target: Path,
    expected_identity: tuple[int, int],
) -> None:
    directory_fd, has_registry, _ = _open_crash_candidate(
        parent_fd,
        name=name,
        purpose=purpose,
        nonce=nonce,
        target=target,
        expected_identity=expected_identity,
    )
    if has_registry:
        os.close(directory_fd)
        raise _BootstrapFailure(
            f"registered worker state prevents cleanup of {name!r}",
            exit_code=4,
        )
    try:
        try:
            _verify_named_object(
                parent_fd,
                name,
                directory_fd,
                description="crash-cleanup directory",
            )
            _verify_runs_directory(
                target.parent,
                parent_fd,
                description="crash-cleanup parent",
            )
            _remove_tree_fd(directory_fd)
            _verify_named_object(
                parent_fd,
                name,
                directory_fd,
                description="crash-cleanup directory",
            )
            os.rmdir(name, dir_fd=parent_fd)
            os.fsync(parent_fd)
            _verify_runs_directory(
                target.parent,
                parent_fd,
                description="crash-cleanup parent",
            )
        except OSError as exc:
            raise _BootstrapFailure(
                f"cannot finish validated crash cleanup for {name!r}",
                exit_code=4,
            ) from exc
    finally:
        os.close(directory_fd)


def _cleanup_crash_leftovers(
    target: Path,
    *,
    lock_fd: int,
    lock_shared: bool,
    preserve_names: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Remove only fully authenticated leftovers for this exact target.

    Directory enumeration is intentional and anchored by the complete owned
    name grammar; no wildcard or guessed PID participates in cleanup.
    """

    if lock_shared:
        raise _BootstrapFailure(
            "crash cleanup requires the exclusive sibling writer lock",
            exit_code=4,
        )
    target = _validate_target(
        _absolute(target),
        final_may_be_missing=True,
    )
    parent_fd = _open_parent(target.parent)
    candidates: list[tuple[str, str, str]] = []
    validated: list[tuple[str, str, str, tuple[int, int]]] = []
    try:
        try:
            held_lock = os.fstat(lock_fd)
            named_lock = os.stat(
                f"{target.name}.lock",
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise _BootstrapFailure(
                "cannot validate the crash-cleanup sibling lock",
                exit_code=4,
            ) from exc
        if (
            not stat.S_ISREG(held_lock.st_mode)
            or not stat.S_ISREG(named_lock.st_mode)
            or held_lock.st_uid != os.getuid()
            or named_lock.st_uid != os.getuid()
            or held_lock.st_dev != named_lock.st_dev
            or held_lock.st_ino != named_lock.st_ino
        ):
            raise _BootstrapFailure(
                "crash cleanup does not hold the target's sibling lock inode",
                exit_code=4,
            )
        _verify_runs_directory(
            target.parent,
            parent_fd,
            description="crash-cleanup parent",
        )
        with os.scandir(parent_fd) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            match = _OWNED_NAME.fullmatch(name)
            if match is None:
                continue
            purpose, embedded_target, nonce = match.groups()
            if embedded_target != target.name or name in preserve_names:
                continue
            candidates.append((name, purpose, nonce))

        # Validate every candidate before deleting any, so an ambiguous marker
        # cannot cause a partial cleanup of the remaining evidence.
        candidate_has_registry = False
        for name, purpose, nonce in candidates:
            has_registry, identity = _validate_crash_candidate(
                parent_fd,
                name=name,
                purpose=purpose,
                nonce=nonce,
                target=target,
            )
            candidate_has_registry = has_registry or candidate_has_registry
            validated.append((name, purpose, nonce, identity))
        if not candidates:
            return ()
        if candidate_has_registry or _registered_worker_state_present(target):
            # The application-level recovery protocol authenticates endpoints
            # and removes its registry.  Until then, leave every candidate.
            return ()

        removed: list[str] = []
        for name, purpose, nonce, identity in validated:
            _remove_validated_crash_candidate(
                parent_fd,
                name=name,
                purpose=purpose,
                nonce=nonce,
                target=target,
                expected_identity=identity,
            )
            removed.append(name)
        return tuple(removed)
    finally:
        os.close(parent_fd)


def _cleanup_invocation_local(invocation: Path, target: Path, command: str, nonce: str) -> None:
    expected_name = f".invoke-{target.name}-{nonce}"
    if invocation.parent != target.parent or invocation.name != expected_name:
        raise _BootstrapFailure("refusing cleanup of mismatched invocation directory", exit_code=4)
    parent_fd = _open_parent(target.parent)
    try:
        try:
            invocation_stat = os.stat(
                invocation.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise _BootstrapFailure(
                f"cannot inspect invocation-control directory: {exc}",
                exit_code=4,
            ) from exc
        if (
            not stat.S_ISDIR(invocation_stat.st_mode)
            or invocation_stat.st_uid != os.getuid()
            or stat.S_IMODE(invocation_stat.st_mode) != 0o700
        ):
            raise _BootstrapFailure(
                "invocation-control directory has unsafe metadata",
                exit_code=4,
            )
        invocation_fd = os.open(
            invocation.name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        try:
            opened = os.fstat(invocation_fd)
            if (
                opened.st_dev != invocation_stat.st_dev
                or opened.st_ino != invocation_stat.st_ino
            ):
                raise _BootstrapFailure(
                    "invocation-control directory changed while inspected",
                    exit_code=4,
                )
            marker = _read_canonical_ownership(invocation_fd)
            expected = {
                "command": command,
                "nonce": nonce,
                "purpose": "invoke",
                "resolved_target": str(target),
                "schema_version": 1,
                "uid": os.getuid(),
            }
            if (
                not isinstance(marker, dict)
                or set(marker)
                != {
                    "command",
                    "created_time_ns",
                    "nonce",
                    "purpose",
                    "resolved_target",
                    "schema_version",
                    "uid",
                }
                or type(marker.get("created_time_ns")) is not int
                or marker["created_time_ns"] <= 0
                or type(marker.get("schema_version")) is not int
                or type(marker.get("uid")) is not int
                or any(marker.get(key) != value for key, value in expected.items())
            ):
                raise _BootstrapFailure("invocation ownership marker mismatch", exit_code=4)
            _verify_named_object(
                parent_fd,
                invocation.name,
                invocation_fd,
                description="invocation-control directory",
            )
            _verify_runs_directory(
                target.parent,
                parent_fd,
                description="invocation-control parent",
            )
            _remove_tree_fd(invocation_fd)
            _verify_named_object(
                parent_fd,
                invocation.name,
                invocation_fd,
                description="invocation-control directory",
            )
            os.rmdir(invocation.name, dir_fd=parent_fd)
            os.fsync(parent_fd)
            _verify_runs_directory(
                target.parent,
                parent_fd,
                description="invocation-control parent",
            )
        finally:
            os.close(invocation_fd)
    finally:
        os.close(parent_fd)


def _make_cache_directory(scratch: Path, scratch_fd: int, name: str) -> str:
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\x00" in name
    ):
        raise _BootstrapFailure("cache directory name is unsafe", exit_code=4)
    try:
        os.mkdir(name, mode=0o700, dir_fd=scratch_fd)
        created = os.stat(
            name,
            dir_fd=scratch_fd,
            follow_symlinks=False,
        )
        cache_fd = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=scratch_fd,
        )
    except OSError as exc:
        raise _BootstrapFailure(
            f"cannot create pinned cache directory {name!r}: {exc}",
            exit_code=5,
        ) from exc
    try:
        if (
            not stat.S_ISDIR(created.st_mode)
            or not _same_object(created, os.fstat(cache_fd))
        ):
            raise _BootstrapFailure(
                f"cache directory changed while opened: {name!r}",
                exit_code=4,
            )
        os.fchmod(cache_fd, 0o700)
        os.fsync(cache_fd)
        _verify_named_object(
            scratch_fd,
            name,
            cache_fd,
            description="invocation cache directory",
        )
        os.fsync(scratch_fd)
    finally:
        os.close(cache_fd)
    # The application runs with its working directory pinned to ``scratch_fd``.
    # A relative cache path therefore continues to identify this inode even if
    # an attacker replaces the invocation pathname later.
    return name


def _prime_environment(
    scratch: Path,
    scratch_fd: int,
) -> dict[str, str | None]:
    tracked_keys = set(_CACHE_ENV_KEYS) | set(_THREAD_ENV_KEYS) | {
        "JAX_ENABLE_X64",
        "JAX_PLATFORM_NAME",
        "JAX_PLATFORMS",
        "PYTEST_ADDOPTS",
        "PYTHONDONTWRITEBYTECODE",
        "XLA_FLAGS",
    }
    before = {key: os.environ.get(key) for key in sorted(tracked_keys)}

    required_existing = {
        "JAX_ENABLE_X64": {"0", "false", "False", None},
        "JAX_PLATFORM_NAME": {"cpu", None},
        "JAX_PLATFORMS": {"cpu", None},
    }
    for key, permitted in required_existing.items():
        if os.environ.get(key) not in permitted:
            raise _BootstrapFailure(
                f"existing {key} conflicts with the required CPU float32 runtime",
                exit_code=5,
            )

    cache_paths = {
        "CCACHE_DIR": "ccache",
        "CUDA_CACHE_PATH": "cuda-cache",
        "JAX_CACHE_DIR": "jax-cache",
        "JAX_COMPILATION_CACHE_DIR": "jax-compilation-cache",
        "MPLCONFIGDIR": "matplotlib",
        "NUMBA_CACHE_DIR": "numba-cache",
        "PIP_CACHE_DIR": "pip-cache",
        "PYTHONPYCACHEPREFIX": "pycache",
        "PYTEST_DEBUG_TEMPROOT": "pytest-debug",
        "TMP": "tmp",
        "TEMP": "tmp",
        "TMPDIR": "tmp",
        "XDG_CACHE_HOME": "xdg-cache",
    }
    created: dict[str, str] = {}
    for environment_key, directory_name in cache_paths.items():
        if directory_name not in created:
            created[directory_name] = _make_cache_directory(
                scratch,
                scratch_fd,
                directory_name,
            )
        os.environ[environment_key] = created[directory_name]
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = "1"

    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["JAX_ENABLE_X64"] = "0"
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    os.environ["JAX_PLATFORMS"] = "cpu"
    required_xla = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    existing_xla = os.environ.get("XLA_FLAGS")
    if existing_xla not in {None, "", required_xla}:
        raise _BootstrapFailure(
            "existing XLA_FLAGS conflicts with the fixed single-thread CPU policy",
            exit_code=5,
        )
    os.environ["XLA_FLAGS"] = required_xla
    pytest_cache = _make_cache_directory(
        scratch,
        scratch_fd,
        "pytest-cache",
    )
    pytest_temp = _make_cache_directory(
        scratch,
        scratch_fd,
        "pytest-temp",
    )
    os.environ["PYTEST_ADDOPTS"] = (
        f"-o cache_dir={shlex.quote(pytest_cache)} --basetemp={shlex.quote(pytest_temp)}"
    )
    return before


@dataclass
class _BootstrapRecord:
    command: str
    config_path: Path | None
    target: Path
    lock_fd: int
    lock_path: Path
    shared_lock: bool
    invocation: Path
    scratch: Path
    invocation_fd: int
    scratch_fd: int
    nonce: str
    environment_before: dict[str, str | None]
    bootstrap_rss_sampler: _BootstrapRssSampler | None = None


def _bootstrap(arguments: argparse.Namespace) -> _BootstrapRecord:
    command = arguments.command
    config_path: Path | None = None
    if command in {"train", "benchmark"}:
        config_path = _absolute(arguments.config)
        bootstrap_config = _read_bootstrap_config(config_path)
        raw_target = bootstrap_config["output"]["run_dir"]
        target = _absolute(raw_target, base=config_path.parent)
        target = _validate_target(target, final_may_be_missing=True)
    else:
        target = _absolute(arguments.run_dir)
        target = _validate_target(target, final_may_be_missing=False)

    shared = command == "verify"
    lock_fd, lock_path = _acquire_lock(target, shared=shared, command=command)
    invocation: Path | None = None
    nonce: str | None = None
    invocation_fd: int | None = None
    scratch_fd: int | None = None
    try:
        if not shared:
            _cleanup_crash_leftovers(
                target,
                lock_fd=lock_fd,
                lock_shared=False,
            )
        _require_state(target, must_exist=command in {"resume", "verify"})
        invocation, scratch, nonce = _create_invocation(target, command=command)
        invocation_fd, scratch_fd = _open_invocation_pins(
            invocation,
            target,
            command,
            nonce,
        )
        environment_before = _prime_environment(scratch, scratch_fd)
        _verify_invocation_pins(
            invocation,
            target,
            invocation_fd,
            scratch_fd,
        )
        return _BootstrapRecord(
            command=command,
            config_path=config_path,
            target=target,
            lock_fd=lock_fd,
            lock_path=lock_path,
            shared_lock=shared,
            invocation=invocation,
            scratch=scratch,
            invocation_fd=invocation_fd,
            scratch_fd=scratch_fd,
            nonce=nonce,
            environment_before=environment_before,
        )
    except BaseException:
        if scratch_fd is not None:
            os.close(scratch_fd)
            scratch_fd = None
        if invocation_fd is not None:
            os.close(invocation_fd)
            invocation_fd = None
        if invocation is not None and nonce is not None:
            try:
                _cleanup_invocation_local(invocation, target, command, nonce)
            except BaseException:
                pass
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline.py",
        description="Independent scalable BudouX training pipeline",
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", allow_abbrev=False)
    train.add_argument("--config", required=True, metavar="<config.json>")
    resume = commands.add_parser("resume", allow_abbrev=False)
    resume.add_argument("--run-dir", required=True, metavar="<run>")
    verify = commands.add_parser("verify", allow_abbrev=False)
    verify.add_argument("--run-dir", required=True, metavar="<run>")
    benchmark = commands.add_parser("benchmark", allow_abbrev=False)
    benchmark.add_argument("--config", required=True, metavar="<config.json>")
    return parser


def _run_bootstrapped(record: _BootstrapRecord) -> int:
    import tempfile

    previous_cwd_fd = os.open(
        ".",
        os.O_RDONLY | _O_DIRECTORY | _O_CLOEXEC,
    )
    previous_tempdir = tempfile.tempdir
    failed_before_context_claim = False
    try:
        os.fchdir(record.scratch_fd)
        # Prevent tempfile from canonicalizing the relative TMPDIR through a
        # replaceable invocation pathname.  Relative opens stay rooted at the
        # pinned current-working-directory inode.
        tempfile.tempdir = "tmp"
        return _run_bootstrapped_in_pinned_scratch(record)
    except BaseException:
        failed_before_context_claim = record.lock_fd >= 0
        raise
    finally:
        tempfile.tempdir = previous_tempdir
        os.fchdir(previous_cwd_fd)
        os.close(previous_cwd_fd)
        if failed_before_context_claim:
            if record.scratch_fd >= 0:
                os.close(record.scratch_fd)
                record.scratch_fd = -1
            if record.invocation_fd >= 0:
                os.close(record.invocation_fd)
                record.invocation_fd = -1
            try:
                _cleanup_invocation_local(
                    record.invocation,
                    record.target,
                    record.command,
                    record.nonce,
                )
            except BaseException:
                pass
            fcntl.flock(record.lock_fd, fcntl.LOCK_UN)
            os.close(record.lock_fd)
            record.lock_fd = -1


def _handoff_bootstrap_rss(
    sampler: _BootstrapRssSampler,
    tracker: Any,
    normalize_rss: Any,
) -> tuple[tuple[int, int, int, bool], ...]:
    """Replay early samples into the one continuing coordinator identity."""

    samples = sampler.handoff()
    for pid, raw_rss, timestamp, final in samples:
        if final:
            raise RuntimeError(
                "bootstrap RSS handoff contained a final sample"
            )
        tracker.record(
            pid,
            normalize_rss(raw_rss),
            final=False,
            source="coordinator",
            timestamp_ns=timestamp,
        )
    return samples


def _run_bootstrapped_in_pinned_scratch(record: _BootstrapRecord) -> int:
    _verify_invocation_pins(
        record.invocation,
        record.target,
        record.invocation_fd,
        record.scratch_fd,
    )
    from budoux_pipeline.config import load_config, load_run_config
    from budoux_pipeline.errors import (
        ArtifactIntegrityError,
        ConfigurationError,
        PipelineRuntimeError,
        ResourcePreflightError,
    )
    from budoux_pipeline.runtime import (
        BootstrapContext,
        CohortRssTracker,
        SelfRssReporter,
        canonical_host_rss_cap,
        close_imported_runtimes,
        compare_package_inventories,
        compare_runtime_fingerprints,
        package_inventory,
        runtime_fingerprint,
        normalized_rusage_maxrss,
        sample_self_rss_bytes,
        validate_launcher_rss_report,
    )

    context = BootstrapContext(
        command=record.command,
        target=record.target,
        config_path=record.config_path,
        invocation_dir=record.invocation,
        scratch_dir=Path("."),
        ownership_nonce=record.nonce,
        lock_fd=record.lock_fd,
        lock_path=record.lock_path,
        lock_shared=record.shared_lock,
        environment_before=record.environment_before,
        host_rss_cap=canonical_host_rss_cap(),
    )
    # From this point context owns the lock and invocation directory.
    record.lock_fd = -1
    tracker = CohortRssTracker()
    context.rss_tracker = tracker

    def record_coordinator_rss(
        pid: int,
        rss: int,
        final: bool,
        timestamp: int,
    ) -> None:
        tracker.record(
            pid,
            rss,
            final=final,
            source="coordinator",
            timestamp_ns=timestamp,
        )

    reporter = SelfRssReporter(record_coordinator_rss)
    task_error: BaseException | None = None
    result: int | None = None
    reporter_started = False
    launcher_rss_cap_bytes = context.host_rss_cap.cap_bytes

    def retain_cleanup_error(label: str, error: BaseException) -> None:
        nonlocal task_error
        if task_error is None:
            task_error = error
        else:
            task_error.add_note(
                f"{label} also failed: "
                f"{type(error).__name__}: {error}"
            )

    try:
        _verify_invocation_pins(
            record.invocation,
            record.target,
            record.invocation_fd,
            record.scratch_fd,
        )
        if record.bootstrap_rss_sampler is not None:
            _handoff_bootstrap_rss(
                record.bootstrap_rss_sampler,
                tracker,
                normalized_rusage_maxrss,
            )
        reporter.start()
        reporter_started = True
        context.package_inventory_before = package_inventory()
        context.runtime_fingerprint_before = runtime_fingerprint(
            # Record the stable target volume, not the random invocation path;
            # resume/verify must reproduce the same numerical fingerprint.
            filesystem_path=context.target.parent
        )
        if record.command in {"train", "benchmark"}:
            assert record.config_path is not None
            resolved_config = load_config(record.config_path, validate_source=True)
        else:
            try:
                resolved_config = load_run_config(
                    record.target,
                    validate_source=record.command == "resume",
                )
            except ConfigurationError as exc:
                if record.command != "resume":
                    raise
                raise ArtifactIntegrityError(
                    "resume source or run configuration is invalid",
                    detail=str(exc),
                ) from exc
        if resolved_config.run_dir != record.target:
            raise PipelineRuntimeError(
                "fully resolved configuration target differs from the bootstrap target"
            )
        idle_rss = sample_self_rss_bytes()
        launcher_rss_cap_bytes = int(
            resolved_config["resources"]["rss_cap_bytes"]
        )
        if idle_rss > launcher_rss_cap_bytes:
            raise ResourcePreflightError(
                "idle numerical runtime already exceeds the effective RSS cap",
                detail=(
                    f"coordinator_ru_maxrss_bytes={idle_rss}, "
                    f"effective_rss_cap_bytes={launcher_rss_cap_bytes}"
                ),
            )
        try:
            app = importlib.import_module("budoux_pipeline.app")
        except Exception as exc:
            raise PipelineRuntimeError(
                "cannot load the pipeline application",
                detail=str(exc),
            ) from exc
        run_callable = getattr(app, "run", None)
        if not callable(run_callable):
            raise PipelineRuntimeError("budoux_pipeline.app does not expose callable run()")
        returned = run_callable(
            command=record.command,
            config=resolved_config,
            run_dir=record.target,
            bootstrap=context,
        )
        if returned is not None:
            if type(returned) is not int or returned != 0:
                raise PipelineRuntimeError("application run() returned an invalid success result")
        result = 0
    except BaseException as exc:
        task_error = exc
    finally:
        try:
            if context.runtime_fingerprint_before is not None:
                after_fingerprint = runtime_fingerprint(
                    filesystem_path=context.target.parent
                )
                compare_runtime_fingerprints(
                    context.runtime_fingerprint_before,
                    after_fingerprint,
                )
            close_imported_runtimes()
            if context.package_inventory_before is not None:
                after_inventory = package_inventory()
                compare_package_inventories(context.package_inventory_before, after_inventory)
        except BaseException as exc:
            retain_cleanup_error("runtime/package finalization", exc)
        try:
            if not context.lock_shared:
                _cleanup_crash_leftovers(
                    context.target,
                    lock_fd=context.lock_fd,
                    lock_shared=False,
                    preserve_names=frozenset({context.invocation_dir.name}),
                )
        except BaseException as exc:
            retain_cleanup_error("crash-leftover cleanup", exc)
        try:
            _verify_invocation_pins(
                record.invocation,
                record.target,
                record.invocation_fd,
                record.scratch_fd,
            )
        except BaseException as exc:
            retain_cleanup_error("invocation-pin verification", exc)
        try:
            context.close()
        except BaseException as exc:
            retain_cleanup_error("bootstrap-context close", exc)
        if record.scratch_fd >= 0:
            try:
                os.close(record.scratch_fd)
            except BaseException as exc:
                retain_cleanup_error(
                    "invocation scratch descriptor close",
                    exc,
                )
            finally:
                record.scratch_fd = -1
        if record.invocation_fd >= 0:
            try:
                os.close(record.invocation_fd)
            except BaseException as exc:
                retain_cleanup_error(
                    "invocation descriptor close",
                    exc,
                )
            finally:
                record.invocation_fd = -1
        if reporter_started:
            try:
                reporter.close()
            except BaseException as exc:
                retain_cleanup_error("coordinator RSS reporter close", exc)
            context.rss_report = tracker.report()
            try:
                validate_launcher_rss_report(
                    context.rss_report,
                    effective_cap_bytes=launcher_rss_cap_bytes,
                )
            except BaseException as exc:
                retain_cleanup_error(
                    "coordinator RSS acceptance",
                    exc,
                )
    if task_error is not None:
        raise task_error
    return 0 if result is None else result


def _main_with_bootstrap_rss(argv: list[str] | None = None) -> int:
    sampler = _BootstrapRssSampler()
    task_error: BaseException | None = None
    result: int | None = None
    try:
        sampler.start()
        arguments = _parser().parse_args(argv)
        record = _bootstrap(arguments)
        record.bootstrap_rss_sampler = sampler
        result = _run_bootstrapped(record)
    except BaseException as exc:
        task_error = exc
    finally:
        try:
            sampler.close()
        except BaseException as exc:
            if task_error is None:
                task_error = exc
            else:
                task_error.add_note(
                    "bootstrap RSS sampler close also failed: "
                    f"{type(exc).__name__}: {exc}"
                )
    if task_error is not None:
        raise task_error
    return 0 if result is None else result


def main(argv: list[str] | None = None) -> int:
    try:
        return _main_with_bootstrap_rss(argv)
    except _BootstrapFailure as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 5
    except SystemExit as exc:
        if exc.code in {None, 0}:
            return 0
        if exc.code == 2:
            return 2
        print("error: application attempted an unsupported process exit", file=sys.stderr)
        return 5
    except Exception as exc:
        # Import only after bootstrap.  Before bootstrap, failures are mapped by
        # the local exception above.
        pipeline_error_type: type[BaseException] | None = None
        try:
            from budoux_pipeline.errors import PipelineError as ImportedPipelineError
        except Exception:
            pass
        else:
            pipeline_error_type = ImportedPipelineError
        if pipeline_error_type is not None and isinstance(exc, pipeline_error_type):
            print(f"error: {exc}", file=sys.stderr)
            return int(getattr(exc, "exit_code"))
        print(f"error: unexpected runtime failure: {exc}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
