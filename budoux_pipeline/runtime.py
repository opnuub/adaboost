"""Runtime identity, resource caps, package integrity, and RSS telemetry."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import locale
import os
import platform
import resource
import stat
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .errors import ArtifactIntegrityError, PipelineRuntimeError
from .fsutil import (
    canonical_json_bytes,
    remove_owned_directory,
    sha256_bytes,
)


GIB = 1 << 30
CANONICAL_MAX_RSS_BYTES = 4 * GIB
RUNTIME_FINGERPRINT_SCHEMA_VERSION = 1
PACKAGE_INVENTORY_SCHEMA_VERSION = 1
RSS_TELEMETRY_SCHEMA_VERSION = 2
RSS_SAMPLE_INTERVAL_SECONDS = 0.1
RSS_SAMPLE_INTERVAL_NS = int(
    RSS_SAMPLE_INTERVAL_SECONDS * 1_000_000_000
)
RSS_MAX_SAMPLE_GAP_NS = 1_000_000_000

THREAD_ENVIRONMENT_KEYS = (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
NUMERICAL_ENVIRONMENT_KEYS = (
    "JAX_DEFAULT_DTYPE_BITS",
    "JAX_DEFAULT_MATMUL_PRECISION",
    "JAX_ENABLE_X64",
    "JAX_PLATFORMS",
    "JAX_PLATFORM_NAME",
    "JAX_TRACEBACK_FILTERING",
    "XLA_FLAGS",
)
CACHE_ENVIRONMENT_KEYS = (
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
PACKAGE_CACHE_EXCLUSIONS = (
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
)


@dataclass(frozen=True)
class HostRssCap:
    cap_bytes: int
    physical_memory_bytes: int | None
    detection_method: str
    used_fallback: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "cap_bytes": self.cap_bytes,
            "detection_method": self.detection_method,
            "physical_memory_bytes": self.physical_memory_bytes,
            "used_fallback": self.used_fallback,
        }


def _positive_int(value: object) -> int | None:
    if type(value) is int and value > 0:
        return value
    return None


def detect_physical_memory() -> tuple[int | None, str]:
    """Detect installed RAM using only standard-library/system facilities."""

    if platform.system() == "Darwin":
        try:
            completed = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            detected = _positive_int(int(completed.stdout.strip()))
            if detected is not None:
                return detected, "sysctl:hw.memsize"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    try:
        pages = _positive_int(os.sysconf("SC_PHYS_PAGES"))
        page_size = _positive_int(os.sysconf("SC_PAGE_SIZE"))
        if pages is not None and page_size is not None:
            return pages * page_size, "sysconf:SC_PHYS_PAGES*SC_PAGE_SIZE"
    except (OSError, ValueError):
        pass
    return None, "fallback:no-physical-memory-facility"


def canonical_host_rss_cap() -> HostRssCap:
    physical, method = detect_physical_memory()
    if physical is None:
        return HostRssCap(CANONICAL_MAX_RSS_BYTES, None, method, True)
    return HostRssCap(min(CANONICAL_MAX_RSS_BYTES, physical // 2), physical, method, False)


def normalized_rusage_maxrss(
    value: int | float,
    *,
    system: str | None = None,
) -> int:
    """Normalize ru_maxrss to bytes (bytes on macOS, KiB on Linux/BSD)."""

    raw = int(value)
    if raw < 0:
        raise PipelineRuntimeError("resource.ru_maxrss was negative")
    host = system or platform.system()
    return raw if host == "Darwin" else raw * 1024


def sample_self_rss_bytes() -> int:
    return normalized_rusage_maxrss(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


@dataclass(frozen=True)
class RssSample:
    pid: int
    rss_bytes: int
    timestamp_ns: int
    final: bool
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "final": self.final,
            "pid": self.pid,
            "rss_bytes": self.rss_bytes,
            "source": self.source,
            "timestamp_ns": self.timestamp_ns,
        }


@dataclass
class _RssCadence:
    source: str
    sample_count: int
    first_timestamp_ns: int
    last_timestamp_ns: int
    maximum_gap_ns: int = 0
    final: bool = False

    def observe(self, timestamp_ns: int, *, final: bool) -> None:
        if self.final:
            raise PipelineRuntimeError(
                "RSS telemetry arrived after a process final sample"
            )
        if timestamp_ns < self.last_timestamp_ns:
            raise PipelineRuntimeError(
                "RSS telemetry timestamp moved backwards"
            )
        self.maximum_gap_ns = max(
            self.maximum_gap_ns,
            timestamp_ns - self.last_timestamp_ns,
        )
        self.last_timestamp_ns = timestamp_ns
        self.sample_count += 1
        self.final = final


class CohortRssTracker:
    """Track the maximum sum of the currently alive process high-water cohort."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._alive: dict[int, int] = {}
        self._final_seen: set[int] = set()
        self._maximum = 0
        self._maximum_components: dict[int, int] = {}
        self._samples = 0
        self._cadence: dict[int, _RssCadence] = {}

    def record(
        self,
        pid: int,
        rss_bytes: int,
        *,
        final: bool = False,
        source: str = "ipc",
        timestamp_ns: int | None = None,
    ) -> RssSample:
        if type(pid) is not int or pid <= 0:
            raise PipelineRuntimeError("RSS telemetry has an invalid PID")
        if type(rss_bytes) is not int or rss_bytes < 0:
            raise PipelineRuntimeError("RSS telemetry has an invalid byte value")
        if not isinstance(source, str) or not source:
            raise PipelineRuntimeError("RSS telemetry has an invalid source")
        observed_timestamp = (
            time.monotonic_ns()
            if timestamp_ns is None
            else timestamp_ns
        )
        if (
            type(observed_timestamp) is not int
            or observed_timestamp <= 0
        ):
            raise PipelineRuntimeError(
                "RSS telemetry has an invalid timestamp"
            )
        sample = RssSample(
            pid,
            rss_bytes,
            observed_timestamp,
            final,
            source,
        )
        with self._lock:
            if pid in self._final_seen:
                raise PipelineRuntimeError("RSS telemetry arrived after a process final sample")
            cadence = self._cadence.get(pid)
            if cadence is None:
                cadence = _RssCadence(
                    source=source,
                    sample_count=1,
                    first_timestamp_ns=observed_timestamp,
                    last_timestamp_ns=observed_timestamp,
                    final=final,
                )
                self._cadence[pid] = cadence
            else:
                if cadence.source != source:
                    raise PipelineRuntimeError(
                        "RSS telemetry source changed for one process"
                    )
                cadence.observe(observed_timestamp, final=final)
            self._alive[pid] = max(rss_bytes, self._alive.get(pid, 0))
            self._samples += 1
            cohort_sum = sum(self._alive.values())
            if cohort_sum > self._maximum:
                self._maximum = cohort_sum
                self._maximum_components = dict(sorted(self._alive.items()))
            if final:
                self._final_seen.add(pid)
                del self._alive[pid]
        return sample

    def record_wait4(self, pid: int, child_rusage: resource.struct_rusage) -> RssSample:
        return self.record(
            pid,
            normalized_rusage_maxrss(child_rusage.ru_maxrss),
            final=True,
            source="wait4",
        )

    @property
    def maximum_cohort_rss_bytes(self) -> int:
        with self._lock:
            return self._maximum

    @property
    def live_pids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._alive))

    def report(self) -> dict[str, Any]:
        with self._lock:
            identity_summaries = [
                {
                    "final": cadence.final,
                    "first_timestamp_ns": cadence.first_timestamp_ns,
                    "last_timestamp_ns": cadence.last_timestamp_ns,
                    "maximum_gap_ns": cadence.maximum_gap_ns,
                    "pid": pid,
                    "sample_count": cadence.sample_count,
                    "source": cadence.source,
                }
                for pid, cadence in sorted(self._cadence.items())
            ]
            cadence_observed = bool(self._cadence) and all(
                cadence.final
                and (
                    cadence.source == "wait4"
                    or (
                        cadence.sample_count >= 2
                        and cadence.maximum_gap_ns
                        <= RSS_MAX_SAMPLE_GAP_NS
                    )
                )
                for cadence in self._cadence.values()
            )
            return {
                "cadence_observed": cadence_observed,
                "final_sample_pids": sorted(self._final_seen),
                "identity_summaries": identity_summaries,
                "live_pids": sorted(self._alive),
                "maximum_allowed_sample_gap_ns": RSS_MAX_SAMPLE_GAP_NS,
                "maximum_cohort_components": {
                    str(pid): rss for pid, rss in self._maximum_components.items()
                },
                "maximum_cohort_rss_bytes": self._maximum,
                "sample_count": self._samples,
                "sampling_interval_ns": RSS_SAMPLE_INTERVAL_NS,
                "schema_version": RSS_TELEMETRY_SCHEMA_VERSION,
                "telemetry_complete": (
                    not self._alive and cadence_observed
                ),
            }


def validate_launcher_rss_report(
    report: Mapping[str, Any],
    *,
    effective_cap_bytes: int,
) -> None:
    """Require complete launcher telemetry and enforce its effective RSS cap."""

    if type(effective_cap_bytes) is not int or effective_cap_bytes < 1:
        raise PipelineRuntimeError(
            "launcher RSS validation received an invalid effective cap"
        )
    if report.get("telemetry_complete") is not True:
        raise PipelineRuntimeError(
            "process RSS telemetry is incomplete at coordinator exit",
            detail=json.dumps(
                dict(report),
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    maximum = report.get("maximum_cohort_rss_bytes")
    if type(maximum) is not int or maximum < 0:
        raise PipelineRuntimeError(
            "launcher RSS telemetry has an invalid maximum cohort value"
        )
    if maximum > effective_cap_bytes:
        raise PipelineRuntimeError(
            "aggregate process RSS cap was exceeded at coordinator exit",
            detail=(
                f"maximum_cohort_rss_bytes={maximum}, "
                f"effective_rss_cap_bytes={effective_cap_bytes}"
            ),
        )


class SelfRssReporter:
    """Report this process's ru_maxrss at least once per interval and at exit."""

    def __init__(
        self,
        callback: Callable[[int, int, bool, int], None],
        *,
        interval_seconds: float = RSS_SAMPLE_INTERVAL_SECONDS,
    ) -> None:
        if not (0 < interval_seconds <= 1.0):
            raise ValueError("RSS sampling interval must be in (0, 1]")
        self._callback = callback
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def _sample(self, final: bool) -> None:
        self._callback(
            os.getpid(),
            sample_self_rss_bytes(),
            final,
            time.monotonic_ns(),
        )

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._interval):
                self._sample(False)
        except BaseException as exc:  # reported synchronously by close()
            self._error = exc
            self._stop.set()

    def start(self) -> "SelfRssReporter":
        if self._thread is not None:
            raise RuntimeError("RSS reporter was already started")
        # Establish the first cadence point before returning control to the
        # caller.  Thread scheduling must not be able to delay initial
        # coverage while later, closely spaced shutdown samples appear valid.
        self._sample(False)
        self._thread = threading.Thread(target=self._run, name="rss-reporter", daemon=True)
        try:
            self._thread.start()
        except BaseException as exc:
            self._thread = None
            try:
                self._sample(True)
            except BaseException as final_exc:
                exc.add_note(
                    "final RSS sample after reporter startup failure also "
                    f"failed: {type(final_exc).__name__}: {final_exc}"
                )
            raise
        return self

    def close(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=max(2.0, self._interval * 2))
        if self._thread.is_alive():
            raise PipelineRuntimeError("RSS reporter did not stop")
        if self._error is not None:
            raise PipelineRuntimeError("RSS reporter failed", detail=str(self._error))
        self._sample(True)
        self._thread = None

    def __enter__(self) -> "SelfRssReporter":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


def wait4_and_record(
    pid: int,
    tracker: CohortRssTracker,
    *,
    options: int = 0,
) -> tuple[int, int, resource.struct_rusage]:
    waited_pid, status, child_rusage = os.wait4(pid, options)
    if waited_pid:
        tracker.record_wait4(waited_pid, child_rusage)
    return waited_pid, status, child_rusage


def _filesystem_type(path: os.PathLike[str] | str) -> str:
    target = os.path.abspath(os.fspath(path))
    system = platform.system()
    if system == "Darwin":
        try:
            completed = subprocess.run(
                ["/sbin/mount"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            best_mount = ""
            best_type = ""
            for line in completed.stdout.splitlines():
                prefix, separator, options = line.rpartition(" (")
                if not separator or not options.endswith(")"):
                    continue
                _, on_separator, mountpoint = prefix.partition(" on ")
                if not on_separator:
                    continue
                contained = (
                    target == mountpoint
                    or target.startswith(mountpoint.rstrip("/") + "/")
                    or mountpoint == "/"
                )
                if contained and len(mountpoint) >= len(best_mount):
                    best_mount = mountpoint
                    best_type = options[:-1].split(",", 1)[0].strip()
            if best_type:
                return best_type
        except (OSError, subprocess.SubprocessError):
            pass
    commands: list[list[str]]
    commands = [
        ["/usr/bin/stat", "-f", "-c", "%T", target],
        ["stat", "-f", "-c", "%T", target],
    ]
    for command in commands:
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            value = completed.stdout.strip()
            if value:
                return value
        except (OSError, subprocess.SubprocessError):
            continue
    return "unknown"


def _jax_config_value(jax: Any, name: str) -> Any:
    try:
        value = jax.config.read(name)
    except (AttributeError, KeyError):
        try:
            value = getattr(jax.config, name)
        except AttributeError:
            return None
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    return str(value)


def runtime_fingerprint(
    *,
    filesystem_path: os.PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Capture the runtime/numerical identity after cache policy is installed."""

    try:
        import jax
        import jax.numpy as jnp
        import jaxlib
        import numpy as np
    except Exception as exc:
        raise PipelineRuntimeError(
            "required numerical runtime is unavailable",
            detail=str(exc),
        ) from exc

    try:
        devices = []
        for device in jax.devices():
            devices.append(
                {
                    "device_kind": str(getattr(device, "device_kind", "")),
                    "id": int(getattr(device, "id", 0)),
                    "platform": str(getattr(device, "platform", "")),
                    "process_index": int(getattr(device, "process_index", 0)),
                }
            )
        smallest_subnormal = struct.unpack("<f", b"\x01\x00\x00\x00")[0]
        subnormal_value = jnp.asarray(smallest_subnormal, dtype=jnp.float32)

        def _f32_hex(value: Any) -> str:
            returned = np.asarray(jax.device_get(value), dtype=np.float32)
            return returned.astype("<f4", copy=False).tobytes().hex()

        # These compiled probes distinguish simple host/device transfer from
        # the host CPU backend's arithmetic subnormal/flush behavior.
        jit_times_one = jax.jit(
            lambda value: value * jnp.asarray(1.0, dtype=jnp.float32)
        )(subnormal_value)
        jit_plus_self = jax.jit(lambda value: value + value)(subnormal_value)
        jit_times_half = jax.jit(
            lambda value: value * jnp.asarray(0.5, dtype=jnp.float32)
        )(subnormal_value)
        uname = platform.uname()
        target_path = os.path.abspath(os.fspath(filesystem_path or Path.cwd()))
        fingerprint = {
            "architecture": platform.machine(),
            "byte_order": sys.byteorder,
            "filesystem": {
                "path": target_path,
                "type": _filesystem_type(target_path),
            },
            "jax": {
                "backend": jax.default_backend(),
                "config": {
                    name: _jax_config_value(jax, name)
                    for name in (
                        "jax_default_matmul_precision",
                        "jax_disable_jit",
                        "jax_enable_x64",
                        "jax_numpy_dtype_promotion",
                        "jax_numpy_rank_promotion",
                        "jax_platforms",
                    )
                },
                "devices": devices,
                "float32_subnormal_probe_le_hex": {
                    "direct_roundtrip": _f32_hex(subnormal_value),
                    "jit_smallest_plus_smallest": _f32_hex(jit_plus_self),
                    "jit_smallest_times_half": _f32_hex(jit_times_half),
                    "jit_smallest_times_one": _f32_hex(jit_times_one),
                },
                "version": str(jax.__version__),
                "x64_enabled": bool(jax.config.read("jax_enable_x64")),
            },
            "jaxlib_version": str(jaxlib.__version__),
            "locale": {
                "all": locale.setlocale(locale.LC_ALL, None),
                "preferred_encoding": locale.getpreferredencoding(False),
            },
            "known_nonfatal_environment_warnings": [
                {
                    "message": (
                        "Error while loading conda entry point: conda-build "
                        "(cannot import name 'tarfile' from 'backports')"
                    ),
                    "policy": "recorded-and-tolerated; environment left unchanged",
                    "source": "conda launcher",
                }
            ],
            "numpy_version": str(np.__version__),
            "numerical_environment": {
                key: os.environ.get(key) for key in NUMERICAL_ENVIRONMENT_KEYS
            },
            "os": {
                "mac_version": platform.mac_ver()[0],
                "name": os.name,
                "platform": platform.platform(),
                "release": uname.release,
                "system": uname.system,
                "version": uname.version,
            },
            "python": {
                "build": list(platform.python_build()),
                "executable": os.path.abspath(sys.executable),
                "implementation": platform.python_implementation(),
                "prefix": os.path.abspath(sys.prefix),
                "version": platform.python_version(),
                "version_full": sys.version,
            },
            "schema_version": RUNTIME_FINGERPRINT_SCHEMA_VERSION,
            "thread_environment": {
                key: os.environ.get(key) for key in THREAD_ENVIRONMENT_KEYS
            },
        }
    except Exception as exc:
        raise PipelineRuntimeError(
            "failed to capture runtime fingerprint",
            detail=str(exc),
        ) from exc
    # Prove now, rather than at manifest time, that the fingerprint is stable
    # canonical JSON and contains no nonfinite values.
    canonical_json_bytes(fingerprint)
    return fingerprint


def compare_runtime_fingerprints(
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> None:
    expected_bytes = canonical_json_bytes(expected)
    observed_bytes = canonical_json_bytes(observed)
    if expected_bytes != observed_bytes:
        raise PipelineRuntimeError(
            "runtime or numerical fingerprint changed during execution",
            detail=(
                f"before={sha256_bytes(expected_bytes)} "
                f"after={sha256_bytes(observed_bytes)}"
            ),
        )


def _is_declared_cache_path(relative_path: str) -> bool:
    normalized = relative_path.replace(os.sep, "/")
    if normalized.endswith((".pyc", ".pyo")):
        return True
    surrounded = f"/{normalized.lstrip('/')}/"
    return any(f"/{component}" in surrounded for component in PACKAGE_CACHE_EXCLUSIONS)


def _hash_regular_file(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        while True:
            data = os.read(fd, chunk_bytes)
            if not data:
                return digest.hexdigest()
            digest.update(data)
    finally:
        os.close(fd)


def _owned_path_record(prefix: Path, relative_path: str) -> dict[str, Any] | None:
    normalized = os.path.normpath(relative_path)
    if (
        os.path.isabs(normalized)
        or normalized == ".."
        or normalized.startswith(f"..{os.sep}")
        or _is_declared_cache_path(normalized)
    ):
        return None
    absolute = prefix / normalized
    try:
        entry_stat = os.lstat(absolute)
    except FileNotFoundError:
        return {"kind": "missing", "path": normalized}
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot inspect package-owned path", detail=f"{absolute}: {exc}"
        ) from exc
    if stat.S_ISREG(entry_stat.st_mode):
        try:
            digest = _hash_regular_file(absolute)
        except OSError as exc:
            raise ArtifactIntegrityError(
                "cannot hash package-owned file", detail=f"{absolute}: {exc}"
            ) from exc
        return {
            "kind": "file",
            "path": normalized,
            "sha256": digest,
            "size": entry_stat.st_size,
        }
    if stat.S_ISLNK(entry_stat.st_mode):
        try:
            target = os.readlink(absolute)
        except OSError as exc:
            raise ArtifactIntegrityError(
                "cannot read package-owned symlink", detail=f"{absolute}: {exc}"
            ) from exc
        return {
            "kind": "symlink",
            "path": normalized,
            "target_sha256": hashlib.sha256(os.fsencode(target)).hexdigest(),
        }
    if stat.S_ISDIR(entry_stat.st_mode):
        return None
    return {
        "kind": "special",
        "mode": stat.S_IFMT(entry_stat.st_mode),
        "path": normalized,
    }


def _conda_package_inventory(prefix: Path) -> list[dict[str, Any]] | None:
    metadata_dir = prefix / "conda-meta"
    if not metadata_dir.is_dir():
        return None
    packages: list[dict[str, Any]] = []
    for record_path in sorted(metadata_dir.glob("*.json"), key=lambda item: item.name):
        try:
            record_bytes = record_path.read_bytes()
            metadata = json.loads(record_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(
                "cannot read conda package metadata", detail=f"{record_path}: {exc}"
            ) from exc
        raw_paths: set[str] = set()
        for raw_path in metadata.get("files", ()):
            if isinstance(raw_path, str):
                raw_paths.add(raw_path)
        paths_data = metadata.get("paths_data", {})
        if isinstance(paths_data, dict):
            for item in paths_data.get("paths", ()):
                if isinstance(item, dict) and isinstance(item.get("_path"), str):
                    raw_paths.add(item["_path"])
        owned = []
        for raw_path in sorted(raw_paths):
            entry = _owned_path_record(prefix, raw_path)
            if entry is not None:
                owned.append(entry)
        packages.append(
            {
                "build": metadata.get("build"),
                "build_number": metadata.get("build_number"),
                "channel": metadata.get("channel"),
                "metadata_sha256": hashlib.sha256(record_bytes).hexdigest(),
                "name": metadata.get("name"),
                "owned_paths": owned,
                "record": record_path.name,
                "version": metadata.get("version"),
            }
        )
    return packages


def _python_distribution_inventory(prefix: Path) -> list[dict[str, Any]]:
    packages: list[dict[str, Any]] = []
    distributions = sorted(
        importlib.metadata.distributions(),
        key=lambda dist: (
            (dist.metadata.get("Name") or "").lower(),
            dist.version or "",
        ),
    )
    for distribution in distributions:
        name = distribution.metadata.get("Name") or ""
        owned = []
        for relative in sorted(distribution.files or (), key=lambda item: str(item)):
            absolute = Path(str(distribution.locate_file(relative)))
            try:
                relative_to_prefix = str(absolute.relative_to(prefix))
            except ValueError:
                continue
            entry = _owned_path_record(prefix, relative_to_prefix)
            if entry is not None:
                owned.append(entry)
        packages.append(
            {
                "name": name,
                "owned_paths": owned,
                "version": distribution.version,
            }
        )
    return packages


def package_inventory(
    *,
    prefix: os.PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Inventory packages and hash their currently installed owned files."""

    environment_prefix = Path(os.path.abspath(os.fspath(prefix or sys.prefix)))
    conda_packages = _conda_package_inventory(environment_prefix)
    python_distributions = _python_distribution_inventory(environment_prefix)
    sources = ["importlib.metadata"]
    if conda_packages is not None:
        sources.insert(0, "conda-meta")
    inventory = {
        "cache_exclusions": list(PACKAGE_CACHE_EXCLUSIONS) + ["*.pyc", "*.pyo"],
        "conda_packages": conda_packages or [],
        "inventory_sources": sources,
        "prefix": str(environment_prefix),
        "python_distributions": python_distributions,
        "schema_version": PACKAGE_INVENTORY_SCHEMA_VERSION,
    }
    canonical_json_bytes(inventory)
    return inventory


def package_inventory_hash(inventory: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(inventory))


def compare_package_inventories(
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> None:
    expected_hash = package_inventory_hash(expected)
    observed_hash = package_inventory_hash(observed)
    if expected_hash != observed_hash:
        raise ArtifactIntegrityError(
            "environment package inventory changed during execution",
            detail=f"before={expected_hash} after={observed_hash}",
        )


@dataclass
class BootstrapContext:
    """Resources held by the stdlib-only launcher for one public command."""

    command: str
    target: Path
    config_path: Path | None
    invocation_dir: Path
    scratch_dir: Path
    ownership_nonce: str
    lock_fd: int
    lock_path: Path
    lock_shared: bool
    environment_before: dict[str, str | None]
    host_rss_cap: HostRssCap
    package_inventory_before: dict[str, Any] | None = None
    runtime_fingerprint_before: dict[str, Any] | None = None
    rss_tracker: CohortRssTracker | None = None
    rss_report: dict[str, Any] | None = None
    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def run_dir(self) -> Path:
        return self.target

    def close(self) -> None:
        if self._closed:
            return
        cleanup_error: BaseException | None = None
        try:
            remove_owned_directory(
                self.invocation_dir,
                purpose="invoke",
                command=self.command,
                target=self.target,
                nonce=self.ownership_nonce,
            )
        except BaseException as exc:
            cleanup_error = exc
        try:
            import fcntl

            fcntl.flock(self.lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(self.lock_fd)
            self.lock_fd = -1
            self._closed = True
        if cleanup_error is not None:
            raise PipelineRuntimeError(
                "failed to clean the invocation-control directory",
                detail=str(cleanup_error),
            ) from cleanup_error

    def __enter__(self) -> "BootstrapContext":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def close_imported_runtimes() -> None:
    """Release runtime-owned caches without mutating the installed environment."""

    jax = sys.modules.get("jax")
    if jax is not None:
        clear_caches = getattr(jax, "clear_caches", None)
        if callable(clear_caches):
            try:
                clear_caches()
            except Exception as exc:
                raise PipelineRuntimeError(
                    "failed to close JAX runtime caches",
                    detail=str(exc),
                ) from exc


__all__ = [
    "BootstrapContext",
    "CACHE_ENVIRONMENT_KEYS",
    "CANONICAL_MAX_RSS_BYTES",
    "CohortRssTracker",
    "GIB",
    "HostRssCap",
    "NUMERICAL_ENVIRONMENT_KEYS",
    "PACKAGE_CACHE_EXCLUSIONS",
    "RssSample",
    "SelfRssReporter",
    "THREAD_ENVIRONMENT_KEYS",
    "canonical_host_rss_cap",
    "close_imported_runtimes",
    "compare_package_inventories",
    "compare_runtime_fingerprints",
    "detect_physical_memory",
    "normalized_rusage_maxrss",
    "package_inventory",
    "package_inventory_hash",
    "runtime_fingerprint",
    "sample_self_rss_bytes",
    "validate_launcher_rss_report",
    "wait4_and_record",
]
