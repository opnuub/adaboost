"""Strict versioned configuration parsing and effective identity."""

from __future__ import annotations

import copy
import json
import math
import os
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .encoding import (
    SourceValidationError,
    scan_encoded_source_for_preflight,
)
from .errors import ArtifactIntegrityError, ConfigurationError
from .feature_contracts import (
    BUDOUX_LEGACY_V1,
    SUPPORTED_FEATURE_CONTRACTS,
)
from .fsutil import (
    canonical_json_bytes,
    scan_utf8_source,
    sha256_bytes,
    validate_contained_path,
)
from .runtime import canonical_host_rss_cap


SCHEMA_VERSION = 1
LATEST_SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION, LATEST_SCHEMA_VERSION})
SUPPORTED_SOURCE_KINDS = frozenset({"segmented_text", "encoded_tsv"})
PROJECT_ROOT = Path(os.path.abspath(Path(__file__).parent.parent))
RUNS_ROOT = PROJECT_ROOT / "runs"
INT32_MAX = (1 << 31) - 1
UINT32_MAX = (1 << 32) - 1
INT64_MAX = (1 << 63) - 1

_TOP_LEVEL_KEYS = frozenset(
    {"schema_version", "source", "output", "preparation", "training", "resources"}
)
_SOURCE_KEYS_BY_VERSION = {
    1: frozenset({"path", "kind", "encoding", "label_scale"}),
    2: frozenset(
        {"path", "kind", "encoding", "label_scale", "feature_contract"}
    ),
}
_SECTION_KEYS: dict[str, frozenset[str]] = {
    "source": _SOURCE_KEYS_BY_VERSION[1],
    "output": frozenset({"run_dir", "model_scale"}),
    "preparation": frozenset(
        {"conflict_threshold", "feature_threshold", "encoded_chunk_bytes", "max_record_bytes"}
    ),
    "training": frozenset({"rounds", "checkpoint_every_rounds"}),
    "resources": frozenset(
        {
            "workers",
            "shard_target_bytes",
            "feature_block_size",
            "active_data_buffer_bytes",
            "queue_capacity_items",
            "queue_message_bytes",
            "queue_capacity_bytes",
            "rss_cap_bytes",
            "retained_artifact_cap_bytes",
            "minimum_free_disk_bytes",
        }
    ),
}
_BYTE_FIELDS = (
    ("preparation", "encoded_chunk_bytes"),
    ("preparation", "max_record_bytes"),
    ("resources", "shard_target_bytes"),
    ("resources", "active_data_buffer_bytes"),
    ("resources", "queue_message_bytes"),
    ("resources", "queue_capacity_bytes"),
    ("resources", "rss_cap_bytes"),
    ("resources", "retained_artifact_cap_bytes"),
    ("resources", "minimum_free_disk_bytes"),
)


class _DuplicateKey(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON number {value!r} is forbidden")


def strict_json_loads(text: str, *, description: str = "configuration") -> Any:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (_DuplicateKey, ValueError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"invalid {description} JSON", detail=str(exc)) from exc
    _reject_nonfinite_tree(value, description)
    return value


def strict_json_load(
    path: os.PathLike[str] | str,
    *,
    description: str = "configuration",
    nofollow: bool = False,
) -> Any:
    file_path = Path(os.path.abspath(os.fspath(path)))
    try:
        if nofollow:
            fd = os.open(
                file_path,
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
            )
            try:
                opened_stat = os.fstat(fd)
                if not stat.S_ISREG(opened_stat.st_mode):
                    raise OSError("path is not a regular file")
                chunks: list[bytes] = []
                while True:
                    chunk = os.read(fd, 1024 * 1024)
                    if not chunk:
                        break
                    chunks.append(chunk)
                raw = b"".join(chunks)
            finally:
                os.close(fd)
        else:
            raw = file_path.read_bytes()
    except OSError as exc:
        raise ConfigurationError(
            f"cannot read {description}",
            detail=f"{file_path}: {exc}",
        ) from exc
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ConfigurationError(
            f"{description} is not strict UTF-8",
            detail=str(exc),
        ) from exc
    return strict_json_loads(text, description=description)


def _reject_nonfinite_tree(value: Any, description: str, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigurationError(f"{description} contains a nonfinite number", detail=path)
    if isinstance(value, str):
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ConfigurationError(
                f"{description} contains an invalid Unicode scalar value",
                detail=path,
            ) from exc
    if isinstance(value, dict):
        for key, child in value.items():
            _reject_nonfinite_tree(key, description, f"{path}.<key>")
            _reject_nonfinite_tree(child, description, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_nonfinite_tree(child, description, f"{path}[{index}]")


def _require_exact_keys(value: Any, expected: frozenset[str], path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{path} must be a JSON object")
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise ConfigurationError(f"{path} is missing required fields", detail=", ".join(missing))
    if unknown:
        raise ConfigurationError(f"{path} contains unknown fields", detail=", ".join(unknown))
    return value


def _require_integer(
    value: Any,
    path: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if type(value) is not int:
        raise ConfigurationError(f"{path} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        upper = "unbounded" if maximum is None else str(maximum)
        raise ConfigurationError(
            f"{path} is outside the permitted range",
            detail=f"expected [{minimum}, {upper}], got {value}",
        )
    return value


def _require_number(value: Any, path: str, *, minimum: float, maximum: float) -> float:
    if type(value) not in {int, float}:
        raise ConfigurationError(f"{path} must be a finite JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigurationError(f"{path} must be finite")
    if result < minimum or result > maximum:
        raise ConfigurationError(
            f"{path} is outside the permitted range",
            detail=f"expected [{minimum}, {maximum}], got {value}",
        )
    return result


def _require_string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ConfigurationError(f"{path} must be a string")
    if not value:
        raise ConfigurationError(f"{path} must not be empty")
    if "\x00" in value:
        raise ConfigurationError(f"{path} contains a NUL byte")
    return value


def _resolve_source_path(raw: str, config_path: Path) -> Path:
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = config_path.parent / candidate
    # Source symlinks are not forbidden.  Resolve them now so subsequent stable
    # descriptor checks name the effective input rather than an alias.
    try:
        return candidate.resolve(strict=False)
    except OSError as exc:
        raise ConfigurationError("cannot resolve source.path", detail=str(exc)) from exc


def _resolve_run_path(raw: str, config_path: Path, runs_root: Path) -> Path:
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = config_path.parent / candidate
    return validate_contained_path(
        candidate,
        runs_root,
        final_may_be_missing=True,
        final_must_be_directory=True,
    )


@dataclass(frozen=True)
class ResolvedConfig(Mapping[str, Any]):
    """Validated effective configuration and its canonical content identity."""

    _data: dict[str, Any]
    canonical_bytes: bytes
    config_hash: str
    config_path: Path
    source_path: Path
    run_dir: Path
    requested_rss_cap_bytes: int
    canonical_host_rss_cap_bytes: int
    physical_memory_bytes: int | None
    physical_memory_detection: str

    def __getitem__(self, key: str) -> Any:
        return copy.deepcopy(self._data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def data(self) -> dict[str, Any]:
        """A defensive copy; the hashed effective configuration is immutable."""

        return copy.deepcopy(self._data)

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    @property
    def effective_config(self) -> dict[str, Any]:
        return self.as_dict()

    @property
    def canonical_config_hash(self) -> str:
        return self.config_hash


def _validate_declared_source(
    path: Path,
    *,
    source_kind: str,
    feature_contract: str,
    label_scale: int,
    max_record_bytes: int,
    chunk_bytes: int,
) -> None:
    if source_kind == "encoded_tsv":
        try:
            scan_encoded_source_for_preflight(
                path,
                label_scale=label_scale,
                feature_contract=feature_contract,
                max_record_bytes=max_record_bytes,
            )
        except SourceValidationError as exc:
            raise ConfigurationError(
                "encoded TSV source validation failed",
                detail=str(exc),
            ) from exc
        return
    scan_utf8_source(
        path,
        reject_tabs=True,
        chunk_bytes=chunk_bytes,
    )


def resolve_config_data(
    value: Any,
    *,
    config_path: os.PathLike[str] | str,
    validate_source: bool = True,
    runs_root: os.PathLike[str] | str = RUNS_ROOT,
    host_rss_cap_bytes: int | None = None,
    logical_cpu_count: int | None = None,
) -> ResolvedConfig:
    """Validate a decoded strict versioned object and resolve effective values."""

    document = _require_exact_keys(value, _TOP_LEVEL_KEYS, "configuration")
    schema_version = document["schema_version"]
    if (
        type(schema_version) is not int
        or schema_version not in SUPPORTED_SCHEMA_VERSIONS
    ):
        raise ConfigurationError(
            "schema_version must be the integer 1 or 2"
        )
    sections: dict[str, dict[str, Any]] = {}
    for section_name, expected_keys in _SECTION_KEYS.items():
        if section_name == "source":
            expected_keys = _SOURCE_KEYS_BY_VERSION[schema_version]
        sections[section_name] = _require_exact_keys(
            document[section_name], expected_keys, section_name
        )

    source = sections["source"]
    output = sections["output"]
    preparation = sections["preparation"]
    training = sections["training"]
    resources = sections["resources"]

    source_raw_path = _require_string(source["path"], "source.path")
    source_kind = source["kind"]
    if not isinstance(source_kind, str):
        raise ConfigurationError("source.kind must be a string")
    if schema_version == 1:
        if source_kind != "segmented_text":
            raise ConfigurationError(
                "schema-v1 source.kind must equal 'segmented_text'"
            )
        feature_contract = BUDOUX_LEGACY_V1
    else:
        if source_kind not in SUPPORTED_SOURCE_KINDS:
            raise ConfigurationError(
                "schema-v2 source.kind must equal "
                "'segmented_text' or 'encoded_tsv'"
            )
        feature_contract = source["feature_contract"]
        if (
            not isinstance(feature_contract, str)
            or feature_contract not in SUPPORTED_FEATURE_CONTRACTS
        ):
            raise ConfigurationError(
                "source.feature_contract must equal "
                "'budoux_legacy_v1' or 'cjk_radid_u16_v1'"
            )
    if source["encoding"] != "utf-8" or type(source["encoding"]) is not str:
        raise ConfigurationError("source.encoding must equal 'utf-8'")
    label_scale = _require_integer(
        source["label_scale"], "source.label_scale", minimum=1, maximum=INT32_MAX
    )
    run_raw_path = _require_string(output["run_dir"], "output.run_dir")
    model_scale = _require_integer(
        output["model_scale"], "output.model_scale", minimum=1, maximum=INT32_MAX
    )
    conflict_threshold = _require_number(
        preparation["conflict_threshold"],
        "preparation.conflict_threshold",
        minimum=0.5,
        maximum=1.0,
    )
    feature_threshold = _require_integer(
        preparation["feature_threshold"],
        "preparation.feature_threshold",
        minimum=0,
    )
    rounds = _require_integer(training["rounds"], "training.rounds", minimum=1, maximum=INT32_MAX)
    checkpoint_every = _require_integer(
        training["checkpoint_every_rounds"],
        "training.checkpoint_every_rounds",
        minimum=1,
        maximum=INT32_MAX,
    )
    if checkpoint_every > rounds:
        raise ConfigurationError(
            "training.checkpoint_every_rounds must not exceed training.rounds"
        )

    detected_cpus = logical_cpu_count if logical_cpu_count is not None else (os.cpu_count() or 1)
    if type(detected_cpus) is not int or detected_cpus < 1:
        detected_cpus = 1
    workers = _require_integer(
        resources["workers"], "resources.workers", minimum=1, maximum=detected_cpus
    )
    feature_block_size = _require_integer(
        resources["feature_block_size"],
        "resources.feature_block_size",
        minimum=1,
        maximum=UINT32_MAX,
    )
    queue_capacity_items = _require_integer(
        resources["queue_capacity_items"],
        "resources.queue_capacity_items",
        minimum=1,
        maximum=INT64_MAX,
    )
    byte_values: dict[tuple[str, str], int] = {}
    for section_name, field_name in _BYTE_FIELDS:
        section = sections[section_name]
        byte_values[(section_name, field_name)] = _require_integer(
            section[field_name],
            f"{section_name}.{field_name}",
            minimum=1,
            maximum=INT64_MAX,
        )

    max_record = byte_values[("preparation", "max_record_bytes")]
    encoded_chunk = byte_values[("preparation", "encoded_chunk_bytes")]
    active_buffer = byte_values[("resources", "active_data_buffer_bytes")]
    if not max_record <= encoded_chunk <= active_buffer:
        raise ConfigurationError(
            "byte-buffer relationship is invalid",
            detail=(
                "require preparation.max_record_bytes <= "
                "preparation.encoded_chunk_bytes <= resources.active_data_buffer_bytes"
            ),
        )
    if queue_capacity_items > 2 * workers:
        raise ConfigurationError(
            "resources.queue_capacity_items must not exceed 2 * resources.workers"
        )
    queue_message = byte_values[("resources", "queue_message_bytes")]
    queue_capacity = byte_values[("resources", "queue_capacity_bytes")]
    if not queue_message <= queue_capacity <= active_buffer:
        raise ConfigurationError(
            "queue byte relationship is invalid",
            detail=(
                "require resources.queue_message_bytes <= resources.queue_capacity_bytes "
                "<= resources.active_data_buffer_bytes"
            ),
        )

    cap_info = canonical_host_rss_cap()
    canonical_cap = cap_info.cap_bytes if host_rss_cap_bytes is None else host_rss_cap_bytes
    if type(canonical_cap) is not int or canonical_cap < 1:
        raise ConfigurationError("canonical host RSS cap is unavailable")
    requested_cap = byte_values[("resources", "rss_cap_bytes")]
    if requested_cap > canonical_cap:
        raise ConfigurationError(
            "resources.rss_cap_bytes exceeds the canonical host cap",
            detail=f"requested {requested_cap}, canonical cap {canonical_cap}",
        )
    effective_cap = min(requested_cap, canonical_cap)

    config_file = Path(os.path.abspath(os.fspath(config_path)))
    root_path = Path(os.path.abspath(os.fspath(runs_root)))
    source_path = _resolve_source_path(source_raw_path, config_file)
    run_dir = _resolve_run_path(run_raw_path, config_file, root_path)
    if validate_source:
        _validate_declared_source(
            source_path,
            source_kind=source_kind,
            feature_contract=feature_contract,
            label_scale=label_scale,
            max_record_bytes=max_record,
            chunk_bytes=min(active_buffer, 1024 * 1024),
        )

    effective_source: dict[str, Any] = {
        "path": str(source_path),
        "kind": source_kind,
        "encoding": "utf-8",
        "label_scale": label_scale,
    }
    if schema_version == 2:
        effective_source["feature_contract"] = feature_contract
    effective = {
        "schema_version": schema_version,
        "source": effective_source,
        "output": {
            "run_dir": str(run_dir),
            "model_scale": model_scale,
        },
        "preparation": {
            "conflict_threshold": conflict_threshold,
            "feature_threshold": feature_threshold,
            "encoded_chunk_bytes": encoded_chunk,
            "max_record_bytes": max_record,
        },
        "training": {
            "rounds": rounds,
            "checkpoint_every_rounds": checkpoint_every,
        },
        "resources": {
            "workers": workers,
            "shard_target_bytes": byte_values[("resources", "shard_target_bytes")],
            "feature_block_size": feature_block_size,
            "active_data_buffer_bytes": active_buffer,
            "queue_capacity_items": queue_capacity_items,
            "queue_message_bytes": queue_message,
            "queue_capacity_bytes": queue_capacity,
            "rss_cap_bytes": effective_cap,
            "retained_artifact_cap_bytes": byte_values[
                ("resources", "retained_artifact_cap_bytes")
            ],
            "minimum_free_disk_bytes": byte_values[("resources", "minimum_free_disk_bytes")],
        },
    }
    canonical = canonical_json_bytes(effective)
    return ResolvedConfig(
        _data=effective,
        canonical_bytes=canonical,
        config_hash=sha256_bytes(canonical),
        config_path=config_file,
        source_path=source_path,
        run_dir=run_dir,
        requested_rss_cap_bytes=requested_cap,
        canonical_host_rss_cap_bytes=canonical_cap,
        physical_memory_bytes=cap_info.physical_memory_bytes,
        physical_memory_detection=(
            cap_info.detection_method
            if host_rss_cap_bytes is None
            else "private-test-override"
        ),
    )


def load_config(
    path: os.PathLike[str] | str,
    *,
    validate_source: bool = True,
    runs_root: os.PathLike[str] | str = RUNS_ROOT,
    host_rss_cap_bytes: int | None = None,
    logical_cpu_count: int | None = None,
) -> ResolvedConfig:
    config_path = Path(os.path.abspath(os.fspath(path)))
    value = strict_json_load(config_path)
    return resolve_config_data(
        value,
        config_path=config_path,
        validate_source=validate_source,
        runs_root=runs_root,
        host_rss_cap_bytes=host_rss_cap_bytes,
        logical_cpu_count=logical_cpu_count,
    )


def load_run_config(
    run_dir: os.PathLike[str] | str,
    *,
    validate_source: bool = False,
    runs_root: os.PathLike[str] | str = RUNS_ROOT,
    host_rss_cap_bytes: int | None = None,
    logical_cpu_count: int | None = None,
) -> ResolvedConfig:
    """Load and authenticate the effective configuration embedded in RUN.json."""

    validated_run = validate_contained_path(
        run_dir,
        runs_root,
        final_may_be_missing=False,
        final_must_be_directory=True,
    )
    run_manifest_path = validated_run / "RUN.json"
    try:
        manifest_stat = os.lstat(run_manifest_path)
    except OSError as exc:
        raise ArtifactIntegrityError(
            "RUN.json is unavailable",
            detail=f"{run_manifest_path}: {exc}",
        ) from exc
    if stat.S_ISLNK(manifest_stat.st_mode) or not stat.S_ISREG(manifest_stat.st_mode):
        raise ArtifactIntegrityError("RUN.json must be a nonsymlinked regular file")
    try:
        manifest = strict_json_load(
            run_manifest_path,
            description="RUN manifest",
            nofollow=True,
        )
    except ConfigurationError as exc:
        raise ArtifactIntegrityError("RUN.json is not valid strict JSON", detail=str(exc)) from exc
    if not isinstance(manifest, dict):
        raise ArtifactIntegrityError("RUN.json must be a JSON object")
    effective = manifest.get("resolved_effective_config")
    if effective is None:
        # Accept the shorter spelling as an explicit compatibility surface for
        # early internal manifests; public configuration itself remains strict.
        effective = manifest.get("effective_config")
    if effective is None:
        raise ArtifactIntegrityError(
            "RUN.json does not contain its resolved effective configuration"
        )
    try:
        resolved = resolve_config_data(
            effective,
            config_path=run_manifest_path,
            validate_source=False,
            runs_root=runs_root,
            host_rss_cap_bytes=host_rss_cap_bytes,
            logical_cpu_count=logical_cpu_count,
        )
    except ConfigurationError as exc:
        raise ArtifactIntegrityError(
            "RUN.json contains an invalid effective configuration",
            detail=str(exc),
        ) from exc
    if resolved.run_dir != validated_run:
        raise ArtifactIntegrityError(
            "RUN.json effective run directory does not match the selected run",
            detail=f"{resolved.run_dir} != {validated_run}",
        )
    recorded_hash = manifest.get("canonical_configuration_hash", manifest.get("config_hash"))
    if not isinstance(recorded_hash, str):
        raise ArtifactIntegrityError("RUN.json does not contain a canonical configuration hash")
    if recorded_hash != resolved.config_hash:
        raise ArtifactIntegrityError(
            "RUN.json canonical configuration hash mismatch",
            detail=f"recorded {recorded_hash}, computed {resolved.config_hash}",
        )
    if validate_source:
        source = resolved["source"]
        _validate_declared_source(
            resolved.source_path,
            source_kind=str(source["kind"]),
            feature_contract=str(
                source.get("feature_contract", BUDOUX_LEGACY_V1)
            ),
            label_scale=int(source["label_scale"]),
            max_record_bytes=int(
                resolved["preparation"]["max_record_bytes"]
            ),
            chunk_bytes=min(
                int(resolved["resources"]["active_data_buffer_bytes"]),
                1024 * 1024,
            ),
        )
    return resolved


def derive_benchmark_child_config(
    parent: ResolvedConfig,
    *,
    child_run_dir: os.PathLike[str] | str,
    workers: int | None = None,
    validate_source: bool = True,
) -> ResolvedConfig:
    """Materialize and normally validate a strict benchmark child config."""

    derived = parent.as_dict()
    derived["output"]["run_dir"] = os.fspath(child_run_dir)
    if workers is not None:
        derived["resources"]["workers"] = workers
    return resolve_config_data(
        derived,
        config_path=parent.config_path,
        validate_source=validate_source,
        runs_root=RUNS_ROOT,
        host_rss_cap_bytes=parent.canonical_host_rss_cap_bytes,
    )


__all__ = [
    "INT32_MAX",
    "INT64_MAX",
    "LATEST_SCHEMA_VERSION",
    "PROJECT_ROOT",
    "RUNS_ROOT",
    "ResolvedConfig",
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "SUPPORTED_SOURCE_KINDS",
    "UINT32_MAX",
    "derive_benchmark_child_config",
    "load_config",
    "load_run_config",
    "resolve_config_data",
    "strict_json_load",
    "strict_json_loads",
]
