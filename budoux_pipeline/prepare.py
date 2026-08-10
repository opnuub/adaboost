"""Restartable preparation-stage orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable

from .encoding import (
    SourceIdentity,
    encode_to_chunks,
    rechunk_encoded_to_chunks,
    scan_encoded_source_for_preflight,
    scan_source,
)
from .feature_contracts import BUDOUX_LEGACY_V1
from .external import (
    build_feature_catalogue,
    map_and_group_records,
    resolve_conflicts,
)
from .fsutil import rename_noreplace
from .storage import BYTE_ORDER, SCHEMA_VERSION, build_shards

PREPARATION_MANIFEST_SCHEMA = 1
_NULL_PARENT = "0" * 64
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_MAX_STAGE_MANIFEST_BYTES = 8 * 1024 * 1024
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STAGE_MANIFEST_FIELDS = frozenset({
    "schema_version",
    "stage",
    "canonical_configuration_hash",
    "implementation_source_digest",
    "runtime_fingerprint",
    "resolved_source_hash",
    "resolved_source_identity",
    "parent_stage_manifest_hash",
    "input_identities",
    "outputs",
    "record_counts",
    "ordering_parameters",
})


class PreparationError(ValueError):
    """Preparation cannot safely publish or reuse an artifact."""


@dataclass(frozen=True, slots=True)
class _Stage:
    name: str
    path: Path
    manifest: dict[str, Any]
    manifest_hash: str


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    return str(value)


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        _jsonable(value),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _config_data(config: object) -> Mapping[str, Any]:
    data = getattr(config, "data", config)
    if not isinstance(data, Mapping):
        raise TypeError("config must be a mapping or expose a mapping .data")
    return data


def _nested(mapping: Mapping[str, Any], *keys: str) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            raise PreparationError(
                f"resolved config is missing {'.'.join(keys)}"
            )
        current = current[key]
    return current


def _config_hash(config: object, data: Mapping[str, Any]) -> str:
    supplied = getattr(config, "config_hash", None)
    if supplied is None and isinstance(config, Mapping):
        supplied = config.get("config_hash")
    if supplied is not None:
        if isinstance(supplied, bytes):
            supplied = supplied.hex()
        supplied = str(supplied)
        if len(supplied) != 64:
            raise PreparationError("canonical configuration hash is invalid")
        return supplied
    return hashlib.sha256(_canonical_json_bytes(data)).hexdigest()


def _source_path(config: object, data: Mapping[str, Any]) -> Path:
    supplied = getattr(config, "source_path", None)
    if supplied is None:
        supplied = _nested(data, "source", "path")
    return Path(supplied).resolve(strict=True)


def _open_regular(path: Path) -> int:
    absolute = Path(os.path.abspath(path))
    parent_descriptor = _open_directory_nofollow(absolute.parent)
    try:
        descriptor = os.open(
            absolute.name,
            os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_descriptor,
        )
    except OSError as exc:
        os.close(parent_descriptor)
        raise PreparationError(f"cannot safely open stage file: {path}") from exc
    os.close(parent_descriptor)
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode):
        os.close(descriptor)
        raise PreparationError(f"stage entry is not a regular file: {path}")
    return descriptor


def _open_directory_nofollow(path: Path) -> int:
    absolute = Path(os.path.abspath(path))
    parts = absolute.parts
    if not parts:
        raise PreparationError(f"invalid stage directory path: {path}")
    descriptor: int | None = None
    try:
        descriptor = os.open(
            parts[0],
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
        )
        for component in parts[1:]:
            next_descriptor = os.open(
                component,
                os.O_RDONLY
                | _O_DIRECTORY
                | _O_NOFOLLOW
                | _O_CLOEXEC,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = next_descriptor
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        raise PreparationError(
            f"cannot safely open stage directory: {path}"
        ) from exc
    assert descriptor is not None
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise PreparationError(f"stage entry is not a directory: {path}")
    return descriptor


def _read_regular_bytes(path: Path, *, maximum_bytes: int) -> bytes:
    descriptor = _open_regular(path)
    try:
        info = os.fstat(descriptor)
        if info.st_size > maximum_bytes:
            raise PreparationError(f"stage file is unexpectedly large: {path}")
        chunks: list[bytes] = []
        remaining = maximum_bytes + 1
        while remaining:
            block = os.read(descriptor, min(64 * 1024, remaining))
            if not block:
                break
            chunks.append(block)
            remaining -= len(block)
        raw = b"".join(chunks)
        if len(raw) > maximum_bytes:
            raise PreparationError(f"stage file is unexpectedly large: {path}")
        return raw
    finally:
        os.close(descriptor)


def _digest_file(path: Path, *, buffer_bytes: int) -> tuple[int, str]:
    if type(buffer_bytes) is not int or buffer_bytes <= 0:
        raise PreparationError("stage hash buffer must be a positive integer")
    digest = hashlib.sha256()
    size = 0
    descriptor = _open_regular(path)
    try:
        while True:
            block = os.read(descriptor, buffer_bytes)
            if not block:
                break
            digest.update(block)
            size += len(block)
    finally:
        os.close(descriptor)
    return size, digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = _open_directory_nofollow(path)
    try:
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise PreparationError(f"stage entry is not a directory: {path}")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _tree_inventory(root: Path) -> tuple[set[str], set[str]]:
    files: set[str] = set()
    directories: set[str] = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError as exc:
            raise PreparationError(
                f"cannot inspect stage directory: {directory}"
            ) from exc
        for entry in entries:
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise PreparationError(
                    f"cannot inspect stage entry: {path}"
                ) from exc
            if stat.S_ISLNK(info.st_mode):
                raise PreparationError("stage output contains a symlink")
            if stat.S_ISDIR(info.st_mode):
                directories.add(relative)
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                files.add(relative)
            else:
                raise PreparationError(
                    f"stage output contains a special file: {relative}"
                )
    return files, directories


def _expected_directories(files: set[str]) -> set[str]:
    result: set[str] = set()
    for relative in files:
        parent = Path(relative).parent
        while parent != Path("."):
            result.add(parent.as_posix())
            parent = parent.parent
    return result


def _fsync_tree(root: Path) -> None:
    files, directories = _tree_inventory(root)
    for relative in sorted(files):
        descriptor = _open_regular(root / relative)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    for relative in sorted(
        directories,
        key=lambda value: (len(Path(value).parts), value),
        reverse=True,
    ):
        _fsync_directory(root / relative)
    _fsync_directory(root)


def _output_identities(
    stage_root: Path,
    *,
    buffer_bytes: int,
) -> list[dict[str, Any]]:
    files, directories = _tree_inventory(stage_root)
    if directories != _expected_directories(files):
        raise PreparationError("stage contains an unmanifestable empty directory")
    outputs: list[dict[str, Any]] = []
    for relative in sorted(files):
        if relative == "MANIFEST.json":
            continue
        path = stage_root / relative
        size, digest = _digest_file(path, buffer_bytes=buffer_bytes)
        outputs.append({
            "path": relative,
            "size": size,
            "sha256": digest,
        })
    return outputs


def _safe_directory(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)


def _path_exists_without_following(path: Path) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise PreparationError(f"cannot inspect stage path: {path}") from exc
    return True


def _parse_manifest(raw: bytes) -> dict[str, Any]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise PreparationError("duplicate key in stage manifest")
            result[key] = value
        return result

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError("invalid stage manifest JSON") from exc
    if not isinstance(value, dict):
        raise PreparationError("stage manifest is not an object")
    if _canonical_json_bytes(value) != raw:
        raise PreparationError("stage manifest is not canonical JSON")
    return value


def _write_mirror(manifests_root: Path, stage: _Stage, raw: bytes) -> None:
    destination = manifests_root / f"{stage.name}.json"
    if _path_exists_without_following(destination):
        if (
            _read_regular_bytes(
                destination,
                maximum_bytes=_MAX_STAGE_MANIFEST_BYTES,
            )
            != raw
        ):
            raise PreparationError("stage manifest mirror disagrees")
        return
    temporary = manifests_root / f".{stage.name}-{secrets.token_hex(8)}.tmp"
    descriptor = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "wb", buffering=0) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    try:
        try:
            rename_noreplace(temporary, destination)
        except FileExistsError:
            if (
                _read_regular_bytes(
                    destination,
                    maximum_bytes=_MAX_STAGE_MANIFEST_BYTES,
                )
                != raw
            ):
                raise PreparationError(
                    "stage manifest mirror disagrees"
                ) from None
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_directory(manifests_root)


def _verify_stage(
    path: Path,
    name: str,
    *,
    expected: Mapping[str, Any],
    manifests_root: Path,
    hash_buffer_bytes: int,
) -> _Stage:
    if not _safe_directory(path):
        raise PreparationError(f"completed stage is not a safe directory: {name}")
    manifest_path = path / "MANIFEST.json"
    raw = _read_regular_bytes(
        manifest_path,
        maximum_bytes=_MAX_STAGE_MANIFEST_BYTES,
    )
    manifest = _parse_manifest(raw)
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise PreparationError(
                f"completed stage {name} has changed identity field {key}"
            )
    if manifest.get("schema_version") != PREPARATION_MANIFEST_SCHEMA:
        raise PreparationError(f"unsupported preparation manifest for {name}")
    if manifest.get("stage") != name:
        raise PreparationError("stage name and manifest disagree")
    if set(manifest) != _STAGE_MANIFEST_FIELDS:
        raise PreparationError("stage manifest fields are incomplete or unknown")
    if (
        not isinstance(manifest.get("input_identities"), dict)
        or not isinstance(manifest.get("record_counts"), dict)
        or not isinstance(manifest.get("ordering_parameters"), dict)
    ):
        raise PreparationError("stage manifest metadata is invalid")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise PreparationError("stage output inventory is missing")
    recorded_paths: set[str] = set()
    ordered_paths: list[str] = []
    for output in outputs:
        if (
            not isinstance(output, dict)
            or set(output) != {"path", "size", "sha256"}
        ):
            raise PreparationError("invalid stage output entry")
        relative = output.get("path")
        size_value = output.get("size")
        digest_value = output.get("sha256")
        if (
            not isinstance(relative, str)
            or not relative
            or relative.startswith("/")
            or Path(relative).as_posix() != relative
            or ".." in Path(relative).parts
            or "." in Path(relative).parts
            or relative == "MANIFEST.json"
            or relative in recorded_paths
            or type(size_value) is not int
            or size_value < 0
            or not isinstance(digest_value, str)
            or _LOWER_SHA256_RE.fullmatch(digest_value) is None
        ):
            raise PreparationError("unsafe stage output path")
        recorded_paths.add(relative)
        ordered_paths.append(relative)
        artifact = path / relative
        size, digest = _digest_file(
            artifact,
            buffer_bytes=hash_buffer_bytes,
        )
        if size != size_value or digest != digest_value:
            raise PreparationError(f"stage output identity changed: {relative}")
    if ordered_paths != sorted(ordered_paths):
        raise PreparationError("stage output inventory order is noncanonical")
    actual_files, actual_directories = _tree_inventory(path)
    if actual_files != recorded_paths | {"MANIFEST.json"}:
        raise PreparationError("stage contains unmanifested output files")
    if actual_directories != _expected_directories(actual_files):
        raise PreparationError("stage contains unmanifested output directories")
    stage = _Stage(name, path, manifest, hashlib.sha256(raw).hexdigest())
    _write_mirror(manifests_root, stage, raw)
    return stage


def _publish_stage(
    prepared_root: Path,
    manifests_root: Path,
    name: str,
    *,
    identity: Mapping[str, Any],
    inputs: Mapping[str, Any],
    ordering: Mapping[str, Any],
    hash_buffer_bytes: int,
    build: Callable[[Path], Mapping[str, Any]],
) -> _Stage:
    final_path = prepared_root / name
    expected = dict(identity)
    if _path_exists_without_following(final_path):
        return _verify_stage(
            final_path,
            name,
            expected=expected,
            manifests_root=manifests_root,
            hash_buffer_bytes=hash_buffer_bytes,
        )
    temporary = prepared_root / f".{name}-{secrets.token_hex(12)}.tmp"
    temporary.mkdir(mode=0o700)
    try:
        summary = _jsonable(build(temporary))
        outputs = _output_identities(
            temporary,
            buffer_bytes=hash_buffer_bytes,
        )
        manifest = {
            "schema_version": PREPARATION_MANIFEST_SCHEMA,
            "stage": name,
            **identity,
            "input_identities": _jsonable(inputs),
            "outputs": outputs,
            "record_counts": summary,
            "ordering_parameters": _jsonable(ordering),
        }
        raw = _canonical_json_bytes(manifest)
        manifest_path = temporary / "MANIFEST.json"
        descriptor = os.open(
            manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        with os.fdopen(descriptor, "wb", buffering=0) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(manifest_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        _fsync_tree(temporary)
        try:
            rename_noreplace(temporary, final_path)
        except FileExistsError as exc:
            raise PreparationError(
                f"stage publication target appeared concurrently: {name}"
            ) from exc
        _fsync_directory(prepared_root)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    stage = _Stage(
        name,
        final_path,
        manifest,
        hashlib.sha256(raw).hexdigest(),
    )
    _write_mirror(manifests_root, stage, raw)
    return stage


def _stage_identity(
    *,
    config_hash: str,
    source: SourceIdentity,
    runtime_fingerprint: Any,
    implementation_digest: str,
    parent_hash: str,
) -> dict[str, Any]:
    return {
        "canonical_configuration_hash": config_hash,
        "implementation_source_digest": implementation_digest,
        "runtime_fingerprint": _jsonable(runtime_fingerprint),
        "resolved_source_hash": source.sha256,
        "resolved_source_identity": source.to_dict(),
        "parent_stage_manifest_hash": parent_hash,
    }


def _chunk_paths(stage: _Stage) -> tuple[Path, ...]:
    paths = [
        stage.path / output["path"]
        for output in stage.manifest["outputs"]
        if output["path"].endswith(".tsv")
    ]
    return tuple(sorted(paths))


def prepare_run(
    config: object,
    run_dir: os.PathLike[str] | str,
    source_identity: object,
    runtime_fingerprint: object,
    implementation_digest: str,
    *,
    contract_run_dir: os.PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Prepare a validated run and return a JSON-serializable trainer contract.

    ``config`` is intentionally duck typed.  The public configuration layer may
    pass its ``ResolvedConfig`` object (``.data``, ``.config_hash``,
    ``.source_path``), while unit tests can pass the resolved mapping directly.
    """

    started = time.monotonic()
    data = _config_data(config)
    config_hash = _config_hash(config, data)
    source_path = _source_path(config, data)
    supplied_run_path = Path(run_dir)
    pinned_relative_run = not supplied_run_path.is_absolute()
    if pinned_relative_run:
        if supplied_run_path != Path("."):
            raise PreparationError(
                "relative run_dir must identify the pinned working directory"
            )
        run_path = Path(".")
    else:
        run_path = supplied_run_path.resolve(strict=True)
    if not run_path.is_dir() or run_path.is_symlink():
        raise PreparationError("run_dir must be an existing nonsymlink directory")
    contract_root = (
        run_path
        if contract_run_dir is None
        else Path(os.path.abspath(os.fspath(contract_run_dir)))
    )
    if (
        not pinned_relative_run
        and contract_root != run_path
        and contract_root.parent != run_path.parent
    ):
        raise PreparationError(
            "contract run directory must share the preparation stage parent"
        )
    if not isinstance(implementation_digest, str) or not implementation_digest:
        raise PreparationError("implementation_digest must be a nonempty string")

    schema_version = data.get("schema_version", 1)
    source_kind = _nested(data, "source", "kind")
    source_section = data.get("source")
    feature_contract = (
        source_section.get("feature_contract", BUDOUX_LEGACY_V1)
        if isinstance(source_section, Mapping)
        else BUDOUX_LEGACY_V1
    )
    label_scale = _nested(data, "source", "label_scale")
    conflict_threshold = _nested(
        data, "preparation", "conflict_threshold"
    )
    feature_threshold = _nested(data, "preparation", "feature_threshold")
    encoded_chunk_bytes = _nested(
        data, "preparation", "encoded_chunk_bytes"
    )
    max_record_bytes = _nested(data, "preparation", "max_record_bytes")
    shard_target_bytes = _nested(
        data, "resources", "shard_target_bytes"
    )
    active_buffer_bytes = _nested(
        data, "resources", "active_data_buffer_bytes"
    )
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value > 0
        for value in (
            label_scale,
            encoded_chunk_bytes,
            max_record_bytes,
            shard_target_bytes,
            active_buffer_bytes,
        )
    ):
        raise PreparationError("preparation byte widths/scales are invalid")
    if max_record_bytes > encoded_chunk_bytes:
        raise PreparationError("max_record_bytes exceeds encoded_chunk_bytes")
    if encoded_chunk_bytes > active_buffer_bytes:
        raise PreparationError("encoded_chunk_bytes exceeds active data buffer")

    # This pass happens before any preparation stage path is created.
    if source_kind == "encoded_tsv":
        actual_source, _ = scan_encoded_source_for_preflight(
            source_path,
            label_scale=label_scale,
            feature_contract=feature_contract,
            max_record_bytes=max_record_bytes,
            expected_identity=source_identity,
        )
    else:
        actual_source = scan_source(
            source_path,
            reject_tabs=True,
            raw_chunk_bytes=min(active_buffer_bytes, 64 * 1024),
            expected_identity=source_identity,
        )

    prepared_root = run_path / "prepared"
    manifests_root = run_path / "manifests"
    scratch_root = run_path / "scratch" / "preparation"
    prepared_root.mkdir(exist_ok=True)
    manifests_root.mkdir(exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(path.is_symlink() for path in (
        prepared_root, manifests_root, scratch_root
    )):
        raise PreparationError("preparation paths may not be symlinks")

    sort_memory = min(active_buffer_bytes, max(encoded_chunk_bytes, 64 * 1024))
    pending_memory = max(1, min(64 * 1024, active_buffer_bytes // 8))
    common_inputs = {"source": actual_source.to_dict()}

    encoded_identity = _stage_identity(
        config_hash=config_hash,
        source=actual_source,
        runtime_fingerprint=runtime_fingerprint,
        implementation_digest=implementation_digest,
        parent_hash=_NULL_PARENT,
    )

    def build_encoded(stage: Path) -> Mapping[str, Any]:
        if source_kind == "encoded_tsv":
            result = rechunk_encoded_to_chunks(
                source_path,
                stage / "chunks",
                label_scale=label_scale,
                feature_contract=feature_contract,
                encoded_chunk_bytes=encoded_chunk_bytes,
                max_record_bytes=max_record_bytes,
                expected_identity=actual_source,
            )
        else:
            result = encode_to_chunks(
                source_path,
                stage / "chunks",
                label_scale=label_scale,
                feature_contract=feature_contract,
                encoded_chunk_bytes=encoded_chunk_bytes,
                max_record_bytes=max_record_bytes,
                expected_identity=actual_source,
                reject_tabs=True,
                scratch_dir=scratch_root,
                raw_chunk_bytes=min(active_buffer_bytes, 64 * 1024),
                pending_memory_bytes=pending_memory,
            )
        if result.record_count == 0:
            raise PreparationError("source produced zero encoded rows")
        return {
            "record_count": result.record_count,
            "encoded_bytes": result.encoded_bytes,
            "feature_occurrences": result.feature_occurrences,
            "chunk_count": len(result.chunks),
        }

    encoded_ordering: dict[str, Any] = {
        "record_order": (
            "source-record-order"
            if source_kind == "encoded_tsv"
            else "normalized-source-boundary-order"
        ),
        "feature_order": (
            "source-feature-order"
            if source_kind == "encoded_tsv"
            else (
                "legacy-feature-insertion-order"
                if schema_version == 1
                else f"{feature_contract}-feature-insertion-order"
            )
        ),
        "terminal_framing": "LF",
        "encoded_chunk_bytes": encoded_chunk_bytes,
        "max_record_bytes": max_record_bytes,
    }
    if schema_version == 2:
        encoded_ordering["source_kind"] = source_kind
        encoded_ordering["feature_contract"] = feature_contract
    encoded = _publish_stage(
        prepared_root,
        manifests_root,
        "01-encoded",
        identity=encoded_identity,
        inputs=common_inputs,
        ordering=encoded_ordering,
        hash_buffer_bytes=min(active_buffer_bytes, 1024 * 1024),
        build=build_encoded,
    )

    conflict_identity = _stage_identity(
        config_hash=config_hash,
        source=actual_source,
        runtime_fingerprint=runtime_fingerprint,
        implementation_digest=implementation_digest,
        parent_hash=encoded.manifest_hash,
    )

    def build_conflicts(stage: Path) -> Mapping[str, Any]:
        result = resolve_conflicts(
            _chunk_paths(encoded),
            stage / "chunks",
            threshold=conflict_threshold,
            chunk_target_bytes=encoded_chunk_bytes,
            max_record_bytes=max_record_bytes,
            scratch_dir=scratch_root,
            sort_memory_bytes=sort_memory,
        )
        if result.retained_records == 0:
            raise PreparationError("conflict resolution retained zero rows")
        return {
            "input_record_count": result.input_records,
            "retained_record_count": result.retained_records,
            "discarded_record_count": result.discarded_records,
            "conflicting_key_count": result.conflicting_keys,
            "resolved_key_count": result.resolved_keys,
            "unresolved_key_count": result.unresolved_keys,
            "output_bytes": result.output_bytes,
            "chunk_count": len(result.chunks),
        }

    conflicts = _publish_stage(
        prepared_root,
        manifests_root,
        "02-conflicts",
        identity=conflict_identity,
        inputs={"parent_manifest_hash": encoded.manifest_hash},
        ordering={
            "key": "sorted-feature-token-multiset",
            "winner_tie": "positive",
            "ratio_arithmetic": "python-binary64",
            "threshold": conflict_threshold,
            "retained_order": "source-record-order",
        },
        hash_buffer_bytes=min(active_buffer_bytes, 1024 * 1024),
        build=build_conflicts,
    )

    catalogue_identity = _stage_identity(
        config_hash=config_hash,
        source=actual_source,
        runtime_fingerprint=runtime_fingerprint,
        implementation_digest=implementation_digest,
        parent_hash=conflicts.manifest_hash,
    )

    def build_catalogue(stage: Path) -> Mapping[str, Any]:
        result = build_feature_catalogue(
            _chunk_paths(conflicts),
            stage / "catalogue.bin",
            feature_threshold=feature_threshold,
            max_record_bytes=max_record_bytes,
            scratch_dir=scratch_root,
            sort_memory_bytes=sort_memory,
        )
        return {
            "input_record_count": result.input_records,
            "feature_occurrence_count": result.feature_occurrences,
            "distinct_feature_count": result.distinct_features,
            "feature_count": result.retained_features,
        }

    catalogue = _publish_stage(
        prepared_root,
        manifests_root,
        "03-catalogue",
        identity=catalogue_identity,
        inputs={"parent_manifest_hash": conflicts.manifest_hash},
        ordering={
            "primary": "weighted-occurrence-count-descending",
            "tie": "first-encounter",
            "retention": "count-strictly-greater-than-threshold",
            "feature_threshold": feature_threshold,
        },
        hash_buffer_bytes=min(active_buffer_bytes, 1024 * 1024),
        build=build_catalogue,
    )
    feature_count = int(catalogue.manifest["record_counts"]["feature_count"])
    if feature_count == 0:
        raise PreparationError("retained feature catalogue is empty")
    catalogue_path = catalogue.path / "catalogue.bin"

    groups_identity = _stage_identity(
        config_hash=config_hash,
        source=actual_source,
        runtime_fingerprint=runtime_fingerprint,
        implementation_digest=implementation_digest,
        parent_hash=catalogue.manifest_hash,
    )

    def build_groups(stage: Path) -> Mapping[str, Any]:
        result = map_and_group_records(
            _chunk_paths(conflicts),
            catalogue_path,
            stage / "groups.bin",
            max_record_bytes=max_record_bytes,
            scratch_dir=scratch_root,
            sort_memory_bytes=sort_memory,
        )
        return {
            "input_record_count": result.input_records,
            "mapped_feature_occurrence_count": (
                result.mapped_feature_occurrences
            ),
            "group_count": result.groups.group_count,
            "expanded_row_count": result.groups.expanded_row_count,
            "total_initial_mass": str(result.groups.total_initial_mass),
        }

    groups = _publish_stage(
        prepared_root,
        manifests_root,
        "04-groups",
        identity=groups_identity,
        inputs={
            "records_parent_manifest_hash": conflicts.manifest_hash,
            "catalogue_manifest_hash": catalogue.manifest_hash,
        },
        ordering={
            "group_key": "exact-ordered-feature-id-vector+signed-int32-label",
            "output_order": "minimum-source-ordinal",
            "multiplicity_width": "uint64",
            "mass_width": "uint128",
        },
        hash_buffer_bytes=min(active_buffer_bytes, 1024 * 1024),
        build=build_groups,
    )
    groups_path = groups.path / "groups.bin"

    shards_identity = _stage_identity(
        config_hash=config_hash,
        source=actual_source,
        runtime_fingerprint=runtime_fingerprint,
        implementation_digest=implementation_digest,
        parent_hash=groups.manifest_hash,
    )

    def build_storage(stage: Path) -> Mapping[str, Any]:
        result = build_shards(
            groups_path,
            stage / "shards",
            feature_count=feature_count,
            shard_target_bytes=shard_target_bytes,
            posting_sort_memory_bytes=sort_memory,
        )
        return {
            "group_count": result.group_count,
            "expanded_row_count": result.expanded_row_count,
            "total_initial_mass": str(result.total_initial_mass),
            "posting_count": result.posting_count,
            "shard_count": len(result.shards),
            "shards": [
                {
                    "shard_id": shard.shard_id,
                    "row_count": shard.row_count,
                    "expanded_row_count": shard.expanded_row_count,
                    "posting_count": shard.posting_count,
                    "rows_name": Path(shard.rows_path).name,
                    "postings_name": Path(shard.postings_path).name,
                    "posting_index_name": Path(
                        shard.posting_index_path
                    ).name,
                }
                for shard in result.shards
            ],
        }

    shards = _publish_stage(
        prepared_root,
        manifests_root,
        "05-shards",
        identity=shards_identity,
        inputs={
            "groups_manifest_hash": groups.manifest_hash,
            "catalogue_manifest_hash": catalogue.manifest_hash,
        },
        ordering={
            "row_order": "group-minimum-source-ordinal",
            "posting_order": "feature-id+shard-local-row-index",
            "schema_version": SCHEMA_VERSION,
            "byte_order": BYTE_ORDER,
            "label": "int32",
            "feature_id": "uint32",
            "local_row_index": "uint32",
            "ordinal_and_count": "uint64",
            "mass": "uint128",
            "initial_weight": "IEEE-754-binary32-RNE",
            "shard_target_bytes": shard_target_bytes,
        },
        hash_buffer_bytes=min(active_buffer_bytes, 1024 * 1024),
        build=build_storage,
    )

    shard_summary = shards.manifest["record_counts"]
    shard_contract: list[dict[str, Any]] = []

    def contract_path(path: Path) -> str:
        try:
            relative = path.relative_to(run_path)
        except ValueError as exc:
            raise PreparationError(
                "preparation contract path escapes the run directory"
            ) from exc
        return str(contract_root / relative)

    for entry in shard_summary["shards"]:
        shard_directory = shards.path / "shards"
        shard_contract.append({
            "shard_id": entry["shard_id"],
            "row_count": entry["row_count"],
            "expanded_row_count": entry["expanded_row_count"],
            "posting_count": entry["posting_count"],
            "rows_path": contract_path(shard_directory / entry["rows_name"]),
            "postings_path": contract_path(
                shard_directory / entry["postings_name"]
            ),
            "posting_index_path": contract_path(
                shard_directory / entry["posting_index_name"]
            ),
        })

    stages = (encoded, conflicts, catalogue, groups, shards)
    output_bytes = sum(
        int(output["size"])
        for stage in stages
        for output in stage.manifest["outputs"]
    )
    manifest_bytes = sum(
        len(_canonical_json_bytes(stage.manifest)) for stage in stages
    )
    encoded_counts = encoded.manifest["record_counts"]
    return {
        "schema_version": PREPARATION_MANIFEST_SCHEMA,
        "final_manifest_hash": shards.manifest_hash,
        "feature_count": feature_count,
        "group_count": int(shard_summary["group_count"]),
        "expanded_row_count": int(shard_summary["expanded_row_count"]),
        "total_initial_mass": str(shard_summary["total_initial_mass"]),
        "catalogue_path": contract_path(catalogue_path),
        "groups_path": contract_path(groups_path),
        "shards": shard_contract,
        "manifests": {
            stage.name: stage.manifest_hash
            for stage in stages
        },
        "measurements": {
            "schema_version": 1,
            "seconds": time.monotonic() - started,
            "encoded_rows": int(encoded_counts["record_count"]),
            "feature_occurrences": int(
                encoded_counts["feature_occurrences"]
            ),
            # Source validation and encoding each scan the source.  Every
            # staged output is then read once to publish its SHA-256 identity.
            "bytes_read": 2 * int(actual_source.size) + output_bytes,
            # Each canonical stage manifest is durably stored both beside its
            # outputs and in the top-level manifest mirror.
            "bytes_written": output_bytes + 2 * manifest_bytes,
        },
    }
