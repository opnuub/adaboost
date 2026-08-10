"""Immutable checkpoints, compact ancestry anchors, and recovery selection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import stat
import struct
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .errors import ArtifactIntegrityError, ConfigurationError
from .fsutil import (
    _rename_noreplace as _rename_noreplace_at_primitive,
    open_anchored_directory,
    open_anchored_parent,
    open_regular_file,
    remove_tree_fd,
    rename_noreplace as _rename_noreplace_path,
    verify_anchored_directory,
    verify_named_object,
)

CHECKPOINT_SCHEMA = 1
ANCHOR_SCHEMA = 2
LEGACY_ANCHOR_SCHEMA = 1
NULL_HASH = "0" * 64
_CHECKPOINT_RE = re.compile(r"^checkpoint-([0-9]{20})$")
_CHECKPOINT_STAGE_RE = re.compile(
    r"^\.checkpoint-stage-([0-9]{20})-([0-9a-f]{24})$"
)
_ANCHOR_TEMP_RE = re.compile(
    r"^\.anchor-([0-9]{20})-([0-9a-f]{64})\.json\.tmp-([0-9a-f]{16})$"
)
_CURRENT_TEMP_RE = re.compile(r"^\.CURRENT\.tmp-([0-9a-f]{24})$")
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PINNED_NEW_FILE_PARENT: ContextVar[tuple[Path, int] | None] = ContextVar(
    "checkpoint_pinned_new_file_parent",
    default=None,
)
_CHECKPOINT_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_schema_version",
        "event_schema_version",
        "frame_chain_schema_version",
        "generation",
        "parent_checkpoint_hash",
        "configuration_hash",
        "implementation_digest",
        "preparation_identities",
        "runtime_fingerprint",
        "reduction_topology",
        "last_completed_round",
        "next_round",
        "event_prefix_offset",
        "final_frame_hash",
        "weight_shards",
        "diagnostics",
        "checkpoint_content_hash",
    }
)
_WEIGHT_SHARD_FIELDS = frozenset(
    {
        "path",
        "rows",
        "size_bytes",
        "sha256",
        "zero_count",
        "subnormal_count",
        "minimum",
        "maximum",
        "byte_order",
        "dtype",
    }
)
_LEGACY_ANCHOR_FIELDS = frozenset(
    {
        "schema_version",
        "generation",
        "checkpoint_content_hash",
        "parent_checkpoint_hash",
        "configuration_hash",
        "implementation_digest",
        "preparation_identities",
        "artifact_schema_version",
        "event_schema_version",
        "event_prefix_hash",
    }
)
_ANCHOR_FIELDS = frozenset(
    {
        "schema_version",
        "checkpoint_schema_version",
        "artifact_schema_version",
        "event_schema_version",
        "frame_chain_schema_version",
        "generation",
        "checkpoint_content_hash",
        "parent_checkpoint_hash",
        "configuration_hash",
        "implementation_digest",
        "preparation_identities",
        "runtime_fingerprint",
        "reduction_topology",
        "last_completed_round",
        "next_round",
        "event_prefix_offset",
        "event_prefix_hash",
    }
)


class CheckpointIntegrityError(RuntimeError):
    pass


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise CheckpointIntegrityError(f"duplicate JSON key: {key}")
        decoded[key] = value
    return decoded


def _reject_nonfinite_json_constant(value: str) -> Any:
    raise CheckpointIntegrityError(f"nonfinite JSON value: {value}")


def _decode_canonical_json(raw: bytes, *, description: str) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
        decoded = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointIntegrityError(f"invalid {description}: {exc}") from exc
    if type(decoded) is not dict:
        raise CheckpointIntegrityError(f"{description} must be a JSON object")
    try:
        canonical = canonical_json_bytes(decoded)
    except (TypeError, ValueError) as exc:
        raise CheckpointIntegrityError(f"invalid {description}: {exc}") from exc
    if canonical != raw:
        raise CheckpointIntegrityError(f"{description} is not canonical JSON")
    return decoded


def _require_exact_fields(
    value: Mapping[str, Any],
    expected: frozenset[str],
    *,
    description: str,
) -> None:
    observed = set(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise CheckpointIntegrityError(
            f"{description} fields are invalid: "
            f"missing={missing}, unknown={unknown}"
        )


def _require_int(
    value: Any,
    *,
    description: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if type(value) is not int or value < minimum:
        raise CheckpointIntegrityError(f"{description} is invalid")
    if maximum is not None and value > maximum:
        raise CheckpointIntegrityError(f"{description} is invalid")
    return value


def _require_hash(value: Any, *, description: str) -> str:
    if type(value) is not str or _LOWER_SHA256_RE.fullmatch(value) is None:
        raise CheckpointIntegrityError(f"{description} is invalid")
    return value


def _require_object(
    value: Any,
    *,
    description: str,
    allow_empty: bool,
) -> dict[str, Any]:
    if type(value) is not dict or (not allow_empty and not value):
        raise CheckpointIntegrityError(f"{description} is invalid")
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        count = os.write(fd, view)
        if count <= 0:
            raise OSError("short write")
        view = view[count:]


def rename_noreplace(
    source: Path,
    target: Path,
    *,
    expected_source_fd: int | None = None,
    parent_fd: int | None = None,
) -> None:
    """Rename exclusively, optionally beneath an already-pinned parent."""

    if parent_fd is None:
        _rename_noreplace_path(
            source,
            target,
            expected_source_fd=expected_source_fd,
        )
        return
    source = Path(source)
    target = Path(target)
    if source.parent != target.parent or source == target:
        raise ValueError("exclusive rename requires distinct same-parent paths")
    if expected_source_fd is None:
        raise ValueError("pinned exclusive rename requires the source descriptor")
    verify_named_object(
        parent_fd,
        source.name,
        expected_source_fd,
        description="publication source",
    )
    _rename_noreplace_at_primitive(parent_fd, source.name, target.name)
    verify_named_object(
        parent_fd,
        target.name,
        expected_source_fd,
        description="published checkpoint object",
    )
    os.fsync(parent_fd)


def _fsync_directory(path: Path) -> None:
    try:
        fd = open_anchored_directory(path)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"cannot safely open checkpoint directory for fsync: {path}"
        ) from exc
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_new_file_at(
    parent_fd: int,
    name: str,
    data: bytes,
    *,
    mode: int = 0o600,
    display: Path,
) -> None:
    fd: int | None = None
    try:
        fd = os.open(
            name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            mode,
            dir_fd=parent_fd,
        )
        os.fchmod(fd, mode)
        _write_all(fd, data)
        os.fsync(fd)
        try:
            verify_named_object(
                parent_fd,
                name,
                fd,
                description="new checkpoint file",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"checkpoint file namespace changed during write: {display}"
            ) from exc
        os.fsync(parent_fd)
    finally:
        if fd is not None:
            os.close(fd)


def _write_new_file(path: Path, data: bytes, mode: int = 0o600) -> None:
    path = Path(path)
    pinned_parent = _PINNED_NEW_FILE_PARENT.get()
    if pinned_parent is not None and path.parent == pinned_parent[0]:
        _write_new_file_at(
            pinned_parent[1],
            path.name,
            data,
            mode=mode,
            display=path,
        )
        return
    try:
        parent_fd = open_anchored_parent(path)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"cannot safely open checkpoint file parent: {path}"
        ) from exc
    try:
        _write_new_file_at(
            parent_fd,
            path.name,
            data,
            mode=mode,
            display=path,
        )
        verify_anchored_directory(
            path.parent,
            parent_fd,
            description="new checkpoint file parent",
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"checkpoint file namespace changed during write: {path}"
        ) from exc
    finally:
        os.close(parent_fd)


def _atomic_replace_file_at(
    parent_fd: int,
    name: str,
    data: bytes,
    *,
    display: Path,
) -> None:
    temporary_name = f".{name}.tmp-{secrets.token_hex(12)}"
    fd: int | None = None
    try:
        fd = os.open(
            temporary_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=parent_fd,
        )
        os.fchmod(fd, 0o600)
        _write_all(fd, data)
        os.fsync(fd)
        verify_named_object(
            parent_fd,
            temporary_name,
            fd,
            description="checkpoint pointer temporary",
        )
        os.replace(
            temporary_name,
            name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        verify_named_object(
            parent_fd,
            name,
            fd,
            description="checkpoint pointer",
        )
        os.fsync(parent_fd)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"checkpoint pointer namespace changed during replacement: {display}"
        ) from exc
    finally:
        if fd is not None:
            os.close(fd)
        try:
            info = os.stat(
                temporary_name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            if (
                stat.S_ISLNK(info.st_mode)
                or not stat.S_ISREG(info.st_mode)
            ):
                raise CheckpointIntegrityError(
                    "unsafe checkpoint pointer temporary"
                )
            _unlink_regular_at(
                parent_fd,
                temporary_name,
                purpose="checkpoint pointer temporary",
                expected_identity=(info.st_dev, info.st_ino),
            )
            os.fsync(parent_fd)


def _atomic_replace_file(path: Path, data: bytes) -> None:
    path = Path(path)
    try:
        parent_fd = open_anchored_parent(path)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"cannot safely open checkpoint pointer parent: {path}"
        ) from exc
    try:
        verify_anchored_directory(
            path.parent,
            parent_fd,
            description="checkpoint pointer parent",
        )
        _atomic_replace_file_at(
            parent_fd,
            path.name,
            data,
            display=path,
        )
        verify_anchored_directory(
            path.parent,
            parent_fd,
            description="checkpoint pointer parent",
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"checkpoint pointer namespace changed during replacement: {path}"
        ) from exc
    finally:
        os.close(parent_fd)


def _read_current_name_at(checkpoints_fd: int, checkpoints: Path) -> str:
    raw = _read_regular_at(
        checkpoints_fd,
        "CURRENT",
        display=checkpoints / "CURRENT",
    )
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise CheckpointIntegrityError("CURRENT is not ASCII") from exc
    if not text.endswith("\n") or text.count("\n") != 1:
        raise CheckpointIntegrityError("CURRENT has invalid framing")
    name = text[:-1]
    if _checkpoint_generation(name) is None:
        raise CheckpointIntegrityError("CURRENT names an invalid checkpoint")
    return name


def _read_current_name(checkpoints: Path) -> str:
    checkpoints = Path(checkpoints)
    try:
        checkpoints_fd = open_anchored_directory(checkpoints)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "cannot safely open checkpoint pointer directory"
        ) from exc
    try:
        name = _read_current_name_at(checkpoints_fd, checkpoints)
        verify_anchored_directory(
            checkpoints,
            checkpoints_fd,
            description="checkpoint pointer directory",
        )
        return name
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "checkpoint pointer directory changed during read"
        ) from exc
    finally:
        os.close(checkpoints_fd)


def _read_fd_bytes(fd: int) -> bytes:
    pieces: list[bytes] = []
    while True:
        block = os.read(fd, 1024 * 1024)
        if not block:
            return b"".join(pieces)
        pieces.append(block)


def _open_regular_at(parent_fd: int, name: str, *, display: Path) -> int:
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise CheckpointIntegrityError(
                f"unsafe checkpoint file {display}"
            )
        fd = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        opened = os.fstat(fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            opened.st_dev != before.st_dev
            or opened.st_ino != before.st_ino
            or opened.st_dev != after.st_dev
            or opened.st_ino != after.st_ino
        ):
            os.close(fd)
            raise CheckpointIntegrityError(
                f"checkpoint file changed while it was opened: {display}"
            )
        return fd
    except CheckpointIntegrityError:
        raise
    except OSError as exc:
        raise CheckpointIntegrityError(
            f"cannot safely open checkpoint file {display}: {exc}"
        ) from exc


def _open_directory_at(parent_fd: int, name: str, *, display: Path) -> int:
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(before.st_mode):
            raise CheckpointIntegrityError(
                f"unsafe checkpoint directory {display}"
            )
        fd = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        opened = os.fstat(fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            opened.st_dev != before.st_dev
            or opened.st_ino != before.st_ino
            or opened.st_dev != after.st_dev
            or opened.st_ino != after.st_ino
        ):
            os.close(fd)
            raise CheckpointIntegrityError(
                f"checkpoint directory changed while it was opened: {display}"
            )
        return fd
    except CheckpointIntegrityError:
        raise
    except OSError as exc:
        raise CheckpointIntegrityError(
            f"cannot safely open checkpoint directory {display}: {exc}"
        ) from exc


def _read_regular_at(parent_fd: int, name: str, *, display: Path) -> bytes:
    fd = _open_regular_at(parent_fd, name, display=display)
    try:
        data = _read_fd_bytes(fd)
        try:
            verify_named_object(
                parent_fd,
                name,
                fd,
                description="checkpoint file",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"checkpoint file changed during read: {display}"
            ) from exc
        return data
    finally:
        os.close(fd)


def _read_regular_file(path: Path) -> bytes:
    path = Path(path)
    try:
        parent_fd = open_anchored_parent(path)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"unsafe checkpoint file {path}: {exc}"
        ) from exc
    try:
        data = _read_regular_at(
            parent_fd,
            path.name,
            display=path,
        )
        verify_anchored_directory(
            path.parent,
            parent_fd,
            description="checkpoint file parent",
        )
        return data
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"checkpoint file namespace changed: {path}"
        ) from exc
    finally:
        os.close(parent_fd)


def _validate_weight_fd(
    fd: int,
    path: Path,
    expected_rows: int | None,
    *,
    buffer_bytes: int,
) -> dict[str, Any]:
    if type(buffer_bytes) is not int or buffer_bytes <= 0:
        raise ValueError("weight validation buffer must be positive")
    if (
        expected_rows is not None
        and (type(expected_rows) is not int or expected_rows < 0)
    ):
        raise ValueError("expected weight row count must be nonnegative")
    digest = hashlib.sha256()
    size = 0
    rows = 0
    zero_count = 0
    subnormal_count = 0
    minimum = math.inf
    maximum = 0.0
    carry = b""
    source_info = os.fstat(fd)
    if not stat.S_ISREG(source_info.st_mode):
        raise CheckpointIntegrityError(
            f"weight file is not regular: {path}"
        )
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        block = os.read(fd, buffer_bytes)
        if not block:
            break
        digest.update(block)
        size += len(block)
        data = carry + block
        usable = len(data) - (len(data) % 4)
        for (value,) in struct.iter_unpack("<f", data[:usable]):
            if not math.isfinite(value) or value < 0.0:
                raise CheckpointIntegrityError(f"invalid weight in {path}")
            if value == 0.0:
                zero_count += 1
            elif abs(value) < 2.0**-126:
                subnormal_count += 1
            minimum = min(minimum, value)
            maximum = max(maximum, value)
            rows += 1
        carry = data[usable:]
    if carry or size % 4:
        raise CheckpointIntegrityError(f"weight file has invalid width: {path}")
    if expected_rows is not None and rows != expected_rows:
        raise CheckpointIntegrityError(
            f"weight row count mismatch for {path}: {rows} != {expected_rows}"
        )
    return {
        "path": path.name,
        "rows": rows,
        "size_bytes": size,
        "sha256": digest.hexdigest(),
        "zero_count": zero_count,
        "subnormal_count": subnormal_count,
        "minimum": None if rows == 0 else minimum,
        "maximum": None if rows == 0 else maximum,
        "byte_order": "little",
        "dtype": "float32",
    }


def validate_weight_file(
    path: Path,
    expected_rows: int | None = None,
    *,
    buffer_bytes: int = 1024 * 1024,
) -> dict[str, Any]:
    """Hash a canonical weight file through one descriptor-bound inode."""

    try:
        fd = open_regular_file(path)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"cannot safely open weight file {path}: {exc}"
        ) from exc
    try:
        return _validate_weight_fd(
            fd,
            Path(path),
            expected_rows,
            buffer_bytes=buffer_bytes,
        )
    finally:
        os.close(fd)


def checkpoint_name(generation: int) -> str:
    if generation < 0:
        raise ValueError("negative checkpoint generation")
    return f"checkpoint-{generation:020d}"


def _checkpoint_generation(name: str) -> int | None:
    match = _CHECKPOINT_RE.fullmatch(name)
    if match is None:
        return None
    generation = int(match.group(1))
    if checkpoint_name(generation) != name:
        return None
    return generation


def _manifest_hash(manifest_without_hash: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(manifest_without_hash)).hexdigest()


def _validate_weight_shard_identity(
    item: Any,
    *,
    index: int,
) -> dict[str, Any]:
    if type(item) is not dict:
        raise CheckpointIntegrityError("checkpoint shard identity is invalid")
    _require_exact_fields(
        item,
        _WEIGHT_SHARD_FIELDS,
        description="checkpoint shard identity",
    )
    expected_name = f"shard-{index:08d}.f32"
    if item["path"] != expected_name:
        raise CheckpointIntegrityError(
            "checkpoint shard path is noncanonical or escapes weights"
        )
    rows = _require_int(
        item["rows"],
        description="checkpoint shard row count",
        minimum=1,
    )
    size_bytes = _require_int(
        item["size_bytes"],
        description="checkpoint shard byte size",
        minimum=4,
    )
    if size_bytes != rows * 4:
        raise CheckpointIntegrityError(
            "checkpoint shard byte size/row count mismatch"
        )
    _require_hash(item["sha256"], description="checkpoint shard hash")
    zero_count = _require_int(
        item["zero_count"],
        description="checkpoint shard zero count",
    )
    subnormal_count = _require_int(
        item["subnormal_count"],
        description="checkpoint shard subnormal count",
    )
    if zero_count + subnormal_count > rows:
        raise CheckpointIntegrityError(
            "checkpoint shard diagnostic counts exceed its row count"
        )
    minimum = item["minimum"]
    maximum = item["maximum"]
    if (
        type(minimum) is not float
        or type(maximum) is not float
        or not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum < 0.0
        or maximum < minimum
    ):
        raise CheckpointIntegrityError(
            "checkpoint shard finite range is invalid"
        )
    if item["byte_order"] != "little" or item["dtype"] != "float32":
        raise CheckpointIntegrityError(
            "checkpoint shard dtype or byte order is invalid"
        )
    return item


def _validate_checkpoint_manifest_data(
    manifest: Any,
    *,
    directory_name: str,
) -> str:
    if type(manifest) is not dict:
        raise CheckpointIntegrityError("checkpoint manifest must be a JSON object")
    _require_exact_fields(
        manifest,
        _CHECKPOINT_FIELDS,
        description="checkpoint manifest",
    )
    if type(manifest["schema_version"]) is not int or (
        manifest["schema_version"] != CHECKPOINT_SCHEMA
    ):
        raise CheckpointIntegrityError("unsupported checkpoint schema")
    for field in (
        "artifact_schema_version",
        "event_schema_version",
        "frame_chain_schema_version",
    ):
        if type(manifest[field]) is not int or manifest[field] != 1:
            raise CheckpointIntegrityError(
                f"unsupported checkpoint {field.replace('_', ' ')}"
            )

    generation = _require_int(
        manifest["generation"],
        description="checkpoint generation",
        maximum=10**20 - 1,
    )
    last_round = _require_int(
        manifest["last_completed_round"],
        description="checkpoint last completed round",
        maximum=(1 << 31) - 1,
    )
    next_round = _require_int(
        manifest["next_round"],
        description="checkpoint next round",
        minimum=1,
        maximum=1 << 31,
    )
    if next_round != last_round + 1:
        raise CheckpointIntegrityError(
            "checkpoint next round does not follow last completed round"
        )
    if (generation == 0) != (last_round == 0) or generation > last_round:
        raise CheckpointIntegrityError(
            "checkpoint generation/round relationship is invalid"
        )
    if directory_name != checkpoint_name(generation):
        raise CheckpointIntegrityError("checkpoint generation/name mismatch")

    parent_hash = _require_hash(
        manifest["parent_checkpoint_hash"],
        description="checkpoint parent hash",
    )
    if (generation == 0) != (parent_hash == NULL_HASH):
        raise CheckpointIntegrityError(
            "checkpoint generation/parent relationship is invalid"
        )
    _require_hash(
        manifest["configuration_hash"],
        description="checkpoint configuration hash",
    )
    _require_hash(
        manifest["implementation_digest"],
        description="checkpoint implementation digest",
    )
    final_frame_hash = _require_hash(
        manifest["final_frame_hash"],
        description="checkpoint final frame hash",
    )
    event_prefix_offset = _require_int(
        manifest["event_prefix_offset"],
        description="checkpoint event prefix offset",
    )
    if last_round == 0:
        if event_prefix_offset != 0 or final_frame_hash != NULL_HASH:
            raise CheckpointIntegrityError(
                "round-zero checkpoint has a nonempty event prefix"
            )
    elif event_prefix_offset == 0 or final_frame_hash == NULL_HASH:
        raise CheckpointIntegrityError(
            "trained checkpoint has an empty event prefix identity"
        )

    preparation = _require_object(
        manifest["preparation_identities"],
        description="checkpoint preparation identities",
        allow_empty=False,
    )
    runtime = _require_object(
        manifest["runtime_fingerprint"],
        description="checkpoint runtime fingerprint",
        allow_empty=False,
    )
    topology = _require_object(
        manifest["reduction_topology"],
        description="checkpoint reduction topology",
        allow_empty=False,
    )
    _require_object(
        manifest["diagnostics"],
        description="checkpoint diagnostics",
        allow_empty=True,
    )
    for description, identity in (
        ("runtime fingerprint", runtime),
        ("reduction topology", topology),
    ):
        if (
            "schema_version" not in identity
            or type(identity["schema_version"]) is not int
            or identity["schema_version"] != 1
        ):
            raise CheckpointIntegrityError(
                f"unsupported checkpoint {description} schema"
            )

    shards = manifest["weight_shards"]
    if type(shards) is not list or not shards:
        raise CheckpointIntegrityError(
            "checkpoint weight shard inventory is invalid"
        )
    total_rows = 0
    for index, item in enumerate(shards):
        identity = _validate_weight_shard_identity(item, index=index)
        total_rows += identity["rows"]
    if "group_count" in preparation:
        group_count = _require_int(
            preparation["group_count"],
            description="checkpoint preparation group count",
            minimum=1,
        )
        if total_rows != group_count:
            raise CheckpointIntegrityError(
                "checkpoint shard rows do not match preparation group count"
            )

    claimed_hash = _require_hash(
        manifest["checkpoint_content_hash"],
        description="checkpoint content hash",
    )
    unsigned = dict(manifest)
    unsigned.pop("checkpoint_content_hash")
    actual_hash = _manifest_hash(unsigned)
    if claimed_hash != actual_hash:
        raise CheckpointIntegrityError("checkpoint content hash mismatch")
    return actual_hash


def _checkpoint_identity_bytes(manifest: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        {
            "schema_version": manifest["schema_version"],
            "artifact_schema_version": manifest["artifact_schema_version"],
            "event_schema_version": manifest["event_schema_version"],
            "frame_chain_schema_version": manifest[
                "frame_chain_schema_version"
            ],
            "configuration_hash": manifest["configuration_hash"],
            "implementation_digest": manifest["implementation_digest"],
            "preparation_identities": manifest["preparation_identities"],
            "runtime_fingerprint": manifest["runtime_fingerprint"],
            "reduction_topology": manifest["reduction_topology"],
        }
    )


@dataclass(frozen=True)
class CheckpointState:
    directory: Path
    manifest: dict[str, Any]
    manifest_hash: str
    directory_device: int | None = None
    directory_inode: int | None = None
    weight_operational_identities: tuple[dict[str, int], ...] = ()

    @property
    def generation(self) -> int:
        return int(self.manifest["generation"])

    @property
    def last_completed_round(self) -> int:
        return int(self.manifest["last_completed_round"])


def _checkpoint_state_from_fd(
    directory: Path,
    directory_fd: int,
) -> CheckpointState:
    raw = _read_regular_at(
        directory_fd,
        "MANIFEST.json",
        display=directory / "MANIFEST.json",
    )
    manifest = _decode_canonical_json(raw, description="checkpoint manifest")
    actual_hash = _validate_checkpoint_manifest_data(
        manifest,
        directory_name=directory.name,
    )
    directory_info = os.fstat(directory_fd)
    return CheckpointState(
        directory,
        manifest,
        actual_hash,
        directory_info.st_dev,
        directory_info.st_ino,
    )


def _read_checkpoint_manifest(directory: Path) -> CheckpointState:
    directory = Path(directory)
    try:
        directory_fd = open_anchored_directory(directory)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"unsafe checkpoint directory {directory}: {exc}"
        ) from exc
    try:
        state = _checkpoint_state_from_fd(directory, directory_fd)
        verify_anchored_directory(
            directory,
            directory_fd,
            description="checkpoint directory",
        )
        return state
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"checkpoint directory changed during validation: {directory}"
        ) from exc
    finally:
        os.close(directory_fd)


def _read_checkpoint_manifest_at(
    checkpoints_fd: int,
    name: str,
    *,
    checkpoints: Path,
) -> CheckpointState:
    directory = checkpoints / name
    directory_fd = _open_directory_at(
        checkpoints_fd,
        name,
        display=directory,
    )
    try:
        state = _checkpoint_state_from_fd(directory, directory_fd)
        try:
            verify_named_object(
                checkpoints_fd,
                name,
                directory_fd,
                description="checkpoint directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"checkpoint directory changed during validation: {directory}"
            ) from exc
        return state
    finally:
        os.close(directory_fd)


def _read_checkpoint_from_fd(
    directory: Path,
    directory_fd: int,
    *,
    validate_weights: bool = True,
    weight_buffer_bytes: int = 1024 * 1024,
) -> CheckpointState:
    directory = Path(directory)
    weights_fd: int | None = None
    try:
        state = _checkpoint_state_from_fd(directory, directory_fd)
        supplied_shards = state.manifest["weight_shards"]
        weight_operational_identities: list[dict[str, int]] = []
        try:
            weights_before = os.stat(
                "weights",
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            if (
                stat.S_ISLNK(weights_before.st_mode)
                or not stat.S_ISDIR(weights_before.st_mode)
            ):
                raise CheckpointIntegrityError(
                    "checkpoint weights entry is unsafe"
                )
            weights_fd = os.open(
                "weights",
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=directory_fd,
            )
            weights_opened = os.fstat(weights_fd)
            weights_after = os.stat(
                "weights",
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            if (
                weights_opened.st_dev != weights_before.st_dev
                or weights_opened.st_ino != weights_before.st_ino
                or weights_opened.st_dev != weights_after.st_dev
                or weights_opened.st_ino != weights_after.st_ino
            ):
                raise CheckpointIntegrityError(
                    "checkpoint weights entry changed while it was opened"
                )
        except CheckpointIntegrityError:
            raise
        except OSError as exc:
            raise CheckpointIntegrityError(
                f"cannot safely open checkpoint weights: {exc}"
            ) from exc
        expected_names: list[str] = []
        for index, item in enumerate(supplied_shards):
            expected_name = f"shard-{index:08d}.f32"
            rows = item["rows"]
            expected_names.append(expected_name)
            try:
                shard_fd = _open_regular_at(
                    weights_fd,
                    expected_name,
                    display=directory / "weights" / expected_name,
                )
            except CheckpointIntegrityError as exc:
                raise CheckpointIntegrityError(
                    "checkpoint shard entry is unsafe"
                ) from exc
            try:
                entry_info = os.fstat(shard_fd)
                if (
                    stat.S_ISLNK(entry_info.st_mode)
                    or not stat.S_ISREG(entry_info.st_mode)
                ):
                    raise CheckpointIntegrityError(
                        "checkpoint shard entry is unsafe"
                    )
                if entry_info.st_size != int(item["size_bytes"]):
                    raise CheckpointIntegrityError(
                        "checkpoint shard byte size changed"
                    )
                weight_operational_identities.append(
                    {
                        "device": entry_info.st_dev,
                        "inode": entry_info.st_ino,
                        "size": entry_info.st_size,
                    }
                )
                if validate_weights:
                    observed = _validate_weight_fd(
                        shard_fd,
                        Path(expected_name),
                        rows,
                        buffer_bytes=weight_buffer_bytes,
                    )
                    for field in sorted(_WEIGHT_SHARD_FIELDS):
                        supplied_value = item[field]
                        observed_value = observed[field]
                        if field in {"minimum", "maximum"}:
                            matched = (
                                struct.pack("<d", supplied_value)
                                == struct.pack("<d", observed_value)
                            )
                        else:
                            matched = supplied_value == observed_value
                        if not matched:
                            raise CheckpointIntegrityError(
                                "checkpoint shard identity mismatch "
                                f"for {expected_name}.{field}: "
                                f"manifest={supplied_value!r}, "
                                f"observed={observed_value!r}"
                            )
                verify_named_object(
                    weights_fd,
                    expected_name,
                    shard_fd,
                    description="checkpoint weight shard",
                )
            except (ArtifactIntegrityError, ConfigurationError) as exc:
                raise CheckpointIntegrityError(
                    f"checkpoint shard changed during validation: {expected_name}"
                ) from exc
            finally:
                os.close(shard_fd)
        if set(os.listdir(weights_fd)) != set(expected_names):
            raise CheckpointIntegrityError(
                "checkpoint weights directory has unmanifested entries"
            )
        try:
            verify_named_object(
                directory_fd,
                "weights",
                weights_fd,
                description="checkpoint weights directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint namespace changed during validation"
            ) from exc
        return CheckpointState(
            state.directory,
            state.manifest,
            state.manifest_hash,
            state.directory_device,
            state.directory_inode,
            tuple(weight_operational_identities),
        )
    finally:
        if weights_fd is not None:
            os.close(weights_fd)


def _read_checkpoint_at(
    checkpoints_fd: int,
    name: str,
    *,
    checkpoints: Path,
    validate_weights: bool = True,
    weight_buffer_bytes: int = 1024 * 1024,
) -> CheckpointState:
    directory = checkpoints / name
    directory_fd = _open_directory_at(
        checkpoints_fd,
        name,
        display=directory,
    )
    try:
        state = _read_checkpoint_from_fd(
            directory,
            directory_fd,
            validate_weights=validate_weights,
            weight_buffer_bytes=weight_buffer_bytes,
        )
        try:
            verify_named_object(
                checkpoints_fd,
                name,
                directory_fd,
                description="checkpoint directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"checkpoint directory changed during validation: {directory}"
            ) from exc
        return state
    finally:
        os.close(directory_fd)


def read_checkpoint(
    directory: Path,
    *,
    validate_weights: bool = True,
    weight_buffer_bytes: int = 1024 * 1024,
) -> CheckpointState:
    directory = Path(directory)
    try:
        directory_fd = open_anchored_directory(directory)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"unsafe checkpoint directory {directory}: {exc}"
        ) from exc
    try:
        state = _read_checkpoint_from_fd(
            directory,
            directory_fd,
            validate_weights=validate_weights,
            weight_buffer_bytes=weight_buffer_bytes,
        )
        try:
            verify_anchored_directory(
                directory,
                directory_fd,
                description="checkpoint directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"checkpoint directory changed during validation: {directory}"
            ) from exc
        return state
    finally:
        os.close(directory_fd)


def _link_checkpoint_weights(
    stage_weights: Path,
    weights: Iterable[tuple[Path, Mapping[str, Any]]],
    *,
    buffer_bytes: int,
    stage_parent_fd: int | None = None,
) -> list[dict[str, Any]]:
    if type(buffer_bytes) is not int or buffer_bytes <= 0:
        raise CheckpointIntegrityError(
            "checkpoint copy buffer must be a positive integer"
        )
    stage_weights = Path(stage_weights)
    owns_stage_parent = stage_parent_fd is None
    if stage_parent_fd is None:
        try:
            stage_parent_fd = open_anchored_parent(stage_weights)
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "cannot safely open checkpoint stage"
            ) from exc
    assert stage_parent_fd is not None
    stage_weights_fd: int | None = None
    identities: list[dict[str, Any]] = []
    try:
        os.mkdir(stage_weights.name, mode=0o700, dir_fd=stage_parent_fd)
        stage_weights_fd = os.open(
            stage_weights.name,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=stage_parent_fd,
        )
        verify_named_object(
            stage_parent_fd,
            stage_weights.name,
            stage_weights_fd,
            description="checkpoint stage weights",
        )
        for index, (source, supplied_identity) in enumerate(weights):
            source = Path(source)
            name = f"shard-{index:08d}.f32"
            identity = dict(supplied_identity)
            identity["path"] = name
            _validate_weight_shard_identity(identity, index=index)
            try:
                source_parent_fd = open_anchored_parent(source)
            except (ArtifactIntegrityError, ConfigurationError) as exc:
                raise CheckpointIntegrityError(
                    "cannot safely open checkpoint weight source parent"
                ) from exc
            source_fd: int | None = None
            try:
                source_fd = _open_regular_at(
                    source_parent_fd,
                    source.name,
                    display=source,
                )
                source_info = os.fstat(source_fd)
                if not stat.S_ISREG(source_info.st_mode):
                    raise CheckpointIntegrityError(
                        "checkpoint weight source is not a regular file"
                    )
                if source_info.st_size != int(
                    supplied_identity["size_bytes"]
                ):
                    raise CheckpointIntegrityError(
                        "checkpoint weight source size changed"
                    )
                os.fsync(source_fd)
                os.fsync(source_parent_fd)
                verify_named_object(
                    source_parent_fd,
                    source.name,
                    source_fd,
                    description="checkpoint weight source",
                )
                verify_anchored_directory(
                    source.parent,
                    source_parent_fd,
                    description="checkpoint weight source parent",
                )
                try:
                    os.link(
                        source.name,
                        name,
                        src_dir_fd=source_parent_fd,
                        dst_dir_fd=stage_weights_fd,
                        follow_symlinks=False,
                    )
                except OSError as exc:
                    if exc.errno != getattr(os, "EXDEV", 18):
                        raise
                    # Cross-device links should not occur inside a run, but a
                    # descriptor copy preserves the exact inode inspected and
                    # flushed above.
                    os.lseek(source_fd, 0, os.SEEK_SET)
                    destination_fd = os.open(
                        name,
                        os.O_WRONLY
                        | os.O_CREAT
                        | os.O_EXCL
                        | getattr(os, "O_NOFOLLOW", 0)
                        | getattr(os, "O_CLOEXEC", 0),
                        0o600,
                        dir_fd=stage_weights_fd,
                    )
                    try:
                        digest = hashlib.sha256()
                        total = 0
                        while True:
                            block = os.read(source_fd, buffer_bytes)
                            if not block:
                                break
                            _write_all(destination_fd, block)
                            digest.update(block)
                            total += len(block)
                        os.fsync(destination_fd)
                    finally:
                        os.close(destination_fd)
                    if (
                        total != int(supplied_identity["size_bytes"])
                        or digest.hexdigest() != supplied_identity["sha256"]
                    ):
                        raise CheckpointIntegrityError(
                            "weight changed while copying"
                        )
                else:
                    destination_fd = _open_regular_at(
                        stage_weights_fd,
                        name,
                        display=stage_weights / name,
                    )
                    try:
                        destination_info = os.fstat(destination_fd)
                        if (
                            destination_info.st_dev != source_info.st_dev
                            or destination_info.st_ino != source_info.st_ino
                        ):
                            raise CheckpointIntegrityError(
                                "checkpoint hard link did not pin the "
                                "inspected weight"
                            )
                    finally:
                        os.close(destination_fd)
                verify_named_object(
                    source_parent_fd,
                    source.name,
                    source_fd,
                    description="checkpoint weight source",
                )
                verify_anchored_directory(
                    source.parent,
                    source_parent_fd,
                    description="checkpoint weight source parent",
                )
            finally:
                if source_fd is not None:
                    os.close(source_fd)
                os.close(source_parent_fd)
            identities.append(identity)
        os.fsync(stage_weights_fd)
        verify_named_object(
            stage_parent_fd,
            stage_weights.name,
            stage_weights_fd,
            description="checkpoint stage weights",
        )
        if owns_stage_parent:
            verify_anchored_directory(
                stage_weights,
                stage_weights_fd,
                description="checkpoint stage weights",
            )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "checkpoint stage namespace changed while linking weights"
        ) from exc
    finally:
        if stage_weights_fd is not None:
            os.close(stage_weights_fd)
        if owns_stage_parent:
            os.close(stage_parent_fd)
    return identities


def commit_checkpoint(
    run_dir: Path,
    *,
    generation: int,
    parent_checkpoint_hash: str,
    expected_current_hash: str,
    last_completed_round: int,
    next_round: int,
    configuration_hash: str,
    implementation_digest: str,
    preparation_identities: Mapping[str, Any],
    runtime_fingerprint: Mapping[str, Any],
    reduction_topology: Mapping[str, Any],
    event_prefix_offset: int,
    final_frame_hash: str,
    weights: Iterable[tuple[Path, Mapping[str, Any]]],
    diagnostics: Mapping[str, Any],
    weight_buffer_bytes: int = 1024 * 1024,
) -> CheckpointState:
    """Durably publish a checkpoint and advance ``CURRENT``."""

    run_dir = Path(run_dir)
    if parent_checkpoint_hash != expected_current_hash:
        raise CheckpointIntegrityError(
            "checkpoint parent hash differs from expected CURRENT hash"
    )
    parent = run_dir / "checkpoints"
    run_fd: int | None = None
    parent_fd: int | None = None
    try:
        run_fd = open_anchored_directory(run_dir)
        try:
            os.stat(
                "checkpoints",
                dir_fd=run_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            os.mkdir("checkpoints", mode=0o700, dir_fd=run_fd)
            os.fsync(run_fd)
        parent_fd = _open_directory_at(
            run_fd,
            "checkpoints",
            display=parent,
        )
        verify_anchored_directory(
            run_dir,
            run_fd,
            description="checkpoint run directory",
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        if parent_fd is not None:
            os.close(parent_fd)
        if run_fd is not None:
            os.close(run_fd)
        raise CheckpointIntegrityError(
            "checkpoint parent is absent or unsafe"
        ) from exc
    except OSError as exc:
        if parent_fd is not None:
            os.close(parent_fd)
        if run_fd is not None:
            os.close(run_fd)
        raise CheckpointIntegrityError(
            f"cannot create checkpoint parent safely: {exc}"
        ) from exc
    assert parent_fd is not None
    assert run_fd is not None
    final = parent / checkpoint_name(generation)
    stage = parent / f".checkpoint-stage-{generation:020d}-{secrets.token_hex(12)}"
    stage_fd: int | None = None
    stage_identity: tuple[int, int] | None = None
    published = False
    try:
        try:
            os.stat(
                final.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            raise CheckpointIntegrityError(
                f"checkpoint already exists: {final.name}"
            )
        os.mkdir(stage.name, mode=0o700, dir_fd=parent_fd)
        stage_before = os.stat(
            stage.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if not stat.S_ISDIR(stage_before.st_mode):
            raise CheckpointIntegrityError(
                "checkpoint stage is not a directory"
            )
        stage_fd = os.open(
            stage.name,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        stage_opened = os.fstat(stage_fd)
        if (
            stage_opened.st_dev != stage_before.st_dev
            or stage_opened.st_ino != stage_before.st_ino
        ):
            raise CheckpointIntegrityError(
                "checkpoint stage changed while it was opened"
            )
        stage_identity = (stage_opened.st_dev, stage_opened.st_ino)
        verify_named_object(
            parent_fd,
            stage.name,
            stage_fd,
            description="checkpoint stage",
        )
        shard_identities = _link_checkpoint_weights(
            stage / "weights",
            weights,
            buffer_bytes=weight_buffer_bytes,
            stage_parent_fd=stage_fd,
        )
        verify_named_object(
            parent_fd,
            stage.name,
            stage_fd,
            description="checkpoint stage",
        )
        unsigned = {
            "schema_version": CHECKPOINT_SCHEMA,
            "artifact_schema_version": 1,
            "event_schema_version": 1,
            "frame_chain_schema_version": 1,
            "generation": generation,
            "parent_checkpoint_hash": parent_checkpoint_hash,
            "configuration_hash": configuration_hash,
            "implementation_digest": implementation_digest,
            "preparation_identities": dict(preparation_identities),
            "runtime_fingerprint": dict(runtime_fingerprint),
            "reduction_topology": dict(reduction_topology),
            "last_completed_round": last_completed_round,
            "next_round": next_round,
            "event_prefix_offset": event_prefix_offset,
            "final_frame_hash": final_frame_hash,
            "weight_shards": shard_identities,
            "diagnostics": dict(diagnostics),
        }
        content_hash = _manifest_hash(unsigned)
        manifest = dict(unsigned)
        manifest["checkpoint_content_hash"] = content_hash
        _validate_checkpoint_manifest_data(
            manifest,
            directory_name=final.name,
        )
        pinned_parent_token = _PINNED_NEW_FILE_PARENT.set((stage, stage_fd))
        try:
            _write_new_file(
                stage / "MANIFEST.json",
                canonical_json_bytes(manifest),
            )
        finally:
            _PINNED_NEW_FILE_PARENT.reset(pinned_parent_token)
        verify_named_object(
            parent_fd,
            stage.name,
            stage_fd,
            description="checkpoint stage",
        )
        os.fsync(stage_fd)
        verify_anchored_directory(
            parent,
            parent_fd,
            description="checkpoint parent",
        )
        try:
            rename_noreplace(
                stage,
                final,
                expected_source_fd=stage_fd,
                parent_fd=parent_fd,
            )
        except FileExistsError as exc:
            raise CheckpointIntegrityError(
                f"checkpoint appeared concurrently: {final.name}"
            ) from exc
        published = True
        verify_named_object(
            parent_fd,
            final.name,
            stage_fd,
            description="published checkpoint",
        )
        os.fsync(parent_fd)
        verify_anchored_directory(
            parent,
            parent_fd,
            description="checkpoint parent",
        )
        published_state = _read_checkpoint_at(
            parent_fd,
            final.name,
            checkpoints=parent,
            validate_weights=False,
            weight_buffer_bytes=weight_buffer_bytes,
        )
        if (
            published_state.manifest_hash != content_hash
            or published_state.directory_device != stage_opened.st_dev
            or published_state.directory_inode != stage_opened.st_ino
        ):
            raise CheckpointIntegrityError(
                "published checkpoint is not the staged checkpoint"
            )

        current_path = parent / "CURRENT"
        try:
            current_info = os.stat(
                "CURRENT",
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            current_info = None
        if current_info is not None:
            if (
                stat.S_ISLNK(current_info.st_mode)
                or not stat.S_ISREG(current_info.st_mode)
            ):
                raise CheckpointIntegrityError(
                    "CURRENT is not a nonsymlinked regular file"
                )
            current_name = _read_current_name_at(parent_fd, parent)
            current = _read_checkpoint_at(
                parent_fd,
                current_name,
                checkpoints=parent,
                validate_weights=False,
            )
            if current.manifest_hash != expected_current_hash:
                raise CheckpointIntegrityError(
                    "CURRENT changed while checkpoint was staged"
                )
            if generation != current.generation + 1:
                raise CheckpointIntegrityError(
                    "checkpoint generation does not follow CURRENT"
                )
            if last_completed_round <= current.last_completed_round:
                raise CheckpointIntegrityError(
                    "checkpoint round does not advance CURRENT"
                )
            if event_prefix_offset <= current.manifest["event_prefix_offset"]:
                raise CheckpointIntegrityError(
                    "checkpoint event prefix does not advance CURRENT"
                )
            if final_frame_hash == current.manifest["final_frame_hash"]:
                raise CheckpointIntegrityError(
                    "checkpoint final frame hash does not advance CURRENT"
                )
            if _checkpoint_identity_bytes(manifest) != (
                _checkpoint_identity_bytes(current.manifest)
            ):
                raise CheckpointIntegrityError(
                    "checkpoint identity differs from CURRENT ancestry"
                )
        elif expected_current_hash != NULL_HASH:
            raise CheckpointIntegrityError("CURRENT unexpectedly absent")
        _atomic_replace_file_at(
            parent_fd,
            current_path.name,
            (final.name + "\n").encode("ascii"),
            display=current_path,
        )
        state = published_state
        retain_checkpoint_history(run_dir, _checkpoints_fd=parent_fd)
        try:
            verify_named_object(
                run_fd,
                "checkpoints",
                parent_fd,
                description="checkpoint root",
            )
            verify_anchored_directory(
                run_dir,
                run_fd,
                description="checkpoint run directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint root changed during commit"
            ) from exc
        return state
    except BaseException:
        if not published and stage_identity is not None:
            try:
                _remove_recovery_directory_at(
                    parent_fd,
                    stage.name,
                    display=stage,
                    purpose="failed-checkpoint-stage",
                    expected_identity=stage_identity,
                )
            except (OSError, CheckpointIntegrityError):
                # Preserve the primary failure. A writer-locked recovery pass
                # will only remove this exact recognizable stage after
                # revalidating its inode and contents.
                pass
        raise
    finally:
        if stage_fd is not None:
            os.close(stage_fd)
        os.close(parent_fd)
        os.close(run_fd)


def _anchor_name(generation: int, content_hash: str) -> str:
    return f"anchor-{generation:020d}-{content_hash}.json"


def _anchor_payload(state: CheckpointState) -> dict[str, Any]:
    manifest = state.manifest
    return {
        "schema_version": ANCHOR_SCHEMA,
        "checkpoint_schema_version": manifest["schema_version"],
        "artifact_schema_version": manifest["artifact_schema_version"],
        "event_schema_version": manifest["event_schema_version"],
        "frame_chain_schema_version": manifest[
            "frame_chain_schema_version"
        ],
        "generation": state.generation,
        "checkpoint_content_hash": state.manifest_hash,
        "parent_checkpoint_hash": manifest["parent_checkpoint_hash"],
        "configuration_hash": manifest["configuration_hash"],
        "implementation_digest": manifest["implementation_digest"],
        "preparation_identities": manifest["preparation_identities"],
        "runtime_fingerprint": manifest["runtime_fingerprint"],
        "reduction_topology": manifest["reduction_topology"],
        "last_completed_round": manifest["last_completed_round"],
        "next_round": manifest["next_round"],
        "event_prefix_offset": manifest["event_prefix_offset"],
        "event_prefix_hash": manifest["final_frame_hash"],
    }


def _legacy_anchor_projection(state: CheckpointState) -> dict[str, Any]:
    manifest = state.manifest
    return {
        "schema_version": LEGACY_ANCHOR_SCHEMA,
        "generation": state.generation,
        "checkpoint_content_hash": state.manifest_hash,
        "parent_checkpoint_hash": manifest["parent_checkpoint_hash"],
        "configuration_hash": manifest["configuration_hash"],
        "implementation_digest": manifest["implementation_digest"],
        "preparation_identities": manifest["preparation_identities"],
        "artifact_schema_version": manifest["artifact_schema_version"],
        "event_schema_version": manifest["event_schema_version"],
        "event_prefix_hash": manifest["final_frame_hash"],
    }


def _validate_anchor_data(anchor: Any, *, path_name: str) -> dict[str, Any]:
    if type(anchor) is not dict:
        raise CheckpointIntegrityError("ancestry anchor must be a JSON object")
    schema = anchor.get("schema_version")
    if type(schema) is not int or schema not in {
        LEGACY_ANCHOR_SCHEMA,
        ANCHOR_SCHEMA,
    }:
        raise CheckpointIntegrityError("unsupported ancestry anchor schema")
    expected_fields = (
        _ANCHOR_FIELDS if schema == ANCHOR_SCHEMA else _LEGACY_ANCHOR_FIELDS
    )
    _require_exact_fields(
        anchor,
        expected_fields,
        description="ancestry anchor",
    )
    generation = _require_int(
        anchor["generation"],
        description="ancestry anchor generation",
        maximum=10**20 - 1,
    )
    checkpoint_hash = _require_hash(
        anchor["checkpoint_content_hash"],
        description="ancestry anchor checkpoint hash",
    )
    parent_hash = _require_hash(
        anchor["parent_checkpoint_hash"],
        description="ancestry anchor parent hash",
    )
    if (generation == 0) != (parent_hash == NULL_HASH):
        raise CheckpointIntegrityError(
            "ancestry anchor generation/parent relationship is invalid"
        )
    for field in ("configuration_hash", "implementation_digest"):
        _require_hash(
            anchor[field],
            description=f"ancestry anchor {field.replace('_', ' ')}",
        )
    _require_object(
        anchor["preparation_identities"],
        description="ancestry anchor preparation identities",
        allow_empty=False,
    )
    if (
        type(anchor["artifact_schema_version"]) is not int
        or anchor["artifact_schema_version"] != 1
        or type(anchor["event_schema_version"]) is not int
        or anchor["event_schema_version"] != 1
    ):
        raise CheckpointIntegrityError(
            "unsupported ancestry anchor artifact/event schema"
        )
    _require_hash(
        anchor["event_prefix_hash"],
        description="ancestry anchor event prefix hash",
    )
    if schema == ANCHOR_SCHEMA:
        if (
            type(anchor["checkpoint_schema_version"]) is not int
            or anchor["checkpoint_schema_version"] != CHECKPOINT_SCHEMA
            or type(anchor["frame_chain_schema_version"]) is not int
            or anchor["frame_chain_schema_version"] != 1
        ):
            raise CheckpointIntegrityError(
                "unsupported ancestry anchor checkpoint/frame schema"
            )
        _require_object(
            anchor["runtime_fingerprint"],
            description="ancestry anchor runtime fingerprint",
            allow_empty=False,
        )
        _require_object(
            anchor["reduction_topology"],
            description="ancestry anchor reduction topology",
            allow_empty=False,
        )
        last_round = _require_int(
            anchor["last_completed_round"],
            description="ancestry anchor last completed round",
            maximum=(1 << 31) - 1,
        )
        next_round = _require_int(
            anchor["next_round"],
            description="ancestry anchor next round",
            minimum=1,
            maximum=1 << 31,
        )
        if (
            next_round != last_round + 1
            or (generation == 0) != (last_round == 0)
            or generation > last_round
        ):
            raise CheckpointIntegrityError(
                "ancestry anchor generation/round relationship is invalid"
            )
        event_offset = _require_int(
            anchor["event_prefix_offset"],
            description="ancestry anchor event prefix offset",
        )
        if last_round == 0:
            if event_offset != 0 or anchor["event_prefix_hash"] != NULL_HASH:
                raise CheckpointIntegrityError(
                    "round-zero ancestry anchor has a nonempty event prefix"
                )
        elif event_offset == 0 or anchor["event_prefix_hash"] == NULL_HASH:
            raise CheckpointIntegrityError(
                "trained ancestry anchor has an empty event prefix identity"
            )
    expected_name = _anchor_name(generation, checkpoint_hash)
    if path_name != expected_name:
        raise CheckpointIntegrityError("anchor name/content mismatch")
    return anchor


def _read_anchor(path: Path) -> dict[str, Any]:
    raw = _read_regular_file(path)
    anchor = _decode_canonical_json(raw, description="ancestry anchor")
    return _validate_anchor_data(anchor, path_name=path.name)


def _read_anchor_at(
    anchors_fd: int,
    name: str,
    *,
    anchors_dir: Path,
) -> dict[str, Any]:
    raw = _read_regular_at(
        anchors_fd,
        name,
        display=anchors_dir / name,
    )
    anchor = _decode_canonical_json(raw, description="ancestry anchor")
    return _validate_anchor_data(anchor, path_name=name)


def _validate_anchor_against_state(
    anchor: Mapping[str, Any],
    state: CheckpointState,
) -> None:
    expected = (
        _anchor_payload(state)
        if anchor["schema_version"] == ANCHOR_SCHEMA
        else _legacy_anchor_projection(state)
    )
    if canonical_json_bytes(anchor) != canonical_json_bytes(expected):
        raise CheckpointIntegrityError(
            "ancestry anchor/checkpoint identity mismatch"
        )


def _publish_anchor_at(
    anchors_fd: int,
    anchors_dir: Path,
    state: CheckpointState,
) -> Path:
    anchor = _anchor_payload(state)
    name = _anchor_name(state.generation, state.manifest_hash)
    destination = anchors_dir / name
    try:
        destination_info = os.stat(
            name,
            dir_fd=anchors_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        destination_info = None
    if destination_info is not None:
        if (
            stat.S_ISLNK(destination_info.st_mode)
            or not stat.S_ISREG(destination_info.st_mode)
        ):
            raise CheckpointIntegrityError(
                "unsafe ancestry anchor destination"
            )
        existing = _read_anchor_at(
            anchors_fd,
            name,
            anchors_dir=anchors_dir,
        )
        _validate_anchor_against_state(existing, state)
        return destination
    temporary_name = f".{name}.tmp-{secrets.token_hex(8)}"
    temporary = anchors_dir / temporary_name
    temporary_fd: int | None = None
    temporary_identity: tuple[int, int] | None = None
    try:
        _write_new_file_at(
            anchors_fd,
            temporary_name,
            canonical_json_bytes(anchor),
            display=temporary,
        )
        temporary_fd = _open_regular_at(
            anchors_fd,
            temporary_name,
            display=temporary,
        )
        temporary_info = os.fstat(temporary_fd)
        temporary_identity = (
            temporary_info.st_dev,
            temporary_info.st_ino,
        )
        try:
            rename_noreplace(
                temporary,
                destination,
                expected_source_fd=temporary_fd,
                parent_fd=anchors_fd,
            )
        except FileExistsError:
            existing = _read_anchor_at(
                anchors_fd,
                name,
                anchors_dir=anchors_dir,
            )
            _validate_anchor_against_state(existing, state)
        os.fsync(anchors_fd)
        return destination
    finally:
        if temporary_fd is not None:
            os.close(temporary_fd)
        if temporary_identity is not None:
            try:
                current = os.stat(
                    temporary_name,
                    dir_fd=anchors_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                pass
            else:
                if (
                    current.st_dev,
                    current.st_ino,
                ) == temporary_identity:
                    _unlink_regular_at(
                        anchors_fd,
                        temporary_name,
                        purpose="temporary ancestry anchor",
                        expected_identity=temporary_identity,
                    )
                    os.fsync(anchors_fd)


def _publish_anchor(anchors_dir: Path, state: CheckpointState) -> Path:
    anchors_dir = Path(anchors_dir)
    try:
        anchors_fd = open_anchored_directory(anchors_dir)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "cannot safely open ancestry anchor directory"
        ) from exc
    try:
        destination = _publish_anchor_at(anchors_fd, anchors_dir, state)
        verify_anchored_directory(
            anchors_dir,
            anchors_fd,
            description="ancestry anchor directory",
        )
        return destination
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "ancestry anchor directory changed during publication"
        ) from exc
    finally:
        os.close(anchors_fd)


def _remove_checkpoint_weights(
    state: CheckpointState,
    *,
    allow_manifest_subset: bool,
    checkpoints_fd: int | None = None,
) -> None:
    if checkpoints_fd is None:
        try:
            checkpoint_fd = open_anchored_directory(state.directory)
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "cannot safely open checkpoint for retention"
            ) from exc
    else:
        checkpoint_fd = _open_directory_at(
            checkpoints_fd,
            state.directory.name,
            display=state.directory,
        )
    weights_fd: int | None = None
    try:
        checkpoint_info = os.fstat(checkpoint_fd)
        if (
            state.directory_device is not None
            and (
                checkpoint_info.st_dev != state.directory_device
                or checkpoint_info.st_ino != state.directory_inode
            )
        ):
            raise CheckpointIntegrityError(
                "checkpoint changed before retention cleanup"
            )
        weights_before = os.stat(
            "weights",
            dir_fd=checkpoint_fd,
            follow_symlinks=False,
        )
        if (
            stat.S_ISLNK(weights_before.st_mode)
            or not stat.S_ISDIR(weights_before.st_mode)
        ):
            raise CheckpointIntegrityError(
                "unsafe checkpoint retention target"
            )
        weights_fd = os.open(
            "weights",
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=checkpoint_fd,
        )
        weights_opened = os.fstat(weights_fd)
        if (
            weights_opened.st_dev != weights_before.st_dev
            or weights_opened.st_ino != weights_before.st_ino
        ):
            raise CheckpointIntegrityError(
                "checkpoint weights changed while retention opened them"
            )
        expected = [
            item["path"] for item in state.manifest["weight_shards"]
        ]
        present = set(os.listdir(weights_fd))
        expected_set = set(expected)
        if (
            (allow_manifest_subset and not present <= expected_set)
            or (not allow_manifest_subset and present != expected_set)
        ):
            raise CheckpointIntegrityError(
                "checkpoint retention found unmanifested shard entries"
            )
        for name in expected:
            if name not in present:
                continue
            info = os.stat(
                name,
                dir_fd=weights_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                raise CheckpointIntegrityError(
                    "unsafe checkpoint retention target"
                )
        for name in expected:
            if name in present:
                os.unlink(name, dir_fd=weights_fd)
        os.fsync(weights_fd)
        try:
            verify_named_object(
                checkpoint_fd,
                "weights",
                weights_fd,
                description="checkpoint retention weights",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint weights changed during retention"
            ) from exc
        os.rmdir("weights", dir_fd=checkpoint_fd)
        os.fsync(checkpoint_fd)
        try:
            if checkpoints_fd is None:
                verify_anchored_directory(
                    state.directory,
                    checkpoint_fd,
                    description="retained checkpoint directory",
                )
            else:
                verify_named_object(
                    checkpoints_fd,
                    state.directory.name,
                    checkpoint_fd,
                    description="retained checkpoint directory",
                )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint changed during retention"
            ) from exc
    finally:
        if weights_fd is not None:
            os.close(weights_fd)
        os.close(checkpoint_fd)


def retain_checkpoint_history(
    run_dir: Path,
    *,
    _checkpoints_fd: int | None = None,
) -> None:
    """Keep all compact anchors and the newest two full checkpoints."""

    checkpoints = Path(run_dir) / "checkpoints"
    anchors = checkpoints / "anchors"
    owns_checkpoints_fd = _checkpoints_fd is None
    if _checkpoints_fd is None:
        try:
            checkpoints_fd = open_anchored_directory(checkpoints)
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "cannot safely open checkpoint retention directory"
            ) from exc
    else:
        checkpoints_fd = _checkpoints_fd
    anchors_fd: int | None = None
    try:
        try:
            os.stat(
                "anchors",
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            os.mkdir("anchors", mode=0o700, dir_fd=checkpoints_fd)
            os.fsync(checkpoints_fd)
        anchors_fd = _open_directory_at(
            checkpoints_fd,
            "anchors",
            display=anchors,
        )
        os.fsync(anchors_fd)
        verify_named_object(
            checkpoints_fd,
            "anchors",
            anchors_fd,
            description="ancestry anchor directory",
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        if anchors_fd is not None:
            os.close(anchors_fd)
        if owns_checkpoints_fd:
            os.close(checkpoints_fd)
        raise CheckpointIntegrityError(
            "checkpoint retention namespace changed"
        ) from exc
    except BaseException:
        if anchors_fd is not None:
            os.close(anchors_fd)
        if owns_checkpoints_fd:
            os.close(checkpoints_fd)
        raise
    assert anchors_fd is not None
    try:
        anchored_hashes = _read_anchor_chain_at(
            checkpoints_fd,
            checkpoints,
            anchors_fd=anchors_fd,
        )
        states: list[CheckpointState] = []
        for name in os.listdir(checkpoints_fd):
            # A checkpoint whose bulky ``weights`` entry has already been
            # released is represented by its immutable anchor.
            if _checkpoint_generation(name) is None:
                continue
            child = checkpoints / name
            child_info = os.stat(
                name,
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(child_info.st_mode) or not stat.S_ISDIR(
                child_info.st_mode
            ):
                raise CheckpointIntegrityError(
                    "unsafe checkpoint retention entry"
                )
            child_fd = _open_directory_at(
                checkpoints_fd,
                name,
                display=child,
            )
            remove_partial = False
            try:
                state = _checkpoint_state_from_fd(child, child_fd)
                verify_named_object(
                    checkpoints_fd,
                    name,
                    child_fd,
                    description="checkpoint retention entry",
                )
                try:
                    weights_info = os.stat(
                        "weights",
                        dir_fd=child_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    if state.manifest_hash not in anchored_hashes:
                        raise CheckpointIntegrityError(
                            "compact checkpoint has no authenticated ancestry anchor"
                        )
                    _publish_anchor_at(anchors_fd, anchors, state)
                    if set(os.listdir(child_fd)) != {"MANIFEST.json"}:
                        raise CheckpointIntegrityError(
                            "compact checkpoint directory has unexpected entries"
                        )
                    continue
                if stat.S_ISLNK(weights_info.st_mode) or not stat.S_ISDIR(
                    weights_info.st_mode
                ):
                    raise CheckpointIntegrityError(
                        "unsafe checkpoint weights directory"
                    )
                weights_fd = _open_directory_at(
                    child_fd,
                    "weights",
                    display=child / "weights",
                )
                try:
                    present = set(os.listdir(weights_fd))
                    verify_named_object(
                        child_fd,
                        "weights",
                        weights_fd,
                        description="checkpoint retention weights",
                    )
                finally:
                    os.close(weights_fd)
                expected = {
                    item["path"] for item in state.manifest["weight_shards"]
                }
                if present != expected:
                    if state.manifest_hash not in anchored_hashes:
                        raise CheckpointIntegrityError(
                            "partial checkpoint retention lacks an authenticated anchor"
                        )
                    _publish_anchor_at(anchors_fd, anchors, state)
                    remove_partial = True
                else:
                    states.append(
                        _read_checkpoint_from_fd(
                            child,
                            child_fd,
                            validate_weights=False,
                        )
                    )
            finally:
                os.close(child_fd)
            if remove_partial:
                _remove_checkpoint_weights(
                    state,
                    allow_manifest_subset=True,
                    checkpoints_fd=checkpoints_fd,
                )

        states.sort(key=lambda state: state.generation)
        for old in states[:-2]:
            _publish_anchor_at(anchors_fd, anchors, old)
            _remove_checkpoint_weights(
                old,
                allow_manifest_subset=False,
                checkpoints_fd=checkpoints_fd,
            )
        os.fsync(anchors_fd)
        os.fsync(checkpoints_fd)
        try:
            verify_named_object(
                checkpoints_fd,
                "anchors",
                anchors_fd,
                description="ancestry anchor directory",
            )
            verify_anchored_directory(
                checkpoints,
                checkpoints_fd,
                description="checkpoint retention directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint retention root changed"
            ) from exc
    finally:
        os.close(anchors_fd)
        if owns_checkpoints_fd:
            os.close(checkpoints_fd)


def _read_anchor_chain_at(
    checkpoints_fd: int,
    checkpoints: Path,
    *,
    anchors_fd: int | None = None,
) -> dict[str, dict[str, Any]]:
    anchors_dir = checkpoints / "anchors"
    by_hash: dict[str, dict[str, Any]] = {}
    owns_anchors_fd = anchors_fd is None
    by_generation: dict[int, dict[str, Any]] = {}
    children_by_parent: dict[str, str] = {}
    try:
        if anchors_fd is None:
            try:
                os.stat(
                    "anchors",
                    dir_fd=checkpoints_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                return by_hash
            anchors_fd = _open_directory_at(
                checkpoints_fd,
                "anchors",
                display=anchors_dir,
            )
        assert anchors_fd is not None
        for name in os.listdir(anchors_fd):
            path_info = os.stat(
                name,
                dir_fd=anchors_fd,
                follow_symlinks=False,
            )
            if _ANCHOR_TEMP_RE.fullmatch(name):
                # Recognizable pre-publication debris is not a durable
                # anchor. A writer-locked recovery pass removes it.
                if stat.S_ISLNK(path_info.st_mode) or not stat.S_ISREG(
                    path_info.st_mode
                ):
                    raise CheckpointIntegrityError(
                        "unsafe temporary anchor"
                    )
                continue
            if stat.S_ISLNK(path_info.st_mode) or not stat.S_ISREG(
                path_info.st_mode
            ):
                raise CheckpointIntegrityError("unsafe ancestry anchor")
            anchor = _read_anchor_at(
                anchors_fd,
                name,
                anchors_dir=anchors_dir,
            )
            content_hash = anchor["checkpoint_content_hash"]
            generation = anchor["generation"]
            parent_hash = anchor["parent_checkpoint_hash"]
            if content_hash in by_hash or generation in by_generation:
                raise CheckpointIntegrityError(
                    "duplicate or forked ancestry anchor"
                )
            if parent_hash in children_by_parent:
                raise CheckpointIntegrityError("forked ancestry anchor")
            by_hash[content_hash] = anchor
            by_generation[generation] = anchor
            children_by_parent[parent_hash] = content_hash
        try:
            verify_named_object(
                checkpoints_fd,
                "anchors",
                anchors_fd,
                description="ancestry anchor directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "ancestry anchor namespace changed during validation"
            ) from exc
    finally:
        if anchors_fd is not None and owns_anchors_fd:
            os.close(anchors_fd)
    previous_hash = NULL_HASH
    for expected_generation, generation in enumerate(sorted(by_generation)):
        if generation != expected_generation:
            raise CheckpointIntegrityError(
                "ancestry anchor generation gap or fork"
            )
        anchor = by_generation[generation]
        if anchor["parent_checkpoint_hash"] != previous_hash:
            raise CheckpointIntegrityError(
                "ancestry anchor parent gap or fork"
            )
        previous_hash = anchor["checkpoint_content_hash"]
    return by_hash


def _read_anchor_chain(checkpoints: Path) -> dict[str, dict[str, Any]]:
    checkpoints = Path(checkpoints)
    try:
        checkpoints_fd = open_anchored_directory(checkpoints)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "unsafe checkpoint directory while reading anchors"
        ) from exc
    try:
        anchors = _read_anchor_chain_at(checkpoints_fd, checkpoints)
        verify_anchored_directory(
            checkpoints,
            checkpoints_fd,
            description="checkpoint directory",
        )
        return anchors
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "checkpoint directory changed while reading anchors"
        ) from exc
    finally:
        os.close(checkpoints_fd)


def _validate_ancestry_at(
    checkpoints_fd: int,
    run_dir: Path,
    newest: CheckpointState,
    *,
    weight_buffer_bytes: int = 1024 * 1024,
) -> None:
    checkpoints = Path(run_dir) / "checkpoints"
    anchors = _read_anchor_chain_at(checkpoints_fd, checkpoints)
    full: dict[str, CheckpointState] = {}
    manifests_by_generation: dict[int, CheckpointState] = {}
    for name in os.listdir(checkpoints_fd):
        if _checkpoint_generation(name) is None:
            continue
        child = checkpoints / name
        child_fd: int | None = None
        try:
            child_info = os.stat(
                name,
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(child_info.st_mode) or not stat.S_ISDIR(
                child_info.st_mode
            ):
                continue
            child_fd = _open_directory_at(
                checkpoints_fd,
                name,
                display=child,
            )
            state = _checkpoint_state_from_fd(child, child_fd)
            verify_named_object(
                checkpoints_fd,
                name,
                child_fd,
                description="checkpoint ancestry entry",
            )
        except (OSError, CheckpointIntegrityError):
            if child_fd is not None:
                os.close(child_fd)
            continue
        assert child_fd is not None
        try:
            try:
                weights_info = os.stat(
                    "weights",
                    dir_fd=child_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                try:
                    entries = set(os.listdir(child_fd))
                except OSError:
                    continue
                if entries != {"MANIFEST.json"}:
                    continue
                manifests_by_generation[state.generation] = state
                continue
            if stat.S_ISLNK(weights_info.st_mode) or not stat.S_ISDIR(
                weights_info.st_mode
            ):
                continue
            weights_fd = _open_directory_at(
                child_fd,
                "weights",
                display=child / "weights",
            )
            try:
                present = set(os.listdir(weights_fd))
                expected = {
                    item["path"] for item in state.manifest["weight_shards"]
                }
                if not present <= expected:
                    continue
                safe = True
                for shard_name in present:
                    entry_info = os.stat(
                        shard_name,
                        dir_fd=weights_fd,
                        follow_symlinks=False,
                    )
                    if stat.S_ISLNK(entry_info.st_mode) or not stat.S_ISREG(
                        entry_info.st_mode
                    ):
                        safe = False
                        break
                verify_named_object(
                    child_fd,
                    "weights",
                    weights_fd,
                    description="checkpoint ancestry weights",
                )
            except (OSError, CheckpointIntegrityError):
                continue
            finally:
                os.close(weights_fd)
            if not safe:
                continue
            manifests_by_generation[state.generation] = state
            if present == expected:
                try:
                    verified = (
                        newest
                        if (
                            state.directory == newest.directory
                            and state.manifest_hash == newest.manifest_hash
                            and state.directory_device
                            == newest.directory_device
                            and state.directory_inode
                            == newest.directory_inode
                        )
                        else _read_checkpoint_from_fd(
                            child,
                            child_fd,
                            validate_weights=True,
                            weight_buffer_bytes=weight_buffer_bytes,
                        )
                    )
                except (OSError, CheckpointIntegrityError):
                    continue
                full[verified.manifest_hash] = verified
        finally:
            os.close(child_fd)

    nodes = dict(full)
    for anchor_hash, anchor in anchors.items():
        generation = anchor["generation"]
        state = manifests_by_generation.get(generation)
        if state is None or state.manifest_hash != anchor_hash:
            raise CheckpointIntegrityError(
                "ancestry anchor has no matching checkpoint manifest"
            )
        _validate_anchor_against_state(anchor, state)
        nodes[anchor_hash] = state

    seen: set[str] = set()
    cursor_hash = newest.manifest_hash
    expected_generation = newest.generation
    identities = _checkpoint_identity_bytes(newest.manifest)
    previous_round: int | None = None
    previous_offset: int | None = None
    previous_frame_hash: str | None = None
    while cursor_hash != NULL_HASH:
        if cursor_hash in seen:
            raise CheckpointIntegrityError("checkpoint ancestry cycle")
        seen.add(cursor_hash)
        state = nodes.get(cursor_hash)
        if state is None:
            raise CheckpointIntegrityError("checkpoint ancestry gap")
        node = state.manifest
        if node["generation"] != expected_generation:
            raise CheckpointIntegrityError("checkpoint ancestry generation gap or fork")
        if _checkpoint_identity_bytes(node) != identities:
            raise CheckpointIntegrityError("checkpoint ancestry identity changed")
        node_round = node["last_completed_round"]
        if previous_round is not None and node_round >= previous_round:
            raise CheckpointIntegrityError(
                "checkpoint ancestry round order is invalid"
            )
        node_offset = node["event_prefix_offset"]
        if previous_offset is not None and node_offset >= previous_offset:
            raise CheckpointIntegrityError(
                "checkpoint ancestry event-prefix order is invalid"
            )
        node_frame_hash = node["final_frame_hash"]
        if (
            previous_frame_hash is not None
            and node_frame_hash == previous_frame_hash
        ):
            raise CheckpointIntegrityError(
                "checkpoint ancestry frame hash does not advance"
            )
        previous_round = node_round
        previous_offset = node_offset
        previous_frame_hash = node_frame_hash
        cursor_hash = node["parent_checkpoint_hash"]
        expected_generation -= 1
    if expected_generation != -1:
        raise CheckpointIntegrityError("checkpoint ancestry does not reach genesis")
    if previous_round != 0:
        raise CheckpointIntegrityError(
            "checkpoint ancestry does not reach round zero"
        )


def validate_ancestry(
    run_dir: Path,
    newest: CheckpointState,
    *,
    weight_buffer_bytes: int = 1024 * 1024,
) -> None:
    checkpoints = Path(run_dir) / "checkpoints"
    try:
        checkpoints_fd = open_anchored_directory(checkpoints)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "unsafe checkpoint directory during ancestry validation"
        ) from exc
    try:
        _validate_ancestry_at(
            checkpoints_fd,
            run_dir,
            newest,
            weight_buffer_bytes=weight_buffer_bytes,
        )
        verify_anchored_directory(
            checkpoints,
            checkpoints_fd,
            description="checkpoint ancestry root",
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "checkpoint root changed during ancestry validation"
        ) from exc
    finally:
        os.close(checkpoints_fd)


def read_current_checkpoint(
    run_dir: Path,
    *,
    weight_buffer_bytes: int = 1024 * 1024,
) -> CheckpointState:
    """Read the checkpoint named by ``CURRENT`` without recovery fallback.

    Verification is deliberately stricter than resume recovery: it must
    diagnose an interrupted or stale publication rather than silently select
    another checkpoint and make the run appear healthy.
    """

    checkpoints = Path(run_dir) / "checkpoints"
    try:
        checkpoints_fd = open_anchored_directory(checkpoints)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "unsafe checkpoint root while reading CURRENT"
        ) from exc
    try:
        current_name = _read_current_name_at(checkpoints_fd, checkpoints)
        current_generation = _checkpoint_generation(current_name)
        assert current_generation is not None
        state = _read_checkpoint_at(
            checkpoints_fd,
            current_name,
            checkpoints=checkpoints,
            validate_weights=True,
            weight_buffer_bytes=weight_buffer_bytes,
        )
        _validate_ancestry_at(
            checkpoints_fd,
            run_dir,
            state,
            weight_buffer_bytes=weight_buffer_bytes,
        )
        for name in os.listdir(checkpoints_fd):
            if not name.startswith("checkpoint-"):
                continue
            generation = _checkpoint_generation(name)
            if generation is None:
                raise CheckpointIntegrityError(
                    f"noncanonical checkpoint entry: {name}"
                )
            if generation > current_generation:
                raise CheckpointIntegrityError(
                    "CURRENT does not name the newest durable checkpoint"
                )
        try:
            verify_anchored_directory(
                checkpoints,
                checkpoints_fd,
                description="CURRENT checkpoint root",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint root changed while reading CURRENT"
            ) from exc
        return state
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "checkpoint root changed while reading CURRENT"
        ) from exc
    finally:
        os.close(checkpoints_fd)


def select_recovery_checkpoint(
    run_dir: Path,
    *,
    weight_buffer_bytes: int = 1024 * 1024,
    _checkpoints_fd: int | None = None,
) -> CheckpointState:
    """Select the newest fully valid checkpoint, falling back from ``CURRENT``."""

    checkpoints = Path(run_dir) / "checkpoints"
    owns_checkpoints_fd = _checkpoints_fd is None
    if _checkpoints_fd is None:
        try:
            checkpoints_fd = open_anchored_directory(checkpoints)
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "unsafe checkpoint root during recovery selection"
            ) from exc
    else:
        checkpoints_fd = _checkpoints_fd
    try:
        candidates: list[tuple[int, str]] = []
        errors: list[str] = []
        try:
            os.stat(
                "CURRENT",
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            try:
                current_name = _read_current_name_at(
                    checkpoints_fd,
                    checkpoints,
                )
                current_generation = _checkpoint_generation(current_name)
                assert current_generation is not None
                candidates.append((current_generation, current_name))
            except (OSError, CheckpointIntegrityError) as exc:
                errors.append(f"CURRENT: {exc}")
        for name in os.listdir(checkpoints_fd):
            if not name.startswith("checkpoint-"):
                continue
            generation = _checkpoint_generation(name)
            if generation is None:
                errors.append(f"{name}: noncanonical checkpoint name")
                continue
            candidates.append((generation, name))
        candidates.sort(key=lambda item: item[0], reverse=True)
        observed: set[str] = set()
        for _, candidate_name in candidates:
            if candidate_name in observed:
                continue
            observed.add(candidate_name)
            try:
                state = _read_checkpoint_at(
                    checkpoints_fd,
                    candidate_name,
                    checkpoints=checkpoints,
                    validate_weights=True,
                    weight_buffer_bytes=weight_buffer_bytes,
                )
                _validate_ancestry_at(
                    checkpoints_fd,
                    run_dir,
                    state,
                    weight_buffer_bytes=weight_buffer_bytes,
                )
                verify_anchored_directory(
                    checkpoints,
                    checkpoints_fd,
                    description="checkpoint recovery selection root",
                )
                return state
            except (
                OSError,
                ValueError,
                KeyError,
                ArtifactIntegrityError,
                ConfigurationError,
                CheckpointIntegrityError,
            ) as exc:
                errors.append(f"{candidate_name}: {exc}")
        raise CheckpointIntegrityError(
            "no fully valid checkpoint found"
            + (": " + "; ".join(errors) if errors else "")
        )
    finally:
        if owns_checkpoints_fd:
            os.close(checkpoints_fd)


def _remove_recovery_directory_at(
    parent_fd: int,
    name: str,
    *,
    display: Path,
    purpose: str,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    directory_fd: int | None = None
    try:
        before = os.stat(
            name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            expected_identity is not None
            and (before.st_dev, before.st_ino) != expected_identity
        ):
            raise CheckpointIntegrityError(
                f"{purpose} recovery target changed before cleanup"
            )
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(before.st_mode):
            raise CheckpointIntegrityError(
                f"unsafe {purpose} recovery target"
            )
        directory_fd = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        opened = os.fstat(directory_fd)
        if opened.st_dev != before.st_dev or opened.st_ino != before.st_ino:
            raise CheckpointIntegrityError(
                f"{purpose} recovery target changed while opening"
            )
        try:
            verify_named_object(
                parent_fd,
                name,
                directory_fd,
                description=f"{purpose} recovery target",
            )
            remove_tree_fd(directory_fd)
            verify_named_object(
                parent_fd,
                name,
                directory_fd,
                description=f"{purpose} recovery target",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"{purpose} recovery target changed during cleanup"
            ) from exc
        os.rmdir(name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    except CheckpointIntegrityError:
        raise
    except OSError as exc:
        raise CheckpointIntegrityError(
            f"cannot safely remove {purpose} recovery target {display}: {exc}"
        ) from exc
    finally:
        if directory_fd is not None:
            os.close(directory_fd)


def _remove_recovery_directory(
    path: Path,
    *,
    purpose: str,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    path = Path(path)
    try:
        parent_fd = open_anchored_parent(path)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            f"unsafe {purpose} recovery parent"
        ) from exc
    try:
        _remove_recovery_directory_at(
            parent_fd,
            path.name,
            display=path,
            purpose=purpose,
            expected_identity=expected_identity,
        )
        try:
            verify_anchored_directory(
                path.parent,
                parent_fd,
                description=f"{purpose} recovery parent",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"{purpose} recovery parent changed during cleanup"
            ) from exc
    finally:
        os.close(parent_fd)


def _unlink_regular_at(
    parent_fd: int,
    name: str,
    *,
    purpose: str,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    descriptor: int | None = None
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            expected_identity is not None
            and (before.st_dev, before.st_ino) != expected_identity
        ):
            raise CheckpointIntegrityError(
                f"{purpose} changed before cleanup"
            )
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise CheckpointIntegrityError(f"unsafe {purpose}")
        descriptor = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        opened = os.fstat(descriptor)
        if opened.st_dev != before.st_dev or opened.st_ino != before.st_ino:
            raise CheckpointIntegrityError(
                f"{purpose} changed while opening"
            )
        try:
            verify_named_object(
                parent_fd,
                name,
                descriptor,
                description=purpose,
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                f"{purpose} changed during cleanup"
            ) from exc
        os.unlink(name, dir_fd=parent_fd)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _cleanup_recovery_temps(
    checkpoints: Path,
    *,
    _checkpoints_fd: int | None = None,
) -> None:
    checkpoints = Path(checkpoints)
    owns_checkpoints_fd = _checkpoints_fd is None
    if _checkpoints_fd is None:
        try:
            checkpoints_fd = open_anchored_directory(checkpoints)
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "unsafe checkpoint directory during recovery cleanup"
            ) from exc
    else:
        checkpoints_fd = _checkpoints_fd
    anchors_fd: int | None = None
    try:
        try:
            anchors_info = os.stat(
                "anchors",
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            anchors_info = None
        if anchors_info is not None:
            if (
                stat.S_ISLNK(anchors_info.st_mode)
                or not stat.S_ISDIR(anchors_info.st_mode)
            ):
                raise CheckpointIntegrityError(
                    "unsafe ancestry anchor directory"
                )
            anchors_fd = os.open(
                "anchors",
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=checkpoints_fd,
            )
            opened = os.fstat(anchors_fd)
            if (
                opened.st_dev != anchors_info.st_dev
                or opened.st_ino != anchors_info.st_ino
            ):
                raise CheckpointIntegrityError(
                    "ancestry anchor directory changed while opening"
                )
            anchors_changed = False
            for name in os.listdir(anchors_fd):
                if _ANCHOR_TEMP_RE.fullmatch(name) is None:
                    continue
                info = os.stat(
                    name,
                    dir_fd=anchors_fd,
                    follow_symlinks=False,
                )
                _unlink_regular_at(
                    anchors_fd,
                    name,
                    purpose="temporary anchor",
                    expected_identity=(info.st_dev, info.st_ino),
                )
                anchors_changed = True
            if anchors_changed:
                os.fsync(anchors_fd)
            try:
                verify_named_object(
                    checkpoints_fd,
                    "anchors",
                    anchors_fd,
                    description="ancestry anchor directory",
                )
            except (ArtifactIntegrityError, ConfigurationError) as exc:
                raise CheckpointIntegrityError(
                    "ancestry anchor directory changed during cleanup"
                ) from exc
        changed = False
        for name in os.listdir(checkpoints_fd):
            if _CURRENT_TEMP_RE.fullmatch(name) is not None:
                info = os.stat(
                    name,
                    dir_fd=checkpoints_fd,
                    follow_symlinks=False,
                )
                _unlink_regular_at(
                    checkpoints_fd,
                    name,
                    purpose="temporary checkpoint pointer",
                    expected_identity=(info.st_dev, info.st_ino),
                )
                changed = True
                continue
            if _CHECKPOINT_STAGE_RE.fullmatch(name) is None:
                continue
            info = os.stat(
                name,
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
            _remove_recovery_directory_at(
                checkpoints_fd,
                name,
                display=checkpoints / name,
                purpose="checkpoint-stage",
                expected_identity=(info.st_dev, info.st_ino),
            )
            changed = True
        if changed:
            os.fsync(checkpoints_fd)
        try:
            verify_anchored_directory(
                checkpoints,
                checkpoints_fd,
                description="checkpoint recovery directory",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint directory changed during recovery cleanup"
            ) from exc
    finally:
        if anchors_fd is not None:
            os.close(anchors_fd)
        if owns_checkpoints_fd:
            os.close(checkpoints_fd)


def recover_checkpoint_for_resume(
    run_dir: Path,
    *,
    weight_buffer_bytes: int = 1024 * 1024,
    expected_configuration_hash: str | None = None,
    expected_implementation_digest: str | None = None,
    expected_preparation_identities: Mapping[str, Any] | None = None,
    expected_runtime_fingerprint: Mapping[str, Any] | None = None,
    expected_reduction_topology: Mapping[str, Any] | None = None,
) -> CheckpointState | None:
    """Writer-locked recovery selection and repair.

    Recognizable unpublished stage debris is removed.  If no durable
    checkpoint has ever been published, ``None`` lets the caller rebuild
    round zero from verified preparation.  Otherwise the newest valid
    descendant is selected, strictly later invalid generations are discarded,
    and ``CURRENT`` is durably repaired before training continues.
    """

    checkpoints = Path(run_dir) / "checkpoints"
    try:
        checkpoints_fd = open_anchored_directory(checkpoints)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "unsafe checkpoint root during recovery"
        ) from exc
    try:
        _cleanup_recovery_temps(
            checkpoints,
            _checkpoints_fd=checkpoints_fd,
        )
        durable: list[tuple[int, str, tuple[int, int]]] = []
        for name in os.listdir(checkpoints_fd):
            if not name.startswith("checkpoint-"):
                continue
            generation = _checkpoint_generation(name)
            if generation is None:
                raise CheckpointIntegrityError(
                    f"noncanonical checkpoint entry: {name}"
                )
            child_info = os.stat(
                name,
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(child_info.st_mode) or not stat.S_ISDIR(
                child_info.st_mode
            ):
                raise CheckpointIntegrityError(
                    "unsafe durable checkpoint entry"
                )
            durable.append(
                (
                    generation,
                    name,
                    (child_info.st_dev, child_info.st_ino),
                )
            )
        try:
            os.stat(
                "CURRENT",
                dir_fd=checkpoints_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            current_exists = False
        else:
            current_exists = True
        anchors_fd: int | None = None
        try:
            try:
                os.stat(
                    "anchors",
                    dir_fd=checkpoints_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                anchor_entries: list[str] = []
            else:
                anchors_fd = _open_directory_at(
                    checkpoints_fd,
                    "anchors",
                    display=checkpoints / "anchors",
                )
                anchor_entries = os.listdir(anchors_fd)
                verify_named_object(
                    checkpoints_fd,
                    "anchors",
                    anchors_fd,
                    description="recovery ancestry anchor directory",
                )
        finally:
            if anchors_fd is not None:
                os.close(anchors_fd)
        if not durable:
            if current_exists or anchor_entries:
                raise CheckpointIntegrityError(
                    "checkpoint metadata exists without a durable checkpoint"
                )
            verify_anchored_directory(
                checkpoints,
                checkpoints_fd,
                description="empty checkpoint recovery root",
            )
            return None

        selected = select_recovery_checkpoint(
            run_dir,
            weight_buffer_bytes=weight_buffer_bytes,
            _checkpoints_fd=checkpoints_fd,
        )
        expected_identities = {
            "configuration_hash": expected_configuration_hash,
            "implementation_digest": expected_implementation_digest,
            "preparation_identities": (
                dict(expected_preparation_identities)
                if expected_preparation_identities is not None
                else None
            ),
            "runtime_fingerprint": (
                dict(expected_runtime_fingerprint)
                if expected_runtime_fingerprint is not None
                else None
            ),
            "reduction_topology": (
                dict(expected_reduction_topology)
                if expected_reduction_topology is not None
                else None
            ),
        }
        for field, expected in expected_identities.items():
            if expected is not None and selected.manifest[field] != expected:
                raise CheckpointIntegrityError(
                    "selected checkpoint changed expected "
                    f"{field.replace('_', ' ')}"
                )
        changed = False
        for generation, name, identity in durable:
            if generation <= selected.generation:
                continue
            _remove_recovery_directory_at(
                checkpoints_fd,
                name,
                display=checkpoints / name,
                purpose="later-checkpoint",
                expected_identity=identity,
            )
            changed = True
        if changed:
            os.fsync(checkpoints_fd)
        desired_current = (selected.directory.name + "\n").encode("ascii")
        try:
            current_is_exact = (
                _read_regular_at(
                    checkpoints_fd,
                    "CURRENT",
                    display=checkpoints / "CURRENT",
                )
                == desired_current
            )
        except (OSError, CheckpointIntegrityError):
            current_is_exact = False
        if not current_is_exact:
            _atomic_replace_file_at(
                checkpoints_fd,
                "CURRENT",
                desired_current,
                display=checkpoints / "CURRENT",
            )
        # Retention publication/removal may have been interrupted after
        # CURRENT became durable. Repeating recovery then performs no
        # publication or deletion.
        retain_checkpoint_history(
            run_dir,
            _checkpoints_fd=checkpoints_fd,
        )
        try:
            verify_anchored_directory(
                checkpoints,
                checkpoints_fd,
                description="checkpoint recovery root",
            )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise CheckpointIntegrityError(
                "checkpoint root changed during recovery"
            ) from exc
        return selected
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise CheckpointIntegrityError(
            "checkpoint root changed during recovery"
        ) from exc
    finally:
        os.close(checkpoints_fd)
