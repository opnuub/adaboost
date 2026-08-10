"""Bounded shard-local operations executed by spawned workers."""

from __future__ import annotations

import hashlib
import math
import os
import stat
import struct
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping

from .fsutil import (
    open_anchored_directory,
    open_anchored_parent,
    open_regular_file,
    verify_anchored_directory,
    verify_named_object,
    write_all,
)
from .numerics import (
    DEFAULT_REDUCTION_CHUNK_VALUES,
    StreamingF32Tree,
    batched_fixed_tree_reduce,
    f32_hex_le,
    from_f32_hex_le,
    normalize_updated_weight_chunk,
    stage_updated_weight_chunk,
)
from .storage import (
    iter_feature_posting_block,
    iter_feature_postings,
    iter_rows,
)


F32 = struct.Struct("<f")
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


@dataclass(frozen=True, slots=True)
class _BoundRegular:
    path: Path
    parent_fd: int
    fd: int
    info: os.stat_result
    description: str

    def verify(self) -> None:
        verify_named_object(
            self.parent_fd,
            self.path.name,
            self.fd,
            description=self.description,
        )
        verify_anchored_directory(
            self.path.parent,
            self.parent_fd,
            description=f"{self.description} parent",
        )

    def stream(self) -> BinaryIO:
        os.lseek(self.fd, 0, os.SEEK_SET)
        return os.fdopen(os.dup(self.fd), "rb", buffering=0)

    @property
    def operational_identity(self) -> dict[str, int]:
        return {
            "device": int(self.info.st_dev),
            "inode": int(self.info.st_ino),
            "size": int(self.info.st_size),
        }

    @property
    def inode_pair(self) -> tuple[int, int]:
        return (int(self.info.st_dev), int(self.info.st_ino))


@contextmanager
def _bound_regular(
    path: Path,
    *,
    description: str,
    expected_size: int | None = None,
    expected_identity: Mapping[str, Any] | None = None,
) -> Iterator[_BoundRegular]:
    target = Path(os.path.abspath(path))
    parent_fd = open_anchored_parent(target)
    descriptor: int | None = None
    try:
        descriptor = open_regular_file(target)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{description} is not a regular file")
        if expected_size is not None and info.st_size != expected_size:
            raise ValueError(f"{description} byte width changed")
        if expected_identity is not None:
            observed = {
                "device": int(info.st_dev),
                "inode": int(info.st_ino),
                "size": int(info.st_size),
            }
            if observed != dict(expected_identity):
                raise ValueError(
                    f"{description} operational identity changed"
                )
        binding = _BoundRegular(
            target,
            parent_fd,
            descriptor,
            info,
            description,
        )
        binding.verify()
        yield binding
        binding.verify()
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


class _TrackedWriter:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.bytes_written = 0
        self.operational_identity: dict[str, int] | None = None

    def write(self, data: bytes) -> int:
        written = self.stream.write(data)
        self.bytes_written += written
        return written

    def flush(self) -> None:
        self.stream.flush()

    def fileno(self) -> int:
        return self.stream.fileno()


@dataclass(frozen=True, slots=True)
class _ClassSidecarState:
    operational_identity: dict[str, int]
    bytes_read: int
    bytes_written: int


@contextmanager
def _bound_output(
    path_value: str,
    scratch_root_value: str,
    *,
    description: str,
    scratch_root_identity: Mapping[str, Any] | None = None,
    output_parent_identity: Mapping[str, Any] | None = None,
) -> Iterator[tuple[Path, _TrackedWriter]]:
    path = _safe_output(path_value, scratch_root_value)
    root = Path(os.path.abspath(scratch_root_value))
    expected_root = _parse_directory_identity(
        scratch_root_identity,
        description="worker scratch root",
    )
    expected_parent = _parse_directory_identity(
        output_parent_identity,
        description=f"{description} parent",
    )
    root_fd = open_anchored_directory(root)
    opened_directories: list[int] = [root_fd]
    links: list[tuple[int, str, int]] = []
    root_info = os.fstat(root_fd)
    if expected_root is not None and (
        root_info.st_dev,
        root_info.st_ino,
    ) != (expected_root["device"], expected_root["inode"]):
        os.close(root_fd)
        raise ValueError("worker scratch root operational identity changed")
    parent_fd = root_fd
    try:
        for component in path.relative_to(root).parts[:-1]:
            before = os.stat(
                component,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(
                before.st_mode
            ):
                raise ValueError(
                    "worker output path has an unsafe component"
                )
            child_fd = os.open(
                component,
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | _O_NOFOLLOW
                | _O_CLOEXEC,
                dir_fd=parent_fd,
            )
            opened = os.fstat(child_fd)
            if (
                opened.st_dev != before.st_dev
                or opened.st_ino != before.st_ino
            ):
                os.close(child_fd)
                raise ValueError(
                    "worker output directory changed while opening"
                )
            verify_named_object(
                parent_fd,
                component,
                child_fd,
                description=f"{description} directory",
            )
            links.append((parent_fd, component, child_fd))
            opened_directories.append(child_fd)
            parent_fd = child_fd
        parent_info = os.fstat(parent_fd)
        if expected_parent is not None and (
            parent_info.st_dev,
            parent_info.st_ino,
        ) != (expected_parent["device"], expected_parent["inode"]):
            raise ValueError(
                f"{description} parent operational identity changed"
            )
        verify_anchored_directory(
            root,
            root_fd,
            description="worker scratch root",
        )
    except BaseException:
        for directory_fd in reversed(opened_directories):
            os.close(directory_fd)
        raise
    descriptor: int | None = None
    stream: BinaryIO | None = None
    try:
        try:
            existing = os.stat(
                path.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            del existing
            raise FileExistsError(path)
        descriptor = os.open(
            path.name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | _O_NOFOLLOW
            | _O_CLOEXEC,
            0o600,
            dir_fd=parent_fd,
        )
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("worker output is not a regular file")
        verify_named_object(
            parent_fd,
            path.name,
            descriptor,
            description=description,
        )
        for link_parent, component, child_fd in links:
            verify_named_object(
                link_parent,
                component,
                child_fd,
                description=f"{description} directory",
            )
        verify_anchored_directory(
            root,
            root_fd,
            description="worker scratch root",
        )
        stream = os.fdopen(descriptor, "wb", buffering=0, closefd=False)
        writer = _TrackedWriter(stream)
        yield path, writer
        writer.flush()
        os.fsync(descriptor)
        os.fsync(parent_fd)
        final_info = os.fstat(descriptor)
        if final_info.st_size != writer.bytes_written:
            raise ValueError("worker output byte count changed")
        verify_named_object(
            parent_fd,
            path.name,
            descriptor,
            description=description,
        )
        for link_parent, component, child_fd in links:
            verify_named_object(
                link_parent,
                component,
                child_fd,
                description=f"{description} directory",
            )
        verify_anchored_directory(
            root,
            root_fd,
            description="worker scratch root",
        )
        writer.operational_identity = {
            "device": int(final_info.st_dev),
            "inode": int(final_info.st_ino),
            "size": int(final_info.st_size),
        }
    finally:
        if stream is not None:
            stream.close()
        if descriptor is not None:
            os.close(descriptor)
        for directory_fd in reversed(opened_directories):
            os.close(directory_fd)


def _buffer_chunk_values(payload: dict[str, Any]) -> int:
    value = payload.get(
        "buffer_chunk_values",
        DEFAULT_REDUCTION_CHUNK_VALUES,
    )
    if type(value) is not int or not 1 <= value <= DEFAULT_REDUCTION_CHUNK_VALUES:
        raise ValueError("invalid worker buffer chunk bound")
    return value


def _prepared_identity(
    payload: Mapping[str, Any],
    name: str,
) -> dict[str, int] | None:
    supplied = payload.get("operational_identities")
    if supplied is None:
        # Direct numerical unit fixtures predate coordinator-propagated
        # preparation identities. Production payloads always include them.
        return None
    if type(supplied) is not dict or name not in supplied:
        raise ValueError(f"missing prepared {name} operational identity")
    return _parse_operational_identity(
        supplied[name],
        description=f"prepared {name}",
    )


def _parse_operational_identity(
    identity: object,
    *,
    description: str,
) -> dict[str, int]:
    if type(identity) is not dict or set(identity) != {
        "device",
        "inode",
        "size",
    }:
        raise ValueError(f"invalid {description} operational identity")
    for field in ("device", "inode", "size"):
        value = identity[field]
        if type(value) is not int or value < 0:
            raise ValueError(
                f"invalid {description} operational identity"
            )
    return {
        "device": identity["device"],
        "inode": identity["inode"],
        "size": identity["size"],
    }


def _parse_directory_identity(
    identity: object,
    *,
    description: str,
) -> dict[str, int] | None:
    if identity is None:
        return None
    if type(identity) is not dict or set(identity) != {
        "device",
        "inode",
    }:
        raise ValueError(f"invalid {description} operational identity")
    for field in ("device", "inode"):
        value = identity[field]
        if type(value) is not int or value < 0:
            raise ValueError(
                f"invalid {description} operational identity"
            )
    return {
        "device": identity["device"],
        "inode": identity["inode"],
    }


def _optional_payload_identity(
    payload: Mapping[str, Any],
    key: str,
    *,
    description: str,
) -> dict[str, int] | None:
    if key not in payload:
        # Direct worker fixtures may omit cross-operation identities.
        return None
    return _parse_operational_identity(
        payload[key],
        description=description,
    )


def _safe_output(path_value: str, scratch_root_value: str) -> Path:
    path = Path(os.path.abspath(path_value))
    root = Path(os.path.abspath(scratch_root_value))
    if os.path.commonpath((path, root)) != str(root) or path == root:
        raise ValueError("worker output path escapes its scratch root")
    return path


def _read_f32(stream, name: str) -> float:
    raw = stream.read(F32.size)
    if len(raw) != F32.size:
        raise ValueError(f"truncated {name}")
    (value,) = F32.unpack(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"invalid {name}")
    return value


def _write_f32(stream, value: float, digest: hashlib._Hash | None = None) -> int:
    raw = F32.pack(value)
    written = stream.write(raw)
    if written != len(raw):
        raise OSError("short float32 write")
    if digest is not None:
        digest.update(raw)
    return written


def _read_exact_regular_buffer(
    binding: _BoundRegular,
    size: int,
) -> bytearray:
    if binding.info.st_size != size:
        raise ValueError("buffered shard artifact width changed")
    result = bytearray(size)
    view = memoryview(result)
    offset = 0
    with binding.stream() as stream:
        while offset < size:
            count = stream.readinto(view[offset:])
            if count is None or count <= 0:
                raise ValueError("short buffered shard read")
            offset += count
        if stream.read(1):
            raise ValueError("buffered shard artifact has trailing bytes")
    return result


def _base(payload: dict[str, Any]) -> dict[str, Any]:
    rows_path = Path(payload["rows_path"])
    weights_path = Path(payload["weights_path"])
    expected_rows = int(payload["row_count"])
    with ExitStack() as stack:
        rows_binding = stack.enter_context(
            _bound_regular(
                rows_path,
                description="prepared row shard",
                expected_identity=_prepared_identity(payload, "rows"),
            )
        )
        weights_binding = stack.enter_context(
            _bound_regular(
                weights_path,
                description="current weight shard",
                expected_size=expected_rows * F32.size,
                expected_identity=_optional_payload_identity(
                    payload,
                    "weights_operational_identity",
                    description="current weight shard",
                ),
            )
        )
        reduction = StreamingF32Tree()
        count = 0
        contribution_chunk: list[float] = []
        chunk_values = _buffer_chunk_values(payload)
        with weights_binding.stream() as weights:
            for row in iter_rows(
                rows_path,
                expected_identity=rows_binding.inode_pair,
            ):
                weight = _read_f32(weights, "current weight")
                contribution_chunk.append(
                    weight if row.label > 0 else 0.0
                )
                if len(contribution_chunk) == chunk_values:
                    reduction.extend_chunk(contribution_chunk)
                    contribution_chunk.clear()
                count += 1
            if contribution_chunk:
                reduction.extend_chunk(contribution_chunk)
            if weights.read(1):
                raise ValueError("trailing bytes in weight shard")
        if count != expected_rows:
            raise ValueError(
                "row count changed while computing base contribution"
            )
        return {
            "base_f32_le": f32_hex_le(reduction.finish()),
            "rows": count,
            "bytes_read": (
                weights_binding.info.st_size
                + rows_binding.info.st_size
            ),
        }


def _read_weight_at(fd: int, row_index: int, row_count: int) -> float:
    if not 0 <= row_index < row_count:
        raise ValueError("posting row index is out of range")
    raw = os.pread(fd, F32.size, row_index * F32.size)
    if len(raw) != F32.size:
        raise ValueError("short random weight read")
    (value,) = F32.unpack(raw)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("invalid current weight")
    return value


def _read_label_map(
    rows_path: Path,
    class_path: Path,
    row_count: int,
    *,
    rows_expected_identity: tuple[int, int],
    rows_size: int,
    parent_operational_identity: Mapping[str, Any] | None = None,
) -> _ClassSidecarState:
    """Create the fixed-width class sidecar used for bounded posting scans."""

    class_path = Path(os.path.abspath(class_path))
    parent_fd = open_anchored_parent(class_path)
    expected_parent = _parse_directory_identity(
        parent_operational_identity,
        description="class-sidecar parent",
    )
    parent_info = os.fstat(parent_fd)
    if expected_parent is not None and (
        parent_info.st_dev,
        parent_info.st_ino,
    ) != (expected_parent["device"], expected_parent["inode"]):
        os.close(parent_fd)
        raise ValueError(
            "class-sidecar parent operational identity changed"
        )
    temporary_name = f".{class_path.name}.tmp-{os.getpid()}"
    temporary_fd: int | None = None

    def bind_published_sidecar(
        *,
        validate_content: bool,
        expected_identity: Mapping[str, Any] | None = None,
    ) -> _ClassSidecarState:
        descriptor: int | None = None
        stream: BinaryIO | None = None
        try:
            descriptor = os.open(
                class_path.name,
                os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
                dir_fd=parent_fd,
            )
            info = os.fstat(descriptor)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_size != row_count
            ):
                raise ValueError("class sidecar has an invalid identity")
            identity = {
                "device": int(info.st_dev),
                "inode": int(info.st_ino),
                "size": int(info.st_size),
            }
            if (
                expected_identity is not None
                and identity != dict(expected_identity)
            ):
                raise ValueError(
                    "class sidecar operational identity changed"
                )
            verify_named_object(
                parent_fd,
                class_path.name,
                descriptor,
                description="class sidecar",
            )
            verify_anchored_directory(
                class_path.parent,
                parent_fd,
                description="class-sidecar parent",
            )
            bytes_read = 0
            if validate_content:
                stream = os.fdopen(
                    os.dup(descriptor),
                    "rb",
                    buffering=0,
                )
                observed_rows = 0
                for row in iter_rows(
                    rows_path,
                    expected_identity=rows_expected_identity,
                ):
                    raw = stream.read(1)
                    expected = (
                        b"\x01" if row.label > 0 else b"\x00"
                    )
                    if raw != expected:
                        raise ValueError(
                            "class sidecar disagrees with prepared rows"
                        )
                    observed_rows += 1
                if observed_rows != row_count or stream.read(1):
                    raise ValueError(
                        "class sidecar row count mismatch"
                    )
                bytes_read = rows_size + row_count
            return _ClassSidecarState(
                identity,
                bytes_read,
                0,
            )
        except OSError as exc:
            raise ValueError("class sidecar is unsafe") from exc
        finally:
            if stream is not None:
                stream.close()
            if descriptor is not None:
                os.close(descriptor)

    try:
        verify_anchored_directory(
            class_path.parent,
            parent_fd,
            description="class-sidecar parent",
        )
        try:
            return bind_published_sidecar(validate_content=True)
        except ValueError as exc:
            if not isinstance(exc.__cause__, FileNotFoundError):
                raise
        temporary_fd = os.open(
            temporary_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | _O_NOFOLLOW
            | _O_CLOEXEC,
            0o600,
            dir_fd=parent_fd,
        )
        count = 0
        for row in iter_rows(
            rows_path,
            expected_identity=rows_expected_identity,
        ):
            write_all(
                temporary_fd,
                b"\x01" if row.label > 0 else b"\x00",
            )
            count += 1
        if count != row_count:
            raise ValueError("class sidecar row count mismatch")
        os.fsync(temporary_fd)
        temporary_info = os.fstat(temporary_fd)
        if (
            not stat.S_ISREG(temporary_info.st_mode)
            or temporary_info.st_size != row_count
        ):
            raise ValueError("class sidecar staging width changed")
        installed = False
        try:
            os.link(
                temporary_name,
                class_path.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileExistsError:
            pass
        else:
            installed = True
        os.fsync(parent_fd)
        verify_anchored_directory(
            class_path.parent,
            parent_fd,
            description="class-sidecar parent",
        )
        temporary_identity = {
            "device": int(temporary_info.st_dev),
            "inode": int(temporary_info.st_ino),
            "size": int(temporary_info.st_size),
        }
        published = bind_published_sidecar(
            validate_content=not installed,
            expected_identity=temporary_identity if installed else None,
        )
        return _ClassSidecarState(
            published.operational_identity,
            rows_size + published.bytes_read,
            row_count,
        )
    finally:
        if temporary_fd is not None:
            os.close(temporary_fd)
        try:
            os.unlink(temporary_name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        else:
            os.fsync(parent_fd)
        os.close(parent_fd)


def _feature_block(payload: dict[str, Any]) -> dict[str, Any]:
    rows_path = Path(payload["rows_path"])
    postings_path = Path(payload["postings_path"])
    posting_index_path = Path(payload["posting_index_path"])
    weights_path = Path(payload["weights_path"])
    class_path = Path(payload["class_path"])
    row_count = int(payload["row_count"])
    feature_start = int(payload["feature_start"])
    feature_end = int(payload["feature_end"])
    shard_buffer_bytes = int(payload.get("shard_buffer_bytes", 0))
    if not 0 <= feature_start < feature_end <= 2**32 - 1:
        raise ValueError("invalid feature block")
    expected_shard_buffer_bytes = row_count * (F32.size + 1)
    if shard_buffer_bytes not in (0, expected_shard_buffer_bytes):
        raise ValueError("invalid shard-local feature buffer size")
    with ExitStack() as stack:
        rows_binding = stack.enter_context(
            _bound_regular(
                rows_path,
                description="prepared row shard",
                expected_identity=_prepared_identity(payload, "rows"),
            )
        )
        postings_binding = stack.enter_context(
            _bound_regular(
                postings_path,
                description="prepared posting shard",
                expected_identity=_prepared_identity(payload, "postings"),
            )
        )
        posting_index_binding = stack.enter_context(
            _bound_regular(
                posting_index_path,
                description="prepared posting index",
                expected_identity=_prepared_identity(
                    payload,
                    "posting_index",
                ),
            )
        )
        weight_binding = stack.enter_context(
            _bound_regular(
                weights_path,
                description="current weight shard",
                expected_size=row_count * F32.size,
                expected_identity=_optional_payload_identity(
                    payload,
                    "weights_operational_identity",
                    description="current weight shard",
                ),
            )
        )
        expected_class_identity = _optional_payload_identity(
            payload,
            "class_operational_identity",
            description="class sidecar",
        )
        if expected_class_identity is None:
            class_state = _read_label_map(
                rows_path,
                class_path,
                row_count,
                rows_expected_identity=rows_binding.inode_pair,
                rows_size=rows_binding.info.st_size,
                parent_operational_identity=payload.get(
                    "class_parent_operational_identity"
                ),
            )
        else:
            class_state = _ClassSidecarState(
                expected_class_identity,
                0,
                0,
            )
        class_binding = stack.enter_context(
            _bound_regular(
                class_path,
                description="class sidecar",
                expected_size=row_count,
                expected_identity=class_state.operational_identity,
            )
        )
        digest = hashlib.sha256()
        weight_buffer: bytearray | None = None
        class_buffer: bytearray | None = None
        if shard_buffer_bytes:
            weight_buffer = _read_exact_regular_buffer(
                weight_binding,
                row_count * F32.size,
            )
            class_buffer = _read_exact_regular_buffer(
                class_binding,
                row_count,
            )
        posting_reads = 0
        posting_read_stats: dict[str, int] = {}
        reduction_batch_count = 0
        chunk_values = _buffer_chunk_values(payload)
        small_reduction_limit = 1 << (chunk_values.bit_length() - 1)
        with _bound_output(
            payload["output_path"],
            payload["scratch_root"],
            description="feature-block worker output",
            scratch_root_identity=payload.get(
                "scratch_root_operational_identity"
            ),
            output_parent_identity=payload.get(
                "output_parent_operational_identity"
            ),
        ) as (output_path, output):
            block_postings = iter(
                iter_feature_posting_block(
                    postings_path,
                    posting_index_path,
                    feature_start,
                    feature_end,
                    read_stats=posting_read_stats,
                    postings_expected_identity=(
                        postings_binding.inode_pair
                    ),
                    posting_index_expected_identity=(
                        posting_index_binding.inode_pair
                    ),
                )
            )
            next_posting = next(block_postings, None)
            pending_rows: list[list[float]] = []
            pending_max_leaf = 1

            def flush_pending() -> None:
                nonlocal pending_max_leaf, reduction_batch_count
                if not pending_rows:
                    return
                for contribution in batched_fixed_tree_reduce(
                    pending_rows,
                    max_values=chunk_values,
                ):
                    _write_f32(output, contribution, digest)
                reduction_batch_count += 1
                pending_rows.clear()
                pending_max_leaf = 1

            for feature_id in range(feature_start, feature_end):
                contribution_chunk: list[float] = []
                large_reduction: StreamingF32Tree | None = None
                while (
                    next_posting is not None
                    and next_posting[0] == feature_id
                ):
                    _, row_index = next_posting
                    if weight_buffer is not None and class_buffer is not None:
                        if not 0 <= row_index < row_count:
                            raise ValueError(
                                "posting row index is out of range"
                            )
                        weight = F32.unpack_from(
                            weight_buffer, row_index * F32.size
                        )[0]
                        if not math.isfinite(weight) or weight < 0.0:
                            raise ValueError("invalid buffered current weight")
                        class_value = class_buffer[row_index]
                        if class_value not in (0, 1):
                            raise ValueError(
                                "invalid buffered class sidecar value"
                            )
                        raw_class = (
                            b"\x01" if class_value == 1 else b"\x00"
                        )
                    else:
                        weight = _read_weight_at(
                            weight_binding.fd,
                            row_index,
                            row_count,
                        )
                        raw_class = os.pread(
                            class_binding.fd,
                            1,
                            row_index,
                        )
                    if raw_class not in (b"\x00", b"\x01"):
                        raise ValueError("invalid class sidecar value")
                    term = weight if raw_class == b"\x01" else -weight
                    if (
                        large_reduction is None
                        and len(contribution_chunk)
                        == small_reduction_limit
                    ):
                        flush_pending()
                        large_reduction = StreamingF32Tree()
                        large_reduction.extend_chunk(contribution_chunk)
                        contribution_chunk.clear()
                    contribution_chunk.append(term)
                    if (
                        large_reduction is not None
                        and len(contribution_chunk) == chunk_values
                    ):
                        large_reduction.extend_chunk(contribution_chunk)
                        contribution_chunk.clear()
                    posting_reads += 1
                    next_posting = next(block_postings, None)
                if large_reduction is not None:
                    if contribution_chunk:
                        large_reduction.extend_chunk(contribution_chunk)
                    flush_pending()
                    _write_f32(output, large_reduction.finish(), digest)
                    reduction_batch_count += 1
                    continue

                leaf_count = 1 << max(
                    0, len(contribution_chunk) - 1
                ).bit_length()
                proposed_leaf = max(pending_max_leaf, leaf_count)
                if (
                    pending_rows
                    and (len(pending_rows) + 1) * proposed_leaf
                    > chunk_values
                ):
                    flush_pending()
                    proposed_leaf = leaf_count
                pending_rows.append(contribution_chunk)
                pending_max_leaf = proposed_leaf
            flush_pending()
            if next_posting is not None:
                raise ValueError("posting block exceeded its feature range")
        size = output.bytes_written
        expected_size = (feature_end - feature_start) * F32.size
        if size != expected_size:
            raise ValueError("feature block contribution width mismatch")
        if output.operational_identity is None:
            raise ValueError("feature block output identity is unavailable")
        return {
            "path": str(output_path),
            "size_bytes": size,
            "sha256": digest.hexdigest(),
            "operational_identity": output.operational_identity,
            "class_operational_identity": (
                class_binding.operational_identity
            ),
            "feature_start": feature_start,
            "feature_end": feature_end,
            "posting_reads": posting_reads,
            "reduction_batch_count": reduction_batch_count,
            "bytes_read": (
                expected_shard_buffer_bytes
                if shard_buffer_bytes
                else posting_reads * (F32.size + 1)
            )
            + int(posting_read_stats["total_bytes_read"])
            + class_state.bytes_read,
            "posting_index_bytes_read": int(
                posting_read_stats["index_bytes_read"]
            ),
            "posting_body_bytes_read": int(
                posting_read_stats["posting_bytes_read"]
            ),
            "bytes_written": size + class_state.bytes_written,
            "class_sidecar_bytes_read": class_state.bytes_read,
            "class_sidecar_bytes_written": class_state.bytes_written,
            "shard_buffer_bytes": shard_buffer_bytes,
        }


def _stage_update(payload: dict[str, Any]) -> dict[str, Any]:
    rows_path = Path(payload["rows_path"])
    postings_path = Path(payload["postings_path"])
    posting_index_path = Path(payload["posting_index_path"])
    weights_path = Path(payload["weights_path"])
    row_count = int(payload["row_count"])
    selected = int(payload["selected_feature_id"])
    polarity = bool(payload["polarity"])
    amount = from_f32_hex_le(payload["amount_f32_le"])
    with ExitStack() as stack:
        rows_binding = stack.enter_context(
            _bound_regular(
                rows_path,
                description="prepared row shard",
                expected_identity=_prepared_identity(payload, "rows"),
            )
        )
        postings_binding = stack.enter_context(
            _bound_regular(
                postings_path,
                description="prepared posting shard",
                expected_identity=_prepared_identity(payload, "postings"),
            )
        )
        posting_index_binding = stack.enter_context(
            _bound_regular(
                posting_index_path,
                description="prepared posting index",
                expected_identity=_prepared_identity(
                    payload,
                    "posting_index",
                ),
            )
        )
        weights_binding = stack.enter_context(
            _bound_regular(
                weights_path,
                description="current weight shard",
                expected_size=row_count * F32.size,
                expected_identity=_optional_payload_identity(
                    payload,
                    "weights_operational_identity",
                    description="current weight shard",
                ),
            )
        )
        posting_read_stats: dict[str, int] = {}
        postings = iter(
            iter_feature_postings(
                postings_path,
                posting_index_path,
                selected,
                postings_expected_identity=postings_binding.inode_pair,
                posting_index_expected_identity=(
                    posting_index_binding.inode_pair
                ),
                read_stats=posting_read_stats,
            )
        )
        next_posting = next(postings, None)
        reduction = StreamingF32Tree()
        digest = hashlib.sha256()
        count = 0
        selected_count = 0
        weight_chunk: list[float] = []
        positive_chunk: list[bool] = []
        membership_chunk: list[bool] = []
        chunk_values = _buffer_chunk_values(payload)

        def flush_chunk(output: Any) -> None:
            if not weight_chunk:
                return
            staged_values = stage_updated_weight_chunk(
                weight_chunk,
                positive_chunk,
                membership_chunk,
                polarity,
                amount,
            )
            for staged in staged_values:
                _write_f32(output, staged, digest)
            reduction.extend_chunk(staged_values)
            weight_chunk.clear()
            positive_chunk.clear()
            membership_chunk.clear()

        with (
            weights_binding.stream() as weights,
            _bound_output(
                payload["output_path"],
                payload["scratch_root"],
                description="staged-weight worker output",
                scratch_root_identity=payload.get(
                    "scratch_root_operational_identity"
                ),
                output_parent_identity=payload.get(
                    "output_parent_operational_identity"
                ),
            ) as output_binding,
        ):
            output_path, output = output_binding
            for row_index, row in enumerate(
                iter_rows(
                    rows_path,
                    expected_identity=rows_binding.inode_pair,
                )
            ):
                weight = _read_f32(weights, "current weight")
                membership = next_posting == row_index
                if membership:
                    selected_count += 1
                    next_posting = next(postings, None)
                weight_chunk.append(weight)
                positive_chunk.append(row.label > 0)
                membership_chunk.append(membership)
                if len(weight_chunk) == chunk_values:
                    flush_chunk(output)
                count += 1
            flush_chunk(output)
            if next_posting is not None:
                raise ValueError(
                    "selected feature posting exceeds row shard"
                )
            if weights.read(1):
                raise ValueError(
                    "trailing bytes in current weight shard"
                )
        if count != row_count:
            raise ValueError(
                "row count mismatch while staging updated weights"
            )
        if output.operational_identity is None:
            raise ValueError("staged output identity is unavailable")
        return {
            "path": str(output_path),
            "size_bytes": output.bytes_written,
            "sha256": digest.hexdigest(),
            "operational_identity": output.operational_identity,
            "local_normalization_f32_le": f32_hex_le(
                reduction.finish()
            ),
            "row_count": count,
            "selected_posting_count": selected_count,
            "bytes_read": (
                weights_binding.info.st_size
                + rows_binding.info.st_size
                + int(posting_read_stats["total_bytes_read"])
            ),
            "posting_index_bytes_read": int(
                posting_read_stats["index_bytes_read"]
            ),
            "posting_body_bytes_read": int(
                posting_read_stats["posting_bytes_read"]
            ),
            "bytes_written": output.bytes_written,
        }


def _normalize(payload: dict[str, Any]) -> dict[str, Any]:
    staged_path = Path(payload["staged_path"])
    row_count = int(payload["row_count"])
    normalization = from_f32_hex_le(payload["normalization_factor_f32_le"])
    with _bound_regular(
        staged_path,
        description="staged weight shard",
        expected_size=row_count * F32.size,
        expected_identity=_optional_payload_identity(
            payload,
            "staged_operational_identity",
            description="staged weight shard",
        ),
    ) as staged_binding:
        digest = hashlib.sha256()
        zero_count = 0
        subnormal_count = 0
        minimum = math.inf
        maximum = 0.0
        count = 0
        published_sum = StreamingF32Tree()
        chunk_values = _buffer_chunk_values(payload)

        def publish_chunk(output: Any, values: list[float]) -> None:
            nonlocal count, zero_count, subnormal_count, minimum, maximum
            normalized_values = normalize_updated_weight_chunk(
                values, normalization
            )
            for normalized in normalized_values:
                _write_f32(output, normalized, digest)
                if normalized == 0.0:
                    zero_count += 1
                elif abs(normalized) < 2.0**-126:
                    subnormal_count += 1
                minimum = min(minimum, normalized)
                maximum = max(maximum, normalized)
                count += 1
            published_sum.extend_chunk(normalized_values)

        with (
            staged_binding.stream() as staged,
            _bound_output(
                payload["output_path"],
                payload["scratch_root"],
                description="normalized-weight worker output",
                scratch_root_identity=payload.get(
                    "scratch_root_operational_identity"
                ),
                output_parent_identity=payload.get(
                    "output_parent_operational_identity"
                ),
            ) as output_binding,
        ):
            output_path, output = output_binding
            staged_chunk: list[float] = []
            while count < row_count:
                value = _read_f32(staged, "staged weight")
                staged_chunk.append(value)
                # ``count`` advances only when a chunk is published, so
                # include the buffered width in the bounded read condition.
                if len(staged_chunk) == chunk_values:
                    publish_chunk(output, staged_chunk)
                    staged_chunk.clear()
                if count + len(staged_chunk) == row_count:
                    publish_chunk(output, staged_chunk)
                    staged_chunk.clear()
            if staged.read(1):
                raise ValueError(
                    "trailing bytes in staged weight shard"
                )
        if output.operational_identity is None:
            raise ValueError("normalized output identity is unavailable")
        return {
            "path": str(output_path),
            "rows": count,
            "size_bytes": output.bytes_written,
            "sha256": digest.hexdigest(),
            "operational_identity": output.operational_identity,
            "zero_count": zero_count,
            "subnormal_count": subnormal_count,
            "minimum": minimum,
            "maximum": maximum,
            "published_sum_f32_le": f32_hex_le(
                published_sum.finish()
            ),
            "dtype": "float32",
            "byte_order": "little",
            "bytes_read": staged_binding.info.st_size,
            "bytes_written": output.bytes_written,
        }


def handle_task(operation: str, payload: dict[str, Any]) -> dict[str, Any]:
    if operation == "base":
        return _base(payload)
    if operation == "feature_block":
        return _feature_block(payload)
    if operation == "stage_update":
        return _stage_update(payload)
    if operation == "normalize":
        return _normalize(payload)
    raise ValueError(f"unknown worker operation: {operation}")
