"""Deterministic little-endian preparation storage.

All public shard formats are self-identifying, versioned, and use explicit
little-endian scalar widths.  Variable-width text is strict UTF-8 and every
integer mass is checked before it reaches a durable artifact.
"""

from __future__ import annotations

import hashlib
import heapq
import os
import shutil
import stat
import struct
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator, NamedTuple, Sequence

from .fsutil import open_directory, rename_noreplace
from .records import (
    UINT32_MAX,
    checked_int32,
    checked_uint32,
    checked_uint64,
    checked_uint128,
    uint128_from_le,
    uint128_to_le,
)
from .numerics import rational_to_f32

SCHEMA_VERSION = 1
BYTE_ORDER = "little"

CATALOGUE_MAGIC = b"BDXCAT01"
GROUP_MAGIC = b"BDXGRP01"
ROW_MAGIC = b"BDXROW01"
POSTING_MAGIC = b"BDXPST01"
POSTING_INDEX_MAGIC = b"BDXPIX01"

_CATALOGUE_HEADER = struct.Struct("<8sIIQ")
_GROUP_HEADER_SIZE = 8 + 4 + 8 + 8 + 16
_GROUP_FIXED = struct.Struct("<iQQ")
_ROW_HEADER_SIZE = 8 + 4 + 4 + 4 + 8 + 8 + 16
_ROW_FIXED = struct.Struct("<iQQ")
_POSTING_HEADER = struct.Struct("<8sIIQ")
_POSTING = struct.Struct("<II")
_POSTING_INDEX_HEADER = struct.Struct("<8sIIQ")
_POSTING_INDEX = struct.Struct("<IQQ")


class StorageError(ValueError):
    """A storage artifact is malformed or violates a declared width."""


_ObjectIdentity = tuple[int, int]


def _object_identity(info: os.stat_result) -> _ObjectIdentity:
    return info.st_dev, info.st_ino


def _lexical_absolute(path: os.PathLike[str] | str) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _open_artifact_parent(path: Path) -> int:
    try:
        return open_directory(path)
    except Exception as exc:
        raise StorageError(
            f"cannot safely open artifact directory {path}: {exc}"
        ) from exc


def _revalidate_artifact_parent(path: Path, opened_fd: int) -> None:
    check_fd = _open_artifact_parent(path)
    try:
        if _object_identity(os.fstat(check_fd)) != _object_identity(
            os.fstat(opened_fd)
        ):
            raise StorageError(
                f"artifact directory changed while it was open: {path}"
            )
    finally:
        os.close(check_fd)


def _open_regular_at(
    parent_fd: int,
    name: str,
    *,
    display: Path,
    expected_identity: _ObjectIdentity | None = None,
) -> int:
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise StorageError(f"cannot inspect storage artifact {display}: {exc}") from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise StorageError(
            "storage artifact is not a nonsymlinked regular file: "
            f"{display}"
        )
    if (
        expected_identity is not None
        and _object_identity(before) != expected_identity
    ):
        raise StorageError(f"storage artifact identity changed: {display}")
    try:
        fd = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise StorageError(
            f"cannot safely open storage artifact {display}: {exc}"
        ) from exc
    try:
        opened = os.fstat(fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(opened.st_mode)
            or _object_identity(before) != _object_identity(opened)
            or _object_identity(opened) != _object_identity(after)
        ):
            raise StorageError(
                f"storage artifact changed while it was opened: {display}"
            )
    except BaseException:
        os.close(fd)
        raise
    return fd


def _verify_named_regular(
    parent_fd: int,
    name: str,
    opened_fd: int,
    *,
    display: Path,
) -> None:
    try:
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise StorageError(
            f"cannot revalidate storage artifact {display}: {exc}"
        ) from exc
    opened = os.fstat(opened_fd)
    if (
        stat.S_ISLNK(named.st_mode)
        or not stat.S_ISREG(named.st_mode)
        or _object_identity(named) != _object_identity(opened)
    ):
        raise StorageError(f"storage artifact changed while it was open: {display}")


@contextmanager
def _pinned_regular_stream(
    path: os.PathLike[str] | str,
    *,
    expected_identity: _ObjectIdentity | None = None,
) -> Iterator[BinaryIO]:
    artifact = _lexical_absolute(path)
    parent_fd = _open_artifact_parent(artifact.parent)
    artifact_fd: int | None = None
    stream: BinaryIO | None = None
    try:
        artifact_fd = _open_regular_at(
            parent_fd,
            artifact.name,
            display=artifact,
            expected_identity=expected_identity,
        )
        _revalidate_artifact_parent(artifact.parent, parent_fd)
        stream = os.fdopen(os.dup(artifact_fd), "rb", buffering=0)
        try:
            yield stream
        finally:
            stream.close()
            stream = None
            _verify_named_regular(
                parent_fd,
                artifact.name,
                artifact_fd,
                display=artifact,
            )
            _revalidate_artifact_parent(artifact.parent, parent_fd)
    finally:
        if stream is not None:
            stream.close()
        if artifact_fd is not None:
            os.close(artifact_fd)
        os.close(parent_fd)


@contextmanager
def _pinned_sibling_streams(
    first_path: os.PathLike[str] | str,
    second_path: os.PathLike[str] | str,
    *,
    first_expected_identity: _ObjectIdentity | None = None,
    second_expected_identity: _ObjectIdentity | None = None,
) -> Iterator[tuple[BinaryIO, BinaryIO]]:
    first = _lexical_absolute(first_path)
    second = _lexical_absolute(second_path)
    if first.parent != second.parent or first.name == second.name:
        raise StorageError(
            "posting and posting-index artifacts must be distinct siblings"
        )
    parent_fd = _open_artifact_parent(first.parent)
    first_fd: int | None = None
    second_fd: int | None = None
    first_stream: BinaryIO | None = None
    second_stream: BinaryIO | None = None
    try:
        first_fd = _open_regular_at(
            parent_fd,
            first.name,
            display=first,
            expected_identity=first_expected_identity,
        )
        second_fd = _open_regular_at(
            parent_fd,
            second.name,
            display=second,
            expected_identity=second_expected_identity,
        )
        _revalidate_artifact_parent(first.parent, parent_fd)
        first_stream = os.fdopen(os.dup(first_fd), "rb", buffering=0)
        second_stream = os.fdopen(os.dup(second_fd), "rb", buffering=0)
        try:
            yield first_stream, second_stream
        finally:
            first_stream.close()
            first_stream = None
            second_stream.close()
            second_stream = None
            _verify_named_regular(parent_fd, first.name, first_fd, display=first)
            _verify_named_regular(parent_fd, second.name, second_fd, display=second)
            _revalidate_artifact_parent(first.parent, parent_fd)
    finally:
        if first_stream is not None:
            first_stream.close()
        if second_stream is not None:
            second_stream.close()
        if first_fd is not None:
            os.close(first_fd)
        if second_fd is not None:
            os.close(second_fd)
        os.close(parent_fd)


@dataclass(frozen=True, slots=True)
class CatalogueEntry:
    feature_id: int
    feature: str
    weighted_count: int
    first_occurrence: int


@dataclass(frozen=True, slots=True)
class CatalogueInfo:
    path: str
    feature_count: int
    byte_size: int
    sha256: str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "path": self.path,
            "feature_count": self.feature_count,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class GroupRecord:
    label: int
    multiplicity: int
    combined_initial_mass: int
    first_ordinal: int
    feature_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        checked_int32(self.label, "group label")
        if self.label == 0:
            raise StorageError("zero group labels are forbidden")
        checked_uint64(self.multiplicity, "group multiplicity")
        if self.multiplicity == 0:
            raise StorageError("zero group multiplicity is forbidden")
        checked_uint128(self.combined_initial_mass, "combined initial mass")
        expected = self.multiplicity * abs(self.label)
        checked_uint128(expected, "combined initial mass")
        if self.combined_initial_mass != expected:
            raise StorageError("combined initial mass does not match multiplicity")
        checked_uint64(self.first_ordinal, "first source ordinal")
        seen: set[int] = set()
        for feature_id in self.feature_ids:
            checked_uint32(feature_id, "feature ID")
            if feature_id in seen:
                raise StorageError("duplicate feature ID in grouped row")
            seen.add(feature_id)


@dataclass(frozen=True, slots=True)
class GroupFileInfo:
    path: str
    group_count: int
    expanded_row_count: int
    total_initial_mass: int
    byte_size: int
    sha256: str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "path": self.path,
            "group_count": self.group_count,
            "expanded_row_count": self.expanded_row_count,
            "total_initial_mass": str(self.total_initial_mass),
            "byte_size": self.byte_size,
            "sha256": self.sha256,
        }


class StoredRow(NamedTuple):
    label: int
    multiplicity: int
    combined_initial_mass: int
    first_ordinal: int
    feature_ids: tuple[int, ...]


class StoredWeightedRow(NamedTuple):
    label: int
    multiplicity: int
    combined_initial_mass: int
    first_ordinal: int
    initial_weight_bits: int
    feature_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ShardInfo:
    shard_id: int
    row_count: int
    expanded_row_count: int
    posting_count: int
    rows_path: str
    postings_path: str
    posting_index_path: str
    rows_sha256: str
    postings_sha256: str
    posting_index_sha256: str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "shard_id": self.shard_id,
            "row_count": self.row_count,
            "expanded_row_count": self.expanded_row_count,
            "posting_count": self.posting_count,
            "rows_path": self.rows_path,
            "postings_path": self.postings_path,
            "posting_index_path": self.posting_index_path,
            "rows_sha256": self.rows_sha256,
            "postings_sha256": self.postings_sha256,
            "posting_index_sha256": self.posting_index_sha256,
        }


@dataclass(frozen=True, slots=True)
class ShardBuildResult:
    shards: tuple[ShardInfo, ...]
    group_count: int
    expanded_row_count: int
    total_initial_mass: int
    posting_count: int
    schema_version: int = SCHEMA_VERSION
    byte_order: str = BYTE_ORDER

    def to_dict(self) -> dict[str, object]:
        return {
            "shards": [shard.to_dict() for shard in self.shards],
            "group_count": self.group_count,
            "expanded_row_count": self.expanded_row_count,
            "total_initial_mass": str(self.total_initial_mass),
            "posting_count": self.posting_count,
            "schema_version": self.schema_version,
            "byte_order": self.byte_order,
        }


def _file_identity(
    path: Path,
    *,
    expected_identity: _ObjectIdentity | None = None,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with _pinned_regular_stream(
        path,
        expected_identity=expected_identity,
    ) as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return size, digest.hexdigest()


def _publish_readonly(
    temp_path: Path,
    final_path: Path,
    *,
    expected_identity: _ObjectIdentity | None = None,
) -> _ObjectIdentity:
    temporary = _lexical_absolute(temp_path)
    final = _lexical_absolute(final_path)
    if temporary.parent != final.parent or temporary.name == final.name:
        raise StorageError("storage publication requires distinct same-parent paths")
    parent_fd = _open_artifact_parent(temporary.parent)
    temporary_fd: int | None = None
    try:
        temporary_fd = _open_regular_at(
            parent_fd,
            temporary.name,
            display=temporary,
            expected_identity=expected_identity,
        )
        os.fchmod(
            temporary_fd,
            stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH,
        )
        os.fsync(temporary_fd)
        _verify_named_regular(
            parent_fd,
            temporary.name,
            temporary_fd,
            display=temporary,
        )
        _revalidate_artifact_parent(temporary.parent, parent_fd)
        # This helper uses an exclusive same-parent rename and therefore never
        # replaces a target that appears after validation.
        rename_noreplace(temporary, final)
        _verify_named_regular(
            parent_fd,
            final.name,
            temporary_fd,
            display=final,
        )
        _revalidate_artifact_parent(final.parent, parent_fd)
        return _object_identity(os.fstat(temporary_fd))
    finally:
        if temporary_fd is not None:
            os.close(temporary_fd)
        os.close(parent_fd)


def _read_exact(stream, length: int, what: str) -> bytes:
    value = stream.read(length)
    if len(value) != length:
        raise StorageError(f"truncated {what}")
    return value


def rational_to_binary32_bits(numerator: int, denominator: int) -> int:
    """Return canonical integer-only RNE conversion as raw binary32 bits."""

    checked_uint128(numerator, "weight numerator")
    checked_uint128(denominator, "weight denominator")
    if denominator == 0:
        raise StorageError("zero total initial mass")
    if numerator > denominator:
        raise StorageError("initial weight ratio exceeds one")
    # numerics.rational_to_f32 is the single canonical integer-arithmetic
    # implementation.  Packing its already-rounded binary32 value does not
    # introduce an additional numerical conversion.
    rounded = rational_to_f32(numerator, denominator)
    bits = struct.unpack("<I", struct.pack("<f", rounded))[0]
    # Every possible result for a ratio in [0, 1] is finite.
    if bits & 0x7F800000 == 0x7F800000:
        raise StorageError("nonfinite initial weight")
    return bits


def rational_to_float32(numerator: int, denominator: int) -> float:
    # Validate the preparation-specific ratio invariant, then return the
    # canonical conversion directly.
    rational_to_binary32_bits(numerator, denominator)
    return rational_to_f32(numerator, denominator)


def write_catalogue(
    entries: Iterable[tuple[str, int, int] | CatalogueEntry],
    path: os.PathLike[str] | str,
    *,
    feature_count: int,
) -> CatalogueInfo:
    """Write an ID-ordered random-access feature catalogue."""

    checked_uint32(feature_count, "feature count")
    if feature_count == 0:
        raise StorageError("retained feature catalogue is empty")
    final_path = Path(path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = final_path.with_name(f".{final_path.name}.tmp-{os.getpid()}")
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    fd = os.open(temp_path, flags, 0o600)
    stream = os.fdopen(fd, "w+b", buffering=0)
    table_start = _CATALOGUE_HEADER.size
    entries_start = table_start + (feature_count + 1) * 8
    try:
        stream.write(
            _CATALOGUE_HEADER.pack(
                CATALOGUE_MAGIC, SCHEMA_VERSION, feature_count, entries_start
            )
        )
        stream.truncate(entries_start)
        stream.seek(entries_start)
        seen = 0
        for supplied in entries:
            if isinstance(supplied, CatalogueEntry):
                entry = supplied
                if entry.feature_id != seen:
                    raise StorageError("catalogue IDs are not contiguous and ordered")
                feature = entry.feature
                weighted_count = entry.weighted_count
                first_occurrence = entry.first_occurrence
            else:
                feature, weighted_count, first_occurrence = supplied
            if seen >= feature_count:
                raise StorageError("catalogue has more entries than declared")
            checked_uint128(weighted_count, "feature weighted count")
            checked_uint64(first_occurrence, "feature first occurrence")
            feature_bytes = feature.encode("utf-8", errors="strict")
            if not feature_bytes:
                raise StorageError("empty catalogue feature")
            checked_uint64(len(feature_bytes), "feature byte length")
            record_offset = stream.tell()
            end_position = record_offset
            stream.seek(table_start + seen * 8)
            stream.write(struct.pack("<Q", record_offset))
            stream.seek(end_position)
            stream.write(uint128_to_le(weighted_count, "feature weighted count"))
            stream.write(struct.pack("<QQ", first_occurrence, len(feature_bytes)))
            stream.write(feature_bytes)
            seen += 1
        if seen != feature_count:
            raise StorageError("catalogue has fewer entries than declared")
        end_offset = stream.tell()
        stream.seek(table_start + feature_count * 8)
        stream.write(struct.pack("<Q", end_offset))
        stream.flush()
        os.fsync(stream.fileno())
        temp_identity = _object_identity(os.fstat(stream.fileno()))
    except BaseException:
        stream.close()
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise
    else:
        stream.close()
    published_identity = _publish_readonly(
        temp_path,
        final_path,
        expected_identity=temp_identity,
    )
    size, digest = _file_identity(
        final_path,
        expected_identity=published_identity,
    )
    # A full read verifies the offset table and UTF-8 before returning.
    with _pinned_regular_stream(
        final_path,
        expected_identity=published_identity,
    ) as stream:
        verified = sum(1 for _ in _iter_catalogue_entries(stream))
    if verified != feature_count:
        raise StorageError("catalogue verification count mismatch")
    return CatalogueInfo(str(final_path), feature_count, size, digest)


def _catalogue_header(stream) -> tuple[int, int]:
    raw = _read_exact(stream, _CATALOGUE_HEADER.size, "catalogue header")
    magic, schema, count, entries_start = _CATALOGUE_HEADER.unpack(raw)
    if magic != CATALOGUE_MAGIC or schema != SCHEMA_VERSION:
        raise StorageError("unsupported catalogue schema")
    expected_start = _CATALOGUE_HEADER.size + (count + 1) * 8
    if entries_start != expected_start:
        raise StorageError("corrupt catalogue offset table")
    stream.seek(_CATALOGUE_HEADER.size + count * 8)
    final_offset = struct.unpack(
        "<Q", _read_exact(stream, 8, "catalogue final offset")
    )[0]
    if final_offset != os.fstat(stream.fileno()).st_size:
        raise StorageError("catalogue final offset or file size is corrupt")
    return count, entries_start


def _read_catalogue_entry(
    stream, count: int, entries_start: int, feature_id: int
) -> CatalogueEntry:
    if feature_id >= count:
        raise KeyError(feature_id)
    table_position = _CATALOGUE_HEADER.size + feature_id * 8
    stream.seek(table_position)
    start, end = struct.unpack("<QQ", _read_exact(
        stream, 16, "catalogue offsets"
    ))
    if not entries_start <= start <= end:
        raise StorageError("invalid catalogue entry offsets")
    stream.seek(start)
    weighted_count = uint128_from_le(
        _read_exact(stream, 16, "feature weighted count")
    )
    first_occurrence, byte_length = struct.unpack(
        "<QQ", _read_exact(stream, 16, "catalogue entry header")
    )
    if stream.tell() + byte_length != end:
        raise StorageError("catalogue entry length disagrees with offsets")
    try:
        feature = _read_exact(
            stream, byte_length, "catalogue feature"
        ).decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise StorageError("catalogue feature is not strict UTF-8") from exc
    return CatalogueEntry(
        feature_id, feature, weighted_count, first_occurrence
    )


def _iter_catalogue_entries(stream: BinaryIO) -> Iterator[CatalogueEntry]:
    count, entries_start = _catalogue_header(stream)
    for feature_id in range(count):
        yield _read_catalogue_entry(
            stream,
            count,
            entries_start,
            feature_id,
        )


def read_catalogue_feature(
    path: os.PathLike[str] | str,
    feature_id: int,
    *,
    expected_identity: _ObjectIdentity | None = None,
) -> CatalogueEntry:
    checked_uint32(feature_id, "feature ID")
    with _pinned_regular_stream(
        path,
        expected_identity=expected_identity,
    ) as stream:
        count, entries_start = _catalogue_header(stream)
        return _read_catalogue_entry(
            stream, count, entries_start, feature_id
        )


def iter_catalogue(path: os.PathLike[str] | str) -> Iterator[CatalogueEntry]:
    with _pinned_regular_stream(path) as stream:
        yield from _iter_catalogue_entries(stream)


def read_catalogue_id_to_feature(
    path: os.PathLike[str] | str, feature_ids: Iterable[int]
) -> dict[int, str]:
    """Read only requested IDs; callers need not materialize the catalogue."""

    result: dict[int, str] = {}
    with _pinned_regular_stream(path) as stream:
        count, entries_start = _catalogue_header(stream)
        for feature_id in feature_ids:
            checked_uint32(feature_id, "feature ID")
            if feature_id not in result:
                result[feature_id] = _read_catalogue_entry(
                    stream,
                    count,
                    entries_start,
                    feature_id,
                ).feature
    return result


def _write_group_header(
    stream,
    group_count: int,
    expanded_row_count: int,
    total_initial_mass: int,
) -> None:
    stream.write(GROUP_MAGIC)
    stream.write(struct.pack(
        "<IQQ", SCHEMA_VERSION, checked_uint64(group_count, "group count"),
        checked_uint64(expanded_row_count, "expanded row count")
    ))
    stream.write(uint128_to_le(total_initial_mass, "total initial mass"))


def write_group_file(
    groups: Iterable[GroupRecord],
    path: os.PathLike[str] | str,
) -> GroupFileInfo:
    final_path = Path(path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = final_path.with_name(f".{final_path.name}.tmp-{os.getpid()}")
    stream = os.fdopen(
        os.open(temp_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600),
        "w+b",
        buffering=0,
    )
    group_count = 0
    expanded = 0
    total_mass = 0
    try:
        _write_group_header(stream, 0, 0, 0)
        for group in groups:
            if not isinstance(group, GroupRecord):
                group = GroupRecord(*group)
            checked_uint64(group_count, "group count")
            expanded = checked_uint64(
                expanded + group.multiplicity, "expanded row count"
            )
            total_mass = checked_uint128(
                total_mass + group.combined_initial_mass, "total initial mass"
            )
            stream.write(_GROUP_FIXED.pack(
                group.label, group.multiplicity, group.first_ordinal
            ))
            stream.write(uint128_to_le(
                group.combined_initial_mass, "combined initial mass"
            ))
            stream.write(struct.pack("<I", checked_uint32(
                len(group.feature_ids), "feature vector length"
            )))
            for feature_id in group.feature_ids:
                stream.write(struct.pack("<I", feature_id))
            group_count += 1
        if group_count == 0:
            raise StorageError("zero grouped rows are forbidden")
        if total_mass == 0:
            raise StorageError("zero total initial mass is forbidden")
        stream.seek(0)
        _write_group_header(stream, group_count, expanded, total_mass)
        stream.flush()
        os.fsync(stream.fileno())
        temp_identity = _object_identity(os.fstat(stream.fileno()))
    except BaseException:
        stream.close()
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise
    else:
        stream.close()
    published_identity = _publish_readonly(
        temp_path,
        final_path,
        expected_identity=temp_identity,
    )
    size, digest = _file_identity(
        final_path,
        expected_identity=published_identity,
    )
    with _pinned_regular_stream(
        final_path,
        expected_identity=published_identity,
    ) as stream:
        header = _read_group_header(stream)
        verified = sum(1 for _ in _iter_group_records(stream, header))
    if verified != header.group_count:
        raise StorageError("group file verification count mismatch")
    return GroupFileInfo(
        str(final_path),
        group_count,
        expanded,
        total_mass,
        size,
        digest,
    )


@dataclass(frozen=True, slots=True)
class GroupHeader:
    group_count: int
    expanded_row_count: int
    total_initial_mass: int


def _read_group_header(stream: BinaryIO) -> GroupHeader:
    if _read_exact(stream, 8, "group magic") != GROUP_MAGIC:
        raise StorageError("unsupported group file magic")
    schema, count, expanded = struct.unpack(
        "<IQQ", _read_exact(stream, 20, "group header")
    )
    if schema != SCHEMA_VERSION:
        raise StorageError("unsupported group schema")
    total = uint128_from_le(_read_exact(stream, 16, "total initial mass"))
    if count == 0 or expanded == 0 or total == 0:
        raise StorageError("empty or zero-mass group file")
    return GroupHeader(count, expanded, total)


def read_group_header(path: os.PathLike[str] | str) -> GroupHeader:
    with _pinned_regular_stream(path) as stream:
        return _read_group_header(stream)


def _iter_group_records(
    stream: BinaryIO,
    header: GroupHeader,
) -> Iterator[GroupRecord]:
    count = 0
    expanded = 0
    total = 0
    previous_first = -1
    while count < header.group_count:
        label, multiplicity, first_ordinal = _GROUP_FIXED.unpack(
            _read_exact(stream, _GROUP_FIXED.size, "group record")
        )
        mass = uint128_from_le(
            _read_exact(stream, 16, "combined initial mass")
        )
        feature_count = struct.unpack(
            "<I", _read_exact(stream, 4, "group feature count")
        )[0]
        ids = tuple(
            struct.unpack("<I", _read_exact(stream, 4, "feature ID"))[0]
            for _ in range(feature_count)
        )
        group = GroupRecord(label, multiplicity, mass, first_ordinal, ids)
        if first_ordinal <= previous_first:
            raise StorageError("groups are not ordered by first source ordinal")
        previous_first = first_ordinal
        expanded = checked_uint64(expanded + multiplicity, "expanded rows")
        total = checked_uint128(total + mass, "total initial mass")
        count += 1
        yield group
    if stream.read(1):
        raise StorageError("trailing bytes in group file")
    if expanded != header.expanded_row_count or total != header.total_initial_mass:
        raise StorageError("group header totals do not match records")


def iter_groups(path: os.PathLike[str] | str) -> Iterator[GroupRecord]:
    with _pinned_regular_stream(path) as stream:
        header = _read_group_header(stream)
        yield from _iter_group_records(stream, header)


def _posting_runs(
    unsorted_path: Path,
    scratch_dir: Path,
    memory_bytes: int,
) -> list[Path]:
    capacity = max(1, memory_bytes // _POSTING.size)
    paths: list[Path] = []
    with unsorted_path.open("rb", buffering=0) as source:
        run_index = 0
        while True:
            values: list[tuple[int, int]] = []
            for _ in range(capacity):
                raw = source.read(_POSTING.size)
                if not raw:
                    break
                if len(raw) != _POSTING.size:
                    raise StorageError("truncated unsorted posting")
                values.append(_POSTING.unpack(raw))
            if not values:
                break
            values.sort()
            path = scratch_dir / f"posting-run-{run_index:08d}.bin"
            with path.open("xb", buffering=0) as output:
                for value in values:
                    output.write(_POSTING.pack(*value))
                output.flush()
                os.fsync(output.fileno())
            paths.append(path)
            run_index += 1
    return paths


def _merge_posting_group(inputs: Sequence[Path], output: Path) -> None:
    streams = [path.open("rb", buffering=0) for path in inputs]
    heap: list[tuple[int, int, int]] = []
    try:
        for index, stream in enumerate(streams):
            raw = stream.read(_POSTING.size)
            if raw:
                if len(raw) != _POSTING.size:
                    raise StorageError("truncated posting run")
                feature_id, row_index = _POSTING.unpack(raw)
                heapq.heappush(heap, (feature_id, row_index, index))
        with output.open("xb", buffering=0) as destination:
            while heap:
                feature_id, row_index, source_index = heapq.heappop(heap)
                destination.write(_POSTING.pack(feature_id, row_index))
                raw = streams[source_index].read(_POSTING.size)
                if raw:
                    if len(raw) != _POSTING.size:
                        raise StorageError("truncated posting run")
                    next_feature, next_row = _POSTING.unpack(raw)
                    heapq.heappush(
                        heap, (next_feature, next_row, source_index)
                    )
            destination.flush()
            os.fsync(destination.fileno())
    finally:
        for stream in streams:
            stream.close()


def _reduce_posting_runs(paths: list[Path], scratch_dir: Path) -> list[Path]:
    generation = 0
    while len(paths) > 32:
        next_paths: list[Path] = []
        for group_index, start in enumerate(range(0, len(paths), 32)):
            group = paths[start : start + 32]
            output = scratch_dir / (
                f"posting-merge-{generation:04d}-{group_index:08d}.bin"
            )
            _merge_posting_group(group, output)
            for path in group:
                path.unlink()
            next_paths.append(output)
        paths = next_paths
        generation += 1
    return paths


def _iter_sorted_postings(
    unsorted_path: Path, scratch_dir: Path, memory_bytes: int
) -> Iterator[tuple[int, int]]:
    runs = _reduce_posting_runs(
        _posting_runs(unsorted_path, scratch_dir, memory_bytes), scratch_dir
    )
    streams = [path.open("rb", buffering=0) for path in runs]
    heap: list[tuple[int, int, int]] = []
    try:
        for index, stream in enumerate(streams):
            raw = stream.read(_POSTING.size)
            if raw:
                feature_id, row_index = _POSTING.unpack(raw)
                heapq.heappush(heap, (feature_id, row_index, index))
        while heap:
            feature_id, row_index, source_index = heapq.heappop(heap)
            yield feature_id, row_index
            raw = streams[source_index].read(_POSTING.size)
            if raw:
                if len(raw) != _POSTING.size:
                    raise StorageError("truncated posting run")
                next_feature, next_row = _POSTING.unpack(raw)
                heapq.heappush(heap, (next_feature, next_row, source_index))
    finally:
        for stream in streams:
            stream.close()
        for path in runs:
            try:
                path.unlink()
            except FileNotFoundError:
                pass


class _OpenRowShard:
    def __init__(
        self,
        output_dir: Path,
        scratch_root: Path,
        shard_id: int,
        total_initial_mass: int,
    ) -> None:
        self.output_dir = output_dir
        self.shard_id = checked_uint32(shard_id, "shard ID")
        self.total_initial_mass = total_initial_mass
        self.rows_temp = output_dir / f".rows-{shard_id:08d}.tmp"
        self.unsorted_postings = scratch_root / f"unsorted-{shard_id:08d}.bin"
        self.rows = self.rows_temp.open("xb+", buffering=0)
        self.postings = self.unsorted_postings.open("xb", buffering=0)
        self.rows.write(b"\x00" * _ROW_HEADER_SIZE)
        self.row_count = 0
        self.expanded = 0
        self.posting_count = 0
        self.logical_bytes = _ROW_HEADER_SIZE + _POSTING_HEADER.size

    def add(self, group: GroupRecord, feature_count: int) -> None:
        local_index = checked_uint32(self.row_count, "shard-local row index")
        for feature_id in group.feature_ids:
            if feature_id >= feature_count:
                raise StorageError("row refers to an unknown feature ID")
        bits = rational_to_binary32_bits(
            group.combined_initial_mass, self.total_initial_mass
        )
        self.rows.write(_ROW_FIXED.pack(
            group.label, group.multiplicity, group.first_ordinal
        ))
        self.rows.write(uint128_to_le(
            group.combined_initial_mass, "combined initial mass"
        ))
        self.rows.write(struct.pack("<II", bits, len(group.feature_ids)))
        for feature_id in group.feature_ids:
            self.rows.write(struct.pack("<I", feature_id))
            self.postings.write(_POSTING.pack(feature_id, local_index))
        self.row_count += 1
        self.expanded = checked_uint64(
            self.expanded + group.multiplicity, "shard expanded rows"
        )
        self.posting_count = checked_uint64(
            self.posting_count + len(group.feature_ids), "posting count"
        )
        self.logical_bytes += 44 + 12 * len(group.feature_ids)

    def close(self, posting_sort_memory_bytes: int) -> ShardInfo:
        self.rows.seek(0)
        self.rows.write(ROW_MAGIC)
        self.rows.write(struct.pack(
            "<IIIQQ",
            SCHEMA_VERSION,
            self.shard_id,
            checked_uint32(self.row_count, "row count"),
            self.expanded,
            self.posting_count,
        ))
        self.rows.write(uint128_to_le(
            self.total_initial_mass, "total initial mass"
        ))
        self.rows.flush()
        os.fsync(self.rows.fileno())
        rows_temp_identity = _object_identity(os.fstat(self.rows.fileno()))
        self.rows.close()
        self.postings.flush()
        os.fsync(self.postings.fileno())
        self.postings.close()

        rows_path = self.output_dir / f"rows-{self.shard_id:08d}.bin"
        rows_published_identity = _publish_readonly(
            self.rows_temp,
            rows_path,
            expected_identity=rows_temp_identity,
        )
        postings_path = self.output_dir / f"postings-{self.shard_id:08d}.bin"
        postings_temp = postings_path.with_name(f".{postings_path.name}.tmp")
        index_path = self.output_dir / (
            f"posting-index-{self.shard_id:08d}.bin"
        )
        index_temp = index_path.with_name(f".{index_path.name}.tmp")
        sort_dir = Path(tempfile.mkdtemp(
            prefix=f"posting-sort-{self.shard_id:08d}-",
            dir=self.unsorted_postings.parent,
        ))
        entry_count = 0
        try:
            with postings_temp.open("xb", buffering=0) as postings_output, \
                    index_temp.open("xb", buffering=0) as index_output:
                postings_output.write(_POSTING_HEADER.pack(
                    POSTING_MAGIC, SCHEMA_VERSION, self.shard_id,
                    self.posting_count
                ))
                index_output.write(_POSTING_INDEX_HEADER.pack(
                    POSTING_INDEX_MAGIC, SCHEMA_VERSION, self.shard_id, 0
                ))
                current_feature: int | None = None
                current_offset = 0
                current_count = 0
                previous_row = -1
                emitted = 0
                for feature_id, row_index in _iter_sorted_postings(
                    self.unsorted_postings, sort_dir,
                    posting_sort_memory_bytes
                ):
                    if row_index >= self.row_count:
                        raise StorageError("posting row index is out of range")
                    if feature_id != current_feature:
                        if current_feature is not None:
                            index_output.write(_POSTING_INDEX.pack(
                                current_feature, current_offset, current_count
                            ))
                            entry_count += 1
                        current_feature = feature_id
                        current_offset = postings_output.tell()
                        current_count = 0
                        previous_row = -1
                    if row_index <= previous_row:
                        raise StorageError(
                            "duplicate or unsorted row in feature postings"
                        )
                    previous_row = row_index
                    postings_output.write(_POSTING.pack(feature_id, row_index))
                    current_count += 1
                    emitted += 1
                if current_feature is not None:
                    index_output.write(_POSTING_INDEX.pack(
                        current_feature, current_offset, current_count
                    ))
                    entry_count += 1
                if emitted != self.posting_count:
                    raise StorageError("posting count mismatch")
                index_output.seek(0)
                index_output.write(_POSTING_INDEX_HEADER.pack(
                    POSTING_INDEX_MAGIC, SCHEMA_VERSION, self.shard_id,
                    entry_count
                ))
                postings_output.flush()
                index_output.flush()
                os.fsync(postings_output.fileno())
                os.fsync(index_output.fileno())
                postings_temp_identity = _object_identity(
                    os.fstat(postings_output.fileno())
                )
                index_temp_identity = _object_identity(
                    os.fstat(index_output.fileno())
                )
        finally:
            try:
                self.unsorted_postings.unlink()
            except FileNotFoundError:
                pass
            shutil.rmtree(sort_dir)
        postings_published_identity = _publish_readonly(
            postings_temp,
            postings_path,
            expected_identity=postings_temp_identity,
        )
        index_published_identity = _publish_readonly(
            index_temp,
            index_path,
            expected_identity=index_temp_identity,
        )
        rows_size, rows_hash = _file_identity(
            rows_path,
            expected_identity=rows_published_identity,
        )
        postings_size, postings_hash = _file_identity(
            postings_path,
            expected_identity=postings_published_identity,
        )
        index_size, index_hash = _file_identity(
            index_path,
            expected_identity=index_published_identity,
        )
        if rows_size <= _ROW_HEADER_SIZE:
            raise StorageError("empty row shard")
        if postings_size != _POSTING_HEADER.size + self.posting_count * 8:
            raise StorageError("posting file size mismatch")
        if index_size != _POSTING_INDEX_HEADER.size + entry_count * 20:
            raise StorageError("posting index size mismatch")
        return ShardInfo(
            shard_id=self.shard_id,
            row_count=self.row_count,
            expanded_row_count=self.expanded,
            posting_count=self.posting_count,
            rows_path=str(rows_path),
            postings_path=str(postings_path),
            posting_index_path=str(index_path),
            rows_sha256=rows_hash,
            postings_sha256=postings_hash,
            posting_index_sha256=index_hash,
        )


def build_shards(
    groups_path: os.PathLike[str] | str,
    output_dir: os.PathLike[str] | str,
    *,
    feature_count: int,
    shard_target_bytes: int,
    posting_sort_memory_bytes: int,
) -> ShardBuildResult:
    checked_uint32(feature_count, "feature count")
    checked_uint64(shard_target_bytes, "shard target bytes")
    checked_uint64(posting_sort_memory_bytes, "posting sort memory bytes")
    if feature_count == 0 or shard_target_bytes == 0 or posting_sort_memory_bytes == 0:
        raise StorageError("feature count and byte budgets must be positive")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    scratch = destination / ".posting-scratch"
    scratch.mkdir(mode=0o700)
    shards: list[ShardInfo] = []
    current: _OpenRowShard | None = None
    group_count = 0
    posting_count = 0
    try:
        with _pinned_regular_stream(groups_path) as groups_stream:
            header = _read_group_header(groups_stream)
            for group in _iter_group_records(groups_stream, header):
                estimated = 44 + 12 * len(group.feature_ids)
                if current is not None and (
                    current.row_count == UINT32_MAX
                    or (
                        current.row_count > 0
                        and current.logical_bytes + estimated > shard_target_bytes
                    )
                ):
                    shards.append(current.close(posting_sort_memory_bytes))
                    current = None
                if current is None:
                    if len(shards) > UINT32_MAX:
                        raise StorageError("too many row shards")
                    current = _OpenRowShard(
                        destination,
                        scratch,
                        len(shards),
                        header.total_initial_mass,
                    )
                current.add(group, feature_count)
                group_count += 1
                posting_count = checked_uint64(
                    posting_count + len(group.feature_ids),
                    "posting count",
                )
        if current is not None:
            shards.append(current.close(posting_sort_memory_bytes))
    finally:
        try:
            scratch.rmdir()
        except OSError:
            # A failed publication leaves evidence inside its unpublished stage.
            pass
    if group_count != header.group_count:
        raise StorageError("row shard group count mismatch")
    if not shards:
        raise StorageError("zero row shards are forbidden")
    return ShardBuildResult(
        shards=tuple(shards),
        group_count=group_count,
        expanded_row_count=header.expanded_row_count,
        total_initial_mass=header.total_initial_mass,
        posting_count=posting_count,
    )


def _read_row_header(stream) -> tuple[int, int, int, int, int]:
    if _read_exact(stream, 8, "row magic") != ROW_MAGIC:
        raise StorageError("unsupported row shard magic")
    schema, shard_id, row_count, expanded, postings = struct.unpack(
        "<IIIQQ", _read_exact(stream, 28, "row shard header")
    )
    if schema != SCHEMA_VERSION:
        raise StorageError("unsupported row shard schema")
    total_mass = uint128_from_le(_read_exact(
        stream, 16, "row shard total initial mass"
    ))
    if row_count == 0 or expanded == 0 or total_mass == 0:
        raise StorageError("empty or zero-mass row shard")
    return shard_id, row_count, expanded, postings, total_mass


def iter_rows_with_weights(
    rows_path: os.PathLike[str] | str,
    *,
    expected_identity: _ObjectIdentity | None = None,
) -> Iterator[StoredWeightedRow]:
    with _pinned_regular_stream(
        rows_path,
        expected_identity=expected_identity,
    ) as stream:
        (
            _,
            row_count,
            expanded_expected,
            postings_expected,
            total_mass,
        ) = _read_row_header(stream)
        expanded = 0
        postings = 0
        for _ in range(row_count):
            label, multiplicity, first_ordinal = _ROW_FIXED.unpack(
                _read_exact(stream, _ROW_FIXED.size, "row record")
            )
            mass = uint128_from_le(
                _read_exact(stream, 16, "row combined initial mass")
            )
            weight_bits, feature_count = struct.unpack(
                "<II", _read_exact(stream, 8, "row weight/feature header")
            )
            ids = tuple(
                struct.unpack("<I", _read_exact(stream, 4, "row feature ID"))[0]
                for _ in range(feature_count)
            )
            group = GroupRecord(label, multiplicity, mass, first_ordinal, ids)
            if weight_bits & 0x7F800000 == 0x7F800000:
                raise StorageError("nonfinite stored initial weight")
            if weight_bits != rational_to_binary32_bits(mass, total_mass):
                raise StorageError(
                    "stored initial weight disagrees with exact mass ratio"
                )
            expanded = checked_uint64(expanded + multiplicity, "expanded rows")
            postings = checked_uint64(postings + feature_count, "postings")
            yield StoredWeightedRow(
                group.label,
                group.multiplicity,
                group.combined_initial_mass,
                group.first_ordinal,
                weight_bits,
                group.feature_ids,
            )
        if stream.read(1):
            raise StorageError("trailing bytes in row shard")
        if expanded != expanded_expected or postings != postings_expected:
            raise StorageError("row shard header totals do not match records")


def iter_rows(
    rows_path: os.PathLike[str] | str,
    *,
    expected_identity: _ObjectIdentity | None = None,
) -> Iterator[StoredRow]:
    """Yield the trainer-facing row tuple requested by the storage contract."""

    for row in iter_rows_with_weights(
        rows_path,
        expected_identity=expected_identity,
    ):
        yield StoredRow(
            row.label,
            row.multiplicity,
            row.combined_initial_mass,
            row.first_ordinal,
            row.feature_ids,
        )


def _read_posting_index_header(stream) -> tuple[int, int]:
    magic, schema, shard_id, count = _POSTING_INDEX_HEADER.unpack(
        _read_exact(stream, _POSTING_INDEX_HEADER.size, "posting index header")
    )
    if magic != POSTING_INDEX_MAGIC or schema != SCHEMA_VERSION:
        raise StorageError("unsupported posting index schema")
    if os.fstat(stream.fileno()).st_size != (
        _POSTING_INDEX_HEADER.size + count * _POSTING_INDEX.size
    ):
        raise StorageError("posting index byte size is corrupt")
    return shard_id, count


def validate_posting_index_structure(
    postings_path: os.PathLike[str] | str,
    posting_index_path: os.PathLike[str] | str,
    *,
    expected_shard_id: int,
    row_count: int,
    feature_count: int,
    expected_posting_count: int,
    postings_expected_identity: _ObjectIdentity | None = None,
    posting_index_expected_identity: _ObjectIdentity | None = None,
) -> dict[str, int]:
    """Validate one complete immutable posting/index pair before workers start."""

    checked_uint32(expected_shard_id, "expected shard ID")
    checked_uint32(row_count, "row count")
    checked_uint32(feature_count, "feature count")
    checked_uint64(expected_posting_count, "expected posting count")
    if row_count == 0 or feature_count == 0 or expected_posting_count == 0:
        raise StorageError("posting contract counts must be positive")
    with _pinned_sibling_streams(
        posting_index_path,
        postings_path,
        first_expected_identity=posting_index_expected_identity,
        second_expected_identity=postings_expected_identity,
    ) as (index_stream, postings_stream):
        index_shard, entry_count = _read_posting_index_header(index_stream)
        magic, schema, posting_shard, posting_total = _POSTING_HEADER.unpack(
            _read_exact(postings_stream, _POSTING_HEADER.size, "posting header")
        )
        if (
            magic != POSTING_MAGIC
            or schema != SCHEMA_VERSION
            or posting_shard != index_shard
            or posting_shard != expected_shard_id
        ):
            raise StorageError("posting/index identity mismatch")
        if posting_total != expected_posting_count:
            raise StorageError("posting header count disagrees with contract")
        expected_posting_size = (
            _POSTING_HEADER.size + posting_total * _POSTING.size
        )
        if os.fstat(postings_stream.fileno()).st_size != expected_posting_size:
            raise StorageError("posting file byte size is corrupt")

        previous_feature = -1
        observed_postings = 0
        expected_offset = _POSTING_HEADER.size
        for _ in range(entry_count):
            feature_id, offset, count = _POSTING_INDEX.unpack(
                _read_exact(index_stream, _POSTING_INDEX.size, "posting index entry")
            )
            if (
                feature_id <= previous_feature
                or feature_id >= feature_count
                or count == 0
                or offset != expected_offset
                or count > posting_total - observed_postings
            ):
                raise StorageError("posting index structure is corrupt")
            previous_row = -1
            for _ in range(count):
                candidate, row_index = _POSTING.unpack(
                    _read_exact(postings_stream, _POSTING.size, "posting")
                )
                if (
                    candidate != feature_id
                    or row_index <= previous_row
                    or row_index >= row_count
                ):
                    raise StorageError("posting body is corrupt")
                previous_row = row_index
            observed_postings += count
            expected_offset += count * _POSTING.size
            previous_feature = feature_id
        _require_end = index_stream.read(1)
        if _require_end:
            raise StorageError("posting index has trailing bytes")
        if postings_stream.read(1):
            raise StorageError("posting file has trailing bytes")
        if (
            entry_count == 0
            or observed_postings != posting_total
            or expected_offset != expected_posting_size
        ):
            raise StorageError("posting/index totals disagree")
    return {
        "shard_id": expected_shard_id,
        "row_count": row_count,
        "feature_count": feature_count,
        "posting_count": observed_postings,
        "index_entry_count": entry_count,
    }


def iter_feature_postings(
    postings_path: os.PathLike[str] | str,
    posting_index_path: os.PathLike[str] | str,
    feature_id: int,
    *,
    read_stats: dict[str, int] | None = None,
    postings_expected_identity: _ObjectIdentity | None = None,
    posting_index_expected_identity: _ObjectIdentity | None = None,
) -> Iterator[int]:
    """Yield shard-local row indices for one feature without loading its index."""

    checked_uint32(feature_id, "feature ID")
    for candidate, row_index in iter_feature_posting_block(
        postings_path,
        posting_index_path,
        feature_id,
        feature_id + 1,
        read_stats=read_stats,
        postings_expected_identity=postings_expected_identity,
        posting_index_expected_identity=posting_index_expected_identity,
    ):
        if candidate != feature_id:
            raise StorageError("posting block returned an unexpected feature")
        yield row_index


def _posting_index_entry_at(stream, index: int) -> tuple[int, int, int]:
    stream.seek(_POSTING_INDEX_HEADER.size + index * _POSTING_INDEX.size)
    return _POSTING_INDEX.unpack(
        _read_exact(stream, _POSTING_INDEX.size, "posting index entry")
    )


def iter_feature_posting_block(
    postings_path: os.PathLike[str] | str,
    posting_index_path: os.PathLike[str] | str,
    feature_start: int,
    feature_end: int,
    *,
    read_stats: dict[str, int] | None = None,
    postings_expected_identity: _ObjectIdentity | None = None,
    posting_index_expected_identity: _ObjectIdentity | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield ``(feature_id, row_index)`` once for one contiguous feature block.

    Unlike repeatedly calling :func:`iter_feature_postings`, this opens each
    immutable posting artifact once, binary-seeks the first indexed feature,
    and then walks the block sequentially.  Memory use is constant.
    """

    if (
        isinstance(feature_start, bool)
        or not isinstance(feature_start, int)
        or isinstance(feature_end, bool)
        or not isinstance(feature_end, int)
        or not 0 <= feature_start < feature_end <= UINT32_MAX + 1
    ):
        raise StorageError("invalid feature posting block")
    if read_stats is not None:
        if not isinstance(read_stats, dict):
            raise StorageError("posting read statistics target must be a dictionary")
        read_stats.clear()
        read_stats.update(
            {
                "index_bytes_read": 0,
                "posting_bytes_read": 0,
                "total_bytes_read": 0,
            }
        )

    def record_read(kind: str, amount: int) -> None:
        if read_stats is None:
            return
        key = f"{kind}_bytes_read"
        read_stats[key] += amount
        read_stats["total_bytes_read"] += amount

    with _pinned_sibling_streams(
        posting_index_path,
        postings_path,
        first_expected_identity=posting_index_expected_identity,
        second_expected_identity=postings_expected_identity,
    ) as (index_stream, postings_stream):
        index_shard, entry_count = _read_posting_index_header(index_stream)
        record_read("index", _POSTING_INDEX_HEADER.size)
        magic, schema, posting_shard, posting_total = _POSTING_HEADER.unpack(
            _read_exact(postings_stream, _POSTING_HEADER.size, "posting header")
        )
        record_read("posting", _POSTING_HEADER.size)
        posting_size = os.fstat(postings_stream.fileno()).st_size
        if (
            magic != POSTING_MAGIC
            or schema != SCHEMA_VERSION
            or posting_shard != index_shard
        ):
            raise StorageError("posting/index identity mismatch")
        if posting_size != _POSTING_HEADER.size + posting_total * _POSTING.size:
            raise StorageError("posting file byte size is corrupt")

        low = 0
        high = entry_count

        def read_index_entry(index: int) -> tuple[int, int, int]:
            result = _posting_index_entry_at(index_stream, index)
            record_read("index", _POSTING_INDEX.size)
            return result

        while low < high:
            middle = (low + high) // 2
            candidate, _, _ = read_index_entry(middle)
            if candidate < feature_start:
                low = middle + 1
            else:
                high = middle

        entry_index = low
        previous_feature = -1
        previous_posting_end = _POSTING_HEADER.size
        if entry_index:
            previous_feature, previous_offset, previous_count = (
                read_index_entry(entry_index - 1)
            )
            previous_posting_end = previous_offset + previous_count * _POSTING.size
            if (
                previous_feature >= feature_start
                or previous_count == 0
                or previous_offset < _POSTING_HEADER.size
                or (previous_offset - _POSTING_HEADER.size) % _POSTING.size
                or previous_posting_end > posting_size
            ):
                raise StorageError("corrupt posting index predecessor")

        while entry_index < entry_count:
            feature_id, offset, count = read_index_entry(entry_index)
            if feature_id >= feature_end:
                if (
                    feature_id <= previous_feature
                    or count == 0
                    or offset != previous_posting_end
                ):
                    raise StorageError("posting index is not strictly ordered")
                break
            posting_end = offset + count * _POSTING.size
            if (
                feature_id < feature_start
                or feature_id <= previous_feature
                or count == 0
                or count > posting_total
                or offset < _POSTING_HEADER.size
                or (offset - _POSTING_HEADER.size) % _POSTING.size
                or offset != previous_posting_end
                or posting_end > posting_size
            ):
                raise StorageError("corrupt posting index range")
            postings_stream.seek(offset)
            previous_row = -1
            for _ in range(count):
                candidate, row_index = _POSTING.unpack(
                    _read_exact(postings_stream, _POSTING.size, "posting")
                )
                record_read("posting", _POSTING.size)
                if candidate != feature_id or row_index <= previous_row:
                    raise StorageError("corrupt feature posting range")
                previous_row = row_index
                yield feature_id, row_index
            previous_feature = feature_id
            previous_posting_end = posting_end
            entry_index += 1
        else:
            if previous_posting_end != posting_size:
                raise StorageError("posting index does not cover the posting file")
