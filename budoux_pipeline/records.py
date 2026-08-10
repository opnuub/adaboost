"""Canonical encoded-record primitives.

The preparation pipeline treats the legacy text representation as a byte
format, not as an informal TSV dialect.  A record is a canonical signed
decimal int32 label, one or more UTF-8 feature tokens separated by TAB, and a
single terminal LF.  The helpers in this module deliberately operate on bytes
so byte limits include all delimiters and framing.
"""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple, Sequence

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
UINT32_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1
UINT128_MAX = (1 << 128) - 1


class RecordError(ValueError):
    """An encoded record is malformed or violates the public contract."""


class WidthOverflowError(OverflowError):
    """An integer cannot be represented by its declared storage width."""


def checked_int32(value: int, name: str = "value") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not INT32_MIN <= value <= INT32_MAX:
        raise WidthOverflowError(f"{name} does not fit signed int32")
    return value


def checked_uint32(value: int, name: str = "value") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= UINT32_MAX:
        raise WidthOverflowError(f"{name} does not fit uint32")
    return value


def checked_uint64(value: int, name: str = "value") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= UINT64_MAX:
        raise WidthOverflowError(f"{name} does not fit uint64")
    return value


def checked_uint128(value: int, name: str = "value") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= UINT128_MAX:
        raise WidthOverflowError(f"{name} does not fit uint128")
    return value


def uint128_to_le(value: int, name: str = "value") -> bytes:
    return checked_uint128(value, name).to_bytes(16, "little", signed=False)


def uint128_from_le(value: bytes, name: str = "value") -> int:
    if len(value) != 16:
        raise RecordError(f"{name} must contain exactly 16 bytes")
    return int.from_bytes(value, "little", signed=False)


@dataclass(frozen=True, slots=True)
class EncodedRecord:
    """A validated logical record."""

    label: int
    features: tuple[str, ...]

    def __post_init__(self) -> None:
        checked_int32(self.label, "label")
        if self.label == 0:
            raise RecordError("zero labels are forbidden")
        _validate_features(self.features)

    def to_bytes(self, max_record_bytes: int | None = None) -> bytes:
        return serialize_record(self.label, self.features, max_record_bytes)


class RecordEnvelope(NamedTuple):
    """A record plus its exact source framing and location."""

    ordinal: int
    file_index: int
    file_offset: int
    raw: bytes
    record: EncodedRecord


def _validate_features(features: Sequence[str]) -> None:
    if not features:
        raise RecordError("a record must contain at least one feature")
    seen: set[str] = set()
    for feature in features:
        if not isinstance(feature, str):
            raise TypeError("feature tokens must be strings")
        if not feature:
            raise RecordError("empty feature tokens are forbidden")
        if "\t" in feature or "\n" in feature or "\r" in feature:
            raise RecordError("feature tokens may not contain TAB, CR, or LF")
        family, separator, value = feature.partition(":")
        if not separator or not family or not value:
            raise RecordError("feature tokens must have nonempty 'family:value' syntax")
        if feature in seen:
            raise RecordError(f"duplicate feature token: {feature!r}")
        seen.add(feature)


def serialize_record(
    label: int,
    features: Sequence[str],
    max_record_bytes: int | None = None,
) -> bytes:
    """Serialize one canonical record and enforce its exact framed byte size."""

    checked_int32(label, "label")
    if label == 0:
        raise RecordError("zero labels are forbidden")
    _validate_features(features)
    try:
        payload = "\t".join((str(label), *features)).encode("utf-8") + b"\n"
    except UnicodeEncodeError as exc:
        raise RecordError("feature tokens are not valid Unicode scalar text") from exc
    if max_record_bytes is not None:
        checked_uint64(max_record_bytes, "max_record_bytes")
        if len(payload) > max_record_bytes:
            raise RecordError(
                f"serialized record is {len(payload)} bytes, exceeding "
                f"max_record_bytes={max_record_bytes}"
            )
    return payload


def parse_record(
    raw: bytes,
    max_record_bytes: int | None = None,
    *,
    require_terminal_lf: bool = True,
) -> EncodedRecord:
    """Parse and validate one exact UTF-8/LF record.

    Canonical decimal spelling is required.  This prevents byte-distinct
    labels such as ``+1`` and ``01`` from becoming silently equivalent.
    """

    if not isinstance(raw, bytes):
        raise TypeError("raw record must be bytes")
    if max_record_bytes is not None:
        checked_uint64(max_record_bytes, "max_record_bytes")
        if len(raw) > max_record_bytes:
            raise RecordError(
                f"serialized record is {len(raw)} bytes, exceeding "
                f"max_record_bytes={max_record_bytes}"
            )
    if require_terminal_lf:
        if not raw.endswith(b"\n"):
            raise RecordError("record is missing its terminal LF")
        body = raw[:-1]
    else:
        body = raw
    if b"\n" in body or b"\r" in body:
        raise RecordError("record payload contains CR or LF")
    try:
        text = body.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise RecordError("record is not strict UTF-8") from exc
    columns = text.split("\t")
    if len(columns) < 2:
        raise RecordError("record must contain a label and at least one feature")
    label_text = columns[0]
    if not label_text:
        raise RecordError("record label is empty")
    try:
        label = int(label_text, 10)
    except ValueError as exc:
        raise RecordError("record label is not a base-10 integer") from exc
    checked_int32(label, "label")
    if label == 0:
        raise RecordError("zero labels are forbidden")
    if label_text != str(label):
        raise RecordError("record label does not use canonical decimal spelling")
    return EncodedRecord(label, tuple(columns[1:]))


def iter_records(
    paths: Iterable[os.PathLike[str] | str],
    max_record_bytes: int,
) -> Iterator[RecordEnvelope]:
    """Stream validated records in path order with checked byte locations."""

    checked_uint64(max_record_bytes, "max_record_bytes")
    if max_record_bytes == 0:
        raise ValueError("max_record_bytes must be positive")
    ordinal = 0
    for file_index, path_value in enumerate(paths):
        checked_uint32(file_index, "file index")
        path = Path(path_value)
        with path.open("rb", buffering=0) as stream:
            offset = 0
            while True:
                raw = stream.readline(max_record_bytes + 1)
                if not raw:
                    break
                if len(raw) > max_record_bytes:
                    raise RecordError(
                        f"record at {path}:{offset} exceeds max_record_bytes"
                    )
                record = parse_record(raw, max_record_bytes)
                checked_uint64(ordinal, "record ordinal")
                checked_uint64(offset, "file offset")
                yield RecordEnvelope(
                    ordinal, file_index, offset, raw, record
                )
                ordinal += 1
                offset += len(raw)
                checked_uint64(offset, "file offset")


@dataclass(frozen=True, slots=True)
class ChunkInfo:
    index: int
    path: str
    byte_size: int
    record_count: int
    sha256: str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "index": self.index,
            "path": self.path,
            "byte_size": self.byte_size,
            "record_count": self.record_count,
            "sha256": self.sha256,
        }


class ImmutableChunkWriter:
    """Write target-sized immutable chunks without buffering a whole chunk."""

    def __init__(
        self,
        output_dir: os.PathLike[str] | str,
        chunk_target_bytes: int,
        max_record_bytes: int,
        *,
        prefix: str = "chunk",
    ) -> None:
        checked_uint64(chunk_target_bytes, "chunk_target_bytes")
        checked_uint64(max_record_bytes, "max_record_bytes")
        if max_record_bytes == 0 or chunk_target_bytes == 0:
            raise ValueError("record and chunk byte limits must be positive")
        if max_record_bytes > chunk_target_bytes:
            raise ValueError("max_record_bytes must not exceed chunk_target_bytes")
        if not prefix or "/" in prefix or "\x00" in prefix:
            raise ValueError("invalid chunk prefix")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.chunk_target_bytes = chunk_target_bytes
        self.max_record_bytes = max_record_bytes
        self.prefix = prefix
        self._stream = None
        self._temp_path: Path | None = None
        self._size = 0
        self._records = 0
        self._digest = hashlib.sha256()
        self._infos: list[ChunkInfo] = []
        self._closed = False

    @property
    def chunks(self) -> tuple[ChunkInfo, ...]:
        if not self._closed:
            raise RuntimeError("chunk list is available only after close")
        return tuple(self._infos)

    def _open_chunk(self) -> None:
        index = len(self._infos)
        self._temp_path = self.output_dir / f".{self.prefix}-{index:08d}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(self._temp_path, flags, 0o600)
        self._stream = os.fdopen(fd, "wb", buffering=0)
        self._size = 0
        self._records = 0
        self._digest = hashlib.sha256()

    def write(self, raw: bytes) -> None:
        if self._closed:
            raise RuntimeError("chunk writer is closed")
        # Parsing here ensures no unvalidated bytes can enter a durable chunk.
        parse_record(raw, self.max_record_bytes)
        if self._stream is not None and self._size + len(raw) > self.chunk_target_bytes:
            self._finish_chunk()
        if self._stream is None:
            self._open_chunk()
        assert self._stream is not None
        self._stream.write(raw)
        self._digest.update(raw)
        self._size += len(raw)
        self._records += 1

    def _finish_chunk(self) -> None:
        if self._stream is None:
            return
        stream = self._stream
        temp_path = self._temp_path
        assert temp_path is not None
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        os.chmod(temp_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        index = len(self._infos)
        final_path = self.output_dir / f"{self.prefix}-{index:08d}.tsv"
        if final_path.exists():
            raise FileExistsError(final_path)
        os.replace(temp_path, final_path)
        directory_fd = os.open(self.output_dir, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        self._infos.append(
            ChunkInfo(
                index=index,
                path=str(final_path),
                byte_size=self._size,
                record_count=self._records,
                sha256=self._digest.hexdigest(),
            )
        )
        self._stream = None
        self._temp_path = None
        self._size = 0
        self._records = 0

    def close(self) -> tuple[ChunkInfo, ...]:
        if not self._closed:
            self._finish_chunk()
            self._closed = True
        return tuple(self._infos)

    def abort(self) -> None:
        if self._closed:
            return
        if self._stream is not None:
            self._stream.close()
        if self._temp_path is not None:
            try:
                self._temp_path.unlink()
            except FileNotFoundError:
                pass
        self._closed = True

    def __enter__(self) -> "ImmutableChunkWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

