"""Streaming, byte-compatible BudouX legacy encoding."""

from __future__ import annotations

import codecs
import hashlib
import os
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from .errors import ArtifactIntegrityError, ConfigurationError
from .feature_contracts import (
    BUDOUX_LEGACY_V1,
    CJK_RADID_U16_V1,
    INVALID_CONTEXT,
    features_for_context,
    validate_record_contract,
)
from .fsutil import open_regular_file
from .records import (
    INT32_MAX,
    ChunkInfo,
    ImmutableChunkWriter,
    RecordError,
    checked_int32,
    parse_record,
)

SEPARATOR = "\u2581"


class SourceValidationError(ValueError):
    """A public source is unstable or violates its declared byte contract."""


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    sha256: str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "path": self.path,
            "device": self.device,
            "inode": self.inode,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class EncodingResult:
    source_identity: SourceIdentity
    chunks: tuple[ChunkInfo, ...]
    record_count: int
    encoded_bytes: int
    feature_occurrences: int

    def to_dict(self) -> dict[str, object]:
        return {
            "source_identity": self.source_identity.to_dict(),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "record_count": self.record_count,
            "encoded_bytes": self.encoded_bytes,
            "feature_occurrences": self.feature_occurrences,
        }


def _stable_tuple(info: os.stat_result) -> tuple[int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _expected_mapping(expected: object | None) -> dict[str, Any] | None:
    if expected is None:
        return None
    if isinstance(expected, SourceIdentity):
        return expected.to_dict()
    if hasattr(expected, "to_dict"):
        expected = expected.to_dict()
    elif hasattr(expected, "as_dict"):
        expected = expected.as_dict()
    elif hasattr(expected, "identity") and hasattr(expected, "sha256"):
        nested = getattr(expected, "identity")
        if hasattr(nested, "as_dict"):
            nested = nested.as_dict()
        expected = {
            **(nested if isinstance(nested, dict) else {}),
            "sha256": getattr(expected, "sha256"),
        }
    if not isinstance(expected, dict):
        return None
    if isinstance(expected.get("identity"), dict):
        expected = {
            **expected["identity"],
            **{
                key: value
                for key, value in expected.items()
                if key != "identity"
            },
        }
    return dict(expected)


def _matches_expected_stat(
    actual: os.stat_result,
    expected: object | None,
) -> bool:
    supplied = _expected_mapping(expected)
    if supplied is None:
        return expected is None
    aliases = {
        "device": ("device", "dev", "st_dev"),
        "inode": ("inode", "ino", "st_ino"),
        "size": ("size", "st_size"),
        "mtime_ns": ("mtime_ns", "st_mtime_ns"),
    }
    actual_values = {
        "device": actual.st_dev,
        "inode": actual.st_ino,
        "size": actual.st_size,
        "mtime_ns": actual.st_mtime_ns,
    }
    for actual_name, names in aliases.items():
        value = next(
            (supplied[name] for name in names if name in supplied),
            None,
        )
        if value is not None and value != actual_values[actual_name]:
            return False
    return True


def _matches_expected(actual: SourceIdentity, expected: object | None) -> bool:
    supplied_mapping = _expected_mapping(expected)
    if supplied_mapping is None:
        return expected is None
    expected = supplied_mapping
    if not isinstance(expected, dict):
        return False
    aliases = {
        "path": ("path",),
        "device": ("device", "dev", "st_dev"),
        "inode": ("inode", "ino", "st_ino"),
        "size": ("size", "st_size"),
        "mtime_ns": ("mtime_ns", "st_mtime_ns"),
        "sha256": ("sha256", "hash", "source_hash"),
    }
    for actual_name, names in aliases.items():
        supplied = next((expected[name] for name in names if name in expected), None)
        if supplied is not None and supplied != getattr(actual, actual_name):
            return False
    return True


def _expected_path(expected: object | None) -> Path | None:
    supplied = _expected_mapping(expected)
    if supplied is None:
        return None
    value = supplied.get("path")
    if not isinstance(value, str) or not value:
        return None
    return Path(os.path.abspath(value))


class DecodedSource:
    """One-shot stable-descriptor strict UTF-8/universal-newline reader."""

    def __init__(
        self,
        path: os.PathLike[str] | str,
        *,
        raw_chunk_bytes: int = 64 * 1024,
        expected_identity: object | None = None,
        reject_tabs: bool = False,
    ) -> None:
        if raw_chunk_bytes <= 0:
            raise ValueError("raw_chunk_bytes must be positive")
        pinned_path = _expected_path(expected_identity)
        self.path = (
            pinned_path
            if pinned_path is not None
            else Path(path).resolve(strict=True)
        )
        self.raw_chunk_bytes = raw_chunk_bytes
        self.expected_identity = expected_identity
        self.reject_tabs = reject_tabs
        self.identity: SourceIdentity | None = None
        self._started = False

    def __iter__(self) -> Iterator[str]:
        if self._started:
            raise RuntimeError("DecodedSource is one-shot")
        self._started = True
        try:
            fd = open_regular_file(self.path)
        except (OSError, ArtifactIntegrityError, ConfigurationError) as exc:
            raise SourceValidationError(f"cannot open source: {self.path}") from exc
        digest = hashlib.sha256()
        before = os.fstat(fd)
        if not _matches_expected_stat(before, self.expected_identity):
            os.close(fd)
            raise SourceValidationError(
                "source descriptor identity changed before reading"
            )
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        pending_cr = False
        try:
            while True:
                raw = os.read(fd, self.raw_chunk_bytes)
                if not raw:
                    break
                digest.update(raw)
                try:
                    decoded = decoder.decode(raw, final=False)
                except UnicodeDecodeError as exc:
                    raise SourceValidationError("source is not strict UTF-8") from exc
                for character in decoded:
                    if pending_cr:
                        yield "\n"
                        pending_cr = False
                        if character == "\n":
                            continue
                    if character == "\r":
                        pending_cr = True
                        continue
                    if self.reject_tabs and character == "\t":
                        raise SourceValidationError(
                            "public segmented-text input may not contain TAB"
                        )
                    yield character
            try:
                decoded = decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                raise SourceValidationError("source is not strict UTF-8") from exc
            for character in decoded:
                if pending_cr:
                    yield "\n"
                    pending_cr = False
                    if character == "\n":
                        continue
                if character == "\r":
                    pending_cr = True
                else:
                    if self.reject_tabs and character == "\t":
                        raise SourceValidationError(
                            "public segmented-text input may not contain TAB"
                        )
                    yield character
            if pending_cr:
                yield "\n"
            after = os.fstat(fd)
        finally:
            os.close(fd)
        if _stable_tuple(before) != _stable_tuple(after):
            raise SourceValidationError("source changed while it was being read")
        identity = SourceIdentity(
            path=str(self.path),
            device=after.st_dev,
            inode=after.st_ino,
            size=after.st_size,
            mtime_ns=after.st_mtime_ns,
            sha256=digest.hexdigest(),
        )
        if not _matches_expected(identity, self.expected_identity):
            raise SourceValidationError("source identity or hash changed")
        self.identity = identity


class EncodedSource:
    """One-shot stable-descriptor reader for canonical encoded records."""

    def __init__(
        self,
        path: os.PathLike[str] | str,
        *,
        label_scale: int,
        feature_contract: str,
        max_record_bytes: int,
        expected_identity: object | None = None,
    ) -> None:
        checked_int32(label_scale, "label_scale")
        if label_scale <= 0:
            raise ValueError("label_scale must be positive")
        if max_record_bytes <= 0:
            raise ValueError("max_record_bytes must be positive")
        pinned_path = _expected_path(expected_identity)
        self.path = (
            pinned_path
            if pinned_path is not None
            else Path(path).resolve(strict=True)
        )
        self.label_scale = label_scale
        self.feature_contract = feature_contract
        self.max_record_bytes = max_record_bytes
        self.expected_identity = expected_identity
        self.identity: SourceIdentity | None = None
        self._started = False

    def __iter__(self) -> Iterator[bytes]:
        if self._started:
            raise RuntimeError("EncodedSource is one-shot")
        self._started = True
        try:
            descriptor = open_regular_file(self.path)
        except (OSError, ArtifactIntegrityError, ConfigurationError) as exc:
            raise SourceValidationError(
                f"cannot open encoded source: {self.path}"
            ) from exc
        digest = hashlib.sha256()
        before = os.fstat(descriptor)
        if not _matches_expected_stat(before, self.expected_identity):
            os.close(descriptor)
            raise SourceValidationError(
                "encoded source descriptor identity changed before reading"
            )

        stream = os.fdopen(descriptor, "rb", buffering=0)
        ordinal = 0
        offset = 0
        try:
            while True:
                raw = stream.readline(self.max_record_bytes + 1)
                if not raw:
                    break
                if len(raw) > self.max_record_bytes:
                    raise SourceValidationError(
                        "encoded record "
                        f"{ordinal + 1} at byte {offset} exceeds "
                        f"max_record_bytes={self.max_record_bytes}"
                    )
                if not raw.endswith(b"\n"):
                    raise SourceValidationError(
                        "encoded record "
                        f"{ordinal + 1} at byte {offset} is missing terminal LF"
                    )
                digest.update(raw)
                try:
                    record = parse_record(raw, self.max_record_bytes)
                    body = raw[:-1].decode("utf-8", errors="strict")
                    if (
                        body.strip() != body
                        and self.feature_contract != CJK_RADID_U16_V1
                    ):
                        raise RecordError(
                            "record changes under the legacy whole-line strip"
                        )
                    validate_record_contract(
                        record,
                        feature_contract=self.feature_contract,
                        label_scale=self.label_scale,
                    )
                except (RecordError, UnicodeDecodeError, ValueError) as exc:
                    raise SourceValidationError(
                        "encoded record "
                        f"{ordinal + 1} at byte {offset} is invalid: {exc}"
                    ) from exc
                yield raw
                ordinal += 1
                offset += len(raw)
            after = os.fstat(stream.fileno())
            if ordinal == 0:
                raise SourceValidationError(
                    "encoded source contains zero records"
                )
        finally:
            stream.close()

        if _stable_tuple(before) != _stable_tuple(after):
            raise SourceValidationError(
                "encoded source changed while it was being read"
            )
        identity = SourceIdentity(
            path=str(self.path),
            device=after.st_dev,
            inode=after.st_ino,
            size=after.st_size,
            mtime_ns=after.st_mtime_ns,
            sha256=digest.hexdigest(),
        )
        if offset != identity.size:
            raise SourceValidationError(
                "encoded source byte count does not match its identity"
            )
        if not _matches_expected(identity, self.expected_identity):
            raise SourceValidationError(
                "encoded source identity or hash changed"
            )
        self.identity = identity


def scan_encoded_source_for_preflight(
    path: os.PathLike[str] | str,
    *,
    label_scale: int,
    feature_contract: str,
    max_record_bytes: int,
    expected_identity: object | None = None,
) -> tuple[SourceIdentity, int]:
    """Validate/hash encoded TSV and return its exact logical row count."""

    reader = EncodedSource(
        path,
        label_scale=label_scale,
        feature_contract=feature_contract,
        max_record_bytes=max_record_bytes,
        expected_identity=expected_identity,
    )
    record_count = 0
    for _ in reader:
        record_count += 1
    assert reader.identity is not None
    return reader.identity, record_count


def rechunk_encoded_to_chunks(
    path: os.PathLike[str] | str,
    output_dir: os.PathLike[str] | str,
    *,
    label_scale: int,
    feature_contract: str,
    encoded_chunk_bytes: int,
    max_record_bytes: int,
    expected_identity: object | None = None,
) -> EncodingResult:
    """Validate and copy exact encoded rows into immutable target chunks."""

    reader = EncodedSource(
        path,
        label_scale=label_scale,
        feature_contract=feature_contract,
        max_record_bytes=max_record_bytes,
        expected_identity=expected_identity,
    )
    record_count = 0
    encoded_bytes = 0
    feature_occurrences = 0
    with ImmutableChunkWriter(
        output_dir,
        encoded_chunk_bytes,
        max_record_bytes,
        prefix="encoded",
    ) as writer:
        for raw in reader:
            writer.write(raw)
            record_count += 1
            encoded_bytes += len(raw)
            feature_occurrences += raw.count(b"\t")
        chunks = writer.close()
    assert reader.identity is not None
    return EncodingResult(
        source_identity=reader.identity,
        chunks=chunks,
        record_count=record_count,
        encoded_bytes=encoded_bytes,
        feature_occurrences=feature_occurrences,
    )


def scan_source(
    path: os.PathLike[str] | str,
    *,
    reject_tabs: bool = True,
    raw_chunk_bytes: int = 64 * 1024,
    expected_identity: object | None = None,
) -> SourceIdentity:
    """Validate and hash a source without retaining its decoded contents."""

    reader = DecodedSource(
        path,
        raw_chunk_bytes=raw_chunk_bytes,
        expected_identity=expected_identity,
        reject_tabs=reject_tabs,
    )
    for _ in reader:
        pass
    assert reader.identity is not None
    return reader.identity


def scan_source_for_preflight(
    path: os.PathLike[str] | str,
    *,
    reject_tabs: bool = True,
    raw_chunk_bytes: int = 64 * 1024,
    pending_memory_bytes: int = 64 * 1024,
    scratch_dir: os.PathLike[str] | str | None = None,
    expected_identity: object | None = None,
) -> tuple[SourceIdentity, int]:
    """Validate/hash a source and count its exact normalized boundaries.

    The disk estimator's byte-size-only bound can be much larger than the
    actual number of BudouX boundaries for multibyte UTF-8 input.  Count the
    normalized sentence scalars during the same stable-descriptor scan so
    preflight can use a tighter proven bound without materializing the source.
    """

    if pending_memory_bytes <= 0:
        raise ValueError("pending_memory_bytes must be positive")
    reader = DecodedSource(
        path,
        raw_chunk_bytes=raw_chunk_bytes,
        expected_identity=expected_identity,
        reject_tabs=reject_tabs,
    )
    boundary_count = 0
    for unit in iter_normalized_units(
        reader,
        scratch_dir=scratch_dir,
        pending_memory_bytes=pending_memory_bytes,
    ):
        if unit != SEPARATOR:
            boundary_count += 1
    assert reader.identity is not None
    return reader.identity, boundary_count


def _iter_spooled_characters(spool, read_bytes: int) -> Iterator[str]:
    spool.seek(0)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    while True:
        block = spool.read(read_bytes)
        if not block:
            break
        yield from decoder.decode(block, final=False)
    yield from decoder.decode(b"", final=True)


def iter_normalized_units(
    characters: Iterable[str],
    *,
    scratch_dir: os.PathLike[str] | str | None = None,
    pending_memory_bytes: int = 64 * 1024,
) -> Iterator[str]:
    """Stream ``data.replace("\\n", SEPARATOR).strip()`` exactly.

    Whitespace after normalization may be trailing and therefore cannot be
    emitted eagerly.  It is kept in a bounded spooled buffer and discarded at
    EOF, avoiding a whole-source or unbounded whitespace-run allocation.
    """

    if pending_memory_bytes <= 0:
        raise ValueError("pending_memory_bytes must be positive")
    directory = None if scratch_dir is None else str(scratch_dir)
    started = False
    with tempfile.SpooledTemporaryFile(
        max_size=pending_memory_bytes, mode="w+b", dir=directory
    ) as pending:
        for original in characters:
            unit = SEPARATOR if original == "\n" else original
            if not started:
                if unit.isspace():
                    continue
                started = True
                yield unit
                continue
            if unit.isspace():
                pending.write(unit.encode("utf-8"))
                continue
            if pending.tell():
                yield from _iter_spooled_characters(
                    pending, min(pending_memory_bytes, 64 * 1024)
                )
                pending.seek(0)
                pending.truncate(0)
            yield unit
        # Deliberately discard pending whitespace: this is the right strip.


def get_features(context: tuple[str, str, str, str, str, str]) -> tuple[str, ...]:
    """Return features in the legacy insertion order."""

    return features_for_context(context, BUDOUX_LEGACY_V1)


@dataclass(slots=True)
class _PendingBoundary:
    left: tuple[str, str, str]
    right: list[str] = field(default_factory=list)
    positive: bool = False


def _legacy_line(
    label: int,
    features: tuple[str, ...],
    *,
    max_record_bytes: int,
    validate_tsv: bool,
) -> bytes:
    # Joining directly is intentional: with validation disabled this documents
    # the legacy encoder's ambiguous, unescaped bytes for private TAB fixtures.
    raw = "\t".join((str(label), *features)).encode("utf-8") + b"\n"
    if len(raw) > max_record_bytes:
        raise RecordError(
            f"serialized record is {len(raw)} bytes, exceeding "
            f"max_record_bytes={max_record_bytes}"
        )
    if validate_tsv:
        # Public records are reparsed before they can be published.
        parse_record(raw, max_record_bytes)
    return raw


def iter_encoded_records(
    path: os.PathLike[str] | str,
    *,
    label_scale: int,
    max_record_bytes: int,
    feature_contract: str = BUDOUX_LEGACY_V1,
    expected_identity: object | None = None,
    reject_tabs: bool = True,
    scratch_dir: os.PathLike[str] | str | None = None,
    raw_chunk_bytes: int = 64 * 1024,
    pending_memory_bytes: int = 64 * 1024,
) -> Iterator[bytes]:
    """Yield legacy-compatible records while retaining only active context."""

    checked_int32(label_scale, "label_scale")
    if not 1 <= label_scale <= INT32_MAX:
        raise ValueError("label_scale must be a positive signed-int32 value")
    if max_record_bytes <= 0:
        raise ValueError("max_record_bytes must be positive")
    reader = DecodedSource(
        path,
        raw_chunk_bytes=raw_chunk_bytes,
        expected_identity=expected_identity,
        reject_tabs=reject_tabs,
    )
    history: deque[str] = deque(maxlen=3)
    pending: deque[_PendingBoundary] = deque()
    sentence_length = 0

    for unit in iter_normalized_units(
        reader,
        scratch_dir=scratch_dir,
        pending_memory_bytes=pending_memory_bytes,
    ):
        if unit == SEPARATOR:
            if sentence_length > 0:
                # The newest boundary is exactly the current sentence length.
                pending[-1].positive = True
            continue

        for boundary in pending:
            if len(boundary.right) < 3:
                boundary.right.append(unit)
        while pending and len(pending[0].right) == 3:
            boundary = pending.popleft()
            context = boundary.left + tuple(boundary.right)
            features = features_for_context(
                context, feature_contract  # type: ignore[arg-type]
            )
            label = label_scale if boundary.positive else -label_scale
            yield _legacy_line(
                label,
                features,
                max_record_bytes=max_record_bytes,
                validate_tsv=reject_tabs,
            )

        history.append(unit)
        sentence_length += 1
        padding = (INVALID_CONTEXT,) * (3 - len(history))
        left = padding + tuple(history)
        pending.append(_PendingBoundary(left=left))  # type: ignore[arg-type]

    while pending:
        # itertools.accumulate([len(the_only_chunk), ...]) always contains the
        # total sentence length.  Consequently the legacy implementation marks
        # the final boundary positive even when no separator follows it.
        if len(pending) == 1:
            pending[0].positive = True
        boundary = pending.popleft()
        right = tuple(boundary.right) + (INVALID_CONTEXT,) * (
            3 - len(boundary.right)
        )
        context = boundary.left + right
        features = features_for_context(
            context, feature_contract  # type: ignore[arg-type]
        )
        label = label_scale if boundary.positive else -label_scale
        yield _legacy_line(
            label,
            features,
            max_record_bytes=max_record_bytes,
            validate_tsv=reject_tabs,
        )


def encode_to_chunks(
    path: os.PathLike[str] | str,
    output_dir: os.PathLike[str] | str,
    *,
    label_scale: int,
    encoded_chunk_bytes: int,
    max_record_bytes: int,
    feature_contract: str = BUDOUX_LEGACY_V1,
    expected_identity: object | None = None,
    reject_tabs: bool = True,
    scratch_dir: os.PathLike[str] | str | None = None,
    raw_chunk_bytes: int = 64 * 1024,
    pending_memory_bytes: int = 64 * 1024,
) -> EncodingResult:
    """Encode a source into immutable target-sized record chunks."""

    reader_identity = expected_identity
    record_count = 0
    encoded_bytes = 0
    feature_occurrences = 0
    with ImmutableChunkWriter(
        output_dir,
        encoded_chunk_bytes,
        max_record_bytes,
        prefix="encoded",
    ) as writer:
        for raw in iter_encoded_records(
            path,
            label_scale=label_scale,
            max_record_bytes=max_record_bytes,
            feature_contract=feature_contract,
            expected_identity=reader_identity,
            reject_tabs=reject_tabs,
            scratch_dir=scratch_dir,
            raw_chunk_bytes=raw_chunk_bytes,
            pending_memory_bytes=pending_memory_bytes,
        ):
            writer.write(raw)
            record_count += 1
            encoded_bytes += len(raw)
            feature_occurrences += raw.count(b"\t")
        chunks = writer.close()
    # The iterator has independently revalidated the expected identity.  Scan
    # once more only when no expected identity was supplied so callers always
    # receive a concrete identity without coupling it to generator internals.
    identity = (
        expected_identity
        if isinstance(expected_identity, SourceIdentity)
        else scan_source(
            path,
            reject_tabs=reject_tabs,
            raw_chunk_bytes=raw_chunk_bytes,
            expected_identity=expected_identity,
        )
    )
    return EncodingResult(
        source_identity=identity,
        chunks=chunks,
        record_count=record_count,
        encoded_bytes=encoded_bytes,
        feature_occurrences=feature_occurrences,
    )


def encode_fixture_bytes(
    source: os.PathLike[str] | str,
    *,
    label_scale: int = 1,
    max_record_bytes: int = 1 << 20,
    feature_contract: str = BUDOUX_LEGACY_V1,
    reject_tabs: bool = True,
    scratch_dir: os.PathLike[str] | str | None = None,
    raw_chunk_bytes: int = 7,
) -> bytes:
    """Bounded test helper; production code uses :func:`encode_to_chunks`."""

    return b"".join(
        iter_encoded_records(
            source,
            label_scale=label_scale,
            max_record_bytes=max_record_bytes,
            feature_contract=feature_contract,
            reject_tabs=reject_tabs,
            scratch_dir=scratch_dir,
            raw_chunk_bytes=raw_chunk_bytes,
            pending_memory_bytes=16,
        )
    )
