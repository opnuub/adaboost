"""Canonical logical-event framing, verification, and score replay."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
from typing import Any, BinaryIO, NamedTuple

from .fsutil import (
    open_anchored_parent,
    open_or_create_anchored_parent,
    verify_anchored_directory,
    verify_named_object,
)
from .numerics import (
    MAX_UINT32,
    NumericalError,
    f32_add,
    f32_hex_le,
    from_f32_hex_le,
)


EVENT_SCHEMA_VERSION = 1
FRAME_SCHEMA_VERSION = 1
FRAME_CHAIN_SCHEMA_VERSION = 1
FRAME_CHAIN_ALGORITHM = "sha256-complete-lf-terminated-frame-v1"
PAYLOAD_CHECKSUM_ALGORITHM = "sha256-canonical-payload-bytes-v1"
ZERO_HASH = "0" * 64
MAX_EVENT_PAYLOAD_BYTES = 1 << 20

EVENT_PAYLOAD_KEYS = frozenset(
    {
        "schema_version",
        "previous_frame_sha256",
        "round",
        "selected_feature_id",
        "polarity",
        "score_f32_le",
        "weighted_error_f32_le",
        "normalization_factor_f32_le",
        "metric_report_sha256",
        "audit_report_sha256",
    }
)


def frame_chain_manifest() -> dict[str, object]:
    return {
        "schema_version": FRAME_CHAIN_SCHEMA_VERSION,
        "frame_schema_version": FRAME_SCHEMA_VERSION,
        "chain_algorithm": FRAME_CHAIN_ALGORITHM,
        "payload_checksum_algorithm": PAYLOAD_CHECKSUM_ALGORITHM,
        "genesis_previous_hash": ZERO_HASH,
    }


class EventIntegrityError(ValueError):
    """A malformed, noncanonical, truncated, or forked event stream."""


class EventLogState(NamedTuple):
    """Identity of a complete logical-event prefix."""

    offset: int
    last_hash: str
    count: int


@dataclass(frozen=True)
class ParsedEvent:
    payload: dict[str, Any]
    payload_bytes: bytes
    payload_hash: str
    frame_hash: str
    start_offset: int
    end_offset: int


def _reject_json_constant(token: str) -> None:
    raise EventIntegrityError(f"nonfinite JSON number is forbidden: {token}")


def _reject_duplicate_pairs(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EventIntegrityError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _is_lower_hash(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _strict_integer(
    value: object, name: str, minimum: int, maximum: int
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EventIntegrityError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise EventIntegrityError(
            f"{name} must be in [{minimum}, {maximum}]"
        )
    return value


def validate_event_payload(payload: Mapping[str, Any]) -> None:
    """Validate the complete fixed logical-event payload schema."""

    if not isinstance(payload, Mapping):
        raise EventIntegrityError("event payload must be an object")
    keys = frozenset(payload.keys())
    if keys != EVENT_PAYLOAD_KEYS:
        missing = sorted(EVENT_PAYLOAD_KEYS - keys)
        unknown = sorted(repr(key) for key in keys - EVENT_PAYLOAD_KEYS)
        raise EventIntegrityError(
            f"event payload keys differ; missing={missing}, unknown={unknown}"
        )
    if (
        isinstance(payload["schema_version"], bool)
        or not isinstance(payload["schema_version"], int)
        or payload["schema_version"] != EVENT_SCHEMA_VERSION
    ):
        raise EventIntegrityError("unsupported event schema version")
    if not _is_lower_hash(payload["previous_frame_sha256"]):
        raise EventIntegrityError(
            "previous frame hash must be 64 lowercase hex digits"
        )
    _strict_integer(payload["round"], "round", 1, (1 << 31) - 1)
    _strict_integer(
        payload["selected_feature_id"],
        "selected feature ID",
        0,
        MAX_UINT32,
    )
    if not isinstance(payload["polarity"], bool):
        raise EventIntegrityError("polarity must be Boolean")

    for key in (
        "score_f32_le",
        "weighted_error_f32_le",
        "normalization_factor_f32_le",
    ):
        try:
            from_f32_hex_le(payload[key])
        except NumericalError as error:
            raise EventIntegrityError(f"invalid {key}") from error
    weighted_error = from_f32_hex_le(payload["weighted_error_f32_le"])
    if not 0.0 <= weighted_error <= 0.5:
        raise EventIntegrityError("weighted error must be in [0, 0.5]")
    normalization = from_f32_hex_le(
        payload["normalization_factor_f32_le"]
    )
    if normalization <= 0.0:
        raise EventIntegrityError("normalization factor must be positive")

    for key in ("metric_report_sha256", "audit_report_sha256"):
        value = payload[key]
        if value is not None and not _is_lower_hash(value):
            raise EventIntegrityError(
                f"{key} must be null or 64 lowercase hex digits"
            )


def make_event_payload(
    *,
    previous_frame_sha256: str,
    round_number: int,
    selected_feature_id: int,
    polarity: bool,
    score: object,
    weighted_error: object,
    normalization_factor: object,
    metric_report_sha256: str | None = None,
    audit_report_sha256: str | None = None,
) -> dict[str, Any]:
    """Construct and validate one fixed-schema deterministic event payload."""

    payload: dict[str, Any] = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "previous_frame_sha256": previous_frame_sha256,
        "round": round_number,
        "selected_feature_id": selected_feature_id,
        "polarity": polarity,
        "score_f32_le": (
            score
            if isinstance(score, str)
            else f32_hex_le(score)
        ),
        "weighted_error_f32_le": (
            weighted_error
            if isinstance(weighted_error, str)
            else f32_hex_le(weighted_error)
        ),
        "normalization_factor_f32_le": (
            normalization_factor
            if isinstance(normalization_factor, str)
            else f32_hex_le(normalization_factor)
        ),
        "metric_report_sha256": metric_report_sha256,
        "audit_report_sha256": audit_report_sha256,
    }
    validate_event_payload(payload)
    return payload


def canonical_event_payload(payload: Mapping[str, Any]) -> bytes:
    """Return canonical compact sorted-key UTF-8 payload bytes."""

    validate_event_payload(payload)
    try:
        encoded = json.dumps(
            dict(payload),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as error:
        raise EventIntegrityError("event payload is not canonical JSON") from error
    if len(encoded) > MAX_EVENT_PAYLOAD_BYTES:
        raise EventIntegrityError("event payload exceeds configured frame limit")
    return encoded


canonical_payload = canonical_event_payload


def canonical_event_frame(payload: Mapping[str, Any]) -> bytes:
    """Frame one canonical payload with its exact payload SHA-256."""

    payload_bytes = canonical_event_payload(payload)
    payload_hash = hashlib.sha256(payload_bytes).hexdigest().encode("ascii")
    return (
        f"{len(payload_bytes):08x}".encode("ascii")
        + b"\t"
        + payload_bytes
        + b"\t"
        + payload_hash
        + b"\n"
    )


canonical_frame = canonical_event_frame
frame_event = canonical_event_frame


def payload_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_event_payload(payload)).hexdigest()


def frame_sha256(payload: Mapping[str, Any]) -> str:
    """Hash the exact complete LF-terminated canonical frame."""

    return hashlib.sha256(canonical_event_frame(payload)).hexdigest()


def _decode_payload(payload_bytes: bytes) -> dict[str, Any]:
    try:
        text = payload_bytes.decode("utf-8", errors="strict")
        payload = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except EventIntegrityError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EventIntegrityError("invalid event payload JSON") from error
    if not isinstance(payload, dict):
        raise EventIntegrityError("event payload must decode to an object")
    validate_event_payload(payload)
    if canonical_event_payload(payload) != payload_bytes:
        raise EventIntegrityError("event payload JSON is not canonical")
    return payload


def parse_event_frame(
    frame: bytes,
    *,
    expected_previous_hash: str | None = None,
    start_offset: int = 0,
) -> ParsedEvent:
    """Parse exactly one complete frame from an in-memory byte string."""

    if not isinstance(frame, bytes):
        raise EventIntegrityError("frame must be bytes")
    if len(frame) < 8 + 1 + 1 + 64 + 1:
        raise EventIntegrityError("event frame is truncated")
    header = frame[:8]
    if (
        any(byte not in b"0123456789abcdef" for byte in header)
        or frame[8:9] != b"\t"
    ):
        raise EventIntegrityError("invalid lowercase frame length header")
    payload_size = int(header, 16)
    if payload_size > MAX_EVENT_PAYLOAD_BYTES:
        raise EventIntegrityError("event payload exceeds configured frame limit")
    expected_size = 8 + 1 + payload_size + 1 + 64 + 1
    if len(frame) != expected_size:
        raise EventIntegrityError("event frame length does not match header")
    payload_start = 9
    payload_end = payload_start + payload_size
    if frame[payload_end : payload_end + 1] != b"\t":
        raise EventIntegrityError("event payload terminator is missing")
    encoded_hash = frame[payload_end + 1 : payload_end + 65]
    if (
        any(byte not in b"0123456789abcdef" for byte in encoded_hash)
        or frame[-1:] != b"\n"
    ):
        raise EventIntegrityError("invalid event hash or LF terminator")
    payload_bytes = frame[payload_start:payload_end]
    actual_hash = hashlib.sha256(payload_bytes).hexdigest()
    if encoded_hash.decode("ascii") != actual_hash:
        raise EventIntegrityError("event payload hash mismatch")
    payload = _decode_payload(payload_bytes)
    if (
        expected_previous_hash is not None
        and payload["previous_frame_sha256"] != expected_previous_hash
    ):
        raise EventIntegrityError("event frame hash chain mismatch")
    return ParsedEvent(
        payload=payload,
        payload_bytes=payload_bytes,
        payload_hash=actual_hash,
        frame_hash=hashlib.sha256(frame).hexdigest(),
        start_offset=start_offset,
        end_offset=start_offset + len(frame),
    )


parse_frame = parse_event_frame


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    pieces: list[bytes] = []
    remaining = size
    while remaining:
        piece = stream.read(remaining)
        if not piece:
            raise EventIntegrityError("event frame is truncated")
        pieces.append(piece)
        remaining -= len(piece)
    return b"".join(pieces)


def _read_one(
    stream: BinaryIO,
    *,
    offset: int,
    expected_previous_hash: str,
) -> ParsedEvent | None:
    header = stream.read(8)
    if header == b"":
        return None
    if len(header) != 8:
        raise EventIntegrityError("event length header is truncated")
    if any(byte not in b"0123456789abcdef" for byte in header):
        raise EventIntegrityError("invalid lowercase frame length header")
    separator = _read_exact(stream, 1)
    if separator != b"\t":
        raise EventIntegrityError("event length separator is missing")
    payload_size = int(header, 16)
    if payload_size > MAX_EVENT_PAYLOAD_BYTES:
        raise EventIntegrityError("event payload exceeds configured frame limit")
    remainder = _read_exact(stream, payload_size + 1 + 64 + 1)
    frame = header + separator + remainder
    return parse_event_frame(
        frame,
        expected_previous_hash=expected_previous_hash,
        start_offset=offset,
    )


class EventLog:
    """Append-only canonical logical-event log with cached prefix identity."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(os.path.abspath(path))
        self._state: EventLogState | None = None
        self._identity: tuple[int, int, int, int] | None = None

    @contextmanager
    def _bound_file(
        self,
        *,
        writable: bool,
        create: bool = False,
    ) -> Iterator[tuple[int, int, os.stat_result, bool]]:
        """Pin the event parent and named inode for one complete operation."""

        parent_fd: int | None = None
        descriptor: int | None = None
        created = False
        operation_started = False
        try:
            parent_fd = open_anchored_parent(self.path)
            flags = (
                os.O_RDWR if writable else os.O_RDONLY
            ) | getattr(os, "O_NOFOLLOW", 0) | getattr(
                os, "O_CLOEXEC", 0
            )
            try:
                descriptor = os.open(
                    self.path.name,
                    flags,
                    dir_fd=parent_fd,
                )
            except FileNotFoundError:
                if not create:
                    raise
                descriptor = os.open(
                    self.path.name,
                    flags | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=parent_fd,
                )
                created = True
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise EventIntegrityError(
                    "event log must be a nonsymlinked regular file"
                )
            observed = (
                int(info.st_dev),
                int(info.st_ino),
                int(info.st_size),
                int(info.st_mtime_ns),
            )
            if (
                self._identity is not None
                and observed != self._identity
            ):
                raise EventIntegrityError(
                    "event log changed after prefix verification"
                )
            verify_named_object(
                parent_fd,
                self.path.name,
                descriptor,
                description="event log",
            )
            verify_anchored_directory(
                self.path.parent,
                parent_fd,
                description="event-log parent",
            )
            operation_started = True
            yield descriptor, parent_fd, info, created
            operation_started = False
            verify_named_object(
                parent_fd,
                self.path.name,
                descriptor,
                description="event log",
            )
            verify_anchored_directory(
                self.path.parent,
                parent_fd,
                description="event-log parent",
            )
        except EventIntegrityError:
            raise
        except FileNotFoundError:
            raise
        except Exception as exc:
            if operation_started:
                raise
            raise EventIntegrityError(
                "event log path changed or is unsafe"
            ) from exc
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if parent_fd is not None:
                os.close(parent_fd)

    @staticmethod
    def _iter_stream(
        stream: BinaryIO,
        *,
        end_offset: int | None = None,
    ) -> Iterator[ParsedEvent]:
        previous = ZERO_HASH
        offset = 0
        while end_offset is None or offset < end_offset:
            parsed = _read_one(
                stream,
                offset=offset,
                expected_previous_hash=previous,
            )
            if parsed is None:
                break
            if end_offset is not None and parsed.end_offset > end_offset:
                raise EventIntegrityError(
                    "requested event offset is not a complete frame boundary"
                )
            yield parsed
            previous = parsed.frame_hash
            offset = parsed.end_offset
        if end_offset is not None and offset != end_offset:
            raise EventIntegrityError(
                "requested event offset is not a complete frame boundary"
            )
        if end_offset is None and stream.read(1) != b"":
            raise EventIntegrityError("unparsed bytes follow event prefix")

    def _iter_parsed(
        self, *, end_offset: int | None = None
    ) -> Iterator[ParsedEvent]:
        try:
            with self._bound_file(writable=False) as (
                descriptor,
                _,
                info,
                _,
            ):
                with os.fdopen(
                    os.dup(descriptor),
                    "rb",
                    buffering=0,
                ) as stream:
                    yield from self._iter_stream(
                        stream,
                        end_offset=end_offset,
                    )
                final = os.fstat(descriptor)
                if (
                    final.st_dev != info.st_dev
                    or final.st_ino != info.st_ino
                    or final.st_size != info.st_size
                    or final.st_mtime_ns != info.st_mtime_ns
                ):
                    raise EventIntegrityError(
                        "event log changed while it was verified"
                    )
                self._identity = (
                    int(final.st_dev),
                    int(final.st_ino),
                    int(final.st_size),
                    int(final.st_mtime_ns),
                )
        except FileNotFoundError:
            if end_offset not in (None, 0):
                raise EventIntegrityError(
                    "event prefix offset exceeds empty log"
                ) from None
            if self._identity is not None:
                raise EventIntegrityError(
                    "verified event log disappeared"
                ) from None
            return

    def verify(self) -> EventLogState:
        """Verify every complete frame and return the durable prefix state."""

        offset = 0
        last_hash = ZERO_HASH
        count = 0
        for parsed in self._iter_parsed():
            offset = parsed.end_offset
            last_hash = parsed.frame_hash
            count += 1
        state = EventLogState(offset, last_hash, count)
        self._state = state
        return state

    def append(self, payload: Mapping[str, Any]) -> EventLogState:
        """Append and fsync one chain-linked canonical frame."""

        if self._state is None:
            parent_fd = open_or_create_anchored_parent(self.path)
            os.close(parent_fd)
            state = self.verify()
        else:
            state = self._state

        linked_payload = dict(payload)
        supplied_previous = linked_payload.get("previous_frame_sha256")
        if supplied_previous is None:
            linked_payload["previous_frame_sha256"] = state.last_hash
        elif supplied_previous != state.last_hash:
            raise EventIntegrityError("new event does not extend verified prefix")
        frame = canonical_event_frame(linked_payload)
        new_hash = hashlib.sha256(frame).hexdigest()

        try:
            with self._bound_file(
                writable=True,
                create=True,
            ) as (descriptor, parent_fd, info, created):
                if info.st_size != state.offset:
                    raise EventIntegrityError(
                        "event log changed after prefix verification"
                    )
                os.lseek(descriptor, 0, os.SEEK_END)
                view = memoryview(frame)
                written = 0
                while written < len(view):
                    count = os.write(descriptor, view[written:])
                    if count <= 0:
                        raise OSError(
                            "short write while appending event frame"
                        )
                    written += count
                os.fsync(descriptor)
                final = os.fstat(descriptor)
                expected_size = state.offset + len(frame)
                if final.st_size != expected_size:
                    raise EventIntegrityError(
                        "event log size changed during append"
                    )
                if created:
                    os.fsync(parent_fd)
                self._identity = (
                    int(final.st_dev),
                    int(final.st_ino),
                    int(final.st_size),
                    int(final.st_mtime_ns),
                )
        except FileNotFoundError as exc:
            raise EventIntegrityError(
                "event-log parent is missing"
            ) from exc
        state = EventLogState(
            offset=state.offset + len(frame),
            last_hash=new_hash,
            count=state.count + 1,
        )
        self._state = state
        return state

    def truncate(self, offset: int) -> EventLogState:
        """Durably truncate only at a verified complete-frame prefix offset."""

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise EventIntegrityError("truncate offset must be nonnegative")
        if offset == 0:
            parent_fd = open_or_create_anchored_parent(self.path)
            os.close(parent_fd)
        try:
            with self._bound_file(
                writable=True,
                create=(offset == 0),
            ) as (descriptor, parent_fd, _, created):
                prefix_state = EventLogState(0, ZERO_HASH, 0)
                with os.fdopen(
                    os.dup(descriptor),
                    "rb",
                    buffering=0,
                ) as stream:
                    for parsed in self._iter_stream(
                        stream,
                        end_offset=offset,
                    ):
                        prefix_state = EventLogState(
                            parsed.end_offset,
                            parsed.frame_hash,
                            prefix_state.count + 1,
                        )
                os.ftruncate(descriptor, offset)
                os.fsync(descriptor)
                if created:
                    os.fsync(parent_fd)
                final = os.fstat(descriptor)
                if final.st_size != offset:
                    raise EventIntegrityError(
                        "event log size changed during truncation"
                    )
                self._identity = (
                    int(final.st_dev),
                    int(final.st_ino),
                    int(final.st_size),
                    int(final.st_mtime_ns),
                )
        except FileNotFoundError:
            if offset != 0:
                raise EventIntegrityError(
                    "cannot truncate missing event log"
                ) from None
            raise EventIntegrityError(
                "event-log parent is missing"
            ) from None
        self._state = prefix_state
        return prefix_state

    def iter_payloads(
        self, *, end_offset: int | None = None
    ) -> Iterator[dict[str, Any]]:
        """Yield verified payload dictionaries in chronological order."""

        for parsed in self._iter_parsed(end_offset=end_offset):
            yield parsed.payload


class ReplayScoreTable:
    """Bounded sparse on-disk hash table for cumulative float32 scores."""

    _MAGIC = b"BDSCORE1"
    _VERSION = 1
    _HEADER = struct.Struct("<8sI4xQQQ")
    _HEADER_SIZE = 64
    _RECORD = struct.Struct("<B3xIf")
    _INITIAL_CAPACITY = 16

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        create: bool = False,
        cache_bytes: int = 1024 * 1024,
        parent_fd: int | None = None,
    ) -> None:
        if type(cache_bytes) is not int or cache_bytes <= 0:
            raise EventIntegrityError(
                "score-table cache byte bound must be positive"
            )
        self.path = Path(os.path.abspath(path))
        self.cache_bytes = cache_bytes
        self._parent_fd: int | None = None
        self._fd: int | None = None
        self._table_offset = self._HEADER_SIZE
        self._capacity = self._INITIAL_CAPACITY
        self._count = 0
        try:
            if parent_fd is None:
                self._parent_fd = (
                    open_or_create_anchored_parent(self.path)
                    if create
                    else open_anchored_parent(self.path)
                )
            else:
                self._parent_fd = os.dup(parent_fd)
                parent_info = os.fstat(self._parent_fd)
                if not stat.S_ISDIR(parent_info.st_mode):
                    raise EventIntegrityError(
                        "score-table parent descriptor is not a directory"
                    )
                verify_anchored_directory(
                    self.path.parent,
                    self._parent_fd,
                    description="score-table parent",
                )
            flags = (
                os.O_RDWR
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            if create:
                flags |= os.O_CREAT | os.O_EXCL
            self._fd = os.open(
                self.path.name,
                flags,
                0o600,
                dir_fd=self._parent_fd,
            )
            info = os.fstat(self._fd)
            if not stat.S_ISREG(info.st_mode):
                raise EventIntegrityError(
                    "score table is not a regular file"
                )
            self._verify_binding()
            if create:
                os.fchmod(self._fd, 0o600)
                os.ftruncate(
                    self._fd,
                    self._HEADER_SIZE
                    + self._capacity * self._RECORD.size,
                )
                self._write_header()
                os.fsync(self._fd)
                os.fsync(self._parent_fd)
            else:
                self._read_header()
                self._validate_active_table()
        except BaseException as exc:
            try:
                self.close()
            except BaseException as close_error:
                exc.add_note(
                    "score-table constructor cleanup also failed: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            raise

    def __enter__(self) -> "ReplayScoreTable":
        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        if exception_type is not None:
            try:
                self.close()
            except BaseException as close_error:
                if exception is not None:
                    exception.add_note(
                        "score-table context cleanup also failed: "
                        f"{type(close_error).__name__}: {close_error}"
                    )
            return
        try:
            self.commit()
        except BaseException as exc:
            try:
                self.close()
            except BaseException as close_error:
                exc.add_note(
                    "score-table context cleanup also failed: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            raise
        else:
            self.close()

    @property
    def _descriptor(self) -> int:
        if self._fd is None:
            raise EventIntegrityError("score table is closed")
        return self._fd

    @property
    def _parent_descriptor(self) -> int:
        if self._parent_fd is None:
            raise EventIntegrityError("score-table parent is closed")
        return self._parent_fd

    def _verify_binding(self) -> None:
        try:
            verify_named_object(
                self._parent_descriptor,
                self.path.name,
                self._descriptor,
                description="score table",
            )
            verify_anchored_directory(
                self.path.parent,
                self._parent_descriptor,
                description="score-table parent",
            )
        except Exception as exc:
            raise EventIntegrityError(
                "score-table path changed or is unsafe"
            ) from exc

    @staticmethod
    def _write_all_at(descriptor: int, data: bytes, offset: int) -> None:
        view = memoryview(data)
        written = 0
        while written < len(view):
            count = os.pwrite(
                descriptor,
                view[written:],
                offset + written,
            )
            if count <= 0:
                raise OSError("short score-table write")
            written += count

    def _write_header(self) -> None:
        encoded = self._HEADER.pack(
            self._MAGIC,
            self._VERSION,
            self._table_offset,
            self._capacity,
            self._count,
        )
        self._write_all_at(
            self._descriptor,
            encoded + bytes(self._HEADER_SIZE - len(encoded)),
            0,
        )

    def _read_header(self) -> None:
        raw = os.pread(
            self._descriptor,
            self._HEADER_SIZE,
            0,
        )
        if len(raw) != self._HEADER_SIZE:
            raise EventIntegrityError("score-table header is truncated")
        try:
            magic, version, offset, capacity, count = self._HEADER.unpack(
                raw[: self._HEADER.size]
            )
        except struct.error as exc:
            raise EventIntegrityError("score-table header is invalid") from exc
        if (
            magic != self._MAGIC
            or version != self._VERSION
            or raw[self._HEADER.size :] != bytes(
                self._HEADER_SIZE - self._HEADER.size
            )
            or offset < self._HEADER_SIZE
            or capacity < self._INITIAL_CAPACITY
            or capacity & (capacity - 1)
            or count > capacity
            or offset + capacity * self._RECORD.size
            > os.fstat(self._descriptor).st_size
        ):
            raise EventIntegrityError("score-table header is invalid")
        self._table_offset = int(offset)
        self._capacity = int(capacity)
        self._count = int(count)

    def _record_offset(
        self,
        slot: int,
        *,
        table_offset: int | None = None,
    ) -> int:
        return (
            self._table_offset
            if table_offset is None
            else table_offset
        ) + slot * self._RECORD.size

    def _read_record(
        self,
        slot: int,
        *,
        table_offset: int | None = None,
    ) -> tuple[bool, int, float]:
        raw = os.pread(
            self._descriptor,
            self._RECORD.size,
            self._record_offset(slot, table_offset=table_offset),
        )
        if len(raw) != self._RECORD.size:
            raise EventIntegrityError("score-table record is truncated")
        occupied, feature_id, score = self._RECORD.unpack(raw)
        if occupied not in (0, 1):
            raise EventIntegrityError("score-table occupancy byte is invalid")
        if occupied == 0:
            if raw != bytes(self._RECORD.size):
                raise EventIntegrityError(
                    "empty score-table record is noncanonical"
                )
            return False, 0, 0.0
        if not math.isfinite(score):
            raise EventIntegrityError("score table contains nonfinite data")
        return True, int(feature_id), float(score)

    def _write_record(
        self,
        slot: int,
        feature_id: int,
        score: float,
        *,
        table_offset: int | None = None,
    ) -> None:
        self._write_all_at(
            self._descriptor,
            self._RECORD.pack(1, feature_id, score),
            self._record_offset(slot, table_offset=table_offset),
        )

    @staticmethod
    def _initial_slot(feature_id: int, capacity: int) -> int:
        return (feature_id * 2_654_435_761) & (capacity - 1)

    def _locate(
        self,
        feature_id: int,
        *,
        table_offset: int | None = None,
        capacity: int | None = None,
    ) -> tuple[int, bool, float]:
        active_capacity = self._capacity if capacity is None else capacity
        slot = self._initial_slot(feature_id, active_capacity)
        for _ in range(active_capacity):
            occupied, observed_id, score = self._read_record(
                slot,
                table_offset=table_offset,
            )
            if not occupied:
                return slot, False, 0.0
            if observed_id == feature_id:
                return slot, True, score
            slot = (slot + 1) & (active_capacity - 1)
        raise EventIntegrityError("score table has no empty hash slot")

    def _validate_active_table(self) -> None:
        observed_count = 0
        for slot in range(self._capacity):
            occupied, _, _ = self._read_record(slot)
            observed_count += int(occupied)
        if observed_count != self._count:
            raise EventIntegrityError("score-table item count is invalid")

    def _grow(self) -> None:
        old_offset = self._table_offset
        old_capacity = self._capacity
        new_capacity = old_capacity * 2
        new_offset = os.fstat(self._descriptor).st_size
        os.ftruncate(
            self._descriptor,
            new_offset + new_capacity * self._RECORD.size,
        )
        for old_slot in range(old_capacity):
            occupied, feature_id, score = self._read_record(
                old_slot,
                table_offset=old_offset,
            )
            if not occupied:
                continue
            new_slot, found, _ = self._locate(
                feature_id,
                table_offset=new_offset,
                capacity=new_capacity,
            )
            if found:
                raise EventIntegrityError(
                    "duplicate feature in score table"
                )
            self._write_record(
                new_slot,
                feature_id,
                score,
                table_offset=new_offset,
            )
        os.fsync(self._descriptor)
        self._table_offset = new_offset
        self._capacity = new_capacity
        self._write_header()
        os.fsync(self._descriptor)

    def add(self, feature_id: int, score: object) -> float:
        _strict_integer(feature_id, "feature ID", 0, MAX_UINT32)
        self._verify_binding()
        slot, found, current = self._locate(feature_id)
        if not found and (self._count + 1) * 10 > self._capacity * 7:
            self._grow()
            slot, found, current = self._locate(feature_id)
            if found:
                raise EventIntegrityError(
                    "score table changed while it was grown"
                )
        updated = f32_add(current, score)
        self._write_record(slot, feature_id, updated)
        if not found:
            self._count += 1
            self._write_header()
        self._verify_binding()
        return updated

    def get(self, feature_id: int) -> float:
        _strict_integer(feature_id, "feature ID", 0, MAX_UINT32)
        self._verify_binding()
        _, found, score = self._locate(feature_id)
        return score if found else 0.0

    def iter_scores(self) -> Iterator[tuple[int, float]]:
        self._verify_binding()
        # The chronological training path performs point operations only.
        # Sorted inspection remains memory-bounded by selecting the next ID
        # with a complete fixed-record scan.
        last_feature_id = -1
        for _ in range(self._count):
            selected_id: int | None = None
            selected_score = 0.0
            for slot in range(self._capacity):
                occupied, feature_id, score = self._read_record(slot)
                if (
                    occupied
                    and feature_id > last_feature_id
                    and (
                        selected_id is None
                        or feature_id < selected_id
                    )
                ):
                    selected_id = feature_id
                    selected_score = score
            if selected_id is None:
                raise EventIntegrityError(
                    "score-table ordering scan is incomplete"
                )
            yield selected_id, selected_score
            last_feature_id = selected_id
        self._verify_binding()

    def commit(self) -> None:
        self._verify_binding()
        os.fsync(self._descriptor)
        self._verify_binding()

    def close(self) -> None:
        descriptors = (
            ("score-table file descriptor", self._fd),
            ("score-table parent descriptor", self._parent_fd),
        )
        self._fd = None
        self._parent_fd = None
        failures: list[tuple[str, BaseException]] = []
        for label, descriptor in descriptors:
            if descriptor is None:
                continue
            try:
                os.close(descriptor)
            except BaseException as close_error:
                failures.append((label, close_error))
        if not failures:
            return
        first_label, first_error = failures[0]
        first_error.add_note(f"cleanup operation: {first_label}")
        for label, close_error in failures[1:]:
            first_error.add_note(
                f"{label} also failed: "
                f"{type(close_error).__name__}: {close_error}"
            )
        raise first_error


def replay_scores(
    events: EventLog | Iterable[Mapping[str, Any]],
    database_path: str | os.PathLike[str],
    *,
    cache_bytes: int = 1024 * 1024,
    parent_fd: int | None = None,
) -> ReplayScoreTable:
    """Replay raw score events into a newly created disk-backed table."""

    payloads = (
        events.iter_payloads() if isinstance(events, EventLog) else iter(events)
    )
    table = ReplayScoreTable(
        database_path,
        create=True,
        cache_bytes=cache_bytes,
        parent_fd=parent_fd,
    )
    try:
        for payload in payloads:
            validate_event_payload(payload)
            table.add(
                payload["selected_feature_id"],
                from_f32_hex_le(payload["score_f32_le"]),
            )
        table.commit()
        return table
    except BaseException as exc:
        try:
            table.close()
        except BaseException as close_error:
            exc.add_note(
                "score replay cleanup also failed: "
                f"{type(close_error).__name__}: {close_error}"
            )
        raise
