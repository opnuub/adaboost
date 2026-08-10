"""Legacy six-decimal weight events and exact BudouX model construction."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import stat
import sys
from typing import Any

from .events import EventLog, validate_event_payload
from .fsutil import (
    create_directory_at,
    open_or_create_anchored_parent,
    verify_anchored_directory,
    verify_named_object,
    write_all,
)
from .numerics import from_f32_hex_le


MODEL_SCHEMA_VERSION = 1
MAX_MODEL_SCALE = (1 << 31) - 1
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class ModelBuildError(ValueError):
    """Invalid feature metadata, legacy event text, or model scale."""


@dataclass(frozen=True)
class ModelBuildResult:
    event_count: int
    retained_value_count: int
    weights_sha256: str
    weights_size: int
    model_sha256: str
    model_size: int


def _validate_scale(model_scale: int) -> int:
    if (
        isinstance(model_scale, bool)
        or not isinstance(model_scale, int)
        or not 1 <= model_scale <= MAX_MODEL_SCALE
    ):
        raise ModelBuildError(
            f"model scale must be an integer in [1, {MAX_MODEL_SCALE}]"
        )
    return model_scale


def legacy_model_event_line(feature: str, score: object) -> str:
    """Format the distinct legacy model event for one logical round."""

    if not isinstance(feature, str) or not feature:
        raise ModelBuildError("feature must be a nonempty string")
    if "\t" in feature or "\n" in feature or "\r" in feature:
        raise ModelBuildError("feature cannot contain event delimiters")
    if ":" not in feature:
        raise ModelBuildError("feature must contain a group separator colon")
    try:
        numeric_score = float(score)
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelBuildError("feature score must be finite") from error
    if not math.isfinite(numeric_score):
        raise ModelBuildError("feature score must be finite")
    return feature + "\t" + format(numeric_score, ".6f") + "\n"


format_legacy_model_event = legacy_model_event_line


def _parse_legacy_line(line: str) -> tuple[str, str, float]:
    """Parse exactly the bytes that the historical builder consumes."""

    if not isinstance(line, str):
        raise ModelBuildError("legacy model event must be text")
    row = line.strip()
    if not row:
        raise ModelBuildError("legacy model event cannot be blank")
    columns = row.split("\t")
    if len(columns) != 2:
        raise ModelBuildError("legacy model event must contain one tab")
    feature = columns[0]
    try:
        feature_group, feature_content = feature.split(":", 1)
    except ValueError as error:
        raise ModelBuildError("feature must contain a group separator colon") from error
    if not feature_group:
        raise ModelBuildError("feature group cannot be empty")
    try:
        score = float(columns[1])
    except (TypeError, ValueError, OverflowError) as error:
        raise ModelBuildError("invalid six-decimal feature score") from error
    if not math.isfinite(score):
        raise ModelBuildError("six-decimal feature score must be finite")
    return feature_group, feature_content, score


def aggregate_model_event_lines(
    lines: Iterable[str],
) -> dict[str, dict[str, float]]:
    """Aggregate parsed six-decimal values in first-occurrence order."""

    aggregated: dict[str, dict[str, float]] = {}
    for line in lines:
        group, content, score = _parse_legacy_line(line)
        group_values = aggregated.setdefault(group, {})
        group_values.setdefault(content, 0.0)
        group_values[content] += score
        if not math.isfinite(group_values[content]):
            raise ModelBuildError("aggregated model score became nonfinite")
    return aggregated


aggregate_scores = aggregate_model_event_lines


def integer_model(
    aggregated_scores: Mapping[str, Mapping[str, float]],
    model_scale: int,
) -> dict[str, dict[str, int]]:
    """Scale with binary64 multiplication and truncate toward zero."""

    scale = _validate_scale(model_scale)
    result: dict[str, dict[str, int]] = {}
    for group, values in aggregated_scores.items():
        if not isinstance(group, str):
            raise ModelBuildError("model group must be text")
        for content, raw_score in values.items():
            if not isinstance(content, str):
                raise ModelBuildError("model feature value must be text")
            score = float(raw_score)
            if not math.isfinite(score):
                raise ModelBuildError("aggregated model score must be finite")
            # Python int(float) is the required truncation toward zero.
            scaled_score = int(score * scale)
            if scaled_score != 0:
                result.setdefault(group, {})
                result[group][content] = scaled_score
    return result


round_model = integer_model


def model_json_bytes(
    aggregated_scores: Mapping[str, Mapping[str, float]],
    model_scale: int,
) -> bytes:
    """Emit compact insertion-ordered UTF-8 JSON with no terminal newline."""

    model = integer_model(aggregated_scores, model_scale)
    try:
        return json.dumps(
            model,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as error:
        raise ModelBuildError("model cannot be encoded as UTF-8 JSON") from error


def build_model_from_weight_lines(
    lines: Iterable[str], model_scale: int
) -> bytes:
    return model_json_bytes(
        aggregate_model_event_lines(lines), model_scale
    )


def _resolve_feature(
    lookup: (
        Mapping[int, str]
        | Sequence[str]
        | Callable[[int], str]
    ),
    feature_id: int,
) -> str:
    try:
        if callable(lookup):
            feature = lookup(feature_id)
        else:
            feature = lookup[feature_id]
    except (KeyError, IndexError, TypeError) as error:
        raise ModelBuildError(
            f"no feature string for feature ID {feature_id}"
        ) from error
    if not isinstance(feature, str):
        raise ModelBuildError("feature lookup must return text")
    return feature


def _lexical_absolute(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _same_object(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev == right.st_dev
        and left.st_ino == right.st_ino
    )


@dataclass(slots=True)
class _ParentBinding:
    path: Path
    fd: int
    description: str

    def verify(self) -> None:
        verify_anchored_directory(
            self.path,
            self.fd,
            description=self.description,
        )

    def close(self) -> None:
        try:
            self.verify()
        finally:
            os.close(self.fd)


@dataclass(slots=True)
class _BoundTemporary:
    parent: _ParentBinding
    name: str
    fd: int
    description: str
    active_name: str | None

    def verify(self) -> None:
        if self.active_name is None:
            return
        verify_named_object(
            self.parent.fd,
            self.active_name,
            self.fd,
            description=self.description,
        )
        self.parent.verify()

    def close(self) -> None:
        os.close(self.fd)


@dataclass(slots=True)
class _BoundDestination:
    parent: _ParentBinding
    name: str
    fd: int
    description: str
    created: bool

    def verify(self) -> None:
        verify_named_object(
            self.parent.fd,
            self.name,
            self.fd,
            description=self.description,
        )
        self.parent.verify()

    def close(self) -> None:
        os.close(self.fd)


def _bind_destination_parent(
    destination: Path,
    *,
    description: str,
) -> _ParentBinding:
    try:
        descriptor = open_or_create_anchored_parent(
            destination,
            mode=0o700,
        )
        binding = _ParentBinding(
            destination.parent,
            descriptor,
            description,
        )
        binding.verify()
        return binding
    except Exception as exc:
        raise ModelBuildError(
            f"cannot safely bind {description}"
        ) from exc


def _create_bound_temporary(
    parent: _ParentBinding,
    *,
    destination_name: str,
    description: str,
) -> _BoundTemporary:
    for _ in range(32):
        name = (
            f".{destination_name}.tmp-"
            f"{secrets.token_hex(16)}"
        )
        try:
            descriptor = os.open(
                name,
                os.O_RDWR
                | os.O_CREAT
                | os.O_EXCL
                | _O_NOFOLLOW
                | _O_CLOEXEC,
                0o600,
                dir_fd=parent.fd,
            )
        except FileExistsError:
            continue
        except OSError as exc:
            raise ModelBuildError(
                f"cannot create {description}"
            ) from exc
        try:
            os.fchmod(descriptor, 0o600)
            binding = _BoundTemporary(
                parent,
                name,
                descriptor,
                description,
                name,
            )
            binding.verify()
            return binding
        except BaseException:
            os.close(descriptor)
            raise
    raise ModelBuildError(
        f"cannot allocate a unique {description}"
    )


def _remove_exact_named_file(
    parent: _ParentBinding,
    name: str,
    descriptor: int,
    *,
    description: str,
    missing_ok: bool,
) -> bool:
    try:
        named = os.stat(
            name,
            dir_fd=parent.fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        if missing_ok:
            return False
        raise ModelBuildError(f"{description} disappeared") from None
    opened = os.fstat(descriptor)
    if (
        stat.S_ISLNK(named.st_mode)
        or not stat.S_ISREG(named.st_mode)
        or not _same_object(named, opened)
    ):
        raise ModelBuildError(
            f"{description} changed before cleanup"
        )
    verify_named_object(
        parent.fd,
        name,
        descriptor,
        description=description,
    )
    os.unlink(name, dir_fd=parent.fd)
    os.fsync(parent.fd)
    parent.verify()
    return True


def _open_existing_destination(
    parent: _ParentBinding,
    name: str,
    *,
    description: str,
) -> int | None:
    parent.verify()
    try:
        before = os.stat(
            name,
            dir_fd=parent.fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ModelBuildError(
            f"{description} is not a nonsymlinked regular file"
        )
    descriptor: int | None = None
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent.fd,
        )
        opened = os.fstat(descriptor)
        after = os.stat(
            name,
            dir_fd=parent.fd,
            follow_symlinks=False,
        )
        if (
            not _same_object(before, opened)
            or not _same_object(opened, after)
        ):
            raise ModelBuildError(
                f"{description} changed while it was opened"
            )
        verify_named_object(
            parent.fd,
            name,
            descriptor,
            description=description,
        )
        parent.verify()
        result = descriptor
        descriptor = None
        return result
    except OSError as exc:
        raise ModelBuildError(
            f"cannot safely open {description}"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _files_equal(
    left_fd: int,
    right_fd: int,
    *,
    chunk_bytes: int = 1024 * 1024,
) -> bool:
    left_info = os.fstat(left_fd)
    right_info = os.fstat(right_fd)
    if left_info.st_size != right_info.st_size:
        return False
    offset = 0
    while offset < left_info.st_size:
        width = min(chunk_bytes, left_info.st_size - offset)
        left = os.pread(left_fd, width, offset)
        right = os.pread(right_fd, width, offset)
        if len(left) != width or len(right) != width:
            raise ModelBuildError(
                "short read while comparing model publication"
            )
        if left != right:
            return False
        offset += width
    return True


def _publish_or_accept_exact(
    temporary: _BoundTemporary,
    destination: Path,
    *,
    description: str,
) -> _BoundDestination:
    if (
        destination.parent != temporary.parent.path
        or destination.name in {"", ".", ".."}
    ):
        raise ModelBuildError(
            f"{description} publication target changed"
        )
    temporary.verify()
    try:
        os.link(
            temporary.active_name,
            destination.name,
            src_dir_fd=temporary.parent.fd,
            dst_dir_fd=temporary.parent.fd,
            follow_symlinks=False,
        )
    except FileExistsError:
        existing_fd = _open_existing_destination(
            temporary.parent,
            destination.name,
            description=description,
        )
        if existing_fd is None:
            raise ModelBuildError(
                f"{description} appeared and disappeared during publication"
            )
        try:
            if not _files_equal(temporary.fd, existing_fd):
                raise ModelBuildError(
                    f"existing {description} disagrees with rebuilt bytes"
                )
            verify_named_object(
                temporary.parent.fd,
                destination.name,
                existing_fd,
                description=description,
            )
            _remove_exact_named_file(
                temporary.parent,
                temporary.active_name,
                temporary.fd,
                description=temporary.description,
                missing_ok=False,
            )
            temporary.active_name = None
            return _BoundDestination(
                temporary.parent,
                destination.name,
                existing_fd,
                description,
                False,
            )
        except BaseException:
            os.close(existing_fd)
            raise
    except OSError as exc:
        raise ModelBuildError(
            f"cannot publish {description}"
        ) from exc

    try:
        verify_named_object(
            temporary.parent.fd,
            destination.name,
            temporary.fd,
            description=description,
        )
        temporary.parent.verify()
        os.fsync(temporary.parent.fd)
        _remove_exact_named_file(
            temporary.parent,
            temporary.active_name,
            temporary.fd,
            description=temporary.description,
            missing_ok=False,
        )
        temporary.active_name = None
        destination_fd = os.dup(temporary.fd)
        result = _BoundDestination(
            temporary.parent,
            destination.name,
            destination_fd,
            description,
            True,
        )
        result.verify()
        return result
    except BaseException:
        try:
            _remove_exact_named_file(
                temporary.parent,
                destination.name,
                temporary.fd,
                description=description,
                missing_ok=True,
            )
        except BaseException:
            pass
        raise


class _FDWriter:
    def __init__(self, descriptor: int) -> None:
        self.descriptor = descriptor

    def write(self, data: bytes) -> int:
        write_all(self.descriptor, data)
        return len(data)


@dataclass(slots=True)
class _AggregateWorkspace:
    outer_parent: _ParentBinding
    directory: _ParentBinding
    name: str
    database_name: str
    database_fd: int
    closed: bool = False

    @property
    def database_path(self) -> Path:
        return self.directory.path / self.database_name

    def verify(self) -> None:
        if self.closed:
            raise ModelBuildError(
                "aggregate workspace is already closed"
            )
        verify_named_object(
            self.outer_parent.fd,
            self.name,
            self.directory.fd,
            description="model aggregate workspace",
        )
        self.outer_parent.verify()
        self.directory.verify()
        verify_named_object(
            self.directory.fd,
            self.database_name,
            self.database_fd,
            description="model aggregate database",
        )

    def cleanup(self) -> None:
        if self.closed:
            return
        try:
            _remove_exact_named_file(
                self.directory,
                self.database_name,
                self.database_fd,
                description="model aggregate database",
                missing_ok=False,
            )
            with os.scandir(self.directory.fd) as entries:
                unexpected = [entry.name for entry in entries]
            if unexpected:
                raise ModelBuildError(
                    "aggregate workspace contains unexpected files"
                )
            verify_named_object(
                self.outer_parent.fd,
                self.name,
                self.directory.fd,
                description="model aggregate workspace",
            )
            self.outer_parent.verify()
            os.rmdir(
                self.name,
                dir_fd=self.outer_parent.fd,
            )
            os.fsync(self.outer_parent.fd)
            self.outer_parent.verify()
        finally:
            os.close(self.database_fd)
            os.close(self.directory.fd)
            self.closed = True


def _create_aggregate_workspace(
    parent: _ParentBinding,
) -> _AggregateWorkspace:
    parent.verify()
    directory_fd: int | None = None
    name = ""
    for _ in range(32):
        name = f".model-aggregate-{secrets.token_hex(16)}"
        try:
            directory_fd = create_directory_at(
                parent.fd,
                name,
                mode=0o700,
            )
        except FileExistsError:
            continue
        except Exception as exc:
            raise ModelBuildError(
                "cannot create model aggregate workspace"
            ) from exc
        break
    if directory_fd is None:
        raise ModelBuildError(
            "cannot allocate a unique model aggregate workspace"
        )
    directory = _ParentBinding(
        parent.path / name,
        directory_fd,
        "model aggregate workspace",
    )
    database_fd: int | None = None
    try:
        directory.verify()
        database_name = "aggregate.sqlite"
        database_fd = os.open(
            database_name,
            os.O_RDWR
            | os.O_CREAT
            | os.O_EXCL
            | _O_NOFOLLOW
            | _O_CLOEXEC,
            0o600,
            dir_fd=directory.fd,
        )
        os.fchmod(database_fd, 0o600)
        result = _AggregateWorkspace(
            parent,
            directory,
            name,
            database_name,
            database_fd,
        )
        result.verify()
        database_fd = None
        return result
    except BaseException:
        if database_fd is not None:
            os.close(database_fd)
        try:
            verify_named_object(
                parent.fd,
                name,
                directory.fd,
                description="model aggregate workspace",
            )
            with os.scandir(directory.fd) as entries:
                empty = next(entries, None) is None
            if empty:
                os.rmdir(name, dir_fd=parent.fd)
                os.fsync(parent.fd)
        except BaseException:
            pass
        os.close(directory.fd)
        raise


class _DiskModelAggregator:
    """Sparse ordered binary64 aggregation with a bounded SQLite cache."""

    def __init__(
        self,
        workspace: _AggregateWorkspace,
        *,
        cache_bytes: int = 1024 * 1024,
    ) -> None:
        if type(cache_bytes) is not int or cache_bytes <= 0:
            raise ModelBuildError("model cache byte bound must be positive")
        self.workspace = workspace
        self.connection: sqlite3.Connection | None = None
        try:
            workspace.verify()
            uri = workspace.database_path.as_uri() + "?mode=rw"
            self.connection = sqlite3.connect(uri, uri=True)
            # No SQL is issued until the path-based SQLite open has been
            # proven to identify the descriptor-created database.
            workspace.verify()
            journal_mode = self.connection.execute(
                "PRAGMA journal_mode=OFF"
            ).fetchone()
            if journal_mode != ("off",):
                raise ModelBuildError(
                    "aggregate database could not disable path sidecars"
                )
            self.connection.execute("PRAGMA synchronous=OFF")
            self.connection.execute("PRAGMA temp_store=FILE")
            self.connection.execute("PRAGMA locking_mode=EXCLUSIVE")
            # A negative cache_size is KiB rather than pages.
            cache_kib = max(1, cache_bytes // 1024)
            self.connection.execute(f"PRAGMA cache_size=-{cache_kib}")
            self.connection.execute(
                "CREATE TABLE groups_table ("
                "group_key TEXT PRIMARY KEY NOT NULL,"
                "first_ordinal INTEGER UNIQUE NOT NULL"
                ") WITHOUT ROWID"
            )
            self.connection.execute(
                "CREATE TABLE values_table ("
                "group_key TEXT NOT NULL,"
                "content_key TEXT NOT NULL,"
                "first_ordinal INTEGER NOT NULL,"
                "score REAL NOT NULL,"
                "PRIMARY KEY(group_key, content_key)"
                ") WITHOUT ROWID"
            )
            self.connection.execute(
                "CREATE INDEX values_order "
                "ON values_table(group_key, first_ordinal)"
            )
            workspace.verify()
        except BaseException:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            raise

    def _connection(self) -> sqlite3.Connection:
        if self.connection is None:
            raise ModelBuildError("aggregate database is closed")
        return self.connection

    def add(
        self,
        group: str,
        content: str,
        parsed_score: float,
        ordinal: int,
    ) -> None:
        connection = self._connection()
        connection.execute(
            "INSERT OR IGNORE INTO groups_table(group_key, first_ordinal)"
            " VALUES (?, ?)",
            (group, ordinal),
        )
        current = connection.execute(
            "SELECT score FROM values_table "
            "WHERE group_key = ? AND content_key = ?",
            (group, content),
        ).fetchone()
        if current is None:
            updated = parsed_score
            connection.execute(
                "INSERT INTO values_table("
                "group_key, content_key, first_ordinal, score"
                ") VALUES (?, ?, ?, ?)",
                (group, content, ordinal, updated),
            )
        else:
            # Fetching SQLite REAL returns the exact stored binary64, so this is
            # one chronological Python-float addition per six-decimal event.
            updated = float(current[0]) + parsed_score
            if not math.isfinite(updated):
                raise ModelBuildError("aggregated model score became nonfinite")
            connection.execute(
                "UPDATE values_table SET score = ? "
                "WHERE group_key = ? AND content_key = ?",
                (updated, group, content),
            )

    def commit(self) -> None:
        self.workspace.verify()
        self._connection().commit()
        self.workspace.verify()

    def iter_groups(self):
        return self._connection().execute(
            "SELECT group_key FROM groups_table ORDER BY first_ordinal"
        )

    def iter_values(self, group: str):
        return self._connection().execute(
            "SELECT content_key, score FROM values_table "
            "WHERE group_key = ? ORDER BY first_ordinal",
            (group,),
        )

    def close(self) -> None:
        if self.connection is None:
            return
        try:
            self.workspace.verify()
        finally:
            self.connection.close()
            self.connection = None
        self.workspace.verify()


def _json_string_bytes(value: str) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as error:
        raise ModelBuildError("model key cannot be encoded as UTF-8 JSON") from error


def _stream_disk_model(
    aggregator: _DiskModelAggregator,
    destination_file,
    model_scale: int,
) -> tuple[str, int, int]:
    """Stream compact JSON in first-occurrence order from disk."""

    digest = hashlib.sha256()
    size = 0
    retained = 0

    def write(data: bytes) -> None:
        nonlocal size
        destination_file.write(data)
        digest.update(data)
        size += len(data)

    write(b"{")
    first_group = True
    for (group,) in aggregator.iter_groups():
        first_value = True
        group_started = False
        for content, raw_score in aggregator.iter_values(group):
            score = float(raw_score)
            if not math.isfinite(score):
                raise ModelBuildError("aggregated model score must be finite")
            scaled_score = int(score * model_scale)
            if scaled_score == 0:
                continue
            if not group_started:
                if not first_group:
                    write(b",")
                write(_json_string_bytes(group))
                write(b":{")
                group_started = True
                first_group = False
            if not first_value:
                write(b",")
            write(_json_string_bytes(content))
            write(b":")
            write(str(scaled_score).encode("ascii"))
            first_value = False
            retained += 1
        if group_started:
            write(b"}")
    write(b"}")
    return digest.hexdigest(), size, retained


def build_weights_and_model(
    events: EventLog | Iterable[Mapping[str, Any]],
    feature_lookup: (
        Mapping[int, str]
        | Sequence[str]
        | Callable[[int], str]
    ),
    model_scale: int,
    weights_path: str | os.PathLike[str],
    model_path: str | os.PathLike[str],
    *,
    cache_bytes: int = 1024 * 1024,
) -> ModelBuildResult:
    """Build weights text and model bytes from chronological logical events.

    Every event is first converted to its own six-decimal text line.  Only that
    parsed line contributes to the model aggregation; raw scores are never
    aggregated before formatting.
    """

    _validate_scale(model_scale)
    weights_destination = _lexical_absolute(weights_path)
    model_destination = _lexical_absolute(model_path)
    if weights_destination == model_destination:
        raise ModelBuildError("weights and model paths must differ")
    payloads = (
        events.iter_payloads() if isinstance(events, EventLog) else iter(events)
    )

    weights_parent: _ParentBinding | None = None
    model_parent: _ParentBinding | None = None
    weights_temporary: _BoundTemporary | None = None
    model_temporary: _BoundTemporary | None = None
    workspace: _AggregateWorkspace | None = None
    aggregator: _DiskModelAggregator | None = None
    destinations: list[_BoundDestination] = []
    completed = False

    weights_hash = hashlib.sha256()
    weights_size = 0
    event_count = 0
    model_hash = ""
    model_size = 0
    retained_value_count = 0
    try:
        weights_parent = _bind_destination_parent(
            weights_destination,
            description="weights publication parent",
        )
        model_parent = _bind_destination_parent(
            model_destination,
            description="model publication parent",
        )
        if (
            weights_destination.name == model_destination.name
            and _same_object(
                os.fstat(weights_parent.fd),
                os.fstat(model_parent.fd),
            )
        ):
            raise ModelBuildError("weights and model paths must differ")
        weights_temporary = _create_bound_temporary(
            weights_parent,
            destination_name=weights_destination.name,
            description="temporary weights file",
        )
        workspace = _create_aggregate_workspace(model_parent)
        aggregator = _DiskModelAggregator(
            workspace,
            cache_bytes=cache_bytes,
        )
        weights_writer = _FDWriter(weights_temporary.fd)
        for payload in payloads:
            validate_event_payload(payload)
            feature_id = payload["selected_feature_id"]
            feature = _resolve_feature(feature_lookup, feature_id)
            score = from_f32_hex_le(payload["score_f32_le"])
            line = legacy_model_event_line(feature, score)
            encoded_line = line.encode("utf-8")
            weights_writer.write(encoded_line)
            weights_hash.update(encoded_line)
            weights_size += len(encoded_line)
            event_count += 1

            group, content, parsed_score = _parse_legacy_line(line)
            aggregator.add(
                group,
                content,
                parsed_score,
                event_count - 1,
            )
        os.fsync(weights_temporary.fd)
        if os.fstat(weights_temporary.fd).st_size != weights_size:
            raise ModelBuildError(
                "temporary weights byte size changed"
            )
        weights_temporary.verify()
        aggregator.commit()
        model_temporary = _create_bound_temporary(
            model_parent,
            destination_name=model_destination.name,
            description="temporary model file",
        )
        (
            model_hash,
            model_size,
            retained_value_count,
        ) = _stream_disk_model(
            aggregator,
            _FDWriter(model_temporary.fd),
            model_scale,
        )
        os.fsync(model_temporary.fd)
        if os.fstat(model_temporary.fd).st_size != model_size:
            raise ModelBuildError(
                "temporary model byte size changed"
            )
        model_temporary.verify()

        aggregator.close()
        aggregator = None
        workspace.cleanup()
        workspace = None

        destinations.append(
            _publish_or_accept_exact(
                weights_temporary,
                weights_destination,
                description="weights file",
            )
        )
        destinations.append(
            _publish_or_accept_exact(
                model_temporary,
                model_destination,
                description="model file",
            )
        )
        for destination in destinations:
            destination.verify()
        completed = True
        return ModelBuildResult(
            event_count=event_count,
            retained_value_count=retained_value_count,
            weights_sha256=weights_hash.hexdigest(),
            weights_size=weights_size,
            model_sha256=model_hash,
            model_size=model_size,
        )
    finally:
        active_exception = sys.exc_info()[0] is not None
        cleanup_error: BaseException | None = None

        def remember_cleanup_error(error: BaseException) -> None:
            nonlocal cleanup_error
            if cleanup_error is None:
                cleanup_error = error

        if aggregator is not None:
            try:
                aggregator.close()
            except BaseException as exc:
                remember_cleanup_error(exc)
        if workspace is not None:
            try:
                workspace.cleanup()
            except BaseException as exc:
                remember_cleanup_error(exc)
        if not completed:
            for destination in reversed(destinations):
                if not destination.created:
                    continue
                try:
                    _remove_exact_named_file(
                        destination.parent,
                        destination.name,
                        destination.fd,
                        description=destination.description,
                        missing_ok=True,
                    )
                except BaseException as exc:
                    remember_cleanup_error(exc)
        for temporary in (
            model_temporary,
            weights_temporary,
        ):
            if temporary is None or temporary.active_name is None:
                continue
            try:
                _remove_exact_named_file(
                    temporary.parent,
                    temporary.active_name,
                    temporary.fd,
                    description=temporary.description,
                    missing_ok=True,
                )
                temporary.active_name = None
            except BaseException as exc:
                remember_cleanup_error(exc)
        for destination in destinations:
            try:
                destination.close()
            except BaseException as exc:
                remember_cleanup_error(exc)
        for temporary in (
            model_temporary,
            weights_temporary,
        ):
            if temporary is None:
                continue
            try:
                temporary.close()
            except BaseException as exc:
                remember_cleanup_error(exc)
        for parent in (model_parent, weights_parent):
            if parent is None:
                continue
            try:
                parent.close()
            except BaseException as exc:
                remember_cleanup_error(exc)
        if cleanup_error is not None and not active_exception:
            raise cleanup_error
