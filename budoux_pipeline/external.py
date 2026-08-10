"""Bounded external preparation algorithms.

The sort/merge helpers retain only a configured run buffer plus a bounded
merge fan-in.  Durable candidate records are always reparsed before they can
affect masses or counts.
"""

from __future__ import annotations

import contextlib
import heapq
import math
import os
import shutil
import sqlite3
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

from .records import (
    UINT32_MAX,
    ChunkInfo,
    ImmutableChunkWriter,
    checked_uint32,
    checked_uint64,
    checked_uint128,
    iter_records,
    uint128_from_le,
    uint128_to_le,
)
from .storage import (
    CatalogueInfo,
    GroupFileInfo,
    GroupRecord,
    iter_catalogue,
    write_catalogue,
    write_group_file,
)

_U64 = struct.Struct("<Q")
_CONFLICT_TAIL = struct.Struct("<iQ")
_SELECTION = struct.Struct("<Q")
_FEATURE_TAIL = struct.Struct("<Q")
_MAPPED_TAIL = struct.Struct("<Q")
_GROUP_PREFIX = struct.Struct("<iQQ")


class ExternalPreparationError(ValueError):
    """An external preparation pass encountered corrupt or unsafe state."""


def _legacy_training_features(raw: bytes) -> tuple[str, ...]:
    """Apply the legacy trainer's ``row.strip().split("\\t")`` view.

    Conflict processing intentionally preserves the exact encoded feature
    strings, but legacy catalogue assignment and COO mapping strip the complete
    line.  That distinction matters when the last feature value ends in Unicode
    whitespace.
    """

    text = raw.decode("utf-8", errors="strict").strip()
    columns = text.split("\t")
    if len(columns) < 2:
        raise ExternalPreparationError(
            "legacy training view lost every feature token"
        )
    features = tuple(columns[1:])
    if len(features) != len(set(features)):
        raise ExternalPreparationError(
            "duplicate feature string in legacy training view"
        )
    return features


@dataclass(frozen=True, slots=True)
class ConflictResult:
    chunks: tuple[ChunkInfo, ...]
    input_records: int
    retained_records: int
    discarded_records: int
    conflicting_keys: int
    resolved_keys: int
    unresolved_keys: int
    output_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "input_records": self.input_records,
            "retained_records": self.retained_records,
            "discarded_records": self.discarded_records,
            "conflicting_keys": self.conflicting_keys,
            "resolved_keys": self.resolved_keys,
            "unresolved_keys": self.unresolved_keys,
            "output_bytes": self.output_bytes,
        }


@dataclass(frozen=True, slots=True)
class CatalogueBuildResult:
    catalogue: CatalogueInfo
    input_records: int
    feature_occurrences: int
    distinct_features: int
    retained_features: int
    feature_threshold: int

    def to_dict(self) -> dict[str, object]:
        return {
            "catalogue": self.catalogue.to_dict(),
            "input_records": self.input_records,
            "feature_occurrences": self.feature_occurrences,
            "distinct_features": self.distinct_features,
            "retained_features": self.retained_features,
            "feature_threshold": self.feature_threshold,
        }


@dataclass(frozen=True, slots=True)
class GroupingResult:
    groups: GroupFileInfo
    input_records: int
    mapped_feature_occurrences: int

    def to_dict(self) -> dict[str, object]:
        return {
            "groups": self.groups.to_dict(),
            "input_records": self.input_records,
            "mapped_feature_occurrences": self.mapped_feature_occurrences,
        }


def _write_framed(stream, payload: bytes) -> None:
    checked_uint64(len(payload), "external-sort payload length")
    stream.write(_U64.pack(len(payload)))
    stream.write(payload)


def _read_framed(stream) -> bytes | None:
    length_bytes = stream.read(_U64.size)
    if not length_bytes:
        return None
    if len(length_bytes) != _U64.size:
        raise ExternalPreparationError("truncated external-sort frame")
    length = _U64.unpack(length_bytes)[0]
    payload = stream.read(length)
    if len(payload) != length:
        raise ExternalPreparationError("truncated external-sort payload")
    return payload


def _write_run(
    path: Path,
    values: list[bytes],
    key: Callable[[bytes], object],
) -> None:
    values.sort(key=key)
    with path.open("xb", buffering=0) as stream:
        for payload in values:
            _write_framed(stream, payload)
        stream.flush()
        os.fsync(stream.fileno())


def _merge_run_group(
    paths: Sequence[Path],
    output: Path,
    key: Callable[[bytes], object],
) -> None:
    streams = [path.open("rb", buffering=0) for path in paths]
    heap: list[tuple[object, int, bytes]] = []
    try:
        for index, stream in enumerate(streams):
            payload = _read_framed(stream)
            if payload is not None:
                heapq.heappush(heap, (key(payload), index, payload))
        with output.open("xb", buffering=0) as destination:
            while heap:
                _, source_index, payload = heapq.heappop(heap)
                _write_framed(destination, payload)
                replacement = _read_framed(streams[source_index])
                if replacement is not None:
                    heapq.heappush(
                        heap, (key(replacement), source_index, replacement)
                    )
            destination.flush()
            os.fsync(destination.fileno())
    finally:
        for stream in streams:
            stream.close()


def _reduce_runs(
    paths: list[Path],
    directory: Path,
    key: Callable[[bytes], object],
    *,
    fan_in: int = 16,
) -> list[Path]:
    generation = 0
    while len(paths) > fan_in:
        merged: list[Path] = []
        for group_index, start in enumerate(range(0, len(paths), fan_in)):
            group = paths[start : start + fan_in]
            path = directory / (
                f"merge-{generation:04d}-{group_index:08d}.run"
            )
            _merge_run_group(group, path, key)
            for old in group:
                old.unlink()
            merged.append(path)
        paths = merged
        generation += 1
    return paths


def _iter_merged(
    paths: Sequence[Path],
    key: Callable[[bytes], object],
) -> Iterator[bytes]:
    streams = [path.open("rb", buffering=0) for path in paths]
    heap: list[tuple[object, int, bytes]] = []
    try:
        for index, stream in enumerate(streams):
            payload = _read_framed(stream)
            if payload is not None:
                heapq.heappush(heap, (key(payload), index, payload))
        while heap:
            _, source_index, payload = heapq.heappop(heap)
            yield payload
            replacement = _read_framed(streams[source_index])
            if replacement is not None:
                heapq.heappush(
                    heap, (key(replacement), source_index, replacement)
                )
    finally:
        for stream in streams:
            stream.close()


@contextlib.contextmanager
def _sorted_payloads(
    payloads: Iterable[bytes],
    key: Callable[[bytes], object],
    *,
    scratch_dir: os.PathLike[str] | str,
    memory_bytes: int,
    max_item_bytes: int,
    prefix: str,
) -> Iterator[Iterator[bytes]]:
    checked_uint64(memory_bytes, "external-sort memory bytes")
    checked_uint64(max_item_bytes, "external-sort max item bytes")
    if memory_bytes == 0 or max_item_bytes == 0:
        raise ValueError("external-sort byte budgets must be positive")
    directory = Path(tempfile.mkdtemp(
        prefix=prefix, dir=Path(scratch_dir)
    ))
    runs: list[Path] = []
    values: list[bytes] = []
    buffered = 0
    try:
        for payload in payloads:
            if len(payload) > max_item_bytes:
                raise ExternalPreparationError(
                    "external-sort item exceeds its declared maximum"
                )
            framed_size = _U64.size + len(payload)
            if values and buffered + framed_size > memory_bytes:
                path = directory / f"run-{len(runs):08d}.bin"
                _write_run(path, values, key)
                runs.append(path)
                values = []
                buffered = 0
            values.append(payload)
            buffered += framed_size
        if values:
            path = directory / f"run-{len(runs):08d}.bin"
            _write_run(path, values, key)
            runs.append(path)
        runs = _reduce_runs(runs, directory, key)
        yield _iter_merged(runs, key)
    finally:
        shutil.rmtree(directory)


def _conflict_payload(key: bytes, label: int, ordinal: int) -> bytes:
    return _U64.pack(len(key)) + key + _CONFLICT_TAIL.pack(label, ordinal)


def _decode_conflict(payload: bytes) -> tuple[bytes, int, int]:
    if len(payload) < _U64.size + _CONFLICT_TAIL.size:
        raise ExternalPreparationError("truncated conflict payload")
    key_length = _U64.unpack_from(payload, 0)[0]
    expected = _U64.size + key_length + _CONFLICT_TAIL.size
    if len(payload) != expected:
        raise ExternalPreparationError("invalid conflict payload length")
    start = _U64.size
    label, ordinal = _CONFLICT_TAIL.unpack_from(payload, start + key_length)
    return payload[start : start + key_length], label, ordinal


def _conflict_key(payload: bytes) -> tuple[bytes, int]:
    key, _, ordinal = _decode_conflict(payload)
    return key, ordinal


def resolve_conflicts(
    input_paths: Sequence[os.PathLike[str] | str],
    output_dir: os.PathLike[str] | str,
    *,
    threshold: float,
    chunk_target_bytes: int,
    max_record_bytes: int,
    scratch_dir: os.PathLike[str] | str,
    sort_memory_bytes: int,
) -> ConflictResult:
    """Resolve exact feature-multiset conflicts and preserve retained bytes/order."""

    if not math.isfinite(threshold) or not 0.5 <= threshold <= 1.0:
        raise ValueError("conflict threshold must be finite and in [0.5, 1.0]")
    paths = tuple(Path(path) for path in input_paths)
    counters = {
        "input": 0,
        "conflicts": 0,
        "resolved": 0,
        "unresolved": 0,
    }

    def summaries() -> Iterator[bytes]:
        for envelope in iter_records(paths, max_record_bytes):
            key_text = "\t".join(sorted(envelope.record.features))
            key = key_text.encode("utf-8")
            payload = _conflict_payload(
                key, envelope.record.label, envelope.ordinal
            )
            counters["input"] += 1
            yield payload

    selected_temp = Path(tempfile.mkdtemp(
        prefix="conflict-selection-", dir=Path(scratch_dir)
    ))
    group_spool_path = selected_temp / "group.bin"
    try:
        with _sorted_payloads(
            summaries(),
            _conflict_key,
            scratch_dir=scratch_dir,
            memory_bytes=sort_memory_bytes,
            max_item_bytes=max_record_bytes + 32,
            prefix="conflict-key-sort-",
        ) as sorted_summaries:

            def selected_ordinals() -> Iterator[bytes]:
                group_stream = group_spool_path.open("w+b", buffering=0)
                current_key: bytes | None = None
                positive_mass = 0
                negative_mass = 0

                def emit_group() -> Iterator[bytes]:
                    if current_key is None:
                        return
                    conflict = positive_mass > 0 and negative_mass > 0
                    winner_sign = 0
                    if conflict:
                        counters["conflicts"] += 1
                        total = positive_mass + negative_mass
                        # Direct Python true division is the legacy binary64 rule.
                        positive_ratio = positive_mass / total
                        negative_ratio = negative_mass / total
                        if positive_ratio >= negative_ratio:
                            winning_ratio = positive_ratio
                            winner_sign = 1
                        else:
                            winning_ratio = negative_ratio
                            winner_sign = -1
                        if winning_ratio >= threshold:
                            counters["resolved"] += 1
                        else:
                            counters["unresolved"] += 1
                            winner_sign = 0
                    group_stream.seek(0)
                    while True:
                        raw = group_stream.read(9)
                        if not raw:
                            break
                        if len(raw) != 9:
                            raise ExternalPreparationError(
                                "truncated conflict group spool"
                            )
                        sign = 1 if raw[0] else -1
                        ordinal = _U64.unpack(raw[1:])[0]
                        if not conflict or sign == winner_sign:
                            yield _SELECTION.pack(ordinal)
                    group_stream.seek(0)
                    group_stream.truncate(0)

                try:
                    for payload in sorted_summaries:
                        key, label, ordinal = _decode_conflict(payload)
                        if current_key is not None and key != current_key:
                            yield from emit_group()
                            positive_mass = 0
                            negative_mass = 0
                        current_key = key
                        if label > 0:
                            positive_mass += label
                            group_stream.write(b"\x01" + _U64.pack(ordinal))
                        else:
                            negative_mass += abs(label)
                            group_stream.write(b"\x00" + _U64.pack(ordinal))
                    yield from emit_group()
                finally:
                    group_stream.close()

            with _sorted_payloads(
                selected_ordinals(),
                lambda payload: _SELECTION.unpack(payload)[0],
                scratch_dir=scratch_dir,
                memory_bytes=sort_memory_bytes,
                max_item_bytes=_SELECTION.size,
                prefix="conflict-ordinal-sort-",
            ) as sorted_selected:
                selected_iterator = iter(sorted_selected)
                current = next(selected_iterator, None)
                retained = 0
                output_bytes = 0
                with ImmutableChunkWriter(
                    output_dir,
                    chunk_target_bytes,
                    max_record_bytes,
                    prefix="cleaned",
                ) as writer:
                    for envelope in iter_records(paths, max_record_bytes):
                        if current is None:
                            break
                        selected_ordinal = _SELECTION.unpack(current)[0]
                        if selected_ordinal < envelope.ordinal:
                            raise ExternalPreparationError(
                                "selected ordinal stream is not aligned"
                            )
                        if selected_ordinal == envelope.ordinal:
                            writer.write(envelope.raw)
                            retained += 1
                            output_bytes += len(envelope.raw)
                            current = next(selected_iterator, None)
                    if current is not None:
                        raise ExternalPreparationError(
                            "selected ordinal exceeds the input record range"
                        )
                    chunks = writer.close()
    finally:
        shutil.rmtree(selected_temp)
    return ConflictResult(
        chunks=chunks,
        input_records=counters["input"],
        retained_records=retained,
        discarded_records=counters["input"] - retained,
        conflicting_keys=counters["conflicts"],
        resolved_keys=counters["resolved"],
        unresolved_keys=counters["unresolved"],
        output_bytes=output_bytes,
    )


def _feature_payload(feature: bytes, mass: int, occurrence: int) -> bytes:
    return (
        _U64.pack(len(feature))
        + feature
        + uint128_to_le(mass, "feature occurrence mass")
        + _FEATURE_TAIL.pack(occurrence)
    )


def _decode_feature(payload: bytes) -> tuple[bytes, int, int]:
    if len(payload) < 8 + 16 + 8:
        raise ExternalPreparationError("truncated feature payload")
    length = _U64.unpack_from(payload, 0)[0]
    expected = 8 + length + 16 + 8
    if len(payload) != expected:
        raise ExternalPreparationError("invalid feature payload length")
    start = 8
    feature = payload[start : start + length]
    mass = uint128_from_le(payload[start + length : start + length + 16])
    occurrence = _FEATURE_TAIL.unpack_from(payload, start + length + 16)[0]
    return feature, mass, occurrence


def _aggregate_feature_payload(feature: bytes, count: int, first: int) -> bytes:
    return _feature_payload(feature, count, first)


def build_feature_catalogue(
    input_paths: Sequence[os.PathLike[str] | str],
    catalogue_path: os.PathLike[str] | str,
    *,
    feature_threshold: int,
    max_record_bytes: int,
    scratch_dir: os.PathLike[str] | str,
    sort_memory_bytes: int,
) -> CatalogueBuildResult:
    """Count externally and assign IDs by legacy Counter.most_common ordering."""

    if isinstance(feature_threshold, bool) or not isinstance(feature_threshold, int):
        raise TypeError("feature_threshold must be an integer")
    if feature_threshold < 0:
        raise ValueError("feature_threshold must be nonnegative")
    paths = tuple(Path(path) for path in input_paths)
    counts = {"records": 0, "occurrences": 0, "distinct": 0}

    def occurrences() -> Iterator[bytes]:
        occurrence = 0
        for envelope in iter_records(paths, max_record_bytes):
            counts["records"] += 1
            mass = abs(envelope.record.label)
            for feature in _legacy_training_features(envelope.raw):
                checked_uint64(occurrence, "feature occurrence ordinal")
                feature_bytes = feature.encode("utf-8")
                counts["occurrences"] += 1
                yield _feature_payload(feature_bytes, mass, occurrence)
                occurrence += 1

    retained_directory = Path(tempfile.mkdtemp(
        prefix="catalogue-retained-", dir=Path(scratch_dir)
    ))
    retained_path = retained_directory / "retained.bin"
    try:
        with _sorted_payloads(
            occurrences(),
            lambda payload: (_decode_feature(payload)[0],
                             _decode_feature(payload)[2]),
            scratch_dir=scratch_dir,
            memory_bytes=sort_memory_bytes,
            max_item_bytes=max_record_bytes + 32,
            prefix="feature-name-sort-",
        ) as sorted_occurrences:

            def aggregates() -> Iterator[bytes]:
                current: bytes | None = None
                total = 0
                first = 0
                for payload in sorted_occurrences:
                    feature, mass, occurrence = _decode_feature(payload)
                    if current is not None and feature != current:
                        counts["distinct"] += 1
                        yield _aggregate_feature_payload(current, total, first)
                        total = 0
                    if feature != current:
                        current = feature
                        first = occurrence
                    total = checked_uint128(
                        total + mass, "feature weighted occurrence count"
                    )
                if current is not None:
                    counts["distinct"] += 1
                    yield _aggregate_feature_payload(current, total, first)

            with _sorted_payloads(
                aggregates(),
                lambda payload: (
                    -_decode_feature(payload)[1],
                    _decode_feature(payload)[2],
                    _decode_feature(payload)[0],
                ),
                scratch_dir=scratch_dir,
                memory_bytes=sort_memory_bytes,
                max_item_bytes=max_record_bytes + 32,
                prefix="feature-rank-sort-",
            ) as ranked:
                retained = 0
                with retained_path.open("xb", buffering=0) as stream:
                    for payload in ranked:
                        _, count, _ = _decode_feature(payload)
                        if count > feature_threshold:
                            if retained == UINT32_MAX:
                                raise ExternalPreparationError(
                                    "more than 2^32-1 retained features"
                                )
                            _write_framed(stream, payload)
                            retained += 1
                    stream.flush()
                    os.fsync(stream.fileno())
        if retained == 0:
            raise ExternalPreparationError("retained feature catalogue is empty")

        def retained_entries() -> Iterator[tuple[str, int, int]]:
            with retained_path.open("rb", buffering=0) as stream:
                while True:
                    payload = _read_framed(stream)
                    if payload is None:
                        break
                    feature, count, first = _decode_feature(payload)
                    try:
                        decoded = feature.decode("utf-8", errors="strict")
                    except UnicodeDecodeError as exc:
                        raise ExternalPreparationError(
                            "feature is not strict UTF-8"
                        ) from exc
                    yield decoded, count, first

        catalogue = write_catalogue(
            retained_entries(), catalogue_path, feature_count=retained
        )
    finally:
        shutil.rmtree(retained_directory)
    return CatalogueBuildResult(
        catalogue=catalogue,
        input_records=counts["records"],
        feature_occurrences=counts["occurrences"],
        distinct_features=counts["distinct"],
        retained_features=retained,
        feature_threshold=feature_threshold,
    )


def _mapped_payload(
    label: int, feature_ids: tuple[int, ...], ordinal: int
) -> bytes:
    key = struct.pack("<iI", label, len(feature_ids)) + b"".join(
        struct.pack("<I", feature_id) for feature_id in feature_ids
    )
    return _U64.pack(len(key)) + key + _MAPPED_TAIL.pack(ordinal)


def _decode_mapped(
    payload: bytes,
) -> tuple[bytes, int, tuple[int, ...], int]:
    if len(payload) < 8 + 8 + 8:
        raise ExternalPreparationError("truncated mapped payload")
    key_length = _U64.unpack_from(payload, 0)[0]
    if len(payload) != 8 + key_length + 8 or key_length < 8:
        raise ExternalPreparationError("invalid mapped payload length")
    key = payload[8 : 8 + key_length]
    label, count = struct.unpack_from("<iI", key, 0)
    if key_length != 8 + count * 4:
        raise ExternalPreparationError("invalid mapped feature vector length")
    ids = tuple(
        struct.unpack_from("<I", key, 8 + index * 4)[0]
        for index in range(count)
    )
    ordinal = _MAPPED_TAIL.unpack_from(payload, 8 + key_length)[0]
    return key, label, ids, ordinal


def _group_payload(group: GroupRecord) -> bytes:
    return (
        _GROUP_PREFIX.pack(
            group.label, group.multiplicity, group.first_ordinal
        )
        + uint128_to_le(group.combined_initial_mass, "combined initial mass")
        + struct.pack("<I", len(group.feature_ids))
        + b"".join(struct.pack("<I", value) for value in group.feature_ids)
    )


def _decode_group_payload(payload: bytes) -> GroupRecord:
    minimum = _GROUP_PREFIX.size + 16 + 4
    if len(payload) < minimum:
        raise ExternalPreparationError("truncated grouped payload")
    label, multiplicity, first = _GROUP_PREFIX.unpack_from(payload, 0)
    offset = _GROUP_PREFIX.size
    mass = uint128_from_le(payload[offset : offset + 16])
    count = struct.unpack_from("<I", payload, offset + 16)[0]
    if len(payload) != minimum + count * 4:
        raise ExternalPreparationError("invalid grouped payload length")
    ids = tuple(
        struct.unpack_from("<I", payload, minimum + index * 4)[0]
        for index in range(count)
    )
    return GroupRecord(label, multiplicity, mass, first, ids)


def map_and_group_records(
    input_paths: Sequence[os.PathLike[str] | str],
    catalogue_path: os.PathLike[str] | str,
    groups_path: os.PathLike[str] | str,
    *,
    max_record_bytes: int,
    scratch_dir: os.PathLike[str] | str,
    sort_memory_bytes: int,
) -> GroupingResult:
    """Map exact IDs and group by ordered vector plus full signed label."""

    paths = tuple(Path(path) for path in input_paths)
    work = Path(tempfile.mkdtemp(
        prefix="mapping-", dir=Path(scratch_dir)
    ))
    database_path = work / "catalogue.sqlite3"
    connection = sqlite3.connect(database_path)
    counters = {"records": 0, "mapped": 0}
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        cache_kib = max(1, min(2048, sort_memory_bytes // 1024))
        connection.execute(f"PRAGMA cache_size=-{cache_kib}")
        connection.execute(
            "CREATE TABLE catalogue(feature BLOB PRIMARY KEY, feature_id INTEGER)"
        )
        for entry in iter_catalogue(catalogue_path):
            connection.execute(
                "INSERT INTO catalogue(feature, feature_id) VALUES (?, ?)",
                (entry.feature.encode("utf-8"), entry.feature_id),
            )
        connection.commit()

        def mapped_rows() -> Iterator[bytes]:
            cursor = connection.cursor()
            for envelope in iter_records(paths, max_record_bytes):
                ids: list[int] = []
                for feature in _legacy_training_features(envelope.raw):
                    row = cursor.execute(
                        "SELECT feature_id FROM catalogue WHERE feature = ?",
                        (feature.encode("utf-8"),),
                    ).fetchone()
                    if row is not None:
                        feature_id = checked_uint32(row[0], "mapped feature ID")
                        ids.append(feature_id)
                if len(ids) != len(set(ids)):
                    raise ExternalPreparationError(
                        "duplicate feature ID after catalogue mapping"
                    )
                counters["records"] += 1
                counters["mapped"] += len(ids)
                yield _mapped_payload(
                    envelope.record.label, tuple(ids), envelope.ordinal
                )

        with _sorted_payloads(
            mapped_rows(),
            lambda payload: (
                _decode_mapped(payload)[0], _decode_mapped(payload)[3]
            ),
            scratch_dir=scratch_dir,
            memory_bytes=sort_memory_bytes,
            max_item_bytes=max_record_bytes + 32,
            prefix="mapped-key-sort-",
        ) as mapped_sorted:

            def grouped_by_key() -> Iterator[bytes]:
                current_key: bytes | None = None
                current_label = 0
                current_ids: tuple[int, ...] = ()
                multiplicity = 0
                first = 0

                def emit() -> bytes:
                    mass = checked_uint128(
                        multiplicity * abs(current_label),
                        "combined initial mass",
                    )
                    return _group_payload(GroupRecord(
                        current_label, multiplicity, mass, first, current_ids
                    ))

                for payload in mapped_sorted:
                    key, label, ids, ordinal = _decode_mapped(payload)
                    if current_key is not None and key != current_key:
                        yield emit()
                        multiplicity = 0
                    if key != current_key:
                        current_key = key
                        current_label = label
                        current_ids = ids
                        first = ordinal
                    multiplicity = checked_uint64(
                        multiplicity + 1, "group multiplicity"
                    )
                if current_key is not None:
                    yield emit()

            with _sorted_payloads(
                grouped_by_key(),
                lambda payload: _decode_group_payload(payload).first_ordinal,
                scratch_dir=scratch_dir,
                memory_bytes=sort_memory_bytes,
                max_item_bytes=max_record_bytes + 64,
                prefix="group-order-sort-",
            ) as ordered_groups:
                groups = write_group_file(
                    (_decode_group_payload(payload) for payload in ordered_groups),
                    groups_path,
                )
    finally:
        connection.close()
        shutil.rmtree(work)
    return GroupingResult(
        groups=groups,
        input_records=counters["records"],
        mapped_feature_occurrences=counters["mapped"],
    )
