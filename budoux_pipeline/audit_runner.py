"""Bounded independent audits of frozen production round transitions.

The production reducers deliberately use JAX float32 binary trees.  This
module is a separate, standard-library-only lane: it walks the durable row and
weight shards in canonical shard/row order, accumulates float64 references
with a bounded floating expansion finalized by :func:`math.fsum`, and never
materializes corpus-sized Python arrays.

Feature intervals are written to an anonymous temporary fixed-width stream.
That stream is closed (and therefore removed) before the bounded canonical
report is published.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import os
from pathlib import Path
import stat
import struct
import tempfile
from typing import Any, BinaryIO, Iterator, Mapping, Sequence

from .auditor import (
    AuditError,
    FeatureAudit,
    Interval,
    LEGACY_EPS,
    ReductionAudit,
    derived_tolerance,
    feature_error_audit,
    permitted_polarities,
    round_f32,
    tolerance,
)
from .fsutil import (
    atomic_write_bytes_at,
    canonical_json_bytes,
    open_anchored_parent,
    open_regular_file,
    verify_anchored_directory,
    verify_named_object,
)
from .storage import (
    iter_feature_posting_block,
    iter_rows,
    validate_posting_index_structure,
)


AUDIT_RUNNER_SCHEMA_VERSION = 1
AUDIT_ALGORITHM_VERSION = "feature-major-streaming-float64-math-fsum-v2"
DEFAULT_FEATURE_BLOCK_SIZE = 256
MAX_FEATURE_BLOCK_SIZE = 4096
DEFAULT_CANDIDATE_SAMPLE_LIMIT = 32
MAX_CANDIDATE_SAMPLE_LIMIT = 256
DEFAULT_TEMPORARY_BYTE_CAP = 512 * 1024 * 1024
DEFAULT_ACTIVE_DATA_BUFFER_BYTES = 16 * 1024 * 1024

_F32 = struct.Struct("<f")
_INTERVAL_RECORD = struct.Struct("<6d")
_SNAPSHOT_RECORD = struct.Struct("<fB")
_UINT32_MAX = (1 << 32) - 1


@dataclass(frozen=True, slots=True)
class AuditShard:
    """One canonical shard in an observed production transition."""

    shard_id: int
    row_count: int
    posting_count: int
    rows_path: Path
    current_weights_path: Path
    staged_weights_path: Path
    published_weights_path: Path
    postings_path: Path
    posting_index_path: Path
    rows_operational_identity: Mapping[str, int] | None = None
    current_weights_operational_identity: Mapping[str, int] | None = None
    staged_weights_operational_identity: Mapping[str, int] | None = None
    published_weights_operational_identity: Mapping[str, int] | None = None
    postings_operational_identity: Mapping[str, int] | None = None
    posting_index_operational_identity: Mapping[str, int] | None = None


@dataclass(frozen=True, slots=True)
class ProductionObservation:
    """The scalar values selected and published by the production reducer."""

    selected_feature_id: int
    polarity: bool
    weighted_error: float
    score: float
    normalization_factor: float


@dataclass(frozen=True, slots=True)
class FrozenAuditResult:
    report_path: Path
    report_sha256: str
    report: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _OperationalIdentity:
    device: int
    inode: int
    size: int

    @classmethod
    def from_stat(cls, info: os.stat_result) -> _OperationalIdentity:
        return cls(
            int(info.st_dev),
            int(info.st_ino),
            int(info.st_size),
        )

    @property
    def inode_pair(self) -> tuple[int, int]:
        return (self.device, self.inode)


@dataclass(frozen=True, slots=True)
class _ValidatedAuditShard:
    shard_id: int
    row_count: int
    posting_count: int
    rows_path: Path
    current_weights_path: Path
    staged_weights_path: Path
    published_weights_path: Path
    postings_path: Path
    posting_index_path: Path
    rows_identity: _OperationalIdentity
    current_weights_identity: _OperationalIdentity
    staged_weights_identity: _OperationalIdentity
    published_weights_identity: _OperationalIdentity
    postings_identity: _OperationalIdentity
    posting_index_identity: _OperationalIdentity


@contextmanager
def _bound_audit_file(
    path: Path,
    *,
    description: str,
    expected_identity: _OperationalIdentity | None = None,
    expected_size: int | None = None,
) -> Iterator[tuple[BinaryIO, _OperationalIdentity]]:
    """Open one audit input once and keep its namespace binding pinned."""

    target = Path(os.path.abspath(path))
    parent_fd: int | None = None
    descriptor: int | None = None
    stream: BinaryIO | None = None
    try:
        try:
            parent_fd = open_anchored_parent(target)
            descriptor = open_regular_file(target)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise AuditError(f"{description} is not a regular file")
            observed = _OperationalIdentity.from_stat(info)
            if expected_size is not None and observed.size != expected_size:
                raise AuditError(f"{description} byte width changed")
            if (
                expected_identity is not None
                and observed != expected_identity
            ):
                raise AuditError(
                    f"{description} operational identity changed"
                )
            verify_named_object(
                parent_fd,
                target.name,
                descriptor,
                description=description,
            )
            verify_anchored_directory(
                target.parent,
                parent_fd,
                description=f"{description} parent",
            )
            stream = os.fdopen(
                os.dup(descriptor),
                "rb",
                buffering=0,
            )
        except AuditError:
            raise
        except Exception as exc:
            raise AuditError(
                f"cannot safely bind {description}: {target}"
            ) from exc
        try:
            yield stream, observed
        finally:
            if stream is not None:
                stream.close()
                stream = None
            try:
                verify_named_object(
                    parent_fd,
                    target.name,
                    descriptor,
                    description=description,
                )
                verify_anchored_directory(
                    target.parent,
                    parent_fd,
                    description=f"{description} parent",
                )
            except Exception as exc:
                raise AuditError(
                    f"{description} changed while it was audited"
                ) from exc
    finally:
        if stream is not None:
            stream.close()
        if descriptor is not None:
            os.close(descriptor)
        if parent_fd is not None:
            os.close(parent_fd)


def _capture_audit_identity(
    path: Path,
    *,
    description: str,
    expected_size: int | None = None,
    expected_identity: _OperationalIdentity | None = None,
) -> _OperationalIdentity:
    with _bound_audit_file(
        path,
        description=description,
        expected_size=expected_size,
        expected_identity=expected_identity,
    ) as (_, identity):
        return identity


def _declared_operational_identity(
    value: Mapping[str, int] | None,
    *,
    description: str,
) -> _OperationalIdentity | None:
    if value is None:
        return None
    if type(value) is not dict or set(value) != {
        "device",
        "inode",
        "size",
    }:
        raise AuditError(f"invalid {description} operational identity")
    for field in ("device", "inode", "size"):
        candidate = value[field]
        if type(candidate) is not int or candidate < 0:
            raise AuditError(
                f"invalid {description} operational identity"
            )
    return _OperationalIdentity(
        value["device"],
        value["inode"],
        value["size"],
    )


class _StreamingFsum:
    """A bounded floating expansion whose final operation is ``math.fsum``."""

    __slots__ = ("_partials",)

    def __init__(self) -> None:
        self._partials: list[float] = []

    def add(self, raw: float) -> None:
        value = float(raw)
        if not math.isfinite(value):
            raise AuditError("audited mathematical addend is nonfinite")
        insertion = 0
        for partial in self._partials:
            if abs(value) < abs(partial):
                value, partial = partial, value
            high = value + partial
            if not math.isfinite(high):
                raise AuditError("audited mathematical reduction overflowed")
            low = partial - (high - value)
            if low:
                self._partials[insertion] = low
                insertion += 1
            value = high
        self._partials[insertion:] = [value]

    def total(self) -> float:
        try:
            result = math.fsum(self._partials)
        except (OverflowError, ValueError) as exc:
            raise AuditError("audited mathematical sum is nonfinite") from exc
        if not math.isfinite(result):
            raise AuditError("audited mathematical sum is nonfinite")
        return result


class _ReductionAccumulator:
    __slots__ = ("_values", "_absolute_values")

    def __init__(self) -> None:
        self._values = _StreamingFsum()
        self._absolute_values = _StreamingFsum()

    def add(self, value: float) -> None:
        self._values.add(value)
        self._absolute_values.add(abs(value))

    def finish(self) -> ReductionAudit:
        value = self._values.total()
        absolute_term_sum = self._absolute_values.total()
        allowance = tolerance(value, absolute_term_sum)
        return ReductionAudit(
            value=value,
            absolute_term_sum=absolute_term_sum,
            tolerance=allowance,
            interval=Interval(value - allowance, value + allowance),
        )


def should_audit_frozen_state(
    frozen_round: int, *, final_frozen_round: int
) -> bool:
    """Return whether a pre-round state belongs to the frozen audit schedule."""

    if (
        isinstance(frozen_round, bool)
        or not isinstance(frozen_round, int)
        or frozen_round < 0
    ):
        raise AuditError("frozen round must be a nonnegative integer")
    if (
        isinstance(final_frozen_round, bool)
        or not isinstance(final_frozen_round, int)
        or final_frozen_round < 0
    ):
        raise AuditError("final frozen round must be a nonnegative integer")
    if frozen_round > final_frozen_round:
        raise AuditError("frozen round exceeds the final frozen round")
    return (
        frozen_round in (0, 1, 2)
        or (frozen_round >= 4 and frozen_round & (frozen_round - 1) == 0)
        or frozen_round == final_frozen_round
    )


def _require_nonnegative_int(value: object, name: str, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= maximum
    ):
        raise AuditError(f"{name} is outside its declared integer range")
    return value


def _require_exact_f32(
    value: object, name: str, *, positive: bool = False
) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AuditError(f"{name} must be an exact finite float32") from exc
    if not math.isfinite(numeric) or round_f32(numeric) != numeric:
        raise AuditError(f"{name} must be an exact finite float32")
    if positive and numeric <= 0.0:
        raise AuditError(f"{name} must be positive")
    return numeric


def _validated_shards(
    shards: Sequence[AuditShard],
    *,
    feature_count: int,
) -> tuple[_ValidatedAuditShard, ...]:
    if not shards:
        raise AuditError("the frozen state has no shards")
    result: list[_ValidatedAuditShard] = []
    for expected_id, supplied in enumerate(shards):
        if not isinstance(supplied, AuditShard):
            raise AuditError("audit shards must be AuditShard values")
        shard_id = _require_nonnegative_int(
            supplied.shard_id, "shard ID", _UINT32_MAX
        )
        if shard_id != expected_id:
            raise AuditError("audit shards are not in contiguous shard order")
        row_count = _require_nonnegative_int(
            supplied.row_count, "shard row count", _UINT32_MAX
        )
        if row_count == 0:
            raise AuditError("empty audit shards are forbidden")
        posting_count = _require_nonnegative_int(
            supplied.posting_count,
            "shard posting count",
            (1 << 64) - 1,
        )
        if posting_count == 0:
            raise AuditError("empty posting shards are forbidden")
        paths = tuple(
            Path(os.path.abspath(path))
            for path in (
                supplied.rows_path,
                supplied.current_weights_path,
                supplied.staged_weights_path,
                supplied.published_weights_path,
                supplied.postings_path,
                supplied.posting_index_path,
            )
        )
        rows_identity = _capture_audit_identity(
            paths[0],
            description="audit row shard",
            expected_identity=_declared_operational_identity(
                supplied.rows_operational_identity,
                description="audit row shard",
            ),
        )
        current_identity = _capture_audit_identity(
            paths[1],
            description="audit current-weight shard",
            expected_size=row_count * _F32.size,
            expected_identity=_declared_operational_identity(
                supplied.current_weights_operational_identity,
                description="audit current-weight shard",
            ),
        )
        staged_identity = _capture_audit_identity(
            paths[2],
            description="audit staged-weight shard",
            expected_size=row_count * _F32.size,
            expected_identity=_declared_operational_identity(
                supplied.staged_weights_operational_identity,
                description="audit staged-weight shard",
            ),
        )
        published_identity = _capture_audit_identity(
            paths[3],
            description="audit published-weight shard",
            expected_size=row_count * _F32.size,
            expected_identity=_declared_operational_identity(
                supplied.published_weights_operational_identity,
                description="audit published-weight shard",
            ),
        )
        postings_identity = _capture_audit_identity(
            paths[4],
            description="audit posting shard",
            expected_identity=_declared_operational_identity(
                supplied.postings_operational_identity,
                description="audit posting shard",
            ),
        )
        posting_index_identity = _capture_audit_identity(
            paths[5],
            description="audit posting index",
            expected_identity=_declared_operational_identity(
                supplied.posting_index_operational_identity,
                description="audit posting index",
            ),
        )
        validate_posting_index_structure(
            paths[4],
            paths[5],
            expected_shard_id=shard_id,
            row_count=row_count,
            feature_count=feature_count,
            expected_posting_count=posting_count,
            postings_expected_identity=postings_identity.inode_pair,
            posting_index_expected_identity=(
                posting_index_identity.inode_pair
            ),
        )
        result.append(
            _ValidatedAuditShard(
                shard_id,
                row_count,
                posting_count,
                paths[0],
                paths[1],
                paths[2],
                paths[3],
                paths[4],
                paths[5],
                rows_identity,
                current_identity,
                staged_identity,
                published_identity,
                postings_identity,
                posting_index_identity,
            )
        )
    return tuple(result)


def _read_weight(stream, name: str) -> float:
    raw = stream.read(_F32.size)
    if len(raw) != _F32.size:
        raise AuditError(f"truncated {name}")
    value = _F32.unpack(raw)[0]
    if not math.isfinite(value) or value < 0.0:
        raise AuditError(f"invalid {name}")
    return value


def _require_exhausted(stream, name: str) -> None:
    if stream.read(1):
        raise AuditError(f"{name} has trailing bytes")


def _file_sha256(
    path: Path,
    *,
    buffer_bytes: int = 1024 * 1024,
    expected_identity: _OperationalIdentity | None = None,
    description: str = "auditor input",
) -> str:
    digest = hashlib.sha256()
    with _bound_audit_file(
        path,
        description=description,
        expected_identity=expected_identity,
    ) as (stream, _):
        while True:
            block = stream.read(buffer_bytes)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def _state_identity(
    shards: Sequence[_ValidatedAuditShard],
    attribute: str,
    *,
    hash_buffer_bytes: int,
) -> dict[str, int | str]:
    digest = hashlib.sha256()
    digest.update(b"[")
    total_bytes = 0
    total_rows = 0
    for index, shard in enumerate(shards):
        path = getattr(shard, attribute)
        identity = getattr(
            shard,
            attribute.removesuffix("_path") + "_identity",
        )
        descriptor = {
            "row_count": shard.row_count,
            "sha256": _file_sha256(
                path,
                buffer_bytes=hash_buffer_bytes,
                expected_identity=identity,
                description="audit weight-state shard",
            ),
            "shard_id": shard.shard_id,
            "size_bytes": identity.size,
        }
        if index:
            digest.update(b",")
        digest.update(canonical_json_bytes(descriptor))
        total_bytes += identity.size
        total_rows += shard.row_count
    digest.update(b"]")
    return {
        "shard_count": len(shards),
        "row_count": total_rows,
        "size_bytes": total_bytes,
        "canonical_shard_set_sha256": digest.hexdigest(),
    }


def _scan_pre_update(
    shards: Sequence[_ValidatedAuditShard],
    snapshot,
) -> tuple[ReductionAudit, ReductionAudit, tuple[int, ...], int]:
    weight_sum = _ReductionAccumulator()
    base = _ReductionAccumulator()
    row_offsets: list[int] = []
    total_rows = 0
    for shard in shards:
        row_offsets.append(total_rows)
        count = 0
        with _bound_audit_file(
            shard.current_weights_path,
            description="audit current-weight shard",
            expected_identity=shard.current_weights_identity,
        ) as (weights, _):
            for row in iter_rows(
                shard.rows_path,
                expected_identity=shard.rows_identity.inode_pair,
            ):
                weight = _read_weight(weights, "current weight")
                raw = _SNAPSHOT_RECORD.pack(
                    weight, 1 if row.label > 0 else 0
                )
                if snapshot.write(raw) != len(raw):
                    raise OSError("short auditor snapshot write")
                weight_sum.add(weight)
                if row.label > 0:
                    base.add(weight)
                count += 1
            _require_exhausted(weights, "current weight shard")
        if count != shard.row_count:
            raise AuditError("row count changed while auditing the frozen state")
        total_rows += count
    snapshot.flush()
    if snapshot.tell() != total_rows * _SNAPSHOT_RECORD.size:
        raise AuditError("auditor snapshot byte size is inconsistent")
    return (
        weight_sum.finish(),
        base.finish(),
        tuple(row_offsets),
        total_rows,
    )


def _read_snapshot_at(
    fd: int,
    *,
    row_offset: int,
    row_index: int,
    row_count: int,
) -> tuple[float, bool]:
    if not 0 <= row_index < row_count:
        raise AuditError("posting row index is out of range")
    raw = os.pread(
        fd,
        _SNAPSHOT_RECORD.size,
        (row_offset + row_index) * _SNAPSHOT_RECORD.size,
    )
    if len(raw) != _SNAPSHOT_RECORD.size:
        raise AuditError("short random auditor-snapshot read")
    value, class_byte = _SNAPSHOT_RECORD.unpack(raw)
    if not math.isfinite(value) or value < 0.0:
        raise AuditError("invalid auditor-snapshot weight")
    if class_byte not in (0, 1):
        raise AuditError("invalid auditor-snapshot class")
    return value, bool(class_byte)


def _iter_feature_audits(
    *,
    shards: Sequence[_ValidatedAuditShard],
    feature_count: int,
    feature_block_size: int,
    base: ReductionAudit,
    snapshot_fd: int,
    row_offsets: Sequence[int],
    snapshot_buffer_limit: int,
) -> Iterator[FeatureAudit]:
    for feature_start in range(0, feature_count, feature_block_size):
        feature_end = min(feature_count, feature_start + feature_block_size)
        reductions = [
            _ReductionAccumulator()
            for _ in range(feature_end - feature_start)
        ]
        for shard, row_offset in zip(
            shards, row_offsets, strict=True
        ):
            shard_snapshot_bytes = (
                shard.row_count * _SNAPSHOT_RECORD.size
            )
            snapshot_buffer: bytes | None = None
            if shard_snapshot_bytes <= snapshot_buffer_limit:
                snapshot_buffer = os.pread(
                    snapshot_fd,
                    shard_snapshot_bytes,
                    row_offset * _SNAPSHOT_RECORD.size,
                )
                if len(snapshot_buffer) != shard_snapshot_bytes:
                    raise AuditError(
                        "short buffered auditor-snapshot read"
                    )
            for feature_id, row_index in iter_feature_posting_block(
                shard.postings_path,
                shard.posting_index_path,
                feature_start,
                feature_end,
                postings_expected_identity=(
                    shard.postings_identity.inode_pair
                ),
                posting_index_expected_identity=(
                    shard.posting_index_identity.inode_pair
                ),
            ):
                if snapshot_buffer is None:
                    weight, positive = _read_snapshot_at(
                        snapshot_fd,
                        row_offset=row_offset,
                        row_index=row_index,
                        row_count=shard.row_count,
                    )
                else:
                    if not 0 <= row_index < shard.row_count:
                        raise AuditError(
                            "posting row index is out of range"
                        )
                    weight, class_byte = _SNAPSHOT_RECORD.unpack_from(
                        snapshot_buffer,
                        row_index * _SNAPSHOT_RECORD.size,
                    )
                    if (
                        not math.isfinite(weight)
                        or weight < 0.0
                        or class_byte not in (0, 1)
                    ):
                        raise AuditError(
                            "invalid buffered auditor snapshot"
                        )
                    positive = bool(class_byte)
                reductions[feature_id - feature_start].add(
                    weight if positive else -weight
                )
        for offset, reduction in enumerate(reductions):
            audit = feature_error_audit(
                feature_start + offset, base, reduction.finish()
            )
            if not math.isfinite(audit.error) or not 0.0 <= audit.error <= 0.5:
                raise AuditError("independent feature error is outside [0, 0.5]")
            yield audit


def _record_feature_intervals(
    stream,
    *,
    shards: Sequence[_ValidatedAuditShard],
    feature_count: int,
    feature_block_size: int,
    base: ReductionAudit,
    selected_feature_id: int,
    snapshot_fd: int,
    row_offsets: Sequence[int],
    snapshot_buffer_limit: int,
) -> tuple[float, tuple[float, int], tuple[float, int], FeatureAudit]:
    minimum_upper = math.inf
    lower_bounds: list[tuple[float, int]] = []
    selected: FeatureAudit | None = None
    count = 0
    for audit in _iter_feature_audits(
        shards=shards,
        feature_count=feature_count,
        feature_block_size=feature_block_size,
        base=base,
        snapshot_fd=snapshot_fd,
        row_offsets=row_offsets,
        snapshot_buffer_limit=snapshot_buffer_limit,
    ):
        stream.write(
            _INTERVAL_RECORD.pack(
                audit.residual,
                audit.residual_interval.lo,
                audit.residual_interval.hi,
                audit.error,
                audit.error_interval.lo,
                audit.error_interval.hi,
            )
        )
        minimum_upper = min(minimum_upper, audit.error_interval.hi)
        lower_bounds.append((audit.error_interval.lo, audit.feature_id))
        lower_bounds.sort()
        if len(lower_bounds) > 2:
            lower_bounds.pop()
        if audit.feature_id == selected_feature_id:
            selected = audit
        count += 1
    if count != feature_count or selected is None:
        raise AuditError("feature interval pass is incomplete")
    while len(lower_bounds) < 2:
        lower_bounds.append((math.inf, -1))
    stream.flush()
    stream.seek(0)
    return minimum_upper, lower_bounds[0], lower_bounds[1], selected


def _candidate_summary(
    stream,
    *,
    feature_count: int,
    minimum_upper: float,
    lowest: tuple[float, int],
    second_lowest: tuple[float, int],
    selected_feature_id: int,
    sample_limit: int,
) -> tuple[dict[str, Any], bool]:
    digest = hashlib.sha256()
    digest.update(b"[")
    candidate_count = 0
    selected_is_candidate = False
    sample: list[dict[str, Any]] = []
    unique_winner: int | None = None
    for feature_id in range(feature_count):
        raw = stream.read(_INTERVAL_RECORD.size)
        if len(raw) != _INTERVAL_RECORD.size:
            raise AuditError("temporary feature interval state is truncated")
        residual, residual_lo, residual_hi, error, error_lo, error_hi = (
            _INTERVAL_RECORD.unpack(raw)
        )
        if error_lo <= minimum_upper:
            if candidate_count:
                digest.update(b",")
            digest.update(str(feature_id).encode("ascii"))
            candidate_count += 1
            if feature_id == selected_feature_id:
                selected_is_candidate = True
            if len(sample) < sample_limit:
                sample.append(
                    {
                        "feature_id": feature_id,
                        "residual_reference": residual,
                        "residual_interval": [residual_lo, residual_hi],
                        "error_reference": error,
                        "error_interval": [error_lo, error_hi],
                    }
                )
        minimum_other_lower = (
            second_lowest[0]
            if feature_id == lowest[1]
            else lowest[0]
        )
        if error_hi < minimum_other_lower:
            if unique_winner is not None:
                raise AuditError("multiple strictly separated winners are impossible")
            unique_winner = feature_id
    if stream.read(1):
        raise AuditError("temporary feature interval state has trailing bytes")
    digest.update(b"]")
    if not selected_is_candidate:
        raise AuditError("production selected a feature outside candidate set C")
    if unique_winner is not None and selected_feature_id != unique_winner:
        raise AuditError("production disagrees with the unique audited winner")
    return (
        {
            "candidate_count": candidate_count,
            "candidate_set_sha256": digest.hexdigest(),
            "candidate_sample": sample,
            "selected_members": [selected_feature_id],
            "unique_winner": unique_winner,
        },
        selected_is_candidate,
    )


def _expanded_sum_without_iteration(value: float, multiplicity: int) -> float:
    """Exactly sum ``multiplicity`` copies of one binary64 per-copy value."""

    per_copy = value / multiplicity
    return float(Fraction.from_float(per_copy) * multiplicity)


def _reduction_dict(reduction: ReductionAudit) -> dict[str, float]:
    return {
        "reference": reduction.value,
        "absolute_term_sum": reduction.absolute_term_sum,
        "tolerance": reduction.tolerance,
    }


def _f32_hex(value: float) -> str:
    return _F32.pack(_require_exact_f32(value, "reported float32")).hex()


def _scan_updates(
    *,
    shards: Sequence[_ValidatedAuditShard],
    observation: ProductionObservation,
) -> tuple[dict[str, Any], ReductionAudit, ReductionAudit, float]:
    # The selected feature error is independently checked against its audited
    # interval before this operation check.  The production operation graph
    # then consumes that observed float32 error, not the ideal float64
    # reduction reference.  Replaying log/update from the latter would
    # incorrectly reject a legal float32 reduction discrepancy before the
    # derived-operation tolerance is even applied.
    operational_error = observation.weighted_error
    # Independently replay the declared float32 rounding points which feed the
    # division, then use float64 for the operation being cross-checked.  A
    # direct binary64 evaluation from ``operational_error`` would skip those
    # specified rounding points and can differ by more than the operational
    # tolerance when the score is close to zero.
    numerator = round_f32(1.0 - operational_error)
    denominator = round_f32(
        operational_error + round_f32(LEGACY_EPS)
    )
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise AuditError("independent score denominator is not positive")
    amount = math.log(numerator / denominator)
    score = amount * (1.0 if observation.polarity else -1.0)
    if not all(math.isfinite(value) for value in (amount, score)):
        raise AuditError("independent score reference is nonfinite")
    score_allowance = derived_tolerance(score)
    if abs(observation.score - score) > score_allowance:
        raise AuditError("production score disagrees with the independent auditor")

    staged_observed = _ReductionAccumulator()
    staged_reference = _ReductionAccumulator()
    published = _ReductionAccumulator()
    checked_rows = 0
    max_staged_deviation = 0.0
    max_pre_expanded_deviation = 0.0
    max_stage_expanded_deviation = 0.0
    # Multiplication by the exact sign leaves the production float32 amount's
    # magnitude unchanged, so the observed score carries the actual amount
    # input used by the subsequent exponential update.
    operational_amount = abs(observation.score)
    boost_factor = math.exp(operational_amount)
    if not math.isfinite(boost_factor):
        raise AuditError("independent update exponential is nonfinite")

    for shard in shards:
        count = 0
        with (
            _bound_audit_file(
                shard.current_weights_path,
                description="audit current-weight shard",
                expected_identity=shard.current_weights_identity,
            ) as (current, _),
            _bound_audit_file(
                shard.staged_weights_path,
                description="audit staged-weight shard",
                expected_identity=shard.staged_weights_identity,
            ) as (staged, _),
            _bound_audit_file(
                shard.published_weights_path,
                description="audit published-weight shard",
                expected_identity=shard.published_weights_identity,
            ) as (next_weights, _),
        ):
            for row in iter_rows(
                shard.rows_path,
                expected_identity=shard.rows_identity.inode_pair,
            ):
                current_weight = _read_weight(current, "current weight")
                staged_weight = _read_weight(staged, "staged weight")
                published_weight = _read_weight(next_weights, "published weight")
                membership = observation.selected_feature_id in row.feature_ids
                boost = (
                    (row.label > 0) ^ membership
                ) == observation.polarity
                reference_stage = current_weight * (
                    boost_factor if boost else 1.0
                )
                if not math.isfinite(reference_stage):
                    raise AuditError("independent staged weight is nonfinite")
                allowance = derived_tolerance(reference_stage)
                deviation = abs(staged_weight - reference_stage)
                if deviation > allowance:
                    raise AuditError(
                        f"staged update relation failed at shard "
                        f"{shard.shard_id} row {count}"
                    )
                max_staged_deviation = max(max_staged_deviation, deviation)
                staged_observed.add(staged_weight)
                staged_reference.add(reference_stage)
                published.add(published_weight)

                expanded_pre = _expanded_sum_without_iteration(
                    current_weight, row.multiplicity
                )
                pre_deviation = abs(expanded_pre - current_weight)
                if pre_deviation > derived_tolerance(current_weight):
                    raise AuditError("grouped/expanded pre-update weights disagree")
                max_pre_expanded_deviation = max(
                    max_pre_expanded_deviation, pre_deviation
                )
                per_copy_stage = (
                    current_weight / row.multiplicity
                ) * (boost_factor if boost else 1.0)
                expanded_stage = float(
                    Fraction.from_float(per_copy_stage) * row.multiplicity
                )
                stage_deviation = abs(expanded_stage - reference_stage)
                if stage_deviation > derived_tolerance(reference_stage):
                    raise AuditError("grouped/expanded staged updates disagree")
                max_stage_expanded_deviation = max(
                    max_stage_expanded_deviation, stage_deviation
                )
                count += 1
                checked_rows += 1
            _require_exhausted(current, "current weight shard")
            _require_exhausted(staged, "staged weight shard")
            _require_exhausted(next_weights, "published weight shard")
        if count != shard.row_count:
            raise AuditError("row count changed while auditing update relations")

    observed_stage_reduction = staged_observed.finish()
    reference_stage_reduction = staged_reference.finish()
    published_reduction = published.finish()
    factor_tolerance_observed = max(
        observed_stage_reduction.tolerance,
        derived_tolerance(observed_stage_reduction.value),
    )
    factor_tolerance_reference = max(
        reference_stage_reduction.tolerance,
        derived_tolerance(reference_stage_reduction.value),
    )
    if (
        abs(observation.normalization_factor - observed_stage_reduction.value)
        > factor_tolerance_observed
    ):
        raise AuditError("recorded normalization disagrees with staged weights")
    if (
        abs(observation.normalization_factor - reference_stage_reduction.value)
        > factor_tolerance_reference
    ):
        raise AuditError(
            "recorded normalization disagrees with independent staged reference"
        )

    reference_factor = reference_stage_reduction.value
    if not math.isfinite(reference_factor) or reference_factor <= 0.0:
        raise AuditError("independent normalization factor is not positive")
    max_published_relation_deviation = 0.0
    max_published_reference_deviation = 0.0
    max_published_expanded_deviation = 0.0
    checked_second_pass = 0
    for shard in shards:
        count = 0
        with (
            _bound_audit_file(
                shard.current_weights_path,
                description="audit current-weight shard",
                expected_identity=shard.current_weights_identity,
            ) as (current, _),
            _bound_audit_file(
                shard.staged_weights_path,
                description="audit staged-weight shard",
                expected_identity=shard.staged_weights_identity,
            ) as (staged, _),
            _bound_audit_file(
                shard.published_weights_path,
                description="audit published-weight shard",
                expected_identity=shard.published_weights_identity,
            ) as (next_weights, _),
        ):
            for row in iter_rows(
                shard.rows_path,
                expected_identity=shard.rows_identity.inode_pair,
            ):
                current_weight = _read_weight(current, "current weight")
                staged_weight = _read_weight(staged, "staged weight")
                published_weight = _read_weight(next_weights, "published weight")
                membership = observation.selected_feature_id in row.feature_ids
                boost = (
                    (row.label > 0) ^ membership
                ) == observation.polarity
                reference_stage = current_weight * (
                    boost_factor if boost else 1.0
                )
                operational_reference = (
                    staged_weight / observation.normalization_factor
                )
                independent_reference = reference_stage / reference_factor
                operational_deviation = abs(
                    published_weight - operational_reference
                )
                independent_deviation = abs(
                    published_weight - independent_reference
                )
                if operational_deviation > derived_tolerance(
                    operational_reference
                ):
                    raise AuditError(
                        f"published division relation failed at shard "
                        f"{shard.shard_id} row {count}"
                    )
                if independent_deviation > derived_tolerance(
                    independent_reference
                ):
                    raise AuditError(
                        f"published independent update failed at shard "
                        f"{shard.shard_id} row {count}"
                    )
                max_published_relation_deviation = max(
                    max_published_relation_deviation, operational_deviation
                )
                max_published_reference_deviation = max(
                    max_published_reference_deviation, independent_deviation
                )
                expanded_published = _expanded_sum_without_iteration(
                    published_weight, row.multiplicity
                )
                expanded_deviation = abs(
                    expanded_published - published_weight
                )
                if expanded_deviation > derived_tolerance(published_weight):
                    raise AuditError("grouped/expanded published weights disagree")
                max_published_expanded_deviation = max(
                    max_published_expanded_deviation, expanded_deviation
                )
                count += 1
                checked_second_pass += 1
            _require_exhausted(current, "current weight shard")
            _require_exhausted(staged, "staged weight shard")
            _require_exhausted(next_weights, "published weight shard")
        if count != shard.row_count:
            raise AuditError("row count changed during published-weight audit")
    if checked_second_pass != checked_rows:
        raise AuditError("update audit passes observed different row counts")

    return (
        {
            "checked_rows": checked_rows,
            "amount_reference": amount,
            "score_reference": score,
            "score_tolerance": score_allowance,
            "max_staged_reference_abs_deviation": max_staged_deviation,
            "max_published_division_abs_deviation": (
                max_published_relation_deviation
            ),
            "max_published_reference_abs_deviation": (
                max_published_reference_deviation
            ),
            "grouped_expanded": {
                "checked_rows": checked_rows,
                "max_pre_update_abs_deviation": max_pre_expanded_deviation,
                "max_staged_abs_deviation": max_stage_expanded_deviation,
                "max_published_abs_deviation": (
                    max_published_expanded_deviation
                ),
                "accepted": True,
            },
        },
        observed_stage_reduction,
        published_reduction,
        reference_stage_reduction.value,
    )


def auditor_source_sha256() -> str:
    return _file_sha256(Path(__file__))


def _publish_report(path: Path, report: dict[str, Any]) -> str:
    data = canonical_json_bytes(report)
    target = Path(os.path.abspath(path))
    parent_fd: int | None = None
    try:
        try:
            parent_fd = open_anchored_parent(target)
            verify_anchored_directory(
                target.parent,
                parent_fd,
                description="audit-report parent",
            )
            try:
                named = os.stat(
                    target.name,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                atomic_write_bytes_at(
                    parent_fd,
                    target.name,
                    data,
                    mode=0o600,
                )
            else:
                if (
                    stat.S_ISLNK(named.st_mode)
                    or not stat.S_ISREG(named.st_mode)
                ):
                    raise AuditError(
                        "audit report target is not a regular file"
                    )
                expected = _OperationalIdentity.from_stat(named)
                with _bound_audit_file(
                    target,
                    description="existing audit report",
                    expected_identity=expected,
                ) as (stream, _):
                    if stream.read() != data:
                        raise AuditError(
                            "existing audit report disagrees with rerun"
                        )
            verify_anchored_directory(
                target.parent,
                parent_fd,
                description="audit-report parent",
            )
        except AuditError:
            raise
        except Exception as exc:
            raise AuditError(
                f"cannot safely publish audit report: {target}"
            ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)
    return hashlib.sha256(data).hexdigest()


def run_frozen_production_audit(
    *,
    frozen_round: int,
    feature_count: int,
    shards: Sequence[AuditShard],
    observation: ProductionObservation,
    report_path: os.PathLike[str] | str,
    feature_block_size: int = DEFAULT_FEATURE_BLOCK_SIZE,
    candidate_sample_limit: int = DEFAULT_CANDIDATE_SAMPLE_LIMIT,
    temporary_byte_cap: int = DEFAULT_TEMPORARY_BYTE_CAP,
    active_data_buffer_bytes: int = DEFAULT_ACTIVE_DATA_BUFFER_BYTES,
) -> FrozenAuditResult:
    """Audit and persist one actual production pre-round transition.

    The caller must keep the production staged weight files alive until this
    function returns.  On success it may delete those files immediately.
    """

    frozen_round = _require_nonnegative_int(
        frozen_round, "frozen round", (1 << 63) - 1
    )
    feature_count = _require_nonnegative_int(
        feature_count, "feature count", _UINT32_MAX
    )
    if feature_count == 0:
        raise AuditError("a frozen audit requires at least one feature")
    feature_block_size = _require_nonnegative_int(
        feature_block_size, "feature block size", MAX_FEATURE_BLOCK_SIZE
    )
    if feature_block_size == 0:
        raise AuditError("feature block size must be positive")
    candidate_sample_limit = _require_nonnegative_int(
        candidate_sample_limit,
        "candidate sample limit",
        MAX_CANDIDATE_SAMPLE_LIMIT,
    )
    temporary_byte_cap = _require_nonnegative_int(
        temporary_byte_cap, "temporary byte cap", (1 << 63) - 1
    )
    active_data_buffer_bytes = _require_nonnegative_int(
        active_data_buffer_bytes,
        "active data buffer bytes",
        (1 << 63) - 1,
    )
    if active_data_buffer_bytes == 0:
        raise AuditError("active data buffer bytes must be positive")
    active_feature_bytes = (
        min(feature_count, feature_block_size) * _INTERVAL_RECORD.size
    )
    if active_feature_bytes > active_data_buffer_bytes:
        raise AuditError(
            "auditor feature block exceeds active data buffer"
        )
    hash_buffer_bytes = min(1024 * 1024, active_data_buffer_bytes)
    snapshot_buffer_limit = (
        active_data_buffer_bytes - active_feature_bytes
    )
    if not isinstance(observation, ProductionObservation):
        raise AuditError("observation must be a ProductionObservation")
    selected_feature_id = _require_nonnegative_int(
        observation.selected_feature_id, "selected feature ID", _UINT32_MAX
    )
    if selected_feature_id >= feature_count:
        raise AuditError("selected feature ID exceeds the prepared feature count")
    if not isinstance(observation.polarity, bool):
        raise AuditError("production polarity must be Boolean")
    observed_error = _require_exact_f32(
        observation.weighted_error, "production weighted error"
    )
    if not 0.0 <= observed_error <= 0.5:
        raise AuditError("production weighted error is outside [0, 0.5]")
    observed_score = _require_exact_f32(
        observation.score, "production score"
    )
    observed_normalization = _require_exact_f32(
        observation.normalization_factor,
        "production normalization factor",
        positive=True,
    )
    observation = ProductionObservation(
        selected_feature_id,
        observation.polarity,
        observed_error,
        observed_score,
        observed_normalization,
    )
    validated_shards = _validated_shards(
        shards,
        feature_count=feature_count,
    )
    snapshot_bytes = (
        sum(shard.row_count for shard in validated_shards)
        * _SNAPSHOT_RECORD.size
    )
    interval_bytes = feature_count * _INTERVAL_RECORD.size
    required_temporary_bytes = snapshot_bytes + interval_bytes
    if required_temporary_bytes > temporary_byte_cap:
        raise AuditError(
            "auditor snapshot and feature interval state exceed the "
            "temporary byte cap"
        )
    target = Path(report_path)
    if not target.parent.is_dir() or target.parent.is_symlink():
        raise AuditError("audit report parent must be a nonsymlinked directory")

    # Both the complete frozen-state snapshot and feature intervals are
    # anonymous disk-backed temporary files.  They close before update
    # validation and before the bounded report is published.
    with tempfile.TemporaryFile(
        mode="w+b", dir=target.parent
    ) as snapshot:
        pre_update, base, row_offsets, snapshot_rows = _scan_pre_update(
            validated_shards,
            snapshot,
        )
        if abs(pre_update.value - 1.0) > pre_update.tolerance:
            raise AuditError("current pre-update weights are not normalized")
        if snapshot_rows != sum(
            shard.row_count for shard in validated_shards
        ):
            raise AuditError("auditor snapshot row count is inconsistent")
        with tempfile.TemporaryFile(
            mode="w+b", dir=target.parent
        ) as intervals:
            minimum_upper, lowest, second_lowest, selected = (
                _record_feature_intervals(
                    intervals,
                    shards=validated_shards,
                    feature_count=feature_count,
                    feature_block_size=feature_block_size,
                    base=base,
                    selected_feature_id=selected_feature_id,
                    snapshot_fd=snapshot.fileno(),
                    row_offsets=row_offsets,
                    snapshot_buffer_limit=snapshot_buffer_limit,
                )
            )
            candidate_report, _ = _candidate_summary(
                intervals,
                feature_count=feature_count,
                minimum_upper=minimum_upper,
                lowest=lowest,
                second_lowest=second_lowest,
                selected_feature_id=selected_feature_id,
                sample_limit=candidate_sample_limit,
            )

    if not selected.error_interval.contains(observed_error):
        raise AuditError("production selected error is outside its audited interval")
    permitted = permitted_polarities(selected.residual_interval)
    if observation.polarity not in permitted:
        raise AuditError("production polarity is outside the audited candidates")

    (
        update_report,
        staged_observed,
        published,
        staged_reference_value,
    ) = _scan_updates(
        shards=validated_shards,
        observation=observation,
    )
    if abs(published.value - 1.0) > published.tolerance:
        raise AuditError("published divided weights are not normalized")

    factor_vs_staged_tolerance = max(
        staged_observed.tolerance,
        derived_tolerance(staged_observed.value),
    )
    report: dict[str, Any] = {
        "schema_version": AUDIT_RUNNER_SCHEMA_VERSION,
        "algorithm_version": AUDIT_ALGORITHM_VERSION,
        "auditor_source_sha256": auditor_source_sha256(),
        "frozen_round": frozen_round,
        "feature_count": feature_count,
        "frozen_weight_state": _state_identity(
            validated_shards,
            "current_weights_path",
            hash_buffer_bytes=hash_buffer_bytes,
        ),
        "staged_weight_state": _state_identity(
            validated_shards,
            "staged_weights_path",
            hash_buffer_bytes=hash_buffer_bytes,
        ),
        "published_weight_state": _state_identity(
            validated_shards,
            "published_weights_path",
            hash_buffer_bytes=hash_buffer_bytes,
        ),
        "bounds": {
            "feature_block_size": feature_block_size,
            "maximum_feature_block_size": MAX_FEATURE_BLOCK_SIZE,
            "candidate_sample_limit": candidate_sample_limit,
            "temporary_interval_bytes": interval_bytes,
            "temporary_weight_class_snapshot_bytes": snapshot_bytes,
            "temporary_total_bytes": required_temporary_bytes,
            "temporary_byte_cap": temporary_byte_cap,
            "active_feature_bytes": active_feature_bytes,
            "active_snapshot_shard_buffer_bytes": max(
                (
                    shard.row_count * _SNAPSHOT_RECORD.size
                    for shard in validated_shards
                    if shard.row_count * _SNAPSHOT_RECORD.size
                    <= snapshot_buffer_limit
                ),
                default=0,
            ),
            "active_data_buffer_bytes": active_data_buffer_bytes,
            "hash_buffer_bytes": hash_buffer_bytes,
            "temporary_full_state_deleted_before_publication": True,
            "full_corpus_arrays_materialized": False,
            "processes": 1,
            "threads": 1,
        },
        "base_positive_mass": _reduction_dict(base),
        "candidates": candidate_report,
        "selected": {
            "feature_id": selected_feature_id,
            "polarity": observation.polarity,
            "permitted_polarities": list(permitted),
            "residual_reference": selected.residual,
            "residual_interval": [
                selected.residual_interval.lo,
                selected.residual_interval.hi,
            ],
            "error_reference": selected.error,
            "error_interval": [
                selected.error_interval.lo,
                selected.error_interval.hi,
            ],
            "observed_error_f32_le": _f32_hex(observed_error),
            "observed_score_f32_le": _f32_hex(observed_score),
        },
        "normalization": {
            "pre_update_weights": _reduction_dict(pre_update),
            "staged_observed_weights": _reduction_dict(staged_observed),
            "staged_independent_reference": staged_reference_value,
            "recorded_factor_f32_le": _f32_hex(observed_normalization),
            "recorded_factor_tolerance": factor_vs_staged_tolerance,
            "published_weights": _reduction_dict(published),
            "pre_update_normalized": True,
            "staged_matches_recorded_factor": True,
            "published_normalized": True,
        },
        "update": update_report,
        "accepted": True,
    }
    report_sha256 = _publish_report(target, report)
    return FrozenAuditResult(target, report_sha256, report)


__all__ = [
    "AUDIT_ALGORITHM_VERSION",
    "AUDIT_RUNNER_SCHEMA_VERSION",
    "AuditShard",
    "DEFAULT_CANDIDATE_SAMPLE_LIMIT",
    "DEFAULT_FEATURE_BLOCK_SIZE",
    "DEFAULT_TEMPORARY_BYTE_CAP",
    "FrozenAuditResult",
    "MAX_CANDIDATE_SAMPLE_LIMIT",
    "MAX_FEATURE_BLOCK_SIZE",
    "ProductionObservation",
    "auditor_source_sha256",
    "run_frozen_production_audit",
    "should_audit_frozen_state",
]
