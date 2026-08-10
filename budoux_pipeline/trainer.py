"""Sequential-round, sharded external-memory AdaBoost coordinator."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import re
import secrets
import stat
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .audit_runner import (
    MAX_FEATURE_BLOCK_SIZE as AUDIT_MAX_FEATURE_BLOCK_SIZE,
    AuditShard,
    ProductionObservation,
    run_frozen_production_audit,
    should_audit_frozen_state,
)
from .auditor import AuditError
from .checkpoint import (
    NULL_HASH,
    CheckpointIntegrityError,
    CheckpointState,
    commit_checkpoint,
    recover_checkpoint_for_resume,
)
from .config import ResolvedConfig
from .errors import ArtifactIntegrityError, ConfigurationError
from .events import (
    EventLog,
    EventIntegrityError,
    EventLogState,
    ReplayScoreTable,
    make_event_payload,
    replay_scores,
)
from .fsutil import (
    atomic_write_json,
    canonical_json_bytes,
    create_directory_at,
    open_anchored_directory,
    open_anchored_parent,
    open_regular_file,
    rename_noreplace_at,
    remove_tree_fd,
    verify_anchored_directory,
    verify_named_object,
    write_all,
)
from .metrics import (
    METRIC_SAMPLE_CAPACITY,
    BoundedSeries,
    TrainingMeasurements,
)
from .model import ModelBuildResult, build_weights_and_model
from .numerics import (
    DEFAULT_REDUCTION_CHUNK_VALUES,
    FeatureChoice,
    StreamingF32Tree,
    batched_fixed_tree_reduce,
    batched_residual_errors,
    checkpoint_topology_manifest,
    f32_hex_le,
    from_f32_hex_le,
    residual_error,
    score_from_amount,
    update_amount,
)
from .resources import (
    AUDITOR_INTERVAL_BYTES_PER_FEATURE,
    MINIMUM_SCORE_TABLE_CACHE_BYTES,
    SHARD_CORPUS_METADATA_RESERVATION_BYTES,
    SHARD_METADATA_BYTES_PER_REPRESENTATION,
)
from .runfiles import (
    WORKING_REGISTRY_NAME,
    WORKING_TRANSACTION_NAME,
    load_run_manifest,
    open_run_scratch,
    run_scratch_identity,
    verify_run_scratch_binding,
)
from .storage import (
    StorageError,
    iter_rows_with_weights,
    read_catalogue_feature,
    validate_posting_index_structure,
)
from .telemetry import CohortRSS, ProcessSampler, drain_telemetry
from .workers import (
    QueueCapacityUnavailable,
    WorkerPool,
    recover_registered_workers,
)


F32 = struct.Struct("<f")
WORKING_REGISTRY_SCHEMA = 3
WORKING_TRANSACTION_SCHEMA = 1
_WORKING_TRANSACTION_STATE = "mutation_in_progress"
_MAX_WORKING_AUTHORITY_BYTES = 64 * 1024
_MAX_WORKING_DIRECTORIES = 4096
_MAX_WORKING_RELATIVE_PATH_BYTES = 4096
_WORKING_NONCE = re.compile(r"^[0-9a-f]{32}$")
_METRIC_SERIES_COUNT = 5
_METRIC_SAMPLE_LOGICAL_BYTES = 8
_QUEUE_CAPACITY_POLL_SECONDS = 0.05


class TrainingError(RuntimeError):
    pass


class TrainingIntegrityError(TrainingError):
    pass


def _attempt_cleanup_preserving(
    primary_error: BaseException,
    label: str,
    action: Callable[[], Any],
) -> None:
    try:
        action()
    except BaseException as cleanup_error:
        primary_error.add_note(
            f"{label} also failed: "
            f"{type(cleanup_error).__name__}: {cleanup_error}"
        )


def _finish_score_table(
    table: ReplayScoreTable,
    *,
    primary_error: BaseException | None,
) -> None:
    failures: list[tuple[str, BaseException]] = []
    for label, action in (
        ("score table commit", table.commit),
        ("score table close", table.close),
    ):
        try:
            action()
        except BaseException as cleanup_error:
            failures.append((label, cleanup_error))
    if not failures:
        return
    if primary_error is not None:
        for label, cleanup_error in failures:
            primary_error.add_note(
                f"{label} also failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
        return
    first_label, first_error = failures[0]
    for label, cleanup_error in failures[1:]:
        first_error.add_note(
            f"{label} also failed: "
            f"{type(cleanup_error).__name__}: {cleanup_error}"
        )
    first_error.add_note(f"cleanup operation: {first_label}")
    raise first_error


def _close_descriptor_preserving(
    descriptor: int,
    *,
    label: str,
    primary_error: BaseException | None,
) -> None:
    _close_descriptors_preserving(
        ((label, descriptor),),
        primary_error=primary_error,
    )


def _close_descriptors_preserving(
    descriptors: Iterable[tuple[str, int]],
    *,
    primary_error: BaseException | None,
) -> None:
    failures: list[tuple[str, BaseException]] = []
    for label, descriptor in descriptors:
        try:
            os.close(descriptor)
        except BaseException as close_error:
            failures.append((label, close_error))
    if not failures:
        return
    if primary_error is not None:
        for label, close_error in failures:
            primary_error.add_note(
                f"{label} also failed: "
                f"{type(close_error).__name__}: {close_error}"
            )
        return
    first_label, first_error = failures[0]
    first_error.add_note(f"cleanup operation: {first_label}")
    for label, close_error in failures[1:]:
        first_error.add_note(
            f"{label} also failed: "
            f"{type(close_error).__name__}: {close_error}"
        )
    raise first_error


def _validate_shard_metadata_value(
    value: Any,
    *,
    description: str,
) -> None:
    try:
        logical_bytes = len(canonical_json_bytes(value))
    except (TypeError, ValueError) as exc:
        raise TrainingError(f"{description} is not canonical metadata") from exc
    if logical_bytes > SHARD_METADATA_BYTES_PER_REPRESENTATION:
        raise TrainingError(
            f"{description} exceeds its active-data metadata reservation: "
            f"{logical_bytes} > "
            f"{SHARD_METADATA_BYTES_PER_REPRESENTATION} bytes"
        )


def _validate_queue_metadata_value(
    value: Any,
    *,
    description: str,
    queue_capacity_bytes: int,
) -> None:
    """Bound one logical worker payload before queue framing.

    Retained prepared-shard descriptors have their own 2 KiB per-shard
    reservation.  Ephemeral task and result descriptors instead live under
    the configured aggregate queue/spill byte budget.  ``WorkerPool`` applies
    the stricter final check to the complete framed task/result message.
    """

    try:
        logical_bytes = len(canonical_json_bytes(value))
    except (TypeError, ValueError) as exc:
        raise TrainingError(f"{description} is not canonical metadata") from exc
    if logical_bytes > queue_capacity_bytes:
        raise TrainingError(
            f"{description} exceeds configured queue metadata capacity: "
            f"{logical_bytes} > {queue_capacity_bytes} bytes"
        )


def _active_data_partition(
    config: ResolvedConfig,
    *,
    shard_count: int,
) -> dict[str, int]:
    """Partition the one aggregate corpus-data cap across concurrent uses."""

    if (
        isinstance(shard_count, bool)
        or not isinstance(shard_count, int)
        or shard_count < 1
    ):
        raise TrainingError("prepared shard count is invalid")
    resources = config["resources"]
    active = int(resources["active_data_buffer_bytes"])
    workers = int(resources["workers"])
    feature_block = int(resources["feature_block_size"])
    queue_capacity = int(resources["queue_capacity_bytes"])
    transient_minimum = max(
        queue_capacity,
        workers * 10,
        feature_block * F32.size * 4,
        min(feature_block, AUDIT_MAX_FEATURE_BLOCK_SIZE)
        * AUDITOR_INTERVAL_BYTES_PER_FEATURE,
    )
    minimum_metrics = (
        _METRIC_SERIES_COUNT * _METRIC_SAMPLE_LOGICAL_BYTES
    )
    shard_metadata = (
        shard_count * SHARD_CORPUS_METADATA_RESERVATION_BYTES
    )
    if (
        active
        < shard_metadata
        + transient_minimum
        + MINIMUM_SCORE_TABLE_CACHE_BYTES
        + minimum_metrics
    ):
        raise TrainingError(
            "active_data_buffer_bytes cannot simultaneously cover the "
            "prepared shard inventory, configured queue/feature work, "
            "disk-backed score cache, and bounded metric reservoirs"
        )
    maximum_score_cache = (
        active - shard_metadata - transient_minimum - minimum_metrics
    )
    score_cache = min(
        1024 * 1024,
        maximum_score_cache,
        max(MINIMUM_SCORE_TABLE_CACHE_BYTES, active // 16),
    )
    metric_budget = (
        active - shard_metadata - transient_minimum - score_cache
    )
    metric_capacity = min(
        METRIC_SAMPLE_CAPACITY,
        metric_budget // minimum_metrics,
    )
    if metric_capacity < 1:
        raise TrainingError(
            "active_data_buffer_bytes cannot hold one metric sample per series"
        )
    metric_capacity_bytes = metric_capacity * minimum_metrics
    transient = (
        active - shard_metadata - score_cache - metric_capacity_bytes
    )
    if transient < transient_minimum:
        raise TrainingError("active-data partitioning invariant failed")
    return {
        "schema_version": 1,
        "active_data_limit_bytes": active,
        "metric_capacity_per_series": metric_capacity,
        "metric_reservoir_capacity_bytes": metric_capacity_bytes,
        "score_table_cache_bytes": score_cache,
        "shard_count": shard_count,
        "shard_metadata_bytes_per_shard": (
            SHARD_CORPUS_METADATA_RESERVATION_BYTES
        ),
        "shard_metadata_capacity_bytes": shard_metadata,
        "transient_operation_limit_bytes": transient,
        "transient_operation_minimum_bytes": transient_minimum,
    }


def _aggregate_active_data_report(
    partition: Mapping[str, int],
    worker_report: Mapping[str, int] | None,
) -> dict[str, Any]:
    if worker_report is None:
        raise TrainingError("worker active-data report is missing")
    transient = int(partition["transient_operation_limit_bytes"])
    if (
        worker_report.get("active_data_limit_bytes") != transient
        or worker_report.get("active_data_bytes") != 0
        or worker_report.get("queued_items") != 0
        or worker_report.get("queued_bytes") != 0
        or worker_report.get("spill_bytes") != 0
        or worker_report.get("worker_buffer_bytes") != 0
        or type(worker_report.get("peak_active_data_bytes")) is not int
        or not 0 <= int(worker_report["peak_active_data_bytes"]) <= transient
    ):
        raise TrainingError("worker active-data accounting did not drain safely")
    active = int(partition["active_data_limit_bytes"])
    reserved_total = (
        int(partition["metric_reservoir_capacity_bytes"])
        + int(partition["score_table_cache_bytes"])
        + int(partition["shard_metadata_capacity_bytes"])
        + transient
    )
    if reserved_total != active:
        raise TrainingError("aggregate active-data partition does not close")
    return {
        "schema_version": 2,
        "active_data_limit_bytes": active,
        "active_data_bytes": 0,
        # Static partitioning proves this conservative upper bound even when
        # different transient operations have different observed peaks.
        "peak_active_data_bytes": reserved_total,
        "peak_basis": "sum-of-disjoint-static-capacity-partitions",
        "queued_items": 0,
        "queued_bytes": 0,
        "spill_bytes": 0,
        "worker_buffer_bytes": 0,
        "active_tasks": 0,
        "reservations": dict(partition),
        "worker_transport": dict(worker_report),
    }


def _checkpoint_staged_bytes(
    identities: Sequence[Mapping[str, Any]],
) -> int:
    payload = 0
    for identity in identities:
        size = identity.get("size_bytes")
        if type(size) is not int or size <= 0:
            raise TrainingError("checkpoint weight identity size is invalid")
        payload += size
    # Manifest, CURRENT temporary, directory entries, and a potential compact
    # ancestry anchor are bounded metadata in addition to the complete staged
    # weight payload.
    metadata = max(64 * 1024, len(identities) * 1024)
    return payload + metadata


@dataclass(frozen=True)
class PreparedData:
    feature_count: int
    group_count: int
    expanded_row_count: int
    total_initial_mass: int
    catalogue_path: Path
    catalogue_operational_identity: dict[str, int]
    shards: tuple[dict[str, Any], ...]
    identities: dict[str, Any]


@dataclass(frozen=True)
class DirectoryBinding:
    path: Path
    device: int
    inode: int

    @property
    def identity(self) -> tuple[int, int]:
        return (self.device, self.inode)


@dataclass
class ScratchAuthority:
    run_dir: Path
    path: Path
    descriptor: int
    manifest: Mapping[str, Any] | None
    device: int
    inode: int
    working_registry_identity: tuple[int, int] | None = None
    working_transaction_identity: tuple[int, int] | None = None
    working_transaction_nonce: str | None = None

    @property
    def identity(self) -> tuple[int, int]:
        return (self.device, self.inode)


@dataclass(frozen=True)
class TrainingResult:
    completed_rounds: int
    event_state: EventLogState
    checkpoint: CheckpointState
    model: ModelBuildResult
    report: dict[str, Any]


def _verify_scratch_authority(
    authority: ScratchAuthority,
    *,
    purpose: str,
) -> None:
    try:
        info = os.fstat(authority.descriptor)
        if (
            not stat.S_ISDIR(info.st_mode)
            or (int(info.st_dev), int(info.st_ino)) != authority.identity
        ):
            raise ArtifactIntegrityError(
                "RUN-bound scratch descriptor identity changed"
            )
        if authority.manifest is None:
            if (
                info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o700
            ):
                raise ArtifactIntegrityError(
                    "injected scratch authority has unsafe permissions"
                )
            verify_anchored_directory(
                authority.path,
                authority.descriptor,
                description="injected RUN-bound scratch directory",
            )
        else:
            verify_run_scratch_binding(
                authority.run_dir,
                authority.manifest,
                authority.descriptor,
            )
    except (ArtifactIntegrityError, ConfigurationError, OSError) as exc:
        raise TrainingIntegrityError(
            f"RUN-bound scratch changed before or during {purpose}"
        ) from exc


def _scratch_relative_parts(
    authority: ScratchAuthority,
    path: Path,
) -> tuple[str, ...]:
    target = Path(os.path.abspath(path))
    root = authority.path
    if (
        os.path.commonpath((target, root)) != str(root)
        or target == root.parent
    ):
        raise TrainingIntegrityError(
            f"training scratch path escapes its durable root: {target}"
        )
    try:
        relative = target.relative_to(root)
    except ValueError as exc:
        raise TrainingIntegrityError(
            f"training scratch path escapes its durable root: {target}"
        ) from exc
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise TrainingIntegrityError(
            f"training scratch path is unsafe: {target}"
        )
    return tuple(relative.parts)


def _open_scratch_descendant_directory(
    authority: ScratchAuthority,
    path: Path,
    *,
    purpose: str,
) -> int:
    """Open one existing descendant from the retained scratch descriptor."""

    parts = _scratch_relative_parts(authority, path)
    _verify_scratch_authority(authority, purpose=purpose)
    current_fd = os.dup(authority.descriptor)
    try:
        for component in parts:
            try:
                before = os.stat(
                    component,
                    dir_fd=current_fd,
                    follow_symlinks=False,
                )
            except OSError as exc:
                raise TrainingIntegrityError(
                    f"cannot inspect {purpose}"
                ) from exc
            if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(
                before.st_mode
            ):
                raise TrainingIntegrityError(f"{purpose} is unsafe")
            try:
                child_fd = os.open(
                    component,
                    os.O_RDONLY
                    | getattr(os, "O_DIRECTORY", 0)
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                    dir_fd=current_fd,
                )
            except OSError as exc:
                raise TrainingIntegrityError(
                    f"{purpose} changed while opening"
                ) from exc
            try:
                opened = os.fstat(child_fd)
                after = os.stat(
                    component,
                    dir_fd=current_fd,
                    follow_symlinks=False,
                )
                if (
                    not stat.S_ISDIR(opened.st_mode)
                    or (before.st_dev, before.st_ino)
                    != (opened.st_dev, opened.st_ino)
                    or (opened.st_dev, opened.st_ino)
                    != (after.st_dev, after.st_ino)
                ):
                    raise TrainingIntegrityError(
                        f"{purpose} changed while opening"
                    )
            except BaseException as exc:
                _close_descriptor_preserving(
                    child_fd,
                    label=f"{purpose} child descriptor close",
                    primary_error=exc,
                )
                raise
            previous_fd = current_fd
            current_fd = child_fd
            try:
                os.close(previous_fd)
            except BaseException as exc:
                _close_descriptor_preserving(
                    current_fd,
                    label=f"{purpose} child descriptor close",
                    primary_error=exc,
                )
                current_fd = -1
                raise
        _verify_scratch_authority(authority, purpose=purpose)
        result = current_fd
        current_fd = -1
        return result
    finally:
        if current_fd >= 0:
            _close_descriptor_preserving(
                current_fd,
                label=f"{purpose} descendant descriptor close",
                primary_error=sys.exception(),
            )


def _verify_scratch_descendant_directory(
    authority: ScratchAuthority,
    path: Path,
    descriptor: int,
    *,
    purpose: str,
) -> None:
    check_fd = _open_scratch_descendant_directory(
        authority,
        path,
        purpose=purpose,
    )
    try:
        opened = os.fstat(descriptor)
        checked = os.fstat(check_fd)
        if (opened.st_dev, opened.st_ino) != (
            checked.st_dev,
            checked.st_ino,
        ):
            raise TrainingIntegrityError(
                f"{purpose} changed beneath the RUN-bound scratch"
            )
    finally:
        _close_descriptor_preserving(
            check_fd,
            label=f"{purpose} verification descriptor close",
            primary_error=sys.exception(),
        )


def _restore_quarantined_entry_at(
    parent_fd: int,
    quarantine_name: str,
    original_name: str,
    *,
    purpose: str,
) -> None:
    try:
        rename_noreplace_at(
            parent_fd,
            quarantine_name,
            original_name,
        )
        os.fsync(parent_fd)
    except BaseException as exc:
        raise TrainingError(
            f"{purpose} changed during cleanup; the owned entry was "
            f"preserved as {quarantine_name}"
        ) from exc


def _quarantine_opened_entry_at(
    parent_fd: int,
    name: str,
    opened_fd: int,
    *,
    purpose: str,
) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\x00" in name
    ):
        raise TrainingError(f"{purpose} cleanup name is unsafe")
    quarantine_name: str | None = None
    for _ in range(16):
        candidate = f".trainer-delete-{secrets.token_hex(32)}"
        try:
            rename_noreplace_at(parent_fd, name, candidate)
        except FileExistsError:
            continue
        except FileNotFoundError as exc:
            raise TrainingError(
                f"{purpose} disappeared before quarantine"
            ) from exc
        quarantine_name = candidate
        break
    if quarantine_name is None:
        raise TrainingError(
            f"cannot reserve a private quarantine for {purpose}"
        )
    try:
        verify_named_object(
            parent_fd,
            quarantine_name,
            opened_fd,
            description=f"quarantined {purpose}",
        )
    except BaseException as exc:
        try:
            _restore_quarantined_entry_at(
                parent_fd,
                quarantine_name,
                name,
                purpose=purpose,
            )
        except BaseException as restore_exc:
            exc.add_note(
                "quarantine restoration also failed: "
                f"{type(restore_exc).__name__}: {restore_exc}"
            )
        raise TrainingError(
            f"{purpose} changed before exact deletion"
        ) from exc
    return quarantine_name


def _restore_quarantine_after_failure(
    parent_fd: int,
    quarantine_name: str | None,
    original_name: str,
    *,
    purpose: str,
    primary_error: BaseException,
) -> None:
    if quarantine_name is None:
        return
    try:
        os.stat(
            quarantine_name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    except BaseException as inspect_error:
        primary_error.add_note(
            "quarantine inspection also failed: "
            f"{type(inspect_error).__name__}: {inspect_error}"
        )
        return
    try:
        _restore_quarantined_entry_at(
            parent_fd,
            quarantine_name,
            original_name,
            purpose=purpose,
        )
    except BaseException as restore_error:
        primary_error.add_note(
            "quarantine restoration also failed: "
            f"{type(restore_error).__name__}: {restore_error}"
        )


def _require_no_replacement_at(
    parent_fd: int,
    name: str,
    *,
    purpose: str,
) -> None:
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise TrainingError(
        f"{purpose} replacement appeared during exact deletion"
    )


def _contained_regular_identity(
    path: Path,
    run_dir: Path,
) -> tuple[Path, dict[str, int]]:
    lexical = Path(os.path.abspath(path))
    root = Path(os.path.abspath(run_dir))
    if os.path.commonpath((lexical, root)) != str(root) or lexical == root:
        raise TrainingError(f"prepared artifact escapes run directory: {path}")
    try:
        descriptor = open_regular_file(lexical)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(
            f"prepared artifact is unsafe: {lexical}"
        ) from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise TrainingError(
                f"prepared artifact is not a regular file: {lexical}"
            )
        identity = {
            "device": info.st_dev,
            "inode": info.st_ino,
            "size": info.st_size,
        }
    finally:
        os.close(descriptor)
    return lexical, identity


def _contained_regular(path: Path, run_dir: Path) -> Path:
    return _contained_regular_identity(path, run_dir)[0]


def _open_expected_regular(
    path: Path,
    *,
    expected_identity: tuple[int, int, int] | None = None,
) -> tuple[int, tuple[int, int, int]]:
    try:
        descriptor = open_regular_file(path)
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"training artifact is unsafe: {path}") from exc
    info = os.fstat(descriptor)
    identity = (info.st_dev, info.st_ino, info.st_size)
    if expected_identity is not None and identity != expected_identity:
        os.close(descriptor)
        raise TrainingError(f"training artifact identity changed: {path}")
    return descriptor, identity


def _create_directory(
    path: Path,
    *,
    purpose: str,
    scratch_authority: ScratchAuthority | None = None,
) -> DirectoryBinding:
    path = Path(os.path.abspath(path))
    try:
        parent_fd = (
            _open_scratch_descendant_directory(
                scratch_authority,
                path.parent,
                purpose=f"{purpose} parent",
            )
            if scratch_authority is not None
            else open_anchored_parent(path)
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"unsafe {purpose} parent") from exc
    directory_fd: int | None = None
    try:
        directory_fd = create_directory_at(
            parent_fd,
            path.name,
            mode=0o700,
        )
        if scratch_authority is not None:
            _verify_scratch_descendant_directory(
                scratch_authority,
                path.parent,
                parent_fd,
                purpose=f"{purpose} parent",
            )
        else:
            verify_anchored_directory(
                path.parent,
                parent_fd,
                description=f"{purpose} parent",
            )
        verify_named_object(
            parent_fd,
            path.name,
            directory_fd,
            description=purpose,
        )
        info = os.fstat(directory_fd)
        result = DirectoryBinding(
            path,
            int(info.st_dev),
            int(info.st_ino),
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"{purpose} namespace changed") from exc
    finally:
        descriptors: list[tuple[str, int]] = []
        if directory_fd is not None:
            descriptors.append(
                (f"{purpose} directory descriptor close", directory_fd)
            )
        descriptors.append(
            (f"{purpose} parent descriptor close", parent_fd)
        )
        _close_descriptors_preserving(
            descriptors,
            primary_error=sys.exception(),
        )
    return result


def _fsync_bound_directory(
    binding: DirectoryBinding,
    *,
    purpose: str,
    scratch_authority: ScratchAuthority | None = None,
) -> None:
    try:
        descriptor = (
            _open_scratch_descendant_directory(
                scratch_authority,
                binding.path,
                purpose=purpose,
            )
            if scratch_authority is not None
            else open_anchored_directory(binding.path)
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"unsafe {purpose}") from exc
    try:
        info = os.fstat(descriptor)
        if (info.st_dev, info.st_ino) != binding.identity:
            raise TrainingError(f"{purpose} identity changed")
        os.fsync(descriptor)
        if scratch_authority is not None:
            _verify_scratch_descendant_directory(
                scratch_authority,
                binding.path,
                descriptor,
                purpose=purpose,
            )
        else:
            verify_anchored_directory(
                binding.path,
                descriptor,
                description=purpose,
            )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"{purpose} changed") from exc
    finally:
        os.close(descriptor)


def validate_prepared_contract(
    run_dir: Path, contract: Mapping[str, Any]
) -> PreparedData:
    try:
        feature_count = int(contract["feature_count"])
        group_count = int(contract["group_count"])
        expanded = int(contract["expanded_row_count"])
        total_mass = int(contract["total_initial_mass"])
        catalogue, catalogue_identity = _contained_regular_identity(
            Path(contract["catalogue_path"]),
            run_dir,
        )
        supplied_shards = list(contract["shards"])
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise TrainingError(f"invalid preparation contract: {exc}") from exc
    if not 1 <= feature_count <= 2**32 - 1:
        raise TrainingError("prepared feature count is invalid")
    if group_count <= 0 or expanded <= 0 or total_mass <= 0:
        raise TrainingError("prepared rows or initial mass are empty")
    shards: list[dict[str, Any]] = []
    observed_groups = 0
    observed_expanded = 0
    for expected_id, supplied in enumerate(supplied_shards):
        if int(supplied["shard_id"]) != expected_id:
            raise TrainingError("prepared shard IDs are not contiguous")
        row_count = int(supplied["row_count"])
        expanded_count = int(supplied["expanded_row_count"])
        if not 1 <= row_count <= 2**32 - 1 or expanded_count <= 0:
            raise TrainingError("prepared shard has invalid row counts")
        item = dict(supplied)
        operational_identities: dict[str, dict[str, int]] = {}
        for field in ("rows_path", "postings_path", "posting_index_path"):
            contained, identity = _contained_regular_identity(
                Path(item[field]),
                run_dir,
            )
            item[field] = str(contained)
            operational_identities[field.removesuffix("_path")] = identity
        try:
            posting_count = int(item["posting_count"])
            validate_posting_index_structure(
                item["postings_path"],
                item["posting_index_path"],
                expected_shard_id=expected_id,
                row_count=row_count,
                feature_count=feature_count,
                expected_posting_count=posting_count,
                postings_expected_identity=(
                    operational_identities["postings"]["device"],
                    operational_identities["postings"]["inode"],
                ),
                posting_index_expected_identity=(
                    operational_identities["posting_index"]["device"],
                    operational_identities["posting_index"]["inode"],
                ),
            )
        except (KeyError, TypeError, ValueError, OSError, StorageError) as exc:
            raise TrainingError(
                f"prepared posting/index contract is corrupt: {exc}"
            ) from exc
        for field in ("rows_path", "postings_path", "posting_index_path"):
            _, after_identity = _contained_regular_identity(
                Path(item[field]),
                run_dir,
            )
            identity_key = field.removesuffix("_path")
            if after_identity != operational_identities[identity_key]:
                raise TrainingError(
                    "prepared artifact changed during contract validation"
                )
        item["operational_identities"] = operational_identities
        item["posting_count"] = posting_count
        _validate_shard_metadata_value(
            item,
            description="prepared shard descriptor",
        )
        shards.append(item)
        observed_groups += row_count
        observed_expanded += expanded_count
    if not shards or observed_groups != group_count or observed_expanded != expanded:
        raise TrainingError("prepared shard totals disagree with the contract")
    identities = {
        "final_manifest_hash": contract["final_manifest_hash"],
        "manifests": dict(contract["manifests"]),
        "feature_count": feature_count,
        "group_count": group_count,
        "expanded_row_count": expanded,
        "total_initial_mass": str(total_mass),
    }
    return PreparedData(
        feature_count,
        group_count,
        expanded,
        total_mass,
        catalogue,
        catalogue_identity,
        tuple(shards),
        identities,
    )


def _write_initial_weights(
    prepared: PreparedData,
    directory: DirectoryBinding,
    *,
    scratch_authority: ScratchAuthority | None = None,
) -> tuple[list[Path], list[dict[str, Any]], dict[str, Any]]:
    paths: list[Path] = []
    identities: list[dict[str, Any]] = []
    global_sum = StreamingF32Tree()
    directory_fd = (
        _open_scratch_descendant_directory(
            scratch_authority,
            directory.path,
            purpose="initial weight directory",
        )
        if scratch_authority is not None
        else open_anchored_directory(directory.path)
    )
    try:
        opened_directory = os.fstat(directory_fd)
        if (
            opened_directory.st_dev,
            opened_directory.st_ino,
        ) != directory.identity:
            raise TrainingError(
                "initial weight directory identity changed"
            )
        for shard in prepared.shards:
            shard_id = int(shard["shard_id"])
            output = directory.path / f"weights-{shard_id:08d}.f32"
            digest = hashlib.sha256()
            rows = 0
            zero_count = 0
            subnormal_count = 0
            minimum = math.inf
            maximum = 0.0
            descriptor = os.open(
                output.name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                0o600,
                dir_fd=directory_fd,
            )
            try:
                with os.fdopen(
                    descriptor,
                    "wb",
                    buffering=0,
                    closefd=False,
                ) as stream:
                    rows_identity = shard[
                        "operational_identities"
                    ]["rows"]
                    for row in iter_rows_with_weights(
                        shard["rows_path"],
                        expected_identity=(
                            rows_identity["device"],
                            rows_identity["inode"],
                        ),
                    ):
                        raw = struct.pack("<I", row.initial_weight_bits)
                        value = F32.unpack(raw)[0]
                        if not math.isfinite(value) or value < 0:
                            raise TrainingError(
                                "invalid prepared initial weight"
                            )
                        stream.write(raw)
                        digest.update(raw)
                        global_sum.add(value)
                        if value == 0.0:
                            zero_count += 1
                        elif value < 2.0**-126:
                            subnormal_count += 1
                        minimum = min(minimum, value)
                        maximum = max(maximum, value)
                        rows += 1
                    stream.flush()
                    os.fsync(descriptor)
                verify_named_object(
                    directory_fd,
                    output.name,
                    descriptor,
                    description="initial weight shard",
                )
            finally:
                os.close(descriptor)
            if rows != int(shard["row_count"]):
                raise TrainingError("initial weight row count mismatch")
            identity = {
                "path": output.name,
                "rows": rows,
                "size_bytes": rows * F32.size,
                "sha256": digest.hexdigest(),
                "zero_count": zero_count,
                "subnormal_count": subnormal_count,
                "minimum": minimum,
                "maximum": maximum,
                "dtype": "float32",
                "byte_order": "little",
            }
            paths.append(output)
            identities.append(identity)
        if scratch_authority is not None:
            _verify_scratch_descendant_directory(
                scratch_authority,
                directory.path,
                directory_fd,
                purpose="initial weight directory",
            )
        else:
            verify_anchored_directory(
                directory.path,
                directory_fd,
                description="initial weight directory",
            )
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return paths, identities, {
        "initial_weight_sum_f32_le": f32_hex_le(global_sum.finish()),
        "undeclared_second_normalization": False,
    }


def _working_registry_path(run_dir: Path) -> Path:
    return run_dir / "scratch" / WORKING_REGISTRY_NAME


def _working_transaction_path(run_dir: Path) -> Path:
    return run_dir / "scratch" / WORKING_TRANSACTION_NAME


def _working_object_identity(info: os.stat_result) -> tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _open_private_working_authority_at(
    directory_fd: int,
    name: str,
    *,
    expected_identity: tuple[int, int] | None = None,
    missing_ok: bool = False,
) -> int | None:
    if name not in {WORKING_REGISTRY_NAME, WORKING_TRANSACTION_NAME}:
        raise TrainingIntegrityError("working authority name is unsafe")
    try:
        before = os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        if missing_ok:
            return None
        detail = (
            " disappeared after its identity was pinned"
            if expected_identity is not None
            else " is missing"
        )
        raise TrainingIntegrityError(f"{name}{detail}") from None
    except OSError as exc:
        raise TrainingIntegrityError(
            f"cannot safely inspect {name}"
        ) from exc
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
        or stat.S_IMODE(before.st_mode) != 0o600
        or before.st_size <= 0
        or before.st_size > _MAX_WORKING_AUTHORITY_BYTES
    ):
        raise TrainingIntegrityError(
            f"{name} has unsafe type, ownership, permissions, or size"
        )
    if (
        expected_identity is not None
        and _working_object_identity(before) != expected_identity
    ):
        raise TrainingIntegrityError(f"{name} identity changed")
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=directory_fd,
        )
    except OSError as exc:
        raise TrainingIntegrityError(
            f"{name} changed while opening"
        ) from exc
    try:
        try:
            opened = os.fstat(descriptor)
            if (
                _working_object_identity(opened)
                != _working_object_identity(before)
                or not stat.S_ISREG(opened.st_mode)
                or opened.st_uid != os.getuid()
                or opened.st_nlink != 1
                or stat.S_IMODE(opened.st_mode) != 0o600
                or opened.st_size <= 0
                or opened.st_size > _MAX_WORKING_AUTHORITY_BYTES
            ):
                raise TrainingIntegrityError(
                    f"{name} changed or lost strict private metadata while opening"
                )
            verify_named_object(
                directory_fd,
                name,
                descriptor,
                description=name,
            )
        except TrainingIntegrityError:
            raise
        except (ArtifactIntegrityError, ConfigurationError, OSError) as exc:
            raise TrainingIntegrityError(
                f"{name} changed while opening"
            ) from exc
        result = descriptor
        descriptor = -1
        return result
    finally:
        if descriptor >= 0:
            _close_descriptor_preserving(
                descriptor,
                label=f"{name} descriptor close",
                primary_error=sys.exception(),
            )


def _read_private_working_json_at(
    directory_fd: int,
    name: str,
    descriptor: int,
) -> dict[str, Any]:
    try:
        before = os.fstat(descriptor)
        size = before.st_size
        if size <= 0 or size > _MAX_WORKING_AUTHORITY_BYTES:
            raise TrainingIntegrityError(
                f"{name} has an invalid bounded size"
            )
        content = bytearray()
        while len(content) < size:
            block = os.read(
                descriptor,
                min(8192, size - len(content)),
            )
            if not block:
                raise TrainingIntegrityError(f"{name} is truncated")
            content.extend(block)
        if os.read(descriptor, 1):
            raise TrainingIntegrityError(f"{name} grew during read")
        after = os.fstat(descriptor)
        if (
            _working_object_identity(after)
            != _working_object_identity(before)
            or not stat.S_ISREG(after.st_mode)
            or after.st_uid != os.getuid()
            or after.st_nlink != 1
            or stat.S_IMODE(after.st_mode) != 0o600
            or after.st_size != size
        ):
            raise TrainingIntegrityError(
                f"{name} changed or lost strict private metadata during read"
            )
        verify_named_object(
            directory_fd,
            name,
            descriptor,
            description=name,
        )
    except TrainingIntegrityError:
        raise
    except (ArtifactIntegrityError, ConfigurationError, OSError) as exc:
        raise TrainingIntegrityError(
            f"{name} changed while reading"
        ) from exc
    try:
        value = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingIntegrityError(
            f"{name} is not valid UTF-8 JSON"
        ) from exc
    if (
        not isinstance(value, dict)
        or canonical_json_bytes(value) != bytes(content)
    ):
        raise TrainingIntegrityError(
            f"{name} is not canonical JSON"
        )
    return value


def _validate_working_transaction(
    value: Mapping[str, Any],
    *,
    scratch_identity: tuple[int, int],
) -> str:
    if (
        set(value)
        != {
            "schema_version",
            "scratch_device",
            "scratch_inode",
            "state",
            "transaction_nonce",
        }
        or value.get("schema_version") != WORKING_TRANSACTION_SCHEMA
        or value.get("state") != _WORKING_TRANSACTION_STATE
        or not isinstance(value.get("transaction_nonce"), str)
        or _WORKING_NONCE.fullmatch(value["transaction_nonce"]) is None
        or type(value.get("scratch_device")) is not int
        or type(value.get("scratch_inode")) is not int
        or (
            int(value["scratch_device"]),
            int(value["scratch_inode"]),
        )
        != scratch_identity
    ):
        raise TrainingIntegrityError(
            "working transaction marker is invalid or scratch-mismatched"
        )
    return str(value["transaction_nonce"])


def _validated_working_registry(
    value: Mapping[str, Any],
    run_dir: Path,
    *,
    scratch_identity: tuple[int, int],
) -> tuple[str, list[tuple[Path, tuple[int, int]]]]:
    if (
        set(value)
        != {
            "directories",
            "schema_version",
            "scratch_device",
            "scratch_inode",
            "transaction_nonce",
        }
        or value.get("schema_version") != WORKING_REGISTRY_SCHEMA
        or not isinstance(value.get("transaction_nonce"), str)
        or _WORKING_NONCE.fullmatch(value["transaction_nonce"]) is None
        or type(value.get("scratch_device")) is not int
        or type(value.get("scratch_inode")) is not int
        or (
            int(value["scratch_device"]),
            int(value["scratch_inode"]),
        )
        != scratch_identity
        or not isinstance(value.get("directories"), list)
        or not 1 <= len(value["directories"]) <= _MAX_WORKING_DIRECTORIES
    ):
        raise TrainingIntegrityError(
            "working registry fields or scratch identity are invalid"
        )
    scratch = Path(os.path.abspath(run_dir / "scratch"))
    directories: list[tuple[Path, tuple[int, int]]] = []
    observed_paths: set[str] = set()
    for entry in value["directories"]:
        if (
            type(entry) is not dict
            or set(entry) != {"device", "inode", "path"}
            or type(entry.get("device")) is not int
            or entry["device"] < 0
            or type(entry.get("inode")) is not int
            or entry["inode"] <= 0
            or not isinstance(entry.get("path"), str)
            or not entry["path"]
            or len(entry["path"].encode("utf-8"))
            > _MAX_WORKING_RELATIVE_PATH_BYTES
            or entry["path"] in observed_paths
        ):
            raise TrainingIntegrityError(
                "working registry contains an invalid bounded entry"
            )
        relative = Path(entry["path"])
        if (
            relative.is_absolute()
            or relative.as_posix() != entry["path"]
            or len(relative.parts) != 2
            or relative.parts[0] != "scratch"
            or relative.parts[1] in {"", ".", ".."}
        ):
            raise TrainingIntegrityError(
                "working registry contains an unsafe path"
            )
        target = Path(os.path.abspath(run_dir / relative))
        if (
            target.parent != scratch
            or target == scratch
        ):
            raise TrainingIntegrityError(
                "working registry target escapes scratch"
            )
        observed_paths.add(entry["path"])
        directories.append(
            (
                target,
                (int(entry["device"]), int(entry["inode"])),
            )
        )
    return str(value["transaction_nonce"]), directories


def _publish_private_working_json_noreplace(
    authority: ScratchAuthority,
    name: str,
    value: Mapping[str, Any],
) -> tuple[int, int]:
    data = canonical_json_bytes(value)
    if not 0 < len(data) <= _MAX_WORKING_AUTHORITY_BYTES:
        raise TrainingIntegrityError(
            f"{name} exceeds its bounded authority size"
        )
    _verify_scratch_authority(
        authority,
        purpose=f"{name} publication",
    )
    temporary_name = f".{name}.tmp-{secrets.token_hex(32)}"
    descriptor = os.open(
        temporary_name,
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
        0o600,
        dir_fd=authority.descriptor,
    )
    published = False
    primary_error: BaseException | None = None
    try:
        os.fchmod(descriptor, 0o600)
        write_all(descriptor, data)
        os.fsync(descriptor)
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size != len(data)
        ):
            raise TrainingIntegrityError(
                f"{name} temporary identity is unsafe"
            )
        verify_named_object(
            authority.descriptor,
            temporary_name,
            descriptor,
            description=f"{name} temporary",
        )
        _verify_scratch_authority(
            authority,
            purpose=f"{name} publication",
        )
        rename_noreplace_at(
            authority.descriptor,
            temporary_name,
            name,
        )
        published = True
        final_info = verify_named_object(
            authority.descriptor,
            name,
            descriptor,
            description=name,
        )
        os.fsync(authority.descriptor)
        _verify_scratch_authority(
            authority,
            purpose=f"{name} publication",
        )
        return _working_object_identity(final_info)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if not published:
            try:
                verify_named_object(
                    authority.descriptor,
                    temporary_name,
                    descriptor,
                    description=f"{name} temporary",
                )
                os.unlink(
                    temporary_name,
                    dir_fd=authority.descriptor,
                )
            except FileNotFoundError:
                pass
            except BaseException as cleanup_error:
                if primary_error is not None:
                    primary_error.add_note(
                        f"{name} temporary cleanup also failed: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
                else:
                    raise
        _close_descriptor_preserving(
            descriptor,
            label=f"{name} publication descriptor close",
            primary_error=primary_error or sys.exception(),
        )


def _begin_working_transaction(
    authority: ScratchAuthority,
) -> str:
    if (
        authority.working_transaction_identity is not None
        or authority.working_transaction_nonce is not None
    ):
        raise TrainingIntegrityError(
            "a working transaction is already active"
        )
    existing = _open_private_working_authority_at(
        authority.descriptor,
        WORKING_TRANSACTION_NAME,
        missing_ok=True,
    )
    if existing is not None:
        os.close(existing)
        raise TrainingIntegrityError(
            "a prior working transaction requires recovery"
        )
    nonce = secrets.token_hex(16)
    identity = _publish_private_working_json_noreplace(
        authority,
        WORKING_TRANSACTION_NAME,
        {
            "schema_version": WORKING_TRANSACTION_SCHEMA,
            "state": _WORKING_TRANSACTION_STATE,
            "transaction_nonce": nonce,
            "scratch_device": authority.device,
            "scratch_inode": authority.inode,
        },
    )
    authority.working_transaction_identity = identity
    authority.working_transaction_nonce = nonce
    return nonce


def _finish_working_transaction(
    authority: ScratchAuthority,
) -> None:
    identity = authority.working_transaction_identity
    nonce = authority.working_transaction_nonce
    if identity is None or nonce is None:
        raise TrainingIntegrityError("working transaction is not active")
    _unlink_regular_file(
        _working_transaction_path(authority.run_dir),
        purpose="working transaction marker",
        missing_ok=False,
        expected_identity=identity,
        scratch_authority=authority,
    )
    authority.working_transaction_identity = None
    authority.working_transaction_nonce = None


def _remove_directory_tree(
    path: Path,
    *,
    purpose: str,
    missing_ok: bool = True,
    expected_identity: tuple[int, int] | None = None,
    scratch_authority: ScratchAuthority | None = None,
) -> bool:
    """Remove exactly one descriptor-bound tree without following symlinks."""

    path = Path(path)
    try:
        parent_fd = (
            _open_scratch_descendant_directory(
                scratch_authority,
                path.parent,
                purpose=f"{purpose} parent",
            )
            if scratch_authority is not None
            else open_anchored_parent(path)
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"unsafe {purpose} parent: {exc}") from exc
    directory_fd: int | None = None
    try:
        try:
            before = os.stat(
                path.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            if missing_ok:
                return False
            raise TrainingError(f"{purpose} does not exist") from None
        if (
            expected_identity is not None
            and (before.st_dev, before.st_ino) != expected_identity
        ):
            raise TrainingError(f"{purpose} changed before cleanup")
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(before.st_mode):
            raise TrainingError(f"{purpose} cleanup target is unsafe")
        directory_fd = os.open(
            path.name,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        opened = os.fstat(directory_fd)
        if opened.st_dev != before.st_dev or opened.st_ino != before.st_ino:
            raise TrainingError(f"{purpose} changed while opening")
        quarantine_name: str | None = None
        try:
            if scratch_authority is not None:
                _verify_scratch_descendant_directory(
                    scratch_authority,
                    path.parent,
                    parent_fd,
                    purpose=f"{purpose} parent",
                )
            else:
                verify_anchored_directory(
                    path.parent,
                    parent_fd,
                    description=f"{purpose} parent",
                )
            verify_named_object(
                parent_fd,
                path.name,
                directory_fd,
                description=purpose,
            )
            quarantine_name = _quarantine_opened_entry_at(
                parent_fd,
                path.name,
                directory_fd,
                purpose=purpose,
            )
            verify_named_object(
                parent_fd,
                quarantine_name,
                directory_fd,
                description=f"quarantined {purpose}",
            )
            remove_tree_fd(directory_fd)
            verify_named_object(
                parent_fd,
                quarantine_name,
                directory_fd,
                description=f"quarantined {purpose}",
            )
            os.rmdir(quarantine_name, dir_fd=parent_fd)
            quarantine_name = None
            os.fsync(parent_fd)
            _require_no_replacement_at(
                parent_fd,
                path.name,
                purpose=purpose,
            )
        except BaseException as exc:
            _restore_quarantine_after_failure(
                parent_fd,
                quarantine_name,
                path.name,
                purpose=purpose,
                primary_error=exc,
            )
            if isinstance(exc, TrainingError):
                raise
            raise TrainingError(
                f"{purpose} changed during cleanup"
            ) from exc
        try:
            if scratch_authority is not None:
                _verify_scratch_descendant_directory(
                    scratch_authority,
                    path.parent,
                    parent_fd,
                    purpose=f"{purpose} parent",
                )
            else:
                verify_anchored_directory(
                    path.parent,
                    parent_fd,
                    description=f"{purpose} parent",
                )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise TrainingError(
                f"{purpose} parent changed during cleanup"
            ) from exc
        return True
    except TrainingError:
        raise
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"{purpose} changed during cleanup") from exc
    except OSError as exc:
        raise TrainingError(f"cannot safely remove {purpose}: {exc}") from exc
    finally:
        descriptors: list[tuple[str, int]] = []
        if directory_fd is not None:
            descriptors.append(
                (f"{purpose} directory descriptor close", directory_fd)
            )
        descriptors.append(
            (f"{purpose} parent descriptor close", parent_fd)
        )
        _close_descriptors_preserving(
            descriptors,
            primary_error=sys.exception(),
        )


def _unlink_regular_file(
    path: Path,
    *,
    purpose: str,
    missing_ok: bool = True,
    expected_identity: tuple[int, int] | None = None,
    scratch_authority: ScratchAuthority | None = None,
) -> bool:
    path = Path(path)
    try:
        parent_fd = (
            _open_scratch_descendant_directory(
                scratch_authority,
                path.parent,
                purpose=f"{purpose} parent",
            )
            if scratch_authority is not None
            else open_anchored_parent(path)
        )
    except (ArtifactIntegrityError, ConfigurationError) as exc:
        raise TrainingError(f"unsafe {purpose} parent: {exc}") from exc
    descriptor: int | None = None
    try:
        try:
            before = os.stat(
                path.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            if missing_ok:
                return False
            raise TrainingError(f"{purpose} does not exist") from None
        if (
            expected_identity is not None
            and (before.st_dev, before.st_ino) != expected_identity
        ):
            raise TrainingError(f"{purpose} changed before cleanup")
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise TrainingError(f"unsafe {purpose} cleanup target")
        descriptor = os.open(
            path.name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        opened = os.fstat(descriptor)
        if opened.st_dev != before.st_dev or opened.st_ino != before.st_ino:
            raise TrainingError(f"{purpose} changed while opening")
        try:
            verify_named_object(
                parent_fd,
                path.name,
                descriptor,
                description=purpose,
            )
            if scratch_authority is not None:
                _verify_scratch_descendant_directory(
                    scratch_authority,
                    path.parent,
                    parent_fd,
                    purpose=f"{purpose} parent",
                )
            else:
                verify_anchored_directory(
                    path.parent,
                    parent_fd,
                    description=f"{purpose} parent",
                )
        except (ArtifactIntegrityError, ConfigurationError) as exc:
            raise TrainingError(
                f"{purpose} changed during cleanup"
            ) from exc
        quarantine_name: str | None = None
        try:
            quarantine_name = _quarantine_opened_entry_at(
                parent_fd,
                path.name,
                descriptor,
                purpose=purpose,
            )
            verify_named_object(
                parent_fd,
                quarantine_name,
                descriptor,
                description=f"quarantined {purpose}",
            )
            os.unlink(quarantine_name, dir_fd=parent_fd)
            quarantine_name = None
            os.fsync(parent_fd)
            _require_no_replacement_at(
                parent_fd,
                path.name,
                purpose=purpose,
            )
        except BaseException as exc:
            _restore_quarantine_after_failure(
                parent_fd,
                quarantine_name,
                path.name,
                purpose=purpose,
                primary_error=exc,
            )
            if isinstance(exc, TrainingError):
                raise
            raise TrainingError(
                f"{purpose} changed during exact deletion"
            ) from exc
        if scratch_authority is not None:
            _verify_scratch_descendant_directory(
                scratch_authority,
                path.parent,
                parent_fd,
                purpose=f"{purpose} parent",
            )
        return True
    except TrainingError:
        raise
    except OSError as exc:
        raise TrainingError(f"cannot safely remove {purpose}: {exc}") from exc
    finally:
        descriptors: list[tuple[str, int]] = []
        if descriptor is not None:
            descriptors.append(
                (f"{purpose} file descriptor close", descriptor)
            )
        descriptors.append(
            (f"{purpose} parent descriptor close", parent_fd)
        )
        _close_descriptors_preserving(
            descriptors,
            primary_error=sys.exception(),
        )


def _set_working_registry(
    run_dir: Path,
    directories: Sequence[DirectoryBinding],
    *,
    scratch_authority: ScratchAuthority | None = None,
) -> None:
    if not 1 <= len(directories) <= _MAX_WORKING_DIRECTORIES:
        raise TrainingError(
            "working registry requires a nonempty bounded directory cohort"
        )
    entries: list[dict[str, int | str]] = []
    observed_paths: set[str] = set()
    for directory in directories:
        path = Path(os.path.abspath(directory.path))
        scratch = Path(os.path.abspath(run_dir / "scratch"))
        if (
            path.parent != scratch
            or path == scratch
        ):
            raise TrainingError("working directory escapes run scratch")
        if (
            type(directory.device) is not int
            or directory.device < 0
            or type(directory.inode) is not int
            or directory.inode <= 0
        ):
            raise TrainingError("working directory identity is invalid")
        relative = path.relative_to(run_dir).as_posix()
        if (
            len(relative.encode("utf-8"))
            > _MAX_WORKING_RELATIVE_PATH_BYTES
            or relative in observed_paths
        ):
            raise TrainingError(
                "working directory path is duplicate or exceeds its bound"
            )
        observed_paths.add(relative)
        entries.append(
            {
                "device": directory.device,
                "inode": directory.inode,
                "path": relative,
            }
        )

    owned_authority = scratch_authority is None
    if scratch_authority is None:
        scratch_path = Path(os.path.abspath(run_dir / "scratch"))
        scratch_fd = open_anchored_directory(scratch_path)
        info = os.fstat(scratch_fd)
        scratch_authority = ScratchAuthority(
            run_dir=Path(os.path.abspath(run_dir)),
            path=scratch_path,
            descriptor=scratch_fd,
            manifest=None,
            device=int(info.st_dev),
            inode=int(info.st_ino),
        )
    else:
        scratch_fd = -1
    primary_error: BaseException | None = None
    try:
        if scratch_authority.working_registry_identity is not None:
            raise TrainingIntegrityError(
                "working registry already exists; updates may not replace it"
            )
        if scratch_authority.working_transaction_nonce is None:
            _begin_working_transaction(scratch_authority)
        nonce = scratch_authority.working_transaction_nonce
        assert nonce is not None
        identity = _publish_private_working_json_noreplace(
            scratch_authority,
            WORKING_REGISTRY_NAME,
            {
                "schema_version": WORKING_REGISTRY_SCHEMA,
                "transaction_nonce": nonce,
                "scratch_device": scratch_authority.device,
                "scratch_inode": scratch_authority.inode,
                "directories": entries,
            },
        )
        scratch_authority.working_registry_identity = identity
        _finish_working_transaction(scratch_authority)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if owned_authority:
            _close_descriptor_preserving(
                scratch_fd,
                label="working registry scratch descriptor close",
                primary_error=primary_error or sys.exception(),
            )


def cleanup_registered_working(
    run_dir: Path,
    *,
    scratch_authority: ScratchAuthority | None = None,
) -> int:
    owned_authority = scratch_authority is None
    if scratch_authority is None:
        scratch_path = Path(os.path.abspath(run_dir / "scratch"))
        scratch_fd = open_anchored_directory(scratch_path)
        scratch_info = os.fstat(scratch_fd)
        scratch_authority = ScratchAuthority(
            run_dir=Path(os.path.abspath(run_dir)),
            path=scratch_path,
            descriptor=scratch_fd,
            manifest=None,
            device=int(scratch_info.st_dev),
            inode=int(scratch_info.st_ino),
        )
    else:
        scratch_fd = -1
    registry_fd: int | None = None
    marker_fd: int | None = None
    primary_error: BaseException | None = None
    try:
        _verify_scratch_authority(
            scratch_authority,
            purpose="working recovery",
        )
        marker_fd = _open_private_working_authority_at(
            scratch_authority.descriptor,
            WORKING_TRANSACTION_NAME,
            expected_identity=(
                scratch_authority.working_transaction_identity
            ),
            missing_ok=(
                scratch_authority.working_transaction_identity is None
            ),
        )
        marker_nonce: str | None = None
        marker_identity: tuple[int, int] | None = None
        if marker_fd is not None:
            marker_identity = _working_object_identity(
                os.fstat(marker_fd)
            )
            marker_nonce = _validate_working_transaction(
                _read_private_working_json_at(
                    scratch_authority.descriptor,
                    WORKING_TRANSACTION_NAME,
                    marker_fd,
                ),
                scratch_identity=scratch_authority.identity,
            )
        registry_fd = _open_private_working_authority_at(
            scratch_authority.descriptor,
            WORKING_REGISTRY_NAME,
            expected_identity=scratch_authority.working_registry_identity,
            missing_ok=(
                scratch_authority.working_registry_identity is None
            ),
        )
        if registry_fd is None:
            if marker_fd is not None:
                raise TrainingIntegrityError(
                    "working transaction has no complete registry; "
                    "manual cleanup is required"
                )
            return 0
        registry_nonce, directories = _validated_working_registry(
            _read_private_working_json_at(
                scratch_authority.descriptor,
                WORKING_REGISTRY_NAME,
                registry_fd,
            ),
            run_dir,
            scratch_identity=scratch_authority.identity,
        )
        if marker_nonce is not None and marker_nonce != registry_nonce:
            raise TrainingIntegrityError(
                "working transaction and registry do not match; "
                "manual cleanup is required"
            )
        if marker_fd is not None:
            assert marker_identity is not None
            _unlink_regular_file(
                _working_transaction_path(run_dir),
                purpose="working transaction marker",
                missing_ok=False,
                expected_identity=marker_identity,
                scratch_authority=scratch_authority,
            )
            scratch_authority.working_transaction_identity = None
            scratch_authority.working_transaction_nonce = None
        removed = 0
        for target, identity in directories:
            removed += int(
                _remove_directory_tree(
                    target,
                    purpose="registered working directory",
                    expected_identity=identity,
                    scratch_authority=scratch_authority,
                )
            )
        quarantine_name: str | None = None
        try:
            quarantine_name = _quarantine_opened_entry_at(
                scratch_authority.descriptor,
                WORKING_REGISTRY_NAME,
                registry_fd,
                purpose="working registry",
            )
            verify_named_object(
                scratch_authority.descriptor,
                quarantine_name,
                registry_fd,
                description="quarantined working registry",
            )
            os.unlink(
                quarantine_name,
                dir_fd=scratch_authority.descriptor,
            )
            quarantine_name = None
            os.fsync(scratch_authority.descriptor)
            _require_no_replacement_at(
                scratch_authority.descriptor,
                WORKING_REGISTRY_NAME,
                purpose="working registry",
            )
        except BaseException as exc:
            _restore_quarantine_after_failure(
                scratch_authority.descriptor,
                quarantine_name,
                WORKING_REGISTRY_NAME,
                purpose="working registry",
                primary_error=exc,
            )
            if isinstance(exc, TrainingError):
                raise
            raise TrainingError(
                "working registry changed during exact deletion"
            ) from exc
        scratch_authority.working_registry_identity = None
        _verify_scratch_authority(
            scratch_authority,
            purpose="working recovery completion",
        )
        return removed
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        descriptors: list[tuple[str, int]] = []
        if registry_fd is not None:
            descriptors.append(("working registry descriptor close", registry_fd))
        if marker_fd is not None:
            descriptors.append(("working transaction descriptor close", marker_fd))
        if owned_authority:
            descriptors.append(("working recovery scratch descriptor close", scratch_fd))
        _close_descriptors_preserving(
            descriptors,
            primary_error=primary_error or sys.exception(),
        )


def _weight_paths_from_checkpoint(state: CheckpointState) -> list[Path]:
    return [
        state.directory / "weights" / item["path"]
        for item in state.manifest["weight_shards"]
    ]


def _validated_operational_identity(
    value: Mapping[str, Any],
    *,
    description: str,
    expected_size: int | None = None,
) -> dict[str, int]:
    if type(value) is not dict or set(value) != {
        "device",
        "inode",
        "size",
    }:
        raise TrainingIntegrityError(
            f"{description} operational identity is invalid"
        )
    result: dict[str, int] = {}
    for field in ("device", "inode", "size"):
        observed = value[field]
        if type(observed) is not int or observed < 0:
            raise TrainingIntegrityError(
                f"{description} operational identity is invalid"
            )
        result[field] = observed
    if expected_size is not None and result["size"] != expected_size:
        raise TrainingIntegrityError(
            f"{description} operational size changed"
        )
    return result


def _weight_operational_identities_from_checkpoint(
    state: CheckpointState,
) -> list[dict[str, int]]:
    manifest_shards = state.manifest["weight_shards"]
    supplied = state.weight_operational_identities
    if len(supplied) != len(manifest_shards):
        raise TrainingIntegrityError(
            "checkpoint weight operational identity count changed"
        )
    return [
        _validated_operational_identity(
            identity,
            description=f"checkpoint weight shard {index}",
            expected_size=int(manifest_shards[index]["size_bytes"]),
        )
        for index, identity in enumerate(supplied)
    ]


class _Coordinator:
    def __init__(
        self,
        config: ResolvedConfig,
        run_dir: Path,
        prepared: PreparedData,
        runtime_fingerprint: Mapping[str, Any],
        implementation_digest: str,
        transient_active_data_bytes: int,
        expected_scratch_identity: tuple[int, int],
        scratch_authority: ScratchAuthority,
        spill_root: Path,
        expected_spill_root_identity: tuple[int, int],
    ) -> None:
        self.config = config
        self.run_dir = run_dir
        self.prepared = prepared
        self.runtime_fingerprint = dict(runtime_fingerprint)
        self.implementation_digest = implementation_digest
        self.transient_active_data_bytes = int(
            transient_active_data_bytes
        )
        self.expected_scratch_identity = expected_scratch_identity
        self.scratch_authority = scratch_authority
        self.spill_root = Path(spill_root)
        self.expected_spill_root_identity = (
            expected_spill_root_identity
        )
        resources = config["resources"]
        active_buffer_bytes = self.transient_active_data_bytes
        if active_buffer_bytes < 10:
            raise TrainingError(
                "active_data_buffer_bytes cannot hold one bounded weight-update value"
            )
        self.worker_chunk_values = max(
            1,
            min(
                4096,
                active_buffer_bytes
                // (max(1, int(resources["workers"])) * 10),
            ),
        )
        block_bytes = int(resources["feature_block_size"]) * F32.size
        if block_bytes > active_buffer_bytes:
            raise TrainingError(
                "feature block allocation exceeds active_data_buffer_bytes"
            )
        self.context = multiprocessing.get_context("spawn")
        self.telemetry_queue = self.context.Queue()
        self.cohort = CohortRSS(int(resources["rss_cap_bytes"]))
        self.coordinator_identity = f"coordinator:{secrets.token_hex(12)}"
        self.coordinator_sampler = ProcessSampler(
            "coordinator",
            self.coordinator_identity,
            self.telemetry_queue.put,
        )
        self.generation_nonce = secrets.token_hex(16)
        self.pool: WorkerPool | None = None
        self.active_data_buffer_report: dict[str, int] | None = None

    def __enter__(self) -> "_Coordinator":
        self.coordinator_sampler.start()
        drain_telemetry(self.telemetry_queue, self.cohort)
        if self.cohort.maximum_cohort_sum_bytes > self.cohort.cap_bytes:
            raise TrainingError("idle coordinator RSS already exceeds configured cap")
        resources = self.config["resources"]
        self.pool = WorkerPool(
            workers=int(resources["workers"]),
            run_scratch=self.run_dir / "scratch",
            queue_capacity_items=int(resources["queue_capacity_items"]),
            queue_capacity_bytes=int(resources["queue_capacity_bytes"]),
            queue_message_bytes=int(resources["queue_message_bytes"]),
            active_data_buffer_bytes=int(
                self.transient_active_data_bytes
            ),
            telemetry_queue=self.telemetry_queue,
            generation_nonce=self.generation_nonce,
            expected_scratch_identity=self.expected_scratch_identity,
            spill_root=self.spill_root,
            expected_spill_root_identity=(
                self.expected_spill_root_identity
            ),
        ).start()
        return self

    def _drain_until_final(
        self,
        expected: set[str],
        timeout: float = 2.0,
    ) -> None:
        deadline = time.monotonic() + timeout
        while (
            not expected.issubset(self.cohort.final_identities)
            and time.monotonic() < deadline
        ):
            if drain_telemetry(self.telemetry_queue, self.cohort) == 0:
                time.sleep(0.01)
        drain_telemetry(self.telemetry_queue, self.cohort)
        if not expected.issubset(self.cohort.final_identities):
            self.cohort.mark_incomplete()

    def close_workers(self) -> None:
        if self.pool is None:
            return
        expected = {
            f"{self.generation_nonce}:worker:{worker_id}"
            for worker_id in range(int(self.config["resources"]["workers"]))
        }
        try:
            self.active_data_buffer_report = self.pool.occupancy()
            self.pool.close(
                progress_callback=lambda: drain_telemetry(
                    self.telemetry_queue,
                    self.cohort,
                )
            )
        except BaseException:
            self.cohort.mark_incomplete()
            raise
        finally:
            self.pool = None
        self._drain_until_final(expected)

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> None:
        error: BaseException | None = None
        if self.pool is not None:
            try:
                self.close_workers()
            except BaseException as exc:
                error = exc
        try:
            self.coordinator_sampler.close()
        except BaseException as exc:
            self.cohort.mark_incomplete()
            if error is None:
                error = exc
        self._drain_until_final({self.coordinator_identity})
        if not self.cohort.telemetry_complete:
            incomplete_report = self.cohort.report()
            incomplete_diagnostics = {
                "cohort_complete_flag": self.cohort.complete,
                "current_identities": sorted(self.cohort.current),
                "final_identities": incomplete_report[
                    "final_identities"
                ],
                "identity_summaries": incomplete_report[
                    "identity_summaries"
                ],
            }
            self.cohort.mark_incomplete()
            if error is None:
                error = TrainingError(
                    "process RSS telemetry remained incomplete at normal exit; "
                    "diagnostics="
                    + json.dumps(
                        incomplete_diagnostics,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
        if self.cohort.violations and error is None:
            error = TrainingError("aggregate process RSS cap was exceeded")
        if error is not None and exception is None:
            raise error

    def _run_tasks(
        self, operation: str, payloads: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        assert self.pool is not None
        capacity = min(
            int(self.config["resources"]["workers"]),
            int(self.config["resources"]["queue_capacity_items"]),
        )
        queue_capacity_bytes = int(
            self.config["resources"]["queue_capacity_bytes"]
        )
        ordered: list[dict[str, Any]] = []
        for start in range(0, len(payloads), capacity):
            batch = payloads[start : start + capacity]
            for payload in batch:
                _validate_queue_metadata_value(
                    {
                        **payload,
                        "buffer_chunk_values": self.worker_chunk_values,
                    },
                    description=f"worker {operation} task descriptor",
                    queue_capacity_bytes=queue_capacity_bytes,
                )
            try:
                task_ids: list[int] = []
                pending: set[int] = set()
                results: dict[int, dict[str, Any]] = {}
                next_payload = 0
                while next_payload < len(batch):
                    try:
                        task_id = self.pool.submit(
                            operation,
                            {
                                **batch[next_payload],
                                "buffer_chunk_values": (
                                    self.worker_chunk_values
                                ),
                            },
                        )
                    except QueueCapacityUnavailable:
                        if not pending:
                            raise
                        # Task and result spills share the configured byte
                        # budget.  A worker may either consume the preceding
                        # task (freeing capacity without a result yet) or
                        # finish and publish a result that only this
                        # coordinator can release.  Polling one expected
                        # result before retrying handles both states without
                        # relaxing the cap or serializing every batch.
                        completed = self.pool.collect_one(
                            pending,
                            timeout=_QUEUE_CAPACITY_POLL_SECONDS,
                        )
                        if completed is not None:
                            completed_id, completed_result = completed
                            pending.remove(completed_id)
                            results[completed_id] = completed_result
                        continue
                    task_ids.append(task_id)
                    pending.add(task_id)
                    next_payload += 1
                if pending:
                    results.update(self.pool.collect(pending))
            except (OSError, RuntimeError, ValueError) as exc:
                raise TrainingError(
                    f"worker cohort failed during {operation}: {exc}"
                ) from exc
            for task_id in task_ids:
                result = results[task_id]
                if not result.get("ok"):
                    raise TrainingError(
                        f"worker {result.get('worker_id')} {operation} failed: "
                        f"{result.get('error_type')}: {result.get('error')}"
                    )
                value = result["value"]
                _validate_queue_metadata_value(
                    value,
                    description=f"worker {operation} result descriptor",
                    queue_capacity_bytes=queue_capacity_bytes,
                )
                ordered.append(value)
            drain_telemetry(self.telemetry_queue, self.cohort)
            if self.cohort.violations:
                raise TrainingError("aggregate process RSS cap was exceeded")
        return ordered

    def select_feature(
        self,
        weights: Sequence[Path],
        weight_operational_identities: Sequence[Mapping[str, Any]],
        round_dir: Path,
        round_operational_identity: Mapping[str, int],
    ) -> tuple[FeatureChoice, dict[str, int]]:
        if (
            len(weights) != len(self.prepared.shards)
            or len(weight_operational_identities)
            != len(self.prepared.shards)
        ):
            raise TrainingIntegrityError(
                "current weight shard topology changed"
            )
        base_payloads = [
            {
                "rows_path": shard["rows_path"],
                "weights_path": str(weights[index]),
                "weights_operational_identity": (
                    _validated_operational_identity(
                        weight_operational_identities[index],
                        description=f"current weight shard {index}",
                        expected_size=int(shard["row_count"]) * F32.size,
                    )
                ),
                "row_count": shard["row_count"],
                "operational_identities": shard[
                    "operational_identities"
                ],
            }
            for index, shard in enumerate(self.prepared.shards)
        ]
        base_results = self._run_tasks("base", base_payloads)
        base_tree = StreamingF32Tree()
        bytes_read = 0
        bytes_written = 0
        for result in base_results:
            base_tree.add(from_f32_hex_le(result["base_f32_le"]))
            bytes_read += int(result["bytes_read"])
        base = base_tree.finish()

        best: FeatureChoice | None = None
        block_size = int(self.config["resources"]["feature_block_size"])
        class_operational_identities: list[dict[str, int] | None] = [
            None for _ in self.prepared.shards
        ]
        task_root = round_dir / "contributions"
        task_root_binding = _create_directory(
            task_root,
            purpose="feature contribution root",
            scratch_authority=self.scratch_authority,
        )
        try:
            for feature_start in range(0, self.prepared.feature_count, block_size):
                feature_end = min(
                    self.prepared.feature_count, feature_start + block_size
                )
                block_dir = task_root / f"block-{feature_start:010d}"
                block_dir_binding = _create_directory(
                    block_dir,
                    purpose="feature contribution block",
                    scratch_authority=self.scratch_authority,
                )
                payloads: list[dict[str, Any]] = []
                for index, shard in enumerate(self.prepared.shards):
                    shard_buffer_bytes = int(shard["row_count"]) * (
                        F32.size + 1
                    )
                    if (
                        shard_buffer_bytes
                        + self.worker_chunk_values * F32.size * 2
                        > self.transient_active_data_bytes
                    ):
                        shard_buffer_bytes = 0
                    payload: dict[str, Any] = {
                        "rows_path": shard["rows_path"],
                        "postings_path": shard["postings_path"],
                        "posting_index_path": shard["posting_index_path"],
                        "weights_path": str(weights[index]),
                        "weights_operational_identity": (
                            _validated_operational_identity(
                                weight_operational_identities[index],
                                description=(
                                    f"current weight shard {index}"
                                ),
                                expected_size=(
                                    int(shard["row_count"]) * F32.size
                                ),
                            )
                        ),
                        "class_path": str(
                            task_root
                            / f"classes-{index:08d}.u8"
                        ),
                        "class_parent_operational_identity": {
                            "device": task_root_binding.device,
                            "inode": task_root_binding.inode,
                        },
                        "row_count": shard["row_count"],
                        "feature_start": feature_start,
                        "feature_end": feature_end,
                        "shard_buffer_bytes": shard_buffer_bytes,
                        "output_path": str(
                            block_dir / f"shard-{index:08d}.f32"
                        ),
                        "scratch_root": str(round_dir),
                        "scratch_root_operational_identity": dict(
                            round_operational_identity
                        ),
                        "output_parent_operational_identity": {
                            "device": block_dir_binding.device,
                            "inode": block_dir_binding.inode,
                        },
                        "operational_identities": shard[
                            "operational_identities"
                        ],
                    }
                    if class_operational_identities[index] is not None:
                        payload["class_operational_identity"] = (
                            class_operational_identities[index]
                        )
                    payloads.append(payload)
                results = self._run_tasks("feature_block", payloads)
                width = feature_end - feature_start
                result_paths: list[tuple[Path, tuple[int, int, int]]] = []
                for index, result in enumerate(
                    results
                ):  # result order is ascending shard ID
                    class_identity = _validated_operational_identity(
                        result["class_operational_identity"],
                        description=f"class sidecar shard {index}",
                        expected_size=int(
                            self.prepared.shards[index]["row_count"]
                        ),
                    )
                    prior_class_identity = class_operational_identities[index]
                    if (
                        prior_class_identity is not None
                        and class_identity != prior_class_identity
                    ):
                        raise TrainingIntegrityError(
                            f"class sidecar shard {index} identity changed"
                        )
                    class_operational_identities[index] = class_identity
                    path = Path(result["path"])
                    expected_output_identity = (
                        _validated_operational_identity(
                            result["operational_identity"],
                            description="feature contribution",
                            expected_size=width * F32.size,
                        )
                    )
                    digest = hashlib.sha256()
                    descriptor, path_identity = _open_expected_regular(
                        path,
                        expected_identity=(
                            expected_output_identity["device"],
                            expected_output_identity["inode"],
                            expected_output_identity["size"],
                        ),
                    )
                    try:
                        while True:
                            raw = os.read(
                                descriptor,
                                min(
                                    64 * 1024,
                                    self.transient_active_data_bytes,
                                )
                            )
                            if not raw:
                                break
                            digest.update(raw)
                    finally:
                        os.close(descriptor)
                    if path_identity[2] != width * F32.size:
                        raise TrainingError(
                            "feature contribution has an invalid width"
                        )
                    if digest.hexdigest() != result["sha256"]:
                        raise TrainingError("feature contribution hash mismatch")
                    bytes_read += int(result["bytes_read"]) + int(result["size_bytes"])
                    bytes_written += int(result["bytes_written"])
                    result_paths.append((path, path_identity))

                shard_count = len(result_paths)
                shard_leaf_count = 1 << (
                    shard_count - 1
                ).bit_length()
                coordinator_value_cap = min(
                    DEFAULT_REDUCTION_CHUNK_VALUES,
                    max(
                        1,
                        self.transient_active_data_bytes
                        // (F32.size * 2),
                    ),
                )
                if shard_leaf_count <= coordinator_value_cap:
                    feature_batch_capacity = max(
                        1,
                        coordinator_value_cap // shard_leaf_count,
                    )
                    for batch_start in range(
                        0, width, feature_batch_capacity
                    ):
                        batch_width = min(
                            feature_batch_capacity,
                            width - batch_start,
                        )
                        canonical_shard_rows: list[list[float]] = [
                            [] for _ in range(batch_width)
                        ]
                        for path, identity in result_paths:
                            descriptor, _ = _open_expected_regular(
                                path,
                                expected_identity=identity,
                            )
                            try:
                                raw = os.pread(
                                    descriptor,
                                    batch_width * F32.size,
                                    batch_start * F32.size,
                                )
                                if len(raw) != batch_width * F32.size:
                                    raise TrainingError(
                                        "truncated feature contribution batch"
                                    )
                            finally:
                                os.close(descriptor)
                            bytes_read += len(raw)
                            for offset, (value,) in enumerate(
                                F32.iter_unpack(raw)
                            ):
                                canonical_shard_rows[offset].append(value)
                        contributions = batched_fixed_tree_reduce(
                            canonical_shard_rows,
                            max_values=(
                                feature_batch_capacity
                                * shard_leaf_count
                            ),
                        )
                        residuals_and_errors = batched_residual_errors(
                            base,
                            contributions,
                            batch_capacity=feature_batch_capacity,
                        )
                        for offset, (residual, error) in enumerate(
                            residuals_and_errors,
                            start=batch_start,
                        ):
                            choice = FeatureChoice(
                                feature_start + offset,
                                residual,
                                error,
                                residual < 0.5,
                            )
                            if best is None or (
                                choice.error,
                                choice.feature_id,
                            ) < (
                                best.error,
                                best.feature_id,
                            ):
                                best = choice
                else:
                    reductions = [
                        StreamingF32Tree() for _ in range(width)
                    ]
                    for path, identity in result_paths:
                        descriptor, _ = _open_expected_regular(
                            path,
                            expected_identity=identity,
                        )
                        try:
                            for reduction in reductions:
                                raw = os.read(descriptor, F32.size)
                                if len(raw) != F32.size:
                                    raise TrainingError(
                                        "truncated feature contribution"
                                    )
                                reduction.add(F32.unpack(raw)[0])
                                bytes_read += len(raw)
                        finally:
                            os.close(descriptor)
                    for offset, reduction in enumerate(reductions):
                        residual, error = residual_error(
                            base, reduction.finish()
                        )
                        choice = FeatureChoice(
                            feature_start + offset,
                            residual,
                            error,
                            residual < 0.5,
                        )
                        if best is None or (
                            choice.error,
                            choice.feature_id,
                        ) < (
                            best.error,
                            best.feature_id,
                        ):
                            best = choice
                _remove_directory_tree(
                    block_dir,
                    purpose="feature contribution block",
                    expected_identity=block_dir_binding.identity,
                    scratch_authority=self.scratch_authority,
                )
        finally:
            _remove_directory_tree(
                task_root,
                purpose="feature contribution root",
                expected_identity=task_root_binding.identity,
                scratch_authority=self.scratch_authority,
            )
        if best is None:
            raise TrainingError("no finite feature error was produced")
        return best, {
            "bytes_read": bytes_read,
            "bytes_written": bytes_written,
        }

    def update_weights(
        self,
        weights: Sequence[Path],
        weight_operational_identities: Sequence[Mapping[str, Any]],
        choice: FeatureChoice,
        round_dir: Path,
        round_operational_identity: Mapping[str, int],
        *,
        round_number: int,
        final_frozen_round: int,
    ) -> tuple[
        list[Path],
        list[dict[str, Any]],
        list[dict[str, int]],
        float,
        float,
        dict[str, int],
        str | None,
    ]:
        if (
            len(weights) != len(self.prepared.shards)
            or len(weight_operational_identities)
            != len(self.prepared.shards)
        ):
            raise TrainingIntegrityError(
                "current weight shard topology changed"
            )
        amount = update_amount(choice.error)
        staged_dir = round_dir / "staged"
        weights_dir = round_dir / "weights"
        staged_dir_binding = _create_directory(
            staged_dir,
            purpose="staged weight directory",
            scratch_authority=self.scratch_authority,
        )
        weights_dir_binding = _create_directory(
            weights_dir,
            purpose="published round weight directory",
            scratch_authority=self.scratch_authority,
        )
        stage_payloads: list[dict[str, Any]] = []
        for index, shard in enumerate(self.prepared.shards):
            stage_payloads.append(
                {
                    "rows_path": shard["rows_path"],
                    "postings_path": shard["postings_path"],
                    "posting_index_path": shard["posting_index_path"],
                    "weights_path": str(weights[index]),
                    "weights_operational_identity": (
                        _validated_operational_identity(
                            weight_operational_identities[index],
                            description=f"current weight shard {index}",
                            expected_size=int(shard["row_count"]) * F32.size,
                        )
                    ),
                    "row_count": shard["row_count"],
                    "selected_feature_id": choice.feature_id,
                    "polarity": choice.polarity,
                    "amount_f32_le": f32_hex_le(amount),
                    "output_path": str(staged_dir / f"shard-{index:08d}.f32"),
                    "scratch_root": str(round_dir),
                    "scratch_root_operational_identity": dict(
                        round_operational_identity
                    ),
                    "output_parent_operational_identity": {
                        "device": staged_dir_binding.device,
                        "inode": staged_dir_binding.inode,
                    },
                    "operational_identities": shard[
                        "operational_identities"
                    ],
                }
            )
        staged_results = self._run_tasks("stage_update", stage_payloads)
        normalization_tree = StreamingF32Tree()
        bytes_read = 0
        bytes_written = 0
        for result in staged_results:
            normalization_tree.add(
                from_f32_hex_le(result["local_normalization_f32_le"])
            )
            bytes_read += int(result["bytes_read"])
            bytes_written += int(result["bytes_written"])
        normalization = normalization_tree.finish()
        if not math.isfinite(normalization) or normalization <= 0:
            raise TrainingError("normalization factor is not finite and positive")

        normalize_payloads: list[dict[str, Any]] = []
        for index, result in enumerate(staged_results):
            staged_operational_identity = _validated_operational_identity(
                result["operational_identity"],
                description=f"staged weight shard {index}",
                expected_size=(
                    int(self.prepared.shards[index]["row_count"]) * F32.size
                ),
            )
            normalize_payloads.append(
                {
                    "staged_path": result["path"],
                    "staged_operational_identity": (
                        staged_operational_identity
                    ),
                    "row_count": self.prepared.shards[index]["row_count"],
                    "normalization_factor_f32_le": f32_hex_le(normalization),
                    "output_path": str(weights_dir / f"shard-{index:08d}.f32"),
                    "scratch_root": str(round_dir),
                    "scratch_root_operational_identity": dict(
                        round_operational_identity
                    ),
                    "output_parent_operational_identity": {
                        "device": weights_dir_binding.device,
                        "inode": weights_dir_binding.inode,
                    },
                }
            )
        normalized_results = self._run_tasks("normalize", normalize_payloads)
        published_sum = StreamingF32Tree()
        identities: list[dict[str, Any]] = []
        operational_identities: list[dict[str, int]] = []
        paths: list[Path] = []
        for index, result in enumerate(normalized_results):
            published_sum.add(from_f32_hex_le(result["published_sum_f32_le"]))
            identity = {
                key: result[key]
                for key in (
                    "path",
                    "rows",
                    "size_bytes",
                    "sha256",
                    "zero_count",
                    "subnormal_count",
                    "minimum",
                    "maximum",
                    "dtype",
                    "byte_order",
                )
            }
            identities.append(identity)
            operational_identities.append(
                _validated_operational_identity(
                    result["operational_identity"],
                    description=f"published weight shard {index}",
                    expected_size=(
                        int(self.prepared.shards[index]["row_count"])
                        * F32.size
                    ),
                )
            )
            paths.append(Path(result["path"]))
            bytes_read += int(result["bytes_read"])
            bytes_written += int(result["bytes_written"])
        audit_report_sha256: str | None = None
        frozen_round = round_number - 1
        if should_audit_frozen_state(
            frozen_round,
            final_frozen_round=final_frozen_round,
        ):
            try:
                audit = run_frozen_production_audit(
                    frozen_round=frozen_round,
                    feature_count=self.prepared.feature_count,
                    shards=[
                        AuditShard(
                            shard_id=index,
                            row_count=int(shard["row_count"]),
                            posting_count=int(shard["posting_count"]),
                            rows_path=Path(shard["rows_path"]),
                            current_weights_path=Path(weights[index]),
                            staged_weights_path=Path(
                                staged_results[index]["path"]
                            ),
                            published_weights_path=paths[index],
                            postings_path=Path(shard["postings_path"]),
                            posting_index_path=Path(
                                shard["posting_index_path"]
                            ),
                            rows_operational_identity=shard[
                                "operational_identities"
                            ]["rows"],
                            current_weights_operational_identity=(
                                weight_operational_identities[index]
                            ),
                            staged_weights_operational_identity=(
                                staged_results[index][
                                    "operational_identity"
                                ]
                            ),
                            published_weights_operational_identity=(
                                operational_identities[index]
                            ),
                            postings_operational_identity=shard[
                                "operational_identities"
                            ]["postings"],
                            posting_index_operational_identity=shard[
                                "operational_identities"
                            ]["posting_index"],
                        )
                        for index, shard in enumerate(self.prepared.shards)
                    ],
                    observation=ProductionObservation(
                        selected_feature_id=choice.feature_id,
                        polarity=choice.polarity,
                        weighted_error=choice.error,
                        score=score_from_amount(amount, choice.polarity),
                        normalization_factor=normalization,
                    ),
                    report_path=(
                        self.run_dir
                        / "reports"
                        / f"audit-round-{round_number:010d}.json"
                    ),
                    feature_block_size=min(
                        int(
                            self.config["resources"][
                                "feature_block_size"
                            ]
                        ),
                        AUDIT_MAX_FEATURE_BLOCK_SIZE,
                    ),
                    temporary_byte_cap=min(
                        int(
                            self.config["resources"][
                                "retained_artifact_cap_bytes"
                            ]
                        ),
                        512 * 1024 * 1024,
                    ),
                    active_data_buffer_bytes=int(
                        self.transient_active_data_bytes
                    ),
                )
            except (AuditError, OSError, ValueError) as exc:
                raise TrainingError(
                    f"independent frozen-state audit failed: {exc}"
                ) from exc
            audit_report_sha256 = audit.report_sha256
        _remove_directory_tree(
            staged_dir,
            purpose="staged weight directory",
            expected_identity=staged_dir_binding.identity,
            scratch_authority=self.scratch_authority,
        )
        _fsync_bound_directory(
            weights_dir_binding,
            purpose="published round weight directory",
            scratch_authority=self.scratch_authority,
        )
        return (
            paths,
            identities,
            operational_identities,
            normalization,
            published_sum.finish(),
            {"bytes_read": bytes_read, "bytes_written": bytes_written},
            audit_report_sha256,
        )


def _require_no_unregistered_score_artifacts(
    scratch_authority: ScratchAuthority,
) -> None:
    for name in (
        "feature-scores.sqlite",
        "feature-scores.sqlite-journal",
        "feature-scores.sqlite-wal",
        "feature-scores.sqlite-shm",
    ):
        try:
            os.stat(
                name,
                dir_fd=scratch_authority.descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        raise TrainingIntegrityError(
            "unregistered legacy score artifact is preserved; "
            f"manual cleanup is required: {name}"
        )


def _run_training_with_bound_scratch(
    config: ResolvedConfig,
    run_dir: Path,
    preparation_contract: Mapping[str, Any],
    runtime_fingerprint: Mapping[str, Any],
    implementation_digest: str,
    *,
    resume: bool,
    checkpoint_preflight: (
        Callable[[int], Mapping[str, Any]] | None
    ) = None,
    expected_scratch_identity: tuple[int, int],
    scratch_authority: ScratchAuthority,
) -> TrainingResult:
    """Train or resume through the configured final round."""

    _verify_scratch_authority(
        scratch_authority,
        purpose="training entry",
    )
    prepared = validate_prepared_contract(run_dir, preparation_contract)
    active_data_buffer_bytes = int(
        config["resources"]["active_data_buffer_bytes"]
    )
    active_partition = _active_data_partition(
        config,
        shard_count=len(prepared.shards),
    )
    sqlite_cache_bytes = active_partition["score_table_cache_bytes"]
    transient_active_data_bytes = active_partition[
        "transient_operation_limit_bytes"
    ]
    checkpoint_resource_preflight: dict[str, Any] = {
        "schema_version": 1,
        "enabled": checkpoint_preflight is not None,
        "demo_session": None,
        "check_count": 0,
        "minimum_observed_free_bytes": None,
        "maximum_predicted_peak_owned_bytes": None,
    }

    def recheck_checkpoint_resources(staged_checkpoint_bytes: int) -> None:
        if checkpoint_preflight is None:
            return
        report = checkpoint_preflight(staged_checkpoint_bytes)
        try:
            if (
                not isinstance(report, Mapping)
                or report["accepted"] is not True
                or type(report["demo_session"]) is not bool
            ):
                raise ValueError("checkpoint resource preflight was not accepted")
            free_bytes = int(report["filesystem"]["free_bytes"])
            predicted_peak = int(
                report["estimate"]["predicted_peak_owned_bytes"]
            )
            if free_bytes < 0 or predicted_peak < 0:
                raise ValueError("checkpoint resource preflight is negative")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise TrainingError(
                f"checkpoint resource preflight report is invalid: {exc}"
            ) from exc
        observed_demo = bool(report["demo_session"])
        prior_demo = checkpoint_resource_preflight["demo_session"]
        if prior_demo is not None and prior_demo is not observed_demo:
            raise TrainingError(
                "checkpoint demo-session scope changed during training"
            )
        checkpoint_resource_preflight["demo_session"] = observed_demo
        checkpoint_resource_preflight["check_count"] += 1
        previous_free = checkpoint_resource_preflight[
            "minimum_observed_free_bytes"
        ]
        checkpoint_resource_preflight["minimum_observed_free_bytes"] = (
            free_bytes
            if previous_free is None
            else min(int(previous_free), free_bytes)
        )
        previous_peak = checkpoint_resource_preflight[
            "maximum_predicted_peak_owned_bytes"
        ]
        checkpoint_resource_preflight[
            "maximum_predicted_peak_owned_bytes"
        ] = (
            predicted_peak
            if previous_peak is None
            else max(int(previous_peak), predicted_peak)
        )

    event_log = EventLog(run_dir / "events" / "logical.frames")
    checkpoint_generation: int
    parent_hash: str
    current_weights: list[Path]
    current_weight_operational_identities: list[dict[str, int]]
    current_checkpoint: CheckpointState
    previous_working: DirectoryBinding | None = None
    score_table: ReplayScoreTable | None = None
    recover_registered_workers(
        run_dir / "scratch" / "worker-registry.json",
        expected_scratch_identity=expected_scratch_identity,
    )
    _verify_scratch_authority(
        scratch_authority,
        purpose="registered worker recovery",
    )
    cleanup_registered_working(
        run_dir,
        scratch_authority=scratch_authority,
    )

    recovered_checkpoint: CheckpointState | None = None
    if resume:
        try:
            recovered_checkpoint = recover_checkpoint_for_resume(
                run_dir,
                weight_buffer_bytes=active_data_buffer_bytes,
                expected_configuration_hash=config.config_hash,
                expected_implementation_digest=implementation_digest,
                expected_preparation_identities=prepared.identities,
                expected_runtime_fingerprint=runtime_fingerprint,
                expected_reduction_topology=(
                    checkpoint_topology_manifest(config)
                ),
            )
        except (OSError, ValueError, KeyError, CheckpointIntegrityError) as exc:
            raise TrainingIntegrityError(
                f"checkpoint recovery failed: {exc}"
            ) from exc

    _require_no_unregistered_score_artifacts(scratch_authority)
    _begin_working_transaction(scratch_authority)
    working_session = (
        run_dir
        / "scratch"
        / f"working-session-{secrets.token_hex(16)}"
    )
    working_session_binding = _create_directory(
        working_session,
        purpose="working session root",
        scratch_authority=scratch_authority,
    )
    _set_working_registry(
        run_dir,
        [working_session_binding],
        scratch_authority=scratch_authority,
    )
    score_database = working_session / "feature-scores.table"

    def create_score_table(*, replay: bool) -> ReplayScoreTable:
        parent_fd = _open_scratch_descendant_directory(
            scratch_authority,
            working_session,
            purpose="score-table working session",
        )
        primary_error: BaseException | None = None
        try:
            if replay:
                return replay_scores(
                    event_log,
                    score_database,
                    cache_bytes=sqlite_cache_bytes,
                    parent_fd=parent_fd,
                )
            return ReplayScoreTable(
                score_database,
                create=True,
                cache_bytes=sqlite_cache_bytes,
                parent_fd=parent_fd,
            )
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            _close_descriptor_preserving(
                parent_fd,
                label="score-table session descriptor close",
                primary_error=primary_error or sys.exception(),
            )

    if recovered_checkpoint is not None:
        current_checkpoint = recovered_checkpoint
        manifest = current_checkpoint.manifest
        try:
            if manifest["configuration_hash"] != config.config_hash:
                raise TrainingIntegrityError(
                    "checkpoint configuration identity changed"
                )
            if manifest["implementation_digest"] != implementation_digest:
                raise TrainingIntegrityError(
                    "checkpoint implementation identity changed"
                )
            if manifest["preparation_identities"] != prepared.identities:
                raise TrainingIntegrityError(
                    "checkpoint preparation identity changed"
                )
            if manifest["runtime_fingerprint"] != dict(runtime_fingerprint):
                raise TrainingIntegrityError(
                    "checkpoint runtime fingerprint changed"
                )
            if manifest["reduction_topology"] != (
                checkpoint_topology_manifest(config)
            ):
                raise TrainingIntegrityError(
                    "checkpoint numerical topology changed"
                )
            event_state = event_log.truncate(
                int(manifest["event_prefix_offset"])
            )
            if event_state.last_hash != manifest["final_frame_hash"]:
                raise TrainingIntegrityError(
                    "checkpoint event-prefix hash mismatch"
                )
            if event_state.count != int(
                manifest["last_completed_round"]
            ):
                raise TrainingIntegrityError(
                    "checkpoint event count and completed round disagree"
                )
            current_weights = _weight_paths_from_checkpoint(
                current_checkpoint
            )
            current_weight_operational_identities = (
                _weight_operational_identities_from_checkpoint(
                    current_checkpoint
                )
            )
            checkpoint_generation = current_checkpoint.generation + 1
            parent_hash = current_checkpoint.manifest_hash
            next_round = int(manifest["next_round"])
            score_table = create_score_table(replay=True)
        except (OSError, ValueError, KeyError, EventIntegrityError) as exc:
            raise TrainingIntegrityError(
                f"checkpoint event replay failed: {exc}"
            ) from exc
    else:
        if (run_dir / "checkpoints" / "CURRENT").exists():
            raise TrainingIntegrityError(
                "round-zero recovery found an unexpected CURRENT"
            )
        initial_dir = working_session / "initial-weights"
        initial_binding = _create_directory(
            initial_dir,
            purpose="initial weight directory",
            scratch_authority=scratch_authority,
        )
        try:
            initial_paths, identities, initial_diagnostics = (
                _write_initial_weights(
                    prepared,
                    initial_binding,
                    scratch_authority=scratch_authority,
                )
            )
            recheck_checkpoint_resources(
                _checkpoint_staged_bytes(identities)
            )
            # On a pre-genesis resume, no logical event has a committed
            # prefix. Discard append debris before publishing round zero.
            event_state = (
                event_log.truncate(0) if resume else event_log.verify()
            )
            current_checkpoint = commit_checkpoint(
                run_dir,
                generation=0,
                parent_checkpoint_hash=NULL_HASH,
                expected_current_hash=NULL_HASH,
                last_completed_round=0,
                next_round=1,
                configuration_hash=config.config_hash,
                implementation_digest=implementation_digest,
                preparation_identities=prepared.identities,
                runtime_fingerprint=runtime_fingerprint,
                reduction_topology=checkpoint_topology_manifest(config),
                event_prefix_offset=event_state.offset,
                final_frame_hash=event_state.last_hash,
                weights=list(zip(initial_paths, identities, strict=True)),
                diagnostics=initial_diagnostics,
                weight_buffer_bytes=transient_active_data_bytes,
            )
        except BaseException as exc:
            _attempt_cleanup_preserving(
                exc,
                "initial weight directory cleanup",
                lambda: _remove_directory_tree(
                    initial_dir,
                    purpose="initial weight directory",
                    expected_identity=initial_binding.identity,
                    scratch_authority=scratch_authority,
                ),
            )
            _attempt_cleanup_preserving(
                exc,
                "working-session authority verification",
                lambda: _verify_scratch_authority(
                    scratch_authority,
                    purpose="initial failure",
                ),
            )
            raise
        current_weights = _weight_paths_from_checkpoint(current_checkpoint)
        current_weight_operational_identities = (
            _weight_operational_identities_from_checkpoint(
                current_checkpoint
            )
        )
        _remove_directory_tree(
            initial_dir,
            purpose="initial weight directory",
            expected_identity=initial_binding.identity,
            scratch_authority=scratch_authority,
        )
        checkpoint_generation = 1
        parent_hash = current_checkpoint.manifest_hash
        next_round = 1
        score_table = create_score_table(replay=False)

    if score_table is None:
        raise TrainingError("score table initialization invariant failed")
    rounds = int(config["training"]["rounds"])
    checkpoint_every = int(config["training"]["checkpoint_every_rounds"])
    metric_capacity = active_partition["metric_capacity_per_series"]
    measurements = TrainingMeasurements(
        round_seconds=BoundedSeries(capacity=metric_capacity),
        round_bytes_read=BoundedSeries(capacity=metric_capacity),
        round_bytes_written=BoundedSeries(capacity=metric_capacity),
        checkpoint_seconds=BoundedSeries(capacity=metric_capacity),
        checkpoint_rounds=BoundedSeries(capacity=metric_capacity),
        active_data_buffer_bytes=active_data_buffer_bytes,
    )
    supplied_preparation_measurements = preparation_contract.get(
        "measurements",
        {},
    )
    if isinstance(supplied_preparation_measurements, Mapping):
        try:
            preparation_seconds = float(
                supplied_preparation_measurements.get("seconds", 0.0)
            )
            preparation_counts = {
                name: int(supplied_preparation_measurements.get(name, 0))
                for name in (
                    "encoded_rows",
                    "feature_occurrences",
                    "bytes_read",
                    "bytes_written",
                )
            }
        except (TypeError, ValueError, OverflowError) as exc:
            raise TrainingIntegrityError(
                "preparation measurements are invalid"
            ) from exc
        if (
            not math.isfinite(preparation_seconds)
            or preparation_seconds < 0.0
            or any(value < 0 for value in preparation_counts.values())
        ):
            raise TrainingIntegrityError(
                "preparation measurements are invalid"
            )
        measurements.preparation_seconds = preparation_seconds
        measurements.encoded_rows = preparation_counts["encoded_rows"]
        measurements.feature_occurrences = preparation_counts[
            "feature_occurrences"
        ]
        measurements.preparation_bytes_read = preparation_counts["bytes_read"]
        measurements.preparation_bytes_written = preparation_counts[
            "bytes_written"
        ]
    started = time.monotonic()
    try:
        coordinator = _Coordinator(
            config,
            run_dir,
            prepared,
            runtime_fingerprint,
            implementation_digest,
            transient_active_data_bytes,
            expected_scratch_identity,
            scratch_authority,
            working_session,
            working_session_binding.identity,
        )
        with coordinator:
            for round_number in range(next_round, rounds + 1):
                round_started = time.monotonic()
                round_dir = (
                    working_session
                    / f"working-round-{round_number:010d}-{secrets.token_hex(8)}"
                )
                round_binding = _create_directory(
                    round_dir,
                    purpose="round working directory",
                    scratch_authority=scratch_authority,
                )
                try:
                    choice, selection_io = coordinator.select_feature(
                        current_weights,
                        current_weight_operational_identities,
                        round_dir,
                        {
                            "device": round_binding.device,
                            "inode": round_binding.inode,
                        },
                    )
                    (
                        next_weights,
                        weight_identities,
                        next_weight_operational_identities,
                        normalization,
                        published_sum,
                        update_io,
                        audit_report_sha256,
                    ) = coordinator.update_weights(
                        current_weights,
                        current_weight_operational_identities,
                        choice,
                        round_dir,
                        {
                            "device": round_binding.device,
                            "inode": round_binding.inode,
                        },
                        round_number=round_number,
                        final_frozen_round=rounds - 1,
                    )
                    _fsync_bound_directory(
                        round_binding,
                        purpose="round working directory",
                        scratch_authority=scratch_authority,
                    )
                    amount = update_amount(choice.error)
                    score = score_from_amount(amount, choice.polarity)
                    payload = make_event_payload(
                        previous_frame_sha256=event_state.last_hash,
                        round_number=round_number,
                        selected_feature_id=choice.feature_id,
                        polarity=choice.polarity,
                        score=score,
                        weighted_error=choice.error,
                        normalization_factor=normalization,
                        audit_report_sha256=audit_report_sha256,
                    )
                    event_state = event_log.append(payload)
                    score_table.add(choice.feature_id, score)

                    should_checkpoint = (
                        round_number % checkpoint_every == 0
                        or round_number == rounds
                    )
                    if should_checkpoint:
                        checkpoint_started = time.monotonic()
                        recheck_checkpoint_resources(
                            _checkpoint_staged_bytes(weight_identities)
                        )
                        current_checkpoint = commit_checkpoint(
                            run_dir,
                            generation=checkpoint_generation,
                            parent_checkpoint_hash=parent_hash,
                            expected_current_hash=parent_hash,
                            last_completed_round=round_number,
                            next_round=round_number + 1,
                            configuration_hash=config.config_hash,
                            implementation_digest=implementation_digest,
                            preparation_identities=prepared.identities,
                            runtime_fingerprint=runtime_fingerprint,
                            reduction_topology=checkpoint_topology_manifest(
                                config
                            ),
                            event_prefix_offset=event_state.offset,
                            final_frame_hash=event_state.last_hash,
                            weights=list(
                                zip(next_weights, weight_identities, strict=True)
                            ),
                            diagnostics={
                                "weighted_error_f32_le": f32_hex_le(choice.error),
                                "normalization_factor_f32_le": f32_hex_le(
                                    normalization
                                ),
                                "published_weight_sum_f32_le": f32_hex_le(
                                    published_sum
                                ),
                                "audit_report_sha256": audit_report_sha256,
                            },
                            weight_buffer_bytes=transient_active_data_bytes,
                        )
                        measurements.checkpoint_seconds.append(
                            time.monotonic() - checkpoint_started
                        )
                        measurements.checkpoint_rounds.append(round_number)
                        checkpoint_generation += 1
                        parent_hash = current_checkpoint.manifest_hash
                        current_weights = _weight_paths_from_checkpoint(
                            current_checkpoint
                        )
                        current_weight_operational_identities = (
                            _weight_operational_identities_from_checkpoint(
                                current_checkpoint
                            )
                        )
                        score_table.commit()
                        _remove_directory_tree(
                            round_dir,
                            purpose="completed round directory",
                            expected_identity=round_binding.identity,
                            scratch_authority=scratch_authority,
                        )
                        if previous_working is not None:
                            _remove_directory_tree(
                                previous_working.path,
                                purpose="previous working directory",
                                expected_identity=(
                                    previous_working.identity
                                ),
                                scratch_authority=scratch_authority,
                            )
                        previous_working = None
                    else:
                        if previous_working is not None:
                            _remove_directory_tree(
                                previous_working.path,
                                purpose="previous working directory",
                                expected_identity=(
                                    previous_working.identity
                                ),
                                scratch_authority=scratch_authority,
                            )
                        previous_working = round_binding
                        current_weights = next_weights
                        current_weight_operational_identities = (
                            next_weight_operational_identities
                        )
                    measurements.round_seconds.append(
                        time.monotonic() - round_started
                    )
                    measurements.round_bytes_read.append(
                        selection_io["bytes_read"] + update_io["bytes_read"]
                    )
                    measurements.round_bytes_written.append(
                        selection_io["bytes_written"] + update_io["bytes_written"]
                    )
                except BaseException as exc:
                    _attempt_cleanup_preserving(
                        exc,
                        "failed round directory cleanup",
                        lambda: _remove_directory_tree(
                            round_dir,
                            purpose="failed round directory",
                            expected_identity=round_binding.identity,
                            scratch_authority=scratch_authority,
                        ),
                    )
                    _attempt_cleanup_preserving(
                        exc,
                        "working-session authority verification",
                        lambda: _verify_scratch_authority(
                            scratch_authority,
                            purpose="failed round cleanup",
                        ),
                    )
                    raise
            coordinator.close_workers()
            event_state = event_log.verify()
            score_table.commit()
            score_table.close()
            score_table = None
            model_result = build_weights_and_model(
                event_log,
                lambda feature_id: read_catalogue_feature(
                    prepared.catalogue_path,
                    feature_id,
                    expected_identity=(
                        prepared.catalogue_operational_identity["device"],
                        prepared.catalogue_operational_identity["inode"],
                    ),
                ).feature,
                int(config["output"]["model_scale"]),
                run_dir / "weights.txt",
                run_dir / "model.json",
                cache_bytes=min(
                    transient_active_data_bytes,
                    1024 * 1024,
                ),
            )
        rss_report = coordinator.cohort.report()
    finally:
        if score_table is not None:
            _finish_score_table(
                score_table,
                primary_error=sys.exception(),
            )

    if previous_working is not None:
        # A final round always checkpoints, so this is an invariant guard.
        raise TrainingError("final round did not publish a checkpoint")
    _remove_directory_tree(
        working_session,
        purpose="completed working session",
        missing_ok=False,
        expected_identity=working_session_binding.identity,
        scratch_authority=scratch_authority,
    )
    cleanup_registered_working(
        run_dir,
        scratch_authority=scratch_authority,
    )
    measurements.wall_seconds = time.monotonic() - started
    measurement_report = measurements.report(checkpoint_every)
    if (
        measurement_report["buffer_bounds"][
            "logical_sample_capacity_bytes"
        ]
        != active_partition["metric_reservoir_capacity_bytes"]
    ):
        raise TrainingError("metric reservoir partition accounting changed")
    measurements.release_samples()
    active_data_report = _aggregate_active_data_report(
        active_partition,
        coordinator.active_data_buffer_report,
    )
    report = {
        "schema_version": 1,
        "completed_rounds": rounds,
        "canonical_configuration_hash": config.config_hash,
        "implementation_digest": implementation_digest,
        "preparation_identities": prepared.identities,
        "event_prefix": {
            "offset": event_state.offset,
            "last_hash": event_state.last_hash,
            "count": event_state.count,
        },
        "final_checkpoint": {
            "generation": current_checkpoint.generation,
            "content_hash": current_checkpoint.manifest_hash,
        },
        "model": {
            "event_count": model_result.event_count,
            "retained_value_count": model_result.retained_value_count,
            "weights_sha256": model_result.weights_sha256,
            "weights_size": model_result.weights_size,
            "model_sha256": model_result.model_sha256,
            "model_size": model_result.model_size,
        },
        "rss": rss_report,
        "active_data_buffers": active_data_report,
        "checkpoint_resource_preflight": checkpoint_resource_preflight,
        "measurements": measurement_report,
    }
    atomic_write_json(run_dir / "reports" / "training-report.json", report)
    return TrainingResult(
        rounds, event_state, current_checkpoint, model_result, report
    )


def run_training(
    config: ResolvedConfig,
    run_dir: Path,
    preparation_contract: Mapping[str, Any],
    runtime_fingerprint: Mapping[str, Any],
    implementation_digest: str,
    *,
    resume: bool,
    checkpoint_preflight: (
        Callable[[int], Mapping[str, Any]] | None
    ) = None,
    expected_scratch_identity: tuple[int, int] | None = None,
) -> TrainingResult:
    """Train while retaining the immutable RUN-bound scratch authority."""

    supplied_identity: tuple[int, int] | None = None
    if expected_scratch_identity is not None:
        if (
            not isinstance(expected_scratch_identity, tuple)
            or len(expected_scratch_identity) != 2
            or any(
                type(value) is not int or value < 0
                for value in expected_scratch_identity
            )
            or expected_scratch_identity[1] <= 0
        ):
            raise TrainingIntegrityError(
                "supplied scratch identity is invalid"
            )
        supplied_identity = expected_scratch_identity

    manifest: Mapping[str, Any] | None
    run_manifest_path = Path(run_dir) / "RUN.json"
    try:
        os.lstat(run_manifest_path)
    except FileNotFoundError:
        if supplied_identity is None:
            # Preserve the public requirement that every training run carries
            # its durable RUN.json identity.  The explicit identity branch is
            # a private direct-call test seam only.
            load_run_manifest(run_dir)
            raise AssertionError("unreachable")
        manifest = None
        durable_identity = supplied_identity
        try:
            scratch_fd = open_anchored_directory(
                Path(run_dir) / "scratch"
            )
        except (ArtifactIntegrityError, ConfigurationError, OSError) as exc:
            raise TrainingIntegrityError(
                "cannot safely open the injected scratch authority"
            ) from exc
    else:
        manifest = load_run_manifest(run_dir)
        durable_identity = run_scratch_identity(manifest)
        if (
            supplied_identity is not None
            and supplied_identity != durable_identity
        ):
            raise TrainingIntegrityError(
                "supplied scratch identity does not match durable RUN.json"
            )
        scratch_fd = open_run_scratch(run_dir, manifest)
    authority = ScratchAuthority(
        run_dir=Path(os.path.abspath(run_dir)),
        path=Path(os.path.abspath(run_dir / "scratch")),
        descriptor=scratch_fd,
        manifest=manifest,
        device=durable_identity[0],
        inode=durable_identity[1],
    )
    try:
        result = _run_training_with_bound_scratch(
            config,
            run_dir,
            preparation_contract,
            runtime_fingerprint,
            implementation_digest,
            resume=resume,
            checkpoint_preflight=checkpoint_preflight,
            expected_scratch_identity=durable_identity,
            scratch_authority=authority,
        )
        _verify_scratch_authority(
            authority,
            purpose="training completion",
        )
        return result
    finally:
        _close_descriptor_preserving(
            scratch_fd,
            label="RUN-bound scratch descriptor close",
            primary_error=sys.exception(),
        )
