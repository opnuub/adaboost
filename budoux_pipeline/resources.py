"""Resource estimation and explicit corpus-buffer accounting."""

from __future__ import annotations

import os
import shutil
import stat
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping


GIB = 1024**3
DEMO_SESSION_CAP_BYTES = 2 * GIB
DEMO_MINIMUM_FREE_BYTES = 8 * GIB
# Reserve bounded growth for test-runner, Python, JAX/XLA, compiler, and system
# cache/temporary directories whose current bytes are included in the owned
# tree but whose next-command growth cannot be derived from corpus dimensions.
DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES = 512 * 1024**2
# The legacy encoder emits at most thirteen features.  A feature has a
# four-byte ASCII prefix and at most three four-byte UTF-8 scalars.  Labels,
# separators, and the terminal LF keep a valid encoded record below this
# deliberately rounded bound.
ENCODED_RECORD_UPPER_BOUND_BYTES = 256
AUDITOR_INTERVAL_BYTES_PER_FEATURE = 48
AUDITOR_SNAPSHOT_BYTES_PER_ROW = 5
FEATURES_PER_BOUNDARY = 13
# ``build_shards`` accounts at most 44 fixed bytes plus twelve bytes for each
# of the thirteen possible legacy features when deciding a shard boundary.
SHARD_LOGICAL_ROW_UPPER_BOUND_BYTES = 200
# The coordinator can concurrently retain a prepared descriptor, one task
# descriptor, one result descriptor, and one path/identity work item per
# shard.  Each canonical logical representation is capped separately;
# interpreter/container overhead remains covered by the observed RSS cap.
SHARD_METADATA_CONCURRENT_REPRESENTATIONS = 4
SHARD_METADATA_BYTES_PER_REPRESENTATION = 2 * 1024
SHARD_CORPUS_METADATA_RESERVATION_BYTES = (
    SHARD_METADATA_CONCURRENT_REPRESENTATIONS
    * SHARD_METADATA_BYTES_PER_REPRESENTATION
)
MINIMUM_SCORE_TABLE_CACHE_BYTES = 1024
MINIMUM_METRIC_RESERVOIR_BYTES = 5 * 8


class ResourceRefusal(RuntimeError):
    pass


def estimate_active_data_requirement(
    config: Mapping[str, Any],
    *,
    estimated_boundaries: int,
) -> dict[str, int]:
    """Conservatively bound corpus-derived in-memory capacities pre-publication."""

    if (
        isinstance(estimated_boundaries, bool)
        or not isinstance(estimated_boundaries, int)
        or estimated_boundaries < 0
    ):
        raise ValueError("estimated boundary count must be a nonnegative integer")
    resources = config["resources"]
    shard_target = int(resources["shard_target_bytes"])
    if shard_target <= 0:
        raise ValueError("shard target must be positive")
    if estimated_boundaries == 0:
        shard_upper = 0
    else:
        logical_row_bytes = (
            estimated_boundaries * SHARD_LOGICAL_ROW_UPPER_BOUND_BYTES
        )
        shard_upper = min(
            estimated_boundaries,
            max(1, (logical_row_bytes + shard_target - 1) // shard_target),
        )
    shard_metadata = (
        shard_upper * SHARD_CORPUS_METADATA_RESERVATION_BYTES
    )
    workers = int(resources["workers"])
    feature_block = int(resources["feature_block_size"])
    transient_minimum = max(
        int(resources["queue_capacity_bytes"]),
        workers * 10,
        feature_block * 4 * 4,
        min(feature_block, 4096)
        * AUDITOR_INTERVAL_BYTES_PER_FEATURE,
    )
    minimum_required = (
        shard_metadata
        + transient_minimum
        + MINIMUM_SCORE_TABLE_CACHE_BYTES
        + MINIMUM_METRIC_RESERVOIR_BYTES
    )
    return {
        "schema_version": 1,
        "estimated_boundary_upper_bound": estimated_boundaries,
        "estimated_shard_upper_bound": shard_upper,
        "shard_metadata_reservation_bytes": shard_metadata,
        "transient_operation_minimum_bytes": transient_minimum,
        "score_table_cache_minimum_bytes": (
            MINIMUM_SCORE_TABLE_CACHE_BYTES
        ),
        "metric_reservoir_minimum_bytes": (
            MINIMUM_METRIC_RESERVOIR_BYTES
        ),
        "minimum_required_bytes": minimum_required,
        "configured_limit_bytes": int(
            resources["active_data_buffer_bytes"]
        ),
    }


class ByteBudget:
    """Thread-safe explicit allocation budget.

    This accounts only for corpus-derived buffers and serialized messages.
    Interpreter, compiled-code, and runtime memory are measured by RSS.
    """

    def __init__(self, limit_bytes: int, name: str) -> None:
        if limit_bytes <= 0:
            raise ValueError("byte budget must be positive")
        self.limit_bytes = int(limit_bytes)
        self.name = name
        self._used = 0
        self._peak = 0
        self._lock = threading.Lock()

    def acquire(self, size_bytes: int) -> None:
        if size_bytes < 0:
            raise ValueError("cannot reserve a negative byte count")
        with self._lock:
            proposed = self._used + size_bytes
            if proposed > self.limit_bytes:
                raise ResourceRefusal(
                    f"{self.name} budget exceeded: {proposed} > {self.limit_bytes}"
                )
            self._used = proposed
            self._peak = max(self._peak, proposed)

    def release(self, size_bytes: int) -> None:
        if size_bytes < 0:
            raise ValueError("cannot release a negative byte count")
        with self._lock:
            if size_bytes > self._used:
                raise RuntimeError(f"{self.name} accounting underflow")
            self._used -= size_bytes

    @contextmanager
    def reservation(self, size_bytes: int) -> Iterator[None]:
        self.acquire(size_bytes)
        try:
            yield
        finally:
            self.release(size_bytes)

    def report(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": 1,
                "name": self.name,
                "limit_bytes": self.limit_bytes,
                "current_bytes": self._used,
                "peak_bytes": self._peak,
            }


def owned_tree_size(root: Path) -> int:
    return owned_tree_disk_usage(root).total_bytes


@dataclass(frozen=True)
class OwnedDiskUsage:
    """Logical file bytes split into retained and explicitly temporary paths."""

    retained_bytes: int
    temporary_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.retained_bytes + self.temporary_bytes

    def as_dict(self) -> dict[str, int]:
        return {
            "schema_version": 1,
            "retained_bytes": self.retained_bytes,
            "temporary_bytes": self.temporary_bytes,
            "total_bytes": self.total_bytes,
        }


_TEMPORARY_COMPONENT_PREFIXES = (
    ".invoke-",
    ".stage-",
    ".checkpoint-stage-",
    ".tmp-",
)


def _is_temporary_relative_path(parts: tuple[str, ...]) -> bool:
    """Classify paths whose lifecycle is explicitly temporary.

    A run's ``scratch`` subtree is temporary even when it is empty at normal
    completion.  Publication/invocation stages and same-directory atomic
    temporary entries use the listed dot prefixes.  Everything else is
    retained evidence.
    """

    for component in parts:
        if component == "scratch":
            return True
        if component.startswith(_TEMPORARY_COMPONENT_PREFIXES):
            return True
        if component.endswith((".tmp", ".temporary")):
            return True
        if ".tmp-" in component:
            return True
    return False


def owned_tree_disk_usage(root: Path) -> OwnedDiskUsage:
    """Measure an owned tree without following links.

    Files can be atomically replaced while a benchmark sample is in progress;
    disappearing entries are retried at the next sample.  A surviving symlink
    is rejected because owned demo trees must not escape their inventory.
    """

    root = Path(root)
    retained = 0
    temporary = 0
    try:
        root_stat = os.lstat(root)
    except FileNotFoundError:
        return OwnedDiskUsage(0, 0)
    if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
        raise ResourceRefusal(f"owned resource root is not a safe directory: {root}")

    pending: list[tuple[Path, tuple[str, ...]]] = [(root, ())]
    while pending:
        directory, relative_parts = pending.pop()
        try:
            entries = list(os.scandir(directory))
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ResourceRefusal(
                f"cannot inspect owned resource tree: {directory}: {exc}"
            ) from exc
        for entry in entries:
            parts = (*relative_parts, entry.name)
            path = Path(entry.path)
            try:
                entry_stat = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise ResourceRefusal(
                    f"cannot inspect owned resource entry: {path}: {exc}"
                ) from exc
            if stat.S_ISLNK(entry_stat.st_mode):
                raise ResourceRefusal(
                    f"owned resource tree contains symlink: {path}"
                )
            if stat.S_ISDIR(entry_stat.st_mode):
                pending.append((path, parts))
                continue
            if not stat.S_ISREG(entry_stat.st_mode):
                # Unix sockets and other control endpoints consume no logical
                # file payload.  Their buffers are covered by RSS accounting.
                continue
            if _is_temporary_relative_path(parts):
                temporary += entry_stat.st_size
            else:
                retained += entry_stat.st_size
    return OwnedDiskUsage(retained, temporary)


class DiskUsageSampler:
    """Sample retained and temporary logical bytes during a bounded operation."""

    def __init__(self, root: Path, *, interval_seconds: float = 0.05) -> None:
        if not (0 < interval_seconds <= 1.0):
            raise ValueError("disk sampling interval must be in (0, 1]")
        self.root = Path(root)
        self.interval_seconds = float(interval_seconds)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._samples = 0
        self._baseline: OwnedDiskUsage | None = None
        self._final: OwnedDiskUsage | None = None
        self._peak_total = 0
        self._peak_retained = 0
        self._peak_temporary = 0
        self._lock = threading.Lock()

    def _sample(self) -> None:
        usage = owned_tree_disk_usage(self.root)
        with self._lock:
            if self._baseline is None:
                self._baseline = usage
            self._final = usage
            self._samples += 1
            self._peak_total = max(self._peak_total, usage.total_bytes)
            self._peak_retained = max(
                self._peak_retained, usage.retained_bytes
            )
            self._peak_temporary = max(
                self._peak_temporary, usage.temporary_bytes
            )

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.interval_seconds):
                self._sample()
        except BaseException as exc:
            self._error = exc
            self._stop.set()

    def start(self) -> "DiskUsageSampler":
        if self._thread is not None:
            raise RuntimeError("disk sampler was already started")
        self._sample()
        self._thread = threading.Thread(
            target=self._run,
            name="disk-usage-sampler",
            daemon=True,
        )
        self._thread.start()
        return self

    def close(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=max(2.0, self.interval_seconds * 4))
        if self._thread.is_alive():
            raise ResourceRefusal("disk usage sampler did not stop")
        if self._error is not None:
            raise ResourceRefusal(
                f"disk usage sampler failed: {self._error}"
            ) from self._error
        self._sample()
        self._thread = None

    def __enter__(self) -> "DiskUsageSampler":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()

    def report(self) -> dict[str, Any]:
        with self._lock:
            if self._baseline is None or self._final is None:
                raise RuntimeError("disk sampler has not collected a sample")
            baseline = self._baseline
            final = self._final
            return {
                "schema_version": 1,
                "scope": str(self.root.resolve(strict=False)),
                "classification": (
                    "logical regular-file bytes; scratch and explicit "
                    "publication/invocation temporary paths are temporary"
                ),
                "sampling_interval_seconds": self.interval_seconds,
                "sample_count": self._samples,
                "baseline": baseline.as_dict(),
                "final": final.as_dict(),
                "peak_total_bytes": self._peak_total,
                "peak_retained_bytes": self._peak_retained,
                "peak_temporary_bytes": self._peak_temporary,
                "peak_growth_from_baseline_bytes": max(
                    0, self._peak_total - baseline.total_bytes
                ),
                "temporary_peak_is_sampled_not_exhaustive": True,
            }


@dataclass(frozen=True)
class DiskEstimate:
    existing_retained_bytes: int
    source_bytes: int
    estimated_future_owned_bytes: int
    estimated_future_cache_temp_growth_bytes: int
    estimated_boundary_upper_bound: int
    estimated_encoded_bytes: int
    estimated_prepared_retained_bytes: int
    estimated_index_scratch_bytes: int
    estimated_weight_generation_bytes: int
    estimated_current_and_staged_weights_bytes: int
    estimated_checkpoint_bytes: int
    estimated_event_audit_bytes: int
    estimated_auditor_temporary_bytes: int
    estimated_atomic_stage_bytes: int
    estimated_cache_bytes: int
    predicted_growth_bytes: int
    predicted_peak_owned_bytes: int

    def as_dict(self) -> dict[str, int]:
        return {"schema_version": 1, **self.__dict__}


def estimate_peak_disk(
    config: Mapping[str, Any],
    *,
    source_bytes: int,
    existing_retained_bytes: int = 0,
    estimated_boundaries: int | None = None,
    future_owned_bytes: int = 0,
    future_cache_temp_growth_bytes: int = 0,
) -> DiskEstimate:
    resources = config["resources"]
    preparation = config["preparation"]
    training = config["training"]
    if (
        source_bytes < 0
        or existing_retained_bytes < 0
        or future_owned_bytes < 0
        or future_cache_temp_growth_bytes < 0
    ):
        raise ValueError("disk-estimator byte counts must be nonnegative")
    if estimated_boundaries is not None and estimated_boundaries < 0:
        raise ValueError("estimated_boundaries must be nonnegative")

    # A strict UTF-8 source has no more decoded scalars (and therefore no more
    # boundary records) than source bytes.  A supplied validated boundary
    # count can tighten that proven upper bound.
    boundary_upper = source_bytes
    if estimated_boundaries is not None:
        boundary_upper = min(boundary_upper, int(estimated_boundaries))
    record_upper = min(
        int(preparation["max_record_bytes"]),
        ENCODED_RECORD_UPPER_BOUND_BYTES,
    )
    encoded = boundary_upper * record_upper
    # The five immutable preparation stages retain encoded/conflict chunks,
    # catalogue, grouped rows, postings, indexes, and manifests.
    prepared_retained = encoded * 6
    # External sorting can have both runs and a merged destination live.
    index_scratch = encoded * 2
    # One float32 combined weight per group cannot exceed the boundary count.
    weight_generation = max(4, int(boundary_upper) * 4)
    current_and_staged_weights = weight_generation * 2
    checkpoints = weight_generation * 3  # newest two plus one staged
    rounds = int(training["rounds"])
    checkpoint_every = int(training["checkpoint_every_rounds"])
    checkpoint_count = (rounds + checkpoint_every - 1) // checkpoint_every
    checkpoint_count = max(1, checkpoint_count)
    # Event frames are bounded fixed-shape canonical JSON.  Compact ancestry
    # anchors and retained auditor reports are also small canonical documents.
    event_audit = (
        rounds * 1024
        + checkpoint_count * 4096
        + min(rounds, 11) * 64 * 1024
    )
    auditor_temporary = (
        boundary_upper
        * FEATURES_PER_BOUNDARY
        * AUDITOR_INTERVAL_BYTES_PER_FEATURE
        + boundary_upper * AUDITOR_SNAPSHOT_BYTES_PER_ROW
    )
    atomic_stage = max(encoded, weight_generation)
    # The coordinator, workers, score cache, auditor, and metric reservoirs
    # share one aggregate active-data partition rather than one cap per worker.
    cache = min(
        int(resources["active_data_buffer_bytes"]),
        512 * 1024 * 1024,
    )
    growth = (
        future_owned_bytes
        + future_cache_temp_growth_bytes
        + prepared_retained
        + index_scratch
        + current_and_staged_weights
        + checkpoints
        + event_audit
        + auditor_temporary
        + atomic_stage
        + cache
    )
    peak = existing_retained_bytes + growth
    return DiskEstimate(
        existing_retained_bytes=existing_retained_bytes,
        source_bytes=source_bytes,
        estimated_future_owned_bytes=future_owned_bytes,
        estimated_future_cache_temp_growth_bytes=(
            future_cache_temp_growth_bytes
        ),
        estimated_boundary_upper_bound=boundary_upper,
        estimated_encoded_bytes=encoded,
        estimated_prepared_retained_bytes=prepared_retained,
        estimated_index_scratch_bytes=index_scratch,
        estimated_weight_generation_bytes=weight_generation,
        estimated_current_and_staged_weights_bytes=current_and_staged_weights,
        estimated_checkpoint_bytes=checkpoints,
        estimated_event_audit_bytes=event_audit,
        estimated_auditor_temporary_bytes=auditor_temporary,
        estimated_atomic_stage_bytes=atomic_stage,
        estimated_cache_bytes=cache,
        predicted_growth_bytes=growth,
        predicted_peak_owned_bytes=peak,
    )


def compare_disk_prediction_to_observation(
    preflight: Mapping[str, Any],
    observation: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a truthful estimator comparison without turning it into a gate."""

    try:
        estimate = preflight["estimate"]
        predicted_growth = int(estimate["predicted_growth_bytes"])
        predicted_peak = int(estimate["predicted_peak_owned_bytes"])
        observed_growth = int(observation["peak_growth_from_baseline_bytes"])
        observed_peak = int(observation["peak_total_bytes"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid prediction/observation report") from exc
    if min(predicted_growth, predicted_peak, observed_growth, observed_peak) < 0:
        raise ValueError("prediction/observation byte counts must be nonnegative")
    return {
        "schema_version": 1,
        "status": "observed",
        "threshold_status": "informational_no_approved_production_threshold",
        "prediction": {
            "growth_bytes": predicted_growth,
            "peak_owned_bytes": predicted_peak,
            "components": dict(estimate),
        },
        "observation": {
            "growth_bytes": observed_growth,
            "peak_owned_bytes": observed_peak,
            "retained_bytes_at_end": int(
                observation["final"]["retained_bytes"]
            ),
            "temporary_bytes_at_end": int(
                observation["final"]["temporary_bytes"]
            ),
            "sampled_peak_temporary_bytes": int(
                observation["peak_temporary_bytes"]
            ),
        },
        "observed_growth_over_prediction": (
            observed_growth / predicted_growth
            if predicted_growth
            else (0.0 if observed_growth == 0 else None)
        ),
        "observed_peak_over_prediction": (
            observed_peak / predicted_peak
            if predicted_peak
            else (0.0 if observed_peak == 0 else None)
        ),
        "observation_within_prediction": (
            observed_growth <= predicted_growth
            and observed_peak <= predicted_peak
        ),
    }


def disk_preflight(
    config: Mapping[str, Any],
    *,
    target_parent: Path,
    source_bytes: int,
    existing_retained_bytes: int = 0,
    estimated_boundaries: int | None = None,
    demo_session: bool = False,
    future_owned_bytes: int = 0,
) -> dict[str, Any]:
    usage = shutil.disk_usage(target_parent)
    cache_temp_allowance = (
        DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES if demo_session else 0
    )
    estimate = estimate_peak_disk(
        config,
        source_bytes=source_bytes,
        existing_retained_bytes=existing_retained_bytes,
        estimated_boundaries=estimated_boundaries,
        future_owned_bytes=future_owned_bytes,
        future_cache_temp_growth_bytes=cache_temp_allowance,
    )
    active_estimate = estimate_active_data_requirement(
        config,
        estimated_boundaries=estimate.estimated_boundary_upper_bound,
    )
    resources = config["resources"]
    minimum_free = int(resources["minimum_free_disk_bytes"])
    retained_cap = int(resources["retained_artifact_cap_bytes"])
    failures: list[str] = []
    if estimate.predicted_peak_owned_bytes > retained_cap:
        failures.append(
            "predicted retained/temporary peak exceeds retained_artifact_cap_bytes"
        )
    if usage.free - estimate.predicted_growth_bytes < minimum_free:
        failures.append("predicted growth would breach minimum_free_disk_bytes")
    if demo_session and estimate.predicted_peak_owned_bytes > DEMO_SESSION_CAP_BYTES:
        failures.append("predicted live demo ownership exceeds the 2 GiB session cap")
    if demo_session and usage.free - estimate.predicted_growth_bytes < DEMO_MINIMUM_FREE_BYTES:
        failures.append("predicted demo growth would leave less than 8 GiB free")
    if (
        active_estimate["minimum_required_bytes"]
        > active_estimate["configured_limit_bytes"]
    ):
        failures.append(
            "predicted shard inventory and concurrent corpus buffers exceed "
            "active_data_buffer_bytes"
        )
    report = {
        "schema_version": 1,
        "filesystem": {
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
            "free_fraction": usage.free / usage.total if usage.total else 0.0,
            "production_twenty_percent_reserve_met": usage.free >= usage.total * 0.20,
        },
        "estimate": estimate.as_dict(),
        "active_data_estimate": active_estimate,
        "minimum_free_disk_bytes": minimum_free,
        "retained_artifact_cap_bytes": retained_cap,
        "future_cache_temp_growth_allowance_bytes": (
            cache_temp_allowance
        ),
        "demo_session": demo_session,
        "accepted": not failures,
        "failures": failures,
    }
    if failures:
        raise ResourceRefusal("; ".join(failures))
    return report


def checkpoint_disk_preflight(
    config: Mapping[str, Any],
    *,
    target_parent: Path,
    ownership_scope: Path,
    staged_checkpoint_bytes: int,
    demo_session: bool,
) -> dict[str, Any]:
    """Recheck checkpoint and bounded future cache growth against live disk."""

    if type(staged_checkpoint_bytes) is not int or staged_checkpoint_bytes <= 0:
        raise ValueError("staged checkpoint byte estimate must be positive")
    existing = owned_tree_size(ownership_scope)
    usage = shutil.disk_usage(target_parent)
    cache_temp_allowance = (
        DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES if demo_session else 0
    )
    predicted_growth = staged_checkpoint_bytes + cache_temp_allowance
    predicted_peak = existing + predicted_growth
    resources = config["resources"]
    minimum_free = int(resources["minimum_free_disk_bytes"])
    retained_cap = int(resources["retained_artifact_cap_bytes"])
    failures: list[str] = []
    if predicted_peak > retained_cap:
        failures.append(
            "checkpoint peak exceeds retained_artifact_cap_bytes"
        )
    if usage.free - predicted_growth < minimum_free:
        failures.append("checkpoint growth would breach minimum_free_disk_bytes")
    if demo_session and predicted_peak > DEMO_SESSION_CAP_BYTES:
        failures.append(
            "checkpoint would exceed the 2 GiB live demo session cap"
        )
    if (
        demo_session
        and usage.free - predicted_growth < DEMO_MINIMUM_FREE_BYTES
    ):
        failures.append(
            "checkpoint growth would leave less than 8 GiB free"
        )
    report = {
        "schema_version": 1,
        "kind": "incremental_checkpoint_preflight",
        "ownership_scope": str(Path(ownership_scope).resolve(strict=False)),
        "filesystem": {
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
            "free_fraction": (
                usage.free / usage.total if usage.total else 0.0
            ),
            "production_twenty_percent_reserve_met": (
                usage.free >= usage.total * 0.20
            ),
        },
        "estimate": {
            "schema_version": 1,
            "existing_owned_bytes": existing,
            "staged_checkpoint_bytes": staged_checkpoint_bytes,
            "future_cache_temp_growth_allowance_bytes": (
                cache_temp_allowance
            ),
            "predicted_growth_bytes": predicted_growth,
            "predicted_peak_owned_bytes": predicted_peak,
        },
        "minimum_free_disk_bytes": minimum_free,
        "retained_artifact_cap_bytes": retained_cap,
        "future_cache_temp_growth_allowance_bytes": (
            cache_temp_allowance
        ),
        "demo_session": demo_session,
        "accepted": not failures,
        "failures": failures,
    }
    if failures:
        raise ResourceRefusal("; ".join(failures))
    return report
