"""Operational timing and I/O summaries (never part of logical event identity)."""

from __future__ import annotations

import hashlib
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


MEASUREMENT_REPORT_SCHEMA = 2
CHECKPOINT_OVERHEAD_COMPARISON_SCHEMA = 1
METRIC_SAMPLE_CAPACITY = 4096


def _target_status(value: float | None, limit: float) -> str:
    if value is None:
        return "not_measured"
    return "pass" if value < limit else "fail"


def compare_alternating_checkpoint_overhead(
    alternating_runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare repeated alternating spacing/final-only wall measurements.

    The benchmark's two mandatory worker-topology children cannot also vary
    checkpoint policy without conflating independent variables.  The manual
    sharded-demo harness can feed this helper a bounded sequence such as
    spacing, final-only, spacing, final-only.
    """

    if len(alternating_runs) < 4 or len(alternating_runs) % 2:
        raise ValueError(
            "checkpoint overhead requires an even sequence of at least four runs"
        )
    expected_next: str | None = None
    workload_identity: str | None = None
    configured: list[float] = []
    final_only: list[float] = []
    normalized: list[dict[str, Any]] = []
    for index, run in enumerate(alternating_runs):
        supplied_identity = run.get("workload_identity")
        if not isinstance(supplied_identity, str) or not supplied_identity:
            raise ValueError(
                "checkpoint overhead run lacks a workload_identity"
            )
        if workload_identity is None:
            workload_identity = supplied_identity
        elif supplied_identity != workload_identity:
            raise ValueError(
                "checkpoint overhead workload identities differ"
            )
        topology = run.get("checkpoint_policy")
        if topology not in {"configured-spacing", "final-only"}:
            raise ValueError("invalid checkpoint_policy in overhead sequence")
        if expected_next is None:
            expected_next = str(topology)
        if topology != expected_next:
            raise ValueError("checkpoint overhead runs are not alternating")
        expected_next = (
            "final-only"
            if topology == "configured-spacing"
            else "configured-spacing"
        )
        try:
            wall_seconds = float(run["wall_seconds"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid checkpoint overhead wall time") from exc
        if not math.isfinite(wall_seconds) or not (wall_seconds > 0.0):
            raise ValueError("checkpoint overhead wall time must be positive")
        destination = (
            configured
            if topology == "configured-spacing"
            else final_only
        )
        destination.append(wall_seconds)
        normalized.append(
            {
                "sequence_index": index,
                "workload_identity": supplied_identity,
                "checkpoint_policy": topology,
                "wall_seconds": wall_seconds,
            }
        )
    configured_median = statistics.median(configured)
    final_only_median = statistics.median(final_only)
    overhead = (
        configured_median - final_only_median
    ) / final_only_median
    return {
        "schema_version": CHECKPOINT_OVERHEAD_COMPARISON_SCHEMA,
        "status": _target_status(overhead, 0.10),
        "method": (
            "median wall time of repeated strictly alternating configured-"
            "spacing and final-only runs"
        ),
        "workload_identity": workload_identity,
        "runs": normalized,
        "configured_spacing_median_wall_seconds": configured_median,
        "final_only_median_wall_seconds": final_only_median,
        "measured_overhead_fraction": overhead,
        "target_fraction_exclusive": 0.10,
        "target_is_nonblocking": True,
    }


def unmeasured_checkpoint_overhead_report() -> dict[str, Any]:
    """Explain why the fixed two-topology public benchmark has no overhead pass."""

    return {
        "schema_version": CHECKPOINT_OVERHEAD_COMPARISON_SCHEMA,
        "status": "not_measured",
        "method": (
            "requires at least four strictly alternating configured-spacing "
            "and final-only sharded-demo runs"
        ),
        "measured_overhead_fraction": None,
        "target_fraction_exclusive": 0.10,
        "target_is_nonblocking": True,
        "reason": (
            "the public benchmark is intentionally limited to its mandatory "
            "one-worker and configured-worker children; their checkpoint "
            "policies are identical, so checkpoint overhead cannot be inferred"
        ),
    }


class BoundedSeries:
    """Constant-cap deterministic reservoir plus exact count and sum."""

    def __init__(
        self,
        values: Iterable[int | float] = (),
        *,
        capacity: int = METRIC_SAMPLE_CAPACITY,
    ) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("metric sample capacity must be positive")
        self.capacity = capacity
        self.count = 0
        self.total: int | float = 0
        self._samples: list[int | float] = []
        for value in values:
            self.append(value)

    def append(self, value: int | float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("metric sample must be numeric")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("metric sample must be finite")
        if value < 0:
            raise ValueError("metric sample must be nonnegative")
        self.count += 1
        self.total += value
        if len(self._samples) < self.capacity:
            self._samples.append(value)
            return
        # Deterministic Algorithm-R-style replacement.  The count is the
        # entire input, so large runs remain representative without retaining
        # a corpus-sized timing or I/O vector.
        draw = int.from_bytes(
            hashlib.sha256(self.count.to_bytes(16, "big")).digest()[:8],
            "big",
        ) % self.count
        if draw < self.capacity:
            self._samples[draw] = value

    def __len__(self) -> int:
        return self.count

    def release_samples(self) -> None:
        """Release retained operational samples after materializing a report."""

        self._samples.clear()

    def quantile(self, fraction: float, *, median: bool = False) -> float | None:
        if not self._samples:
            return None
        if median:
            return float(statistics.median(self._samples))
        ordered = sorted(self._samples)
        index = max(
            0,
            min(
                len(ordered) - 1,
                int((len(ordered) - 1) * fraction + 0.999999),
            ),
        )
        return float(ordered[index])

    def sampling_report(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "method": (
                "exact-all-samples"
                if self.count <= self.capacity
                else "deterministic-sha256-reservoir"
            ),
            "population_count": self.count,
            "retained_sample_count": len(self._samples),
            "retained_sample_capacity": self.capacity,
            "exact_count_and_sum": True,
        }


@dataclass
class TrainingMeasurements:
    preparation_seconds: float = 0.0
    encoded_rows: int = 0
    feature_occurrences: int = 0
    preparation_bytes_read: int = 0
    preparation_bytes_written: int = 0
    round_seconds: BoundedSeries | Sequence[float] = field(
        default_factory=BoundedSeries
    )
    round_bytes_read: BoundedSeries | Sequence[int] = field(
        default_factory=BoundedSeries
    )
    round_bytes_written: BoundedSeries | Sequence[int] = field(
        default_factory=BoundedSeries
    )
    checkpoint_seconds: BoundedSeries | Sequence[float] = field(
        default_factory=BoundedSeries
    )
    checkpoint_rounds: BoundedSeries | Sequence[int] = field(
        default_factory=BoundedSeries
    )
    active_data_buffer_bytes: int | None = None
    wall_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "round_seconds",
            "round_bytes_read",
            "round_bytes_written",
            "checkpoint_seconds",
            "checkpoint_rounds",
        ):
            supplied = getattr(self, name)
            if not isinstance(supplied, BoundedSeries):
                setattr(self, name, BoundedSeries(supplied))

    def release_samples(self) -> None:
        for name in (
            "round_seconds",
            "round_bytes_read",
            "round_bytes_written",
            "checkpoint_seconds",
            "checkpoint_rounds",
        ):
            series = getattr(self, name)
            assert isinstance(series, BoundedSeries)
            series.release_samples()

    def report(self, checkpoint_every_rounds: int) -> dict[str, Any]:
        assert isinstance(self.round_seconds, BoundedSeries)
        assert isinstance(self.round_bytes_read, BoundedSeries)
        assert isinstance(self.round_bytes_written, BoundedSeries)
        assert isinstance(self.checkpoint_seconds, BoundedSeries)
        assert isinstance(self.checkpoint_rounds, BoundedSeries)
        round_total = float(self.round_seconds.total)
        checkpoint_total = float(self.checkpoint_seconds.total)
        median = self.round_seconds.quantile(0.5, median=True)
        p95 = self.round_seconds.quantile(0.95)
        average = round_total / len(self.round_seconds) if self.round_seconds else None
        checkpoint_average = (
            checkpoint_total / len(self.checkpoint_seconds)
            if self.checkpoint_seconds
            else None
        )
        checkpoint_duration_fraction = (
            checkpoint_total / round_total
            if round_total > 0
            else None
        )
        rows_per_second = (
            self.encoded_rows / self.preparation_seconds
            if self.preparation_seconds > 0
            else None
        )
        occurrences_per_second = (
            self.feature_occurrences / self.preparation_seconds
            if self.preparation_seconds > 0
            else None
        )
        end_to_end_seconds = (
            self.preparation_seconds + self.wall_seconds
        )
        end_to_end_rows_per_second = (
            self.encoded_rows / end_to_end_seconds
            if end_to_end_seconds > 0
            else None
        )
        end_to_end_occurrences_per_second = (
            self.feature_occurrences / end_to_end_seconds
            if end_to_end_seconds > 0
            else None
        )
        per_round_read = (
            self.round_bytes_read.total / len(self.round_bytes_read)
            if self.round_bytes_read
            else None
        )
        per_round_written = (
            self.round_bytes_written.total / len(self.round_bytes_written)
            if self.round_bytes_written
            else None
        )
        projections: dict[str, Any] = {}
        if average is not None:
            for rounds in (10_000, 100_000):
                rounds_seconds = average * rounds
                checkpoint_count = (
                    rounds + checkpoint_every_rounds - 1
                ) // checkpoint_every_rounds
                projections[str(rounds)] = {
                    "schema_version": 1,
                    "basis": (
                        "one observed preparation plus observed arithmetic "
                        "mean complete-round time"
                    ),
                    "runtime_seconds": (
                        self.preparation_seconds + rounds_seconds
                    ),
                    "rounds_runtime_seconds": rounds_seconds,
                    "one_time_preparation_seconds": (
                        self.preparation_seconds
                    ),
                    "bytes_read": (
                        self.preparation_bytes_read
                        + int(per_round_read * rounds)
                        if per_round_read is not None
                        else None
                    ),
                    "bytes_written": (
                        self.preparation_bytes_written
                        + int(per_round_written * rounds)
                        if per_round_written is not None
                        else None
                    ),
                    "round_bytes_read": (
                        int(per_round_read * rounds)
                        if per_round_read is not None
                        else None
                    ),
                    "round_bytes_written": (
                        int(per_round_written * rounds)
                        if per_round_written is not None
                        else None
                    ),
                    "one_time_preparation_bytes_read": (
                        self.preparation_bytes_read
                    ),
                    "one_time_preparation_bytes_written": (
                        self.preparation_bytes_written
                    ),
                    "projected_checkpoint_count": checkpoint_count,
                }
        expected_lost_work = (
            checkpoint_every_rounds * average
            if average is not None
            else None
        )
        metric_series = {
            "round_seconds": self.round_seconds.sampling_report(),
            "round_bytes_read": self.round_bytes_read.sampling_report(),
            "round_bytes_written": (
                self.round_bytes_written.sampling_report()
            ),
            "checkpoint_seconds": (
                self.checkpoint_seconds.sampling_report()
            ),
            "checkpoint_rounds": (
                self.checkpoint_rounds.sampling_report()
            ),
        }
        logical_sample_capacity_bytes = sum(
            int(item["retained_sample_capacity"]) * 8
            for item in metric_series.values()
        )
        if (
            self.active_data_buffer_bytes is not None
            and logical_sample_capacity_bytes
            > self.active_data_buffer_bytes
        ):
            raise ValueError(
                "metric reservoirs exceed active data buffer"
            )
        return {
            "schema_version": MEASUREMENT_REPORT_SCHEMA,
            "throughput": {
                "schema_version": 1,
                "preparation_rows_per_second": rows_per_second,
                "preparation_feature_occurrences_per_second": (
                    occurrences_per_second
                ),
                "end_to_end_rows_per_second": (
                    end_to_end_rows_per_second
                ),
                "end_to_end_feature_occurrences_per_second": (
                    end_to_end_occurrences_per_second
                ),
                "end_to_end_seconds": end_to_end_seconds,
            },
            "preparation": {
                "seconds": self.preparation_seconds,
                "encoded_rows": self.encoded_rows,
                "feature_occurrences": self.feature_occurrences,
                "rows_per_second": rows_per_second,
                "feature_occurrences_per_second": occurrences_per_second,
                "bytes_read": self.preparation_bytes_read,
                "bytes_written": self.preparation_bytes_written,
            },
            "training": {
                "round_count": len(self.round_seconds),
                "median_round_seconds": median,
                "p95_round_seconds": p95,
                "average_round_seconds": average,
                "bytes_read_per_round": per_round_read,
                "bytes_written_per_round": per_round_written,
                "round_time_quantiles": (
                    self.round_seconds.sampling_report()
                ),
            },
            "checkpoint": {
                "count": len(self.checkpoint_seconds),
                "average_duration_seconds": checkpoint_average,
                "duration_fraction_of_measured_round_time": (
                    checkpoint_duration_fraction
                ),
                # A single run only supports time attribution, not a causal
                # overhead comparison.  Keep the old field explicitly null so
                # consumers cannot mistake attribution for the required
                # alternating-run experiment.
                "measured_overhead_fraction": None,
                "target_below_ten_percent": None,
                "overhead_status": "not_measured",
                "configured_interval_rounds": checkpoint_every_rounds,
                "expected_lost_work_seconds": expected_lost_work,
                "expected_lost_work_basis": (
                    "configured interval multiplied by the observed mean "
                    "complete-round duration; checkpoint rounds are already "
                    "included in round timing"
                ),
                "recovery_target_below_thirty_minutes": (
                    expected_lost_work < 1800
                    if expected_lost_work is not None
                    else None
                ),
                "recovery_target_status": _target_status(
                    expected_lost_work, 1800.0
                ),
                "recovery_target_is_nonblocking": True,
            },
            "checkpoint_overhead_experiment": (
                unmeasured_checkpoint_overhead_report()
            ),
            "buffer_bounds": {
                "schema_version": 1,
                "logical_bytes_per_retained_sample": 8,
                "logical_sample_capacity_bytes": (
                    logical_sample_capacity_bytes
                ),
                "active_data_buffer_bytes": (
                    self.active_data_buffer_bytes
                ),
                "series": metric_series,
            },
            "projections": projections,
            "wall_seconds": self.wall_seconds,
        }
