"""Process-owned resident-memory telemetry.

The pipeline deliberately uses :mod:`resource` rather than process-table
inspection.  Each participating Python process samples its own high-water mark
and sends it to the coordinator.  The coordinator retains the largest sum for
the cohort that was alive at the same sampling instant.
"""

from __future__ import annotations

import os
import platform
import queue
import resource
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


RSS_REPORT_SCHEMA_VERSION = 2
RSS_SAMPLE_INTERVAL_SECONDS = 0.1
RSS_SAMPLE_INTERVAL_NS = int(RSS_SAMPLE_INTERVAL_SECONDS * 1_000_000_000)
RSS_MAX_SAMPLE_GAP_NS = 1_000_000_000


def rss_high_water_bytes() -> int:
    """Return this process' maximum resident set size in bytes."""

    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Darwin reports bytes; Linux and the BSDs exposed by Python report KiB.
    if platform.system() == "Darwin":
        return value
    return value * 1024


def telemetry_message(role: str, identity: str, *, exiting: bool = False) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "pid": os.getpid(),
        "role": role,
        "identity": identity,
        "rss_high_water_bytes": rss_high_water_bytes(),
        "monotonic_ns": time.monotonic_ns(),
        "exiting": bool(exiting),
    }


class ProcessSampler:
    """Sample the current process in a daemon thread and emit a final sample."""

    def __init__(
        self,
        role: str,
        identity: str,
        emit: Callable[[dict[str, Any]], None],
        interval_seconds: float = RSS_SAMPLE_INTERVAL_SECONDS,
    ) -> None:
        if not 0 < interval_seconds <= RSS_SAMPLE_INTERVAL_SECONDS:
            raise ValueError(
                "RSS sampling interval must be positive and no greater than "
                f"{RSS_SAMPLE_INTERVAL_SECONDS:g} seconds"
            )
        self._role = role
        self._identity = identity
        self._emit = emit
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"rss-{role}-{identity}",
            daemon=True,
        )
        self._started = False
        self._error: BaseException | None = None

    def start(self) -> "ProcessSampler":
        if not self._started:
            self._emit(telemetry_message(self._role, self._identity))
            self._thread.start()
            self._started = True
        return self

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._interval):
                self._emit(telemetry_message(self._role, self._identity))
        except BaseException as exc:
            self._error = exc
            self._stop.set()

    def close(self) -> None:
        if not self._started:
            return
        self._stop.set()
        self._thread.join(timeout=max(2.0, self._interval * 2))
        try:
            if self._thread.is_alive():
                raise RuntimeError("RSS sampler thread did not stop")
            if self._error is not None:
                raise RuntimeError("RSS sampler thread failed") from self._error
            self._emit(
                telemetry_message(
                    self._role,
                    self._identity,
                    exiting=True,
                )
            )
        finally:
            self._started = False

    def __enter__(self) -> "ProcessSampler":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass
class _IdentityCadence:
    pid: int
    role: str
    sample_count: int
    first_monotonic_ns: int
    last_monotonic_ns: int
    maximum_gap_ns: int = 0
    final: bool = False

    def observe(self, *, monotonic_ns: int, exiting: bool) -> None:
        if self.final:
            raise ValueError("RSS sample followed an identity's final sample")
        if monotonic_ns < self.last_monotonic_ns:
            raise ValueError("RSS sample monotonic time moved backwards")
        self.maximum_gap_ns = max(
            self.maximum_gap_ns,
            monotonic_ns - self.last_monotonic_ns,
        )
        self.last_monotonic_ns = monotonic_ns
        self.sample_count += 1
        self.final = exiting

    def report(self, identity: str) -> dict[str, Any]:
        return {
            "identity": identity,
            "pid": self.pid,
            "role": self.role,
            "sample_count": self.sample_count,
            "first_monotonic_ns": self.first_monotonic_ns,
            "last_monotonic_ns": self.last_monotonic_ns,
            "maximum_gap_ns": self.maximum_gap_ns,
            "final": self.final,
        }


@dataclass
class CohortRSS:
    """Conservative aggregate high-water accounting for a live process cohort."""

    cap_bytes: int
    current: dict[str, int] = field(default_factory=dict)
    maximum_cohort_sum_bytes: int = 0
    samples: int = 0
    complete: bool = True
    final_identities: set[str] = field(default_factory=set)
    violations: list[dict[str, Any]] = field(default_factory=list)
    identity_cadence: dict[str, _IdentityCadence] = field(
        default_factory=dict
    )

    def observe(self, message: dict[str, Any]) -> None:
        if (
            not isinstance(message, dict)
            or message.get("schema_version") != 1
            or not isinstance(message.get("identity"), str)
            or not message["identity"]
            or type(message.get("pid")) is not int
            or message["pid"] <= 0
            or message.get("role") not in {"coordinator", "worker"}
            or type(message.get("rss_high_water_bytes")) is not int
            or message["rss_high_water_bytes"] < 0
            or type(message.get("monotonic_ns")) is not int
            or message["monotonic_ns"] <= 0
            or type(message.get("exiting")) is not bool
        ):
            self.complete = False
            raise ValueError("invalid RSS telemetry message")
        identity = message["identity"]
        pid = message["pid"]
        role = message["role"]
        rss = message["rss_high_water_bytes"]
        monotonic_ns = message["monotonic_ns"]
        exiting = message["exiting"]
        cadence = self.identity_cadence.get(identity)
        if cadence is None:
            cadence = _IdentityCadence(
                pid=pid,
                role=role,
                sample_count=1,
                first_monotonic_ns=monotonic_ns,
                last_monotonic_ns=monotonic_ns,
                final=exiting,
            )
            self.identity_cadence[identity] = cadence
        else:
            if cadence.pid != pid or cadence.role != role:
                self.complete = False
                raise ValueError("RSS telemetry identity metadata changed")
            try:
                cadence.observe(
                    monotonic_ns=monotonic_ns,
                    exiting=exiting,
                )
            except ValueError:
                self.complete = False
                raise
        # An exiting process remains in the cohort for this final observation.
        self.current[identity] = max(rss, self.current.get(identity, 0))
        cohort_sum = sum(self.current.values())
        self.maximum_cohort_sum_bytes = max(self.maximum_cohort_sum_bytes, cohort_sum)
        self.samples += 1
        if cohort_sum > self.cap_bytes:
            self.violations.append(
                {
                    "identity": identity,
                    "cohort_sum_bytes": cohort_sum,
                    "cap_bytes": self.cap_bytes,
                    "monotonic_ns": int(message.get("monotonic_ns", 0)),
                }
            )
        if exiting:
            self.current.pop(identity, None)
            self.final_identities.add(identity)

    def record_wait4_exit(
        self,
        identity: str,
        wait4_rusage: resource.struct_rusage,
        *,
        pid: int,
        role: str,
    ) -> None:
        raw = int(wait4_rusage.ru_maxrss)
        rss = raw if platform.system() == "Darwin" else raw * 1024
        self.observe(
            {
                "schema_version": 1,
                "identity": identity,
                "pid": pid,
                "role": role,
                "rss_high_water_bytes": rss,
                "monotonic_ns": time.monotonic_ns(),
                "exiting": True,
            }
        )

    def mark_incomplete(self) -> None:
        self.complete = False

    @property
    def telemetry_complete(self) -> bool:
        return (
            self.complete
            and not self.current
            and bool(self.identity_cadence)
            and all(
                cadence.final
                and cadence.sample_count >= 2
                and cadence.maximum_gap_ns <= RSS_MAX_SAMPLE_GAP_NS
                for cadence in self.identity_cadence.values()
            )
        )

    def report(self) -> dict[str, Any]:
        complete = self.telemetry_complete
        summaries = [
            self.identity_cadence[identity].report(identity)
            for identity in sorted(self.identity_cadence)
        ]
        return {
            "schema_version": RSS_REPORT_SCHEMA_VERSION,
            "measurement": "conservative_observational_process_high_water_cohort",
            "sampling_interval_ns": RSS_SAMPLE_INTERVAL_NS,
            "maximum_allowed_sample_gap_ns": RSS_MAX_SAMPLE_GAP_NS,
            "cap_bytes": self.cap_bytes,
            "maximum_cohort_sum_bytes": self.maximum_cohort_sum_bytes,
            "samples": self.samples,
            "complete": complete,
            "final_identities": sorted(self.final_identities),
            "identity_summaries": summaries,
            "cadence_observed": complete,
            "cap_observed": (
                complete
                and not self.violations
                and self.maximum_cohort_sum_bytes <= self.cap_bytes
            ),
            "violations": self.violations,
        }


def drain_telemetry(source: Any, cohort: CohortRSS) -> int:
    """Drain a queue-like telemetry source without blocking."""

    drained = 0
    while True:
        try:
            message = source.get_nowait()
        except queue.Empty:
            return drained
        cohort.observe(message)
        drained += 1
