from __future__ import annotations

import copy
import threading

import pytest

from budoux_pipeline.telemetry import (
    RSS_MAX_SAMPLE_GAP_NS,
    RSS_REPORT_SCHEMA_VERSION,
    RSS_SAMPLE_INTERVAL_NS,
    RSS_SAMPLE_INTERVAL_SECONDS,
    CohortRSS,
    ProcessSampler,
)
from budoux_pipeline.trainer import TrainingError, _Coordinator
from budoux_pipeline.verify import VerificationError, _verify_rss_report


def _complete_rss_report(
    *,
    cap_bytes: int = 100,
    workers: int = 2,
) -> dict[str, object]:
    nonce = "a" * 32
    identities = [
        *(f"{nonce}:worker:{worker_id}" for worker_id in range(workers)),
        f"coordinator:{'b' * 24}",
    ]
    summaries = [
        {
            "identity": identity,
            "pid": 1000 + index,
            "role": (
                "coordinator"
                if identity.startswith("coordinator:")
                else "worker"
            ),
            "sample_count": 2,
            "first_monotonic_ns": 1_000_000_000 + index,
            "last_monotonic_ns": 1_500_000_000 + index,
            "maximum_gap_ns": 500_000_000,
            "final": True,
        }
        for index, identity in enumerate(sorted(identities))
    ]
    return {
        "schema_version": RSS_REPORT_SCHEMA_VERSION,
        "measurement": (
            "conservative_observational_process_high_water_cohort"
        ),
        "sampling_interval_ns": RSS_SAMPLE_INTERVAL_NS,
        "maximum_allowed_sample_gap_ns": RSS_MAX_SAMPLE_GAP_NS,
        "cap_bytes": cap_bytes,
        "maximum_cohort_sum_bytes": cap_bytes - 1,
        "samples": 2 * (workers + 1),
        "complete": True,
        "final_identities": sorted(identities),
        "identity_summaries": summaries,
        "cadence_observed": True,
        "cap_observed": True,
        "violations": [],
    }


def _message(
    *,
    identity: str,
    pid: int,
    role: str,
    monotonic_ns: int,
    exiting: bool,
    rss: int = 10,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "identity": identity,
        "pid": pid,
        "role": role,
        "rss_high_water_bytes": rss,
        "monotonic_ns": monotonic_ns,
        "exiting": exiting,
    }


def test_incomplete_cohort_can_never_claim_cap_observed() -> None:
    cohort = CohortRSS(cap_bytes=100)
    cohort.observe(
        _message(
            identity="worker:0",
            pid=100,
            role="worker",
            monotonic_ns=1,
            exiting=True,
        )
    )
    cohort.mark_incomplete()
    report = cohort.report()
    assert report["complete"] is False
    assert report["cap_observed"] is False

    live = CohortRSS(cap_bytes=100)
    live.observe(
        _message(
            identity="worker:0",
            pid=100,
            role="worker",
            monotonic_ns=1,
            exiting=False,
        )
    )
    live_report = live.report()
    assert live_report["complete"] is False
    assert live_report["cap_observed"] is False


def test_complete_cohort_records_bounded_identity_cadence() -> None:
    identity = f"{'a' * 32}:worker:0"
    cohort = CohortRSS(cap_bytes=100)
    for timestamp, exiting in (
        (1_000_000_000, False),
        (1_500_000_000, False),
        (2_000_000_000, True),
    ):
        cohort.observe(
            _message(
                identity=identity,
                pid=101,
                role="worker",
                monotonic_ns=timestamp,
                exiting=exiting,
            )
        )
    report = cohort.report()
    assert report["schema_version"] == RSS_REPORT_SCHEMA_VERSION
    assert report["sampling_interval_ns"] == RSS_SAMPLE_INTERVAL_NS
    assert report["maximum_allowed_sample_gap_ns"] == (
        RSS_MAX_SAMPLE_GAP_NS
    )
    assert report["complete"] is True
    assert report["cadence_observed"] is True
    assert report["cap_observed"] is True
    assert report["identity_summaries"] == [
        {
            "identity": identity,
            "pid": 101,
            "role": "worker",
            "sample_count": 3,
            "first_monotonic_ns": 1_000_000_000,
            "last_monotonic_ns": 2_000_000_000,
            "maximum_gap_ns": 500_000_000,
            "final": True,
        }
    ]


def test_gap_over_one_second_prevents_completeness_and_cap_acceptance() -> None:
    cohort = CohortRSS(cap_bytes=100)
    identity = f"{'a' * 32}:worker:0"
    cohort.observe(
        _message(
            identity=identity,
            pid=101,
            role="worker",
            monotonic_ns=1,
            exiting=False,
        )
    )
    cohort.observe(
        _message(
            identity=identity,
            pid=101,
            role="worker",
            monotonic_ns=RSS_MAX_SAMPLE_GAP_NS + 2,
            exiting=True,
        )
    )
    report = cohort.report()
    assert report["identity_summaries"][0]["maximum_gap_ns"] == (
        RSS_MAX_SAMPLE_GAP_NS + 1
    )
    assert report["complete"] is False
    assert report["cadence_observed"] is False
    assert report["cap_observed"] is False


def test_sampler_default_has_margin_below_one_second() -> None:
    sampler = ProcessSampler("worker", "worker:0", lambda _: None)
    assert sampler._interval == RSS_SAMPLE_INTERVAL_SECONDS
    assert sampler._interval <= 0.1
    with pytest.raises(ValueError, match="no greater than"):
        ProcessSampler(
            "worker",
            "worker:0",
            lambda _: None,
            interval_seconds=0.75,
        )


def test_sampler_background_failure_is_raised_by_close() -> None:
    background_failed = threading.Event()
    calls = 0

    def emit(_: dict[str, object]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            background_failed.set()
            raise ValueError("telemetry transport failed")

    sampler = ProcessSampler(
        "worker",
        "worker:0",
        emit,
        interval_seconds=0.01,
    ).start()
    assert background_failed.wait(timeout=2.0)
    with pytest.raises(RuntimeError, match="sampler thread failed") as caught:
        sampler.close()
    assert isinstance(caught.value.__cause__, ValueError)


def test_normal_coordinator_exit_rejects_marked_incomplete_telemetry() -> None:
    coordinator = object.__new__(_Coordinator)
    coordinator.pool = None
    coordinator.coordinator_identity = f"coordinator:{'c' * 24}"
    coordinator.coordinator_sampler = type(
        "Sampler",
        (),
        {"close": lambda self: None},
    )()
    coordinator.cohort = CohortRSS(cap_bytes=100)
    coordinator.cohort.observe(
        _message(
            identity=coordinator.coordinator_identity,
            pid=102,
            role="coordinator",
            monotonic_ns=1,
            exiting=True,
        )
    )
    coordinator.cohort.mark_incomplete()
    coordinator._drain_until_final = lambda expected: None

    with pytest.raises(
        TrainingError,
        match="telemetry remained incomplete",
    ) as caught:
        coordinator.__exit__(None, None, None)
    message = str(caught.value)
    assert '"cohort_complete_flag":false' in message
    assert '"current_identities":[]' in message
    assert '"identity_summaries":[' in message


def test_verifier_accepts_exact_complete_under_cap_cohort() -> None:
    _verify_rss_report(
        _complete_rss_report(),
        expected_cap_bytes=100,
        expected_workers=2,
    )


@pytest.mark.parametrize(
    "mutation",
    (
        lambda report: report.update({"unexpected": 1}),
        lambda report: report.update(
            {"complete": False, "cap_observed": True}
        ),
        lambda report: report.update({"cap_observed": False}),
        lambda report: report.update(
            {
                "maximum_cohort_sum_bytes": 101,
                "violations": [{"cohort_sum_bytes": 101}],
            }
        ),
        lambda report: report.update({"cap_bytes": 101}),
        lambda report: report.update({"samples": 5}),
        lambda report: report.update({"cadence_observed": False}),
        lambda report: report.update(
            {"maximum_allowed_sample_gap_ns": 1_000_000_001}
        ),
        lambda report: report["final_identities"].pop(),
        lambda report: report["final_identities"].append(
            f"{'d' * 32}:worker:2"
        ),
        lambda report: report["identity_summaries"][0].update(
            {"maximum_gap_ns": 1_000_000_001}
        ),
        lambda report: report["identity_summaries"][0].update(
            {"final": False}
        ),
        lambda report: report["identity_summaries"][0].update(
            {"role": "coordinator"}
        ),
        lambda report: report["identity_summaries"][0].update(
            {"pid": report["identity_summaries"][1]["pid"]}
        ),
    ),
)
def test_verifier_rejects_nonexact_or_unaccepted_rss_report(
    mutation,
) -> None:
    report = copy.deepcopy(_complete_rss_report())
    mutation(report)
    with pytest.raises(VerificationError, match="training RSS report"):
        _verify_rss_report(
            report,
            expected_cap_bytes=100,
            expected_workers=2,
        )
