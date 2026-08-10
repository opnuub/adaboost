from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import pytest

from budoux_pipeline.errors import ConfigurationError, PipelineRuntimeError
from budoux_pipeline.fsutil import (
    acquire_sibling_lock,
    atomic_publish_directory,
    atomic_write_bytes,
    create_owned_directory,
    remove_owned_directory,
    scan_utf8_source,
    validate_contained_path,
)
from budoux_pipeline.runtime import (
    RSS_MAX_SAMPLE_GAP_NS,
    RSS_SAMPLE_INTERVAL_SECONDS,
    CohortRssTracker,
    SelfRssReporter,
    normalized_rusage_maxrss,
    validate_launcher_rss_report,
)


def test_atomic_file_and_exclusive_directory_publication(demo_workspace: Path) -> None:
    target_file = demo_workspace / "manifest.json"
    atomic_write_bytes(target_file, b"first")
    atomic_write_bytes(target_file, b"second")
    assert target_file.read_bytes() == b"second"

    stage = demo_workspace / ".explicit-stage"
    stage.mkdir()
    (stage / "value").write_bytes(b"durable")
    target = demo_workspace / "published"
    atomic_publish_directory(stage, target)
    assert (target / "value").read_bytes() == b"durable"
    assert not stage.exists()

    replacement = demo_workspace / ".replacement-stage"
    replacement.mkdir()
    (replacement / "value").write_bytes(b"must-not-replace")
    with pytest.raises(ConfigurationError, match="already exists"):
        atomic_publish_directory(replacement, target)
    assert (target / "value").read_bytes() == b"durable"


def test_owned_directory_cleanup_requires_exact_marker(demo_workspace: Path) -> None:
    target = demo_workspace / "run"
    invocation, ownership = create_owned_directory(
        target,
        purpose="invoke",
        command="train",
    )
    assert oct(invocation.stat().st_mode & 0o777) == "0o700"
    assert (invocation / "scratch").is_dir()
    (invocation / "scratch" / "temporary").write_bytes(b"x")
    remove_owned_directory(
        invocation,
        purpose="invoke",
        command="train",
        target=target,
        nonce=ownership.nonce,
    )
    assert not invocation.exists()


def test_sibling_lock_inode_persists(demo_workspace: Path) -> None:
    target = demo_workspace / "run"
    lock = acquire_sibling_lock(target, shared=False, command="train")
    inode = os.lstat(lock.path).st_ino
    lock.close()
    second = acquire_sibling_lock(target, shared=True, command="verify")
    try:
        assert os.lstat(second.path).st_ino == inode
    finally:
        second.close()


def test_source_scan_hashes_raw_bytes_and_accepts_literal_bom_nul(
    demo_workspace: Path,
) -> None:
    source = demo_workspace / "source.txt"
    source.write_bytes(b"\xef\xbb\xbfA\x00B\r\nC")
    scanned = scan_utf8_source(source)
    assert scanned.byte_count == source.stat().st_size
    assert scanned.identity.size == scanned.byte_count
    assert len(scanned.sha256) == 64


def test_containment_rejects_missing_parent_and_symlink(demo_workspace: Path) -> None:
    with pytest.raises(ConfigurationError, match="parent does not exist"):
        validate_contained_path(
            demo_workspace / "missing" / "run",
            demo_workspace,
            final_may_be_missing=True,
        )
    real = demo_workspace / "real"
    real.mkdir()
    link = demo_workspace / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ConfigurationError, match="symlink"):
        validate_contained_path(
            link / "run",
            demo_workspace,
            final_may_be_missing=True,
        )


def test_rss_units_and_alive_cohort_sums_are_not_cumulative() -> None:
    assert normalized_rusage_maxrss(7, system="Darwin") == 7
    assert normalized_rusage_maxrss(7, system="Linux") == 7 * 1024
    tracker = CohortRssTracker()
    tracker.record(101, 10)
    tracker.record(202, 20)
    tracker.record(101, 12, final=True)
    tracker.record(202, 25)
    tracker.record(202, 25, final=True)
    tracker.record(303, 8)
    tracker.record(303, 8, final=True)
    report = tracker.report()
    assert report["maximum_cohort_rss_bytes"] == 32
    assert report["maximum_cohort_components"] == {"101": 12, "202": 20}
    assert report["cadence_observed"] is True
    assert report["telemetry_complete"] is True


def test_launcher_rss_reporter_has_subsecond_margin_and_final_cadence() -> None:
    tracker = CohortRssTracker()

    def record(pid: int, rss: int, final: bool, timestamp: int) -> None:
        tracker.record(
            pid,
            rss,
            final=final,
            source="coordinator",
            timestamp_ns=timestamp,
        )

    reporter = SelfRssReporter(record)
    assert reporter._interval == RSS_SAMPLE_INTERVAL_SECONDS
    assert reporter._interval <= 0.1
    reporter.start()
    immediate_report = tracker.report()
    assert immediate_report["sample_count"] >= 1
    assert immediate_report["identity_summaries"][0]["final"] is False
    time.sleep(0.22)
    reporter.close()

    report = tracker.report()
    assert report["cadence_observed"] is True
    assert report["telemetry_complete"] is True
    summary = report["identity_summaries"][0]
    assert summary["sample_count"] >= 2
    assert summary["maximum_gap_ns"] <= RSS_MAX_SAMPLE_GAP_NS
    assert summary["final"] is True


def test_launcher_rss_reporter_finalizes_when_thread_start_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[bool] = []
    reporter = SelfRssReporter(
        lambda _pid, _rss, final, _timestamp: observed.append(final)
    )

    def fail_start(_thread: threading.Thread) -> None:
        raise RuntimeError("injected thread startup failure")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(RuntimeError, match="injected thread startup failure"):
        reporter.start()

    assert observed == [False, True]
    reporter.close()
    assert observed == [False, True]


def test_launcher_rss_tracker_rejects_over_one_second_gap() -> None:
    tracker = CohortRssTracker()
    tracker.record(101, 10, timestamp_ns=1)
    tracker.record(
        101,
        12,
        final=True,
        timestamp_ns=RSS_MAX_SAMPLE_GAP_NS + 2,
    )

    report = tracker.report()
    assert report["identity_summaries"][0]["maximum_gap_ns"] == (
        RSS_MAX_SAMPLE_GAP_NS + 1
    )
    assert report["cadence_observed"] is False
    assert report["telemetry_complete"] is False


def test_launcher_rss_acceptance_rejects_a_complete_over_cap_report() -> None:
    tracker = CohortRssTracker()
    tracker.record(101, 41, timestamp_ns=1)
    tracker.record(101, 41, final=True, timestamp_ns=2)
    report = tracker.report()

    with pytest.raises(
        PipelineRuntimeError,
        match=(
            "aggregate process RSS cap was exceeded at coordinator exit: "
            "maximum_cohort_rss_bytes=41, effective_rss_cap_bytes=40"
        ),
    ):
        validate_launcher_rss_report(
            report,
            effective_cap_bytes=40,
        )

    validate_launcher_rss_report(
        report,
        effective_cap_bytes=41,
    )
