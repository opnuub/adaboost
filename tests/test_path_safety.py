from __future__ import annotations

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import pipeline as launcher
from budoux_pipeline import encoding
from budoux_pipeline import fsutil
from budoux_pipeline import runfiles
from budoux_pipeline.errors import ArtifactIntegrityError, ConfigurationError
from budoux_pipeline.runtime import (
    RSS_MAX_SAMPLE_GAP_NS,
    CohortRssTracker,
    SelfRssReporter,
    normalized_rusage_maxrss,
    validate_launcher_rss_report,
)
from budoux_pipeline.runfiles import publish_training_run


def _swap_ancestor(ancestor: Path, outside: Path) -> Path:
    displaced = ancestor.with_name(f"{ancestor.name}-displaced")
    ancestor.rename(displaced)
    ancestor.symlink_to(outside, target_is_directory=True)
    return displaced


def _restore_ancestor(ancestor: Path, displaced: Path) -> None:
    ancestor.unlink()
    displaced.rename(ancestor)


def test_atomic_write_refuses_ancestor_swap_after_containment_validation(
    demo_workspace: Path,
) -> None:
    ancestor = demo_workspace / "write-parent"
    ancestor.mkdir(mode=0o700)
    outside = demo_workspace / "write-outside"
    outside.mkdir(mode=0o700)
    target = ancestor / "report.json"
    fsutil.validate_contained_path(
        target,
        demo_workspace,
        final_may_be_missing=True,
        final_must_be_directory=False,
    )

    displaced = _swap_ancestor(ancestor, outside)
    try:
        with pytest.raises(ConfigurationError, match="symlink"):
            fsutil.atomic_write_bytes(target, b"must-not-escape")
        assert not (outside / target.name).exists()
    finally:
        _restore_ancestor(ancestor, displaced)


def test_directory_publication_refuses_swapped_parent_without_external_rename(
    demo_workspace: Path,
) -> None:
    ancestor = demo_workspace / "publication-parent"
    ancestor.mkdir(mode=0o700)
    stage = ancestor / ".stage"
    stage.mkdir(mode=0o700)
    (stage / "payload").write_bytes(b"trusted")
    target = ancestor / "published"
    fsutil.validate_contained_path(
        target,
        demo_workspace,
        final_may_be_missing=True,
    )

    outside = demo_workspace / "publication-outside"
    outside.mkdir(mode=0o700)
    outside_stage = outside / stage.name
    outside_stage.mkdir(mode=0o700)
    (outside_stage / "evidence").write_bytes(b"preserve")
    displaced = _swap_ancestor(ancestor, outside)
    try:
        with pytest.raises(ConfigurationError, match="symlink"):
            fsutil.atomic_publish_directory(stage, target)
        assert not (outside / target.name).exists()
        assert (outside_stage / "evidence").read_bytes() == b"preserve"
    finally:
        _restore_ancestor(ancestor, displaced)
    assert (stage / "payload").read_bytes() == b"trusted"


def test_owned_cleanup_refuses_swapped_ancestor_and_preserves_counterfeit(
    demo_workspace: Path,
) -> None:
    ancestor = demo_workspace / "cleanup-parent"
    ancestor.mkdir(mode=0o700)
    target = ancestor / "run"
    owned, ownership = fsutil.create_owned_directory(
        target,
        purpose="invoke",
        command="train",
    )
    fsutil.validate_owned_directory(
        owned,
        purpose="invoke",
        command="train",
        target=target,
        nonce=ownership.nonce,
    )

    outside = demo_workspace / "cleanup-outside"
    outside.mkdir(mode=0o700)
    counterfeit = outside / owned.name
    counterfeit.mkdir(mode=0o700)
    marker = counterfeit / "OWNERSHIP.json"
    marker.write_bytes((owned / "OWNERSHIP.json").read_bytes())
    marker.chmod(0o600)
    (counterfeit / "evidence").write_bytes(b"preserve")
    displaced = _swap_ancestor(ancestor, outside)
    try:
        with pytest.raises(ConfigurationError, match="symlink"):
            fsutil.remove_owned_directory(
                owned,
                purpose="invoke",
                command="train",
                target=target,
                nonce=ownership.nonce,
            )
        assert (counterfeit / "evidence").read_bytes() == b"preserve"
    finally:
        _restore_ancestor(ancestor, displaced)
    assert owned.is_dir()


def test_owned_cleanup_pins_validated_directory_inode(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = demo_workspace / "run"
    owned, ownership = fsutil.create_owned_directory(
        target,
        purpose="invoke",
        command="train",
    )
    replacement = demo_workspace / "replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "evidence").write_bytes(b"preserve")
    displaced = demo_workspace / "validated-owned-displaced"
    real_read_marker = fsutil._read_marker
    swapped = False

    def swap_after_marker(directory_fd: int) -> Any:
        nonlocal swapped
        marker = real_read_marker(directory_fd)
        if not swapped:
            swapped = True
            owned.rename(displaced)
            replacement.rename(owned)
        return marker

    monkeypatch.setattr(fsutil, "_read_marker", swap_after_marker)
    with pytest.raises(ArtifactIntegrityError, match="changed while it was open"):
        fsutil.remove_owned_directory(
            owned,
            purpose="invoke",
            command="train",
            target=target,
            nonce=ownership.nonce,
        )

    assert (owned / "evidence").read_bytes() == b"preserve"
    assert (displaced / "OWNERSHIP.json").is_file()


def test_directory_publication_pins_fsynced_stage_inode(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = demo_workspace / ".stage"
    stage.mkdir(mode=0o700)
    (stage / "payload").write_bytes(b"trusted")
    replacement = demo_workspace / ".replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "evidence").write_bytes(b"preserve")
    displaced = demo_workspace / ".stage-displaced"
    target = demo_workspace / "published"
    real_fsync_tree = fsutil._fsync_tree_fd
    swapped = False

    def swap_after_tree_sync(directory_fd: int) -> None:
        nonlocal swapped
        real_fsync_tree(directory_fd)
        if not swapped:
            swapped = True
            stage.rename(displaced)
            replacement.rename(stage)

    monkeypatch.setattr(fsutil, "_fsync_tree_fd", swap_after_tree_sync)
    with pytest.raises(ArtifactIntegrityError, match="changed while it was open"):
        fsutil.atomic_publish_directory(stage, target)

    assert not target.exists()
    assert (stage / "evidence").read_bytes() == b"preserve"
    assert (displaced / "payload").read_bytes() == b"trusted"


def test_exclusive_rename_refuses_replaced_expected_source_inode(
    demo_workspace: Path,
) -> None:
    source = demo_workspace / "source"
    source.mkdir(mode=0o700)
    (source / "payload").write_bytes(b"trusted")
    source_fd = fsutil.open_anchored_directory(source)
    displaced = demo_workspace / "source-displaced"
    replacement = demo_workspace / "replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "evidence").write_bytes(b"preserve")
    target = demo_workspace / "target"
    source.rename(displaced)
    replacement.rename(source)
    try:
        with pytest.raises(
            ArtifactIntegrityError,
            match="publication source changed while it was open",
        ):
            fsutil.rename_noreplace(
                source,
                target,
                expected_source_fd=source_fd,
            )
    finally:
        os.close(source_fd)

    assert not target.exists()
    assert (source / "evidence").read_bytes() == b"preserve"
    assert (displaced / "payload").read_bytes() == b"trusted"


def test_launcher_refuses_ancestor_swap_between_validation_and_invocation(
    demo_workspace: Path,
) -> None:
    ancestor = demo_workspace / "launcher-parent"
    ancestor.mkdir(mode=0o700)
    target = ancestor / "run"
    launcher._validate_target(target, final_may_be_missing=True)

    outside = demo_workspace / "launcher-outside"
    outside.mkdir(mode=0o700)
    displaced = _swap_ancestor(ancestor, outside)
    try:
        with pytest.raises(launcher._BootstrapFailure, match="symlink"):
            launcher._create_invocation(target, command="train")
        assert list(outside.iterdir()) == []
    finally:
        _restore_ancestor(ancestor, displaced)


def test_launcher_crash_cleanup_keeps_lock_bound_to_anchored_parent(
    demo_workspace: Path,
) -> None:
    ancestor = demo_workspace / "crash-parent"
    ancestor.mkdir(mode=0o700)
    target = ancestor / "run"
    lock_fd, _ = launcher._acquire_lock(
        target,
        shared=False,
        command="resume",
    )
    outside = demo_workspace / "crash-outside"
    outside.mkdir(mode=0o700)
    (outside / "evidence").write_bytes(b"preserve")
    displaced = _swap_ancestor(ancestor, outside)
    try:
        with pytest.raises(launcher._BootstrapFailure, match="symlink|unsafe"):
            launcher._cleanup_crash_leftovers(
                target,
                lock_fd=lock_fd,
                lock_shared=False,
            )
        assert (outside / "evidence").read_bytes() == b"preserve"
    finally:
        _restore_ancestor(ancestor, displaced)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def test_launcher_invocation_cleanup_pins_validated_inode(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = demo_workspace / "run"
    invocation, _, nonce = launcher._create_invocation(target, command="verify")
    replacement = demo_workspace / "launcher-replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "evidence").write_bytes(b"preserve")
    displaced = demo_workspace / "launcher-invocation-displaced"
    real_read_marker = launcher._read_canonical_ownership
    swapped = False

    def swap_after_marker(directory_fd: int) -> dict[str, Any]:
        nonlocal swapped
        marker = real_read_marker(directory_fd)
        if not swapped:
            swapped = True
            invocation.rename(displaced)
            replacement.rename(invocation)
        return marker

    monkeypatch.setattr(launcher, "_read_canonical_ownership", swap_after_marker)
    with pytest.raises(launcher._BootstrapFailure, match="changed while it was open"):
        launcher._cleanup_invocation_local(
            invocation,
            target,
            "verify",
            nonce,
        )

    assert (invocation / "evidence").read_bytes() == b"preserve"
    assert (displaced / "OWNERSHIP.json").is_file()


def test_later_source_pass_rejects_replaced_inode_before_reading(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = demo_workspace / "source.txt"
    source.write_bytes("A▁B\n".encode("utf-8"))
    identity = encoding.scan_source(source)
    replacement = demo_workspace / "replacement-source.txt"
    replacement.write_bytes(source.read_bytes())
    os.utime(
        replacement,
        ns=(identity.mtime_ns, identity.mtime_ns),
    )
    os.replace(replacement, source)
    assert source.stat().st_ino != identity.inode

    reads = 0
    real_read = encoding.os.read

    def observe_read(descriptor: int, count: int) -> bytes:
        nonlocal reads
        reads += 1
        return real_read(descriptor, count)

    monkeypatch.setattr(encoding.os, "read", observe_read)
    with pytest.raises(
        encoding.SourceValidationError,
        match="before reading",
    ):
        encoding.scan_source(source, expected_identity=identity)
    assert reads == 0


def test_source_pass_refuses_swapped_ancestor_before_external_read(
    demo_workspace: Path,
) -> None:
    ancestor = demo_workspace / "source-parent"
    ancestor.mkdir(mode=0o700)
    source = ancestor / "source.txt"
    source.write_bytes("A▁B\n".encode("utf-8"))
    identity = encoding.scan_source(source)
    outside = demo_workspace / "source-outside"
    outside.mkdir(mode=0o700)
    (outside / source.name).write_bytes(source.read_bytes())
    displaced = _swap_ancestor(ancestor, outside)
    try:
        with pytest.raises(encoding.SourceValidationError, match="cannot open"):
            encoding.scan_source(source, expected_identity=identity)
    finally:
        _restore_ancestor(ancestor, displaced)


def _minimal_publication_config(target: Path) -> SimpleNamespace:
    return SimpleNamespace(
        run_dir=target,
        config_hash="a" * 64,
        as_dict=lambda: {
            "schema_version": 1,
            "output": {"run_dir": str(target)},
        },
    )


def _publish_with_builder(target: Path, builder) -> None:
    publish_training_run(
        _minimal_publication_config(target),
        source_identity={"sha256": "b" * 64},
        implementation_inventory={"source_tree_digest": "c" * 64},
        runtime_fingerprint={"schema_version": 1},
        package_inventory_before_hash="d" * 64,
        resource_preflight={"accepted": True},
        prepare_stage=builder,
    )


def test_stage_builder_stays_on_pinned_inode_after_final_entry_swap(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "published-run"
    outside = demo_workspace / "stage-outside"
    outside.mkdir(mode=0o700)
    displaced = demo_workspace / "stage-displaced"

    def swap_then_build(stage: Path, supplied_target: Path) -> dict[str, int]:
        assert stage == Path(".")
        assert supplied_target == target
        candidates = [
            child
            for child in demo_workspace.iterdir()
            if child.name.startswith(f".stage-{target.name}-")
        ]
        assert len(candidates) == 1
        stage_entry = candidates[0]
        stage_entry.rename(displaced)
        stage_entry.symlink_to(outside, target_is_directory=True)
        (stage / "builder-proof").write_bytes(b"pinned")
        return {"rows": 1}

    with pytest.raises(ArtifactIntegrityError, match="publication stage"):
        _publish_with_builder(target, swap_then_build)

    assert not (outside / "builder-proof").exists()
    assert (displaced / "builder-proof").read_bytes() == b"pinned"
    assert not target.exists()


def test_publication_marker_move_uses_pinned_published_inode(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = demo_workspace / "published-run"
    displaced = demo_workspace / "published-run-displaced"
    real_move = runfiles._move_publication_marker

    def swap_target_before_marker_move(
        target_fd: int,
        reports_fd: int,
    ) -> None:
        target.rename(displaced)
        target.mkdir(mode=0o700)
        (target / "evidence").write_bytes(b"preserve")
        real_move(target_fd, reports_fd)

    monkeypatch.setattr(
        runfiles,
        "_move_publication_marker",
        swap_target_before_marker_move,
    )
    with pytest.raises(
        ArtifactIntegrityError,
        match="changed beneath|no longer reachable",
    ):
        _publish_with_builder(
            target,
            lambda stage, supplied_target: {"rows": 1},
        )

    assert (target / "evidence").read_bytes() == b"preserve"
    assert (
        displaced
        / "reports"
        / "publication-ownership.json"
    ).is_file()


def test_publication_refuses_replaced_reports_directory(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "published-run"
    outside = demo_workspace / "reports-outside"
    outside.mkdir(mode=0o700)
    (outside / "evidence").write_bytes(b"preserve")

    def replace_reports(
        stage: Path,
        supplied_target: Path,
    ) -> dict[str, int]:
        assert stage == Path(".")
        assert supplied_target == target
        Path("reports").rename("reports-displaced")
        Path("reports").symlink_to(outside, target_is_directory=True)
        return {"rows": 1}

    with pytest.raises(
        ArtifactIntegrityError,
        match="publication reports directory changed",
    ):
        _publish_with_builder(target, replace_reports)

    assert not target.exists()
    assert (outside / "evidence").read_bytes() == b"preserve"
    assert not (outside / "publication-ownership.json").exists()


def test_cache_creation_uses_pinned_scratch_after_invocation_swap(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    invocation, scratch, nonce = launcher._create_invocation(
        target,
        command="train",
    )
    invocation_fd, scratch_fd = launcher._open_invocation_pins(
        invocation,
        target,
        "train",
        nonce,
    )
    outside = demo_workspace / "invocation-outside"
    outside.mkdir(mode=0o700)
    outside_scratch = outside / "scratch"
    outside_scratch.mkdir(mode=0o700)
    (outside_scratch / "evidence").write_bytes(b"preserve")
    displaced = demo_workspace / "invocation-displaced"
    invocation.rename(displaced)
    invocation.symlink_to(outside, target_is_directory=True)

    tracked = (
        set(launcher._CACHE_ENV_KEYS)
        | set(launcher._THREAD_ENV_KEYS)
        | {
            "JAX_ENABLE_X64",
            "JAX_PLATFORM_NAME",
            "JAX_PLATFORMS",
            "PYTEST_ADDOPTS",
            "PYTHONDONTWRITEBYTECODE",
            "XLA_FLAGS",
        }
    )
    before = {key: os.environ.get(key) for key in tracked}
    try:
        launcher._prime_environment(scratch, scratch_fd)
        assert not Path(os.environ["TMPDIR"]).is_absolute()
        previous_cwd_fd = os.open(
            ".",
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fchdir(scratch_fd)
            (Path(os.environ["TMPDIR"]) / "cwd-proof").write_bytes(
                b"pinned"
            )
        finally:
            os.fchdir(previous_cwd_fd)
            os.close(previous_cwd_fd)
        with pytest.raises(
            launcher._BootstrapFailure,
            match="changed while it was open",
        ):
            launcher._verify_invocation_pins(
                invocation,
                target,
                invocation_fd,
                scratch_fd,
            )
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        os.close(scratch_fd)
        os.close(invocation_fd)

    assert list(outside_scratch.iterdir()) == [
        outside_scratch / "evidence"
    ]
    assert (displaced / "scratch" / "ccache").is_dir()
    assert (
        displaced / "scratch" / "tmp" / "cwd-proof"
    ).read_bytes() == b"pinned"


def test_bootstrapped_runtime_pins_cwd_and_cleans_precontext_failure(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = demo_workspace / "run"
    lock_fd, lock_path = launcher._acquire_lock(
        target,
        shared=False,
        command="train",
    )
    invocation, scratch, nonce = launcher._create_invocation(
        target,
        command="train",
    )
    invocation_fd, scratch_fd = launcher._open_invocation_pins(
        invocation,
        target,
        "train",
        nonce,
    )
    record = launcher._BootstrapRecord(
        command="train",
        config_path=None,
        target=target,
        lock_fd=lock_fd,
        lock_path=lock_path,
        shared_lock=False,
        invocation=invocation,
        scratch=scratch,
        invocation_fd=invocation_fd,
        scratch_fd=scratch_fd,
        nonce=nonce,
        environment_before={},
    )
    original_cwd = Path.cwd()

    def fail_inside_pinned_scratch(
        supplied: launcher._BootstrapRecord,
    ) -> int:
        assert supplied is record
        current_fd = os.open(
            ".",
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            current = os.fstat(current_fd)
            expected = os.fstat(scratch_fd)
            assert (current.st_dev, current.st_ino) == (
                expected.st_dev,
                expected.st_ino,
            )
        finally:
            os.close(current_fd)
        raise launcher._BootstrapFailure(
            "injected pre-context failure",
            exit_code=5,
        )

    monkeypatch.setattr(
        launcher,
        "_run_bootstrapped_in_pinned_scratch",
        fail_inside_pinned_scratch,
    )
    with pytest.raises(
        launcher._BootstrapFailure,
        match="injected pre-context failure",
    ):
        launcher._run_bootstrapped(record)

    assert Path.cwd() == original_cwd
    assert not invocation.exists()
    assert record.lock_fd == -1
    assert record.invocation_fd == -1
    assert record.scratch_fd == -1


def test_standard_library_bootstrap_rss_sampler_covers_handoff() -> None:
    tracker = CohortRssTracker()
    sampler = launcher._BootstrapRssSampler()
    try:
        sampler.start()
        time.sleep(0.22)
        samples = launcher._handoff_bootstrap_rss(
            sampler,
            tracker,
            normalized_rusage_maxrss,
        )
    finally:
        sampler.close()

    assert len(samples) >= 2
    assert {sample[0] for sample in samples} == {os.getpid()}
    assert all(sample[1] >= 0 for sample in samples)
    assert all(sample[2] > 0 for sample in samples)
    assert all(sample[3] is False for sample in samples)
    assert tracker.maximum_cohort_rss_bytes == max(
        normalized_rusage_maxrss(sample[1])
        for sample in samples
    )
    timestamps = [sample[2] for sample in samples]
    assert timestamps == sorted(timestamps)
    assert max(
        right - left
        for left, right in zip(timestamps, timestamps[1:])
    ) <= RSS_MAX_SAMPLE_GAP_NS

    def continue_runtime_reporting(
        pid: int,
        rss: int,
        final: bool,
        timestamp: int,
    ) -> None:
        tracker.record(
            pid,
            rss,
            final=final,
            source="coordinator",
            timestamp_ns=timestamp,
        )

    reporter = SelfRssReporter(continue_runtime_reporting)
    reporter.start()
    time.sleep(0.12)
    reporter.close()
    report = tracker.report()
    validate_launcher_rss_report(
        report,
        effective_cap_bytes=1 << 62,
    )
    assert report["telemetry_complete"] is True
    assert len(report["identity_summaries"]) == 1
    summary = report["identity_summaries"][0]
    assert summary["pid"] == os.getpid()
    assert summary["source"] == "coordinator"
    assert summary["sample_count"] >= len(samples) + 2
    assert summary["maximum_gap_ns"] <= RSS_MAX_SAMPLE_GAP_NS
    assert summary["final"] is True
    assert not any(
        thread.name == "bootstrap-rss-reporter" and thread.is_alive()
        for thread in threading.enumerate()
    )


def test_bootstrap_rss_sampler_capacity_is_bounded_and_reserves_final() -> None:
    sampler = launcher._BootstrapRssSampler(max_samples=3)
    sampler._sample(final=False)
    sampler._sample(final=False)
    with pytest.raises(
        launcher._BootstrapFailure,
        match="exhausted its bounded sample capacity",
    ):
        sampler._sample(final=False)
    sampler._sample(final=True)
    assert [sample[3] for sample in sampler._samples] == [
        False,
        False,
        True,
    ]
    with pytest.raises(
        launcher._BootstrapFailure,
        match="exhausted its bounded sample capacity",
    ):
        sampler._sample(final=True)


def test_bootstrap_rss_start_failure_stays_standard_library_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler = launcher._BootstrapRssSampler()

    def fail_start(_thread: threading.Thread) -> None:
        raise RuntimeError("injected bootstrap thread startup failure")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(
        launcher._BootstrapFailure,
        match="cannot start the bootstrap RSS sampler",
    ) as captured:
        sampler.start()
    assert captured.value.exit_code == 5
    assert [sample[3] for sample in sampler._samples] == [False, True]
    sampler.close()

    script = """
import sys
import threading
import pipeline

def fail_start(_thread):
    raise RuntimeError("injected bootstrap thread startup failure")

threading.Thread.start = fail_start
status = pipeline.main(["train", "--config", "must-not-be-read.json"])
assert status == 5, status
loaded = [
    name for name in sys.modules
    if name == "budoux_pipeline" or name.startswith("budoux_pipeline.")
]
assert loaded == [], loaded
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(launcher.__file__).parent,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert "cannot start the bootstrap RSS sampler" in completed.stderr
