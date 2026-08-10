from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import pytest

import pipeline as launcher
from budoux_pipeline.fsutil import canonical_json_bytes, create_owned_directory


def _owned(
    target: Path,
    *,
    purpose: str,
    command: str,
) -> Path:
    path, _ = create_owned_directory(
        target,
        purpose=purpose,
        command=command,
    )
    return path


def _cleanup(
    target: Path,
    *,
    shared: bool = False,
    preserve_names: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    lock_fd, _ = launcher._acquire_lock(
        target,
        shared=shared,
        command="verify" if shared else "resume",
    )
    try:
        return launcher._cleanup_crash_leftovers(
            target,
            lock_fd=lock_fd,
            lock_shared=shared,
            preserve_names=preserve_names,
        )
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def test_crash_cleanup_removes_only_exact_authenticated_target_entries(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    invocation = _owned(target, purpose="invoke", command="resume")
    stage = _owned(target, purpose="stage", command="train")
    (invocation / "scratch" / "cache.bin").write_bytes(b"cache")
    (stage / "prepared").mkdir()
    (stage / "prepared" / "chunk.bin").write_bytes(b"staged")

    other_target = demo_workspace / "run-child"
    other = _owned(other_target, purpose="invoke", command="train")
    lookalike = demo_workspace / f".invoke-{target.name}-not-a-nonce"
    lookalike.mkdir(mode=0o700)

    removed = _cleanup(target)

    assert set(removed) == {invocation.name, stage.name}
    assert not invocation.exists()
    assert not stage.exists()
    assert other.is_dir()
    assert lookalike.is_dir()


def test_crash_cleanup_preserves_current_invocation(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    prior = _owned(target, purpose="invoke", command="train")
    current = _owned(target, purpose="invoke", command="resume")

    removed = _cleanup(
        target,
        preserve_names=frozenset({current.name}),
    )

    assert removed == (prior.name,)
    assert not prior.exists()
    assert current.is_dir()


def test_crash_cleanup_validates_every_marker_before_deleting_any(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    valid = _owned(target, purpose="invoke", command="resume")
    invalid = _owned(target, purpose="stage", command="train")
    marker_path = invalid / "OWNERSHIP.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["resolved_target"] = str(demo_workspace / "different-run")
    marker_path.write_bytes(canonical_json_bytes(marker))

    with pytest.raises(
        launcher._BootstrapFailure,
        match="ownership marker does not match",
    ):
        _cleanup(target)

    assert valid.is_dir()
    assert invalid.is_dir()


def test_crash_cleanup_refuses_symlinked_candidate_without_touching_destination(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    nonce = "a" * 32
    outside = demo_workspace / "outside"
    outside.mkdir()
    evidence = outside / "evidence"
    evidence.write_bytes(b"preserve")
    candidate = demo_workspace / f".invoke-{target.name}-{nonce}"
    candidate.symlink_to(outside, target_is_directory=True)

    with pytest.raises(
        launcher._BootstrapFailure,
        match="unsafe type, owner, or mode",
    ):
        _cleanup(target)

    assert candidate.is_symlink()
    assert evidence.read_bytes() == b"preserve"


def test_crash_cleanup_refuses_symlink_inside_owned_tree(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    candidate = _owned(target, purpose="invoke", command="train")
    outside = demo_workspace / "outside"
    outside.mkdir()
    (outside / "evidence").write_bytes(b"preserve")
    (candidate / "scratch" / "link").symlink_to(
        outside,
        target_is_directory=True,
    )

    with pytest.raises(
        launcher._BootstrapFailure,
        match="contains a symlink",
    ):
        _cleanup(target)

    assert candidate.is_dir()
    assert (outside / "evidence").read_bytes() == b"preserve"


def test_crash_cleanup_defers_until_worker_registry_is_absent(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    target.mkdir(mode=0o700)
    scratch = target / "scratch"
    scratch.mkdir(mode=0o700)
    registry = scratch / "worker-registry.json"
    registry.write_bytes(b"registered-state")
    os.chmod(registry, 0o600)
    candidate = _owned(target, purpose="invoke", command="resume")

    assert (
        _cleanup(target)
        == ()
    )
    assert candidate.is_dir()

    registry.unlink()
    assert _cleanup(target) == (candidate.name,)
    assert not candidate.exists()


def test_crash_cleanup_requires_writer_lock_claim(
    demo_workspace: Path,
) -> None:
    target = demo_workspace / "run"
    candidate = _owned(target, purpose="invoke", command="verify")

    with pytest.raises(launcher._BootstrapFailure, match="exclusive sibling writer lock"):
        _cleanup(target, shared=True)

    assert candidate.is_dir()
