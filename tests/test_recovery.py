from __future__ import annotations

from contextlib import contextmanager
import errno
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Iterator

import pytest

import budoux_pipeline.checkpoint as checkpoint_module
import budoux_pipeline.events as events_module
import budoux_pipeline.trainer as trainer_module
import budoux_pipeline.workers as workers_module
from budoux_pipeline.checkpoint import (
    NULL_HASH,
    CheckpointIntegrityError,
    CheckpointState,
    checkpoint_name,
    commit_checkpoint,
    recover_checkpoint_for_resume,
    select_recovery_checkpoint,
    validate_weight_file,
)
from budoux_pipeline.config import load_config
from budoux_pipeline.encoding import scan_source
from budoux_pipeline.events import (
    EventLog,
    ZERO_HASH,
    canonical_event_frame,
    make_event_payload,
)
from budoux_pipeline.prepare import prepare_run
from budoux_pipeline.trainer import (
    TrainingError,
    TrainingIntegrityError,
    cleanup_registered_working,
    run_training,
)
from budoux_pipeline.workers import (
    REGISTRY_SCHEMA,
    WorkerPool,
    recover_registered_workers,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIPELINE = PROJECT_ROOT / "pipeline.py"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _event(
    round_number: int,
    *,
    previous: str = ZERO_HASH,
    feature_id: int = 0,
) -> dict[str, object]:
    return make_event_payload(
        previous_frame_sha256=previous,
        round_number=round_number,
        selected_feature_id=feature_id,
        polarity=True,
        score=0.25,
        weighted_error=0.25,
        normalization_factor=1.0,
    )


def _weight(path: Path, values: tuple[float, ...] = (0.25, 0.75)) -> dict[str, Any]:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_bytes(b"".join(struct.pack("<f", value) for value in values))
    return validate_weight_file(path, len(values))


def _commit(
    run_dir: Path,
    source: Path,
    identity: dict[str, Any],
    *,
    generation: int,
    parent_hash: str,
    expected_current_hash: str,
    event_offset: int | None = None,
    event_hash: str | None = None,
) -> CheckpointState:
    if event_offset is None:
        event_offset = 0 if generation == 0 else generation
    if event_hash is None:
        event_hash = (
            ZERO_HASH if generation == 0 else f"{generation:064x}"
        )
    return commit_checkpoint(
        run_dir,
        generation=generation,
        parent_checkpoint_hash=parent_hash,
        expected_current_hash=expected_current_hash,
        last_completed_round=generation,
        next_round=generation + 1,
        configuration_hash="1" * 64,
        implementation_digest="2" * 64,
        preparation_identities={"manifest": "3" * 64},
        runtime_fingerprint={
            "schema_version": 1,
            "fingerprint_hash": "4" * 64,
        },
        reduction_topology={"schema_version": 1},
        event_prefix_offset=event_offset,
        final_frame_hash=event_hash,
        weights=[(source, identity)],
        diagnostics={},
    )


def _checkpoint_chain(
    workspace: Path, generations: int
) -> tuple[Path, list[CheckpointState]]:
    run_dir = workspace / "checkpoint-run"
    run_dir.mkdir(mode=0o700)
    source = run_dir / "scratch" / "weights.f32"
    identity = _weight(source)
    parent = NULL_HASH
    states: list[CheckpointState] = []
    for generation in range(generations):
        state = _commit(
            run_dir,
            source,
            identity,
            generation=generation,
            parent_hash=parent,
            expected_current_hash=parent,
        )
        states.append(state)
        parent = state.manifest_hash
    return run_dir, states


def _working_run(
    workspace: Path,
    name: str,
) -> tuple[Path, Path]:
    run_dir = workspace / name
    scratch = run_dir / "scratch"
    scratch.mkdir(mode=0o700, parents=True)
    os.chmod(scratch, 0o700)
    return run_dir, scratch


@contextmanager
def _test_scratch_authority(
    run_dir: Path,
) -> Iterator[trainer_module.ScratchAuthority]:
    scratch = run_dir / "scratch"
    descriptor = os.open(
        scratch,
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
    )
    info = os.fstat(descriptor)
    authority = trainer_module.ScratchAuthority(
        run_dir=run_dir,
        path=scratch,
        descriptor=descriptor,
        manifest=None,
        device=int(info.st_dev),
        inode=int(info.st_ino),
    )
    try:
        yield authority
    finally:
        os.close(descriptor)


def _working_registry_value(
    run_dir: Path,
    authority: trainer_module.ScratchAuthority,
    transaction_nonce: str,
    directories: list[trainer_module.DirectoryBinding],
) -> dict[str, Any]:
    return {
        "schema_version": trainer_module.WORKING_REGISTRY_SCHEMA,
        "scratch_device": authority.device,
        "scratch_inode": authority.inode,
        "transaction_nonce": transaction_nonce,
        "directories": [
            {
                "device": directory.device,
                "inode": directory.inode,
                "path": directory.path.relative_to(run_dir).as_posix(),
            }
            for directory in directories
        ],
    }


def _publish_matching_working_transition(
    run_dir: Path,
    scratch: Path,
    authority: trainer_module.ScratchAuthority,
    name: str,
) -> trainer_module.DirectoryBinding:
    nonce = trainer_module._begin_working_transaction(authority)
    session = scratch / name
    binding = trainer_module._create_directory(
        session,
        purpose="test matching working session",
        scratch_authority=authority,
    )
    registry_identity = (
        trainer_module._publish_private_working_json_noreplace(
            authority,
            "working-registry.json",
            _working_registry_value(
                run_dir,
                authority,
                nonce,
                [binding],
            ),
        )
    )
    authority.working_registry_identity = registry_identity
    return binding


def test_recovery_truncates_complete_looking_event_suffix_to_checkpoint(
    demo_workspace: Path,
) -> None:
    run_dir = demo_workspace / "event-suffix-run"
    run_dir.mkdir(mode=0o700)
    source = run_dir / "scratch" / "weights.f32"
    identity = _weight(source)
    event_path = run_dir / "events" / "logical.frames"
    log = EventLog(event_path)
    genesis = _commit(
        run_dir,
        source,
        identity,
        generation=0,
        parent_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
    )

    checkpoint_event = log.append(_event(1))
    committed_prefix = event_path.read_bytes()
    checkpoint = _commit(
        run_dir,
        source,
        identity,
        generation=1,
        parent_hash=genesis.manifest_hash,
        expected_current_hash=genesis.manifest_hash,
        event_offset=checkpoint_event.offset,
        event_hash=checkpoint_event.last_hash,
    )
    suffix_event = _event(2, previous=checkpoint_event.last_hash)
    suffix = canonical_event_frame(suffix_event)
    suffix_state = log.append(suffix_event)
    assert suffix_state.offset == len(committed_prefix) + len(suffix)
    assert event_path.read_bytes().endswith(suffix)

    recovered = select_recovery_checkpoint(run_dir)
    assert recovered.manifest_hash == checkpoint.manifest_hash
    retained = EventLog(event_path).truncate(
        int(recovered.manifest["event_prefix_offset"])
    )

    assert retained.offset == checkpoint_event.offset
    assert retained.last_hash == checkpoint_event.last_hash
    assert event_path.read_bytes() == committed_prefix


def test_corrupt_current_and_newer_checkpoint_fall_back_prune_and_repair(
    demo_workspace: Path,
) -> None:
    run_dir, states = _checkpoint_chain(demo_workspace, 2)
    checkpoints = run_dir / "checkpoints"
    corrupt = checkpoints / checkpoint_name(2)
    corrupt.mkdir(mode=0o700)
    (corrupt / "MANIFEST.json").write_bytes(b'{"complete-looking":true}')
    current = checkpoints / "CURRENT"
    current.write_bytes(b"\xffnot-ascii\n")

    recovered = recover_checkpoint_for_resume(run_dir)

    assert recovered is not None
    assert recovered.manifest_hash == states[-1].manifest_hash
    assert current.read_bytes() == (states[-1].directory.name + "\n").encode("ascii")
    assert not corrupt.exists()


def test_recovery_rejects_later_checkpoint_replacement_before_delete(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, states = _checkpoint_chain(demo_workspace, 2)
    checkpoints = run_dir / "checkpoints"
    corrupt = checkpoints / checkpoint_name(2)
    corrupt.mkdir(mode=0o700)
    (corrupt / "MANIFEST.json").write_bytes(b'{"corrupt":true}')
    (checkpoints / "CURRENT").write_text(
        corrupt.name + "\n",
        encoding="ascii",
    )
    displaced = checkpoints / "corrupt-displaced"
    replacement = checkpoints / "replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "counterfeit-evidence").write_bytes(b"preserve")
    real_remove_tree = checkpoint_module.remove_tree_fd
    swapped = False

    def swap_after_open(directory_fd: int) -> None:
        nonlocal swapped
        if not swapped:
            swapped = True
            corrupt.rename(displaced)
            replacement.rename(corrupt)
        real_remove_tree(directory_fd)

    monkeypatch.setattr(
        checkpoint_module,
        "remove_tree_fd",
        swap_after_open,
    )

    with pytest.raises(
        CheckpointIntegrityError,
        match="later-checkpoint recovery target changed during cleanup",
    ):
        recover_checkpoint_for_resume(run_dir)

    assert (corrupt / "counterfeit-evidence").read_bytes() == b"preserve"
    assert displaced.is_dir()
    assert states[-1].directory.is_dir()


def test_recovery_stays_on_pinned_root_during_repair_and_preserves_counterfeit(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, states = _checkpoint_chain(demo_workspace, 2)
    checkpoints = run_dir / "checkpoints"
    corrupt_name = checkpoint_name(2)
    corrupt = checkpoints / corrupt_name
    corrupt.mkdir(mode=0o700)
    (corrupt / "MANIFEST.json").write_bytes(b'{"corrupt":true}')
    (checkpoints / "CURRENT").write_text(
        corrupt_name + "\n",
        encoding="ascii",
    )
    displaced = run_dir / "checkpoints-displaced"
    replacement = run_dir / "checkpoints-replacement"
    replacement.mkdir(mode=0o700)
    sentinel = replacement / "counterfeit-evidence"
    sentinel.write_bytes(b"preserve")
    real_select = checkpoint_module.select_recovery_checkpoint
    swapped = False

    def swap_after_selection(*args: Any, **kwargs: Any) -> CheckpointState:
        nonlocal swapped
        selected = real_select(*args, **kwargs)
        if not swapped:
            swapped = True
            checkpoints.rename(displaced)
            replacement.rename(checkpoints)
        return selected

    monkeypatch.setattr(
        checkpoint_module,
        "select_recovery_checkpoint",
        swap_after_selection,
    )

    with pytest.raises(CheckpointIntegrityError, match="root changed"):
        recover_checkpoint_for_resume(run_dir)

    assert (checkpoints / sentinel.name).read_bytes() == b"preserve"
    assert not (checkpoints / "CURRENT").exists()
    assert not (displaced / corrupt_name).exists()
    assert (displaced / "CURRENT").read_bytes() == (
        states[-1].directory.name + "\n"
    ).encode("ascii")


def test_working_cleanup_rejects_registry_symlink_and_preserves_target(
    demo_workspace: Path,
) -> None:
    run_dir = demo_workspace / "registry-symlink"
    scratch = run_dir / "scratch"
    working = scratch / "working-round"
    working.mkdir(parents=True)
    os.chmod(scratch, 0o700)
    os.chmod(working, 0o700)
    registry = scratch / "working-registry.json"
    external = demo_workspace / "external-registry.json"
    external.write_bytes(
        _canonical_json(
            {
                "directories": ["scratch/working-round"],
                "schema_version": 1,
            }
        )
    )
    registry.symlink_to(external)

    with pytest.raises(
        TrainingError,
        match="working-registry.json has unsafe",
    ):
        cleanup_registered_working(run_dir)

    assert external.is_file()
    assert working.is_dir()


def test_working_cleanup_rejects_target_swap_after_open(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = demo_workspace / "working-target-swap"
    scratch = run_dir / "scratch"
    working = scratch / "working-round"
    working.mkdir(parents=True)
    os.chmod(scratch, 0o700)
    os.chmod(working, 0o700)
    (working / "original").write_bytes(b"original")
    working_info = working.stat()
    trainer_module._set_working_registry(
        run_dir,
        [
            trainer_module.DirectoryBinding(
                working,
                working_info.st_dev,
                working_info.st_ino,
            )
        ],
    )
    replacement = scratch / "working-replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "counterfeit-evidence").write_bytes(b"preserve")
    real_rmdir = trainer_module.os.rmdir
    swapped = False

    def replace_canonical_after_quarantine(
        name: str | bytes,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        nonlocal swapped
        if (
            not swapped
            and isinstance(name, str)
            and name.startswith(".trainer-delete-")
        ):
            swapped = True
            replacement.rename(working)
        real_rmdir(name, *args, **kwargs)

    monkeypatch.setattr(
        trainer_module.os,
        "rmdir",
        replace_canonical_after_quarantine,
    )

    with pytest.raises(
        TrainingError,
        match="replacement appeared",
    ):
        cleanup_registered_working(run_dir)

    assert swapped is True
    assert (working / "counterfeit-evidence").read_bytes() == b"preserve"
    assert (scratch / "working-registry.json").is_file()


def test_working_cleanup_rejects_replacement_since_registration(
    demo_workspace: Path,
) -> None:
    run_dir = demo_workspace / "working-precleanup-swap"
    scratch = run_dir / "scratch"
    working = scratch / "working-round"
    working.mkdir(parents=True)
    os.chmod(scratch, 0o700)
    os.chmod(working, 0o700)
    original_info = working.stat()
    trainer_module._set_working_registry(
        run_dir,
        [
            trainer_module.DirectoryBinding(
                working,
                original_info.st_dev,
                original_info.st_ino,
            )
        ],
    )
    displaced = scratch / "working-displaced"
    working.rename(displaced)
    working.mkdir(mode=0o700)
    (working / "counterfeit-evidence").write_bytes(b"preserve")

    with pytest.raises(TrainingError, match="changed before cleanup"):
        cleanup_registered_working(run_dir)

    assert (working / "counterfeit-evidence").read_bytes() == b"preserve"
    assert displaced.is_dir()
    assert (scratch / "working-registry.json").is_file()


def test_working_cleanup_refuses_marker_only_transition_and_preserves_session(
    demo_workspace: Path,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-marker-only",
    )
    with _test_scratch_authority(run_dir) as authority:
        trainer_module._begin_working_transaction(authority)
        session = scratch / "working-session-marker-only"
        session_binding = trainer_module._create_directory(
            session,
            purpose="test working session",
            scratch_authority=authority,
        )
        (session / "sentinel").write_bytes(b"preserve")

        with pytest.raises(
            TrainingIntegrityError,
            match="no complete registry",
        ):
            cleanup_registered_working(
                run_dir,
                scratch_authority=authority,
            )

        assert session_binding.path.is_dir()
        assert (session / "sentinel").read_bytes() == b"preserve"
        assert (scratch / "working-transaction.json").is_file()
        assert not (scratch / "working-registry.json").exists()


def test_working_cleanup_recovers_matching_marker_and_registry_transition(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-matching-transition",
    )
    with _test_scratch_authority(run_dir) as authority:
        trainer_module._begin_working_transaction(authority)
        session = scratch / "working-session-matching"
        session_binding = trainer_module._create_directory(
            session,
            purpose="test working session",
            scratch_authority=authority,
        )
        (session / "sentinel").write_bytes(b"remove-exactly")

        def crash_before_marker_removal(
            _authority: trainer_module.ScratchAuthority,
        ) -> None:
            raise RuntimeError("injected transaction-boundary crash")

        with monkeypatch.context() as scoped:
            scoped.setattr(
                trainer_module,
                "_finish_working_transaction",
                crash_before_marker_removal,
            )
            with pytest.raises(
                RuntimeError,
                match="transaction-boundary crash",
            ):
                trainer_module._set_working_registry(
                    run_dir,
                    [session_binding],
                    scratch_authority=authority,
                )

        assert session.is_dir()
        assert (scratch / "working-registry.json").is_file()
        assert (scratch / "working-transaction.json").is_file()
        assert (
            cleanup_registered_working(
                run_dir,
                scratch_authority=authority,
            )
            == 1
        )
        assert not session.exists()
        assert not (scratch / "working-registry.json").exists()
        assert not (scratch / "working-transaction.json").exists()


def test_working_cleanup_recovers_after_crash_post_marker_pre_root(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-crash-post-marker",
    )
    with _test_scratch_authority(run_dir) as authority:
        binding = _publish_matching_working_transition(
            run_dir,
            scratch,
            authority,
            "working-session-post-marker",
        )
        real_remove = trainer_module._remove_directory_tree
        injected = False

        def crash_before_registered_root(
            path: Path,
            *,
            purpose: str,
            missing_ok: bool = True,
            expected_identity: tuple[int, int] | None = None,
            scratch_authority: Any = None,
        ) -> bool:
            nonlocal injected
            if (
                not injected
                and purpose == "registered working directory"
            ):
                injected = True
                raise RuntimeError("injected post-marker crash")
            return real_remove(
                path,
                purpose=purpose,
                missing_ok=missing_ok,
                expected_identity=expected_identity,
                scratch_authority=scratch_authority,
            )

        with monkeypatch.context() as scoped:
            scoped.setattr(
                trainer_module,
                "_remove_directory_tree",
                crash_before_registered_root,
            )
            with pytest.raises(
                RuntimeError,
                match="post-marker crash",
            ):
                cleanup_registered_working(
                    run_dir,
                    scratch_authority=authority,
                )

        assert injected is True
        assert not (scratch / "working-transaction.json").exists()
        assert (scratch / "working-registry.json").is_file()
        assert binding.path.is_dir()
        assert (
            cleanup_registered_working(
                run_dir,
                scratch_authority=authority,
            )
            == 1
        )
        assert not binding.path.exists()
        assert not (scratch / "working-registry.json").exists()


def test_working_cleanup_recovers_after_crash_post_root_pre_registry(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-crash-post-root",
    )
    with _test_scratch_authority(run_dir) as authority:
        binding = _publish_matching_working_transition(
            run_dir,
            scratch,
            authority,
            "working-session-post-root",
        )
        real_quarantine = trainer_module._quarantine_opened_entry_at
        injected = False

        def crash_before_registry_delete(
            parent_fd: int,
            name: str,
            opened_fd: int,
            *,
            purpose: str,
        ) -> str:
            nonlocal injected
            if not injected and purpose == "working registry":
                injected = True
                raise RuntimeError("injected post-root crash")
            return real_quarantine(
                parent_fd,
                name,
                opened_fd,
                purpose=purpose,
            )

        with monkeypatch.context() as scoped:
            scoped.setattr(
                trainer_module,
                "_quarantine_opened_entry_at",
                crash_before_registry_delete,
            )
            with pytest.raises(
                TrainingError,
                match="working registry changed",
            ):
                cleanup_registered_working(
                    run_dir,
                    scratch_authority=authority,
                )

        assert injected is True
        assert not (scratch / "working-transaction.json").exists()
        assert not binding.path.exists()
        assert (scratch / "working-registry.json").is_file()
        assert (
            cleanup_registered_working(
                run_dir,
                scratch_authority=authority,
            )
            == 0
        )
        assert not (scratch / "working-registry.json").exists()


def test_working_cleanup_refuses_mismatched_marker_and_registry(
    demo_workspace: Path,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-mismatched-transition",
    )
    with _test_scratch_authority(run_dir) as authority:
        trainer_module._begin_working_transaction(authority)
        session = scratch / "working-session-mismatched"
        session_binding = trainer_module._create_directory(
            session,
            purpose="test working session",
            scratch_authority=authority,
        )
        marker_nonce = authority.working_transaction_nonce
        assert marker_nonce is not None
        mismatched_nonce = (
            "b" * 32 if marker_nonce != "b" * 32 else "c" * 32
        )
        trainer_module._publish_private_working_json_noreplace(
            authority,
            "working-registry.json",
            _working_registry_value(
                run_dir,
                authority,
                mismatched_nonce,
                [session_binding],
            ),
        )

        with pytest.raises(
            TrainingIntegrityError,
            match="do not match",
        ):
            cleanup_registered_working(
                run_dir,
                scratch_authority=authority,
            )

        assert session.is_dir()
        assert (scratch / "working-registry.json").is_file()
        assert (scratch / "working-transaction.json").is_file()


def test_working_registry_publication_is_no_replace_and_preserves_sentinel(
    demo_workspace: Path,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-registry-no-replace",
    )
    with _test_scratch_authority(run_dir) as authority:
        trainer_module._begin_working_transaction(authority)
        session = scratch / "working-session-no-replace"
        session_binding = trainer_module._create_directory(
            session,
            purpose="test working session",
            scratch_authority=authority,
        )
        registry = scratch / "working-registry.json"
        sentinel = b'{"counterfeit":"preserve"}'
        registry.write_bytes(sentinel)
        os.chmod(registry, 0o600)

        with pytest.raises(FileExistsError):
            trainer_module._set_working_registry(
                run_dir,
                [session_binding],
                scratch_authority=authority,
            )

        assert registry.read_bytes() == sentinel
        assert session.is_dir()
        assert (scratch / "working-transaction.json").is_file()


def test_live_working_cleanup_refuses_strict_registry_replacement(
    demo_workspace: Path,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-live-registry-replacement",
    )
    with _test_scratch_authority(run_dir) as authority:
        owned_session = scratch / "working-session-owned"
        owned_binding = trainer_module._create_directory(
            owned_session,
            purpose="test owned working session",
            scratch_authority=authority,
        )
        trainer_module._begin_working_transaction(authority)
        trainer_module._set_working_registry(
            run_dir,
            [owned_binding],
            scratch_authority=authority,
        )
        original_registry = scratch / "working-registry.json"
        displaced_registry = scratch / "working-registry-original"
        original_registry.rename(displaced_registry)

        counterfeit_session = scratch / "working-session-counterfeit"
        counterfeit_binding = trainer_module._create_directory(
            counterfeit_session,
            purpose="test counterfeit working session",
            scratch_authority=authority,
        )
        counterfeit_registry = _working_registry_value(
            run_dir,
            authority,
            "d" * 32,
            [counterfeit_binding],
        )
        original_registry.write_bytes(_canonical_json(counterfeit_registry))
        os.chmod(original_registry, 0o600)

        with pytest.raises(
            TrainingIntegrityError,
            match="identity changed",
        ):
            cleanup_registered_working(
                run_dir,
                scratch_authority=authority,
            )

        assert owned_session.is_dir()
        assert counterfeit_session.is_dir()
        assert displaced_registry.is_file()
        assert original_registry.read_bytes() == _canonical_json(
            counterfeit_registry
        )


def test_live_working_cleanup_refuses_missing_pinned_registry(
    demo_workspace: Path,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-live-registry-missing",
    )
    with _test_scratch_authority(run_dir) as authority:
        session = scratch / "working-session-pinned"
        session_binding = trainer_module._create_directory(
            session,
            purpose="test pinned working session",
            scratch_authority=authority,
        )
        trainer_module._begin_working_transaction(authority)
        trainer_module._set_working_registry(
            run_dir,
            [session_binding],
            scratch_authority=authority,
        )
        registry = scratch / "working-registry.json"
        displaced_registry = scratch / "working-registry-displaced"
        registry.rename(displaced_registry)

        with pytest.raises(
            TrainingIntegrityError,
            match="disappeared after its identity was pinned",
        ):
            cleanup_registered_working(
                run_dir,
                scratch_authority=authority,
            )

        assert session.is_dir()
        assert displaced_registry.is_file()
        assert not registry.exists()


@pytest.mark.parametrize(
    "variant",
    ("symlink", "mode", "hardlink", "oversized"),
)
def test_working_cleanup_refuses_unsafe_registry_metadata(
    demo_workspace: Path,
    variant: str,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        f"working-unsafe-registry-{variant}",
    )
    session = scratch / "working-session-preserve"
    session.mkdir(mode=0o700)
    registry = scratch / "working-registry.json"
    safe_bytes = b'{"strict":"authority"}'
    if variant == "symlink":
        external = demo_workspace / f"external-{variant}.json"
        external.write_bytes(safe_bytes)
        os.chmod(external, 0o600)
        registry.symlink_to(external)
    elif variant == "hardlink":
        external = scratch / "registry-hardlink-source"
        external.write_bytes(safe_bytes)
        os.chmod(external, 0o600)
        os.link(external, registry)
    elif variant == "oversized":
        registry.write_bytes(b"x" * (64 * 1024 + 1))
        os.chmod(registry, 0o600)
    else:
        registry.write_bytes(safe_bytes)
        os.chmod(registry, 0o640)

    with pytest.raises(
        TrainingIntegrityError,
        match="unsafe type, ownership, permissions, or size",
    ):
        cleanup_registered_working(run_dir)

    assert session.is_dir()
    assert registry.exists()


def test_working_cleanup_refuses_overlong_registry_path(
    demo_workspace: Path,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-overlong-registry-path",
    )
    scratch_info = os.stat(scratch, follow_symlinks=False)
    registry = scratch / "working-registry.json"
    value = {
        "schema_version": trainer_module.WORKING_REGISTRY_SCHEMA,
        "scratch_device": int(scratch_info.st_dev),
        "scratch_inode": int(scratch_info.st_ino),
        "transaction_nonce": "e" * 32,
        "directories": [
            {
                "device": int(scratch_info.st_dev),
                "inode": 1,
                "path": "scratch/" + "x" * 4090,
            }
        ],
    }
    registry_bytes = _canonical_json(value)
    assert len(registry_bytes) < 64 * 1024
    registry.write_bytes(registry_bytes)
    os.chmod(registry, 0o600)

    with pytest.raises(
        TrainingIntegrityError,
        match="invalid bounded entry",
    ):
        cleanup_registered_working(run_dir)

    assert registry.read_bytes() == registry_bytes


def test_working_registry_entry_count_is_bounded(
    demo_workspace: Path,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "working-registry-entry-bound",
    )
    scratch_info = os.stat(scratch, follow_symlinks=False)
    value = {
        "schema_version": trainer_module.WORKING_REGISTRY_SCHEMA,
        "scratch_device": int(scratch_info.st_dev),
        "scratch_inode": int(scratch_info.st_ino),
        "transaction_nonce": "f" * 32,
        "directories": [
            {
                "device": int(scratch_info.st_dev),
                "inode": index + 1,
                "path": f"scratch/session-{index}",
            }
            for index in range(
                trainer_module._MAX_WORKING_DIRECTORIES + 1
            )
        ],
    }

    with pytest.raises(
        TrainingIntegrityError,
        match="fields or scratch identity are invalid",
    ):
        trainer_module._validated_working_registry(
            value,
            run_dir,
            scratch_identity=(
                int(scratch_info.st_dev),
                int(scratch_info.st_ino),
            ),
        )


@pytest.mark.parametrize(
    "name",
    (
        "feature-scores.sqlite",
        "feature-scores.sqlite-journal",
        "feature-scores.sqlite-wal",
        "feature-scores.sqlite-shm",
    ),
)
def test_unregistered_legacy_score_artifact_is_preserved_and_refused(
    demo_workspace: Path,
    name: str,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        f"legacy-score-{name.replace('.', '-')}",
    )
    artifact = scratch / name
    artifact_bytes = b"legacy-score-state"
    artifact.write_bytes(artifact_bytes)
    with _test_scratch_authority(run_dir) as authority:
        with pytest.raises(
            TrainingIntegrityError,
            match="manual cleanup is required",
        ):
            trainer_module._require_no_unregistered_score_artifacts(
                authority
            )

    assert artifact.read_bytes() == artifact_bytes
    assert not list(scratch.glob("working-session-*"))
    assert not (scratch / "working-registry.json").exists()
    assert not (scratch / "working-transaction.json").exists()


def test_exact_file_cleanup_preserves_canonical_replacement(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "exact-file-cleanup-replacement",
    )
    target = scratch / "owned-file"
    target.write_bytes(b"owned")
    replacement = scratch / "replacement-file"
    sentinel = b"counterfeit-preserve"
    replacement.write_bytes(sentinel)
    real_unlink = trainer_module.os.unlink
    replaced = False

    def replace_after_quarantine(
        name: str | bytes,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        nonlocal replaced
        if (
            not replaced
            and isinstance(name, str)
            and name.startswith(".trainer-delete-")
        ):
            replaced = True
            replacement.rename(target)
        real_unlink(name, *args, **kwargs)

    monkeypatch.setattr(
        trainer_module.os,
        "unlink",
        replace_after_quarantine,
    )

    with pytest.raises(TrainingError, match="replacement appeared"):
        trainer_module._unlink_regular_file(
            target,
            purpose="test owned file",
        )

    assert replaced is True
    assert target.read_bytes() == sentinel


def test_working_registry_exact_cleanup_preserves_canonical_replacement(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _working_run(
        demo_workspace,
        "exact-registry-cleanup-replacement",
    )
    session = scratch / "working-session-registry-delete"
    session.mkdir(mode=0o700)
    session_info = os.stat(session, follow_symlinks=False)
    trainer_module._set_working_registry(
        run_dir,
        [
            trainer_module.DirectoryBinding(
                session,
                int(session_info.st_dev),
                int(session_info.st_ino),
            )
        ],
    )
    registry = scratch / "working-registry.json"
    replacement = scratch / "replacement-registry"
    sentinel = b'{"counterfeit":"preserve"}'
    replacement.write_bytes(sentinel)
    os.chmod(replacement, 0o600)
    real_unlink = trainer_module.os.unlink
    replaced = False

    def replace_registry_after_quarantine(
        name: str | bytes,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        nonlocal replaced
        if (
            not replaced
            and isinstance(name, str)
            and name.startswith(".trainer-delete-")
        ):
            replaced = True
            replacement.rename(registry)
        real_unlink(name, *args, **kwargs)

    monkeypatch.setattr(
        trainer_module.os,
        "unlink",
        replace_registry_after_quarantine,
    )

    with pytest.raises(TrainingError, match="replacement appeared"):
        cleanup_registered_working(run_dir)

    assert replaced is True
    assert registry.read_bytes() == sentinel
    assert not session.exists()


def test_checkpoint_fork_is_rejected_in_favor_of_valid_parent(
    demo_workspace: Path,
) -> None:
    run_dir, states = _checkpoint_chain(demo_workspace, 2)
    source = run_dir / "scratch" / "weights.f32"
    identity = validate_weight_file(source, 2)
    fork = _commit(
        run_dir,
        source,
        identity,
        generation=2,
        parent_hash=states[-1].manifest_hash,
        expected_current_hash=states[-1].manifest_hash,
    )
    manifest_path = fork.directory / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["parent_checkpoint_hash"] = "9" * 64
    manifest.pop("checkpoint_content_hash")
    manifest["checkpoint_content_hash"] = hashlib.sha256(
        _canonical_json(manifest)
    ).hexdigest()
    manifest_path.write_bytes(_canonical_json(manifest))
    assert (run_dir / "checkpoints" / "CURRENT").read_text(
        encoding="ascii"
    ).strip() == fork.directory.name

    recovered = recover_checkpoint_for_resume(run_dir)

    assert recovered is not None
    assert recovered.manifest_hash == states[-1].manifest_hash
    assert not fork.directory.exists()
    assert (run_dir / "checkpoints" / "CURRENT").read_text(
        encoding="ascii"
    ) == states[-1].directory.name + "\n"


def test_corrupt_required_anchor_rejects_every_descendant(
    demo_workspace: Path,
) -> None:
    run_dir, _ = _checkpoint_chain(demo_workspace, 3)
    anchors = sorted((run_dir / "checkpoints" / "anchors").iterdir())
    assert len(anchors) == 1
    anchors[0].write_bytes(b"{}")

    with pytest.raises(
        CheckpointIntegrityError, match="no fully valid checkpoint found"
    ):
        recover_checkpoint_for_resume(run_dir)


def test_resume_recovery_finishes_retention_and_is_filesystem_idempotent(
    demo_workspace: Path,
) -> None:
    run_dir, states = _checkpoint_chain(demo_workspace, 4)
    interrupted = states[2]
    checkpoint_module._publish_anchor(
        run_dir / "checkpoints" / "anchors",
        interrupted,
    )
    interrupted_shard = (
        interrupted.directory / "weights" / "shard-00000000.f32"
    )
    interrupted_shard.unlink()
    assert (interrupted.directory / "weights").is_dir()

    recovered = recover_checkpoint_for_resume(run_dir)

    assert recovered is not None
    assert recovered.generation == 3
    assert not (interrupted.directory / "weights").exists()
    assert (interrupted.directory / "MANIFEST.json").is_file()

    def filesystem_snapshot() -> list[tuple[str, int, int, int, int, bytes]]:
        snapshot: list[tuple[str, int, int, int, int, bytes]] = []
        for path in sorted(
            run_dir.rglob("*"),
            key=lambda item: str(item.relative_to(run_dir)),
        ):
            info = os.lstat(path)
            payload = path.read_bytes() if path.is_file() else b""
            snapshot.append(
                (
                    str(path.relative_to(run_dir)),
                    info.st_mode,
                    info.st_ino,
                    info.st_mtime_ns,
                    info.st_size,
                    payload,
                )
            )
        return snapshot

    after_repair = filesystem_snapshot()
    repeated = recover_checkpoint_for_resume(run_dir)

    assert repeated is not None
    assert repeated.manifest_hash == recovered.manifest_hash
    assert filesystem_snapshot() == after_repair


def test_resume_rejects_expected_numerical_identity_before_mutation(
    demo_workspace: Path,
) -> None:
    run_dir, _ = _checkpoint_chain(demo_workspace, 3)

    def snapshot() -> list[tuple[str, int, int, bytes]]:
        result: list[tuple[str, int, int, bytes]] = []
        for path in sorted(
            run_dir.rglob("*"),
            key=lambda item: str(item.relative_to(run_dir)),
        ):
            info = os.lstat(path)
            result.append(
                (
                    str(path.relative_to(run_dir)),
                    info.st_ino,
                    info.st_mtime_ns,
                    path.read_bytes() if path.is_file() else b"",
                )
            )
        return result

    before = snapshot()
    with pytest.raises(
        CheckpointIntegrityError,
        match="changed expected reduction topology",
    ):
        recover_checkpoint_for_resume(
            run_dir,
            expected_reduction_topology={
                "schema_version": 1,
                "changed": True,
            },
        )

    assert snapshot() == before


def test_event_append_retries_short_writes_without_changing_frame(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_path = demo_workspace / "short-write-run" / "events" / "logical.frames"
    expected = canonical_event_frame(_event(1))
    real_write = os.write
    write_sizes: list[int] = []

    def short_write(descriptor: int, data: bytes | memoryview) -> int:
        limited = bytes(data[: min(7, len(data))])
        written = real_write(descriptor, limited)
        write_sizes.append(written)
        return written

    with monkeypatch.context() as patch:
        patch.setattr(events_module.os, "write", short_write)
        state = EventLog(event_path).append(_event(1))

    assert len(write_sizes) > 1
    assert state.offset == len(expected)
    assert event_path.read_bytes() == expected
    assert EventLog(event_path).verify() == state


def test_enospc_during_event_append_is_recoverable_without_filling_disk(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_path = demo_workspace / "enospc-event-run" / "events" / "logical.frames"
    log = EventLog(event_path)
    checkpoint_state = log.append(_event(1))
    committed = event_path.read_bytes()
    real_write = os.write
    calls = 0

    def boundary_enospc(descriptor: int, data: bytes | memoryview) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(descriptor, bytes(data[:11]))
        raise OSError(errno.ENOSPC, "deterministic test boundary")

    with monkeypatch.context() as patch:
        patch.setattr(events_module.os, "write", boundary_enospc)
        with pytest.raises(OSError) as raised:
            log.append(_event(2, previous=checkpoint_state.last_hash))

    assert raised.value.errno == errno.ENOSPC
    assert event_path.stat().st_size == len(committed) + 11
    recovered = EventLog(event_path).truncate(checkpoint_state.offset)
    assert recovered == checkpoint_state
    assert event_path.read_bytes() == committed


def test_enospc_during_checkpoint_manifest_leaves_current_at_parent(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, states = _checkpoint_chain(demo_workspace, 1)
    source = run_dir / "scratch" / "weights.f32"
    identity = validate_weight_file(source, 2)

    def boundary_enospc(
        descriptor: int, data: bytes | bytearray | memoryview
    ) -> int:
        del descriptor, data
        raise OSError(errno.ENOSPC, "deterministic test boundary")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_module.os, "write", boundary_enospc)
        with pytest.raises(OSError) as raised:
            _commit(
                run_dir,
                source,
                identity,
                generation=1,
                parent_hash=states[0].manifest_hash,
                expected_current_hash=states[0].manifest_hash,
            )

    assert raised.value.errno == errno.ENOSPC
    assert not (run_dir / "checkpoints" / checkpoint_name(1)).exists()
    assert not any(
        child.name.startswith(".checkpoint-stage-")
        for child in (run_dir / "checkpoints").iterdir()
    )
    assert (run_dir / "checkpoints" / "CURRENT").read_text(
        encoding="ascii"
    ) == states[0].directory.name + "\n"
    assert select_recovery_checkpoint(run_dir).manifest_hash == states[0].manifest_hash


def test_checkpoint_publication_retries_deterministic_short_writes(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, states = _checkpoint_chain(demo_workspace, 1)
    source = run_dir / "scratch" / "weights.f32"
    identity = validate_weight_file(source, 2)
    real_write = os.write
    calls = 0

    def short_write(
        descriptor: int, data: bytes | bytearray | memoryview
    ) -> int:
        nonlocal calls
        calls += 1
        return real_write(descriptor, bytes(data[: min(5, len(data))]))

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_module.os, "write", short_write)
        published = _commit(
            run_dir,
            source,
            identity,
            generation=1,
            parent_hash=states[0].manifest_hash,
            expected_current_hash=states[0].manifest_hash,
        )

    assert calls > 2
    assert select_recovery_checkpoint(run_dir).manifest_hash == published.manifest_hash


def _wait_for_path(path: Path, *, exists: bool, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while path.exists() != exists and time.monotonic() < deadline:
        time.sleep(0.02)
    return path.exists() == exists


def test_worker_recovery_rejects_wrong_secret_without_stopping_survivor(
    demo_workspace: Path,
) -> None:
    # Keep the owned test endpoint below Darwin's sockaddr_un byte limit.
    scratch = demo_workspace / "w"
    scratch.mkdir(mode=0o700)
    scratch_info = os.stat(scratch, follow_symlinks=False)
    expected_scratch_identity = (
        int(scratch_info.st_dev),
        int(scratch_info.st_ino),
    )
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    pool = WorkerPool(
        workers=1,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        queue_message_bytes=2048,
        active_data_buffer_bytes=8192,
        telemetry_queue=telemetry,
        generation_nonce="a" * 32,
        expected_scratch_identity=expected_scratch_identity,
    ).start()
    authenticated_result: dict[str, Any] | None = None
    try:
        record = pool.records[0]
        assert _wait_for_path(record.socket_path, exists=True)
        original = pool.registry_path.read_bytes()
        registry = json.loads(original)
        registry["workers"][0]["secret_hex"] = "00" * 32
        pool.registry_path.write_bytes(_canonical_json(registry))
        os.chmod(pool.registry_path, 0o600)

        with pytest.raises(RuntimeError, match="authentication failed"):
            recover_registered_workers(
                pool.registry_path,
                expected_scratch_identity=expected_scratch_identity,
            )

        assert record.process.is_alive()
        assert record.socket_path.exists()
        assert pool.registry_path.exists()

        pool.registry_path.write_bytes(original)
        os.chmod(pool.registry_path, 0o600)
        authenticated_result = recover_registered_workers(
            pool.registry_path,
            expected_scratch_identity=expected_scratch_identity,
        )
        record.process.join(timeout=8.0)
        assert not record.process.is_alive()
    finally:
        if authenticated_result is not None:
            # Recovery consumed the registry and exit proof.  The still-local
            # pool now owns transport descriptors only; normal close
            # intentionally refuses a missing started registry.
            pool._started = False
        pool.close()
        telemetry.close()
        telemetry.join_thread()

    assert authenticated_result == {
        "schema_version": 1,
        "registered": 1,
        "stopped": 1,
    }


def test_worker_recovery_preserves_refused_endpoint_without_exit_proof(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep the owned test endpoint below Darwin's sockaddr_un byte limit.
    scratch = demo_workspace / "s"
    scratch.mkdir(mode=0o700)
    scratch_info = os.stat(scratch, follow_symlinks=False)
    expected_scratch_identity = (
        int(scratch_info.st_dev),
        int(scratch_info.st_ino),
    )
    endpoint = scratch / "w0.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(endpoint))
    os.chmod(endpoint, 0o600)
    stale.close()
    endpoint_info = os.stat(endpoint, follow_symlinks=False)
    registry = scratch / "worker-registry.json"
    registry.write_bytes(
        _canonical_json(
            {
                "schema_version": REGISTRY_SCHEMA,
                "state": "recoverable",
                "generation_nonce": "b" * 32,
                "coordinator_pid": 999_999_999,
                "scratch_device": expected_scratch_identity[0],
                "scratch_inode": expected_scratch_identity[1],
                "workers": [
                    {
                        "worker_id": 0,
                        "pid": 999_999_998,
                        "socket_path": str(endpoint),
                        "socket_device": int(endpoint_info.st_dev),
                        "socket_inode": int(endpoint_info.st_ino),
                        "secret_hex": "11" * 32,
                        "exit_token_sha256": hashlib.sha256(
                            bytes.fromhex("22" * 32)
                        ).hexdigest(),
                    }
                ],
            }
        )
    )
    os.chmod(registry, 0o600)
    registry_info = os.stat(registry, follow_symlinks=False)

    try:
        monkeypatch.setattr(
            workers_module,
            "RECOVERY_TIMEOUT_SECONDS",
            0.0,
        )
        with pytest.raises(RuntimeError, match="no authenticated exit proof"):
            recover_registered_workers(
                registry,
                expected_scratch_identity=expected_scratch_identity,
            )

        assert endpoint.exists()
        assert registry.exists()
    finally:
        scratch_fd = workers_module._open_scratch_directory(
            scratch,
            expected_identity=expected_scratch_identity,
        )
        try:
            workers_module._unlink_expected_socket_at(
                scratch_fd,
                endpoint.name,
                endpoint_info,
                missing_ok=True,
            )
        finally:
            os.close(scratch_fd)
        workers_module._remove_private_registry(
            registry,
            scratch_identity=expected_scratch_identity,
            registry_identity=(
                int(registry_info.st_dev),
                int(registry_info.st_ino),
            ),
            missing_ok=True,
        )


def _training_document(workspace: Path) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source": {
            "path": "source.txt",
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {"run_dir": "resume-run", "model_scale": 1000},
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 0,
            "encoded_chunk_bytes": 4096,
            "max_record_bytes": 1024,
        },
        "training": {"rounds": 1, "checkpoint_every_rounds": 1},
        "resources": {
            "workers": 1,
            "shard_target_bytes": 4096,
            "feature_block_size": 64,
            "active_data_buffer_bytes": 32768,
            "queue_capacity_items": 2,
            "queue_message_bytes": 4096,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 4 * 1024**3,
            "retained_artifact_cap_bytes": 16 * 1024**2,
            "minimum_free_disk_bytes": 1,
        },
    }


def _prepared_training_authority_run(
    workspace: Path,
    name: str,
) -> tuple[Any, Path, dict[str, Any], dict[str, Any], str]:
    source = workspace / f"{name}-source.txt"
    source.write_text(
        "今日は▁良い天気。\n明日も▁良い天気。\n",
        encoding="utf-8",
        newline="",
    )
    document = _training_document(workspace)
    document["source"]["path"] = source.name
    document["output"]["run_dir"] = name
    config_path = workspace / f"{name}-config.json"
    config_path.write_bytes(_canonical_json(document))
    config = load_config(
        config_path,
        host_rss_cap_bytes=4 * 1024**3,
        logical_cpu_count=1,
    )
    run_dir = config.run_dir
    run_dir.mkdir(mode=0o700)
    for directory_name in (
        "events",
        "checkpoints",
        "reports",
        "scratch",
    ):
        (run_dir / directory_name).mkdir(mode=0o700)
    scratch_info = os.stat(
        run_dir / "scratch",
        follow_symlinks=False,
    )
    (run_dir / "RUN.json").write_bytes(
        _canonical_json(
            {
                "schema_version": 1,
                "kind": "training_run",
                "run_layout_identities": {
                    "schema_version": 1,
                    "scratch": {
                        "device": int(scratch_info.st_dev),
                        "inode": int(scratch_info.st_ino),
                    },
                },
            }
        )
    )
    runtime_fingerprint = {
        "schema_version": 1,
        "fingerprint_hash": "4" * 64,
    }
    implementation_digest = "2" * 64
    preparation = prepare_run(
        config,
        run_dir,
        scan_source(source),
        runtime_fingerprint,
        implementation_digest,
    )
    return (
        config,
        run_dir,
        preparation,
        runtime_fingerprint,
        implementation_digest,
    )


def test_training_transaction_boundary_failure_preserves_marker_and_session(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = _prepared_training_authority_run(
        demo_workspace,
        "training-transaction-boundary",
    )
    run_dir = arguments[1]
    scratch = run_dir / "scratch"

    def crash_before_registry_publication(
        _run_dir: Path,
        _directories: Any,
        *,
        scratch_authority: Any = None,
    ) -> None:
        assert scratch_authority is not None
        raise RuntimeError("injected pre-registry crash")

    monkeypatch.setattr(
        trainer_module,
        "_set_working_registry",
        crash_before_registry_publication,
    )

    with pytest.raises(RuntimeError, match="pre-registry crash"):
        run_training(*arguments, resume=False)

    sessions = list(scratch.glob("working-session-*"))
    assert len(sessions) == 1
    assert sessions[0].is_dir()
    assert (scratch / "working-transaction.json").is_file()
    assert not (scratch / "working-registry.json").exists()
    with pytest.raises(
        TrainingIntegrityError,
        match="no complete registry",
    ):
        cleanup_registered_working(run_dir)
    assert sessions[0].is_dir()
    assert (scratch / "working-transaction.json").is_file()


def test_training_refuses_legacy_score_before_creating_working_authority(
    demo_workspace: Path,
) -> None:
    arguments = _prepared_training_authority_run(
        demo_workspace,
        "training-legacy-score-refusal",
    )
    scratch = arguments[1] / "scratch"
    artifact = scratch / "feature-scores.sqlite"
    artifact_bytes = b"legacy-score-state"
    artifact.write_bytes(artifact_bytes)

    with pytest.raises(
        TrainingIntegrityError,
        match="manual cleanup is required",
    ):
        run_training(*arguments, resume=False)

    assert artifact.read_bytes() == artifact_bytes
    assert not list(scratch.glob("working-session-*"))
    assert not (scratch / "working-registry.json").exists()
    assert not (scratch / "working-transaction.json").exists()


def test_training_precleanup_scratch_swap_preserves_counterfeit(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = _prepared_training_authority_run(
        demo_workspace,
        "training-precleanup-scratch-swap",
    )
    run_dir = arguments[1]
    scratch = run_dir / "scratch"
    owned_working = scratch / "working-round-owned"
    owned_working.mkdir(mode=0o700)
    owned_info = os.stat(owned_working, follow_symlinks=False)
    trainer_module._set_working_registry(
        run_dir,
        [
            trainer_module.DirectoryBinding(
                owned_working,
                int(owned_info.st_dev),
                int(owned_info.st_ino),
            )
        ],
    )

    displaced = run_dir / "scratch-displaced"
    replacement = run_dir / "scratch-counterfeit"
    replacement.mkdir(mode=0o700)
    counterfeit_working = replacement / "working-round-owned"
    counterfeit_working.mkdir(mode=0o700)
    sentinel = counterfeit_working / "counterfeit-evidence"
    sentinel.write_bytes(b"preserve")
    counterfeit_info = os.stat(
        counterfeit_working,
        follow_symlinks=False,
    )
    counterfeit_registry = replacement / "working-registry.json"
    counterfeit_registry_bytes = _canonical_json(
        {
            "schema_version": trainer_module.WORKING_REGISTRY_SCHEMA,
            "directories": [
                {
                    "device": int(counterfeit_info.st_dev),
                    "inode": int(counterfeit_info.st_ino),
                    "path": "scratch/working-round-owned",
                }
            ],
        }
    )
    counterfeit_registry.write_bytes(counterfeit_registry_bytes)
    real_cleanup = trainer_module.cleanup_registered_working

    def swap_before_cleanup(
        candidate_run_dir: Path,
        *,
        scratch_authority: Any = None,
    ) -> int:
        scratch.rename(displaced)
        replacement.rename(scratch)
        return real_cleanup(
            candidate_run_dir,
            scratch_authority=scratch_authority,
        )

    monkeypatch.setattr(
        trainer_module,
        "cleanup_registered_working",
        swap_before_cleanup,
    )

    with pytest.raises(TrainingIntegrityError, match="RUN-bound scratch"):
        run_training(*arguments, resume=False)

    assert (
        scratch / "working-round-owned" / sentinel.name
    ).read_bytes() == b"preserve"
    assert (scratch / counterfeit_registry.name).read_bytes() == (
        counterfeit_registry_bytes
    )
    assert (displaced / "working-round-owned").is_dir()
    assert (displaced / "working-registry.json").is_file()


def test_training_midflight_scratch_swap_preserves_counterfeit(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arguments = _prepared_training_authority_run(
        demo_workspace,
        "training-midflight-scratch-swap",
    )
    run_dir = arguments[1]
    scratch = run_dir / "scratch"
    displaced = run_dir / "scratch-displaced"
    replacement = run_dir / "scratch-counterfeit"
    replacement.mkdir(mode=0o700)
    sentinel = replacement / "counterfeit-evidence"
    sentinel.write_bytes(b"preserve")
    counterfeit_registry = replacement / "working-registry.json"
    counterfeit_registry_bytes = b'{"counterfeit":true}'
    counterfeit_registry.write_bytes(counterfeit_registry_bytes)
    real_create_directory = trainer_module._create_directory
    swapped = False

    def swap_after_initial_directory(
        path: Path,
        *,
        purpose: str,
        scratch_authority: Any = None,
    ) -> Any:
        nonlocal swapped
        binding = real_create_directory(
            path,
            purpose=purpose,
            scratch_authority=scratch_authority,
        )
        if purpose == "initial weight directory" and not swapped:
            swapped = True
            scratch.rename(displaced)
            replacement.rename(scratch)
        return binding

    monkeypatch.setattr(
        trainer_module,
        "_create_directory",
        swap_after_initial_directory,
    )

    with pytest.raises(TrainingIntegrityError, match="RUN-bound scratch"):
        run_training(*arguments, resume=False)

    assert swapped is True
    assert (scratch / sentinel.name).read_bytes() == b"preserve"
    assert (scratch / counterfeit_registry.name).read_bytes() == (
        counterfeit_registry_bytes
    )
    sessions = list(displaced.glob("working-session-*"))
    assert len(sessions) == 1
    assert (sessions[0] / "initial-weights").is_dir()


def test_resume_before_genesis_discards_uncommitted_events_and_trains(
    demo_workspace: Path,
) -> None:
    source = demo_workspace / "source.txt"
    source.write_text(
        "今日は▁良い天気。\n明日も▁良い天気。\n",
        encoding="utf-8",
        newline="",
    )
    config_path = demo_workspace / "resume-config.json"
    config_path.write_bytes(_canonical_json(_training_document(demo_workspace)))
    config = load_config(
        config_path,
        host_rss_cap_bytes=4 * 1024**3,
        logical_cpu_count=1,
    )
    run_dir = config.run_dir
    run_dir.mkdir(mode=0o700)
    for name in ("events", "checkpoints", "reports", "scratch"):
        (run_dir / name).mkdir(mode=0o700)
    scratch_info = os.stat(
        run_dir / "scratch",
        follow_symlinks=False,
    )
    expected_scratch_identity = (
        int(scratch_info.st_dev),
        int(scratch_info.st_ino),
    )
    runtime_fingerprint = {"schema_version": 1, "fingerprint_hash": "4" * 64}
    implementation_digest = "2" * 64
    preparation = prepare_run(
        config,
        run_dir,
        scan_source(source),
        runtime_fingerprint,
        implementation_digest,
    )
    uncommitted = EventLog(run_dir / "events" / "logical.frames")
    stale_state = uncommitted.append(_event(1))
    stale_bytes = (run_dir / "events" / "logical.frames").read_bytes()
    assert stale_state.count == 1
    assert not (run_dir / "checkpoints" / "CURRENT").exists()

    checkpoint_checks: list[int] = []

    def checkpoint_preflight(staged_checkpoint_bytes: int) -> dict[str, Any]:
        checkpoint_checks.append(staged_checkpoint_bytes)
        return {
            "accepted": True,
            "demo_session": True,
            "filesystem": {"free_bytes": 10_000_000},
            "estimate": {"predicted_peak_owned_bytes": 1_000_000},
        }

    result = run_training(
        config,
        run_dir,
        preparation,
        runtime_fingerprint,
        implementation_digest,
        resume=True,
        checkpoint_preflight=checkpoint_preflight,
        expected_scratch_identity=expected_scratch_identity,
    )

    recovered_bytes = (run_dir / "events" / "logical.frames").read_bytes()
    assert result.completed_rounds == 1
    assert result.event_state.count == 1
    assert result.checkpoint.generation == 1
    assert result.checkpoint.last_completed_round == 1
    assert len(checkpoint_checks) == 2
    assert all(value >= 64 * 1024 for value in checkpoint_checks)
    assert result.report["checkpoint_resource_preflight"] == {
        "schema_version": 1,
        "enabled": True,
        "demo_session": True,
        "check_count": 2,
        "minimum_observed_free_bytes": 10_000_000,
        "maximum_predicted_peak_owned_bytes": 1_000_000,
    }
    assert recovered_bytes != stale_bytes
    assert EventLog(run_dir / "events" / "logical.frames").verify() == (
        result.event_state
    )
    scratch = run_dir / "scratch"
    assert not (scratch / "working-registry.json").exists()
    assert not (scratch / "working-transaction.json").exists()
    assert not list(scratch.glob("working-session-*"))
    assert not (scratch / "feature-scores.table").exists()


def test_public_cli_and_config_have_no_crash_injection_surface(
    demo_workspace: Path,
) -> None:
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    help_result = subprocess.run(
        [sys.executable, str(PIPELINE), "--help"],
        cwd=demo_workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    lowered_help = help_result.stdout.lower()
    for forbidden in ("crash", "fault", "inject", "fail-after", "kill-worker"):
        assert forbidden not in lowered_help

    rejected_flag = subprocess.run(
        [
            sys.executable,
            str(PIPELINE),
            "train",
            "--config",
            str(demo_workspace / "unused.json"),
            "--crash-inject",
            "event-append",
        ],
        cwd=demo_workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rejected_flag.returncode == 2
    assert "unrecognized arguments" in rejected_flag.stderr

    forbidden_config = _training_document(demo_workspace)
    forbidden_config["crash_injection"] = {"boundary": "event-append"}
    config_path = demo_workspace / "forbidden-config.json"
    config_path.write_bytes(_canonical_json(forbidden_config))
    rejected_config = subprocess.run(
        [sys.executable, str(PIPELINE), "train", "--config", str(config_path)],
        cwd=demo_workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rejected_config.returncode == 2
    assert "unknown fields" in rejected_config.stderr
    assert not (demo_workspace / "resume-run").exists()
