from __future__ import annotations

import hashlib
import hmac
import json
import multiprocessing
import os
import socket
import stat
from pathlib import Path
from typing import Any

import pytest

import budoux_pipeline.workers as workers_module
from budoux_pipeline.errors import ArtifactIntegrityError, ConfigurationError
from budoux_pipeline.workers import WorkerPool, recover_registered_workers


_PATH_REFUSALS = (ArtifactIntegrityError, ConfigurationError, RuntimeError)


def _identity(path: Path) -> tuple[int, int]:
    info = os.stat(path, follow_symlinks=False)
    return int(info.st_dev), int(info.st_ino)


def _swap_ancestor(ancestor: Path, replacement: Path) -> Path:
    displaced = ancestor.with_name(f"{ancestor.name}-displaced")
    ancestor.rename(displaced)
    ancestor.symlink_to(replacement, target_is_directory=True)
    return displaced


def _restore_ancestor(ancestor: Path, displaced: Path) -> None:
    ancestor.unlink()
    displaced.rename(ancestor)


def _bind_socket_at(
    endpoint: socket.socket,
    directory_fd: int,
    name: str,
) -> None:
    saved = os.open(".", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fchdir(directory_fd)
        endpoint.bind(name)
    finally:
        os.fchdir(saved)
        os.close(saved)


def _unlink_current_test_socket_at(directory_fd: int, name: str) -> None:
    expected = workers_module._inspect_socket_at(directory_fd, name)
    assert expected is not None
    assert workers_module._unlink_expected_socket_at(
        directory_fd,
        name,
        expected,
        missing_ok=False,
    )


def _registry_value(scratch: Path, *, workers: list[dict[str, Any]]) -> dict[str, Any]:
    scratch_device, scratch_inode = _identity(scratch)
    normalized_workers = [
        {
            "exit_token_sha256": workers_module._exit_token_commitment(
                "22" * 32
            ),
            **worker,
        }
        for worker in workers
    ]
    return {
        "schema_version": workers_module.REGISTRY_SCHEMA,
        "state": "recoverable",
        "generation_nonce": "a" * 32,
        "coordinator_pid": os.getpid(),
        "scratch_device": scratch_device,
        "scratch_inode": scratch_inode,
        "workers": normalized_workers,
    }


def _write_run_scratch_identity(
    run_dir: Path,
    scratch_identity: tuple[int, int],
) -> None:
    (run_dir / "RUN.json").write_bytes(
        workers_module._compact_json(
            {
                "schema_version": 1,
                "kind": "training_run",
                "run_layout_identities": {
                    "schema_version": 1,
                    "scratch": {
                        "device": scratch_identity[0],
                        "inode": scratch_identity[1],
                    },
                },
            }
        )
    )


def test_scratch_open_rejects_swapped_ancestor(
    demo_workspace: Path,
) -> None:
    ancestor = demo_workspace / "scratch-owner"
    scratch = ancestor / "scratch"
    scratch.mkdir(mode=0o700, parents=True)
    expected = _identity(scratch)
    replacement = demo_workspace / "counterfeit-owner"
    counterfeit = replacement / "scratch"
    counterfeit.mkdir(mode=0o700, parents=True)
    sentinel = counterfeit / "sentinel"
    sentinel.write_bytes(b"outside")

    displaced = _swap_ancestor(ancestor, replacement)
    try:
        with pytest.raises(_PATH_REFUSALS):
            workers_module._open_scratch_directory(
                scratch,
                expected_identity=expected,
            )
        assert sentinel.read_bytes() == b"outside"
    finally:
        _restore_ancestor(ancestor, displaced)


def test_spill_cleanup_refuses_counterfeit_entry_and_preserves_target(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "spill-cleanup"
    scratch.mkdir(mode=0o700)
    outside = demo_workspace / "outside-spill"
    outside.write_bytes(b"preserve")
    nonce = "b" * 32
    counterfeit = scratch / f"queue-{nonce}-task-{'c' * 32}.msg"
    counterfeit.symlink_to(outside)

    with pytest.raises(RuntimeError, match="without recorded"):
        workers_module._cleanup_generation_spills(scratch, nonce)

    assert counterfeit.is_symlink()
    assert outside.read_bytes() == b"preserve"


def test_generation_cleanup_preserves_plausible_but_unrecorded_spill(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "unrecorded-spill"
    scratch.mkdir(mode=0o700)
    nonce = "4" * 32
    counterfeit = scratch / f"queue-{nonce}-result-{'5' * 32}.msg"
    counterfeit.write_bytes(b'{"plausible":"but-unrecorded"}\n')
    os.chmod(counterfeit, 0o600)

    with pytest.raises(RuntimeError, match="without recorded"):
        workers_module._cleanup_generation_spills(scratch, nonce)

    assert counterfeit.read_bytes() == b'{"plausible":"but-unrecorded"}\n'


def test_spill_descriptor_cleanup_refuses_replaced_regular_file(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "spill-replacement"
    scratch.mkdir(mode=0o700)
    context = multiprocessing.get_context("spawn")
    budget = workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        active_data_buffer_bytes=8192,
    )
    logical = b'{"payload":"owned"}\n'
    descriptor = workers_module._write_spill(
        logical_frame=logical,
        direction="task",
        run_scratch=scratch,
        generation_nonce="e" * 32,
        budget=budget,
        cancelled=lambda: False,
        wait_for_capacity=True,
    )
    spill = scratch / str(descriptor["name"])
    spill.unlink()
    spill.write_bytes(logical)
    os.chmod(spill, 0o600)
    try:
        with pytest.raises(RuntimeError, match="unsafe identity"):
            workers_module._remove_owned_spill(
                descriptor,
                run_scratch=scratch,
                scratch_identity=None,
            )
        assert spill.read_bytes() == logical
    finally:
        budget.release_spill(len(logical))


def test_exact_file_deletion_preserves_swap_after_quarantine_verification(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "exact-file-delete"
    scratch.mkdir(mode=0o700)
    target = scratch / "owned.msg"
    target.write_bytes(b"owned")
    os.chmod(target, 0o600)
    directory_fd = workers_module._open_scratch_directory(scratch)
    opened_fd = os.open(
        target.name,
        os.O_RDONLY,
        dir_fd=directory_fd,
    )
    original_stat = workers_module.os.stat
    swapped = False

    def swap_original_after_quarantine_check(
        path: os.PathLike[str] | str | int,
        *args: Any,
        **kwargs: Any,
    ) -> os.stat_result:
        nonlocal swapped
        observed = original_stat(path, *args, **kwargs)
        if (
            not swapped
            and isinstance(path, str)
            and path.startswith(".worker-delete-")
            and kwargs.get("dir_fd") == directory_fd
        ):
            counterfeit_fd = os.open(
                target.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=directory_fd,
            )
            try:
                os.write(counterfeit_fd, b"counterfeit")
            finally:
                os.close(counterfeit_fd)
            swapped = True
        return observed

    monkeypatch.setattr(
        workers_module.os,
        "stat",
        swap_original_after_quarantine_check,
    )
    try:
        with pytest.raises(RuntimeError, match="replacement appeared"):
            workers_module._unlink_opened_object_at(
                directory_fd,
                target.name,
                opened_fd,
                description="owned test file",
            )
        assert swapped is True
        assert target.read_bytes() == b"counterfeit"
        assert os.fstat(opened_fd).st_nlink == 0
    finally:
        os.close(opened_fd)
        os.close(directory_fd)


def test_spill_write_releases_budget_and_fds_when_cleanup_refuses_replacement(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "spill-write-finally"
    scratch.mkdir(mode=0o700)
    context = multiprocessing.get_context("spawn")
    budget = workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        active_data_buffer_bytes=8192,
    )
    logical = b'{"payload":"write-finally"}\n'
    original_verify = workers_module.verify_named_object
    captured_fds: list[int] = []
    replacement: Path | None = None

    def replace_before_verify(
        directory_fd: int,
        name: str,
        opened_fd: int,
        *,
        description: str,
    ) -> os.stat_result:
        nonlocal replacement
        if description == "queue spill" and replacement is None:
            captured_fds.extend((directory_fd, opened_fd))
            os.unlink(name, dir_fd=directory_fd)
            counterfeit_fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=directory_fd,
            )
            try:
                os.write(counterfeit_fd, b"X" * len(logical))
            finally:
                os.close(counterfeit_fd)
            replacement = scratch / name
        return original_verify(
            directory_fd,
            name,
            opened_fd,
            description=description,
        )

    monkeypatch.setattr(
        workers_module,
        "verify_named_object",
        replace_before_verify,
    )

    with pytest.raises(
        ArtifactIntegrityError,
        match="changed while it was open",
    ) as captured:
        workers_module._write_spill(
            logical_frame=logical,
            direction="task",
            run_scratch=scratch,
            generation_nonce="f" * 32,
            budget=budget,
            cancelled=lambda: False,
            wait_for_capacity=True,
        )

    assert any(
        "queue spill rollback also failed" in note
        for note in getattr(captured.value, "__notes__", ())
    )
    assert replacement is not None
    assert replacement.read_bytes() == b"X" * len(logical)
    assert budget.snapshot()["spill_bytes"] == 0
    assert budget.snapshot()["active_data_bytes"] == 0
    for descriptor in captured_fds:
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_spill_read_releases_budget_and_fds_when_cleanup_refuses_replacement(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "spill-read-finally"
    scratch.mkdir(mode=0o700)
    context = multiprocessing.get_context("spawn")
    budget = workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        active_data_buffer_bytes=8192,
    )
    logical = b'{"payload":"read-finally"}\n'
    descriptor = workers_module._write_spill(
        logical_frame=logical,
        direction="result",
        run_scratch=scratch,
        generation_nonce="1" * 32,
        budget=budget,
        cancelled=lambda: False,
        wait_for_capacity=True,
    )
    original_verify = workers_module.verify_named_object
    verify_calls = 0
    captured_fds: list[int] = []
    replacement = scratch / str(descriptor["name"])

    def replace_after_read(
        directory_fd: int,
        name: str,
        opened_fd: int,
        *,
        description: str,
    ) -> os.stat_result:
        nonlocal verify_calls
        if description == "queue spill":
            verify_calls += 1
            if verify_calls == 2:
                captured_fds.extend((directory_fd, opened_fd))
                os.unlink(name, dir_fd=directory_fd)
                counterfeit_fd = os.open(
                    name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=directory_fd,
                )
                try:
                    os.write(counterfeit_fd, b"Y" * len(logical))
                finally:
                    os.close(counterfeit_fd)
        return original_verify(
            directory_fd,
            name,
            opened_fd,
            description=description,
        )

    monkeypatch.setattr(
        workers_module,
        "verify_named_object",
        replace_after_read,
    )

    with pytest.raises(
        ArtifactIntegrityError,
        match="changed while it was open",
    ) as captured:
        workers_module._validate_spill_descriptor(
            descriptor,
            direction="result",
            run_scratch=scratch,
            generation_nonce="1" * 32,
            budget=budget,
        )

    assert any(
        "consumed queue spill removal also failed" in note
        for note in getattr(captured.value, "__notes__", ())
    )
    assert replacement.read_bytes() == b"Y" * len(logical)
    assert budget.snapshot()["spill_bytes"] == 0
    assert budget.snapshot()["active_data_bytes"] == 0
    for descriptor_fd in captured_fds:
        with pytest.raises(OSError):
            os.fstat(descriptor_fd)


def test_registry_publication_cannot_follow_mid_publish_ancestor_swap(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ancestor = demo_workspace / "registry-owner"
    scratch = ancestor / "scratch"
    scratch.mkdir(mode=0o700, parents=True)
    expected = _identity(scratch)
    replacement = demo_workspace / "registry-counterfeit-owner"
    counterfeit_scratch = replacement / "scratch"
    counterfeit_scratch.mkdir(mode=0o700, parents=True)
    counterfeit = counterfeit_scratch / "worker-registry.json"
    counterfeit.write_bytes(b"outside-registry")
    os.chmod(counterfeit, 0o600)
    original_rename = workers_module.rename_noreplace
    displaced: Path | None = None

    def swap_before_rename(*args: Any, **kwargs: Any) -> None:
        nonlocal displaced
        if displaced is None:
            displaced = _swap_ancestor(ancestor, replacement)
        original_rename(*args, **kwargs)

    monkeypatch.setattr(
        workers_module,
        "rename_noreplace",
        swap_before_rename,
    )
    try:
        with pytest.raises(_PATH_REFUSALS):
            workers_module._write_private_json(
                scratch / "worker-registry.json",
                _registry_value(scratch, workers=[]),
                scratch_identity=expected,
            )
        assert counterfeit.read_bytes() == b"outside-registry"
        assert displaced is not None
        displaced_scratch = displaced / "scratch"
        assert not (displaced_scratch / "worker-registry.json").exists()
        assert list(displaced_scratch.glob(".worker-registry.json.tmp-*")) == []
    finally:
        if displaced is not None:
            _restore_ancestor(ancestor, displaced)


def test_recovery_does_not_unlink_registry_replaced_after_read(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "registry-read"
    scratch.mkdir(mode=0o700)
    expected_scratch_identity = _identity(scratch)
    registry_path = scratch / "worker-registry.json"
    workers_module._write_private_json(
        registry_path,
        _registry_value(scratch, workers=[]),
    )
    original_read = workers_module._read_registry
    counterfeit_bytes = workers_module._compact_json(
        _registry_value(scratch, workers=[])
    ) + b" "

    def replace_after_read(*args: Any, **kwargs: Any) -> dict[str, Any]:
        value = original_read(*args, **kwargs)
        replacement = scratch / "replacement.json"
        replacement.write_bytes(counterfeit_bytes)
        os.chmod(replacement, 0o600)
        os.replace(replacement, registry_path)
        return value

    monkeypatch.setattr(workers_module, "_read_registry", replace_after_read)

    with pytest.raises(ArtifactIntegrityError, match="changed"):
        recover_registered_workers(
            registry_path,
            expected_scratch_identity=expected_scratch_identity,
        )

    assert registry_path.read_bytes() == counterfeit_bytes


def test_recovery_refuses_counterfeit_whole_scratch_without_neglecting_survivor(
    demo_workspace: Path,
) -> None:
    run_dir = demo_workspace / "durable-recovery"
    scratch = run_dir / "scratch"
    scratch.mkdir(mode=0o700, parents=True)
    expected_scratch_identity = _identity(scratch)
    _write_run_scratch_identity(run_dir, expected_scratch_identity)
    displaced = run_dir / "scratch-displaced"
    counterfeit_saved = run_dir / "scratch-counterfeit"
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
        generation_nonce="9" * 32,
        expected_scratch_identity=expected_scratch_identity,
    ).start()
    genuine_registry = pool.registry_path.read_bytes()
    registry_value = json.loads(genuine_registry)
    assert (
        registry_value["scratch_device"],
        registry_value["scratch_inode"],
    ) == expected_scratch_identity

    scratch.rename(displaced)
    scratch.mkdir(mode=0o700)
    counterfeit_registry = scratch / "worker-registry.json"
    counterfeit_registry.write_bytes(genuine_registry)
    os.chmod(counterfeit_registry, 0o600)
    sentinel = scratch / "sentinel"
    sentinel.write_bytes(b"counterfeit-preserved")
    try:
        with pytest.raises(RuntimeError, match="durable identity"):
            recover_registered_workers(counterfeit_registry)

        assert pool.records[0].process.is_alive()
        assert (displaced / "worker-registry.json").read_bytes() == genuine_registry
        assert counterfeit_registry.read_bytes() == genuine_registry
        assert sentinel.read_bytes() == b"counterfeit-preserved"
    finally:
        scratch.rename(counterfeit_saved)
        displaced.rename(scratch)
        try:
            pool.close()
        finally:
            telemetry.close()
            telemetry.join_thread()


def test_worker_start_refuses_preexisting_non_socket_without_deleting_it(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "socket-create"
    scratch.mkdir(mode=0o700)
    counterfeit = scratch / "w0.sock"
    counterfeit.write_bytes(b"do-not-delete")
    os.chmod(counterfeit, 0o600)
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
        generation_nonce="d" * 32,
    )
    try:
        with pytest.raises(RuntimeError, match="control socket failed"):
            pool.start()
        assert counterfeit.read_bytes() == b"do-not-delete"
    finally:
        telemetry.close()
        telemetry.join_thread()


def test_start_cleanup_identity_refusal_still_closes_local_resources(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "start-cleanup-refusal"
    displaced = scratch.with_name(f"{scratch.name}-displaced")
    counterfeit_bytes = b"counterfeit-registry"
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
        generation_nonce="2" * 32,
    )

    def swap_then_fail(*_: Any, **__: Any) -> tuple[int, int]:
        scratch.rename(displaced)
        scratch.mkdir(mode=0o700)
        counterfeit = scratch / "worker-registry.json"
        counterfeit.write_bytes(counterfeit_bytes)
        os.chmod(counterfeit, 0o600)
        raise OSError("injected registry failure after scratch replacement")

    monkeypatch.setattr(
        workers_module,
        "_write_private_json",
        swap_then_fail,
    )
    try:
        with pytest.raises(RuntimeError, match="identity changed"):
            pool.start()
        assert pool._closed is True
        assert pool._scratch_fd is None
        assert pool.records == []
        assert pool.task_queue._closed is True
        assert pool.result_queue._closed is True
        assert (
            scratch / "worker-registry.json"
        ).read_bytes() == counterfeit_bytes
    finally:
        telemetry.close()
        telemetry.join_thread()


def test_close_cleanup_identity_refusal_still_closes_local_resources(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "close-cleanup-refusal"
    displaced = scratch.with_name(f"{scratch.name}-displaced")
    counterfeit_bytes = b"counterfeit-registry"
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
        generation_nonce="3" * 32,
    ).start()
    scratch.rename(displaced)
    scratch.mkdir(mode=0o700)
    counterfeit = scratch / "worker-registry.json"
    counterfeit.write_bytes(counterfeit_bytes)
    os.chmod(counterfeit, 0o600)
    try:
        with pytest.raises(RuntimeError, match="identity changed"):
            pool.close()
        assert pool._closed is True
        assert pool._scratch_fd is None
        assert pool.records == []
        assert pool.task_queue._closed is True
        assert pool.result_queue._closed is True
        assert counterfeit.read_bytes() == counterfeit_bytes
        assert (displaced / "worker-registry.json").exists()
    finally:
        telemetry.close()
        telemetry.join_thread()


def test_exact_socket_deletion_preserves_swap_after_quarantine_verification(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "exact-socket-delete"
    scratch.mkdir(mode=0o700)
    endpoint = scratch / "w0.sock"
    directory_fd = workers_module._open_scratch_directory(scratch)
    owned = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    _bind_socket_at(owned, directory_fd, endpoint.name)
    os.chmod(endpoint, 0o600)
    expected = os.stat(endpoint, follow_symlinks=False)
    original_stat = workers_module.os.stat
    replacements: list[socket.socket] = []
    swapped = False

    def swap_original_after_quarantine_check(
        path: os.PathLike[str] | str | int,
        *args: Any,
        **kwargs: Any,
    ) -> os.stat_result:
        nonlocal swapped
        observed = original_stat(path, *args, **kwargs)
        if (
            not swapped
            and isinstance(path, str)
            and path.startswith(".worker-delete-")
            and kwargs.get("dir_fd") == directory_fd
        ):
            replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            _bind_socket_at(replacement, directory_fd, endpoint.name)
            os.chmod(endpoint, 0o600)
            replacements.append(replacement)
            swapped = True
        return observed

    monkeypatch.setattr(
        workers_module.os,
        "stat",
        swap_original_after_quarantine_check,
    )
    try:
        with pytest.raises(RuntimeError, match="replacement appeared"):
            workers_module._unlink_expected_socket_at(
                directory_fd,
                endpoint.name,
                expected,
                missing_ok=False,
            )
        assert swapped is True
        replacement_info = original_stat(endpoint, follow_symlinks=False)
        assert stat.S_ISSOCK(replacement_info.st_mode)
        assert not workers_module._same_object(replacement_info, expected)
        _unlink_current_test_socket_at(directory_fd, endpoint.name)
    finally:
        for replacement in replacements:
            replacement.close()
        owned.close()
        os.close(directory_fd)


def test_recovery_refuses_replaced_socket_and_unlinks_neither_entry(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "socket-recovery"
    scratch.mkdir(mode=0o700)
    expected_scratch_identity = _identity(scratch)
    endpoint = scratch / "w0.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(endpoint))
    os.chmod(endpoint, 0o600)
    stale.close()
    registered_endpoint = os.stat(endpoint, follow_symlinks=False)
    registry_path = scratch / "worker-registry.json"
    workers_module._write_private_json(
        registry_path,
        _registry_value(
            scratch,
            workers=[
                {
                    "worker_id": 0,
                    "pid": 999_999_998,
                    "socket_path": str(endpoint),
                    "socket_device": int(registered_endpoint.st_dev),
                    "socket_inode": int(registered_endpoint.st_ino),
                    "secret_hex": "11" * 32,
                }
            ],
        ),
    )
    original_connect = workers_module._connect_relative
    replacement_created = False

    def replace_before_connect(*args: Any, **kwargs: Any) -> None:
        nonlocal replacement_created
        if not replacement_created:
            endpoint.unlink()
            replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            replacement.bind(str(endpoint))
            os.chmod(endpoint, 0o600)
            replacement.close()
            replacement_created = True
        original_connect(*args, **kwargs)

    monkeypatch.setattr(
        workers_module,
        "_connect_relative",
        replace_before_connect,
    )

    with pytest.raises(RuntimeError, match="endpoint identity changed"):
        recover_registered_workers(
            registry_path,
            expected_scratch_identity=expected_scratch_identity,
        )

    assert endpoint.exists()
    assert registry_path.exists()
    directory_fd = workers_module._open_scratch_directory(
        scratch,
        expected_identity=expected_scratch_identity,
    )
    try:
        _unlink_current_test_socket_at(directory_fd, endpoint.name)
    finally:
        os.close(directory_fd)


def test_recovery_preserves_connection_refused_socket_replaced_after_registry(
    demo_workspace: Path,
) -> None:
    # Keep the endpoint below Darwin's sockaddr_un byte limit.
    scratch = demo_workspace / "r"
    scratch.mkdir(mode=0o700)
    expected_scratch_identity = _identity(scratch)
    endpoint = scratch / "w0.sock"
    original = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    original.bind(str(endpoint))
    os.chmod(endpoint, 0o600)
    registered_endpoint = os.stat(endpoint, follow_symlinks=False)
    original.close()
    registry_path = scratch / "worker-registry.json"
    workers_module._write_private_json(
        registry_path,
        _registry_value(
            scratch,
            workers=[
                {
                    "worker_id": 0,
                    "pid": 999_999_998,
                    "socket_path": str(endpoint),
                    "socket_device": int(registered_endpoint.st_dev),
                    "socket_inode": int(registered_endpoint.st_ino),
                    "secret_hex": "11" * 32,
                }
            ],
        ),
    )

    endpoint.unlink()
    replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    replacement.bind(str(endpoint))
    os.chmod(endpoint, 0o600)
    replacement.close()
    replacement_identity = _identity(endpoint)
    assert replacement_identity != (
        int(registered_endpoint.st_dev),
        int(registered_endpoint.st_ino),
    )

    with pytest.raises(RuntimeError, match="registered identity"):
        recover_registered_workers(
            registry_path,
            expected_scratch_identity=expected_scratch_identity,
        )

    assert _identity(endpoint) == replacement_identity
    assert registry_path.exists()
    directory_fd = workers_module._open_scratch_directory(
        scratch,
        expected_identity=expected_scratch_identity,
    )
    try:
        _unlink_current_test_socket_at(directory_fd, endpoint.name)
    finally:
        os.close(directory_fd)


def test_exit_tombstone_cannot_be_forged_from_registry_readable_secret(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "t"
    scratch.mkdir(mode=0o700)
    endpoint = scratch / "w0.sock"
    owned = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    owned.bind(str(endpoint))
    os.chmod(endpoint, 0o600)
    endpoint_identity = _identity(endpoint)
    generation_nonce = "e" * 32
    real_exit_token = "22" * 32
    attacker_token = bytes.fromhex("33" * 32)
    unsigned = workers_module._exit_tombstone_unsigned(
        generation_nonce=generation_nonce,
        worker_id=0,
        endpoint_identity=endpoint_identity,
    )
    forged = {
        **unsigned,
        "exit_token_hex": attacker_token.hex(),
        "hmac_sha256": hmac.new(
            attacker_token,
            workers_module._compact_json(unsigned),
            hashlib.sha256,
        ).hexdigest(),
    }
    proof_path = scratch / workers_module._exit_tombstone_name(
        generation_nonce,
        0,
    )
    proof_path.write_bytes(workers_module._compact_json(forged))
    os.chmod(proof_path, 0o600)
    directory_fd = workers_module._open_scratch_directory(scratch)
    try:
        with pytest.raises(RuntimeError, match="authentication failed"):
            workers_module._validate_exit_tombstone_at(
                directory_fd,
                generation_nonce=generation_nonce,
                worker_id=0,
                endpoint_identity=endpoint_identity,
                exit_token_sha256=workers_module._exit_token_commitment(
                    real_exit_token
                ),
            )
        assert proof_path.exists()
        _unlink_current_test_socket_at(directory_fd, endpoint.name)
    finally:
        os.close(directory_fd)
        owned.close()


def test_recovery_refuses_renamed_live_endpoint_without_exit_proof(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "m"
    scratch.mkdir(mode=0o700)
    expected_scratch_identity = _identity(scratch)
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
        generation_nonce="f" * 32,
        expected_scratch_identity=expected_scratch_identity,
    ).start()
    record = pool.records[0]
    displaced = scratch / "renamed-live.sock"
    record.socket_path.rename(displaced)
    recovery_timeout = workers_module.RECOVERY_TIMEOUT_SECONDS
    monkeypatch.setattr(workers_module, "RECOVERY_TIMEOUT_SECONDS", 0.0)
    try:
        with pytest.raises(RuntimeError, match="missing without an authenticated"):
            recover_registered_workers(
                pool.registry_path,
                expected_scratch_identity=expected_scratch_identity,
            )
        assert record.process.is_alive()
        assert displaced.exists()
        assert pool.registry_path.exists()
    finally:
        monkeypatch.setattr(
            workers_module,
            "RECOVERY_TIMEOUT_SECONDS",
            recovery_timeout,
        )
        if displaced.exists():
            displaced.rename(record.socket_path)
        pool.close()
        telemetry.close()
        telemetry.join_thread()


def test_recovery_preserves_starting_marker_without_complete_registry(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "starting-marker-only"
    scratch.mkdir(mode=0o700)
    scratch_identity = _identity(scratch)
    marker = scratch / workers_module.WORKER_STARTING_MARKER_NAME
    workers_module._write_private_json(
        marker,
        {
            "schema_version": 1,
            "state": "starting",
            "generation_nonce": "1" * 32,
            "coordinator_pid": os.getpid(),
            "scratch_device": scratch_identity[0],
            "scratch_inode": scratch_identity[1],
        },
        scratch_identity=scratch_identity,
    )

    with pytest.raises(RuntimeError, match="without complete endpoint authority"):
        recover_registered_workers(
            scratch / workers_module.WORKER_REGISTRY_NAME,
            expected_scratch_identity=scratch_identity,
        )

    assert marker.exists()


def test_recovery_consumes_matching_marker_while_registry_is_authoritative(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "g"
    scratch.mkdir(mode=0o700)
    scratch_identity = _identity(scratch)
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
        generation_nonce="2" * 32,
        expected_scratch_identity=scratch_identity,
    ).start()
    marker = scratch / workers_module.WORKER_STARTING_MARKER_NAME
    workers_module._write_private_json(
        marker,
        {
            "schema_version": 1,
            "state": "starting",
            "generation_nonce": pool.generation_nonce,
            "coordinator_pid": os.getpid(),
            "scratch_device": scratch_identity[0],
            "scratch_inode": scratch_identity[1],
        },
        scratch_identity=scratch_identity,
    )
    recovered = False
    try:
        result = recover_registered_workers(
            pool.registry_path,
            expected_scratch_identity=scratch_identity,
        )
        recovered = True
        assert result == {"schema_version": 1, "registered": 1, "stopped": 1}
        assert not marker.exists()
        assert not pool.registry_path.exists()
        assert list(scratch.glob("exit-*.json")) == []
    finally:
        if recovered:
            pool._started = False
        pool.close()
        telemetry.close()
        telemetry.join_thread()
