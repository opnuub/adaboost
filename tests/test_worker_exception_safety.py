from __future__ import annotations

import json
import multiprocessing
import os
import queue
import socket
import stat
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import budoux_pipeline.workers as workers_module
from budoux_pipeline.errors import ArtifactIntegrityError


class _InjectedEvent:
    def __init__(
        self,
        calls: list[str],
        label: str,
        *,
        failure: BaseException | None = None,
    ) -> None:
        self.calls = calls
        self.label = label
        self.failure = failure

    def set(self) -> None:
        self.calls.append(self.label)
        if self.failure is not None:
            raise self.failure


class _InjectedSampler:
    def __init__(
        self,
        calls: list[str],
        *,
        failure: BaseException | None = None,
    ) -> None:
        self.calls = calls
        self.failure = failure

    def close(self) -> None:
        self.calls.append("sampler.close")
        if self.failure is not None:
            raise self.failure


class _InjectedServer:
    def __init__(self, calls: list[str], *, stops_on_join: bool) -> None:
        self.calls = calls
        self.alive = True
        self.stops_on_join = stops_on_join

    def is_alive(self) -> bool:
        self.calls.append("server.is_alive")
        return self.alive

    def join(self, *, timeout: float) -> None:
        self.calls.append("server.join")
        assert timeout == 2.0
        if self.stops_on_join:
            self.alive = False


class _InjectedPipe:
    def __init__(
        self,
        calls: list[str],
        *,
        failure: BaseException | None = None,
    ) -> None:
        self.calls = calls
        self.failure = failure

    def close(self) -> None:
        self.calls.append("pipe.close")
        if self.failure is not None:
            raise self.failure


class _InjectedQueue:
    def __init__(self, calls: list[str], label: str) -> None:
        self.calls = calls
        self.label = label
        self._thread = None
        self._jointhread = None

    def close(self) -> None:
        self.calls.append(f"{self.label}.close")

    def cancel_join_thread(self) -> None:
        self.calls.append(f"{self.label}.cancel")

    def join_thread(self) -> None:
        self.calls.append(f"{self.label}.join")


def _budget(*, capacity_bytes: int = 4096) -> Any:
    context = multiprocessing.get_context("spawn")
    return workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=capacity_bytes,
        active_data_buffer_bytes=2 * capacity_bytes,
    )


def test_worker_shutdown_attempts_every_local_cleanup_and_preserves_primary(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "worker-shutdown"
    scratch.mkdir(mode=0o700)
    scratch_fd = os.open(
        scratch,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    calls: list[str] = []
    original_close = os.close

    def tracked_close(descriptor: int) -> None:
        calls.append("scratch.close")
        original_close(descriptor)

    monkeypatch.setattr(workers_module.os, "close", tracked_close)
    failures = workers_module._shutdown_worker_locals(
        stop=_InjectedEvent(
            calls,
            "stop.set",
            failure=RuntimeError("injected stop failure"),
        ),
        terminate=_InjectedEvent(calls, "terminate.set"),
        sampler=_InjectedSampler(
            calls,
            failure=RuntimeError("injected sampler failure"),
        ),
        server=_InjectedServer(calls, stops_on_join=True),
        server_started=True,
        control_errors=None,
        parent_pipe=_InjectedPipe(
            calls,
            failure=OSError("injected pipe failure"),
        ),
        scratch_fd=scratch_fd,
        task_queue=_InjectedQueue(calls, "task"),
        result_queue=_InjectedQueue(calls, "result"),
        telemetry_queue=_InjectedQueue(calls, "telemetry"),
        runtime_closer=lambda: calls.append("runtime.close"),
    )

    assert calls == [
        "stop.set",
        "task.close",
        "result.close",
        "terminate.set",
        "server.is_alive",
        "server.join",
        "server.is_alive",
        "pipe.close",
        "scratch.close",
        "task.join",
        "result.join",
        "runtime.close",
        "sampler.close",
        "telemetry.close",
        "telemetry.join",
    ]
    with pytest.raises(OSError):
        os.fstat(scratch_fd)
    primary = ArtifactIntegrityError("primary worker integrity failure")
    workers_module._raise_cleanup_failures(primary, failures)
    assert str(primary) == "primary worker integrity failure"
    notes = "\n".join(primary.__notes__)
    assert "injected stop failure" in notes
    assert "injected sampler failure" in notes
    assert "injected pipe failure" in notes


def test_worker_shutdown_keeps_shared_scratch_open_until_server_terminates(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "live-control-server"
    scratch.mkdir(mode=0o700)
    scratch_fd = os.open(
        scratch,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    calls: list[str] = []
    try:
        failures = workers_module._shutdown_worker_locals(
            stop=_InjectedEvent(calls, "stop.set"),
            terminate=_InjectedEvent(calls, "terminate.set"),
            sampler=_InjectedSampler(calls),
            server=_InjectedServer(calls, stops_on_join=False),
            server_started=True,
            control_errors=None,
            parent_pipe=_InjectedPipe(calls),
            scratch_fd=scratch_fd,
        )

        os.fstat(scratch_fd)
        assert "server.join" in calls
        assert "pipe.close" in calls
        with pytest.raises(
            RuntimeError,
            match="did not terminate before scratch descriptor close",
        ):
            workers_module._raise_cleanup_failures(None, failures)
    finally:
        os.close(scratch_fd)


def test_normal_shutdown_wait_is_longer_than_fixed_recovery_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    clear_budget = SimpleNamespace(
        snapshot=lambda **_keywords: {
            "queued_items": 0,
            "queued_bytes": 0,
            "spill_bytes": 0,
        }
    )

    class JoinedProcess:
        exitcode = 0

        def __init__(self) -> None:
            self.alive = True

        def join(self, *, timeout: float) -> None:
            calls.append(timeout)
            self.alive = False

        def is_alive(self) -> bool:
            return self.alive

    class ShutdownPipe:
        def send(self, value: object) -> None:
            calls.append(value)

        def close(self) -> None:
            calls.append("pipe.close")

    process = JoinedProcess()
    fake_pool = SimpleNamespace(
        records=[
            SimpleNamespace(
                worker_id=0,
                parent_pipe=ShutdownPipe(),
                process=process,
            )
        ],
        task_queue=object(),
        result_queue=object(),
        run_scratch=Path("/unused"),
        spill_root=Path("/unused"),
        generation_nonce="a" * 32,
        queue_message_bytes=1024,
        budget=clear_budget,
        _scratch_identity=None,
        _spill_root_identity=None,
    )
    monkeypatch.setattr(
        workers_module,
        "_discard_shutdown_queue_frames",
        lambda **_keywords: 0,
    )
    monkeypatch.setattr(workers_module.time, "monotonic", lambda: 100.0)

    assert workers_module.WorkerPool._request_shutdown_and_wait(
        fake_pool
    ) == []
    assert calls == [
        "shutdown",
        "pipe.close",
        0.05,
    ]

    calls.clear()
    process.alive = True
    assert workers_module.WorkerPool._request_shutdown_and_wait(
        fake_pool,
        workers_module.RECOVERY_TIMEOUT_SECONDS,
    ) == []
    assert calls == [
        "shutdown",
        "pipe.close",
        0.05,
    ]
    assert (
        workers_module.RECOVERY_TIMEOUT_SECONDS
        == 10.0
        < workers_module.NORMAL_SHUTDOWN_TIMEOUT_SECONDS
    )


def test_normal_shutdown_polls_while_draining_results_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_calls: list[str] = []
    clear_budget = SimpleNamespace(
        snapshot=lambda **_keywords: {
            "queued_items": 0,
            "queued_bytes": 0,
            "spill_bytes": 0,
        }
    )

    class SlowProcess:
        exitcode = 0

        def __init__(self) -> None:
            self.joins = 0

        def join(self, *, timeout: float) -> None:
            assert 0 < timeout <= 0.05
            self.joins += 1

        def is_alive(self) -> bool:
            return self.joins < 3

    pending_results = ["result-a", "result-b"]

    def discard_shutdown_frames(**_keywords: Any) -> int:
        discarded = len(pending_results)
        progress_calls.extend("result" for _ in pending_results)
        pending_results.clear()
        return discarded

    process = SlowProcess()
    fake_pool = SimpleNamespace(
        records=[
            SimpleNamespace(
                worker_id=0,
                parent_pipe=SimpleNamespace(
                    send=lambda _value: None,
                    close=lambda: None,
                ),
                process=process,
            )
        ],
        task_queue=object(),
        result_queue=object(),
        run_scratch=Path("/unused"),
        spill_root=Path("/unused"),
        generation_nonce="b" * 32,
        queue_message_bytes=1024,
        budget=clear_budget,
        _scratch_identity=None,
        _spill_root_identity=None,
    )
    monkeypatch.setattr(
        workers_module,
        "_discard_shutdown_queue_frames",
        discard_shutdown_frames,
    )
    monkeypatch.setattr(workers_module.time, "monotonic", lambda: 100.0)

    assert workers_module.WorkerPool._request_shutdown_and_wait(
        fake_pool,
        progress_callback=lambda: progress_calls.append("telemetry"),
    ) == []
    assert process.joins == 3
    assert progress_calls.count("result") == 2
    assert progress_calls.count("telemetry") >= 4


def test_shutdown_queue_receive_bounds_a_partial_connection_frame() -> None:
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    released: list[str] = []
    source = SimpleNamespace(
        _reader=reader,
        _rlock=context.Lock(),
        _sem=SimpleNamespace(release=lambda: released.append("released")),
    )
    os.write(writer.fileno(), struct.pack("!i", 64) + b"x")
    started = time.monotonic()
    try:
        with pytest.raises(
            TimeoutError,
            match="partial frame before shutdown deadline",
        ):
            workers_module._get_queue_item_before_deadline(
                source,
                deadline=started + 0.05,
                queue_message_bytes=1024,
            )
        assert time.monotonic() - started < 0.5
        assert released == []
    finally:
        reader.close()
        writer.close()


def test_unresolved_queue_ownership_cancels_feeder_join() -> None:
    calls: list[str] = []
    pending_budget = SimpleNamespace(
        snapshot=lambda **_keywords: {
            "queued_items": 1,
            "queued_bytes": 128,
            "spill_bytes": 256,
        }
    )
    fake_pool = SimpleNamespace(
        budget=pending_budget,
        task_queue=_InjectedQueue(calls, "task"),
        result_queue=_InjectedQueue(calls, "result"),
    )

    with pytest.raises(
        RuntimeError,
        match="refusing unbounded worker queue feeder joins",
    ):
        workers_module.WorkerPool._close_transport(fake_pool)

    assert calls == [
        "task.cancel",
        "task.close",
        "result.cancel",
        "result.close",
    ]


def test_worker_local_feeder_join_is_bounded_and_cancelled() -> None:
    calls: list[str] = []
    release = threading.Event()
    feeder = threading.Thread(target=release.wait, daemon=True)
    feeder.start()

    class BlockedFeeder:
        _thread = feeder
        _jointhread = object()

        def join_thread(self) -> None:
            calls.append("join")

        def cancel_join_thread(self) -> None:
            calls.append("cancel")

    started = time.monotonic()
    try:
        with pytest.raises(
            RuntimeError,
            match="worker queue feeder did not flush",
        ):
            workers_module._join_queue_feeder_bounded(
                BlockedFeeder(),
                timeout_seconds=0.05,
            )
        assert time.monotonic() - started < 0.5
        assert calls == ["cancel"]
    finally:
        release.set()
        feeder.join(timeout=1.0)


def test_control_server_finalizer_attempts_close_unlink_and_ready(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    endpoint_identity = SimpleNamespace(st_dev=7, st_ino=11)
    inspections = iter((None, endpoint_identity, endpoint_identity))

    class InjectedControlSocket:
        def __init__(self, *_: Any) -> None:
            pass

        def bind(self, name: str) -> None:
            calls.append(f"bind:{name}")

        def listen(self, backlog: int) -> None:
            calls.append(f"listen:{backlog}")

        def settimeout(self, timeout: float) -> None:
            calls.append(f"timeout:{timeout}")

        def close(self) -> None:
            calls.append("server.close")
            raise OSError("injected control socket close failure")

    def inspect(*_: Any, **__: Any) -> Any:
        return next(inspections)

    def fail_endpoint_cleanup(*_: Any, **__: Any) -> bool:
        calls.append("endpoint.cleanup")
        raise ArtifactIntegrityError(
            "injected control endpoint cleanup failure"
        )

    monkeypatch.setattr(workers_module.socket, "socket", InjectedControlSocket)
    monkeypatch.setattr(workers_module, "_inspect_socket_at", inspect)
    monkeypatch.setattr(
        workers_module,
        "_verify_scratch_directory",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        workers_module,
        "_unlink_expected_socket_at",
        fail_endpoint_cleanup,
    )
    stop = threading.Event()
    terminate = threading.Event()
    terminate.set()
    ready = threading.Event()
    errors: queue.Queue[str] = queue.Queue(maxsize=4)
    publication: queue.Queue[tuple[int, int]] = queue.Queue(maxsize=1)

    workers_module._control_server(
        "w0.sock",
        str(demo_workspace),
        (1, 2),
        99,
        "d" * 32,
        b"s" * 32,
        b"e" * 32,
        stop,
        terminate,
        ready,
        errors,
        publication,
    )

    assert ready.is_set()
    assert stop.is_set()
    assert calls[-2:] == ["server.close", "endpoint.cleanup"]
    detail = errors.get_nowait()
    assert "injected control socket close failure" in detail
    assert "injected control endpoint cleanup failure" in detail


def test_worker_shutdown_surfaces_post_readiness_control_cleanup_error(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "post-ready-control-error"
    scratch.mkdir(mode=0o700)
    scratch_fd = os.open(
        scratch,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    errors: queue.Queue[str] = queue.Queue(maxsize=4)
    errors.put_nowait("injected endpoint cleanup failure")
    failures = workers_module._shutdown_worker_locals(
        stop=_InjectedEvent([], "stop.set"),
        terminate=_InjectedEvent([], "terminate.set"),
        sampler=_InjectedSampler([]),
        server=_InjectedServer([], stops_on_join=True),
        server_started=True,
        control_errors=errors,
        parent_pipe=_InjectedPipe([]),
        scratch_fd=scratch_fd,
    )

    with pytest.raises(
        RuntimeError,
        match="injected endpoint cleanup failure",
    ):
        workers_module._raise_cleanup_failures(None, failures)
    with pytest.raises(OSError):
        os.fstat(scratch_fd)


def test_spill_token_failure_releases_reserved_accounting(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "spill-token-failure"
    scratch.mkdir(mode=0o700)
    budget = _budget()

    def fail_token(_: int) -> str:
        raise ArtifactIntegrityError("injected spill token failure")

    monkeypatch.setattr(workers_module.secrets, "token_hex", fail_token)
    with pytest.raises(
        ArtifactIntegrityError,
        match="injected spill token failure",
    ):
        workers_module._write_spill(
            logical_frame=b'{"value":"reserved"}\n',
            direction="task",
            run_scratch=scratch,
            generation_nonce="a" * 32,
            budget=budget,
            cancelled=lambda: False,
            wait_for_capacity=True,
        )

    occupancy = budget.snapshot()
    assert occupancy["spill_bytes"] == 0
    assert occupancy["active_data_bytes"] == 0
    assert list(scratch.glob("queue-*.msg")) == []


def test_registry_rollback_closes_both_descriptors_and_preserves_primary(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "registry-rollback"
    scratch.mkdir(mode=0o700)
    registry = scratch / "worker-registry.json"
    captured: dict[str, int] = {}

    def fail_publication(
        *_: Any,
        expected_source_fd: int,
        **__: Any,
    ) -> None:
        captured["registry"] = expected_source_fd
        raise ArtifactIntegrityError("primary registry integrity failure")

    def fail_rollback(
        directory_fd: int,
        _name: str,
        opened_fd: int,
        **_: Any,
    ) -> bool:
        captured["directory"] = directory_fd
        assert opened_fd == captured["registry"]
        raise OSError("injected rollback fsync failure")

    monkeypatch.setattr(workers_module, "rename_noreplace", fail_publication)
    monkeypatch.setattr(
        workers_module,
        "_unlink_opened_object_at",
        fail_rollback,
    )

    with pytest.raises(
        ArtifactIntegrityError,
        match="primary registry integrity failure",
    ) as caught:
        workers_module._write_private_json(
            registry,
            {
                "schema_version": 1,
                "generation_nonce": "b" * 32,
                "coordinator_pid": os.getpid(),
                "workers": [],
            },
        )

    assert "injected rollback fsync failure" in "\n".join(
        caught.value.__notes__
    )
    assert set(captured) == {"directory", "registry"}
    for descriptor in captured.values():
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_abnormal_pool_close_retains_registry_and_closes_local_resources(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "abnormal-pool-close"
    scratch.mkdir(mode=0o700)
    telemetry = multiprocessing.get_context("spawn").Queue()
    pool = workers_module.WorkerPool(
        workers=1,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        queue_message_bytes=2048,
        active_data_buffer_bytes=8192,
        telemetry_queue=telemetry,
        generation_nonce="c" * 32,
    )
    pool._started = True
    pool._scratch_fd = os.open(
        scratch,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    pool._scratch_identity = workers_module._object_identity(
        os.fstat(pool._scratch_fd)
    )
    pool.registry_path.write_bytes(b"authenticated-registry")
    os.chmod(pool.registry_path, 0o600)
    pool._registry_identity = workers_module._object_identity(
        os.stat(pool.registry_path, follow_symlinks=False)
    )
    pool.records = [
        workers_module.WorkerRecord(
            0,
            SimpleNamespace(exitcode=1),
            _InjectedPipe([]),
            scratch / "w0.sock",
            "11" * 32,
            "22" * 32,
        )
    ]
    monkeypatch.setattr(
        pool,
        "_request_shutdown_and_wait",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        workers_module,
        "_cleanup_generation_spills",
        lambda *_args, **_kwargs: pytest.fail(
            "abnormal close must preserve recovery state"
        ),
    )
    monkeypatch.setattr(
        workers_module,
        "_remove_private_registry",
        lambda *_args, **_kwargs: pytest.fail(
            "abnormal close must retain the worker registry"
        ),
    )
    try:
        with pytest.raises(
            RuntimeError,
            match="registry retained for authenticated recovery",
        ):
            pool.close()
        assert pool.registry_path.read_bytes() == b"authenticated-registry"
        assert pool._closed is True
        assert pool._scratch_fd is None
        assert pool.records == []
        assert pool.task_queue._closed is True
        assert pool.result_queue._closed is True
    finally:
        telemetry.close()
        telemetry.join_thread()


def test_joined_abnormal_worker_gets_parent_bound_exit_proof(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "joined-abnormal-worker"
    scratch.mkdir(mode=0o700)
    telemetry = multiprocessing.get_context("spawn").Queue()
    pool = workers_module.WorkerPool(
        workers=1,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        queue_message_bytes=2048,
        active_data_buffer_bytes=8192,
        telemetry_queue=telemetry,
        generation_nonce="d" * 32,
    )
    pool._started = True
    pool._scratch_fd = os.open(
        scratch,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    pool._scratch_identity = workers_module._object_identity(
        os.fstat(pool._scratch_fd)
    )
    endpoint_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    saved_cwd = os.open(
        ".",
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    saved_umask = os.umask(0o177)
    try:
        os.fchdir(pool._scratch_fd)
        endpoint_socket.bind("w0.sock")
    finally:
        os.fchdir(saved_cwd)
        os.close(saved_cwd)
        os.umask(saved_umask)
    endpoint_identity = os.stat(
        "w0.sock",
        dir_fd=pool._scratch_fd,
        follow_symlinks=False,
    )
    record = workers_module.WorkerRecord(
        0,
        SimpleNamespace(exitcode=-9, pid=424_242),
        _InjectedPipe([]),
        scratch / "w0.sock",
        "11" * 32,
        "22" * 32,
        endpoint_identity,
    )
    pool.records = [record]
    pool._registry_identity = workers_module._write_private_json(
        pool.registry_path,
        {
            "schema_version": workers_module.REGISTRY_SCHEMA,
            "state": "recoverable",
            "generation_nonce": pool.generation_nonce,
            "coordinator_pid": os.getpid(),
            "scratch_device": pool._scratch_identity[0],
            "scratch_inode": pool._scratch_identity[1],
            "workers": [workers_module._registry_worker_entry(record)],
        },
        scratch_identity=pool._scratch_identity,
    )
    monkeypatch.setattr(
        pool,
        "_request_shutdown_and_wait",
        lambda *_args, **_kwargs: [],
    )
    try:
        with pytest.raises(
            RuntimeError,
            match="registry retained for authenticated recovery",
        ):
            pool.close()
        endpoint_socket.close()
        assert not (scratch / "w0.sock").exists()
        assert workers_module.recover_registered_workers(
            pool.registry_path,
            expected_scratch_identity=pool._scratch_identity,
        ) == {"schema_version": 1, "registered": 1, "stopped": 0}
        assert not pool.registry_path.exists()
    finally:
        endpoint_socket.close()
        telemetry.close()
        telemetry.join_thread()


def test_starting_marker_is_durable_before_first_spawn_attempt(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "starting-before-spawn"
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    pool = workers_module.WorkerPool(
        workers=1,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        queue_message_bytes=2048,
        active_data_buffer_bytes=8192,
        telemetry_queue=telemetry,
        generation_nonce="4" * 32,
    )
    observed = False

    class NeverStartedProcess:
        pid = None
        exitcode = None

        def start(self) -> None:
            nonlocal observed
            marker = pool.starting_marker_path
            info = os.stat(marker, follow_symlinks=False)
            observed = stat.S_IMODE(info.st_mode) == 0o600
            raise OSError("injected proven non-start")

        def is_alive(self) -> bool:
            return False

    monkeypatch.setattr(
        pool.context,
        "Process",
        lambda *args, **kwargs: NeverStartedProcess(),
    )
    try:
        with pytest.raises(OSError, match="proven non-start"):
            pool.start()
        assert observed is True
        assert not pool.starting_marker_path.exists()
        assert not pool.registry_path.exists()
    finally:
        telemetry.close()
        telemetry.join_thread()


def test_uncertain_unready_survivor_persists_manual_refusal_authority(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "uncertain-unready-worker"
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    pool = workers_module.WorkerPool(
        workers=1,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        queue_message_bytes=2048,
        active_data_buffer_bytes=8192,
        telemetry_queue=telemetry,
        generation_nonce="5" * 32,
    )

    class UncertainProcess:
        pid = 424_242
        exitcode = None

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return True

    monkeypatch.setattr(
        pool.context,
        "Process",
        lambda *args, **kwargs: UncertainProcess(),
    )
    monkeypatch.setattr(
        pool,
        "_await_startup",
        lambda _record: (_ for _ in ()).throw(
            RuntimeError("injected readiness failure")
        ),
    )
    monkeypatch.setattr(
        pool,
        "_request_shutdown_and_wait",
        lambda *_args, **_kwargs: [0],
    )
    try:
        with pytest.raises(RuntimeError, match="manual cleanup is required"):
            pool.start()
        registry = json.loads(pool.registry_path.read_bytes())
        assert registry["state"] == "manual_cleanup_required"
        assert registry["refusal_reason"] == "incomplete_endpoint_authority"
        assert stat.S_IMODE(
            os.stat(pool.registry_path, follow_symlinks=False).st_mode
        ) == 0o600
        assert pool.starting_marker_path.exists()
        scratch_identity = workers_module._object_identity(
            os.stat(scratch, follow_symlinks=False)
        )
        with pytest.raises(RuntimeError, match="incomplete endpoint authority"):
            workers_module.recover_registered_workers(
                pool.registry_path,
                expected_scratch_identity=scratch_identity,
            )
        assert pool.registry_path.exists()
        assert pool.starting_marker_path.exists()
    finally:
        for record in pool.records:
            record.parent_pipe.close()
        pool.records.clear()
        telemetry.close()
        telemetry.join_thread()


def test_ambiguous_process_start_failure_retains_parent_control_authority(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "ambiguous-process-start"
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    pool = workers_module.WorkerPool(
        workers=1,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        queue_message_bytes=2048,
        active_data_buffer_bytes=8192,
        telemetry_queue=telemetry,
        generation_nonce="6" * 32,
    )

    class AmbiguousProcess:
        pid = 515_151
        exitcode: int | None = None

        def __init__(self) -> None:
            self.alive = True
            self.joined = False

        def start(self) -> None:
            raise OSError("injected ambiguous spawn failure")

        def is_alive(self) -> bool:
            return self.alive

        def join(self, *, timeout: float) -> None:
            assert timeout >= 0.0
            self.joined = True
            self.alive = False
            self.exitcode = 0

    process = AmbiguousProcess()
    monkeypatch.setattr(
        pool.context,
        "Process",
        lambda *args, **kwargs: process,
    )
    try:
        with pytest.raises(RuntimeError, match="manual cleanup is required"):
            pool.start()
        assert process.joined is True
        assert pool.records[0].process is process
        assert pool.records[0].parent_pipe.closed is True
        registry = json.loads(pool.registry_path.read_bytes())
        assert registry["state"] == "manual_cleanup_required"
        assert pool.starting_marker_path.exists()
    finally:
        pool.records.clear()
        telemetry.close()
        telemetry.join_thread()
