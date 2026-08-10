from __future__ import annotations

import gc
import multiprocessing
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest

import budoux_pipeline.trainer as trainer_module
import budoux_pipeline.workers as workers_module
from budoux_pipeline.trainer import _Coordinator
from budoux_pipeline.workers import WorkerPool


def _hold_shared_budget_lock(
    budget: Any,
    ready: Any,
) -> None:
    budget.lock.acquire()
    ready.set()
    time.sleep(60.0)


def _hold_queue_writer_lock(
    transport: Any,
    ready: Any,
) -> None:
    transport._wlock.acquire()
    ready.set()
    time.sleep(60.0)


def _close_with_poisoned_queue_writer(
    transport: Any,
    outcome: Any,
) -> None:
    transport.put(b"pending-frame")
    transport.close()
    try:
        workers_module._join_queue_feeder_bounded(
            transport,
            timeout_seconds=0.2,
        )
    except RuntimeError as exc:
        outcome.send(str(exc))
    else:
        outcome.send("unexpected-success")
    finally:
        outcome.close()


def _transport(
    scratch: Path,
    *,
    message_bytes: int = 1024,
    capacity_bytes: int = 16_384,
) -> tuple[Any, Any, Any]:
    scratch.mkdir(mode=0o700)
    context = multiprocessing.get_context("spawn")
    channel = context.Queue(maxsize=2)
    budget = workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=capacity_bytes,
        active_data_buffer_bytes=2 * capacity_bytes,
    )
    return context, channel, budget


def _close_channel(channel: Any) -> None:
    channel.close()
    channel.join_thread()


def test_queue_transport_counts_pickle_and_connection_framing() -> None:
    frame = b'{"value":"payload"}\n'
    assert workers_module._queue_transport_bytes(frame) > len(frame)


def test_queue_spill_and_worker_buffers_share_one_active_data_cap() -> None:
    context = multiprocessing.get_context("spawn")
    budget = workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        active_data_buffer_bytes=5000,
    )
    assert budget.reserve_spill(4000, lambda: False)
    assert budget.reserve_queue(500, lambda: False)
    assert not budget.reserve_worker_buffer(1000, lambda: True)
    occupied = budget.snapshot()
    assert occupied["active_data_bytes"] == 4500
    assert occupied["peak_active_data_bytes"] <= 5000
    budget.release_queue(500)
    budget.release_spill(4000)


def test_killed_budget_lock_owner_fails_bounded_and_cancels_feeder_joins() -> None:
    context = multiprocessing.get_context("spawn")
    budget = workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        active_data_buffer_bytes=8192,
    )
    ready = context.Event()
    owner = context.Process(
        target=_hold_shared_budget_lock,
        args=(budget, ready),
    )
    owner.start()
    calls: list[str] = []

    class Transport:
        def __init__(self, label: str) -> None:
            self.label = label

        def cancel_join_thread(self) -> None:
            calls.append(f"{self.label}.cancel")

        def close(self) -> None:
            calls.append(f"{self.label}.close")

        def join_thread(self) -> None:
            calls.append(f"{self.label}.join")

    try:
        assert ready.wait(timeout=5.0)
        owner.kill()
        owner.join(timeout=5.0)
        assert not owner.is_alive()

        started = time.monotonic()
        with pytest.raises(
            RuntimeError,
            match="shared queue budget lock is unavailable",
        ):
            budget.snapshot()
        assert time.monotonic() - started < 2.0

        fake_pool = SimpleNamespace(
            budget=budget,
            task_queue=Transport("task"),
            result_queue=Transport("result"),
        )
        with pytest.raises(
            RuntimeError,
            match="shared queue budget lock is unavailable",
        ):
            WorkerPool._close_transport(fake_pool)
        assert calls == [
            "task.cancel",
            "task.close",
            "result.cancel",
            "result.close",
        ]
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(timeout=5.0)
        owner.close()
        fake_pool = None
        ready = None
        budget = None
        owner = None
        gc.collect()


def test_killed_queue_writer_lock_owner_cannot_strand_surviving_process() -> None:
    context = multiprocessing.get_context("spawn")
    transport = context.Queue(maxsize=2)
    ready = context.Event()
    owner = context.Process(
        target=_hold_queue_writer_lock,
        args=(transport, ready),
    )
    parent_outcome, child_outcome = context.Pipe(duplex=False)
    survivor: Any | None = None
    owner.start()
    try:
        assert ready.wait(timeout=5.0)
        owner.kill()
        owner.join(timeout=5.0)
        assert not owner.is_alive()

        survivor = context.Process(
            target=_close_with_poisoned_queue_writer,
            args=(transport, child_outcome),
        )
        survivor.start()
        child_outcome.close()
        assert parent_outcome.poll(5.0)
        assert (
            "worker queue feeder did not flush"
            in parent_outcome.recv()
        )
        survivor.join(timeout=5.0)
        assert not survivor.is_alive()
        assert survivor.exitcode == 0
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(timeout=5.0)
        if survivor is not None and survivor.is_alive():
            survivor.kill()
            survivor.join(timeout=5.0)
        owner.close()
        if survivor is not None:
            survivor.close()
        parent_outcome.close()
        try:
            child_outcome.close()
        except OSError:
            pass
        transport.cancel_join_thread()
        transport.close()
        transport._reader.close()
        transport._writer.close()
        ready = None
        transport = None
        owner = None
        survivor = None
        parent_outcome = None
        child_outcome = None
        gc.collect()


def test_large_result_uses_bounded_validated_spill_and_cleans_it(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "queue"
    _, channel, budget = _transport(scratch)
    message = {
        "ok": True,
        "schema_version": 1,
        "task_id": 7,
        "value": {"text": "x" * 4096},
        "worker_id": 0,
    }
    try:
        workers_module._enqueue_message(
            channel,
            message,
            direction="result",
            run_scratch=scratch,
            generation_nonce="a" * 32,
            queue_message_bytes=1024,
            budget=budget,
            cancelled=lambda: False,
        )
        occupied = budget.snapshot()
        assert occupied["queued_items"] == 1
        assert 0 < occupied["queued_bytes"] <= 16_384
        assert occupied["spill_bytes"] > 4096
        spill_paths = list(scratch.glob("queue-*.msg"))
        assert len(spill_paths) == 1
        assert oct(os.lstat(spill_paths[0]).st_mode & 0o777) == "0o600"

        observed = workers_module._dequeue_message(
            channel,
            direction="result",
            run_scratch=scratch,
            generation_nonce="a" * 32,
            queue_message_bytes=1024,
            budget=budget,
            timeout=1.0,
        )

        assert observed == message
        assert budget.snapshot() == {
            "queued_items": 0,
            "queued_bytes": 0,
            "spill_bytes": 0,
            "worker_buffer_bytes": 0,
            "active_data_bytes": 0,
            "peak_active_data_bytes": occupied["active_data_bytes"],
            "active_data_limit_bytes": 32_768,
            "active_tasks": 0,
        }
        assert not spill_paths[0].exists()
    finally:
        _close_channel(channel)


def test_shutdown_discards_inline_and_spilled_task_and_result_ownership(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "shutdown-discard"
    scratch.mkdir(mode=0o700)
    scratch_info = os.stat(scratch, follow_symlinks=False)
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    pool = WorkerPool(
        workers=2,
        run_scratch=scratch,
        queue_capacity_items=4,
        queue_capacity_bytes=16_384,
        queue_message_bytes=1024,
        active_data_buffer_bytes=32_768,
        telemetry_queue=telemetry,
        generation_nonce="e" * 32,
    )
    pool._scratch_identity = (
        int(scratch_info.st_dev),
        int(scratch_info.st_ino),
    )
    messages = (
        ("task", pool.task_queue, {"task_id": 1, "value": "inline-task"}),
        (
            "task",
            pool.task_queue,
            {"task_id": 2, "value": "t" * 4096},
        ),
        (
            "result",
            pool.result_queue,
            {"task_id": 3, "value": "inline-result"},
        ),
        (
            "result",
            pool.result_queue,
            {"task_id": 4, "value": "r" * 4096},
        ),
    )
    try:
        for direction, destination, message in messages:
            workers_module._enqueue_message(
                destination,
                message,
                direction=direction,
                run_scratch=scratch,
                generation_nonce=pool.generation_nonce,
                queue_message_bytes=pool.queue_message_bytes,
                budget=pool.budget,
                cancelled=lambda: False,
                scratch_identity=pool._scratch_identity,
            )

        occupied = pool.budget.snapshot()
        assert occupied["queued_items"] == 4
        assert occupied["queued_bytes"] > 0
        assert occupied["spill_bytes"] > 0
        spill_paths = list(scratch.glob("queue-*.msg"))
        assert len(spill_paths) == 2

        assert pool._request_shutdown_and_wait(
            timeout_seconds=2.0,
            progress_callback=lambda: None,
        ) == []

        released = pool.budget.snapshot()
        assert released["queued_items"] == 0
        assert released["queued_bytes"] == 0
        assert released["spill_bytes"] == 0
        assert released["active_data_bytes"] == 0
        assert all(not path.exists() for path in spill_paths)
        assert list(scratch.glob("queue-*.msg")) == []
    finally:
        pool._close_transport()
        telemetry.close()
        telemetry.join_thread()


def test_spill_hash_mismatch_is_rejected_and_owned_file_is_cleaned(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "tamper"
    _, channel, budget = _transport(scratch)
    try:
        workers_module._enqueue_message(
            channel,
            {
                "ok": True,
                "schema_version": 1,
                "task_id": 9,
                "value": {"text": "y" * 4096},
                "worker_id": 0,
            },
            direction="result",
            run_scratch=scratch,
            generation_nonce="b" * 32,
            queue_message_bytes=1024,
            budget=budget,
            cancelled=lambda: False,
        )
        spill_path = next(scratch.glob("queue-*.msg"))
        with spill_path.open("r+b", buffering=0) as stream:
            original = stream.read(1)
            stream.seek(0)
            stream.write(b"X" if original != b"X" else b"Y")
            os.fsync(stream.fileno())

        with pytest.raises(RuntimeError, match="content hash mismatch"):
            workers_module._dequeue_message(
                channel,
                direction="result",
                run_scratch=scratch,
                generation_nonce="b" * 32,
                queue_message_bytes=1024,
                budget=budget,
                timeout=1.0,
            )

        assert not spill_path.exists()
        assert budget.snapshot()["spill_bytes"] == 0
        assert budget.snapshot()["queued_items"] == 0
    finally:
        _close_channel(channel)


def test_nonblocking_spill_pressure_has_a_distinct_retry_signal(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "capacity-signal"
    _, channel, budget = _transport(scratch, capacity_bytes=4096)
    assert budget.reserve_spill(2500, lambda: False)
    try:
        with pytest.raises(workers_module.QueueCapacityUnavailable):
            workers_module._enqueue_message(
                channel,
                {"padding": "x" * 2500},
                direction="task",
                run_scratch=scratch,
                generation_nonce="f" * 32,
                queue_message_bytes=1024,
                budget=budget,
                cancelled=lambda: False,
                wait_for_capacity=False,
            )
        assert budget.snapshot()["spill_bytes"] == 2500
        assert list(scratch.glob("queue-*.msg")) == []
    finally:
        budget.release_spill(2500)
        _close_channel(channel)


def _scheduler_for_pool(pool: Any) -> _Coordinator:
    coordinator = _Coordinator.__new__(_Coordinator)
    coordinator.pool = pool
    coordinator.config = {
        "resources": {
            "workers": 2,
            "queue_capacity_items": 2,
            "queue_capacity_bytes": 4096,
        }
    }
    coordinator.worker_chunk_values = 1
    coordinator.telemetry_queue = object()
    coordinator.cohort = SimpleNamespace(violations=[])
    return coordinator


def _successful_result(task_id: int) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "task_id": task_id,
        "worker_id": task_id,
        "ok": True,
        "value": {"sequence": task_id},
    }


def test_scheduler_retries_after_descriptor_consumption_without_serializing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ConsumptionPressurePool:
        def __init__(self) -> None:
            self.submit_attempts = 0
            self.submitted: list[int] = []
            self.collected_together: set[int] = set()

        def submit(self, _operation: str, _payload: dict[str, Any]) -> int:
            self.submit_attempts += 1
            if self.submit_attempts == 2:
                raise workers_module.QueueCapacityUnavailable(
                    "injected task-spill pressure"
                )
            task_id = len(self.submitted)
            self.submitted.append(task_id)
            return task_id

        def collect_one(
            self,
            expected: set[int],
            *,
            timeout: float,
        ) -> None:
            assert expected == {0}
            assert timeout == trainer_module._QUEUE_CAPACITY_POLL_SECONDS
            # The worker consumed the first task descriptor during this poll,
            # but has not completed it.  The retry can therefore submit the
            # second task while the first remains active.
            return None

        def collect(
            self, expected: set[int]
        ) -> dict[int, dict[str, Any]]:
            self.collected_together = set(expected)
            return {
                task_id: _successful_result(task_id)
                for task_id in expected
            }

    monkeypatch.setattr(
        trainer_module,
        "drain_telemetry",
        lambda *_arguments, **_keywords: 0,
    )
    pool = ConsumptionPressurePool()
    coordinator = _scheduler_for_pool(pool)

    results = coordinator._run_tasks(
        "base",
        [{"sequence": 0}, {"sequence": 1}],
    )

    assert results == [{"sequence": 0}, {"sequence": 1}]
    assert pool.submit_attempts == 3
    assert pool.collected_together == {0, 1}


def test_scheduler_drains_result_that_blocks_the_next_task_spill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ResultPressurePool:
        def __init__(self) -> None:
            self.submit_attempts = 0
            self.submitted: list[int] = []
            self.drained_first = False

        def submit(self, _operation: str, _payload: dict[str, Any]) -> int:
            self.submit_attempts += 1
            if self.submit_attempts == 2 and not self.drained_first:
                raise workers_module.QueueCapacityUnavailable(
                    "result spill occupies the shared capacity"
                )
            task_id = len(self.submitted)
            self.submitted.append(task_id)
            return task_id

        def collect_one(
            self,
            expected: set[int],
            *,
            timeout: float,
        ) -> tuple[int, dict[str, Any]]:
            assert expected == {0}
            assert timeout == trainer_module._QUEUE_CAPACITY_POLL_SECONDS
            self.drained_first = True
            return 0, _successful_result(0)

        def collect(
            self, expected: set[int]
        ) -> dict[int, dict[str, Any]]:
            assert expected == {1}
            return {1: _successful_result(1)}

    monkeypatch.setattr(
        trainer_module,
        "drain_telemetry",
        lambda *_arguments, **_keywords: 0,
    )
    pool = ResultPressurePool()
    coordinator = _scheduler_for_pool(pool)

    results = coordinator._run_tasks(
        "base",
        [{"sequence": 0}, {"sequence": 1}],
    )

    assert results == [{"sequence": 0}, {"sequence": 1}]
    assert pool.submit_attempts == 3
    assert pool.drained_first is True


def test_real_two_worker_scheduler_rolls_over_shared_spill_capacity(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "rolling-two-worker-pool"
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    pool = WorkerPool(
        workers=2,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        queue_message_bytes=1024,
        active_data_buffer_bytes=16_384,
        telemetry_queue=telemetry,
        generation_nonce="1" * 32,
    ).start()
    operation = "unknown-" + ("q" * 800)
    payloads = [{"padding": "z" * 1500} for _ in range(2)]
    framed_task_sizes = [
        len(
            workers_module._compact_json(
                {
                    "schema_version": 1,
                    "task_id": task_id,
                    "operation": operation,
                    "payload": {
                        **payload,
                        "buffer_chunk_values": 1,
                    },
                }
            )
        )
        + 1
        for task_id, payload in enumerate(payloads)
    ]
    assert all(2048 < size <= 4096 for size in framed_task_sizes)
    monkeypatch.setattr(
        trainer_module,
        "drain_telemetry",
        lambda *_arguments, **_keywords: 0,
    )
    coordinator = _scheduler_for_pool(pool)
    try:
        with pytest.raises(trainer_module.TrainingError) as captured:
            coordinator._run_tasks(operation, payloads)
        detail = str(captured.value)
        assert "unknown worker operation" in detail
        assert "capacity is unavailable" not in detail
        assert pool._task_counter == 2
        occupied = pool.occupancy()
        assert occupied["queued_items"] == 0
        assert occupied["queued_bytes"] == 0
        assert occupied["spill_bytes"] == 0
        assert list(scratch.glob("queue-*.msg")) == []
    finally:
        pool.close()
        telemetry.close()
        telemetry.join_thread()
    assert not pool.registry_path.exists()
    assert not pool.starting_marker_path.exists()
    assert list(scratch.glob("exit-*.json")) == []
    assert list(scratch.glob("*.sock")) == []


def test_worker_pool_spills_large_task_and_result_descriptors(
    demo_workspace: Path,
) -> None:
    scratch = demo_workspace / "pool"
    registered_working = demo_workspace / "registered-working"
    registered_working.mkdir(mode=0o700)
    working_info = os.stat(registered_working, follow_symlinks=False)
    working_identity = (
        int(working_info.st_dev),
        int(working_info.st_ino),
    )
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    pool = WorkerPool(
        workers=1,
        run_scratch=scratch,
        queue_capacity_items=2,
        queue_capacity_bytes=16_384,
        queue_message_bytes=1024,
        active_data_buffer_bytes=32_768,
        telemetry_queue=telemetry,
        generation_nonce="c" * 32,
        spill_root=registered_working,
        expected_spill_root_identity=working_identity,
    ).start()
    assert pool._spill_root_identity == working_identity
    try:
        operation = "unknown-" + ("q" * 4096)
        task_id = pool.submit(operation, {"padding": "z" * 4096})
        result = pool.collect([task_id])[task_id]
        assert result["ok"] is False
        assert result["error_type"] == "ValueError"
        assert operation in result["error"]
        assert pool.occupancy() == {
            "queued_items": 0,
            "queued_bytes": 0,
            "spill_bytes": 0,
            "worker_buffer_bytes": 0,
            "active_data_bytes": 0,
            "peak_active_data_bytes": pool.occupancy()[
                "peak_active_data_bytes"
            ],
            "active_data_limit_bytes": 32_768,
            "active_tasks": 0,
        }
        assert list(scratch.glob("queue-*.msg")) == []
        assert list(registered_working.glob("queue-*.msg")) == []
    finally:
        pool.close()
        telemetry.close()
        telemetry.join_thread()


def test_start_rolls_back_ready_workers_if_registry_publish_fails(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = demo_workspace / "rollback"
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

    publish = workers_module._write_private_json

    def fail_registry(path: Path, *args: object, **kwargs: object) -> Any:
        if path.name == workers_module.WORKER_REGISTRY_NAME:
            raise OSError("injected registry publication failure")
        return publish(path, *args, **kwargs)

    monkeypatch.setattr(workers_module, "_write_private_json", fail_registry)
    try:
        with pytest.raises(OSError, match="injected registry"):
            pool.start()
        assert pool.records == []
        assert not pool.registry_path.exists()
        assert not pool.starting_marker_path.exists()
        assert list(scratch.glob("*.sock")) == []
        assert list(scratch.glob("exit-*.json")) == []
    finally:
        telemetry.close()
        telemetry.join_thread()


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"workers": 1, "queue_capacity_items": 3}, "2 \\* workers"),
        (
            {
                "workers": 1,
                "queue_capacity_items": 2,
                "queue_message_bytes": 4097,
            },
            "must not exceed queue_capacity_bytes",
        ),
    ],
)
def test_worker_pool_rejects_unsafe_direct_queue_settings(
    demo_workspace: Path,
    arguments: dict[str, int],
    match: str,
) -> None:
    context = multiprocessing.get_context("spawn")
    telemetry = context.Queue()
    values = {
        "workers": 1,
        "queue_capacity_items": 2,
        "queue_capacity_bytes": 4096,
        "queue_message_bytes": 2048,
        "active_data_buffer_bytes": 8192,
    }
    values.update(arguments)
    try:
        with pytest.raises(ValueError, match=match):
            WorkerPool(
                run_scratch=demo_workspace / "invalid",
                telemetry_queue=telemetry,
                generation_nonce="e" * 32,
                **values,
            )
    finally:
        telemetry.close()
        telemetry.join_thread()
