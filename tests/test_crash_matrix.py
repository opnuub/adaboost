from __future__ import annotations

import errno
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import struct
from typing import Any

import pytest

import budoux_pipeline.checkpoint as checkpoint_module
import budoux_pipeline.events as events_module
import budoux_pipeline.trainer_worker as trainer_worker
import budoux_pipeline.workers as workers_module
from budoux_pipeline.checkpoint import (
    NULL_HASH,
    CheckpointIntegrityError,
    CheckpointState,
    checkpoint_name,
    commit_checkpoint,
    recover_checkpoint_for_resume,
    validate_weight_file,
)
from budoux_pipeline.config import ResolvedConfig, load_config
from budoux_pipeline.encoding import scan_source
from budoux_pipeline.events import (
    EventLog,
    ZERO_HASH,
    canonical_event_frame,
    make_event_payload,
)
from budoux_pipeline.numerics import f32_hex_le
from budoux_pipeline.prepare import prepare_run
from budoux_pipeline.storage import (
    GroupRecord,
    build_shards,
    iter_rows_with_weights,
    write_group_file,
)
from budoux_pipeline.trainer import TrainingResult, run_training


F32 = struct.Struct("<f")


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


def _weight(
    path: Path, values: tuple[float, ...] = (0.25, 0.75)
) -> dict[str, Any]:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_bytes(b"".join(F32.pack(value) for value in values))
    return validate_weight_file(path, len(values))


def _commit(
    run_dir: Path,
    source: Path,
    identity: dict[str, Any],
    *,
    generation: int,
    parent_hash: str,
    expected_current_hash: str,
    weight_buffer_bytes: int = 1024 * 1024,
) -> CheckpointState:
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
        event_prefix_offset=0 if generation == 0 else generation,
        final_frame_hash=(
            ZERO_HASH if generation == 0 else f"{generation:064x}"
        ),
        weights=[(source, identity)],
        diagnostics={},
        weight_buffer_bytes=weight_buffer_bytes,
    )


def _checkpoint_parent(
    workspace: Path,
) -> tuple[Path, Path, dict[str, Any], CheckpointState]:
    run_dir = workspace / "checkpoint-boundaries"
    run_dir.mkdir(mode=0o700, parents=True)
    source = run_dir / "scratch" / "weights.f32"
    identity = _weight(source)
    parent = _commit(
        run_dir,
        source,
        identity,
        generation=0,
        parent_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
    )
    return run_dir, source, identity, parent


def test_event_fsync_enospc_complete_suffix_resumes_byte_exactly(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline_path = demo_workspace / "baseline-events" / "logical.frames"
    baseline = EventLog(baseline_path)
    baseline_first = baseline.append(_event(1))
    baseline_second_payload = _event(
        2, previous=baseline_first.last_hash, feature_id=1
    )
    baseline_second = baseline.append(baseline_second_payload)
    baseline_third_payload = _event(
        3, previous=baseline_second.last_hash, feature_id=2
    )
    baseline_final = baseline.append(baseline_third_payload)
    expected_bytes = baseline_path.read_bytes()

    resumed_path = demo_workspace / "resumed-events" / "logical.frames"
    resumed = EventLog(resumed_path)
    committed = resumed.append(_event(1))
    real_fsync = os.fsync
    injected = False

    def fail_event_fsync(descriptor: int) -> None:
        nonlocal injected
        descriptor_info = os.fstat(descriptor)
        path_info = os.stat(resumed_path)
        if (
            not injected
            and descriptor_info.st_dev == path_info.st_dev
            and descriptor_info.st_ino == path_info.st_ino
        ):
            injected = True
            raise OSError(errno.ENOSPC, "deterministic event fsync boundary")
        real_fsync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(events_module.os, "fsync", fail_event_fsync)
        with pytest.raises(OSError) as raised:
            resumed.append(
                _event(2, previous=committed.last_hash, feature_id=1)
            )

    assert raised.value.errno == errno.ENOSPC
    assert injected
    complete_suffix = canonical_event_frame(
        _event(2, previous=committed.last_hash, feature_id=1)
    )
    assert resumed_path.read_bytes().endswith(complete_suffix)

    recovered = EventLog(resumed_path).truncate(committed.offset)
    assert recovered == committed
    second = EventLog(resumed_path).append(baseline_second_payload)
    assert second == baseline_second
    final = EventLog(resumed_path).append(baseline_third_payload)

    assert final == baseline_final
    assert resumed_path.read_bytes() == expected_bytes


class _FaultingWriter:
    def __init__(self, stream: Any, mode: str) -> None:
        self._stream = stream
        self._mode = mode
        self._failed = False

    def __enter__(self) -> "_FaultingWriter":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> None:
        del exception_type, exception, traceback
        self._stream.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def write(self, data: bytes | bytearray | memoryview) -> int:
        if self._failed:
            return self._stream.write(data)
        self._failed = True
        partial = bytes(data[: max(1, len(data) // 2)])
        written = self._stream.write(partial)
        if self._mode == "enospc":
            raise OSError(errno.ENOSPC, "deterministic worker output boundary")
        return written


def _worker_fixture(
    workspace: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    groups = [
        GroupRecord(1, 1, 1, 0, (0,)),
        GroupRecord(-1, 1, 1, 1, (1,)),
        GroupRecord(2, 1, 2, 2, (0, 1)),
        GroupRecord(-2, 1, 2, 3, (0,)),
    ]
    grouped = write_group_file(groups, workspace / "groups.bin")
    built = build_shards(
        grouped.path,
        workspace / "prepared-shards",
        feature_count=2,
        shard_target_bytes=4096,
        posting_sort_memory_bytes=128,
    )
    assert len(built.shards) == 1
    shard = built.shards[0]
    scratch = workspace / "round-scratch"
    (scratch / "staged").mkdir(mode=0o700, parents=True)
    (scratch / "weights").mkdir(mode=0o700)
    current = scratch / "current.f32"
    current.write_bytes(
        b"".join(
            struct.pack("<I", row.initial_weight_bits)
            for row in iter_rows_with_weights(shard.rows_path)
        )
    )
    stage_payload = {
        "rows_path": shard.rows_path,
        "postings_path": shard.postings_path,
        "posting_index_path": shard.posting_index_path,
        "weights_path": str(current),
        "row_count": shard.row_count,
        "selected_feature_id": 0,
        "polarity": True,
        "amount_f32_le": f32_hex_le(0.5),
        "output_path": str(scratch / "staged" / "candidate.f32"),
        "scratch_root": str(scratch),
    }
    normalize_payload = {
        "staged_path": stage_payload["output_path"],
        "row_count": shard.row_count,
        "normalization_factor_f32_le": f32_hex_le(1.0),
        "output_path": str(scratch / "weights" / "candidate.f32"),
        "scratch_root": str(scratch),
    }
    return stage_payload, normalize_payload, scratch


def _fault_tracked_writer(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    real_write = trainer_worker._TrackedWriter.write
    failed = False

    def write_with_fault(
        writer: Any,
        data: bytes | bytearray | memoryview,
    ) -> int:
        nonlocal failed
        if failed:
            return real_write(writer, data)
        failed = True
        partial = bytes(data[: max(1, len(data) // 2)])
        written = real_write(writer, partial)
        if mode == "enospc":
            raise OSError(
                errno.ENOSPC,
                "deterministic worker output boundary",
            )
        return written

    monkeypatch.setattr(
        trainer_worker._TrackedWriter,
        "write",
        write_with_fault,
    )


@pytest.mark.parametrize("operation", ("stage_update", "normalize"))
@pytest.mark.parametrize("failure", ("short", "enospc"))
def test_weight_stage_and_normalization_partial_outputs_are_recomputable(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    failure: str,
) -> None:
    stage_payload, normalize_payload, scratch = _worker_fixture(
        demo_workspace / f"{operation}-{failure}"
    )
    if operation == "normalize":
        staged = trainer_worker.handle_task("stage_update", stage_payload)
        normalize_payload["normalization_factor_f32_le"] = staged[
            "local_normalization_f32_le"
        ]
        payload = normalize_payload
    else:
        payload = stage_payload

    fault_path = Path(payload["output_path"])
    expected_path = fault_path.with_name("expected.f32")
    expected_payload = dict(payload)
    expected_payload["output_path"] = str(expected_path)
    expected = trainer_worker.handle_task(operation, expected_payload)
    expected_bytes = expected_path.read_bytes()

    with monkeypatch.context() as patch:
        _fault_tracked_writer(patch, failure)
        if failure == "enospc":
            expected_error: type[BaseException] = OSError
            match = "deterministic worker output boundary"
        else:
            expected_error = OSError
            match = "short float32 write"
        with pytest.raises(expected_error, match=match) as raised:
            trainer_worker.handle_task(operation, payload)

    if failure == "enospc":
        assert isinstance(raised.value, OSError)
        assert raised.value.errno == errno.ENOSPC
    assert 0 < fault_path.stat().st_size < len(expected_bytes)

    # This exact file belongs to the failed round's private scratch tree.
    # Removing it models the coordinator's marker-validated round cleanup.
    fault_path.unlink()
    recovered = trainer_worker.handle_task(operation, payload)

    assert fault_path.read_bytes() == expected_bytes
    assert recovered["sha256"] == expected["sha256"]
    assert hashlib.sha256(expected_bytes).hexdigest() == expected["sha256"]
    assert not any(
        child.name.startswith(".")
        for child in (scratch / fault_path.parent.name).iterdir()
    )


def test_completed_worker_output_is_recomputable_when_result_publication_fails(
    demo_workspace: Path,
) -> None:
    stage_payload, _, scratch = _worker_fixture(
        demo_workspace / "worker-result-publication"
    )
    completed = trainer_worker.handle_task("stage_update", stage_payload)
    output = Path(stage_payload["output_path"])
    expected_bytes = output.read_bytes()
    result = {
        "schema_version": 1,
        "task_id": 7,
        "worker_id": 0,
        "ok": True,
        "value": completed,
    }

    class RejectingResultQueue:
        calls = 0

        def put(self, frame: bytes, timeout: float) -> None:
            del timeout
            self.calls += 1
            assert isinstance(frame, bytes)
            raise OSError(
                errno.ENOSPC,
                "deterministic worker-result publication boundary",
            )

    destination = RejectingResultQueue()
    context = multiprocessing.get_context("spawn")
    budget = workers_module._SharedQueueBudget(
        context,
        workers=1,
        queue_capacity_items=2,
        queue_capacity_bytes=4096,
        active_data_buffer_bytes=8192,
    )

    with pytest.raises(
        OSError,
        match="deterministic worker-result publication boundary",
    ) as raised:
        workers_module._enqueue_message(
            destination,
            result,
            direction="result",
            run_scratch=scratch,
            generation_nonce="d" * 32,
            queue_message_bytes=4096,
            budget=budget,
            cancelled=lambda: False,
        )

    assert raised.value.errno == errno.ENOSPC
    assert destination.calls == 1
    assert output.read_bytes() == expected_bytes
    assert hashlib.sha256(expected_bytes).hexdigest() == completed["sha256"]
    occupancy = budget.snapshot()
    assert occupancy["queued_items"] == 0
    assert occupancy["queued_bytes"] == 0
    assert occupancy["spill_bytes"] == 0

    # A result that never reached the coordinator does not make this private
    # round output durable.  Marker-validated round cleanup discards it, and a
    # retry must reproduce the exact descriptor and bytes.
    output.unlink()
    recovered = trainer_worker.handle_task("stage_update", stage_payload)

    assert output.read_bytes() == expected_bytes
    assert {
        key: value
        for key, value in recovered.items()
        if key != "operational_identity"
    } == {
        key: value
        for key, value in completed.items()
        if key != "operational_identity"
    }
    assert recovered["operational_identity"]["size"] == len(expected_bytes)


def _inject_checkpoint_boundary(
    patch: pytest.MonkeyPatch,
    boundary: str,
    final: Path,
) -> None:
    if boundary == "weight_hash":
        source = final.parent.parent / "scratch" / "weights.f32"
        source_info = os.stat(source)
        real_read = checkpoint_module.os.read
        source_reads = 0

        def force_copy(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise OSError(errno.EXDEV, "deterministic cross-device copy")

        def fail_during_hash(descriptor: int, size: int) -> bytes:
            nonlocal source_reads
            descriptor_info = os.fstat(descriptor)
            if (
                descriptor_info.st_dev == source_info.st_dev
                and descriptor_info.st_ino == source_info.st_ino
            ):
                source_reads += 1
                if source_reads == 2:
                    raise OSError(
                        errno.ENOSPC,
                        "deterministic checkpoint weight hashing boundary",
                    )
            return real_read(descriptor, size)

        patch.setattr(checkpoint_module.os, "link", force_copy)
        patch.setattr(checkpoint_module.os, "read", fail_during_hash)
        return
    if boundary == "shard_identity":
        real = checkpoint_module._link_checkpoint_weights

        def fail_after_shards(*args: Any, **kwargs: Any) -> Any:
            real(*args, **kwargs)
            raise OSError(errno.ENOSPC, "deterministic shard identity boundary")

        patch.setattr(
            checkpoint_module, "_link_checkpoint_weights", fail_after_shards
        )
        return
    if boundary == "manifest":
        real = checkpoint_module._write_new_file

        def fail_after_manifest(path: Path, data: bytes, mode: int = 0o600) -> None:
            real(path, data, mode)
            if path.name == "MANIFEST.json":
                raise OSError(
                    errno.ENOSPC, "deterministic manifest publication boundary"
                )

        patch.setattr(checkpoint_module, "_write_new_file", fail_after_manifest)
        return
    if boundary in {"directory_before", "directory_after"}:
        real = checkpoint_module.rename_noreplace

        def fail_directory(
            source: Any,
            destination: Any,
            **kwargs: Any,
        ) -> Any:
            if Path(destination) == final:
                if boundary == "directory_after":
                    real(source, destination, **kwargs)
                raise OSError(
                    errno.ENOSPC, "deterministic checkpoint directory boundary"
                )
            return real(source, destination, **kwargs)

        patch.setattr(
            checkpoint_module,
            "rename_noreplace",
            fail_directory,
        )
        return
    if boundary in {"current_before", "current_after"}:
        real = os.replace
        current = final.parent / "CURRENT"

        def fail_current(source: Any, destination: Any, *args: Any, **kwargs: Any) -> Any:
            if (
                Path(destination) == current
                or (
                    Path(destination).name == current.name
                    and kwargs.get("dst_dir_fd") is not None
                )
            ):
                if boundary == "current_after":
                    real(source, destination, *args, **kwargs)
                raise OSError(
                    errno.ENOSPC, "deterministic CURRENT replacement boundary"
                )
            return real(source, destination, *args, **kwargs)

        patch.setattr(checkpoint_module.os, "replace", fail_current)
        return
    raise AssertionError(f"unknown boundary {boundary}")


@pytest.mark.parametrize(
    ("boundary", "expected_generation"),
    (
        ("weight_hash", 0),
        ("shard_identity", 0),
        ("manifest", 0),
        ("directory_before", 0),
        ("directory_after", 1),
        ("current_before", 1),
        ("current_after", 1),
    ),
)
def test_checkpoint_enospc_boundary_recovers_newest_fully_durable_generation(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    expected_generation: int,
) -> None:
    run_dir, source, identity, parent = _checkpoint_parent(
        demo_workspace / boundary
    )
    final = run_dir / "checkpoints" / checkpoint_name(1)
    with monkeypatch.context() as patch:
        _inject_checkpoint_boundary(patch, boundary, final)
        with pytest.raises(OSError) as raised:
            _commit(
                run_dir,
                source,
                identity,
                generation=1,
                parent_hash=parent.manifest_hash,
                expected_current_hash=parent.manifest_hash,
                weight_buffer_bytes=(
                    4 if boundary == "weight_hash" else 1024 * 1024
                ),
            )

    assert raised.value.errno == errno.ENOSPC
    if boundary == "weight_hash":
        assert "checkpoint weight hashing boundary" in str(raised.value)
    recovered = recover_checkpoint_for_resume(run_dir)
    assert recovered is not None
    assert recovered.generation == expected_generation
    assert (run_dir / "checkpoints" / "CURRENT").read_text(
        encoding="ascii"
    ) == recovered.directory.name + "\n"
    assert not any(
        child.name.startswith(".checkpoint-stage-")
        or child.name.startswith(".CURRENT.tmp-")
        for child in (run_dir / "checkpoints").iterdir()
    )


def test_recovery_removes_only_safe_recognizable_current_temporary(
    demo_workspace: Path,
) -> None:
    run_dir, _, _, parent = _checkpoint_parent(demo_workspace / "current-temp")
    temporary = run_dir / "checkpoints" / (".CURRENT.tmp-" + "a" * 24)
    temporary.write_bytes(
        (checkpoint_name(parent.generation) + "\n").encode("ascii")
    )

    recovered = recover_checkpoint_for_resume(run_dir)

    assert recovered is not None
    assert recovered.manifest_hash == parent.manifest_hash
    assert not temporary.exists()


def test_recovery_refuses_symlinked_current_temporary_without_touching_target(
    demo_workspace: Path,
) -> None:
    run_dir, _, _, _ = _checkpoint_parent(
        demo_workspace / "unsafe-current-temp"
    )
    external = demo_workspace / "must-survive-current-temp"
    external.write_bytes(b"sentinel")
    temporary = run_dir / "checkpoints" / (".CURRENT.tmp-" + "b" * 24)
    temporary.symlink_to(external)

    with pytest.raises(
        CheckpointIntegrityError,
        match="unsafe temporary checkpoint pointer",
    ):
        recover_checkpoint_for_resume(run_dir)

    assert external.read_bytes() == b"sentinel"
    assert temporary.is_symlink()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _training_document(run_name: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source": {
            "path": "source.txt",
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {"run_dir": run_name, "model_scale": 1000},
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 0,
            "encoded_chunk_bytes": 4096,
            "max_record_bytes": 1024,
        },
        "training": {"rounds": 2, "checkpoint_every_rounds": 1},
        "resources": {
            "workers": 1,
            "shard_target_bytes": 4096,
            "feature_block_size": 64,
            "active_data_buffer_bytes": 32768,
            "queue_capacity_items": 2,
            "queue_message_bytes": 4096,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 4 * 1024**3,
            "retained_artifact_cap_bytes": 32 * 1024**2,
            "minimum_free_disk_bytes": 1,
        },
    }


def _prepare_training_run(
    workspace: Path,
    run_name: str,
) -> tuple[ResolvedConfig, Path, dict[str, Any], dict[str, Any], str]:
    config_path = workspace / f"{run_name}.json"
    config_path.write_bytes(_canonical_json(_training_document(run_name)))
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
        scan_source(config.source_path),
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


def _final_weight_hashes(result: TrainingResult) -> list[str]:
    return [
        str(item["sha256"])
        for item in result.checkpoint.manifest["weight_shards"]
    ]


def test_full_training_event_fsync_crash_resume_matches_uninterrupted_artifacts(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = demo_workspace / "source.txt"
    source.write_text(
        "今日は▁良い天気。\n"
        "明日は▁悪い天気。\n"
        "東京で▁遊ぶ。\n"
        "大阪へ▁行く。\n",
        encoding="utf-8",
        newline="",
    )
    baseline_args = _prepare_training_run(demo_workspace, "baseline-run")
    resumed_args = _prepare_training_run(demo_workspace, "resumed-run")
    baseline = run_training(*baseline_args, resume=False)

    resumed_event_path = resumed_args[1] / "events" / "logical.frames"
    real_fsync = os.fsync
    event_fsync_count = 0

    def fail_second_event_fsync(descriptor: int) -> None:
        nonlocal event_fsync_count
        try:
            descriptor_info = os.fstat(descriptor)
            path_info = os.stat(resumed_event_path)
        except FileNotFoundError:
            real_fsync(descriptor)
            return
        if (
            descriptor_info.st_dev == path_info.st_dev
            and descriptor_info.st_ino == path_info.st_ino
        ):
            event_fsync_count += 1
            if event_fsync_count == 2:
                raise OSError(
                    errno.ENOSPC,
                    "deterministic full-training event fsync boundary",
                )
        real_fsync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(events_module.os, "fsync", fail_second_event_fsync)
        with pytest.raises(OSError) as raised:
            run_training(*resumed_args, resume=False)

    assert raised.value.errno == errno.ENOSPC
    assert event_fsync_count == 2
    failed_prefix = EventLog(resumed_event_path).verify()
    assert failed_prefix.count == 2
    checkpoint_after_failure = recover_checkpoint_for_resume(resumed_args[1])
    assert checkpoint_after_failure is not None
    assert checkpoint_after_failure.last_completed_round == 1

    resumed = run_training(*resumed_args, resume=True)

    assert resumed.event_state == baseline.event_state
    assert resumed_event_path.read_bytes() == (
        baseline_args[1] / "events" / "logical.frames"
    ).read_bytes()
    assert _final_weight_hashes(resumed) == _final_weight_hashes(baseline)
    assert (resumed_args[1] / "weights.txt").read_bytes() == (
        baseline_args[1] / "weights.txt"
    ).read_bytes()
    assert (resumed_args[1] / "model.json").read_bytes() == (
        baseline_args[1] / "model.json"
    ).read_bytes()
