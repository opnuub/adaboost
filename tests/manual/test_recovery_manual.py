from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import textwrap
import time
from typing import Any

import pytest

import budoux_pipeline.workers as workers_module
from budoux_pipeline.checkpoint import (
    CheckpointIntegrityError,
    read_current_checkpoint,
)
from budoux_pipeline.workers import REGISTRY_SCHEMA, recover_registered_workers


pytestmark = pytest.mark.manual

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE = PROJECT_ROOT / "pipeline.py"
THREAD_ENVIRONMENT = (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _process_environment(workspace: Path, label: str) -> dict[str, str]:
    root = workspace / "process-environment" / label
    temporary = root / "tmp"
    cache = root / "cache"
    pycache = root / "pycache"
    jax_cache = root / "jax-cache"
    for path in (temporary, cache, pycache, jax_cache):
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
    environment = dict(os.environ)
    environment.update(
        {
            "JAX_COMPILATION_CACHE_DIR": str(jax_cache),
            "JAX_ENABLE_X64": "0",
            "JAX_PLATFORM_NAME": "cpu",
            "JAX_PLATFORMS": "cpu",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONPYCACHEPREFIX": str(pycache),
            "TEMP": str(temporary),
            "TMP": str(temporary),
            "TMPDIR": str(temporary),
            "XDG_CACHE_HOME": str(cache),
            "XLA_FLAGS": (
                "--xla_cpu_multi_thread_eigen=false "
                "intra_op_parallelism_threads=1"
            ),
        }
    )
    for key in THREAD_ENVIRONMENT:
        environment[key] = "1"
    return environment


def _write_source(path: Path) -> None:
    sentences = (
        "今日は▁良い▁天気ですね。",
        "明日も▁天気でしょう。",
        "昨日は▁気候が▁良かった。",
        "私は▁図書館で▁本を▁読みます。",
        "友達と▁駅前で▁待ち合わせます。",
        "朝には▁温かい▁お茶を▁飲みます。",
    )
    path.write_text(
        "\n".join(sentences * 24) + "\n",
        encoding="utf-8",
        errors="strict",
        newline="\n",
    )


def _write_config(
    path: Path,
    *,
    source: Path,
    run_dir: Path,
) -> None:
    document = {
        "schema_version": 1,
        "source": {
            "path": str(source),
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {
            "run_dir": str(run_dir),
            "model_scale": 1000,
        },
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 0,
            "encoded_chunk_bytes": 4096,
            "max_record_bytes": 1024,
        },
        "training": {
            # Leave a substantial interruption window after the first durable
            # compiled round has proved that worker execution really began.
            "rounds": 32,
            "checkpoint_every_rounds": 1,
        },
        "resources": {
            "workers": 2,
            "shard_target_bytes": 4096,
            "feature_block_size": 32,
            "active_data_buffer_bytes": 4 * 1024 * 1024,
            "queue_capacity_items": 4,
            "queue_message_bytes": 1024,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 2 * 1024**3,
            "retained_artifact_cap_bytes": 1024**3,
            "minimum_free_disk_bytes": 1,
        },
    }
    path.write_bytes(_canonical_json(document))


def _public_command(
    workspace: Path,
    label: str,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PIPELINE), *arguments],
        cwd=PROJECT_ROOT,
        env=_process_environment(workspace, label),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=False,
        timeout=300,
    )


def _assert_success(
    completed: subprocess.CompletedProcess[str],
    command: str,
) -> None:
    assert completed.returncode == 0, (
        f"{command} exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def _wait_for_registry(
    process: subprocess.Popen[str],
    registry_path: Path,
) -> dict[str, Any]:
    working_registry_path = registry_path.with_name("working-registry.json")
    run_dir = registry_path.parent.parent
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            pytest.fail(
                "training exited before worker registration\n"
                f"exit: {process.returncode}\n"
                f"stdout:\n{stdout}\n"
                f"stderr:\n{stderr}"
            )
        try:
            registry = json.loads(registry_path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.01)
            continue
        workers = registry.get("workers")
        try:
            working_registry = json.loads(
                working_registry_path.read_bytes()
            )
        except (FileNotFoundError, json.JSONDecodeError):
            working_registry = {}
        active_directories = working_registry.get("directories")
        registry_ready = (
            registry.get("schema_version") == REGISTRY_SCHEMA
            and isinstance(workers, list)
            and len(workers) == 2
            and all(Path(entry["socket_path"]).exists() for entry in workers)
            and isinstance(active_directories, list)
            and any(
                str(entry.get("path", "")).startswith(
                    "scratch/working-session-"
                )
                for entry in active_directories
                if isinstance(entry, dict)
            )
        )
        compiled_round_complete = False
        if registry_ready:
            try:
                checkpoint = read_current_checkpoint(
                    run_dir,
                    weight_buffer_bytes=4096,
                )
            except (
                CheckpointIntegrityError,
                FileNotFoundError,
                KeyError,
                OSError,
                ValueError,
            ):
                checkpoint = None
            compiled_round_complete = (
                checkpoint is not None
                and checkpoint.last_completed_round >= 1
            )
        if registry_ready and compiled_round_complete:
            # The checkpoint validation includes its event prefix and weight
            # shards.  Round zero is deliberately excluded: round one proves a
            # worker task reached compiled training work before disruption.
            assert process.poll() is None
            return registry
        time.sleep(0.01)
    raise AssertionError(
        "worker registry did not remain live through one compiled round"
    )


def _read_socket_line(client: socket.socket) -> bytes:
    value = b""
    while not value.endswith(b"\n") and len(value) <= 4096:
        block = client.recv(4096)
        if not block:
            break
        value += block
    return value


def _authenticate_worker(entry: dict[str, Any]) -> int:
    worker_id = int(entry["worker_id"])
    pid = int(entry["pid"])
    socket_path = Path(entry["socket_path"])
    challenge = hashlib.sha256(
        f"manual-worker-termination:{worker_id}:{pid}".encode("ascii")
    ).digest()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(2.0)
        workers_module._connect_relative(client, socket_path)
        client.sendall(
            _canonical_json({"challenge": challenge.hex()}) + b"\n"
        )
        response = json.loads(_read_socket_line(client))
    expected = hmac.new(
        bytes.fromhex(str(entry["secret_hex"])),
        challenge,
        hashlib.sha256,
    ).hexdigest()
    assert hmac.compare_digest(
        str(response.get("hmac_sha256", "")),
        expected,
    ), "registered worker did not authenticate before termination"
    return pid


def _artifact_identity(run_dir: Path) -> dict[str, object]:
    current = (run_dir / "checkpoints" / "CURRENT").read_text(
        encoding="ascii"
    ).strip()
    manifest = json.loads(
        (run_dir / "checkpoints" / current / "MANIFEST.json").read_bytes()
    )
    return {
        "event_bytes": (
            run_dir / "events" / "logical.frames"
        ).read_bytes(),
        "final_weight_hashes": tuple(
            str(shard["sha256"])
            for shard in manifest["weight_shards"]
        ),
        "model_bytes": (run_dir / "model.json").read_bytes(),
    }


def test_worker_exits_after_abrupt_parent_pipe_close(
    demo_workspace: Path,
) -> None:
    """A coordinator exit must not leave a worker survivor behind."""

    # Keep the owned test endpoint below Darwin's sockaddr_un byte limit.
    scratch = demo_workspace / "p"
    script = textwrap.dedent(
        """
        import multiprocessing
        import os
        from pathlib import Path
        import sys
        import time

        from budoux_pipeline.workers import WorkerPool

        scratch = Path(sys.argv[1])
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
            generation_nonce="c" * 32,
            expected_scratch_identity=expected_scratch_identity,
        ).start()
        endpoint = pool.records[0].socket_path
        deadline = time.monotonic() + 8.0
        while not endpoint.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not endpoint.exists():
            raise SystemExit(9)
        os._exit(0)
        """
    )
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", script, str(scratch)],
        cwd=PROJECT_ROOT,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=20,
    )
    assert completed.returncode == 0

    registry = scratch / "worker-registry.json"
    assert registry.is_file()
    value = json.loads(registry.read_text(encoding="utf-8"))
    scratch_info = os.stat(scratch, follow_symlinks=False)
    expected_scratch_identity = (
        int(scratch_info.st_dev),
        int(scratch_info.st_ino),
    )
    endpoint = Path(value["workers"][0]["socket_path"])
    deadline = time.monotonic() + 12.0
    while endpoint.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    exited_on_parent_eof = not endpoint.exists()

    # This is also the safe cleanup path if the assertion is about to fail:
    # authenticate the recorded endpoint rather than signalling its PID.
    recovery = recover_registered_workers(
        registry,
        expected_scratch_identity=expected_scratch_identity,
    )

    assert exited_on_parent_eof
    assert recovery == {"schema_version": 1, "registered": 1, "stopped": 0}


@pytest.mark.parametrize("termination", ("coordinator", "worker"))
def test_public_resume_after_process_termination_matches_uninterrupted_run(
    demo_workspace: Path,
    termination: str,
) -> None:
    """Public resume must reproduce the uninterrupted logical artifacts."""

    source = demo_workspace / "s.txt"
    _write_source(source)
    baseline_run = demo_workspace / "b"
    disrupted_run = demo_workspace / "d"
    baseline_config = demo_workspace / "baseline.json"
    disrupted_config = demo_workspace / "disrupted.json"
    _write_config(
        baseline_config,
        source=source,
        run_dir=baseline_run,
    )
    _write_config(
        disrupted_config,
        source=source,
        run_dir=disrupted_run,
    )

    baseline = _public_command(
        demo_workspace,
        f"{termination}-baseline",
        "train",
        "--config",
        str(baseline_config),
    )
    _assert_success(baseline, "uninterrupted public train")
    expected = _artifact_identity(baseline_run)

    registry_path = disrupted_run / "scratch" / "worker-registry.json"
    process = subprocess.Popen(
        [
            sys.executable,
            str(PIPELINE),
            "train",
            "--config",
            str(disrupted_config),
        ],
        cwd=PROJECT_ROOT,
        env=_process_environment(
            demo_workspace,
            f"{termination}-disrupted-train",
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="strict",
    )
    try:
        registry = _wait_for_registry(process, registry_path)
        assert process.poll() is None
        if termination == "coordinator":
            # Popen owns this exact process handle; no recorded PID is used.
            process.kill()
        else:
            # Authenticate the live recovery endpoint immediately before the
            # deliberate signal so a registry PID alone is never trusted.
            worker_pid = _authenticate_worker(registry["workers"][0])
            assert process.poll() is None
            os.kill(worker_pid, signal.SIGKILL)
        try:
            stdout, stderr = process.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate(timeout=20)
            pytest.fail(
                f"{termination} disruption did not stop training\n"
                f"stdout:\n{stdout}\n"
                f"stderr:\n{stderr}"
            )
        assert process.returncode not in (None, 0), (
            f"{termination} disruption unexpectedly exited cleanly\n"
            f"stdout:\n{stdout}\n"
            f"stderr:\n{stderr}"
        )
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=20)
        if registry_path.exists():
            recover_registered_workers(registry_path)
        raise

    resumed = _public_command(
        demo_workspace,
        f"{termination}-resume",
        "resume",
        "--run-dir",
        str(disrupted_run),
    )
    try:
        _assert_success(resumed, "public resume after process termination")
        assert _artifact_identity(disrupted_run) == expected
    finally:
        # Safe failure cleanup remains authenticated and socket-based.
        if registry_path.exists():
            recover_registered_workers(registry_path)
