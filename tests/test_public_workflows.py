from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

from budoux_pipeline.feature_contracts import (
    INVALID_CONTEXT,
    get_cjk_radid_features,
)
from budoux_pipeline.records import serialize_record


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIPELINE = PROJECT_ROOT / "pipeline.py"
PUBLIC_COMMANDS = ("train", "resume", "verify", "benchmark")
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
    """Return an explicit, task-owned environment for a public subprocess."""

    root = workspace / "process-environment" / label
    temporary = root / "tmp"
    cache = root / "cache"
    pycache = root / "pycache"
    pytest_cache = root / "pytest-cache"
    pytest_temp = root / "pytest-temp"
    jax_cache = root / "jax-cache"
    for path in (
        temporary,
        cache,
        pycache,
        pytest_cache,
        pytest_temp,
        jax_cache,
    ):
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
            "PYTEST_ADDOPTS": (
                f"-o cache_dir={pytest_cache} --basetemp={pytest_temp}"
            ),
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


def _public_command(
    workspace: Path,
    label: str,
    *arguments: str,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [sys.executable, str(PIPELINE), *arguments],
        cwd=PROJECT_ROOT,
        env=_process_environment(workspace, label),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="strict",
        timeout=timeout,
        check=False,
    )
    return completed


def _assert_success(
    completed: subprocess.CompletedProcess[str], command: str
) -> None:
    assert completed.returncode == 0, (
        f"{command} exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def _write_dummy_source(path: Path) -> None:
    # This deterministic generated corpus contains common and rare contexts,
    # both boundary labels, and enough rows to exercise sharding.
    sentences = (
        "今日は▁良い▁天気ですね。",
        "明日も▁天気でしょう。",
        "昨日は▁気候が▁良かった。",
        "私は▁図書館で▁本を▁読みます。",
        "友達と▁駅前で▁待ち合わせます。",
        "朝には▁温かい▁お茶を▁飲みます。",
    )
    path.write_text(
        "\n".join((*sentences, *sentences, *sentences)) + "\n",
        encoding="utf-8",
        errors="strict",
        newline="\n",
    )


def _write_config(
    path: Path,
    *,
    source: Path,
    run_dir: Path,
    workers: int,
    rounds: int,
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
            "rounds": rounds,
            "checkpoint_every_rounds": 1,
        },
        "resources": {
            "workers": workers,
            "shard_target_bytes": 1024,
            "feature_block_size": 32,
            "active_data_buffer_bytes": 1024 * 1024,
            # This must remain valid after benchmark derives the one-worker
            # child while replacing only resources.workers.
            "queue_capacity_items": 2,
            "queue_message_bytes": 1024,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 2 * 1024**3,
            "retained_artifact_cap_bytes": 1024**3,
            "minimum_free_disk_bytes": 1,
        },
    }
    path.write_bytes(_canonical_json(document))


def _write_cjk_encoded_source(path: Path) -> None:
    contexts = (
        (INVALID_CONTEXT, INVALID_CONTEXT, "噉", "就", "失", "業"),
        (INVALID_CONTEXT, "噉", "就", "失", "業", INVALID_CONTEXT),
        ("噉", "就", "失", "業", "人", "才"),
        ("就", "失", "業", "人", "才", INVALID_CONTEXT),
    )
    path.write_bytes(
        b"".join(
            serialize_record(
                1 if index % 2 == 0 else -1,
                get_cjk_radid_features(context),
            )
            for index, context in enumerate(contexts)
        )
    )


def _write_v2_encoded_config(
    path: Path,
    *,
    source: Path,
    run_dir: Path,
    rounds: int,
) -> None:
    document = {
        "schema_version": 2,
        "source": {
            "path": str(source),
            "kind": "encoded_tsv",
            "encoding": "utf-8",
            "label_scale": 1,
            "feature_contract": "cjk_radid_u16_v1",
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
            "rounds": rounds,
            "checkpoint_every_rounds": 1,
        },
        "resources": {
            "workers": 2,
            "shard_target_bytes": 1024,
            "feature_block_size": 32,
            "active_data_buffer_bytes": 1024 * 1024,
            "queue_capacity_items": 2,
            "queue_message_bytes": 1024,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 2 * 1024**3,
            "retained_artifact_cap_bytes": 1024**3,
            "minimum_free_disk_bytes": 1,
        },
    }
    path.write_bytes(_canonical_json(document))


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    assert isinstance(value, dict)
    return value


def _hash_files(paths: Iterable[Path], root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(paths)
    }


def _durable_training_identity(run_dir: Path) -> dict[str, str]:
    paths = [
        run_dir / "RUN.json",
        run_dir / "events" / "logical.frames",
        run_dir / "checkpoints" / "CURRENT",
        run_dir / "weights.txt",
        run_dir / "model.json",
    ]
    paths.extend(
        path
        for path in (run_dir / "checkpoints").rglob("*")
        if path.is_file()
    )
    paths.extend((run_dir / "reports").glob("audit-round-*.json"))
    return _hash_files(set(paths), run_dir)


def test_public_launcher_exposes_exactly_the_four_documented_commands(
    demo_workspace: Path,
) -> None:
    top_level = _public_command(demo_workspace, "top-level-help", "--help")
    _assert_success(top_level, "pipeline.py --help")
    command_set = re.search(r"\{([^{}]+)\}", top_level.stdout)
    assert command_set is not None
    assert tuple(command_set.group(1).split(",")) == PUBLIC_COMMANDS

    expected_options = {
        "train": "--config",
        "resume": "--run-dir",
        "verify": "--run-dir",
        "benchmark": "--config",
    }
    for command, required_option in expected_options.items():
        help_result = _public_command(
            demo_workspace,
            f"{command}-help",
            command,
            "--help",
        )
        _assert_success(help_result, f"pipeline.py {command} --help")
        assert required_option in help_result.stdout
        for forbidden in (
            "--profile",
            "--managed",
            "--reference",
            "--one-shard",
            "--production",
            "--crash-inject",
        ):
            assert forbidden not in help_result.stdout

    unknown = _public_command(
        demo_workspace,
        "unknown-command",
        "profile",
    )
    assert unknown.returncode == 2
    assert "invalid choice" in unknown.stderr


def test_public_train_verify_resume_and_benchmark_workflow(
    demo_workspace: Path,
) -> None:
    source = demo_workspace / "generated-dummy-source.txt"
    _write_dummy_source(source)

    training_run = demo_workspace / "public-training-run"
    training_config = demo_workspace / "training-config.json"
    _write_config(
        training_config,
        source=source,
        run_dir=training_run,
        workers=2,
        rounds=2,
    )

    trained = _public_command(
        demo_workspace,
        "train",
        "train",
        "--config",
        str(training_config),
    )
    _assert_success(trained, "pipeline.py train --config")
    assert "PermissionError" not in trained.stderr
    assert not (
        training_run / "scratch" / "jax-compilation-cache"
    ).exists()
    assert training_run.is_dir()
    for relative in (
        "RUN.json",
        "events/logical.frames",
        "checkpoints/CURRENT",
        "reports/training-report.json",
        "weights.txt",
        "model.json",
    ):
        assert (training_run / relative).is_file()

    run_manifest = _read_json(training_run / "RUN.json")
    training_report = _read_json(
        training_run / "reports" / "training-report.json"
    )
    assert run_manifest["kind"] == "training_run"
    assert training_report["completed_rounds"] == 2
    assert training_report["event_prefix"]["count"] == 2
    assert training_report["final_checkpoint"]["generation"] == 2
    assert training_report["rss"]["complete"] is True
    assert training_report["rss"]["cap_observed"] is True
    assert training_report["checkpoint_resource_preflight"]["enabled"] is True
    assert (
        training_report["checkpoint_resource_preflight"]["check_count"]
        == 3
    )
    assert (
        training_report["checkpoint_resource_preflight"][
            "minimum_observed_free_bytes"
        ]
        >= 8 * 1024**3
    )

    verified = _public_command(
        demo_workspace,
        "verify-before-resume",
        "verify",
        "--run-dir",
        str(training_run),
    )
    _assert_success(verified, "pipeline.py verify --run-dir")
    assert "verified run" in verified.stdout
    assert "at round 2" in verified.stdout

    durable_before_resume = _durable_training_identity(training_run)
    resumed = _public_command(
        demo_workspace,
        "resume",
        "resume",
        "--run-dir",
        str(training_run),
    )
    _assert_success(resumed, "pipeline.py resume --run-dir")
    assert _durable_training_identity(training_run) == durable_before_resume

    verified_after_resume = _public_command(
        demo_workspace,
        "verify-after-resume",
        "verify",
        "--run-dir",
        str(training_run),
    )
    _assert_success(
        verified_after_resume,
        "pipeline.py verify --run-dir after resume",
    )
    assert "at round 2" in verified_after_resume.stdout

    benchmark_root = demo_workspace / "public-benchmark"
    benchmark_config = demo_workspace / "benchmark-config.json"
    _write_config(
        benchmark_config,
        source=source,
        run_dir=benchmark_root,
        workers=2,
        rounds=1,
    )
    benchmarked = _public_command(
        demo_workspace,
        "benchmark",
        "benchmark",
        "--config",
        str(benchmark_config),
        timeout=300.0,
    )
    _assert_success(benchmarked, "pipeline.py benchmark --config")
    assert "benchmark complete; fastest safe topology:" in benchmarked.stdout
    for child_name in ("one-worker", "configured-workers"):
        assert "PermissionError" not in (
            benchmark_root / "reports" / f"{child_name}.stderr.txt"
        ).read_text(encoding="utf-8")
        assert not (
            benchmark_root
            / child_name
            / "scratch"
            / "jax-compilation-cache"
        ).exists()

    benchmark_manifest = _read_json(benchmark_root / "BENCHMARK.json")
    benchmark_report = _read_json(
        benchmark_root / "benchmark-report.json"
    )
    assert benchmark_manifest["kind"] == "benchmark_root"
    assert set(benchmark_report["children"]) == {
        "one-worker",
        "configured-workers",
    }
    assert benchmark_report["children"]["one-worker"]["workers"] == 1
    assert (
        benchmark_report["children"]["configured-workers"]["workers"] == 2
    )
    assert (
        benchmark_report["comparison"]["configured_worker_count"] == 2
    )
    assert benchmark_report["comparison"]["topologies_are_distinct"] is True
    assert (
        benchmark_report["measurement_protocol"]["public_child_count"] == 2
    )
    assert (
        benchmark_report["measurement_protocol"][
            "children_run_sequentially"
        ]
        is True
    )

    for child_name, worker_count in (
        ("one-worker", 1),
        ("configured-workers", 2),
    ):
        child = benchmark_root / child_name
        child_manifest = _read_json(child / "RUN.json")
        assert (
            child_manifest["resolved_effective_config"]["resources"][
                "workers"
            ]
            == worker_count
        )
        assert (
            benchmark_report["children"][child_name][
                "verification_exit_code"
            ]
            == 0
        )
        verification_log = (
            benchmark_root
            / "reports"
            / f"{child_name}.verify.stdout.txt"
        )
        assert "verified run" in verification_log.read_text(
            encoding="utf-8"
        )

    source.write_bytes(b"\xff")
    changed_source_resume = _public_command(
        demo_workspace,
        "resume-invalid-changed-source",
        "resume",
        "--run-dir",
        str(training_run),
    )
    assert changed_source_resume.returncode == 4
    assert "resume source or run configuration is invalid" in (
        changed_source_resume.stderr
    )


def test_schema_v2_encoded_cjk_public_end_to_end_workflow(
    demo_workspace: Path,
) -> None:
    source = demo_workspace / "cjk-radid.tsv"
    _write_cjk_encoded_source(source)

    training_run = demo_workspace / "v2-training-run"
    training_config = demo_workspace / "v2-training.json"
    _write_v2_encoded_config(
        training_config,
        source=source,
        run_dir=training_run,
        rounds=1,
    )

    trained = _public_command(
        demo_workspace,
        "v2-train",
        "train",
        "--config",
        str(training_config),
    )
    _assert_success(trained, "schema-v2 pipeline.py train --config")

    manifest = _read_json(training_run / "RUN.json")
    effective_source = manifest["resolved_effective_config"]["source"]
    assert effective_source == {
        "path": str(source),
        "kind": "encoded_tsv",
        "encoding": "utf-8",
        "label_scale": 1,
        "feature_contract": "cjk_radid_u16_v1",
    }
    encoded_manifest = _read_json(
        training_run / "prepared" / "01-encoded" / "MANIFEST.json"
    )
    assert encoded_manifest["record_counts"]["record_count"] == 4
    assert encoded_manifest["ordering_parameters"]["source_kind"] == (
        "encoded_tsv"
    )
    assert encoded_manifest["ordering_parameters"]["feature_contract"] == (
        "cjk_radid_u16_v1"
    )

    verified = _public_command(
        demo_workspace,
        "v2-verify",
        "verify",
        "--run-dir",
        str(training_run),
    )
    _assert_success(verified, "schema-v2 pipeline.py verify --run-dir")
    assert "at round 1" in verified.stdout

    durable_before_resume = _durable_training_identity(training_run)
    resumed = _public_command(
        demo_workspace,
        "v2-resume",
        "resume",
        "--run-dir",
        str(training_run),
    )
    _assert_success(resumed, "schema-v2 pipeline.py resume --run-dir")
    assert _durable_training_identity(training_run) == durable_before_resume

    benchmark_root = demo_workspace / "v2-benchmark"
    benchmark_config = demo_workspace / "v2-benchmark.json"
    _write_v2_encoded_config(
        benchmark_config,
        source=source,
        run_dir=benchmark_root,
        rounds=1,
    )
    benchmarked = _public_command(
        demo_workspace,
        "v2-benchmark-command",
        "benchmark",
        "--config",
        str(benchmark_config),
        timeout=300.0,
    )
    _assert_success(
        benchmarked,
        "schema-v2 pipeline.py benchmark --config",
    )
    benchmark_report = _read_json(
        benchmark_root / "benchmark-report.json"
    )
    for child in benchmark_report["children"].values():
        assert child["verification_exit_code"] == 0
    for child_name in ("one-worker", "configured-workers"):
        child_manifest = _read_json(
            benchmark_root / child_name / "RUN.json"
        )
        child_source = child_manifest["resolved_effective_config"]["source"]
        assert child_source["kind"] == "encoded_tsv"
        assert child_source["feature_contract"] == "cjk_radid_u16_v1"
