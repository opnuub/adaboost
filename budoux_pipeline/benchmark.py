"""Deterministic one-worker/configured-worker benchmark orchestration."""

from __future__ import annotations

import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .config import ResolvedConfig, derive_benchmark_child_config
from .errors import PipelineRuntimeError
from .fsutil import atomic_write_bytes, atomic_write_json, canonical_json_bytes, fsync_directory
from .metrics import unmeasured_checkpoint_overhead_report
from .resources import (
    DiskUsageSampler,
    compare_disk_prediction_to_observation,
)
from .runtime import (
    CohortRssTracker,
    normalized_rusage_maxrss,
    wait4_and_record,
)


BENCHMARK_REPORT_SCHEMA = 2


def _benchmark_root_rss_high_water_bytes() -> int:
    return normalized_rusage_maxrss(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )


def _record_conservative_aggregate_rss(
    result: dict[str, Any],
    *,
    effective_cap_bytes: int,
    registered_cohort_rss_bytes: int = 0,
) -> None:
    try:
        rss = result["training_report"]["rss"]
        child_rss = rss["maximum_cohort_sum_bytes"]
    except (KeyError, TypeError) as exc:
        raise PipelineRuntimeError(
            "benchmark child RSS report is incomplete",
            detail=str(exc),
        ) from exc
    if (
        not isinstance(rss, dict)
        or rss.get("complete") is not True
        or rss.get("cap_observed") is not True
        or rss.get("violations") != []
        or type(rss.get("cap_bytes")) is not int
        or rss["cap_bytes"] != effective_cap_bytes
        or type(child_rss) is not int
        or not 0 < child_rss <= effective_cap_bytes
    ):
        raise PipelineRuntimeError(
            "benchmark child RSS report is not a complete under-cap observation"
        )
    root_rss = _benchmark_root_rss_high_water_bytes()
    if (
        type(registered_cohort_rss_bytes) is not int
        or registered_cohort_rss_bytes < 0
    ):
        raise PipelineRuntimeError(
            "benchmark registered-child RSS observation is invalid"
        )
    training_aggregate = root_rss + child_rss
    registered_aggregate = registered_cohort_rss_bytes
    aggregate = max(training_aggregate, registered_aggregate)
    result["benchmark_root_rss_high_water_bytes"] = root_rss
    result[
        "conservative_benchmark_root_plus_training_cohort_rss_bytes"
    ] = training_aggregate
    result[
        "registered_process_cohort_rss_bytes"
    ] = registered_aggregate
    result[
        "maximum_conservative_aggregate_process_rss_bytes"
    ] = aggregate
    if aggregate > effective_cap_bytes:
        raise PipelineRuntimeError(
            "benchmark aggregate process RSS cap was exceeded",
            detail=(
                f"benchmark_root_bytes={root_rss}, "
                f"training_cohort_bytes={child_rss}, "
                f"registered_cohort_bytes={registered_cohort_rss_bytes}, "
                f"aggregate_bytes={aggregate}, "
                f"effective_cap_bytes={effective_cap_bytes}"
            ),
        )


def _write_child_config(path: Path, config: ResolvedConfig) -> None:
    atomic_write_bytes(path, config.canonical_bytes)


def _run_public_child(
    *,
    project_root: Path,
    config_path: Path,
    child_run_dir: Path,
    log_prefix: Path,
    rss_tracker: CohortRssTracker,
) -> dict[str, Any]:
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    disk_sampler = DiskUsageSampler(child_run_dir.parent)
    disk_sampler.start()
    try:
        started = time.monotonic()
        train_returncode = _run_registered_command(
            [
                sys.executable,
                str(project_root / "pipeline.py"),
                "train",
                "--config",
                str(config_path),
            ],
            cwd=project_root,
            environment=environment,
            stdout_path=log_prefix.with_suffix(".stdout.txt"),
            stderr_path=log_prefix.with_suffix(".stderr.txt"),
            rss_tracker=rss_tracker,
        )
        wall_seconds = time.monotonic() - started
        if train_returncode != 0:
            raise PipelineRuntimeError(
                "benchmark child training failed",
                detail=f"{child_run_dir.name}: exit {train_returncode}",
            )
        verify_returncode = _run_registered_command(
            [
                sys.executable,
                str(project_root / "pipeline.py"),
                "verify",
                "--run-dir",
                str(child_run_dir),
            ],
            cwd=project_root,
            environment=environment,
            stdout_path=log_prefix.with_suffix(".verify.stdout.txt"),
            stderr_path=log_prefix.with_suffix(".verify.stderr.txt"),
            rss_tracker=rss_tracker,
        )
        if verify_returncode != 0:
            raise PipelineRuntimeError(
                "benchmark child verification failed",
                detail=f"{child_run_dir.name}: exit {verify_returncode}",
            )
    finally:
        disk_sampler.close()

    disk_observation = disk_sampler.report()
    training_report = json.loads(
        (child_run_dir / "reports" / "training-report.json").read_bytes()
    )
    run_manifest = json.loads((child_run_dir / "RUN.json").read_bytes())
    try:
        resource_preflight = run_manifest["resource_preflight"]
        prediction_comparison = compare_disk_prediction_to_observation(
            resource_preflight,
            disk_observation,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineRuntimeError(
            "benchmark child resource report is invalid",
            detail=f"{child_run_dir.name}: {exc}",
        ) from exc
    return {
        "wall_seconds": wall_seconds,
        "training_report": training_report,
        "verification_exit_code": verify_returncode,
        "disk_usage": disk_observation,
        "resource_estimator_prediction_vs_observation": (
            prediction_comparison
        ),
    }


def _run_registered_command(
    command: list[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
    rss_tracker: CohortRssTracker,
) -> int:
    """Run one child without buffering its output and retain wait4 rusage."""

    stdout_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (
        stdout_path.open("xb", buffering=0) as stdout_stream,
        stderr_path.open("xb", buffering=0) as stderr_stream,
    ):
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=stdout_stream,
            stderr=stderr_stream,
        )
        while True:
            try:
                waited_pid, status, _ = wait4_and_record(
                    process.pid,
                    rss_tracker,
                )
                break
            except InterruptedError:
                continue
        if waited_pid != process.pid:
            raise PipelineRuntimeError("wait4 returned an unexpected child PID")
        process.returncode = os.waitstatus_to_exitcode(status)
        stdout_stream.flush()
        stderr_stream.flush()
        os.fsync(stdout_stream.fileno())
        os.fsync(stderr_stream.fileno())
    fsync_directory(stdout_path.parent)
    return int(process.returncode)


def _child_feasibility_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    try:
        training_report = result["training_report"]
        measurements = training_report["measurements"]
        preparation = measurements["preparation"]
        training = measurements["training"]
        checkpoint = measurements["checkpoint"]
    except (KeyError, TypeError) as exc:
        raise PipelineRuntimeError(
            "benchmark child measurement report is incomplete",
            detail=str(exc),
        ) from exc
    return {
        "schema_version": 1,
        "bounded_preparation_training_seconds": result[
            "bounded_preparation_training_seconds"
        ],
        "public_train_command_wall_seconds": result["wall_seconds"],
        "rows_per_second": preparation.get("rows_per_second"),
        "feature_occurrences_per_second": preparation.get(
            "feature_occurrences_per_second"
        ),
        "median_round_seconds": training.get("median_round_seconds"),
        "p95_round_seconds": training.get("p95_round_seconds"),
        "bytes_read_per_round": training.get("bytes_read_per_round"),
        "bytes_written_per_round": training.get(
            "bytes_written_per_round"
        ),
        "checkpoint_average_duration_seconds": checkpoint.get(
            "average_duration_seconds"
        ),
        "checkpoint_expected_lost_work_seconds": checkpoint.get(
            "expected_lost_work_seconds"
        ),
        "runtime_io_projections": measurements.get("projections", {}),
        "training_cohort_rss_bytes": training_report["rss"][
            "maximum_cohort_sum_bytes"
        ],
        "disk_usage": result["disk_usage"],
        "resource_estimator_prediction_vs_observation": result[
            "resource_estimator_prediction_vs_observation"
        ],
    }


def _bounded_workload_seconds(result: Mapping[str, Any]) -> float:
    """Return the measured preparation+training workload, excluding bootstrap."""

    try:
        measurements = result["training_report"]["measurements"]
        preparation_seconds = float(
            measurements["preparation"]["seconds"]
        )
        training_seconds = float(measurements["wall_seconds"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise PipelineRuntimeError(
            "benchmark child workload timing is incomplete",
            detail=str(exc),
        ) from exc
    total = preparation_seconds + training_seconds
    if (
        not math.isfinite(preparation_seconds)
        or not math.isfinite(training_seconds)
        or preparation_seconds < 0.0
        or training_seconds < 0.0
        or total <= 0.0
    ):
        raise PipelineRuntimeError(
            "benchmark child workload timing is invalid"
        )
    return total


def _recovery_readiness_summary(
    configured_result: Mapping[str, Any],
) -> dict[str, Any]:
    checkpoint = configured_result["training_report"]["measurements"][
        "checkpoint"
    ]
    value = checkpoint.get("expected_lost_work_seconds")
    if value is None:
        status = "not_measured"
    else:
        status = "pass" if float(value) < 1800.0 else "fail"
    return {
        "schema_version": 1,
        "status": status,
        "expected_lost_work_seconds": value,
        "target_seconds_exclusive": 1800,
        "target_is_nonblocking": True,
        "basis": checkpoint.get("expected_lost_work_basis"),
    }


def run_benchmark(
    parent: ResolvedConfig,
    *,
    project_root: Path,
    benchmark_root: Path,
    rss_tracker: CohortRssTracker,
) -> dict[str, Any]:
    """Run both normally validated child configurations sequentially."""

    children = (
        (
            "one-worker",
            derive_benchmark_child_config(
                parent,
                child_run_dir=benchmark_root / "one-worker",
                workers=1,
            ),
            {
                "output.run_dir": str(benchmark_root / "one-worker"),
                "resources.workers": 1,
            },
        ),
        (
            "configured-workers",
            derive_benchmark_child_config(
                parent,
                child_run_dir=benchmark_root / "configured-workers",
            ),
            {
                "output.run_dir": str(
                    benchmark_root / "configured-workers"
                )
            },
        ),
    )
    config_dir = benchmark_root / "scratch" / "child-configs"
    config_dir.mkdir(mode=0o700)
    results: dict[str, Any] = {}
    derivations: list[dict[str, Any]] = []
    effective_rss_cap_bytes = int(
        parent["resources"]["rss_cap_bytes"]
    )
    session_disk_sampler = DiskUsageSampler(benchmark_root.parent)
    session_disk_sampler.start()
    try:
        for name, child, replacements in children:
            config_path = config_dir / f"{name}.json"
            _write_child_config(config_path, child)
            result = _run_public_child(
                project_root=project_root,
                config_path=config_path,
                child_run_dir=child.run_dir,
                log_prefix=benchmark_root / "reports" / name,
                rss_tracker=rss_tracker,
            )
            result["bounded_preparation_training_seconds"] = (
                _bounded_workload_seconds(result)
            )
            _record_conservative_aggregate_rss(
                result,
                effective_cap_bytes=effective_rss_cap_bytes,
                registered_cohort_rss_bytes=(
                    rss_tracker.maximum_cohort_rss_bytes
                ),
            )
            results[name] = {
                "canonical_configuration_hash": child.config_hash,
                "workers": int(child["resources"]["workers"]),
                **result,
            }
            derivations.append(
                {
                    "schema_version": 1,
                    "child": name,
                    "replaced_fields": replacements,
                    "canonical_child_configuration_hash": (
                        child.config_hash
                    ),
                }
            )
    finally:
        session_disk_sampler.close()
    session_disk_observation = session_disk_sampler.report()

    one_wall = results["one-worker"][
        "bounded_preparation_training_seconds"
    ]
    configured_wall = results["configured-workers"][
        "bounded_preparation_training_seconds"
    ]
    fastest = (
        "configured-workers"
        if configured_wall < one_wall
        else "one-worker"
    )
    child_summaries = {
        name: _child_feasibility_summary(result)
        for name, result in results.items()
    }
    maximum_aggregate_rss = max(
        int(
            result[
                "maximum_conservative_aggregate_process_rss_bytes"
            ]
        )
        for result in results.values()
    )
    root_manifest = json.loads(
        (benchmark_root / "BENCHMARK.json").read_bytes()
    )
    try:
        root_prediction_comparison = (
            compare_disk_prediction_to_observation(
                root_manifest["resource_preflight"],
                session_disk_observation,
            )
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineRuntimeError(
            "benchmark root resource report is invalid",
            detail=str(exc),
        ) from exc
    report = {
        "schema_version": BENCHMARK_REPORT_SCHEMA,
        "report_kind": "bounded_worker_topology_comparison",
        "canonical_parent_configuration_hash": parent.config_hash,
        "derivation_schema_version": 1,
        "derivations": derivations,
        "children": results,
        "comparison": {
            "schema_version": 1,
            "fastest_safe_topology": fastest,
            "configured_over_one_worker_speed_ratio": (
                one_wall / configured_wall
                if configured_wall > 0
                else None
            ),
            "one_worker_wall_seconds": one_wall,
            "configured_workers_wall_seconds": configured_wall,
            "performance_time_basis": (
                "measured preparation plus training phase; public launcher "
                "bootstrap and verification are excluded"
            ),
            "one_worker_public_train_command_wall_seconds": results[
                "one-worker"
            ]["wall_seconds"],
            "configured_workers_public_train_command_wall_seconds": results[
                "configured-workers"
            ]["wall_seconds"],
            "configured_worker_count": results["configured-workers"][
                "workers"
            ],
            "topologies_are_distinct": (
                results["configured-workers"]["workers"] != 1
            ),
            "more_workers_required_to_outperform": False,
        },
        "feasibility_measurements": {
            "schema_version": 1,
            "status": (
                "observed_without_approved_production_thresholds"
            ),
            "children": child_summaries,
            "session_disk_usage": session_disk_observation,
            "root_resource_estimator_prediction_vs_observation": (
                root_prediction_comparison
            ),
            "root_registered_process_cohort_rss_bytes": (
                rss_tracker.maximum_cohort_rss_bytes
            ),
            "maximum_conservative_aggregate_process_rss_bytes": (
                maximum_aggregate_rss
            ),
            "effective_aggregate_process_rss_cap_bytes": (
                effective_rss_cap_bytes
            ),
            "aggregate_process_rss_cap_observed": True,
            "rss_accounting": (
                "benchmark root plus the maximum of each child training "
                "cohort and every registered train/verify launcher child; "
                "sequential cohorts are compared by maximum, never summed"
            ),
        },
        "production_readiness_targets": {
            "schema_version": 1,
            "recovery_under_thirty_minutes": (
                _recovery_readiness_summary(
                    results["configured-workers"]
                )
            ),
            "checkpoint_overhead_below_ten_percent": (
                unmeasured_checkpoint_overhead_report()
            ),
        },
        "measurement_protocol": {
            "schema_version": 1,
            "children_run_sequentially": True,
            "public_child_count": 2,
            "child_verification_required": True,
            "disk_measurement": (
                "sampled logical bytes; retained and explicit temporary "
                "paths are reported separately"
            ),
            "checkpoint_overhead_limitation_is_explicit": True,
        },
        "benchmark_root_role": "report_container",
    }
    canonical_json_bytes(report)
    atomic_write_json(benchmark_root / "benchmark-report.json", report)
    return report
