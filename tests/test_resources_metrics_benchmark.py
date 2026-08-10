from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from budoux_pipeline import benchmark
from budoux_pipeline.config import resolve_config_data
from budoux_pipeline.errors import PipelineRuntimeError
from budoux_pipeline.metrics import (
    METRIC_SAMPLE_CAPACITY,
    BoundedSeries,
    TrainingMeasurements,
    compare_alternating_checkpoint_overhead,
)
from budoux_pipeline.resources import (
    DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES,
    DiskUsageSampler,
    ResourceRefusal,
    checkpoint_disk_preflight,
    compare_disk_prediction_to_observation,
    disk_preflight,
    estimate_peak_disk,
    owned_tree_disk_usage,
)
from budoux_pipeline.runtime import CohortRssTracker


def _resource_config(*, workers: int = 2, rounds: int = 100) -> dict:
    return {
        "schema_version": 1,
        "source": {
            "path": "source.txt",
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {"run_dir": "benchmark", "model_scale": 1000},
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 0,
            "encoded_chunk_bytes": 4096,
            "max_record_bytes": 1024,
        },
        "training": {
            "rounds": rounds,
            "checkpoint_every_rounds": 10,
        },
        "resources": {
            "workers": workers,
            "shard_target_bytes": 4096,
            "feature_block_size": 64,
            "active_data_buffer_bytes": 16384,
            # Must remain valid in the benchmark's normally validated
            # one-worker child, which replaces only resources.workers.
            "queue_capacity_items": 2,
            "queue_message_bytes": 1024,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 512 * 1024 * 1024,
            "retained_artifact_cap_bytes": 2 * 1024**3,
            "minimum_free_disk_bytes": 1,
        },
    }


def _disk_observation(
    *,
    baseline: int = 10,
    peak: int = 90,
    retained: int = 70,
    temporary: int = 5,
) -> dict:
    return {
        "schema_version": 1,
        "baseline": {
            "schema_version": 1,
            "retained_bytes": baseline,
            "temporary_bytes": 0,
            "total_bytes": baseline,
        },
        "final": {
            "schema_version": 1,
            "retained_bytes": retained,
            "temporary_bytes": temporary,
            "total_bytes": retained + temporary,
        },
        "peak_total_bytes": peak,
        "peak_retained_bytes": retained,
        "peak_temporary_bytes": 20,
        "peak_growth_from_baseline_bytes": peak - baseline,
    }


def _complete_training_rss(
    cap_bytes: int,
    maximum_cohort_sum_bytes: int,
) -> dict:
    identities = [
        f"{'a' * 32}:worker:0",
        f"{'a' * 32}:worker:1",
        f"coordinator:{'b' * 24}",
    ]
    return {
        "schema_version": 2,
        "measurement": (
            "conservative_observational_process_high_water_cohort"
        ),
        "sampling_interval_ns": 500_000_000,
        "maximum_allowed_sample_gap_ns": 1_000_000_000,
        "cap_bytes": cap_bytes,
        "maximum_cohort_sum_bytes": maximum_cohort_sum_bytes,
        "samples": 6,
        "complete": True,
        "final_identities": identities,
        "identity_summaries": [
            {
                "identity": identity,
                "pid": 1000 + index,
                "role": (
                    "coordinator"
                    if identity.startswith("coordinator:")
                    else "worker"
                ),
                "sample_count": 2,
                "first_monotonic_ns": 1_000_000_000 + index,
                "last_monotonic_ns": 1_500_000_000 + index,
                "maximum_gap_ns": 500_000_000,
                "final": True,
            }
            for index, identity in enumerate(identities)
        ],
        "cadence_observed": True,
        "cap_observed": True,
        "violations": [],
    }


def test_disk_estimator_names_every_peak_component() -> None:
    estimate = estimate_peak_disk(
        _resource_config(),
        source_bytes=1_000,
        existing_retained_bytes=123,
        estimated_boundaries=200,
    )
    report = estimate.as_dict()
    assert report["estimated_boundary_upper_bound"] == 200
    assert report["estimated_encoded_bytes"] == 200 * 256
    assert report["estimated_prepared_retained_bytes"] > 0
    assert report["estimated_index_scratch_bytes"] > 0
    assert report["estimated_current_and_staged_weights_bytes"] > 0
    assert report["estimated_checkpoint_bytes"] > 0
    assert report["estimated_event_audit_bytes"] > 0
    assert report["estimated_auditor_temporary_bytes"] > 0
    assert report["estimated_atomic_stage_bytes"] > 0
    assert report["estimated_cache_bytes"] > 0
    assert report["estimated_future_owned_bytes"] == 0
    assert report["estimated_future_cache_temp_growth_bytes"] == 0
    assert report["predicted_peak_owned_bytes"] == (
        report["existing_retained_bytes"]
        + report["predicted_growth_bytes"]
    )


def test_checkpoint_preflight_estimates_stage_and_cache_allowance(
    demo_workspace: Path,
) -> None:
    (demo_workspace / "retained.bin").write_bytes(b"x" * 123)
    report = checkpoint_disk_preflight(
        _resource_config(),
        target_parent=demo_workspace,
        ownership_scope=demo_workspace,
        staged_checkpoint_bytes=4096,
        demo_session=True,
    )

    estimate = report["estimate"]
    assert estimate["existing_owned_bytes"] >= 123
    assert estimate["staged_checkpoint_bytes"] == 4096
    assert estimate["future_cache_temp_growth_allowance_bytes"] == (
        DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
    )
    assert estimate["predicted_growth_bytes"] == (
        4096 + DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
    )
    assert estimate["predicted_peak_owned_bytes"] == (
        estimate["existing_owned_bytes"]
        + 4096
        + DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
    )


def test_demo_preflight_counts_future_source_and_cache_growth() -> None:
    config = _resource_config()
    report = disk_preflight(
        config,
        target_parent=Path(__file__).resolve().parent,
        source_bytes=1_000,
        existing_retained_bytes=123,
        estimated_boundaries=1,
        demo_session=True,
        future_owned_bytes=456,
    )
    estimate = report["estimate"]
    baseline = estimate_peak_disk(
        config,
        source_bytes=1_000,
        existing_retained_bytes=123,
        estimated_boundaries=1,
    )
    assert estimate["estimated_future_owned_bytes"] == 456
    assert estimate["estimated_future_cache_temp_growth_bytes"] == (
        DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
    )
    assert estimate["predicted_growth_bytes"] == (
        baseline.predicted_growth_bytes
        + 456
        + DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
    )
    assert report["future_cache_temp_growth_allowance_bytes"] == (
        DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
    )


def test_checkpoint_preflight_refuses_configured_artifact_cap(
    demo_workspace: Path,
) -> None:
    config = _resource_config()
    config["resources"]["retained_artifact_cap_bytes"] = 1
    with pytest.raises(ResourceRefusal, match="checkpoint peak"):
        checkpoint_disk_preflight(
            config,
            target_parent=demo_workspace,
            ownership_scope=demo_workspace,
            staged_checkpoint_bytes=4096,
            demo_session=False,
        )


def test_owned_disk_usage_splits_retained_and_temporary(
    demo_workspace: Path,
) -> None:
    root = demo_workspace / "owned"
    (root / "scratch").mkdir(parents=True)
    (root / ".stage-run-abc").mkdir()
    (root / "reports").mkdir()
    (root / "reports" / "retained.json").write_bytes(b"retained")
    (root / "scratch" / "queue.bin").write_bytes(b"temporary")
    (root / ".stage-run-abc" / "payload").write_bytes(b"stage")
    usage = owned_tree_disk_usage(root)
    assert usage.retained_bytes == len(b"retained")
    assert usage.temporary_bytes == len(b"temporary") + len(b"stage")


def test_disk_sampler_reports_sampled_temporary_peak(
    demo_workspace: Path,
) -> None:
    root = demo_workspace / "sampled"
    (root / "scratch").mkdir(parents=True)
    sampler = DiskUsageSampler(root, interval_seconds=0.01).start()
    temporary = root / "scratch" / "large.tmp"
    temporary.write_bytes(b"x" * 4096)
    sampler._sample()
    temporary.unlink()
    sampler.close()
    report = sampler.report()
    assert report["sample_count"] >= 3
    assert report["peak_temporary_bytes"] >= 4096
    assert report["final"]["temporary_bytes"] == 0
    assert report["temporary_peak_is_sampled_not_exhaustive"] is True


def test_prediction_observation_comparison_is_informational() -> None:
    config = _resource_config()
    estimate = estimate_peak_disk(config, source_bytes=100)
    comparison = compare_disk_prediction_to_observation(
        {"estimate": estimate.as_dict()},
        _disk_observation(peak=100, retained=90),
    )
    assert comparison["status"] == "observed"
    assert comparison["threshold_status"].startswith("informational")
    assert isinstance(comparison["observation_within_prediction"], bool)
    assert comparison["observation"]["sampled_peak_temporary_bytes"] == 20


def test_training_measurements_are_truthful_and_project_both_scales() -> None:
    measurements = TrainingMeasurements(
        preparation_seconds=2.0,
        encoded_rows=100,
        feature_occurrences=500,
        preparation_bytes_read=1000,
        preparation_bytes_written=2000,
        round_seconds=[1.0, 2.0],
        round_bytes_read=[10, 30],
        round_bytes_written=[4, 8],
        checkpoint_seconds=[0.1],
        checkpoint_rounds=[2],
        wall_seconds=4.0,
    )
    report = measurements.report(checkpoint_every_rounds=2)
    assert report["schema_version"] == 2
    assert report["throughput"]["preparation_rows_per_second"] == 50.0
    assert (
        report["throughput"]["preparation_feature_occurrences_per_second"]
        == 250.0
    )
    assert report["throughput"]["end_to_end_rows_per_second"] == pytest.approx(
        100 / 6
    )
    assert report["training"]["median_round_seconds"] == 1.5
    assert report["training"]["p95_round_seconds"] == 2.0
    assert report["training"]["bytes_read_per_round"] == 20.0
    assert report["training"]["bytes_written_per_round"] == 6.0
    assert report["checkpoint"]["expected_lost_work_seconds"] == 3.0
    assert report["checkpoint"]["measured_overhead_fraction"] is None
    assert report["checkpoint"]["overhead_status"] == "not_measured"
    assert (
        report["checkpoint_overhead_experiment"]["status"]
        == "not_measured"
    )
    assert set(report["projections"]) == {"10000", "100000"}
    assert report["projections"]["10000"]["bytes_read"] == 201_000
    assert report["projections"]["100000"]["bytes_written"] == 602_000


def test_metric_series_has_bounded_samples_and_exact_totals() -> None:
    population = METRIC_SAMPLE_CAPACITY + 1000
    series = BoundedSeries(range(population))
    assert len(series) == population
    assert series.total == population * (population - 1) // 2
    sampling = series.sampling_report()
    assert sampling["method"] == "deterministic-sha256-reservoir"
    assert sampling["retained_sample_count"] == METRIC_SAMPLE_CAPACITY
    assert sampling["population_count"] == population


def test_alternating_checkpoint_overhead_has_real_pass_fail_status() -> None:
    report = compare_alternating_checkpoint_overhead(
        [
            {
                "checkpoint_policy": "configured-spacing",
                "wall_seconds": 105.0,
                "workload_identity": "same-sharded-demo",
            },
            {
                "checkpoint_policy": "final-only",
                "wall_seconds": 100.0,
                "workload_identity": "same-sharded-demo",
            },
            {
                "checkpoint_policy": "configured-spacing",
                "wall_seconds": 106.0,
                "workload_identity": "same-sharded-demo",
            },
            {
                "checkpoint_policy": "final-only",
                "wall_seconds": 101.0,
                "workload_identity": "same-sharded-demo",
            },
        ]
    )
    assert report["status"] == "pass"
    assert report["measured_overhead_fraction"] == pytest.approx(
        (105.5 - 100.5) / 100.5
    )
    with pytest.raises(ValueError, match="not alternating"):
        compare_alternating_checkpoint_overhead(
            [
                {
                    "checkpoint_policy": "configured-spacing",
                    "wall_seconds": 1.0,
                    "workload_identity": "same-sharded-demo",
                },
                {
                    "checkpoint_policy": "configured-spacing",
                    "wall_seconds": 1.0,
                    "workload_identity": "same-sharded-demo",
                },
                {
                    "checkpoint_policy": "final-only",
                    "wall_seconds": 1.0,
                    "workload_identity": "same-sharded-demo",
                },
                {
                    "checkpoint_policy": "configured-spacing",
                    "wall_seconds": 1.0,
                    "workload_identity": "same-sharded-demo",
                },
            ]
        )
    with pytest.raises(ValueError, match="identities differ"):
        compare_alternating_checkpoint_overhead(
            [
                {
                    "checkpoint_policy": policy,
                    "wall_seconds": 1.0,
                    "workload_identity": (
                        "changed"
                        if index == 3
                        else "same-sharded-demo"
                    ),
                }
                for index, policy in enumerate(
                    (
                        "configured-spacing",
                        "final-only",
                        "configured-spacing",
                        "final-only",
                    )
                )
            ]
        )


def test_registered_benchmark_child_records_wait4_rusage(
    tmp_path: Path,
) -> None:
    tracker = CohortRssTracker()
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    returncode = benchmark._run_registered_command(
        [sys.executable, "-c", "print('registered')"],
        cwd=tmp_path,
        environment=environment,
        stdout_path=tmp_path / "stdout.txt",
        stderr_path=tmp_path / "stderr.txt",
        rss_tracker=tracker,
    )
    assert returncode == 0
    assert (tmp_path / "stdout.txt").read_text() == "registered\n"
    telemetry = tracker.report()
    assert telemetry["telemetry_complete"] is True
    assert len(telemetry["final_sample_pids"]) == 1
    assert telemetry["maximum_cohort_rss_bytes"] > 0


def test_benchmark_report_is_versioned_and_does_not_claim_overhead(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = demo_workspace / "source.txt"
    source.write_text("AB", encoding="utf-8")
    document = _resource_config(workers=2, rounds=10)
    document["source"]["path"] = str(source)
    benchmark_root = demo_workspace / "benchmark"
    document["output"]["run_dir"] = str(benchmark_root)
    parent = resolve_config_data(
        document,
        config_path=demo_workspace / "config.json",
        runs_root=demo_workspace,
        host_rss_cap_bytes=1024**3,
        logical_cpu_count=2,
    )
    (benchmark_root / "reports").mkdir(parents=True)
    (benchmark_root / "scratch").mkdir()
    estimate = estimate_peak_disk(parent, source_bytes=source.stat().st_size)
    (benchmark_root / "BENCHMARK.json").write_text(
        json.dumps(
            {"resource_preflight": {"estimate": estimate.as_dict()}},
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    def fake_child(**kwargs):
        name = kwargs["child_run_dir"].name
        wall = 8.0 if name == "configured-workers" else 10.0
        child_rss = 1500 if name == "configured-workers" else 1000
        return {
            "wall_seconds": wall,
            "verification_exit_code": 0,
            "training_report": {
                "rss": _complete_training_rss(
                    int(parent["resources"]["rss_cap_bytes"]),
                    child_rss,
                ),
                "measurements": {
                    "preparation": {
                        "seconds": 1.0,
                        "rows_per_second": 12.0,
                        "feature_occurrences_per_second": 34.0,
                    },
                    "training": {
                        "median_round_seconds": 0.5,
                        "p95_round_seconds": 0.75,
                        "bytes_read_per_round": 100.0,
                        "bytes_written_per_round": 50.0,
                    },
                    "checkpoint": {
                        "average_duration_seconds": 0.1,
                        "expected_lost_work_seconds": 6.0,
                        "expected_lost_work_basis": "measured complete rounds",
                    },
                    "wall_seconds": wall - 2.0,
                    "projections": {
                        "10000": {"runtime_seconds": 5000.0},
                        "100000": {"runtime_seconds": 50000.0},
                    },
                },
            },
            "disk_usage": _disk_observation(),
            "resource_estimator_prediction_vs_observation": {
                "schema_version": 1,
                "status": "observed",
            },
        }

    monkeypatch.setattr(benchmark, "_run_public_child", fake_child)
    monkeypatch.setattr(
        benchmark,
        "_benchmark_root_rss_high_water_bytes",
        lambda: 100,
    )
    report = benchmark.run_benchmark(
        parent,
        project_root=demo_workspace,
        benchmark_root=benchmark_root,
        rss_tracker=CohortRssTracker(),
    )
    assert report["schema_version"] == 2
    assert set(report["children"]) == {
        "one-worker",
        "configured-workers",
    }
    assert report["comparison"]["schema_version"] == 1
    assert report["comparison"]["configured_worker_count"] == 2
    assert report["comparison"]["fastest_safe_topology"] == (
        "configured-workers"
    )
    feasibility = report["feasibility_measurements"]
    assert (
        feasibility[
            "maximum_conservative_aggregate_process_rss_bytes"
        ]
        == 1600
    )
    assert feasibility["aggregate_process_rss_cap_observed"] is True
    assert feasibility["effective_aggregate_process_rss_cap_bytes"] == int(
        parent["resources"]["rss_cap_bytes"]
    )
    assert (
        report["children"]["one-worker"][
            "conservative_benchmark_root_plus_training_cohort_rss_bytes"
        ]
        == 1100
    )
    assert (
        report["children"]["configured-workers"][
            "conservative_benchmark_root_plus_training_cohort_rss_bytes"
        ]
        == 1600
    )
    targets = report["production_readiness_targets"]
    assert targets["recovery_under_thirty_minutes"]["status"] == "pass"
    assert (
        targets["checkpoint_overhead_below_ten_percent"]["status"]
        == "not_measured"
    )
    assert report["measurement_protocol"]["public_child_count"] == 2
    published = json.loads(
        (benchmark_root / "benchmark-report.json").read_text()
    )
    assert published == report


def test_benchmark_rejects_root_plus_live_child_over_effective_cap(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = demo_workspace / "source.txt"
    source.write_text("AB", encoding="utf-8")
    document = _resource_config(workers=2, rounds=10)
    document["source"]["path"] = str(source)
    benchmark_root = demo_workspace / "benchmark"
    document["output"]["run_dir"] = str(benchmark_root)
    parent = resolve_config_data(
        document,
        config_path=demo_workspace / "config.json",
        runs_root=demo_workspace,
        host_rss_cap_bytes=1024**3,
        logical_cpu_count=2,
    )
    (benchmark_root / "reports").mkdir(parents=True)
    (benchmark_root / "scratch").mkdir()
    estimate = estimate_peak_disk(
        parent,
        source_bytes=source.stat().st_size,
    )
    (benchmark_root / "BENCHMARK.json").write_text(
        json.dumps(
            {"resource_preflight": {"estimate": estimate.as_dict()}},
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    cap = int(parent["resources"]["rss_cap_bytes"])
    child_rss = cap * 3 // 4
    calls: list[str] = []

    def fake_child(**kwargs):
        calls.append(kwargs["child_run_dir"].name)
        return {
            "wall_seconds": 10.0,
            "verification_exit_code": 0,
            "training_report": {
                "rss": _complete_training_rss(cap, child_rss),
                "measurements": {
                    "preparation": {"seconds": 1.0},
                    "wall_seconds": 8.0,
                },
            },
            "disk_usage": _disk_observation(),
            "resource_estimator_prediction_vs_observation": {
                "schema_version": 1,
                "status": "observed",
            },
        }

    monkeypatch.setattr(benchmark, "_run_public_child", fake_child)
    monkeypatch.setattr(
        benchmark,
        "_benchmark_root_rss_high_water_bytes",
        lambda: cap // 2,
    )
    with pytest.raises(
        PipelineRuntimeError,
        match="aggregate process RSS cap was exceeded",
    ):
        benchmark.run_benchmark(
            parent,
            project_root=demo_workspace,
            benchmark_root=benchmark_root,
            rss_tracker=CohortRssTracker(),
        )
    assert calls == ["one-worker"]
    assert not (benchmark_root / "benchmark-report.json").exists()


def test_benchmark_rejects_incomplete_child_rss_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = 1000
    rss = _complete_training_rss(cap, 500)
    rss["complete"] = False
    rss["cap_observed"] = False
    result = {"training_report": {"rss": rss}}
    monkeypatch.setattr(
        benchmark,
        "_benchmark_root_rss_high_water_bytes",
        lambda: 100,
    )
    with pytest.raises(
        PipelineRuntimeError,
        match="not a complete under-cap observation",
    ):
        benchmark._record_conservative_aggregate_rss(
            result,
            effective_cap_bytes=cap,
        )


def test_benchmark_gates_registered_verify_child_rss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = 1_000
    result = {
        "training_report": {
            "rss": _complete_training_rss(cap, 100),
        }
    }
    monkeypatch.setattr(
        benchmark,
        "_benchmark_root_rss_high_water_bytes",
        lambda: 200,
    )
    with pytest.raises(
        PipelineRuntimeError,
        match="aggregate process RSS cap was exceeded",
    ):
        benchmark._record_conservative_aggregate_rss(
            result,
            effective_cap_bytes=cap,
            registered_cohort_rss_bytes=1_100,
        )
