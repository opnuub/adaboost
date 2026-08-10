from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
import socket
import stat
import sys
from pathlib import Path

import pytest
import owned_cleanup as owned_cleanup_module

from budoux_pipeline.fsutil import canonical_json_bytes
from budoux_pipeline.integrity import implementation_inventory

MANUAL_ROOT = Path(__file__).resolve().parent / "manual"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MANUAL_ROOT))

from feasibility_harness import (
    DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES,
    DEMO_MINIMUM_FREE_BYTES,
    DEMO_SESSION_CAP_BYTES,
    SHARDED_DEMO_CHECKPOINT_SPACING,
    SHARDED_DEMO_ROUNDS,
    CanonicalRunSnapshot,
    FeasibilityBlocked,
    ManualFeasibilitySession,
    _benchmark_summary,
    canonical_resume_evidence,
    capture_canonical_run_snapshot,
    checkpoint_overhead_from_actual_runs,
    configured_worker_selection,
    validate_completed_report,
)


def _manual_session(
    parent: Path,
    *,
    nonce: str,
) -> tuple[ManualFeasibilitySession, Path, dict[str, object]]:
    root = parent / f".manual-feasibility-session-{nonce}"
    root.mkdir(mode=0o700)
    for relative in ("reports", "reports/models", "scratch"):
        (root / relative).mkdir(mode=0o700)
    marker: dict[str, object] = {
        "schema_version": 1,
        "kind": "manual_feasibility_session",
        "nonce": nonce,
        "uid": os.getuid(),
        "resolved_target": str(root.resolve()),
    }
    marker_path = root / "OWNERSHIP.json"
    marker_path.write_bytes(canonical_json_bytes(marker))
    marker_path.chmod(0o600)
    session = ManualFeasibilitySession(root)
    session.register(marker_path, "ownership-marker", False)
    session.register(session.inventory_path, "ownership-inventory", False)
    session.register(session.report_path, "compact-report", False)
    session.register(root / "reports" / "models", "final-models", False)
    session.register(root / "scratch", "session-scratch", True)
    return session, marker_path, marker


def _run(policy: str, seconds: float) -> dict[str, object]:
    return {
        "actual_public_training_run": True,
        "verification_exit_code": 0,
        "workload_identity": "same-generated-sharded-demo",
        "checkpoint_policy": policy,
        "wall_seconds": seconds,
    }


def _assert_marker_at(root_fd: int, expected: bytes) -> None:
    marker_fd = os.open(
        "OWNERSHIP.json",
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
        dir_fd=root_fd,
    )
    try:
        observed = os.fstat(marker_fd)
        assert stat.S_ISREG(observed.st_mode)
        assert observed.st_uid == os.getuid()
        assert stat.S_IMODE(observed.st_mode) == 0o600
        pieces: list[bytes] = []
        while True:
            piece = os.read(marker_fd, 64 * 1024)
            if not piece:
                break
            pieces.append(piece)
        assert b"".join(pieces) == expected
    finally:
        os.close(marker_fd)


def test_pytest_control_paths_are_unique_owned_and_contained(
    pytestconfig: pytest.Config,
) -> None:
    root = Path(os.environ["BUDOUX_TEST_CONTROL_DIR"])
    assert root.parent == PROJECT_ROOT / "runs"
    assert root.name.startswith(".test-control-")
    expected = {
        "CCACHE_DIR": root / "ccache",
        "CUDA_CACHE_PATH": root / "cuda-cache",
        "TMPDIR": root / "tmp",
        "TEMP": root / "tmp",
        "TMP": root / "tmp",
        "XDG_CACHE_HOME": root / "cache",
        "PYTHONPYCACHEPREFIX": root / "pycache",
        "PYTEST_DEBUG_TEMPROOT": root / "pytest-debug",
        "JAX_CACHE_DIR": root / "jax-cache",
        "JAX_COMPILATION_CACHE_DIR": root / "jax-compilation-cache",
        "MPLCONFIGDIR": root / "matplotlib",
        "NUMBA_CACHE_DIR": root / "numba-cache",
        "PIP_CACHE_DIR": root / "pip-cache",
    }
    assert {
        key: Path(os.environ[key])
        for key in expected
    } == expected
    assert Path(pytestconfig.getini("cache_dir")) == root / "pytest-cache"
    assert Path(pytestconfig.option.basetemp) == root / "pytest-temp"


def test_partial_checkpoint_sequence_never_claims_measurement() -> None:
    report = checkpoint_overhead_from_actual_runs(
        [
            _run("configured-spacing", 2.0),
            _run("final-only", 1.9),
        ]
    )
    assert report["status"] == "not_measured"
    assert report["measured_overhead_fraction"] is None
    assert report["completed_actual_run_count"] == 2


def test_complete_verified_alternating_sequence_is_measured() -> None:
    report = checkpoint_overhead_from_actual_runs(
        [
            _run("configured-spacing", 10.5),
            _run("final-only", 10.0),
            _run("configured-spacing", 10.6),
            _run("final-only", 10.1),
        ]
    )
    assert report["status"] == "pass"
    assert report["measured_overhead_fraction"] is not None
    assert len(report["runs"]) == 4


def test_synthetic_or_unverified_sequence_never_claims_measurement() -> None:
    runs = [
        _run("configured-spacing", 10.5),
        _run("final-only", 10.0),
        _run("configured-spacing", 10.6),
        _run("final-only", 10.1),
    ]
    runs[-1]["actual_public_training_run"] = False
    report = checkpoint_overhead_from_actual_runs(runs)
    assert report["status"] == "not_measured"
    assert report["measured_overhead_fraction"] is None


def test_configured_topology_is_two_worker_candidate_pending_evidence() -> None:
    for logical_cpus in (2, 4, 32):
        workers, evidence = configured_worker_selection(logical_cpus)
        assert workers == 2
        assert evidence["selected_workers"] == 2
        assert evidence["available_logical_cpus"] == logical_cpus
        assert (
            evidence["selection_rule"]
            == (
                "canonical_two_worker_candidate_requiring_"
                "current_session_evidence"
            )
        )
        assert evidence["evidence"] == {
            "candidate_workers": 2,
            "canonical_two_worker_acceptance_pending": True,
        }

    with pytest.raises(FeasibilityBlocked, match="at least two logical CPUs"):
        configured_worker_selection(1)


def _snapshot(
    *,
    logical_frames: bytes = b"canonical-events\n",
    weights: tuple[str, ...] = ("a" * 64,),
    model_json: bytes = b'{"model":"canonical"}\n',
) -> CanonicalRunSnapshot:
    return CanonicalRunSnapshot(
        logical_frames=logical_frames,
        checkpoint_name="checkpoint-00000000000000000010",
        checkpoint_generation=10,
        checkpoint_manifest_sha256="b" * 64,
        checkpoint_last_completed_round=SHARDED_DEMO_ROUNDS,
        weight_sha256=weights,
        model_json=model_json,
    )


def _termination() -> dict[str, object]:
    return {
        "schema_version": 1,
        "public_subcommand": "train",
        "termination_requested": True,
        "termination_method": "terminate",
        "returncode": -15,
        "wall_seconds": 1.0,
        "checkpoint_name_at_termination_request": (
            "checkpoint-00000000000000000001"
        ),
        "checkpoint_generation_at_termination_request": 1,
        "durable_checkpoint_name_after_termination": (
            "checkpoint-00000000000000000001"
        ),
        "durable_checkpoint_generation_after_termination": 1,
        "expected_final_checkpoint_generation": 10,
        "stdout_sha256": "c" * 64,
        "stderr_sha256": "d" * 64,
    }


def _successful_command(subcommand: str) -> dict[str, object]:
    return {
        "returncode": 0,
        "public_subcommand": subcommand,
        "wall_seconds": 1.0,
        "stdout_sha256": "e" * 64,
        "stderr_sha256": "f" * 64,
    }


def _canonical_evidence(
    *,
    resumed: CanonicalRunSnapshot | None = None,
    implementation_digest: str | None = None,
) -> dict[str, object]:
    evidence = canonical_resume_evidence(
        baseline=_snapshot(),
        resumed=_snapshot() if resumed is None else resumed,
        termination=_termination(),
        resume_command=_successful_command("resume"),
        verify_command=_successful_command("verify"),
        workers=2,
        rounds=SHARDED_DEMO_ROUNDS,
        checkpoint_spacing=SHARDED_DEMO_CHECKPOINT_SPACING,
    )
    if implementation_digest is not None:
        evidence["implementation_source_tree_digest"] = implementation_digest
    return evidence


def test_canonical_resume_evidence_compares_raw_artifact_bytes() -> None:
    evidence = _canonical_evidence()
    assert evidence["accepted"] is True
    assert all(evidence["equality"].values())

    mismatches = (
        _snapshot(logical_frames=b"different-events\n"),
        _snapshot(weights=("9" * 64,)),
        _snapshot(model_json=b'{"model":"different"}\n'),
    )
    for resumed in mismatches:
        with pytest.raises(
            AssertionError,
            match="canonical artifacts did not match",
        ):
            _canonical_evidence(resumed=resumed)


def test_capture_canonical_run_snapshot_reads_public_artifacts(
    tmp_path: Path,
) -> None:
    checkpoint_name = "checkpoint-00000000000000000002"
    checkpoint = tmp_path / "checkpoints" / checkpoint_name
    checkpoint.mkdir(parents=True)
    (tmp_path / "events").mkdir()
    manifest = {
        "last_completed_round": 8,
        "weight_shards": [
            {"path": "weights-00000.bin", "sha256": "1" * 64},
            {"path": "weights-00001.bin", "sha256": "2" * 64},
        ],
    }
    manifest_raw = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    (tmp_path / "checkpoints" / "CURRENT").write_bytes(
        f"{checkpoint_name}\n".encode("ascii")
    )
    (checkpoint / "MANIFEST.json").write_bytes(manifest_raw)
    (tmp_path / "events" / "logical.frames").write_bytes(b"frames\n")
    (tmp_path / "model.json").write_bytes(b'{"model":1}\n')

    snapshot = capture_canonical_run_snapshot(tmp_path)
    assert snapshot.checkpoint_generation == 2
    assert snapshot.checkpoint_last_completed_round == 8
    assert snapshot.weight_sha256 == ("1" * 64, "2" * 64)
    assert snapshot.logical_frames == b"frames\n"
    assert snapshot.model_json == b'{"model":1}\n'
    assert snapshot.checkpoint_manifest_sha256 == hashlib.sha256(
        manifest_raw
    ).hexdigest()


def _rss() -> dict[str, object]:
    return {
        "cap_bytes": 1_000,
        "maximum_cohort_sum_bytes": 500,
        "complete": True,
        "cadence_observed": True,
        "cap_observed": True,
        "violations": [],
    }


def _disk() -> dict[str, object]:
    return {
        "schema_version": 1,
        "classification": "logical retained and temporary bytes",
        "sampling_interval_seconds": 0.05,
        "sample_count": 3,
        "baseline": {
            "schema_version": 1,
            "retained_bytes": 10,
            "temporary_bytes": 0,
            "total_bytes": 10,
        },
        "final": {
            "schema_version": 1,
            "retained_bytes": 70,
            "temporary_bytes": 5,
            "total_bytes": 75,
        },
        "peak_total_bytes": 90,
        "peak_retained_bytes": 70,
        "peak_temporary_bytes": 20,
        "peak_growth_from_baseline_bytes": 80,
        "temporary_peak_is_sampled_not_exhaustive": True,
    }


def _active_data() -> dict[str, object]:
    reservations = {
        "schema_version": 1,
        "active_data_limit_bytes": 1_000,
        "metric_reservoir_capacity_bytes": 100,
        "score_table_cache_bytes": 100,
        "shard_metadata_capacity_bytes": 200,
        "transient_operation_limit_bytes": 600,
    }
    return {
        "schema_version": 2,
        "active_data_limit_bytes": 1_000,
        "active_data_bytes": 0,
        "peak_active_data_bytes": 1_000,
        "queued_items": 0,
        "queued_bytes": 0,
        "spill_bytes": 0,
        "worker_buffer_bytes": 0,
        "active_tasks": 0,
        "reservations": reservations,
        "worker_transport": {
            "active_data_limit_bytes": 600,
            "active_data_bytes": 0,
            "peak_active_data_bytes": 500,
            "queued_items": 0,
            "queued_bytes": 0,
            "spill_bytes": 0,
            "worker_buffer_bytes": 0,
            "active_tasks": 0,
        },
    }


def _checkpoint_preflight() -> dict[str, object]:
    return {
        "schema_version": 1,
        "enabled": True,
        "demo_session": True,
        "check_count": 2,
        "minimum_observed_free_bytes": DEMO_MINIMUM_FREE_BYTES + 1,
        "maximum_predicted_peak_owned_bytes": 1_000,
    }


def _benchmark(
    implementation_digest: str,
    *,
    label: str = "unit",
) -> dict[str, object]:
    model = _snapshot().compact()["model_json"]

    def child(workers: int) -> dict[str, object]:
        return {
            "workers": workers,
            "implementation_source_tree_digest": implementation_digest,
            "rss": _rss(),
            "active_data_buffers": _active_data(),
            "checkpoint_resource_preflight": _checkpoint_preflight(),
            "conservative_benchmark_root_plus_training_cohort_rss_bytes": 600,
            "registered_process_cohort_rss_bytes": 700,
            "maximum_conservative_aggregate_process_rss_bytes": 700,
            "disk_usage": _disk(),
            "resource_estimator_prediction_vs_observation": {
                "status": "observed"
            },
            "projections": {"10000": {}, "100000": {}},
        }

    return {
        "implementation_source_tree_digest": implementation_digest,
        "comparison": {
            "topologies_are_distinct": True,
            "fastest_safe_topology": "configured-workers",
        },
        "children": {
            "one-worker": child(1),
            "configured-workers": child(2),
        },
        "session_disk_usage": _disk(),
        "root_resource_estimator_prediction_vs_observation": {
            "status": "observed",
            "observation": {"peak_owned_bytes": 90},
        },
        "retained_models": {
            "one-worker": {
                "relative_path": (
                    f"reports/models/{label}-one-worker.json"
                ),
                "size_bytes": 1,
                "sha256": "0" * 64,
            },
            "configured-workers": {
                "relative_path": (
                    f"reports/models/{label}-configured-workers.json"
                ),
                "size_bytes": model["size_bytes"],
                "sha256": model["sha256"],
            },
        },
    }


def _completed_report() -> dict[str, object]:
    base = 3_125
    inventory = implementation_inventory(PROJECT_ROOT)
    implementation_digest = inventory["source_tree_digest"]
    benchmark = _benchmark(
        implementation_digest,
        label="sharded-demo",
    )
    overhead_policies = (
        "configured-spacing",
        "final-only",
        "configured-spacing",
        "final-only",
    )
    return {
        "status": "completed",
        "implementation_inventory": inventory,
        "implementation_binding": {
            "schema_version": 1,
            "source_tree_digest": implementation_digest,
            "every_public_run_manifest_required_to_match": True,
            "rechecked_unchanged_before_completion": True,
        },
        "protocol": {
            "session_owned_cap_bytes": DEMO_SESSION_CAP_BYTES,
            "minimum_free_bytes": DEMO_MINIMUM_FREE_BYTES,
            "future_cache_temp_growth_allowance_bytes": (
                DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
            ),
            "canonical_interrupted_resume_required": True,
            "pytest_test_control_accounting": {
                "schema_version": 1,
                "included_in_every_hard_gate": True,
                "root_kind": "pytest_test_control",
                "root_name": Path(
                    os.environ["BUDOUX_TEST_CONTROL_DIR"]
                ).name,
                "manual_command_caches_remain_inside_manual_session": True,
                "public_checkpoint_cap_reserves_test_control_bytes": True,
            },
            "configured_worker_selection": {
                "selection_rule": (
                    "canonical_two_worker_candidate_requiring_"
                    "current_session_evidence"
                ),
                "selected_workers": 2,
                "available_logical_cpus": 2,
                "evidence": {
                    "candidate_workers": 2,
                    "under_cap": True,
                    "canonical_two_worker_acceptance_pending": False,
                    "completed_audited_rounds": SHARDED_DEMO_ROUNDS,
                    "generated_boundaries": 25_000,
                    "observed_training_cohort_rss_bytes": 500,
                    "observed_maximum_conservative_aggregate_process_rss_bytes": 700,
                    "selection_observed_maximum_rss_bytes": 700,
                    "effective_rss_cap_bytes": 1_000,
                },
            },
        },
        "sharded_demo": {
            "selection_attempts": [
                {"boundaries": 25_000, "accepted": True}
            ],
            "generation": {"generated_boundaries": 25_000},
            "rounds": SHARDED_DEMO_ROUNDS,
            "configured_checkpoint_spacing": (
                SHARDED_DEMO_CHECKPOINT_SPACING
            ),
            "benchmark": benchmark,
            "canonical_interrupted_resume": _canonical_evidence(
                implementation_digest=implementation_digest
            ),
        },
        "scale": {
            "selection_attempts": [
                {"base_boundaries": base, "accepted": True}
            ],
            "selected_base_boundaries": base,
            "ratios": [1, 4, 8],
            "profiles": [
                {
                    "factor": factor,
                    "generation": {
                        "generated_boundaries": base * factor
                    },
                    "benchmark": _benchmark(
                        implementation_digest,
                        label=f"scale-{factor}x",
                    ),
                }
                for factor in (1, 4, 8)
            ],
        },
        "checkpoint_overhead": {
            "status": "pass",
            "runs": [
                {
                    "sequence_index": index,
                    "checkpoint_policy": policy,
                    "implementation_source_tree_digest": (
                        implementation_digest
                    ),
                }
                for index, policy in enumerate(overhead_policies)
            ],
            "retained_models": [
                {
                    "sequence_index": index,
                    "checkpoint_policy": policy,
                    "relative_path": (
                        "reports/models/"
                        f"checkpoint-overhead-{index + 1:02d}-{policy}.json"
                    ),
                    "size_bytes": index + 1,
                    "sha256": f"{index + 1:x}" * 64,
                }
                for index, policy in enumerate(overhead_policies)
            ],
            "measured_overhead_fraction": 0.05,
        },
        "hard_gate_observations": [
            {
                "label": "session:before-final-report",
                "accepted": True,
                "observed_owned_bytes": 100,
                "observed_owned_byte_breakdown": {
                    "manual_session_bytes": 60,
                    "pytest_test_control_bytes": 40,
                    "total_bytes": 100,
                },
                "free_bytes": DEMO_MINIMUM_FREE_BYTES,
            }
        ],
    }


def test_benchmark_summary_retains_only_session_bound_child_digests(
    demo_workspace: Path,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="5" * 24,
    )
    inventory = session.implementation_inventory
    digest = inventory["source_tree_digest"]
    root = session.root / "unit-benchmark"
    root.mkdir(mode=0o700)
    (root / "BENCHMARK.json").write_bytes(
        canonical_json_bytes({"implementation_inventory": inventory})
    )
    compact = _benchmark(digest)
    full_children: dict[str, object] = {}
    for child_name in ("one-worker", "configured-workers"):
        child_root = root / child_name
        child_root.mkdir(mode=0o700)
        (child_root / "RUN.json").write_bytes(
            canonical_json_bytes({"implementation_inventory": inventory})
        )
        (child_root / "model.json").write_bytes(
            canonical_json_bytes({"child": child_name})
        )
        child = compact["children"][child_name]
        full_children[child_name] = {
            "workers": child["workers"],
            "wall_seconds": 1.0,
            "training_report": {
                "rss": child["rss"],
                "active_data_buffers": child["active_data_buffers"],
                "checkpoint_resource_preflight": child[
                    "checkpoint_resource_preflight"
                ],
                "measurements": {
                    "preparation": {},
                    "training": {},
                    "checkpoint": {},
                    "projections": child["projections"],
                },
            },
            "conservative_benchmark_root_plus_training_cohort_rss_bytes": child[
                "conservative_benchmark_root_plus_training_cohort_rss_bytes"
            ],
            "registered_process_cohort_rss_bytes": child[
                "registered_process_cohort_rss_bytes"
            ],
            "maximum_conservative_aggregate_process_rss_bytes": child[
                "maximum_conservative_aggregate_process_rss_bytes"
            ],
            "disk_usage": child["disk_usage"],
            "resource_estimator_prediction_vs_observation": child[
                "resource_estimator_prediction_vs_observation"
            ],
        }
    report_path = root / "benchmark-report.json"
    report_path.write_bytes(
        canonical_json_bytes(
            {
                "children": full_children,
                "comparison": compact["comparison"],
                "production_readiness_targets": {},
                "feasibility_measurements": {
                    "session_disk_usage": compact[
                        "session_disk_usage"
                    ],
                    "root_resource_estimator_prediction_vs_observation": (
                        compact[
                            "root_resource_estimator_prediction_vs_observation"
                        ]
                    ),
                },
            }
        )
    )

    summary = _benchmark_summary(session, "unit", report_path)
    assert summary["implementation_source_tree_digest"] == digest
    assert {
        child["implementation_source_tree_digest"]
        for child in summary["children"].values()
    } == {digest}
    assert summary["session_disk_usage"] == compact["session_disk_usage"]
    assert all(
        child["checkpoint_resource_preflight"]["check_count"] == 2
        and child["active_data_buffers"]["schema_version"] == 2
        for child in summary["children"].values()
    )

    (root / "configured-workers" / "RUN.json").write_bytes(
        canonical_json_bytes(
            {
                "implementation_inventory": {
                    **inventory,
                    "source_tree_digest": "0" * 64,
                }
            }
        )
    )
    with pytest.raises(
        AssertionError,
        match="implementation inventory differs",
    ):
        _benchmark_summary(session, "counterfeit", report_path)


def test_completed_report_requires_recovery_and_all_resource_gates() -> None:
    report = _completed_report()
    validate_completed_report(report)

    fallback = copy.deepcopy(report)
    fallback["sharded_demo"]["selection_attempts"].insert(
        0,
        {
            "boundaries": 50_000,
            "accepted": False,
            "reason": "predicted ownership exceeds cap",
        },
    )
    fallback["hard_gate_observations"].insert(
        0,
        {
            "label": "sharded-demo-50000:before-generation",
            "accepted": False,
            "reason": "predicted ownership exceeds cap",
            "observed_owned_bytes": 100,
            "observed_owned_byte_breakdown": {
                "manual_session_bytes": 60,
                "pytest_test_control_bytes": 40,
                "total_bytes": 100,
            },
            "future_owned_bytes": 1,
            "future_cache_temp_growth_allowance_bytes": (
                DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
            ),
            "free_bytes": DEMO_MINIMUM_FREE_BYTES,
        },
    )
    validate_completed_report(fallback)

    bad_recovery = copy.deepcopy(report)
    bad_recovery["sharded_demo"]["canonical_interrupted_resume"][
        "equality"
    ]["logical_frames_bytes_equal"] = False
    with pytest.raises(AssertionError, match="byte-identical"):
        validate_completed_report(bad_recovery)

    bad_rss = copy.deepcopy(report)
    bad_rss["scale"]["profiles"][0]["benchmark"]["children"][
        "configured-workers"
    ]["rss"]["complete"] = False
    with pytest.raises(AssertionError, match="under-cap RSS"):
        validate_completed_report(bad_rss)

    training_only_rss = copy.deepcopy(report)
    training_only_rss["scale"]["profiles"][0]["benchmark"]["children"][
        "configured-workers"
    ]["maximum_conservative_aggregate_process_rss_bytes"] = 600
    with pytest.raises(AssertionError, match="under-cap RSS"):
        validate_completed_report(training_only_rss)

    bad_disk = copy.deepcopy(report)
    bad_disk["sharded_demo"]["benchmark"]["children"]["one-worker"][
        "disk_usage"
    ]["peak_total_bytes"] = DEMO_SESSION_CAP_BYTES + 1
    with pytest.raises(AssertionError, match="hard cap"):
        validate_completed_report(bad_disk)

    bad_session_disk = copy.deepcopy(report)
    bad_session_disk["sharded_demo"]["benchmark"][
        "session_disk_usage"
    ]["sample_count"] = 0
    with pytest.raises(AssertionError, match="disk evidence"):
        validate_completed_report(bad_session_disk)

    bad_active_data = copy.deepcopy(report)
    bad_active_data["sharded_demo"]["benchmark"]["children"][
        "configured-workers"
    ]["active_data_buffers"]["queued_bytes"] = 1
    with pytest.raises(AssertionError, match="active-data"):
        validate_completed_report(bad_active_data)

    bad_checkpoint_gate = copy.deepcopy(report)
    bad_checkpoint_gate["sharded_demo"]["benchmark"]["children"][
        "configured-workers"
    ]["checkpoint_resource_preflight"]["check_count"] = 0
    with pytest.raises(AssertionError, match="checkpoint resource-preflight"):
        validate_completed_report(bad_checkpoint_gate)

    bad_gate = copy.deepcopy(report)
    bad_gate["hard_gate_observations"][0]["accepted"] = False
    with pytest.raises(AssertionError, match="nonselection hard-gate"):
        validate_completed_report(bad_gate)

    missing_test_control = copy.deepcopy(report)
    missing_test_control["hard_gate_observations"][0][
        "observed_owned_byte_breakdown"
    ]["pytest_test_control_bytes"] = 0
    with pytest.raises(AssertionError, match="owned-byte accounting"):
        validate_completed_report(missing_test_control)

    disabled_test_control = copy.deepcopy(report)
    disabled_test_control["protocol"]["pytest_test_control_accounting"][
        "included_in_every_hard_gate"
    ] = False
    with pytest.raises(AssertionError, match="hard disk thresholds"):
        validate_completed_report(disabled_test_control)

    changed_cache_allowance = copy.deepcopy(report)
    changed_cache_allowance["protocol"][
        "future_cache_temp_growth_allowance_bytes"
    ] = 0
    with pytest.raises(AssertionError, match="hard disk thresholds"):
        validate_completed_report(changed_cache_allowance)

    omitted_future_growth = copy.deepcopy(report)
    omitted_future_growth["hard_gate_observations"].insert(
        0,
        {
            "label": "sharded-demo:before-benchmark",
            "accepted": True,
            "observed_owned_bytes": 100,
            "observed_owned_byte_breakdown": {
                "manual_session_bytes": 60,
                "pytest_test_control_bytes": 40,
                "total_bytes": 100,
            },
            "future_owned_bytes": 10,
            "future_cache_temp_growth_allowance_bytes": (
                DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
            ),
            "predicted_growth_bytes": (
                DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES + 9
            ),
            "predicted_peak_owned_bytes": (
                DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES + 109
            ),
            "free_bytes": DEMO_MINIMUM_FREE_BYTES,
        },
    )
    with pytest.raises(AssertionError, match="omits future owned bytes"):
        validate_completed_report(omitted_future_growth)

    missing_prediction = copy.deepcopy(report)
    missing_prediction["hard_gate_observations"].insert(
        0,
        {
            "label": "sharded-demo:before-benchmark",
            "accepted": True,
            "observed_owned_bytes": 100,
            "observed_owned_byte_breakdown": {
                "manual_session_bytes": 60,
                "pytest_test_control_bytes": 40,
                "total_bytes": 100,
            },
            "future_owned_bytes": 0,
            "future_cache_temp_growth_allowance_bytes": (
                DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
            ),
            "free_bytes": DEMO_MINIMUM_FREE_BYTES,
        },
    )
    with pytest.raises(AssertionError, match="disk prediction"):
        validate_completed_report(missing_prediction)

    bad_selection = copy.deepcopy(report)
    bad_selection["scale"]["selection_attempts"][0]["accepted"] = False
    bad_selection["scale"]["selection_attempts"][0]["reason"] = "refused"
    with pytest.raises(AssertionError, match="first accepted candidate"):
        validate_completed_report(bad_selection)


def test_completed_report_requires_every_overhead_model_identity() -> None:
    report = _completed_report()
    validate_completed_report(report)

    missing = copy.deepcopy(report)
    missing["checkpoint_overhead"]["retained_models"].pop()
    with pytest.raises(AssertionError, match="retained model identities"):
        validate_completed_report(missing)

    wrong_path = copy.deepcopy(report)
    wrong_path["checkpoint_overhead"]["retained_models"][2][
        "relative_path"
    ] = "reports/models/unrelated.json"
    with pytest.raises(AssertionError, match="retained model identity"):
        validate_completed_report(wrong_path)

    invalid_hash = copy.deepcopy(report)
    invalid_hash["checkpoint_overhead"]["retained_models"][0][
        "sha256"
    ] = "G" * 64
    with pytest.raises(AssertionError, match="retained model identity"):
        validate_completed_report(invalid_hash)


def test_final_bundle_reopens_and_hashes_every_retained_model(
    demo_workspace: Path,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="9" * 24,
    )
    report = _completed_report()
    descriptors: list[dict[str, object]] = []
    descriptors.extend(
        report["sharded_demo"]["benchmark"]["retained_models"].values()
    )
    for profile in report["scale"]["profiles"]:
        descriptors.extend(
            profile["benchmark"]["retained_models"].values()
        )
    descriptors.extend(report["checkpoint_overhead"]["retained_models"])

    for descriptor in descriptors:
        relative = str(descriptor["relative_path"])
        payload = canonical_json_bytes({"retained_model": relative})
        descriptor["size_bytes"] = len(payload)
        descriptor["sha256"] = hashlib.sha256(payload).hexdigest()
        destination = session.root / relative
        session.register(
            destination,
            "final-demo-model",
            False,
            expected_absent=True,
        )
        destination.write_bytes(payload)
        destination.chmod(0o600)

    configured_model = report["sharded_demo"]["benchmark"][
        "retained_models"
    ]["configured-workers"]
    for snapshot in ("baseline", "resumed"):
        report["sharded_demo"]["canonical_interrupted_resume"][snapshot][
            "model_json"
        ] = {
            "size_bytes": configured_model["size_bytes"],
            "sha256": configured_model["sha256"],
        }

    validate_completed_report(report)
    session.validate_retained_bundle(report)
    session.publish_report(report)
    published_bytes = session.report_path.read_bytes()
    published = json.loads(published_bytes)
    session.validate_retained_bundle(
        published,
        expected_report_bytes=published_bytes,
    )

    tampered_path = session.root / str(
        descriptors[0]["relative_path"]
    )
    tampered_path.write_bytes(b"tampered")
    with pytest.raises(AssertionError, match="byte identity changed"):
        session.validate_retained_bundle(published)


def test_completed_report_binds_every_public_run_to_current_implementation() -> None:
    report = _completed_report()
    validate_completed_report(report)

    wrong_inventory = copy.deepcopy(report)
    wrong_inventory["implementation_inventory"]["source_tree_digest"] = "0" * 64
    with pytest.raises(
        AssertionError,
        match="implementation inventory differs",
    ):
        validate_completed_report(wrong_inventory)

    wrong_benchmark_child = copy.deepcopy(report)
    wrong_benchmark_child["scale"]["profiles"][1]["benchmark"]["children"][
        "configured-workers"
    ]["implementation_source_tree_digest"] = "1" * 64
    with pytest.raises(
        AssertionError,
        match="implementation digest differs",
    ):
        validate_completed_report(wrong_benchmark_child)

    wrong_interruption = copy.deepcopy(report)
    wrong_interruption["sharded_demo"]["canonical_interrupted_resume"][
        "implementation_source_tree_digest"
    ] = "2" * 64
    with pytest.raises(
        AssertionError,
        match="interrupted/resume implementation digest differs",
    ):
        validate_completed_report(wrong_interruption)

    wrong_overhead = copy.deepcopy(report)
    wrong_overhead["checkpoint_overhead"]["runs"][0][
        "implementation_source_tree_digest"
    ] = "3" * 64
    with pytest.raises(
        AssertionError,
        match="retained model identity",
    ):
        validate_completed_report(wrong_overhead)


def test_completed_session_removes_only_authenticated_empty_scratch(
    demo_workspace: Path,
) -> None:
    nonce = "1" * 24
    session, marker_path, marker = _manual_session(
        demo_workspace,
        nonce=nonce,
    )
    root = session.root

    obstruction = root / "scratch" / "preserve"
    obstruction.write_bytes(b"not empty")
    with pytest.raises(AssertionError, match="scratch is not empty"):
        session.cleanup_empty_session_scratch()
    assert obstruction.read_bytes() == b"not empty"
    obstruction.unlink()

    original_marker = marker_path.read_bytes()
    marker_path.write_bytes(canonical_json_bytes({**marker, "nonce": "2" * 24}))
    marker_path.chmod(0o600)
    with pytest.raises(AssertionError, match="ownership marker changed"):
        session.cleanup_empty_session_scratch()
    assert (root / "scratch").is_dir()
    marker_path.write_bytes(original_marker)
    marker_path.chmod(0o600)

    session.cleanup_empty_session_scratch()
    assert not (root / "scratch").exists()
    inventory = json.loads(session.inventory_path.read_bytes())
    scratch_entry = next(
        entry
        for entry in inventory["entries"]
        if entry["relative_path"] == "scratch"
    )
    assert scratch_entry == {
        "relative_path": "scratch",
        "kind": "session-scratch",
        "disposable": True,
        "state": "removed",
    }
    assert [
        entry
        for entry in inventory["entries"]
        if entry["disposable"] is True and entry["state"] == "live"
    ] == []


def test_manual_session_counts_outer_test_control_and_reserves_checkpoint_cap(
    demo_workspace: Path,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="7" * 24,
    )
    before = session._owned_byte_observation()
    assert before["pytest_test_control_bytes"] > 0
    assert before["total_bytes"] == (
        before["manual_session_bytes"]
        + before["pytest_test_control_bytes"]
    )
    probe = (
        session.test_control_root
        / "tmp"
        / f"manual-accounting-probe-{os.getpid()}"
    )
    payload = b"x" * 4096
    probe.write_bytes(payload)
    try:
        after = session._owned_byte_observation()
        assert after["pytest_test_control_bytes"] == (
            before["pytest_test_control_bytes"] + len(payload)
        )
        assert session.product_demo_retained_cap_bytes() == (
            DEMO_SESSION_CAP_BYTES
            - after["pytest_test_control_bytes"]
        )
    finally:
        probe.unlink()


def test_failed_command_outputs_are_bound_before_exact_cleanup(
    demo_workspace: Path,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="8" * 24,
    )
    created = session.root / "failed-command-output"
    absent = session.root / "command-output-never-created"
    session.register(
        created,
        "failed-command-output",
        True,
        expected_absent=True,
    )
    session.register(
        absent,
        "absent-command-output",
        True,
        expected_absent=True,
    )
    created.mkdir(mode=0o700)
    (created / "failure-evidence.txt").write_bytes(b"retained until cleanup")

    session.finalize_command_outputs(
        (created, absent),
        completed=True,
        primary_error=None,
    )

    assert not created.exists()
    assert not absent.exists()


def test_failed_command_tree_with_worker_authority_is_retained(
    demo_workspace: Path,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="a" * 24,
    )
    target = session.root / "failed-command-output"
    session.register(
        target,
        "failed-command-output",
        True,
        expected_absent=True,
    )
    scratch = target / "scratch"
    scratch.mkdir(mode=0o700, parents=True)
    registry = scratch / "worker-registry.json"
    registry.write_bytes(b"preserved worker authority")
    registry.chmod(0o600)
    primary = AssertionError("public command failed")

    session.finalize_command_outputs(
        (target,),
        completed=False,
        primary_error=primary,
    )

    assert target.is_dir()
    assert registry.read_bytes() == b"preserved worker authority"
    assert session._identities["failed-command-output"].matches(
        os.lstat(target)
    )


def test_failed_command_binding_refusal_does_not_mask_primary(
    demo_workspace: Path,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="b" * 24,
    )
    target = session.root / "failed-command-output"
    session.register(
        target,
        "failed-command-output",
        True,
        expected_absent=True,
    )
    target.symlink_to("scratch", target_is_directory=True)
    primary = AssertionError("public command failed")

    session.finalize_command_outputs(
        (target,),
        completed=False,
        primary_error=primary,
    )

    assert str(primary) == "public command failed"
    assert "is a symlink" in "\n".join(primary.__notes__)
    assert target.is_symlink()


def test_failed_command_output_binding_refuses_symlink_adoption(
    demo_workspace: Path,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="9" * 24,
    )
    target = session.root / "failed-command-output"
    session.register(
        target,
        "failed-command-output",
        True,
        expected_absent=True,
    )
    target.symlink_to("scratch", target_is_directory=True)

    with pytest.raises(AssertionError, match="is a symlink"):
        session.bind_if_present(target)
    assert target.is_symlink()


@pytest.mark.parametrize("target_kind", ("regular", "directory"))
def test_general_cleanup_refuses_same_name_replacement(
    demo_workspace: Path,
    target_kind: str,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="3" * 24,
    )
    target = session.root / "owned-target"
    if target_kind == "directory":
        target.mkdir(mode=0o700)
        (target / "original").write_bytes(b"original")
    else:
        target.write_bytes(b"original")
    session.register(target, "adversarial-disposable", True)

    displaced = session.root / "displaced-original"
    target.rename(displaced)
    if target_kind == "directory":
        target.mkdir(mode=0o700)
        (target / "replacement").write_bytes(b"replacement")
    else:
        target.write_bytes(b"replacement")

    with pytest.raises(AssertionError, match="replaced before cleanup"):
        session.cleanup(target)
    if target_kind == "directory":
        assert (target / "replacement").read_bytes() == b"replacement"
        assert (displaced / "original").read_bytes() == b"original"
    else:
        assert target.read_bytes() == b"replacement"
        assert displaced.read_bytes() == b"original"


@pytest.mark.parametrize("target_kind", ("regular", "directory"))
def test_general_cleanup_preserves_replacement_raced_during_quarantine(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="4" * 24,
    )
    target = session.root / "owned-target"
    if target_kind == "directory":
        target.mkdir(mode=0o700)
        (target / "original").write_bytes(b"original")
    else:
        target.write_bytes(b"original")
    session.register(target, "adversarial-disposable", True)
    displaced = session.root / "displaced-original"
    real_rename = os.rename
    real_atomic_rename = (
        owned_cleanup_module.atomic_rename_noreplace_at
    )
    raced = False

    def swap_before_quarantine(
        parent_fd: int,
        source: str,
        destination: str,
    ) -> None:
        nonlocal raced
        if source == target.name and not raced:
            raced = True
            real_rename(
                source,
                displaced.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            if target_kind == "directory":
                os.mkdir(source, mode=0o700, dir_fd=parent_fd)
                replacement_fd = os.open(
                    source,
                    os.O_RDONLY
                    | getattr(os, "O_DIRECTORY", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=parent_fd,
                )
                os.close(replacement_fd)
            else:
                replacement_fd = os.open(
                    source,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=parent_fd,
                )
                try:
                    os.write(replacement_fd, b"replacement")
                finally:
                    os.close(replacement_fd)
        real_atomic_rename(parent_fd, source, destination)

    monkeypatch.setattr(
        owned_cleanup_module,
        "atomic_rename_noreplace_at",
        swap_before_quarantine,
    )
    with pytest.raises(AssertionError, match="changed during private quarantine"):
        session.cleanup(target)
    assert raced is True
    assert displaced.exists()
    assert target.exists()
    if target_kind == "regular":
        assert displaced.read_bytes() == b"original"
        assert target.read_bytes() == b"replacement"


@pytest.mark.parametrize("target_kind", ("regular", "directory"))
def test_general_cleanup_refuses_original_name_recreated_after_final_verify(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="6" * 24,
    )
    target = session.root / "owned-target"
    if target_kind == "directory":
        target.mkdir(mode=0o700)
    else:
        target.write_bytes(b"original")
    session.register(target, "adversarial-disposable", True)
    recreated = False

    if target_kind == "directory":
        real_remove = os.rmdir

        def recreate_before_remove(
            name: str,
            *,
            dir_fd: int | None = None,
        ) -> None:
            nonlocal recreated
            if name.startswith(".owned-cleanup-") and not recreated:
                recreated = True
                assert dir_fd is not None
                os.mkdir(target.name, mode=0o700, dir_fd=dir_fd)
            real_remove(name, dir_fd=dir_fd)

        monkeypatch.setattr(
            owned_cleanup_module.os,
            "rmdir",
            recreate_before_remove,
        )
    else:
        real_remove = os.unlink

        def recreate_before_remove(
            name: str,
            *,
            dir_fd: int | None = None,
        ) -> None:
            nonlocal recreated
            if name.startswith(".owned-cleanup-") and not recreated:
                recreated = True
                assert dir_fd is not None
                replacement_fd = os.open(
                    target.name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=dir_fd,
                )
                try:
                    os.write(replacement_fd, b"replacement")
                finally:
                    os.close(replacement_fd)
            real_remove(name, dir_fd=dir_fd)

        monkeypatch.setattr(
            owned_cleanup_module.os,
            "unlink",
            recreate_before_remove,
        )

    with pytest.raises(
        AssertionError,
        match="original name was recreated",
    ):
        session.cleanup(target)
    assert recreated is True
    assert target.exists()
    if target_kind == "regular":
        assert target.read_bytes() == b"replacement"


@pytest.mark.parametrize("target_kind", ("regular", "directory", "symlink"))
def test_atomic_quarantine_collision_preserves_colliding_object_and_retries(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    parent_fd = os.open(
        demo_workspace,
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0),
    )
    target = demo_workspace / f"collision-target-{target_kind}"
    collision = demo_workspace / f"collision-preserve-{target_kind}"
    collision.write_bytes(b"must-survive")
    if target_kind == "directory":
        target.mkdir(mode=0o700)
    elif target_kind == "symlink":
        target.symlink_to("nonexistent-owned-test-target")
    else:
        target.write_bytes(b"owned")
    if target_kind == "symlink":
        identity = owned_cleanup_module.OwnedIdentity.from_stat(
            os.lstat(target)
        )
    else:
        identity = owned_cleanup_module.capture_identity_at(
            parent_fd,
            target.name,
            description=f"collision test {target_kind}",
        )
    real_private_name = owned_cleanup_module._private_quarantine_name
    injected = False

    def collide_once(descriptor: int) -> str:
        nonlocal injected
        if not injected:
            injected = True
            return collision.name
        return real_private_name(descriptor)

    monkeypatch.setattr(
        owned_cleanup_module,
        "_private_quarantine_name",
        collide_once,
    )
    try:
        if target_kind == "symlink":
            owned_cleanup_module._quarantine_remove_symlink_at(
                parent_fd,
                target.name,
                identity,
                description="owned symlink collision test",
            )
        else:
            owned_cleanup_module.quarantine_remove_at(
                parent_fd,
                target.name,
                identity,
                description=f"owned {target_kind} collision test",
            )
    finally:
        os.close(parent_fd)

    assert injected is True
    assert not os.path.lexists(target)
    assert collision.read_bytes() == b"must-survive"


def test_atomic_quarantine_restore_never_overwrites_original_name_racer(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _, _ = _manual_session(
        demo_workspace,
        nonce="8" * 24,
    )
    target = session.root / "owned-target"
    target.write_bytes(b"original")
    session.register(target, "adversarial-disposable", True)
    displaced = session.root / "displaced-original"
    real_namespace_rename = os.rename
    real_atomic_rename = (
        owned_cleanup_module.atomic_rename_noreplace_at
    )
    moved_replacement = False
    injected_restore_racer = False

    def race_move_and_restore(
        parent_fd: int,
        source: str,
        destination: str,
    ) -> None:
        nonlocal moved_replacement, injected_restore_racer
        if source == target.name and not moved_replacement:
            moved_replacement = True
            real_namespace_rename(
                source,
                displaced.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            replacement_fd = os.open(
                source,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=parent_fd,
            )
            try:
                os.write(replacement_fd, b"quarantined-replacement")
            finally:
                os.close(replacement_fd)
        elif (
            source.startswith(".owned-cleanup-")
            and destination == target.name
            and not injected_restore_racer
        ):
            injected_restore_racer = True
            racer_fd = os.open(
                destination,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=parent_fd,
            )
            try:
                os.write(racer_fd, b"original-name-racer")
            finally:
                os.close(racer_fd)
        real_atomic_rename(parent_fd, source, destination)

    monkeypatch.setattr(
        owned_cleanup_module,
        "atomic_rename_noreplace_at",
        race_move_and_restore,
    )
    with pytest.raises(AssertionError, match="changed during private quarantine"):
        session.cleanup(target)

    assert moved_replacement is True
    assert injected_restore_racer is True
    assert target.read_bytes() == b"original-name-racer"
    assert displaced.read_bytes() == b"original"
    quarantines = tuple(session.root.glob(".owned-cleanup-*"))
    assert len(quarantines) == 1
    assert quarantines[0].read_bytes() == b"quarantined-replacement"


def test_atomic_quarantine_fails_closed_without_exclusive_host_rename(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = demo_workspace / "unsupported-source"
    source.write_bytes(b"preserve")
    parent_fd = os.open(
        demo_workspace,
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0),
    )

    class UnsupportedLibc:
        pass

    monkeypatch.setattr(
        owned_cleanup_module.ctypes,
        "CDLL",
        lambda *args, **kwargs: UnsupportedLibc(),
    )
    try:
        with pytest.raises(OSError) as failure:
            owned_cleanup_module.atomic_rename_noreplace_at(
                parent_fd,
                source.name,
                "unsupported-target",
            )
    finally:
        os.close(parent_fd)
    assert failure.value.errno == errno.ENOTSUP
    assert source.read_bytes() == b"preserve"
    assert not (demo_workspace / "unsupported-target").exists()


@pytest.mark.parametrize("special_kind", ("socket", "fifo"))
def test_fixture_cleanup_preflights_special_tree_before_deleting_marker(
    demo_workspace: Path,
    special_kind: str,
) -> None:
    root = demo_workspace / f"p-{special_kind[0]}"
    root.mkdir(mode=0o700)
    marker_bytes = canonical_json_bytes(
        {
            "kind": "preflight-special-fixture",
            "special_kind": special_kind,
        }
    )
    marker = root / "OWNERSHIP.json"
    marker.write_bytes(marker_bytes)
    marker.chmod(0o600)
    disposable = root / "ordinary.bin"
    disposable.write_bytes(b"must-remain")
    nested = root / "n"
    nested.mkdir(mode=0o700)
    endpoint = nested / "e"
    parent_fd = os.open(
        demo_workspace,
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
    )
    identity = owned_cleanup_module.capture_identity_at(
        parent_fd,
        root.name,
        description=f"{special_kind} preflight fixture",
    )
    bound_socket: socket.socket | None = None
    try:
        if special_kind == "socket":
            bound_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            endpoint_parent_fd = os.open(
                nested,
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
            )
            saved_directory_fd = os.open(
                ".",
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_CLOEXEC", 0),
            )
            try:
                os.fchdir(endpoint_parent_fd)
                try:
                    bound_socket.bind(endpoint.name)
                except OSError as exc:
                    if exc.errno == errno.EPERM:
                        pytest.skip(
                            "host sandbox forbids creating a Unix socket"
                        )
                    raise
            finally:
                os.fchdir(saved_directory_fd)
                os.close(saved_directory_fd)
                os.close(endpoint_parent_fd)
        else:
            os.mkfifo(endpoint, mode=0o600)

        with pytest.raises(
            AssertionError,
            match="special filesystem object",
        ):
            owned_cleanup_module.quarantine_remove_at(
                parent_fd,
                root.name,
                identity,
                description=f"{special_kind} preflight fixture",
                validate_opened=lambda descriptor: _assert_marker_at(
                    descriptor,
                    marker_bytes,
                ),
            )

        assert identity.matches(
            os.stat(
                root.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        )
        assert marker.read_bytes() == marker_bytes
        assert stat.S_IMODE(marker.stat().st_mode) == 0o600
        assert disposable.read_bytes() == b"must-remain"
        endpoint_metadata = os.lstat(endpoint)
        if special_kind == "socket":
            assert stat.S_ISSOCK(endpoint_metadata.st_mode)
        else:
            assert stat.S_ISFIFO(endpoint_metadata.st_mode)
        assert tuple(root.glob(".owned-cleanup-*")) == ()
    finally:
        if bound_socket is not None:
            bound_socket.close()
        if os.path.lexists(endpoint):
            os.unlink(endpoint)
        os.close(parent_fd)


def test_fixture_cleanup_mid_failure_preserves_authentication_marker(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = demo_workspace / "mid-failure"
    root.mkdir(mode=0o700)
    marker_bytes = canonical_json_bytes(
        {"kind": "mid-cleanup-failure-fixture"}
    )
    marker = root / "OWNERSHIP.json"
    marker.write_bytes(marker_bytes)
    marker.chmod(0o600)
    disposable = root / "a-disposable.bin"
    disposable.write_bytes(b"may-be-removed")
    failing = root / "z-failure.bin"
    failing.write_bytes(b"must-remain")
    parent_fd = os.open(
        demo_workspace,
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
    )
    identity = owned_cleanup_module.capture_identity_at(
        parent_fd,
        root.name,
        description="mid-cleanup failure fixture",
    )
    real_atomic_rename = (
        owned_cleanup_module.atomic_rename_noreplace_at
    )
    injected = False

    def fail_during_disposable_cleanup(
        descriptor: int,
        source: str,
        destination: str,
    ) -> None:
        nonlocal injected
        if source == failing.name:
            injected = True
            raise OSError(errno.EIO, "injected mid-cleanup failure")
        real_atomic_rename(descriptor, source, destination)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                owned_cleanup_module,
                "atomic_rename_noreplace_at",
                fail_during_disposable_cleanup,
            )
            with pytest.raises(OSError) as failure:
                owned_cleanup_module.quarantine_remove_at(
                    parent_fd,
                    root.name,
                    identity,
                    description="mid-cleanup failure fixture",
                    validate_opened=lambda descriptor: _assert_marker_at(
                        descriptor,
                        marker_bytes,
                    ),
                )
        assert failure.value.errno == errno.EIO
        assert injected is True
        assert not disposable.exists()
        assert failing.read_bytes() == b"must-remain"
        assert marker.read_bytes() == marker_bytes
        assert stat.S_IMODE(marker.stat().st_mode) == 0o600
        restored_fd = os.open(
            root.name,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
        try:
            assert identity.matches(os.fstat(restored_fd))
            _assert_marker_at(restored_fd, marker_bytes)
        finally:
            os.close(restored_fd)
        assert tuple(demo_workspace.glob(".owned-cleanup-*")) == ()
    finally:
        os.close(parent_fd)
