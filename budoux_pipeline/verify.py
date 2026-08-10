"""Read-only end-to-end artifact verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import sys
from pathlib import Path
from typing import Any, Mapping

from .audit_runner import (
    AUDIT_ALGORITHM_VERSION,
    AUDIT_RUNNER_SCHEMA_VERSION,
    auditor_source_sha256,
    should_audit_frozen_state,
)
from .checkpoint import read_current_checkpoint
from .config import ResolvedConfig
from .encoding import scan_encoded_source_for_preflight, scan_source
from .events import EventLog
from .fsutil import canonical_json_bytes
from .integrity import implementation_inventory, sha256_file
from .model import build_weights_and_model
from .numerics import checkpoint_topology_manifest
from .resources import SHARD_CORPUS_METADATA_RESERVATION_BYTES
from .runfiles import (
    WORKING_REGISTRY_NAME,
    WORKING_TRANSACTION_NAME,
    load_run_manifest,
    open_run_scratch,
    verify_package_inventory_continuity,
    verify_run_scratch_binding,
)
from .storage import read_catalogue_feature
from .telemetry import (
    RSS_MAX_SAMPLE_GAP_NS,
    RSS_REPORT_SCHEMA_VERSION,
    RSS_SAMPLE_INTERVAL_NS,
)
from .workers import (
    WORKER_REGISTRY_NAME,
    WORKER_STARTING_MARKER_NAME,
)


class VerificationError(RuntimeError):
    pass


STAGES = (
    "01-encoded",
    "02-conflicts",
    "03-catalogue",
    "04-groups",
    "05-shards",
)
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COORDINATOR_IDENTITY_RE = re.compile(
    r"^coordinator:[0-9a-f]{24}$"
)
_WORKER_IDENTITY_RE = re.compile(
    r"^([0-9a-f]{32}):worker:(0|[1-9][0-9]*)$"
)
_RSS_REPORT_FIELDS = frozenset({
    "schema_version",
    "measurement",
    "sampling_interval_ns",
    "maximum_allowed_sample_gap_ns",
    "cap_bytes",
    "maximum_cohort_sum_bytes",
    "samples",
    "complete",
    "final_identities",
    "identity_summaries",
    "cadence_observed",
    "cap_observed",
    "violations",
})
_RSS_IDENTITY_SUMMARY_FIELDS = frozenset({
    "identity",
    "pid",
    "role",
    "sample_count",
    "first_monotonic_ns",
    "last_monotonic_ns",
    "maximum_gap_ns",
    "final",
})
_STAGE_MANIFEST_FIELDS = frozenset({
    "schema_version",
    "stage",
    "canonical_configuration_hash",
    "implementation_source_digest",
    "runtime_fingerprint",
    "resolved_source_hash",
    "resolved_source_identity",
    "parent_stage_manifest_hash",
    "input_identities",
    "outputs",
    "record_counts",
    "ordering_parameters",
})


def _verify_rss_report(
    report: object,
    *,
    expected_cap_bytes: int,
    expected_workers: int,
) -> None:
    """Require the exact complete, under-cap training cohort report."""

    if not isinstance(report, dict) or set(report) != _RSS_REPORT_FIELDS:
        raise VerificationError("training RSS report fields are invalid")
    maximum = report.get("maximum_cohort_sum_bytes")
    samples = report.get("samples")
    identities = report.get("final_identities")
    summaries = report.get("identity_summaries")
    if (
        report.get("schema_version") != RSS_REPORT_SCHEMA_VERSION
        or report.get("measurement")
        != "conservative_observational_process_high_water_cohort"
        or report.get("sampling_interval_ns") != RSS_SAMPLE_INTERVAL_NS
        or report.get("maximum_allowed_sample_gap_ns")
        != RSS_MAX_SAMPLE_GAP_NS
        or type(report.get("cap_bytes")) is not int
        or report["cap_bytes"] != expected_cap_bytes
        or type(maximum) is not int
        or not 0 < maximum <= expected_cap_bytes
        or type(samples) is not int
        or samples < 2 * (expected_workers + 1)
        or report.get("complete") is not True
        or report.get("cadence_observed") is not True
        or report.get("cap_observed") is not True
        or report.get("violations") != []
        or not isinstance(identities, list)
        or identities != sorted(identities)
        or len(identities) != expected_workers + 1
        or len(set(identities)) != len(identities)
        or not all(isinstance(identity, str) for identity in identities)
        or not isinstance(summaries, list)
        or len(summaries) != expected_workers + 1
    ):
        raise VerificationError(
            "training RSS report is not a complete under-cap observation"
        )
    summary_identities: list[str] = []
    summary_pids: set[int] = set()
    summary_sample_count = 0
    for summary in summaries:
        if (
            not isinstance(summary, dict)
            or set(summary) != _RSS_IDENTITY_SUMMARY_FIELDS
            or not isinstance(summary.get("identity"), str)
            or type(summary.get("pid")) is not int
            or summary["pid"] <= 0
            or summary.get("role") not in {"coordinator", "worker"}
            or type(summary.get("sample_count")) is not int
            or summary["sample_count"] < 2
            or type(summary.get("first_monotonic_ns")) is not int
            or summary["first_monotonic_ns"] <= 0
            or type(summary.get("last_monotonic_ns")) is not int
            or summary["last_monotonic_ns"]
            < summary["first_monotonic_ns"]
            or type(summary.get("maximum_gap_ns")) is not int
            or not 0
            <= summary["maximum_gap_ns"]
            <= RSS_MAX_SAMPLE_GAP_NS
            or summary.get("final") is not True
        ):
            raise VerificationError(
                "training RSS report cadence summary is invalid"
            )
        span = (
            summary["last_monotonic_ns"]
            - summary["first_monotonic_ns"]
        )
        if (
            summary["maximum_gap_ns"] > span
            or span
            > summary["maximum_gap_ns"] * (
                summary["sample_count"] - 1
            )
        ):
            raise VerificationError(
                "training RSS report cadence summary is inconsistent"
            )
        summary_identities.append(summary["identity"])
        summary_pids.add(summary["pid"])
        summary_sample_count += summary["sample_count"]
    if (
        summary_identities != sorted(summary_identities)
        or summary_identities != identities
        or len(summary_pids) != len(summaries)
        or summary_sample_count != samples
    ):
        raise VerificationError(
            "training RSS report cadence cohort is invalid"
        )
    coordinators = [
        identity
        for identity in identities
        if _COORDINATOR_IDENTITY_RE.fullmatch(identity) is not None
    ]
    worker_matches = [
        match
        for identity in identities
        if (match := _WORKER_IDENTITY_RE.fullmatch(identity)) is not None
    ]
    if len(coordinators) != 1 or len(worker_matches) != expected_workers:
        raise VerificationError(
            "training RSS report process cohort is invalid"
        )
    summaries_by_identity = {
        summary["identity"]: summary for summary in summaries
    }
    if (
        summaries_by_identity[coordinators[0]]["role"] != "coordinator"
        or any(
            summaries_by_identity[match.group(0)]["role"] != "worker"
            for match in worker_matches
        )
    ):
        raise VerificationError(
            "training RSS report process roles are invalid"
        )
    nonces = {match.group(1) for match in worker_matches}
    worker_ids = {int(match.group(2)) for match in worker_matches}
    if (
        len(nonces) != 1
        or worker_ids != set(range(expected_workers))
    ):
        raise VerificationError(
            "training RSS report worker cohort is invalid"
        )


def _canonical(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise VerificationError(f"{path} is not a regular file")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise VerificationError(f"{path} is not a regular file")
            pieces: list[bytes] = []
            while True:
                block = os.read(fd, 1024 * 1024)
                if not block:
                    break
                pieces.append(block)
            raw = b"".join(pieces)
        finally:
            os.close(fd)
    except OSError as exc:
        raise VerificationError(f"cannot safely read {path}") from exc
    value = json.loads(raw)
    if not isinstance(value, dict) or canonical_json_bytes(value) != raw:
        raise VerificationError(f"{path} is not canonical JSON")
    return value, raw


def _tree_inventory(root: Path) -> tuple[set[str], set[str]]:
    """Return regular files/directories while refusing every special entry."""

    files: set[str] = set()
    directories: set[str] = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                relative = path.relative_to(root).as_posix()
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    raise VerificationError(
                        f"unsafe symlink in preparation stage: {relative}"
                    )
                if stat.S_ISDIR(info.st_mode):
                    directories.add(relative)
                    pending.append(path)
                elif stat.S_ISREG(info.st_mode):
                    files.add(relative)
                else:
                    raise VerificationError(
                        f"unsafe special entry in preparation stage: {relative}"
                    )
    return files, directories


def _verify_preparation(
    run_dir: Path,
    *,
    config_hash: str,
    implementation_digest: str,
    runtime_fingerprint: Mapping[str, Any],
    source_hash: str,
    hash_buffer_bytes: int,
) -> dict[str, Any]:
    parent_hash = "0" * 64
    hashes: dict[str, str] = {}
    manifests: dict[str, dict[str, Any]] = {}
    for name in STAGES:
        stage = run_dir / "prepared" / name
        if stage.is_symlink() or not stage.is_dir():
            raise VerificationError(f"preparation stage is missing or unsafe: {name}")
        manifest, raw = _canonical(stage / "MANIFEST.json")
        expected = {
            "schema_version": 1,
            "stage": name,
            "canonical_configuration_hash": config_hash,
            "implementation_source_digest": implementation_digest,
            "resolved_source_hash": source_hash,
            "parent_stage_manifest_hash": parent_hash,
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise VerificationError(f"preparation {name} identity mismatch: {key}")
        if (
            set(manifest) != _STAGE_MANIFEST_FIELDS
            or not isinstance(manifest.get("input_identities"), dict)
            or not isinstance(manifest.get("record_counts"), dict)
            or not isinstance(manifest.get("ordering_parameters"), dict)
        ):
            raise VerificationError(
                f"preparation {name} manifest fields are invalid"
            )
        if manifest.get("runtime_fingerprint") != dict(runtime_fingerprint):
            raise VerificationError(f"preparation {name} runtime changed")
        recorded: set[str] = set()
        ordered_paths: list[str] = []
        expected_directories: set[str] = set()
        outputs = manifest.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            raise VerificationError(
                f"preparation {name} output inventory is invalid"
            )
        for output in outputs:
            if (
                not isinstance(output, dict)
                or set(output) != {"path", "size", "sha256"}
            ):
                raise VerificationError(
                    f"invalid preparation output entry in {name}"
                )
            relative = output.get("path")
            size_value = output.get("size")
            digest_value = output.get("sha256")
            if (
                not isinstance(relative, str)
                or not relative
                or relative.startswith("/")
                or Path(relative).as_posix() != relative
                or ".." in Path(relative).parts
                or "." in Path(relative).parts
                or relative == "MANIFEST.json"
                or relative in recorded
                or type(size_value) is not int
                or size_value < 0
                or not isinstance(digest_value, str)
                or _LOWER_SHA256_RE.fullmatch(digest_value) is None
            ):
                raise VerificationError(f"unsafe preparation output in {name}")
            recorded.add(relative)
            ordered_paths.append(relative)
            parent = Path(relative).parent
            while parent != Path("."):
                expected_directories.add(parent.as_posix())
                parent = parent.parent
            artifact = stage / relative
            if artifact.is_symlink() or not artifact.is_file():
                raise VerificationError(f"missing preparation output {name}/{relative}")
            size, digest = sha256_file(
                artifact,
                buffer_bytes=hash_buffer_bytes,
            )
            if size != size_value or digest != digest_value:
                raise VerificationError(f"changed preparation output {name}/{relative}")
        if ordered_paths != sorted(ordered_paths):
            raise VerificationError(
                f"preparation output order is noncanonical in {name}"
            )
        actual_files, actual_directories = _tree_inventory(stage)
        actual = actual_files - {"MANIFEST.json"}
        if actual != recorded:
            raise VerificationError(f"unmanifested preparation output in {name}")
        if actual_directories != expected_directories:
            raise VerificationError(f"unmanifested preparation directory in {name}")
        mirror = run_dir / "manifests" / f"{name}.json"
        try:
            _, mirror_raw = _canonical(mirror)
        except (json.JSONDecodeError, VerificationError) as exc:
            raise VerificationError(
                f"preparation mirror is invalid for {name}"
            ) from exc
        if mirror_raw != raw:
            raise VerificationError(f"preparation mirror mismatch for {name}")
        parent_hash = hashlib.sha256(raw).hexdigest()
        hashes[name] = parent_hash
        manifests[name] = manifest
    catalogue_counts = manifests["03-catalogue"]["record_counts"]
    shard_counts = manifests["05-shards"]["record_counts"]
    return {
        "final_manifest_hash": parent_hash,
        "manifests": hashes,
        "feature_count": int(catalogue_counts["feature_count"]),
        "group_count": int(shard_counts["group_count"]),
        "expanded_row_count": int(shard_counts["expanded_row_count"]),
        "total_initial_mass": str(shard_counts["total_initial_mass"]),
    }


def _verify_file_hash(
    path: Path,
    expected_size: int,
    expected_hash: str,
    *,
    buffer_bytes: int,
) -> None:
    if path.is_symlink() or not path.is_file():
        raise VerificationError(f"artifact is missing or unsafe: {path.name}")
    size, digest = sha256_file(path, buffer_bytes=buffer_bytes)
    if size != expected_size or digest != expected_hash:
        raise VerificationError(f"artifact content changed: {path.name}")


def _verify_audit_reports(
    run_dir: Path,
    event_log: EventLog,
    *,
    expected_rounds: int,
) -> dict[str, Any]:
    verified = 0
    hashes: list[str] = []
    expected_auditor_source = auditor_source_sha256()
    for expected_round, payload in enumerate(
        event_log.iter_payloads(),
        start=1,
    ):
        if payload["round"] != expected_round:
            raise VerificationError("event round sequence is not contiguous")
        expected_audit = should_audit_frozen_state(
            expected_round - 1,
            final_frozen_round=expected_rounds - 1,
        )
        supplied_hash = payload["audit_report_sha256"]
        if expected_audit != (supplied_hash is not None):
            raise VerificationError("event audit schedule or reference changed")
        if supplied_hash is None:
            continue
        report_path = (
            run_dir
            / "reports"
            / f"audit-round-{expected_round:010d}.json"
        )
        try:
            info = os.lstat(report_path)
        except FileNotFoundError as exc:
            raise VerificationError("referenced audit report is missing") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise VerificationError("referenced audit report is unsafe")
        report, raw = _canonical(report_path)
        if hashlib.sha256(raw).hexdigest() != supplied_hash:
            raise VerificationError("referenced audit report hash changed")
        if (
            report.get("schema_version") != AUDIT_RUNNER_SCHEMA_VERSION
            or report.get("algorithm_version") != AUDIT_ALGORITHM_VERSION
            or report.get("auditor_source_sha256")
            != expected_auditor_source
            or report.get("frozen_round") != expected_round - 1
            or report.get("accepted") is not True
        ):
            raise VerificationError("referenced audit report identity changed")
        selected = report.get("selected")
        if not isinstance(selected, dict) or (
            selected.get("feature_id") != payload["selected_feature_id"]
            or selected.get("polarity") != payload["polarity"]
            or selected.get("observed_error_f32_le")
            != payload["weighted_error_f32_le"]
            or selected.get("observed_score_f32_le")
            != payload["score_f32_le"]
        ):
            raise VerificationError(
                "audit report and logical event observation disagree"
            )
        normalization = report.get("normalization")
        if (
            not isinstance(normalization, dict)
            or normalization.get("recorded_factor_f32_le")
            != payload["normalization_factor_f32_le"]
        ):
            raise VerificationError(
                "audit normalization and logical event disagree"
            )
        verified += 1
        hashes.append(supplied_hash)
    return {
        "schema_version": 1,
        "verified_report_count": verified,
        "report_sha256": hashes,
    }


def _verify_run_with_bound_scratch(
    config: ResolvedConfig,
    run_dir: Path,
    *,
    manifest: Mapping[str, Any],
    run_scratch_fd: int,
    scratch_dir: Path,
    observed_runtime_fingerprint: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    del run_scratch_fd
    if manifest["canonical_configuration_hash"] != config.config_hash:
        raise VerificationError("RUN configuration hash changed")
    source_config = config["source"]
    if source_config["kind"] == "encoded_tsv":
        source, _ = scan_encoded_source_for_preflight(
            config.source_path,
            label_scale=int(source_config["label_scale"]),
            feature_contract=str(source_config["feature_contract"]),
            max_record_bytes=int(
                config["preparation"]["max_record_bytes"]
            ),
            expected_identity=manifest["source_identity"],
        )
    else:
        source = scan_source(
            config.source_path,
            reject_tabs=True,
            raw_chunk_bytes=min(
                int(config["resources"]["active_data_buffer_bytes"]),
                64 * 1024,
            ),
            expected_identity=manifest["source_identity"],
        )
    observed_implementation = implementation_inventory(project_root)
    if observed_implementation != manifest["implementation_inventory"]:
        raise VerificationError("implementation source inventory changed")
    implementation_digest = observed_implementation["source_tree_digest"]
    if manifest["runtime_fingerprint"] != dict(observed_runtime_fingerprint):
        raise VerificationError("runtime or numerical fingerprint changed")

    hash_buffer_bytes = min(
        int(config["resources"]["active_data_buffer_bytes"]),
        1024 * 1024,
    )
    preparation = _verify_preparation(
        run_dir,
        config_hash=config.config_hash,
        implementation_digest=implementation_digest,
        runtime_fingerprint=observed_runtime_fingerprint,
        source_hash=source.sha256,
        hash_buffer_bytes=hash_buffer_bytes,
    )
    checkpoint = read_current_checkpoint(
        run_dir,
        weight_buffer_bytes=int(
            config["resources"]["active_data_buffer_bytes"]
        ),
    )
    if checkpoint.manifest["configuration_hash"] != config.config_hash:
        raise VerificationError("checkpoint configuration changed")
    if checkpoint.manifest["implementation_digest"] != implementation_digest:
        raise VerificationError("checkpoint implementation changed")
    if checkpoint.manifest["runtime_fingerprint"] != dict(
        observed_runtime_fingerprint
    ):
        raise VerificationError("checkpoint runtime changed")
    if checkpoint.manifest["reduction_topology"] != (
        checkpoint_topology_manifest(config)
    ):
        raise VerificationError("checkpoint numerical topology changed")
    if checkpoint.manifest["preparation_identities"] != preparation:
        raise VerificationError("checkpoint preparation identity changed")

    event_state = EventLog(run_dir / "events" / "logical.frames").verify()
    if (
        event_state.offset != checkpoint.manifest["event_prefix_offset"]
        or event_state.last_hash != checkpoint.manifest["final_frame_hash"]
    ):
        raise VerificationError("event log extends or disagrees with CURRENT")
    if event_state.count != int(checkpoint.manifest["last_completed_round"]):
        raise VerificationError("event count and checkpoint round disagree")

    expected_rounds = int(config["training"]["rounds"])
    if checkpoint.last_completed_round != expected_rounds:
        raise VerificationError("training run is not complete")
    if int(checkpoint.manifest["next_round"]) != expected_rounds + 1:
        raise VerificationError("final checkpoint next-round marker is invalid")
    audits = _verify_audit_reports(
        run_dir,
        EventLog(run_dir / "events" / "logical.frames"),
        expected_rounds=expected_rounds,
    )

    verify_output = scratch_dir / "model-verification"
    verify_output.mkdir(mode=0o700, parents=True, exist_ok=False)
    expected = build_weights_and_model(
        EventLog(run_dir / "events" / "logical.frames"),
        lambda feature_id: read_catalogue_feature(
            run_dir / "prepared" / "03-catalogue" / "catalogue.bin",
            feature_id,
        ).feature,
        int(config["output"]["model_scale"]),
        verify_output / "weights.txt",
        verify_output / "model.json",
        cache_bytes=min(
            int(config["resources"]["active_data_buffer_bytes"]),
            1024 * 1024,
        ),
    )
    _verify_file_hash(
        run_dir / "weights.txt",
        expected.weights_size,
        expected.weights_sha256,
        buffer_bytes=hash_buffer_bytes,
    )
    _verify_file_hash(
        run_dir / "model.json",
        expected.model_size,
        expected.model_sha256,
        buffer_bytes=hash_buffer_bytes,
    )
    shutil.rmtree(verify_output)

    training_report, _ = _canonical(run_dir / "reports" / "training-report.json")
    if training_report.get("completed_rounds") != expected_rounds:
        raise VerificationError("training report round count changed")
    if (
        training_report.get("canonical_configuration_hash")
        != config.config_hash
        or training_report.get("implementation_digest")
        != implementation_digest
        or training_report.get("preparation_identities")
        != preparation
        or training_report.get("event_prefix")
        != {
            "offset": event_state.offset,
            "last_hash": event_state.last_hash,
            "count": event_state.count,
        }
        or training_report.get("final_checkpoint")
        != {
            "generation": checkpoint.generation,
            "content_hash": checkpoint.manifest_hash,
        }
    ):
        raise VerificationError("training report cross-identity changed")
    if training_report.get("model") != {
        "event_count": expected.event_count,
        "retained_value_count": expected.retained_value_count,
        "weights_sha256": expected.weights_sha256,
        "weights_size": expected.weights_size,
        "model_sha256": expected.model_sha256,
        "model_size": expected.model_size,
    }:
        raise VerificationError("training report model identity changed")
    _verify_rss_report(
        training_report.get("rss"),
        expected_cap_bytes=int(
            config["resources"]["rss_cap_bytes"]
        ),
        expected_workers=int(config["resources"]["workers"]),
    )
    buffers = training_report.get("active_data_buffers")
    active_limit = int(config["resources"]["active_data_buffer_bytes"])
    if (
        not isinstance(buffers, dict)
        or buffers.get("schema_version") != 2
        or buffers.get("active_data_limit_bytes") != active_limit
        or buffers.get("active_data_bytes") != 0
        or buffers.get("queued_items") != 0
        or buffers.get("queued_bytes") != 0
        or buffers.get("spill_bytes") != 0
        or buffers.get("worker_buffer_bytes") != 0
        or type(buffers.get("peak_active_data_bytes")) is not int
        or not 0
        <= buffers["peak_active_data_bytes"]
        <= active_limit
    ):
        raise VerificationError(
            "training active-data buffer accounting is invalid"
        )
    reservations = buffers.get("reservations")
    worker_transport = buffers.get("worker_transport")
    if (
        not isinstance(reservations, dict)
        or reservations.get("active_data_limit_bytes") != active_limit
        or type(reservations.get("metric_reservoir_capacity_bytes")) is not int
        or type(reservations.get("score_table_cache_bytes")) is not int
        or type(reservations.get("shard_count")) is not int
        or type(
            reservations.get("shard_metadata_bytes_per_shard")
        )
        is not int
        or type(
            reservations.get("shard_metadata_capacity_bytes")
        )
        is not int
        or type(reservations.get("transient_operation_limit_bytes")) is not int
        or reservations["metric_reservoir_capacity_bytes"] <= 0
        or reservations["score_table_cache_bytes"] <= 0
        or reservations["shard_count"] != len(
            checkpoint.manifest["weight_shards"]
        )
        or reservations["shard_metadata_bytes_per_shard"]
        != SHARD_CORPUS_METADATA_RESERVATION_BYTES
        or reservations["shard_metadata_capacity_bytes"]
        != (
            reservations["shard_count"]
            * reservations["shard_metadata_bytes_per_shard"]
        )
        or reservations["transient_operation_limit_bytes"] <= 0
        or (
            reservations["metric_reservoir_capacity_bytes"]
            + reservations["score_table_cache_bytes"]
            + reservations["shard_metadata_capacity_bytes"]
            + reservations["transient_operation_limit_bytes"]
            != active_limit
        )
        or not isinstance(worker_transport, dict)
        or worker_transport.get("active_data_limit_bytes")
        != reservations["transient_operation_limit_bytes"]
        or worker_transport.get("active_data_bytes") != 0
    ):
        raise VerificationError(
            "training active-data partition is invalid"
        )
    measurements = training_report.get("measurements")
    metric_bounds = (
        measurements.get("buffer_bounds")
        if isinstance(measurements, dict)
        else None
    )
    if (
        not isinstance(metric_bounds, dict)
        or metric_bounds.get("active_data_buffer_bytes") != active_limit
        or metric_bounds.get("logical_sample_capacity_bytes")
        != reservations["metric_reservoir_capacity_bytes"]
        or type(metric_bounds.get("logical_sample_capacity_bytes")) is not int
        or not 0
        <= metric_bounds["logical_sample_capacity_bytes"]
        <= active_limit
        or metric_bounds.get("logical_bytes_per_retained_sample") != 8
        or not isinstance(metric_bounds.get("series"), dict)
    ):
        raise VerificationError("training metric buffer accounting is invalid")
    checkpoint_preflight = training_report.get(
        "checkpoint_resource_preflight"
    )
    if (
        not isinstance(checkpoint_preflight, dict)
        or checkpoint_preflight.get("schema_version") != 1
        or checkpoint_preflight.get("enabled") is not True
        or type(checkpoint_preflight.get("check_count")) is not int
        or checkpoint_preflight["check_count"] < 0
    ):
        raise VerificationError(
            "checkpoint resource-preflight accounting is invalid"
        )
    check_count = checkpoint_preflight["check_count"]
    checkpoint_demo_session = checkpoint_preflight.get("demo_session")
    minimum_free = checkpoint_preflight.get("minimum_observed_free_bytes")
    maximum_peak = checkpoint_preflight.get(
        "maximum_predicted_peak_owned_bytes"
    )
    if (
        (
            check_count == 0
            and (
                minimum_free is not None
                or maximum_peak is not None
                or checkpoint_demo_session is not None
            )
        )
        or (
            check_count > 0
            and (
                type(checkpoint_demo_session) is not bool
                or
                type(minimum_free) is not int
                or minimum_free < 0
                or type(maximum_peak) is not int
                or maximum_peak < 0
            )
        )
    ):
        raise VerificationError(
            "checkpoint resource-preflight observations are invalid"
        )
    return {
        "schema_version": 1,
        "verified": True,
        "canonical_configuration_hash": config.config_hash,
        "source_sha256": source.sha256,
        "implementation_digest": implementation_digest,
        "preparation": preparation,
        "checkpoint": {
            "generation": checkpoint.generation,
            "content_hash": checkpoint.manifest_hash,
            "round": checkpoint.last_completed_round,
        },
        "events": {
            "offset": event_state.offset,
            "last_hash": event_state.last_hash,
            "count": event_state.count,
        },
        "audits": audits,
        "model": training_report["model"],
    }


def _require_no_scratch_authority_state(run_scratch_fd: int) -> None:
    for name, description in (
        (WORKER_REGISTRY_NAME, "worker registry or recovery refusal"),
        (WORKER_STARTING_MARKER_NAME, "worker starting marker"),
        (WORKING_REGISTRY_NAME, "working registry or cleanup authority"),
        (WORKING_TRANSACTION_NAME, "working transaction or recovery refusal"),
    ):
        try:
            os.stat(
                name,
                dir_fd=run_scratch_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise VerificationError(
                f"cannot safely inspect scratch authority state: {exc}"
            ) from exc
        raise VerificationError(
            f"run still has a live/stale {description}"
        )


def verify_run(
    config: ResolvedConfig,
    run_dir: Path,
    *,
    scratch_dir: Path,
    observed_runtime_fingerprint: Mapping[str, Any],
    observed_package_inventory_hash: str,
    project_root: Path,
) -> dict[str, Any]:
    manifest = load_run_manifest(run_dir)
    verify_package_inventory_continuity(
        manifest,
        observed_package_inventory_hash,
    )
    run_scratch_fd = open_run_scratch(run_dir, manifest)
    try:
        _require_no_scratch_authority_state(run_scratch_fd)
        report = _verify_run_with_bound_scratch(
            config,
            run_dir,
            manifest=manifest,
            run_scratch_fd=run_scratch_fd,
            scratch_dir=scratch_dir,
            observed_runtime_fingerprint=observed_runtime_fingerprint,
            project_root=project_root,
        )
        _require_no_scratch_authority_state(run_scratch_fd)
        verify_run_scratch_binding(
            run_dir,
            manifest,
            run_scratch_fd,
        )
        return report
    finally:
        primary_error = sys.exception()
        try:
            os.close(run_scratch_fd)
        except BaseException as close_error:
            if primary_error is None:
                raise
            primary_error.add_note(
                "RUN-bound scratch descriptor close also failed: "
                f"{type(close_error).__name__}: {close_error}"
            )
