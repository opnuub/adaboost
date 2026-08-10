from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import budoux_pipeline.workers as workers_module
from budoux_pipeline.config import ResolvedConfig, load_config
from budoux_pipeline.encoding import scan_source
from budoux_pipeline.prepare import prepare_run
from budoux_pipeline.runfiles import publish_training_run
from budoux_pipeline.trainer import run_training
from generator import external_memory_probe_config, generate_source


ACTIVE_DATA_BUFFER_BYTES = 64 * 1024


def _probe_configuration(
    workspace: Path,
    source_path: Path,
) -> ResolvedConfig:
    document = {
        "schema_version": 1,
        "source": {
            "path": source_path.name,
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {
            "run_dir": "external-memory-probe-run",
            "model_scale": 1000,
        },
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 32,
            "encoded_chunk_bytes": 4096,
            "max_record_bytes": 1024,
        },
        "training": {
            "rounds": 1,
            "checkpoint_every_rounds": 1,
        },
        "resources": {
            "workers": 1,
            # Keep the probe genuinely multi-shard without manufacturing a
            # shard inventory whose bounded metadata alone exceeds the tiny
            # active-data budget exercised by this test.
            "shard_target_bytes": 2 * 1024 * 1024,
            "feature_block_size": 16,
            "active_data_buffer_bytes": ACTIVE_DATA_BUFFER_BYTES,
            "queue_capacity_items": 2,
            "queue_message_bytes": 1024,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 1024 * 1024 * 1024,
            "retained_artifact_cap_bytes": 1024 * 1024 * 1024,
            "minimum_free_disk_bytes": 1,
        },
    }
    config_path = workspace / "external-memory-probe-config.json"
    config_path.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return load_config(
        config_path,
        host_rss_cap_bytes=2 * 1024 * 1024 * 1024,
        logical_cpu_count=1,
    )


def test_production_external_memory_probe_is_bounded_and_cleans_transport(
    demo_workspace: Path,
    monkeypatch,
) -> None:
    source_path = demo_workspace / "external-memory-probe.txt"
    generation = generate_source(
        source_path,
        external_memory_probe_config(ACTIVE_DATA_BUFFER_BYTES),
    )
    assert generation["size_bytes"] > 4 * ACTIVE_DATA_BUFFER_BYTES

    config = _probe_configuration(demo_workspace, source_path)
    source = scan_source(source_path, reject_tabs=True)
    runtime_fingerprint = {
        "schema_version": 1,
        "purpose": "bounded-external-memory-probe",
    }
    implementation_digest = "a" * 64

    observed_spills: list[Path] = []
    original_write_spill = workers_module._write_spill

    def observe_spill(**arguments: Any) -> dict[str, Any]:
        descriptor = original_write_spill(**arguments)
        observed_spills.append(
            Path(arguments["run_scratch"]) / descriptor["name"]
        )
        return descriptor

    monkeypatch.setattr(workers_module, "_write_spill", observe_spill)

    _, prepared = publish_training_run(
        config,
        source_identity=source.to_dict(),
        implementation_inventory={
            "source_tree_digest": implementation_digest,
        },
        runtime_fingerprint=runtime_fingerprint,
        package_inventory_before_hash="b" * 64,
        resource_preflight={"accepted": True},
        prepare_stage=lambda stage, target: prepare_run(
            config,
            stage,
            source,
            runtime_fingerprint,
            implementation_digest,
            contract_run_dir=target,
        ),
    )
    result = run_training(
        config,
        config.run_dir,
        prepared,
        runtime_fingerprint,
        implementation_digest,
        resume=False,
    )

    encoded_chunks = sorted(
        (config.run_dir / "prepared" / "01-encoded" / "chunks").glob(
            "*.tsv"
        )
    )
    encoded_bytes = sum(path.stat().st_size for path in encoded_chunks)
    assert encoded_bytes > 4 * ACTIVE_DATA_BUFFER_BYTES
    assert len(encoded_chunks) > 4
    assert max(path.stat().st_size for path in encoded_chunks) <= int(
        config["preparation"]["encoded_chunk_bytes"]
    )
    assert len(prepared["shards"]) > 1

    final_weight_bytes = sum(
        int(item["size_bytes"])
        for item in result.checkpoint.manifest["weight_shards"]
    )
    assert final_weight_bytes > ACTIVE_DATA_BUFFER_BYTES

    active = result.report["active_data_buffers"]
    assert active["active_data_limit_bytes"] == ACTIVE_DATA_BUFFER_BYTES
    assert 0 < active["peak_active_data_bytes"] <= ACTIVE_DATA_BUFFER_BYTES
    assert active["active_data_bytes"] == 0
    assert active["queued_items"] == 0
    assert active["queued_bytes"] == 0
    assert active["spill_bytes"] == 0
    assert active["worker_buffer_bytes"] == 0
    assert active["active_tasks"] == 0

    audit = json.loads(
        (
            config.run_dir / "reports" / "audit-round-0000000001.json"
        ).read_text(encoding="utf-8")
    )
    assert audit["bounds"]["full_corpus_arrays_materialized"] is False
    assert audit["bounds"]["active_data_buffer_bytes"] == (
        active["reservations"]["transient_operation_limit_bytes"]
    )
    reservations = active["reservations"]
    assert (
        reservations["metric_reservoir_capacity_bytes"]
        + reservations["score_table_cache_bytes"]
        + reservations["shard_metadata_capacity_bytes"]
        + reservations["transient_operation_limit_bytes"]
        == ACTIVE_DATA_BUFFER_BYTES
    )
    assert reservations["shard_count"] == len(prepared["shards"])
    assert reservations["shard_metadata_capacity_bytes"] == (
        reservations["shard_count"]
        * reservations["shard_metadata_bytes_per_shard"]
    )

    scratch = config.run_dir / "scratch"
    assert observed_spills
    assert all(not path.exists() for path in observed_spills)
    assert list(scratch.glob("queue-*.msg")) == []
    assert list(scratch.glob("*.sock")) == []
    assert not (scratch / "worker-registry.json").exists()
    assert list((scratch / "preparation").iterdir()) == []
