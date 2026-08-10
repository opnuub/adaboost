from __future__ import annotations

from pathlib import Path

import pytest

from budoux_pipeline.resources import (
    ResourceRefusal,
    disk_preflight,
    estimate_active_data_requirement,
)
from budoux_pipeline.trainer import (
    TrainingError,
    _active_data_partition,
    _validate_shard_metadata_value,
)


def _config(*, shard_target_bytes: int) -> dict:
    return {
        "preparation": {
            "max_record_bytes": 1024 * 1024,
        },
        "training": {
            "rounds": 100,
            "checkpoint_every_rounds": 10,
        },
        "resources": {
            "workers": 2,
            "shard_target_bytes": shard_target_bytes,
            "feature_block_size": 4096,
            "active_data_buffer_bytes": 16 * 1024 * 1024,
            "queue_capacity_bytes": 8 * 1024 * 1024,
            "retained_artifact_cap_bytes": 2 * 1024**3,
            "minimum_free_disk_bytes": 1,
        },
    }


def test_active_data_preflight_bounds_canonical_shard_inventory() -> None:
    report = estimate_active_data_requirement(
        _config(shard_target_bytes=8 * 1024 * 1024),
        estimated_boundaries=200_000,
    )

    assert report["estimated_shard_upper_bound"] == 5
    assert report["shard_metadata_reservation_bytes"] == 5 * 8 * 1024
    assert (
        report["minimum_required_bytes"]
        <= report["configured_limit_bytes"]
    )


def test_disk_preflight_rejects_unbounded_shard_metadata_before_publication(
    demo_workspace: Path,
) -> None:
    with pytest.raises(
        ResourceRefusal,
        match="shard inventory.*active_data_buffer_bytes",
    ):
        disk_preflight(
            _config(shard_target_bytes=1),
            target_parent=demo_workspace,
            source_bytes=772_101,
            estimated_boundaries=200_000,
        )


def test_training_partition_reserves_the_actual_published_shard_inventory() -> None:
    config = _config(shard_target_bytes=8 * 1024 * 1024)
    partition = _active_data_partition(config, shard_count=5)

    assert partition["shard_count"] == 5
    assert partition["shard_metadata_capacity_bytes"] == 5 * 8 * 1024
    assert (
        partition["metric_reservoir_capacity_bytes"]
        + partition["score_table_cache_bytes"]
        + partition["shard_metadata_capacity_bytes"]
        + partition["transient_operation_limit_bytes"]
        == partition["active_data_limit_bytes"]
    )

    with pytest.raises(TrainingError, match="prepared shard inventory"):
        _active_data_partition(config, shard_count=10_000)


def test_each_shard_metadata_representation_is_individually_bounded() -> None:
    _validate_shard_metadata_value(
        {"path": "short", "rows": 1},
        description="test descriptor",
    )
    with pytest.raises(TrainingError, match="metadata reservation"):
        _validate_shard_metadata_value(
            {"path": "x" * 4096},
            description="test descriptor",
        )
