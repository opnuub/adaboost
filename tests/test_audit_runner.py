from __future__ import annotations

from dataclasses import replace
import hashlib
import os
import struct
from pathlib import Path

import pytest

import budoux_pipeline.audit_runner as audit_runner_module
from budoux_pipeline.auditor import AuditError
from budoux_pipeline.audit_runner import (
    AuditShard,
    ProductionObservation,
    run_frozen_production_audit,
    should_audit_frozen_state,
)
from budoux_pipeline.fsutil import canonical_json_bytes
from budoux_pipeline.numerics import (
    compute_feature_choice,
    f32,
    f32_mul,
    fixed_tree_reduce,
    hierarchical_f32_reduce,
    normalize_updated_weight,
    score_from_amount,
    stage_updated_weight,
    update_amount,
)
from budoux_pipeline.storage import (
    GroupRecord,
    build_shards,
    iter_rows,
    iter_rows_with_weights,
    write_group_file,
)


F32 = struct.Struct("<f")


def _operational_identity(path: Path) -> dict[str, int]:
    info = os.stat(path, follow_symlinks=False)
    return {
        "device": info.st_dev,
        "inode": info.st_ino,
        "size": info.st_size,
    }


def _with_operational_identities(shard: AuditShard) -> AuditShard:
    return replace(
        shard,
        rows_operational_identity=_operational_identity(
            shard.rows_path
        ),
        current_weights_operational_identity=_operational_identity(
            shard.current_weights_path
        ),
        staged_weights_operational_identity=_operational_identity(
            shard.staged_weights_path
        ),
        published_weights_operational_identity=_operational_identity(
            shard.published_weights_path
        ),
        postings_operational_identity=_operational_identity(
            shard.postings_path
        ),
        posting_index_operational_identity=_operational_identity(
            shard.posting_index_path
        ),
    )


def _write_f32(path: Path, values: list[float]) -> None:
    path.write_bytes(b"".join(F32.pack(value) for value in values))


def _production_transition(
    tmp_path: Path,
) -> tuple[list[AuditShard], ProductionObservation, int]:
    groups = [
        GroupRecord(1, 1, 1, 0, (0, 1)),
        GroupRecord(2, 1, 2, 1, (2,)),
        GroupRecord(-3, 1, 3, 2, (0, 2)),
        GroupRecord(-2, 2, 4, 3, (1,)),
    ]
    group_file = write_group_file(groups, tmp_path / "groups.bin")
    built = build_shards(
        group_file.path,
        tmp_path / "prepared-shards",
        feature_count=3,
        shard_target_bytes=80,
        posting_sort_memory_bytes=32,
    )
    assert len(built.shards) >= 2

    row_partitions = [
        list(iter_rows(shard.rows_path)) for shard in built.shards
    ]
    weight_partitions = [
        [
            F32.unpack(struct.pack("<I", row.initial_weight_bits))[0]
            for row in iter_rows_with_weights(shard.rows_path)
        ]
        for shard in built.shards
    ]
    base = hierarchical_f32_reduce(
        [
            [
                f32_mul(weight, f32(1.0 if row.label > 0 else 0.0))
                for row, weight in zip(rows, weights, strict=True)
            ]
            for rows, weights in zip(
                row_partitions, weight_partitions, strict=True
            )
        ]
    )
    contributions = {}
    for feature_id in range(3):
        contributions[feature_id] = hierarchical_f32_reduce(
            [
                [
                    f32_mul(weight, f32(1.0 if row.label > 0 else -1.0))
                    for row, weight in zip(rows, weights, strict=True)
                    if feature_id in row.feature_ids
                ]
                for rows, weights in zip(
                    row_partitions, weight_partitions, strict=True
                )
            ]
        )
    choice = compute_feature_choice(base, contributions)
    amount = update_amount(choice.error)
    staged_partitions = [
        [
            stage_updated_weight(
                weight,
                row.label > 0,
                choice.feature_id in row.feature_ids,
                choice.polarity,
                amount,
            )
            for row, weight in zip(rows, weights, strict=True)
        ]
        for rows, weights in zip(
            row_partitions, weight_partitions, strict=True
        )
    ]
    normalization = fixed_tree_reduce(
        fixed_tree_reduce(partition) for partition in staged_partitions
    )
    published_partitions = [
        [
            normalize_updated_weight(value, normalization)
            for value in partition
        ]
        for partition in staged_partitions
    ]

    state_dir = tmp_path / "round-state"
    state_dir.mkdir()
    audit_shards: list[AuditShard] = []
    for shard, current, staged, published in zip(
        built.shards,
        weight_partitions,
        staged_partitions,
        published_partitions,
        strict=True,
    ):
        current_path = state_dir / f"current-{shard.shard_id:08d}.f32"
        staged_path = state_dir / f"staged-{shard.shard_id:08d}.f32"
        published_path = state_dir / f"published-{shard.shard_id:08d}.f32"
        _write_f32(current_path, current)
        _write_f32(staged_path, staged)
        _write_f32(published_path, published)
        audit_shards.append(
            AuditShard(
                shard.shard_id,
                shard.row_count,
                shard.posting_count,
                Path(shard.rows_path),
                current_path,
                staged_path,
                published_path,
                Path(shard.postings_path),
                Path(shard.posting_index_path),
            )
        )
    observation = ProductionObservation(
        choice.feature_id,
        choice.polarity,
        choice.error,
        score_from_amount(amount, choice.polarity),
        normalization,
    )
    return audit_shards, observation, 3


def test_frozen_audit_streams_real_multishard_transition_and_persists_report(
    tmp_path: Path,
) -> None:
    shards, observation, feature_count = _production_transition(tmp_path)
    report_path = tmp_path / "audit-round-0000000000.json"
    result = run_frozen_production_audit(
        frozen_round=0,
        feature_count=feature_count,
        shards=shards,
        observation=observation,
        report_path=report_path,
        feature_block_size=2,
        candidate_sample_limit=1,
        temporary_byte_cap=(
            feature_count * 48
            + sum(shard.row_count for shard in shards) * 5
        ),
    )

    assert result.report["accepted"] is True
    assert result.report["candidates"]["candidate_count"] == 2
    assert len(result.report["candidates"]["candidate_sample"]) == 1
    assert result.report["candidates"]["unique_winner"] is None
    assert result.report["candidates"]["selected_members"] == [
        observation.selected_feature_id
    ]
    assert result.report["normalization"]["pre_update_normalized"] is True
    assert result.report["normalization"]["staged_matches_recorded_factor"] is True
    assert result.report["normalization"]["published_normalized"] is True
    assert result.report["update"]["checked_rows"] == 4
    assert result.report["update"]["grouped_expanded"]["accepted"] is True
    assert (
        result.report["bounds"]["temporary_full_state_deleted_before_publication"]
        is True
    )
    assert result.report["bounds"]["full_corpus_arrays_materialized"] is False
    assert report_path.read_bytes() == canonical_json_bytes(result.report)
    assert result.report_sha256 == hashlib.sha256(
        report_path.read_bytes()
    ).hexdigest()

    repeated = run_frozen_production_audit(
        frozen_round=0,
        feature_count=feature_count,
        shards=shards,
        observation=observation,
        report_path=report_path,
        feature_block_size=2,
        candidate_sample_limit=1,
        temporary_byte_cap=(
            feature_count * 48
            + sum(shard.row_count for shard in shards) * 5
        ),
    )
    assert repeated.report_sha256 == result.report_sha256


def test_frozen_audit_rejects_an_actual_staged_update_mismatch(
    tmp_path: Path,
) -> None:
    shards, observation, feature_count = _production_transition(tmp_path)
    first = shards[0].staged_weights_path
    values = bytearray(first.read_bytes())
    values[:4] = F32.pack(0.75)
    first.write_bytes(values)

    report_path = tmp_path / "must-not-publish.json"
    with pytest.raises(AuditError, match="staged update relation failed"):
        run_frozen_production_audit(
            frozen_round=1,
            feature_count=feature_count,
            shards=shards,
            observation=observation,
            report_path=report_path,
            feature_block_size=2,
        )
    assert not report_path.exists()


def test_frozen_audit_rejects_selection_outside_candidate_set(
    tmp_path: Path,
) -> None:
    shards, observation, feature_count = _production_transition(tmp_path)
    invalid = ProductionObservation(
        0,
        observation.polarity,
        observation.weighted_error,
        observation.score,
        observation.normalization_factor,
    )
    with pytest.raises(AuditError, match="outside candidate set"):
        run_frozen_production_audit(
            frozen_round=2,
            feature_count=feature_count,
            shards=shards,
            observation=invalid,
            report_path=tmp_path / "must-not-publish.json",
            feature_block_size=2,
        )


def test_frozen_schedule_and_explicit_bounds(tmp_path: Path) -> None:
    selected = {
        value
        for value in range(12)
        if should_audit_frozen_state(value, final_frozen_round=11)
    }
    assert selected == {0, 1, 2, 4, 8, 11}

    shards, observation, feature_count = _production_transition(tmp_path)
    with pytest.raises(AuditError, match="temporary byte cap"):
        run_frozen_production_audit(
            frozen_round=0,
            feature_count=feature_count,
            shards=shards,
            observation=observation,
            report_path=tmp_path / "must-not-publish.json",
            temporary_byte_cap=(
                feature_count * 48
                + sum(shard.row_count for shard in shards) * 5
                - 1
            ),
        )


def test_auditor_row_scans_are_constant_across_feature_block_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shards, observation, feature_count = _production_transition(tmp_path)
    real_rows = audit_runner_module.iter_rows
    real_block = audit_runner_module.iter_feature_posting_block
    counters = {"rows": 0, "blocks": 0}

    def counted_rows(path, **kwargs):
        counters["rows"] += 1
        yield from real_rows(path, **kwargs)

    def counted_block(*args, **kwargs):
        counters["blocks"] += 1
        yield from real_block(*args, **kwargs)

    monkeypatch.setattr(audit_runner_module, "iter_rows", counted_rows)
    monkeypatch.setattr(
        audit_runner_module,
        "iter_feature_posting_block",
        counted_block,
    )
    temporary_cap = (
        feature_count * 48
        + sum(shard.row_count for shard in shards) * 5
    )
    first = run_frozen_production_audit(
        frozen_round=0,
        feature_count=feature_count,
        shards=shards,
        observation=observation,
        report_path=tmp_path / "block-size-one.json",
        feature_block_size=1,
        temporary_byte_cap=temporary_cap,
    )
    one_counts = dict(counters)
    counters.update(rows=0, blocks=0)
    second = run_frozen_production_audit(
        frozen_round=0,
        feature_count=feature_count,
        shards=shards,
        observation=observation,
        report_path=tmp_path / "block-size-all.json",
        feature_block_size=feature_count,
        temporary_byte_cap=temporary_cap,
    )
    all_counts = dict(counters)

    assert one_counts["rows"] == all_counts["rows"] == 3 * len(shards)
    assert one_counts["blocks"] == feature_count * len(shards)
    assert all_counts["blocks"] == len(shards)
    assert first.report["candidates"] == second.report["candidates"]


def test_auditor_rejects_declared_artifact_identity_mismatch(
    tmp_path: Path,
) -> None:
    shards, observation, feature_count = _production_transition(tmp_path)
    pinned = [_with_operational_identities(shard) for shard in shards]
    wrong = dict(pinned[0].rows_operational_identity or {})
    wrong["inode"] += 1
    pinned[0] = replace(
        pinned[0],
        rows_operational_identity=wrong,
    )
    report = tmp_path / "must-not-publish.json"
    with pytest.raises(AuditError, match="operational identity changed"):
        run_frozen_production_audit(
            frozen_round=0,
            feature_count=feature_count,
            shards=pinned,
            observation=observation,
            report_path=report,
            feature_block_size=2,
        )
    assert not report.exists()


def test_auditor_rejects_symlinked_weight_against_frozen_identity(
    tmp_path: Path,
) -> None:
    shards, observation, feature_count = _production_transition(tmp_path)
    pinned = [_with_operational_identities(shard) for shard in shards]
    current = pinned[0].current_weights_path
    original = tmp_path / "current-original.f32"
    external = tmp_path / "attacker-current.f32"
    payload = current.read_bytes()
    current.rename(original)
    external.write_bytes(payload)
    current.symlink_to(external)
    report = tmp_path / "must-not-publish.json"
    with pytest.raises(AuditError, match="safely bind"):
        run_frozen_production_audit(
            frozen_round=0,
            feature_count=feature_count,
            shards=pinned,
            observation=observation,
            report_path=report,
            feature_block_size=2,
        )
    assert external.read_bytes() == payload
    assert not report.exists()


def test_auditor_rejects_weight_path_swap_mid_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shards, observation, feature_count = _production_transition(tmp_path)
    pinned = [_with_operational_identities(shard) for shard in shards]
    current = pinned[0].current_weights_path
    original = tmp_path / "current-original.f32"
    payload = current.read_bytes()
    real_rows = audit_runner_module.iter_rows
    swapped = False

    def swap_then_read_rows(path, **kwargs):
        nonlocal swapped
        if not swapped:
            current.rename(original)
            current.write_bytes(payload)
            swapped = True
        yield from real_rows(path, **kwargs)

    monkeypatch.setattr(
        audit_runner_module,
        "iter_rows",
        swap_then_read_rows,
    )
    report = tmp_path / "must-not-publish.json"
    with pytest.raises(
        AuditError,
        match="current-weight shard changed while it was audited",
    ):
        run_frozen_production_audit(
            frozen_round=0,
            feature_count=feature_count,
            shards=pinned,
            observation=observation,
            report_path=report,
            feature_block_size=2,
        )
    assert not report.exists()
