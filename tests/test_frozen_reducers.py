from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import shutil
import struct
from typing import Any

import pytest

from budoux_pipeline.audit_runner import (
    AuditShard,
    ProductionObservation,
    run_frozen_production_audit,
    should_audit_frozen_state,
)
from budoux_pipeline.auditor import derived_tolerance
from budoux_pipeline.numerics import (
    FeatureChoice,
    StreamingF32Tree,
    f32_hex_le,
    from_f32_hex_le,
    residual_error,
    score_from_amount,
    update_amount,
)
from budoux_pipeline.storage import (
    GroupRecord,
    ShardBuildResult,
    build_shards,
    iter_rows_with_weights,
    write_group_file,
)
from budoux_pipeline.trainer_worker import handle_task


F32 = struct.Struct("<f")
FEATURE_COUNT = 4
FINAL_FROZEN_ROUND = 257
EXPECTED_FROZEN_ROUNDS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 257)


@dataclass(frozen=True)
class _Layout:
    name: str
    built: ShardBuildResult
    root: Path


@dataclass(frozen=True)
class _ActualTransition:
    observation: ProductionObservation
    audit_shards: tuple[AuditShard, ...]
    current_bytes: bytes
    published_bytes: bytes
    work_dir: Path


def _groups_with_unequal_multiplicity_and_magnitude() -> list[GroupRecord]:
    # Every feature vector is represented by both classes, so no weak learner
    # is perfect.  Unequal masses still make every round nontrivial.
    descriptions = (
        (1, 6, (0,)),
        (-2, 1, (0,)),
        (2, 2, (1,)),
        (-3, 2, (1,)),
        (3, 1, (2,)),
        (-1, 5, (2,)),
        (1, 7, (3,)),
        (-2, 1, (3,)),
        (2, 2, (0, 1, 2)),
        (-1, 3, (0, 1, 2)),
        (3, 2, (1, 2, 3)),
        (-4, 1, (1, 2, 3)),
    )
    return [
        GroupRecord(
            label,
            multiplicity,
            multiplicity * abs(label),
            ordinal,
            feature_ids,
        )
        for ordinal, (label, multiplicity, feature_ids) in enumerate(
            descriptions
        )
    ]


def _polarity_boundary_groups(*, positive_side: bool) -> list[GroupRecord]:
    """Produce an audited residual interval crossing exactly through 0.5.

    The positive-side case gives feature zero a one-millionth positive
    contribution, so the actual float32 reducer chooses positive polarity.
    The exact-boundary case cancels the same positive and negative
    contributions, so the reducer's strict ``residual < 0.5`` rule chooses
    negative polarity.  In both cases the independent reduction bounds cross
    0.5 and therefore require the auditor to admit both choices.
    """

    groups = [
        GroupRecord(1, 1, 1, 0, (0,)),
        GroupRecord(499_999, 1, 499_999, 1, (1,)),
    ]
    if positive_side:
        groups.append(GroupRecord(-500_000, 1, 500_000, 2, (1,)))
    else:
        groups.extend(
            (
                GroupRecord(-1, 1, 1, 2, (0,)),
                GroupRecord(-499_999, 1, 499_999, 3, (1,)),
            )
        )
    return groups


def _flatten_rows(
    built: ShardBuildResult,
) -> list[tuple[int, int, int, int, tuple[int, ...], int]]:
    result = []
    for shard in built.shards:
        result.extend(
            (
                row.label,
                row.multiplicity,
                row.combined_initial_mass,
                row.first_ordinal,
                row.feature_ids,
                row.initial_weight_bits,
            )
            for row in iter_rows_with_weights(shard.rows_path)
        )
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_frozen_state(
    canonical_state: Path,
    layout: _Layout,
    work_dir: Path,
) -> tuple[Path, ...]:
    raw = canonical_state.read_bytes()
    expected = sum(shard.row_count for shard in layout.built.shards) * F32.size
    assert len(raw) == expected
    paths: list[Path] = []
    offset = 0
    for shard in layout.built.shards:
        width = shard.row_count * F32.size
        path = work_dir / f"current-{shard.shard_id:08d}.f32"
        path.write_bytes(raw[offset : offset + width])
        paths.append(path)
        offset += width
    assert offset == len(raw)
    return tuple(paths)


def _actual_production_transition(
    layout: _Layout,
    canonical_state: Path,
    work_dir: Path,
) -> _ActualTransition:
    work_dir.mkdir(mode=0o700)
    current_paths = _split_frozen_state(canonical_state, layout, work_dir)

    base_tree = StreamingF32Tree()
    for shard, weights_path in zip(
        layout.built.shards, current_paths, strict=True
    ):
        result = handle_task(
            "base",
            {
                "rows_path": shard.rows_path,
                "weights_path": str(weights_path),
                "row_count": shard.row_count,
            },
        )
        base_tree.add(from_f32_hex_le(result["base_f32_le"]))
        assert result["rows"] == shard.row_count
    base = base_tree.finish()

    contribution_trees = [
        StreamingF32Tree() for _ in range(FEATURE_COUNT)
    ]
    for shard, weights_path in zip(
        layout.built.shards, current_paths, strict=True
    ):
        output_path = work_dir / f"contributions-{shard.shard_id:08d}.f32"
        result = handle_task(
            "feature_block",
            {
                "rows_path": shard.rows_path,
                "postings_path": shard.postings_path,
                "posting_index_path": shard.posting_index_path,
                "weights_path": str(weights_path),
                "class_path": str(
                    layout.root / f"classes-{shard.shard_id:08d}.u8"
                ),
                "row_count": shard.row_count,
                "feature_start": 0,
                "feature_end": FEATURE_COUNT,
                "shard_buffer_bytes": shard.row_count * 5,
                "output_path": str(output_path),
                "scratch_root": str(work_dir),
            },
        )
        assert result["sha256"] == _sha256(output_path)
        assert result["posting_index_bytes_read"] > 0
        assert result["posting_body_bytes_read"] > (
            result["posting_reads"] * 8
        )
        assert result["bytes_read"] >= (
            result["posting_index_bytes_read"]
            + result["posting_body_bytes_read"]
            + result["shard_buffer_bytes"]
        )
        raw = output_path.read_bytes()
        assert len(raw) == FEATURE_COUNT * F32.size
        for feature_id, tree in enumerate(contribution_trees):
            tree.add(F32.unpack_from(raw, feature_id * F32.size)[0])

    best: FeatureChoice | None = None
    for feature_id, tree in enumerate(contribution_trees):
        residual, error = residual_error(base, tree.finish())
        choice = FeatureChoice(
            feature_id,
            residual,
            error,
            residual < 0.5,
        )
        if best is None or (choice.error, choice.feature_id) < (
            best.error,
            best.feature_id,
        ):
            best = choice
    assert best is not None

    amount = update_amount(best.error)
    staged_paths: list[Path] = []
    normalization_tree = StreamingF32Tree()
    for shard, weights_path in zip(
        layout.built.shards, current_paths, strict=True
    ):
        staged_path = work_dir / f"staged-{shard.shard_id:08d}.f32"
        result = handle_task(
            "stage_update",
            {
                "rows_path": shard.rows_path,
                "postings_path": shard.postings_path,
                "posting_index_path": shard.posting_index_path,
                "weights_path": str(weights_path),
                "row_count": shard.row_count,
                "selected_feature_id": best.feature_id,
                "polarity": best.polarity,
                "amount_f32_le": f32_hex_le(amount),
                "output_path": str(staged_path),
                "scratch_root": str(work_dir),
            },
        )
        assert result["sha256"] == _sha256(staged_path)
        assert result["posting_index_bytes_read"] > 0
        assert result["posting_body_bytes_read"] >= (
            result["selected_posting_count"] * 8
        )
        assert result["bytes_read"] == (
            weights_path.stat().st_size
            + Path(shard.rows_path).stat().st_size
            + result["posting_index_bytes_read"]
            + result["posting_body_bytes_read"]
        )
        normalization_tree.add(
            from_f32_hex_le(result["local_normalization_f32_le"])
        )
        staged_paths.append(staged_path)
    normalization = normalization_tree.finish()
    assert math.isfinite(normalization) and normalization > 0.0

    published_paths: list[Path] = []
    audit_shards: list[AuditShard] = []
    for shard, current_path, staged_path in zip(
        layout.built.shards,
        current_paths,
        staged_paths,
        strict=True,
    ):
        published_path = work_dir / f"published-{shard.shard_id:08d}.f32"
        result = handle_task(
            "normalize",
            {
                "staged_path": str(staged_path),
                "row_count": shard.row_count,
                "normalization_factor_f32_le": f32_hex_le(normalization),
                "output_path": str(published_path),
                "scratch_root": str(work_dir),
            },
        )
        assert result["sha256"] == _sha256(published_path)
        published_paths.append(published_path)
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

    return _ActualTransition(
        observation=ProductionObservation(
            best.feature_id,
            best.polarity,
            best.error,
            score_from_amount(amount, best.polarity),
            normalization,
        ),
        audit_shards=tuple(audit_shards),
        current_bytes=b"".join(path.read_bytes() for path in current_paths),
        published_bytes=b"".join(path.read_bytes() for path in published_paths),
        work_dir=work_dir,
    )


def _audit_transition(
    transition: _ActualTransition,
    *,
    frozen_round: int,
    layout_name: str,
) -> dict[str, Any]:
    result = run_frozen_production_audit(
        frozen_round=frozen_round,
        feature_count=FEATURE_COUNT,
        shards=transition.audit_shards,
        observation=transition.observation,
        report_path=transition.work_dir / f"audit-{layout_name}.json",
        feature_block_size=2,
        candidate_sample_limit=FEATURE_COUNT,
        temporary_byte_cap=(
            FEATURE_COUNT * 48
            + sum(
                shard.row_count for shard in transition.audit_shards
            )
            * 5
        ),
    )
    return result.report


def _assert_cross_layout_agreement(
    one: _ActualTransition,
    one_report: dict[str, Any],
    multi: _ActualTransition,
    multi_report: dict[str, Any],
) -> bool:
    assert one.current_bytes == multi.current_bytes
    assert one_report["candidates"]["candidate_set_sha256"] == (
        multi_report["candidates"]["candidate_set_sha256"]
    )
    assert one_report["candidates"]["candidate_count"] == (
        multi_report["candidates"]["candidate_count"]
    )
    same_feature = one.observation.selected_feature_id == (
        multi.observation.selected_feature_id
    )
    if same_feature:
        for observed_error, other_report in (
            (one.observation.weighted_error, multi_report),
            (multi.observation.weighted_error, one_report),
        ):
            lower, upper = other_report["selected"]["error_interval"]
            assert lower <= observed_error <= upper

        assert one_report["selected"]["error_reference"] == (
            multi_report["selected"]["error_reference"]
        )
        score_reference_difference = abs(
            one_report["update"]["score_reference"]
            - multi_report["update"]["score_reference"]
        )
        score_tolerance = (
            one_report["update"]["score_tolerance"]
            + multi_report["update"]["score_tolerance"]
        )
        assert (
            abs(one.observation.score - multi.observation.score)
            <= score_reference_difference + score_tolerance
        )

        normalization_reference_difference = abs(
            one_report["normalization"]["staged_independent_reference"]
            - multi_report["normalization"]["staged_independent_reference"]
        )
        normalization_tolerance = (
            one_report["normalization"]["recorded_factor_tolerance"]
            + multi_report["normalization"]["recorded_factor_tolerance"]
        )
        assert (
            abs(
                one.observation.normalization_factor
                - multi.observation.normalization_factor
            )
            <= normalization_reference_difference + normalization_tolerance
        )

        one_weights = [
            value[0] for value in F32.iter_unpack(one.published_bytes)
        ]
        multi_weights = [
            value[0] for value in F32.iter_unpack(multi.published_bytes)
        ]
        assert len(one_weights) == len(multi_weights)
        for one_weight, multi_weight in zip(
            one_weights, multi_weights, strict=True
        ):
            # Both values were independently checked row-by-row by the
            # auditor.  Their small difference also contains the legal
            # difference between the one- and two-level reduction inputs.
            allowance = max(
                derived_tolerance(one_weight),
                derived_tolerance(multi_weight),
                8.0 * abs(one.observation.score - multi.observation.score),
            )
            assert abs(one_weight - multi_weight) <= allowance
    else:
        # The numerical contract explicitly permits different members of a
        # genuine near-tie candidate set, and forbids comparing next-weight
        # arrays produced from different selected features.
        assert one_report["candidates"]["unique_winner"] is None
        assert multi_report["candidates"]["unique_winner"] is None

    for report in (one_report, multi_report):
        assert report["accepted"] is True
        assert report["feature_count"] == FEATURE_COUNT
        assert report["update"]["checked_rows"] == 12
        assert report["update"]["grouped_expanded"]["accepted"] is True
        assert report["normalization"]["pre_update_normalized"] is True
        assert report["normalization"]["staged_matches_recorded_factor"] is True
        assert report["normalization"]["published_normalized"] is True
        assert report["bounds"][
            "temporary_full_state_deleted_before_publication"
        ] is True
    return same_feature


def test_actual_one_and_multishard_reducers_match_auditor_at_frozen_states(
    tmp_path: Path,
) -> None:
    groups = _groups_with_unequal_multiplicity_and_magnitude()
    group_file = write_group_file(groups, tmp_path / "groups.bin")
    one_built = build_shards(
        group_file.path,
        tmp_path / "one-prepared",
        feature_count=FEATURE_COUNT,
        shard_target_bytes=1 << 20,
        posting_sort_memory_bytes=64,
    )
    multi_built = build_shards(
        group_file.path,
        tmp_path / "multi-prepared",
        feature_count=FEATURE_COUNT,
        shard_target_bytes=400,
        posting_sort_memory_bytes=64,
    )
    assert len(one_built.shards) == 1
    assert len(multi_built.shards) > 1
    assert _flatten_rows(one_built) == _flatten_rows(multi_built)
    assert len({row.multiplicity for row in groups}) > 1
    assert len({abs(row.label) for row in groups}) > 1

    one_layout = _Layout("one", one_built, tmp_path / "one-runtime")
    multi_layout = _Layout("multi", multi_built, tmp_path / "multi-runtime")
    one_layout.root.mkdir(mode=0o700)
    multi_layout.root.mkdir(mode=0o700)

    canonical_state = tmp_path / "canonical-current.f32"
    canonical_state.write_bytes(
        b"".join(
            struct.pack("<I", row.initial_weight_bits)
            for row in iter_rows_with_weights(one_built.shards[0].rows_path)
        )
    )
    initial_state = canonical_state.read_bytes()
    observed_frozen_rounds: list[int] = []
    observed_features: set[int] = set()
    observed_scores: list[float] = []
    near_tie_layout_divergences = 0
    deletion_barriers = 0
    changed_transitions = 0

    for frozen_round in range(FINAL_FROZEN_ROUND + 1):
        scheduled = should_audit_frozen_state(
            frozen_round,
            final_frozen_round=FINAL_FROZEN_ROUND,
        )
        multi = _actual_production_transition(
            multi_layout,
            canonical_state,
            tmp_path / f"multi-round-{frozen_round:04d}",
        )
        if scheduled:
            one = _actual_production_transition(
                one_layout,
                canonical_state,
                tmp_path / f"one-round-{frozen_round:04d}",
            )
            one_report = _audit_transition(
                one,
                frozen_round=frozen_round,
                layout_name="one",
            )
            multi_report = _audit_transition(
                multi,
                frozen_round=frozen_round,
                layout_name="multi",
            )
            same_feature = _assert_cross_layout_agreement(
                one,
                one_report,
                multi,
                multi_report,
            )
            if not same_feature:
                near_tie_layout_divergences += 1
            observed_frozen_rounds.append(frozen_round)
            observed_features.update(
                (
                    one.observation.selected_feature_id,
                    multi.observation.selected_feature_id,
                )
            )
            observed_scores.extend(
                (one.observation.score, multi.observation.score)
            )
            shutil.rmtree(one.work_dir)
            assert not one.work_dir.exists()

        next_state = tmp_path / "canonical-next.f32"
        next_state.write_bytes(multi.published_bytes)
        old_state_bytes = canonical_state.read_bytes()
        if old_state_bytes != next_state.read_bytes():
            changed_transitions += 1
        canonical_state.unlink()
        assert not canonical_state.exists()
        deletion_barriers += 1
        next_state.replace(canonical_state)
        shutil.rmtree(multi.work_dir)
        assert not multi.work_dir.exists()

    assert tuple(observed_frozen_rounds) == EXPECTED_FROZEN_ROUNDS
    assert deletion_barriers == FINAL_FROZEN_ROUND + 1
    assert canonical_state.read_bytes() != initial_state
    assert changed_transitions >= 4
    assert len(observed_features) >= 2
    assert near_tie_layout_divergences >= 1
    assert all(math.isfinite(score) for score in observed_scores)
    assert sum(score != 0.0 for score in observed_scores) >= 8
    assert max(abs(score) for score in observed_scores) > 0.01


@pytest.mark.parametrize(
    ("positive_side", "expected_polarity"),
    ((True, True), (False, False)),
)
def test_actual_multishard_reducer_validates_each_polarity_at_a_crossing_tie(
    tmp_path: Path,
    positive_side: bool,
    expected_polarity: bool,
) -> None:
    groups = _polarity_boundary_groups(positive_side=positive_side)
    case = "positive" if positive_side else "boundary"
    group_file = write_group_file(groups, tmp_path / f"{case}-groups.bin")
    built = build_shards(
        group_file.path,
        tmp_path / f"{case}-prepared",
        feature_count=FEATURE_COUNT,
        shard_target_bytes=80,
        posting_sort_memory_bytes=64,
    )
    assert len(built.shards) > 1
    layout_root = tmp_path / f"{case}-runtime"
    layout_root.mkdir(mode=0o700)
    layout = _Layout(case, built, layout_root)
    canonical_state = tmp_path / f"{case}-current.f32"
    canonical_state.write_bytes(
        b"".join(
            struct.pack("<I", row.initial_weight_bits)
            for shard in built.shards
            for row in iter_rows_with_weights(shard.rows_path)
        )
    )

    transition = _actual_production_transition(
        layout,
        canonical_state,
        tmp_path / f"{case}-transition",
    )
    report = _audit_transition(
        transition,
        frozen_round=0,
        layout_name=case,
    )

    assert transition.observation.polarity is expected_polarity
    assert set(report["selected"]["permitted_polarities"]) == {False, True}
    assert report["selected"]["polarity"] is expected_polarity
    assert report["accepted"] is True
    assert report["update"]["checked_rows"] == len(groups)
    assert report["normalization"]["pre_update_normalized"] is True
    assert report["normalization"]["staged_matches_recorded_factor"] is True
    assert report["normalization"]["published_normalized"] is True
