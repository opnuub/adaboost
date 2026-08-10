from __future__ import annotations

import math
import struct

import pytest

from budoux_pipeline import auditor
from budoux_pipeline.numerics import (
    LEGACY_EPS,
    LEGACY_EPS_LE_BYTES,
    NumericalError,
    StreamingF32Tree,
    batched_fixed_tree_reduce,
    batched_residual_errors,
    checkpoint_topology_manifest,
    compat_initial_weights,
    compat_update,
    compute_feature_choice,
    f32,
    f32_add,
    f32_hex_le,
    fixed_tree_reduce,
    from_f32_hex_le,
    hierarchical_f32_reduce,
    production_weight_update,
    rational_to_f32,
    residual_error,
    update_amount,
)


def bits32(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_legacy_epsilon_is_independent_binary64_constant() -> None:
    assert LEGACY_EPS == 2.0**-52
    assert LEGACY_EPS.hex() == "0x1.0000000000000p-52"
    assert LEGACY_EPS_LE_BYTES == bytes.fromhex("000000000000b03c")
    assert struct.pack("<f", LEGACY_EPS) != struct.pack("<f", 2.0**-23)


def test_checkpoint_topology_records_all_configured_numerical_identities() -> None:
    topology = checkpoint_topology_manifest(
        {
            "resources": {
                "workers": 2,
                "feature_block_size": 4096,
            }
        }
    )

    assert topology == {
        "schema_version": 1,
        "float_working_dtype": "float32",
        "byte_order": "little",
        "legacy_epsilon_binary64_le_hex": (
            LEGACY_EPS_LE_BYTES.hex()
        ),
        "worker_count": 2,
        "feature_block_size": 4096,
        "reduction": (
            "padded-balanced-binary-tree-v1:"
            "canonical-order,right-pad-positive-f32-zero,"
            "to-next-power-of-two,left-plus-right-f32-at-each-level"
        ),
        "nested_numerical_threads": 1,
    }


@pytest.mark.parametrize(
    ("numerator", "denominator", "expected_bits"),
    [
        (0, 1, 0x00000000),
        (1, 2, 0x3F000000),
        (1, 3, 0x3EAAAAAB),
        (1, 10, 0x3DCCCCCD),
        (1, 1 << 127, 0x00400000),
        ((1 << 24) + 1, 1 << 24, 0x3F800000),
        ((1 << 24) + 3, 1 << 24, 0x3F800002),
    ],
)
def test_rational_to_f32_exact_and_ties_even(
    numerator: int, denominator: int, expected_bits: int
) -> None:
    assert bits32(rational_to_f32(numerator, denominator)) == expected_bits


def test_rational_to_f32_uses_uint128_contract_and_rejects_infinity() -> None:
    with pytest.raises(NumericalError):
        rational_to_f32(-1, 1)
    with pytest.raises(NumericalError):
        rational_to_f32(1, 0)
    with pytest.raises(NumericalError):
        rational_to_f32(1, 1 << 128)
    with pytest.raises(NumericalError):
        rational_to_f32((1 << 128) - 1, 1)


@pytest.mark.parametrize("value", [0.0, -0.0, 1.0, -2.5, 2.0**-127])
def test_raw_float32_little_endian_round_trip(value: float) -> None:
    encoded = f32_hex_le(value)
    assert len(encoded) == 8
    assert encoded == encoded.lower()
    assert struct.pack("<f", from_f32_hex_le(encoded)) == struct.pack(
        "<f", value
    )


def test_raw_float32_hex_is_strict() -> None:
    with pytest.raises(NumericalError):
        from_f32_hex_le("0000000A")
    with pytest.raises(NumericalError):
        from_f32_hex_le("000000")
    with pytest.raises(NumericalError):
        from_f32_hex_le("0000807f")  # positive infinity


def test_fixed_tree_topology_and_streaming_are_identical() -> None:
    values = [1e20, 1.0, -1e20, 1.0]
    assert fixed_tree_reduce(values) == 0.0
    accumulator = StreamingF32Tree()
    accumulator.extend(values[:2])
    accumulator.extend(values[2:])
    assert accumulator.finish() == 0.0

    padded = [1e20, -1e20, 1.0]
    assert fixed_tree_reduce(padded) == 1.0
    assert hierarchical_f32_reduce([padded[:2], padded[2:]]) == 1.0
    assert fixed_tree_reduce([]) == 0.0


def test_batched_tree_reduction_is_bitwise_identical_and_bounded() -> None:
    rows = [
        [],
        [1.0],
        [1e20, -1e20, 1.0],
        [0.1, -0.2, 0.3, -0.4, 0.5],
        [2.0**-126] * 7,
    ]
    observed = batched_fixed_tree_reduce(rows, max_values=40)
    expected = tuple(fixed_tree_reduce(row) for row in rows)
    assert [bits32(value) for value in observed] == [
        bits32(value) for value in expected
    ]
    with pytest.raises(NumericalError, match="value bound"):
        batched_fixed_tree_reduce(rows, max_values=8)


def test_batched_residual_graph_is_bitwise_identical() -> None:
    base = f32(0.4375)
    contributions = [
        f32(0.0),
        f32(0.1),
        f32(-0.2),
        f32(0.4375),
    ]
    observed = batched_residual_errors(
        base,
        contributions,
        batch_capacity=8,
    )
    canonical = tuple(
        residual_error(base, contribution)
        for contribution in contributions
    )
    assert [
        (bits32(residual), bits32(error))
        for residual, error in observed
    ] == [
        (bits32(residual), bits32(error))
        for residual, error in canonical
    ]


def test_jax_scalar_primitives_return_exact_float32() -> None:
    assert f32(1.0 / 3.0) == struct.unpack(
        "<f", struct.pack("<f", 1.0 / 3.0)
    )[0]
    result = f32_add(1.0, 2.0**-24)
    assert bits32(result) == bits32(1.0)


def test_feature_choice_uses_computed_tie_then_lowest_feature_id() -> None:
    choice = compute_feature_choice(
        0.5,
        {
            9: 0.25,
            3: 0.25,
            7: -0.25,
        },
    )
    assert choice.feature_id == 3
    assert choice.residual == 0.25
    assert choice.error == 0.25
    assert choice.polarity is True


def test_error_checks_and_perfect_error_update_are_finite() -> None:
    amount = update_amount(0.0)
    assert math.isfinite(amount)
    assert amount == f32(math.log(1.0 / f32(LEGACY_EPS)))
    with pytest.raises(NumericalError):
        update_amount(-1e-3)
    with pytest.raises(NumericalError):
        update_amount(0.5001)


@pytest.mark.parametrize("nonfinite", [math.nan, math.inf, -math.inf])
def test_micro_nonfinite_numerical_state_is_rejected_early(
    nonfinite: float,
) -> None:
    with pytest.raises(NumericalError, match="finite|nonfinite"):
        f32(nonfinite)
    with pytest.raises(NumericalError, match="finite|nonfinite"):
        compute_feature_choice(0.5, {0: nonfinite})
    with pytest.raises(NumericalError, match="finite|nonfinite"):
        production_weight_update(
            [nonfinite, 1.0],
            [True, False],
            [True, False],
            True,
            0.25,
        )


def test_production_weight_update_has_explicit_tree_normalization() -> None:
    result = production_weight_update(
        [0.25, 0.25, 0.25, 0.25],
        [True, True, False, False],
        [True, False, True, False],
        True,
        0.25,
    )
    assert result.normalization_factor > 0.0
    assert all(math.isfinite(value) and value >= 0.0 for value in result.normalized)
    assert abs(math.fsum(result.normalized) - 1.0) < 1e-6


def test_compat_initial_weights_preserve_original_jax_expression() -> None:
    weights = compat_initial_weights([1, -2, 3])
    assert weights.dtype.name == "float32"
    assert weights.tolist() == pytest.approx([1 / 6, 2 / 6, 3 / 6])


def test_compat_update_matches_independent_pinned_operation_graph() -> None:
    import jax
    import jax.numpy as jnp

    signed_labels = jnp.asarray([1, 1, -1, -1, 1], dtype=jnp.int32)
    weights = jnp.asarray([0.1, 0.3, 0.1, 0.1, 0.4], dtype=jnp.float32)
    scores = jnp.zeros(4, dtype=jnp.float32)
    matrix = jnp.asarray(
        [
            [1, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=bool,
    )
    rows, columns = jnp.where(matrix)

    @jax.jit
    def oracle_update(w, current_scores, oracle_rows, oracle_columns, labels):
        positive = labels > 0
        residuals = w.dot(positive) - jax.ops.segment_sum(
            (w * (2 * positive - 1)).take(oracle_rows),
            oracle_columns,
            current_scores.shape[0],
        )
        errors = 0.5 - jnp.abs(residuals - 0.5)
        best = errors.argmin()
        polarity = residuals.at[best].get() < 0.5
        minimum_error = errors.at[best].get()
        amount = jnp.log(
            (1 - minimum_error) / (minimum_error + LEGACY_EPS)
        )
        selected = jnp.zeros(w.shape[0], dtype=bool).at[
            jnp.where(oracle_columns == best, oracle_rows, w.shape[0])
        ].set(True, mode="drop")
        next_weights = w * jnp.exp(
            amount * (positive ^ selected == polarity)
        )
        next_weights = next_weights / next_weights.sum()
        score = amount * (2 * polarity - 1)
        return (
            next_weights,
            current_scores.at[best].add(score),
            best,
            score,
        )

    expected = oracle_update(
        weights, scores, rows.astype(jnp.uint32), columns.astype(jnp.uint32),
        signed_labels
    )
    actual = compat_update(
        weights, scores, rows, columns, signed_labels
    )
    assert bytes(expected[0]) == bytes(actual[0])
    assert bytes(expected[1]) == bytes(actual[1])
    assert int(expected[2]) == actual[2]
    assert struct.pack("<f", float(expected[3])) == struct.pack("<f", actual[3])


def test_auditor_ulp_tolerances_intervals_and_near_ties() -> None:
    assert auditor.ulp32(1.0) == 2.0**-23
    assert auditor.ulp32(0.0) == 2.0**-149
    reduction = auditor.reduction_reference([0.1, -0.2, 0.3])
    assert reduction.absolute_term_sum == math.fsum([0.1, 0.2, 0.3])
    assert reduction.interval.contains(reduction.value)

    intervals = {
        0: auditor.Interval(0.1, 0.2),
        1: auditor.Interval(0.15, 0.25),
        2: auditor.Interval(0.4, 0.5),
    }
    assert auditor.candidate_feature_ids(intervals) == (0, 1)
    summary = auditor.summarize_candidates(intervals, [0, 1], sample_limit=1)
    assert summary.candidate_count == 2
    assert summary.candidate_sample == (0,)
    assert summary.unique_winner is None
    assert len(summary.candidate_hash) == 64

    separated = {
        0: auditor.Interval(0.1, 0.11),
        1: auditor.Interval(0.2, 0.21),
    }
    assert auditor.unique_interval_winner(separated) == 0
    with pytest.raises(auditor.AuditError):
        auditor.summarize_candidates(separated, [1])

    assert auditor.permitted_polarities(auditor.Interval(0.1, 0.49)) == (True,)
    assert auditor.permitted_polarities(auditor.Interval(0.5, 0.6)) == (False,)
    assert set(
        auditor.permitted_polarities(auditor.Interval(0.49, 0.51))
    ) == {False, True}


def test_grouped_expanded_auditor_semantics() -> None:
    per_copy, expanded = auditor.grouped_expanded_reference(0.3, 7)
    assert per_copy == 0.3 / 7
    assert expanded == math.fsum([0.3 / 7] * 7)
    assert abs(expanded - 0.3) < 1e-15
