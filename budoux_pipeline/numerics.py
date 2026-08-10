"""Deterministic numerical primitives for the BudouX training pipeline.

This module deliberately imports only the Python standard library at import
time.  JAX is loaded lazily by the functions which implement the training
arithmetic, after the command bootstrap has configured its environment.

There are two intentionally different reduction/update lanes:

* Production uses explicit float32 JAX primitives and the versioned padded
  binary-tree topology defined by :data:`REDUCTION_TOPOLOGY`.
* ``compat_update`` reproduces the bounded, monolithic operation sequence of
  the pinned legacy oracle.  It is a test compatibility kernel, not the
  external-memory production reducer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import struct
from typing import Iterable, Mapping, NamedTuple, Sequence


LEGACY_EPS = float.fromhex("0x1.0000000000000p-52")
"""The legacy smoothing constant, exactly 2**-52 as a Python binary64."""

LEGACY_EPS_LE_BYTES = struct.pack("<d", LEGACY_EPS)
LEGACY_EPS_LE_HEX = LEGACY_EPS_LE_BYTES.hex()
FLOAT32_EPS = float.fromhex("0x1.0000000000000p-23")
POSITIVE_F32_ZERO = struct.unpack("<f", b"\x00\x00\x00\x00")[0]
MAX_UINT32 = (1 << 32) - 1
MAX_UINT128 = (1 << 128) - 1

REDUCTION_SCHEMA_VERSION = 1
DEFAULT_REDUCTION_CHUNK_VALUES = 4096
REDUCTION_TOPOLOGY = (
    "padded-balanced-binary-tree-v1:"
    "canonical-order,right-pad-positive-f32-zero,to-next-power-of-two,"
    "left-plus-right-f32-at-each-level"
)


def reduction_topology_manifest() -> dict[str, object]:
    """Return the immutable numerical contract recorded by checkpoints."""

    return {
        "schema_version": REDUCTION_SCHEMA_VERSION,
        "topology": REDUCTION_TOPOLOGY,
        "working_dtype": "float32",
        "padding_value_f32_le_hex": "00000000",
        "legacy_epsilon_binary64_le_hex": LEGACY_EPS_LE_HEX,
    }


def checkpoint_topology_manifest(
    config: Mapping[str, object],
) -> dict[str, object]:
    """Return every configured numerical/topology identity required on resume."""

    resources = config["resources"]
    if not isinstance(resources, Mapping):
        raise NumericalError("configuration resources are invalid")
    return {
        "schema_version": 1,
        "float_working_dtype": "float32",
        "byte_order": "little",
        "legacy_epsilon_binary64_le_hex": LEGACY_EPS_LE_HEX,
        "worker_count": int(resources["workers"]),
        "feature_block_size": int(resources["feature_block_size"]),
        "reduction": REDUCTION_TOPOLOGY,
        "nested_numerical_threads": 1,
    }


class NumericalError(ValueError):
    """A nonfinite, out-of-range, or structurally invalid numerical value."""


class FeatureChoice(NamedTuple):
    """The computed winning feature for one production boosting round."""

    feature_id: int
    residual: float
    error: float
    polarity: bool


class WeightUpdate(NamedTuple):
    """A complete in-memory production update, primarily useful in tests."""

    amount: float
    score: float
    unnormalized: tuple[float, ...]
    normalization_factor: float
    normalized: tuple[float, ...]


@dataclass(frozen=True)
class BoundedKernelLimits:
    """Hard caps for the compatibility kernel's materialized fixture arrays."""

    max_rows: int = 1_000_000
    max_postings: int = 16_000_000
    max_features: int = 1_000_000

    def __post_init__(self) -> None:
        for name, value in (
            ("max_rows", self.max_rows),
            ("max_postings", self.max_postings),
            ("max_features", self.max_features),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise NumericalError(f"{name} must be a positive integer")


DEFAULT_COMPAT_LIMITS = BoundedKernelLimits()


def _round_ratio_ties_even(numerator: int, denominator: int) -> int:
    """Round a nonnegative integer ratio to an integer, ties to even."""

    quotient, remainder = divmod(numerator, denominator)
    comparison = (remainder << 1) - denominator
    if comparison > 0 or (comparison == 0 and (quotient & 1)):
        quotient += 1
    return quotient


def _floor_log2_ratio(numerator: int, denominator: int) -> int:
    """Return floor(log2(numerator / denominator)) using integer arithmetic."""

    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        if numerator < (denominator << exponent):
            exponent -= 1
    elif (numerator << -exponent) < denominator:
        exponent -= 1
    return exponent


def rational_to_f32(numerator: int, denominator: int) -> float:
    """Correctly round an exact nonnegative rational to IEEE-754 binary32.

    The conversion is performed entirely with integer arithmetic, including
    subnormal handling and round-to-nearest, ties-to-even.  In particular, a
    uint128 mass never passes through binary64 on its way to binary32.

    Args:
        numerator: An integer in ``[0, 2**128 - 1]``.
        denominator: An integer in ``[1, 2**128 - 1]``.

    Raises:
        NumericalError: For invalid integer widths or a result that would
            overflow to infinity.
    """

    if isinstance(numerator, bool) or not isinstance(numerator, int):
        raise NumericalError("numerator must be an integer")
    if isinstance(denominator, bool) or not isinstance(denominator, int):
        raise NumericalError("denominator must be an integer")
    if not 0 <= numerator <= MAX_UINT128:
        raise NumericalError("numerator is outside uint128 range")
    if not 1 <= denominator <= MAX_UINT128:
        raise NumericalError("denominator is outside positive uint128 range")
    if numerator == 0:
        return POSITIVE_F32_ZERO

    exponent = _floor_log2_ratio(numerator, denominator)

    # All values below the normal range share the subnormal scale 2**-149.
    if exponent < -126:
        significand = _round_ratio_ties_even(numerator << 149, denominator)
        if significand == 0:
            bits = 0
        elif significand <= (1 << 23):
            # 2**23 is the minimum normal number and has exactly this bit word.
            bits = significand
        else:  # Defensive: exponent < -126 mathematically prevents this.
            raise NumericalError("invalid rounded subnormal significand")
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    shift = 23 - exponent
    if shift >= 0:
        significand = _round_ratio_ties_even(
            numerator << shift, denominator
        )
    else:
        significand = _round_ratio_ties_even(
            numerator, denominator << -shift
        )

    # Rounding 1.111... can carry into the next binade.
    if significand == (1 << 24):
        significand = 1 << 23
        exponent += 1
    if not (1 << 23) <= significand < (1 << 24):
        raise NumericalError("invalid rounded normal significand")
    if exponent > 127:
        raise NumericalError("rational overflows finite binary32")

    exponent_field = exponent + 127
    fraction_field = significand - (1 << 23)
    bits = (exponent_field << 23) | fraction_field
    result = struct.unpack("<f", struct.pack("<I", bits))[0]
    if not math.isfinite(result):
        raise NumericalError("rational conversion produced a nonfinite value")
    return result


# Descriptive aliases used by older internal prototypes and by fixture tests.
rational_to_float32 = rational_to_f32
exact_rational_to_f32 = rational_to_f32


def f32_hex_le(value: object) -> str:
    """Return exactly eight lowercase hex digits for raw little-endian f32."""

    rounded = _host_f32(value)
    if not math.isfinite(rounded):
        raise NumericalError("raw event float32 must be finite")
    return struct.pack("<f", rounded).hex()


def from_f32_hex_le(encoded: str) -> float:
    """Decode an exact eight-digit little-endian binary32 hex string."""

    if (
        not isinstance(encoded, str)
        or len(encoded) != 8
        or any(character not in "0123456789abcdef" for character in encoded)
    ):
        raise NumericalError(
            "float32 encoding must be exactly eight lowercase hex digits"
        )
    value = struct.unpack("<f", bytes.fromhex(encoded))[0]
    if not math.isfinite(value):
        raise NumericalError("decoded float32 must be finite")
    return value


def _host_f32(value: object) -> float:
    """Round to binary32 with struct, used only for encoding/validation."""

    try:
        result = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, TypeError, ValueError, struct.error) as error:
        raise NumericalError("value cannot be represented as float32") from error
    return result


@lru_cache(maxsize=1)
def _jax_modules():
    """Import JAX lazily, after the standard-library command bootstrap."""

    try:
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore
    except ImportError as error:  # pragma: no cover - environment preflight
        raise RuntimeError("JAX is required for training arithmetic") from error
    return jax, jnp


@lru_cache(maxsize=1)
def _jax_scalar_kernels():
    jax, jnp = _jax_modules()

    @jax.jit
    def cast_kernel(value):
        return jnp.asarray(value, dtype=jnp.float32)

    @jax.jit
    def add_kernel(left, right):
        left32 = jnp.asarray(left, dtype=jnp.float32)
        right32 = jnp.asarray(right, dtype=jnp.float32)
        return jnp.asarray(left32 + right32, dtype=jnp.float32)

    @jax.jit
    def subtract_kernel(left, right):
        left32 = jnp.asarray(left, dtype=jnp.float32)
        right32 = jnp.asarray(right, dtype=jnp.float32)
        return jnp.asarray(left32 - right32, dtype=jnp.float32)

    @jax.jit
    def multiply_kernel(left, right):
        left32 = jnp.asarray(left, dtype=jnp.float32)
        right32 = jnp.asarray(right, dtype=jnp.float32)
        return jnp.asarray(left32 * right32, dtype=jnp.float32)

    @jax.jit
    def divide_kernel(left, right):
        left32 = jnp.asarray(left, dtype=jnp.float32)
        right32 = jnp.asarray(right, dtype=jnp.float32)
        return jnp.asarray(left32 / right32, dtype=jnp.float32)

    @jax.jit
    def absolute_kernel(value):
        value32 = jnp.asarray(value, dtype=jnp.float32)
        return jnp.asarray(jnp.abs(value32), dtype=jnp.float32)

    @jax.jit
    def log_kernel(value):
        value32 = jnp.asarray(value, dtype=jnp.float32)
        return jnp.asarray(jnp.log(value32), dtype=jnp.float32)

    @jax.jit
    def exp_kernel(value):
        value32 = jnp.asarray(value, dtype=jnp.float32)
        return jnp.asarray(jnp.exp(value32), dtype=jnp.float32)

    return (
        cast_kernel,
        add_kernel,
        subtract_kernel,
        multiply_kernel,
        divide_kernel,
        absolute_kernel,
        log_kernel,
        exp_kernel,
    )


def _jax_scalar_result(value: object, operation: str) -> float:
    jax, _ = _jax_modules()
    result = float(jax.device_get(value))
    if not math.isfinite(result):
        raise NumericalError(f"{operation} produced a nonfinite float32")
    # This also documents/guards the working dtype at the Python boundary.
    if struct.unpack("<f", struct.pack("<f", result))[0] != result:
        raise NumericalError(f"{operation} did not return an exact float32")
    return result


def f32(value: object) -> float:
    """Explicitly cast a scalar through JAX float32."""

    return _jax_scalar_result(_jax_scalar_kernels()[0](value), "f32 cast")


def f32_add(left: object, right: object) -> float:
    return _jax_scalar_result(
        _jax_scalar_kernels()[1](left, right), "float32 addition"
    )


def f32_sub(left: object, right: object) -> float:
    return _jax_scalar_result(
        _jax_scalar_kernels()[2](left, right), "float32 subtraction"
    )


def f32_mul(left: object, right: object) -> float:
    return _jax_scalar_result(
        _jax_scalar_kernels()[3](left, right), "float32 multiplication"
    )


def f32_div(left: object, right: object) -> float:
    return _jax_scalar_result(
        _jax_scalar_kernels()[4](left, right), "float32 division"
    )


def f32_abs(value: object) -> float:
    return _jax_scalar_result(
        _jax_scalar_kernels()[5](value), "float32 absolute value"
    )


def f32_log(value: object) -> float:
    return _jax_scalar_result(
        _jax_scalar_kernels()[6](value), "float32 logarithm"
    )


def f32_exp(value: object) -> float:
    return _jax_scalar_result(
        _jax_scalar_kernels()[7](value), "float32 exponential"
    )


@lru_cache(maxsize=1)
def _jax_weight_chunk_kernels():
    jax, jnp = _jax_modules()

    @jax.jit
    def stage_kernel(
        weights,
        positive_classes,
        selected_memberships,
        polarity,
        amount,
    ):
        weight_values = jnp.asarray(weights, dtype=jnp.float32)
        positives = jnp.asarray(positive_classes, dtype=jnp.bool_)
        memberships = jnp.asarray(selected_memberships, dtype=jnp.bool_)
        polarity_value = jnp.asarray(polarity, dtype=jnp.bool_)
        amount_value = jnp.asarray(amount, dtype=jnp.float32)
        boost = jnp.equal(
            jnp.logical_xor(positives, memberships),
            polarity_value,
        )
        exponents = jnp.asarray(
            amount_value * boost.astype(jnp.float32),
            dtype=jnp.float32,
        )
        factors = jnp.asarray(jnp.exp(exponents), dtype=jnp.float32)
        return jnp.asarray(weight_values * factors, dtype=jnp.float32)

    @jax.jit
    def normalize_kernel(weights, normalization):
        weight_values = jnp.asarray(weights, dtype=jnp.float32)
        factor = jnp.asarray(normalization, dtype=jnp.float32)
        return jnp.asarray(weight_values / factor, dtype=jnp.float32)

    return stage_kernel, normalize_kernel


def _finite_nonnegative_chunk(result: object, operation: str) -> tuple[float, ...]:
    jax, _ = _jax_modules()
    host = jax.device_get(result)
    try:
        values = tuple(float(value) for value in host.tolist())
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise NumericalError(f"{operation} returned an invalid vector") from exc
    for value in values:
        if (
            not math.isfinite(value)
            or value < 0.0
            or _host_f32(value) != value
        ):
            raise NumericalError(
                f"{operation} returned a nonfinite or invalid float32 weight"
            )
    return values


def stage_updated_weight_chunk(
    weights: Sequence[object],
    positive_classes: Sequence[bool],
    selected_memberships: Sequence[bool],
    polarity: bool,
    amount: object,
) -> tuple[float, ...]:
    """Vectorize a bounded group-weight update without changing row order."""

    if not (
        len(weights) == len(positive_classes) == len(selected_memberships)
    ):
        raise NumericalError("weight update chunk lengths differ")
    if not weights:
        return ()
    if not isinstance(polarity, bool):
        raise NumericalError("polarity must be Boolean")
    if not all(isinstance(value, bool) for value in positive_classes):
        raise NumericalError("positive-class chunk must contain Booleans")
    if not all(isinstance(value, bool) for value in selected_memberships):
        raise NumericalError("membership chunk must contain Booleans")
    checked_amount = require_finite(amount, "boosting amount")
    return _finite_nonnegative_chunk(
        _jax_weight_chunk_kernels()[0](
            weights,
            positive_classes,
            selected_memberships,
            polarity,
            checked_amount,
        ),
        "float32 staged-weight chunk",
    )


def normalize_updated_weight_chunk(
    staged_weights: Sequence[object],
    normalization_factor: object,
) -> tuple[float, ...]:
    """Vectorize bounded elementwise float32 division."""

    if not staged_weights:
        return ()
    factor = require_normalization(normalization_factor)
    return _finite_nonnegative_chunk(
        _jax_weight_chunk_kernels()[1](staged_weights, factor),
        "float32 normalized-weight chunk",
    )


@lru_cache(maxsize=32)
def _jax_tree_kernel(leaf_count: int):
    if (
        isinstance(leaf_count, bool)
        or not isinstance(leaf_count, int)
        or leaf_count < 2
        or leaf_count & (leaf_count - 1)
    ):
        raise NumericalError(
            "tree kernel leaf count must be a power of two of at least two"
        )
    jax, jnp = _jax_modules()

    @jax.jit
    def kernel(values):
        level = jnp.asarray(values, dtype=jnp.float32)
        width = leaf_count
        while width > 1:
            pairs = level.reshape((width // 2, 2))
            level = jnp.asarray(
                pairs[:, 0] + pairs[:, 1], dtype=jnp.float32
            )
            width //= 2
        return level[0]

    return kernel


def _reduce_power_of_two_block(values: Sequence[object]) -> float:
    leaf_count = len(values)
    if leaf_count == 0 or leaf_count & (leaf_count - 1):
        raise NumericalError("reduction block length must be a power of two")
    if leaf_count == 1:
        return f32(values[0])
    _, jnp = _jax_modules()
    array = jnp.asarray(values, dtype=jnp.float32)
    return _jax_scalar_result(
        _jax_tree_kernel(leaf_count)(array), "float32 tree reduction"
    )


@lru_cache(maxsize=32)
def _jax_batched_tree_kernel(row_capacity: int, leaf_count: int):
    if (
        isinstance(row_capacity, bool)
        or not isinstance(row_capacity, int)
        or row_capacity < 1
        or isinstance(leaf_count, bool)
        or not isinstance(leaf_count, int)
        or leaf_count < 1
        or leaf_count & (leaf_count - 1)
    ):
        raise NumericalError("invalid batched tree shape")
    jax, jnp = _jax_modules()

    @jax.jit
    def kernel(values):
        level = jnp.asarray(values, dtype=jnp.float32)
        width = leaf_count
        while width > 1:
            triples = level.reshape((row_capacity, width // 2, 2))
            level = jnp.asarray(
                triples[:, :, 0] + triples[:, :, 1],
                dtype=jnp.float32,
            )
            width //= 2
        return level[:, 0]

    return kernel


def batched_fixed_tree_reduce(
    rows: Sequence[Sequence[object]],
    *,
    max_values: int = DEFAULT_REDUCTION_CHUNK_VALUES,
) -> tuple[float, ...]:
    """Reduce several small canonical sequences in one bounded JAX batch.

    Every row is right-padded independently with positive float32 zero to the
    same power-of-two width.  Extra all-zero rows pad the compiled batch shape;
    only supplied rows are returned.
    """

    if (
        isinstance(max_values, bool)
        or not isinstance(max_values, int)
        or max_values < 1
    ):
        raise NumericalError("batched reduction bound must be positive")
    if not rows:
        return ()
    maximum_length = max((len(row) for row in rows), default=0)
    leaf_count = 1 << max(0, maximum_length - 1).bit_length()
    row_capacity = max_values // leaf_count
    if row_capacity < 1 or len(rows) > row_capacity:
        raise NumericalError("batched reductions exceed their value bound")
    padded: list[list[float]] = []
    for row_index, row in enumerate(rows):
        values: list[float] = []
        for column_index, raw in enumerate(row):
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise NumericalError(
                    f"batched reduction value [{row_index},{column_index}] "
                    "is invalid"
                ) from exc
            if not math.isfinite(value):
                raise NumericalError("batched reduction input is nonfinite")
            values.append(value)
        values.extend([POSITIVE_F32_ZERO] * (leaf_count - len(values)))
        padded.append(values)
    zero_row = [POSITIVE_F32_ZERO] * leaf_count
    padded.extend([zero_row] * (row_capacity - len(padded)))
    jax, jnp = _jax_modules()
    observed = jax.device_get(
        _jax_batched_tree_kernel(row_capacity, leaf_count)(
            jnp.asarray(padded, dtype=jnp.float32)
        )
    )
    try:
        result = tuple(
            float(value) for value in observed[: len(rows)].tolist()
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise NumericalError("batched tree reduction returned invalid data") from exc
    if any(
        not math.isfinite(value) or _host_f32(value) != value
        for value in result
    ):
        raise NumericalError(
            "batched tree reduction returned a nonfinite or non-float32 value"
        )
    return result


@lru_cache(maxsize=32)
def _jax_batched_residual_kernel(batch_capacity: int):
    if (
        isinstance(batch_capacity, bool)
        or not isinstance(batch_capacity, int)
        or batch_capacity < 1
    ):
        raise NumericalError("invalid residual batch capacity")
    jax, jnp = _jax_modules()

    @jax.jit
    def kernel(base, contributions):
        base_value = jnp.asarray(base, dtype=jnp.float32)
        values = jnp.asarray(contributions, dtype=jnp.float32)
        residuals = jnp.asarray(
            base_value - values, dtype=jnp.float32
        )
        centered = jnp.asarray(
            residuals - jnp.float32(0.5), dtype=jnp.float32
        )
        errors = jnp.asarray(
            jnp.float32(0.5) - jnp.abs(centered),
            dtype=jnp.float32,
        )
        return residuals, errors

    return kernel


def batched_residual_errors(
    base: object,
    contributions: Sequence[object],
    *,
    batch_capacity: int,
) -> tuple[tuple[float, float], ...]:
    """Apply the specified residual/error rounding graph to one bounded batch."""

    if (
        isinstance(batch_capacity, bool)
        or not isinstance(batch_capacity, int)
        or batch_capacity < 1
        or len(contributions) > batch_capacity
    ):
        raise NumericalError("residual batch exceeds its declared capacity")
    if not contributions:
        return ()
    checked_base = require_finite(base, "base mass")
    values: list[float] = []
    for index, raw in enumerate(contributions):
        values.append(require_finite(raw, f"feature contribution[{index}]"))
    values.extend(
        [POSITIVE_F32_ZERO] * (batch_capacity - len(values))
    )
    jax, jnp = _jax_modules()
    residual_values, error_values = jax.device_get(
        _jax_batched_residual_kernel(batch_capacity)(
            jnp.asarray(checked_base, dtype=jnp.float32),
            jnp.asarray(values, dtype=jnp.float32),
        )
    )
    try:
        result = tuple(
            (float(residual), float(error))
            for residual, error in zip(
                residual_values[: len(contributions)].tolist(),
                error_values[: len(contributions)].tolist(),
                strict=True,
            )
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise NumericalError("residual batch returned invalid data") from exc
    for residual, error in result:
        if (
            not math.isfinite(residual)
            or _host_f32(residual) != residual
            or not math.isfinite(error)
            or _host_f32(error) != error
            or not 0.0 <= error <= 0.5
        ):
            raise NumericalError("residual batch returned an invalid result")
    return result


class StreamingF32Tree:
    """Streaming implementation of the canonical padded binary-tree reduce.

    At most one partial subtree per level is retained, so memory is
    ``O(log n)``.  ``finish`` feeds positive float32 zero leaves on the right
    until the leaf count is a power of two, exactly matching a materialized
    balanced tree.
    """

    __slots__ = ("_count", "_finished", "_levels")

    def __init__(self) -> None:
        self._count = 0
        self._finished = False
        self._levels: list[float | None] = []

    @property
    def count(self) -> int:
        return self._count

    def add(self, value: object) -> None:
        if self._finished:
            raise NumericalError("cannot add to a finished reduction")
        self._add_subtree(f32(value), 0)

    def _add_subtree(self, value: float, subtree_level: int) -> None:
        """Merge an already reduced aligned subtree into the binary counter."""

        carry = value
        level = subtree_level
        while True:
            if level >= len(self._levels):
                self._levels.extend(
                    [None] * (level - len(self._levels))
                )
                self._levels.append(carry)
                break
            left = self._levels[level]
            if left is None:
                self._levels[level] = carry
                break
            self._levels[level] = None
            carry = f32_add(left, carry)
            level += 1
        self._count += 1 << subtree_level

    def extend_chunk(self, values: Sequence[object]) -> None:
        """Add one bounded materialized chunk with vectorized JAX subtrees."""

        if self._finished:
            raise NumericalError("cannot add to a finished reduction")
        position = 0
        while position < len(values):
            remaining = len(values) - position
            largest_remaining = 1 << (remaining.bit_length() - 1)
            if self._count == 0:
                block_size = largest_remaining
            else:
                alignment = self._count & -self._count
                block_size = min(alignment, largest_remaining)
            block = values[position : position + block_size]
            partial = _reduce_power_of_two_block(block)
            self._add_subtree(partial, block_size.bit_length() - 1)
            position += block_size

    def extend(self, values: Iterable[object]) -> None:
        chunk: list[object] = []
        for value in values:
            chunk.append(value)
            if len(chunk) == DEFAULT_REDUCTION_CHUNK_VALUES:
                self.extend_chunk(chunk)
                chunk.clear()
        if chunk:
            self.extend_chunk(chunk)

    def finish(self) -> float:
        if self._finished:
            raise NumericalError("reduction has already been finished")
        if self._count == 0:
            self._finished = True
            return POSITIVE_F32_ZERO
        target_count = 1 << (self._count - 1).bit_length()
        while self._count < target_count:
            remaining = target_count - self._count
            alignment = self._count & -self._count
            largest_remaining = 1 << (remaining.bit_length() - 1)
            block_size = min(alignment, largest_remaining)
            # The reduction of an all-positive-zero subtree is positive zero.
            self._add_subtree(
                POSITIVE_F32_ZERO, block_size.bit_length() - 1
            )
        self._finished = True
        top_level = target_count.bit_length() - 1
        if (
            top_level >= len(self._levels)
            or self._levels[top_level] is None
            or any(
                value is not None
                for index, value in enumerate(self._levels)
                if index != top_level
            )
        ):
            raise NumericalError("internal binary-tree reduction invariant failed")
        return self._levels[top_level]  # type: ignore[return-value]


def fixed_tree_reduce(values: Iterable[object]) -> float:
    """Reduce canonical-order values with the versioned float32 tree."""

    accumulator = StreamingF32Tree()
    accumulator.extend(values)
    return accumulator.finish()


reduce_f32 = fixed_tree_reduce


def hierarchical_f32_reduce(
    canonical_partitions: Iterable[Iterable[object]],
) -> float:
    """Reduce each shard locally, then shard partials in canonical order."""

    return fixed_tree_reduce(
        fixed_tree_reduce(partition) for partition in canonical_partitions
    )


def require_finite(value: object, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise NumericalError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise NumericalError(f"{name} must be finite")
    return result


def require_error(value: object, name: str = "weighted error") -> float:
    result = require_finite(value, name)
    if not 0.0 <= result <= 0.5:
        raise NumericalError(f"{name} must be in [0, 0.5]")
    return result


def require_normalization(
    value: object, name: str = "normalization factor"
) -> float:
    result = require_finite(value, name)
    if result <= 0.0:
        raise NumericalError(f"{name} must be greater than zero")
    return result


def validate_weights(
    values: Iterable[object], *, require_positive_sum: bool = True
) -> tuple[int, int, int]:
    """Validate weights and return ``(count, zero_count, subnormal_count)``."""

    count = 0
    zero_count = 0
    subnormal_count = 0
    tree = StreamingF32Tree()
    for raw_value in values:
        value = require_finite(raw_value, f"weight[{count}]")
        if value < 0.0:
            raise NumericalError(f"weight[{count}] must be nonnegative")
        rounded = f32(value)
        if rounded == 0.0:
            zero_count += 1
        elif abs(rounded) < float.fromhex("0x1.0000000000000p-126"):
            subnormal_count += 1
        tree.add(rounded)
        count += 1
    total = tree.finish()
    if require_positive_sum and (count == 0 or total <= 0.0):
        raise NumericalError("weights must have a finite positive sum")
    return count, zero_count, subnormal_count


def residual_error(base: object, contribution: object) -> tuple[float, float]:
    """Compute production ``res`` and ``err`` with every rounding point."""

    residual = f32_sub(base, contribution)
    centered = f32_sub(residual, 0.5)
    error = f32_sub(0.5, f32_abs(centered))
    require_error(error)
    return residual, error


def error_from_residual(residual: object) -> float:
    """Compute the production weighted error for one residual."""

    return residual_error(residual, 0.0)[1]


def compute_feature_choice(
    base: object,
    contributions: Mapping[int, object] | Sequence[object],
) -> FeatureChoice:
    """Choose the lowest feature ID attaining the computed minimum error."""

    if isinstance(contributions, Mapping):
        ordered = sorted(contributions.items())
    else:
        ordered = list(enumerate(contributions))
    if not ordered:
        raise NumericalError("at least one feature contribution is required")

    best: FeatureChoice | None = None
    seen: set[int] = set()
    for feature_id, contribution in ordered:
        if (
            isinstance(feature_id, bool)
            or not isinstance(feature_id, int)
            or not 0 <= feature_id <= MAX_UINT32
        ):
            raise NumericalError("feature ID must be a uint32")
        if feature_id in seen:
            raise NumericalError("duplicate feature ID")
        seen.add(feature_id)
        residual, error = residual_error(base, contribution)
        choice = FeatureChoice(
            feature_id=feature_id,
            residual=residual,
            error=error,
            polarity=(residual < 0.5),
        )
        if best is None or (choice.error, choice.feature_id) < (
            best.error,
            best.feature_id,
        ):
            best = choice
    assert best is not None
    return best


def update_amount(error: object) -> float:
    """Compute the legacy-smoothed production amount in explicit float32."""

    checked_error = require_error(error)
    numerator = f32_sub(1.0, checked_error)
    denominator = f32_add(checked_error, f32(LEGACY_EPS))
    amount = f32_log(f32_div(numerator, denominator))
    return require_finite(amount, "boosting amount")


amount_from_error = update_amount


def score_from_amount(amount: object, polarity: bool) -> float:
    if not isinstance(polarity, bool):
        raise NumericalError("polarity must be Boolean")
    sign = 1.0 if polarity else -1.0
    return require_finite(
        f32_mul(amount, sign), "feature score"
    )


def stage_updated_weight(
    weight: object,
    positive_class: bool,
    selected_membership: bool,
    polarity: bool,
    amount: object,
) -> float:
    """Compute one staged unnormalized group weight."""

    if not all(
        isinstance(value, bool)
        for value in (positive_class, selected_membership, polarity)
    ):
        raise NumericalError("class, membership, and polarity must be Boolean")
    current = require_finite(weight, "current weight")
    if current < 0.0:
        raise NumericalError("current weight must be nonnegative")
    boost = ((positive_class ^ selected_membership) == polarity)
    exponent = f32_mul(amount, 1.0 if boost else 0.0)
    staged = f32_mul(current, f32_exp(exponent))
    if staged < 0.0:
        raise NumericalError("updated weight must be nonnegative")
    return require_finite(staged, "updated weight")


def normalize_updated_weight(
    staged_weight: object, normalization_factor: object
) -> float:
    staged = require_finite(staged_weight, "staged weight")
    if staged < 0.0:
        raise NumericalError("staged weight must be nonnegative")
    factor = require_normalization(normalization_factor)
    normalized = f32_div(staged, factor)
    if normalized < 0.0:
        raise NumericalError("normalized weight must be nonnegative")
    return require_finite(normalized, "normalized weight")


def production_weight_update(
    weights: Sequence[object],
    positive_classes: Sequence[bool],
    selected_memberships: Sequence[bool],
    polarity: bool,
    error: object,
) -> WeightUpdate:
    """Small in-memory composition of the production scalar helpers."""

    if not (
        len(weights)
        == len(positive_classes)
        == len(selected_memberships)
    ):
        raise NumericalError("weight, class, and membership lengths differ")
    if not weights:
        raise NumericalError("cannot update an empty weight vector")
    amount = update_amount(error)
    score = score_from_amount(amount, polarity)
    staged = tuple(
        stage_updated_weight(weight, label, membership, polarity, amount)
        for weight, label, membership in zip(
            weights, positive_classes, selected_memberships, strict=True
        )
    )
    normalization = require_normalization(fixed_tree_reduce(staged))
    normalized = tuple(
        normalize_updated_weight(value, normalization) for value in staged
    )
    return WeightUpdate(
        amount=amount,
        score=score,
        unnormalized=staged,
        normalization_factor=normalization,
        normalized=normalized,
    )


@lru_cache(maxsize=1)
def _compat_kernel():
    """Build the pinned-oracle-compatible JIT kernel lazily."""

    jax, jnp = _jax_modules()

    @jax.jit
    def kernel(weights, scores, rows, columns, positive_labels):
        row_count = weights.shape[0]
        feature_count = scores.shape[0]
        residuals = weights.dot(positive_labels) - jax.ops.segment_sum(
            (weights * (2 * positive_labels - 1)).take(rows),
            columns,
            feature_count,
        )
        errors = 0.5 - jnp.abs(residuals - 0.5)
        best_feature_id = errors.argmin()
        polarity = residuals.at[best_feature_id].get() < 0.5
        minimum_error = errors.at[best_feature_id].get()
        amount = jnp.log(
            (1 - minimum_error) / (minimum_error + LEGACY_EPS)
        )
        selected = jnp.zeros(row_count, dtype=bool).at[
            jnp.where(columns == best_feature_id, rows, row_count)
        ].set(True, mode="drop")
        next_weights = weights * jnp.exp(
            amount * (positive_labels ^ selected == polarity)
        )
        next_weights = next_weights / next_weights.sum()
        score = amount * (2 * polarity - 1)
        next_scores = scores.at[best_feature_id].add(score)
        return next_weights, next_scores, best_feature_id, score

    return kernel


def compat_initial_weights(signed_labels: object):
    """Run the oracle's original signed-int32 initialization expression."""

    _, jnp = _jax_modules()
    labels = jnp.asarray(signed_labels, dtype=jnp.int32)
    if labels.ndim != 1 or labels.shape[0] < 1:
        raise NumericalError("signed labels must be a nonempty vector")
    if bool(jnp.any(labels == 0)):
        raise NumericalError("signed labels cannot contain zero")
    # Deliberately preserve the original operation sequence and inferred dtype.
    weights = jnp.abs(labels) / jnp.sum(jnp.abs(labels))
    if not bool(jnp.all(jnp.isfinite(weights))):
        raise NumericalError("compatibility initialization is nonfinite")
    return weights


def compat_update(
    weights: object,
    scores: object,
    rows: object,
    columns: object,
    signed_labels: object,
    *,
    limits: BoundedKernelLimits = DEFAULT_COMPAT_LIMITS,
):
    """Run one bounded update matching the pinned legacy JAX operation graph.

    Returns exactly ``(next_weights, next_scores, best_feature_id, score)``.
    The first two values remain JAX arrays so tests can compare their raw bytes
    and dtype directly with the isolated oracle.
    """

    jax, jnp = _jax_modules()
    weight_array = jnp.asarray(weights, dtype=jnp.float32)
    score_array = jnp.asarray(scores, dtype=jnp.float32)
    row_array = jnp.asarray(rows, dtype=jnp.uint32)
    column_array = jnp.asarray(columns, dtype=jnp.uint32)
    label_array = jnp.asarray(signed_labels, dtype=jnp.int32)

    if weight_array.ndim != 1 or label_array.ndim != 1:
        raise NumericalError("weights and signed labels must be vectors")
    if score_array.ndim != 1 or row_array.ndim != 1 or column_array.ndim != 1:
        raise NumericalError("scores, rows, and columns must be vectors")
    if weight_array.shape[0] != label_array.shape[0]:
        raise NumericalError("weight and label lengths differ")
    if row_array.shape[0] != column_array.shape[0]:
        raise NumericalError("COO row and column lengths differ")
    if not 1 <= weight_array.shape[0] <= limits.max_rows:
        raise NumericalError("compatibility row cap exceeded")
    if not 1 <= score_array.shape[0] <= limits.max_features:
        raise NumericalError("compatibility feature cap exceeded")
    if row_array.shape[0] > limits.max_postings:
        raise NumericalError("compatibility posting cap exceeded")
    if not bool(jnp.all(jnp.isfinite(weight_array))):
        raise NumericalError("compatibility weights must be finite")
    if not bool(jnp.all(weight_array >= 0)):
        raise NumericalError("compatibility weights must be nonnegative")
    if not bool(jnp.all(jnp.isfinite(score_array))):
        raise NumericalError("compatibility scores must be finite")
    if bool(jnp.any(label_array == 0)):
        raise NumericalError("signed labels cannot contain zero")
    if row_array.shape[0]:
        if not bool(jnp.all(row_array < weight_array.shape[0])):
            raise NumericalError("COO row index is out of range")
        if not bool(jnp.all(column_array < score_array.shape[0])):
            raise NumericalError("COO feature index is out of range")

    result = _compat_kernel()(
        weight_array,
        score_array,
        row_array,
        column_array,
        label_array > 0,
    )
    next_weights, next_scores, best_feature_id, score = result
    jax.block_until_ready(next_weights)
    if not bool(jnp.all(jnp.isfinite(next_weights))):
        raise NumericalError("compatibility update produced nonfinite weights")
    if not bool(jnp.all(jnp.isfinite(next_scores))):
        raise NumericalError("compatibility update produced nonfinite scores")
    if not math.isfinite(float(score)):
        raise NumericalError("compatibility update produced a nonfinite score")
    return next_weights, next_scores, int(best_feature_id), float(score)


bounded_exact_candidate_update = compat_update
candidate_update = compat_update
