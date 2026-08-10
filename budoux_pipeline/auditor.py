"""Independent float64 numerical auditor utilities.

The auditor is intentionally standard-library-only, single-process, and based
on ``math.fsum``.  Its bounds are operational cross-checks, not formal proofs
of every JAX transcendental implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct
from typing import Iterable, Mapping, Sequence


AUDITOR_SCHEMA_VERSION = 1
FLOAT32_EPS = float.fromhex("0x1.0000000000000p-23")
LEGACY_EPS = float.fromhex("0x1.0000000000000p-52")
MIN_F32_SUBNORMAL = float.fromhex("0x1.0000000000000p-149")
MAX_F32 = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]


class AuditError(ValueError):
    """An invalid reference state or failed operational audit."""


@dataclass(frozen=True)
class Interval:
    """A closed finite interval."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)):
            raise AuditError("interval endpoints must be finite")
        if self.lo > self.hi:
            raise AuditError("interval lower endpoint exceeds upper endpoint")

    def contains(self, value: float) -> bool:
        return self.lo <= value <= self.hi


@dataclass(frozen=True)
class ReductionAudit:
    value: float
    absolute_term_sum: float
    tolerance: float
    interval: Interval


@dataclass(frozen=True)
class FeatureAudit:
    feature_id: int
    residual: float
    residual_interval: Interval
    error: float
    error_interval: Interval


@dataclass(frozen=True)
class CandidateSummary:
    """Bounded persisted representation of a numerical candidate set."""

    candidate_count: int
    candidate_hash: str
    selected_members: tuple[int, ...]
    candidate_sample: tuple[int, ...]
    unique_winner: int | None


@dataclass(frozen=True)
class Observation:
    reference: float
    observed: float
    tolerance: float
    accepted: bool


@dataclass(frozen=True)
class NormalizationAudit:
    pre_update_sum: ReductionAudit
    staged_sum: ReductionAudit
    published_sum: ReductionAudit
    recorded_normalization: Observation
    pre_update_normalized: bool
    staged_matches_factor: bool
    published_normalized: bool


@dataclass(frozen=True)
class UpdateReference:
    amount: float
    score: float
    staged_weight: float
    normalized_weight: float | None


class _FsumAccumulator:
    """Bounded floating expansion finalized by ``math.fsum``."""

    __slots__ = ("_partials",)

    def __init__(self) -> None:
        self._partials: list[float] = []

    def add(self, value: float) -> None:
        x = value
        insertion = 0
        for y in self._partials:
            if abs(x) < abs(y):
                x, y = y, x
            high = x + y
            if not math.isfinite(high):
                raise AuditError("finite terms overflowed during audited sum")
            low = y - (high - x)
            if low:
                self._partials[insertion] = low
                insertion += 1
            x = high
        self._partials[insertion:] = [x]

    def total(self) -> float:
        try:
            return math.fsum(self._partials)
        except (OverflowError, ValueError) as error:
            raise AuditError("audited sum is not finite") from error


def round_f32(value: float) -> float:
    """Round a finite Python number to IEEE-754 binary32."""

    try:
        rounded = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, TypeError, ValueError, struct.error) as error:
        raise AuditError("value is not representable as finite float32") from error
    if not math.isfinite(rounded):
        raise AuditError("value is not representable as finite float32")
    return rounded


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", round_f32(value)))[0]


def _f32_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def next_f32_up(value: float) -> float:
    """Bit-level nextafter toward positive infinity."""

    rounded = round_f32(value)
    bits = _f32_bits(rounded)
    magnitude = bits & 0x7FFFFFFF
    if magnitude == 0:
        return MIN_F32_SUBNORMAL
    if bits == 0x7F7FFFFF:
        return math.inf
    if bits & 0x80000000:
        return _f32_from_bits(bits - 1)
    return _f32_from_bits(bits + 1)


def next_f32_down(value: float) -> float:
    """Bit-level nextafter toward negative infinity."""

    rounded = round_f32(value)
    bits = _f32_bits(rounded)
    magnitude = bits & 0x7FFFFFFF
    if magnitude == 0:
        return -MIN_F32_SUBNORMAL
    if bits == 0xFF7FFFFF:
        return -math.inf
    if bits & 0x80000000:
        return _f32_from_bits(bits + 1)
    return _f32_from_bits(bits - 1)


def ulp32(value: float) -> float:
    """Return the larger distance to adjacent finite binary32 values."""

    rounded = round_f32(value)
    distances: list[float] = []
    lower = next_f32_down(rounded)
    upper = next_f32_up(rounded)
    if math.isfinite(lower):
        distances.append(rounded - lower)
    if math.isfinite(upper):
        distances.append(upper - rounded)
    if not distances:
        raise AuditError("float32 has no adjacent finite value")
    result = max(distances)
    if not math.isfinite(result) or result <= 0.0:
        raise AuditError("invalid float32 ULP")
    return result


def tolerance(value: float, absolute_term_sum: float) -> float:
    """The specified independent reduction tolerance."""

    if not (math.isfinite(value) and math.isfinite(absolute_term_sum)):
        raise AuditError("tolerance inputs must be finite")
    if absolute_term_sum < 0.0:
        raise AuditError("absolute term sum must be nonnegative")
    return max(
        1e-7,
        32.0 * FLOAT32_EPS * absolute_term_sum,
        1e-6 * abs(value),
    )


def derived_tolerance(reference: float) -> float:
    """Tolerance for score, log, exp, and elementwise update checks."""

    if not math.isfinite(reference):
        raise AuditError("derived reference must be finite")
    rounded = round_f32(reference)
    return max(1e-7, 1e-6 * abs(reference), 16.0 * ulp32(rounded))


def reduction_reference(terms: Iterable[float]) -> ReductionAudit:
    """Audit one mathematical reduction with deterministic ``math.fsum``."""

    values = _FsumAccumulator()
    absolute_values = _FsumAccumulator()
    for index, raw in enumerate(terms):
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as error:
            raise AuditError(f"term {index} is not finite") from error
        if not math.isfinite(value):
            raise AuditError(f"term {index} is not finite")
        values.add(value)
        absolute_values.add(abs(value))
    result = values.total()
    absolute_sum = absolute_values.total()
    allowance = tolerance(result, absolute_sum)
    return ReductionAudit(
        value=result,
        absolute_term_sum=absolute_sum,
        tolerance=allowance,
        interval=Interval(result - allowance, result + allowance),
    )


def observed_reduction(
    observed: float, reference: ReductionAudit
) -> Observation:
    observed_value = float(observed)
    accepted = (
        math.isfinite(observed_value)
        and abs(observed_value - reference.value) <= reference.tolerance
    )
    return Observation(
        reference=reference.value,
        observed=observed_value,
        tolerance=reference.tolerance,
        accepted=accepted,
    )


def observed_derived(observed: float, reference: float) -> Observation:
    allowance = derived_tolerance(reference)
    observed_value = float(observed)
    return Observation(
        reference=reference,
        observed=observed_value,
        tolerance=allowance,
        accepted=(
            math.isfinite(observed_value)
            and abs(observed_value - reference) <= allowance
        ),
    )


def _error_function(residual: float) -> float:
    return 0.5 - abs(residual - 0.5)


def propagate_error_interval(residual: Interval) -> Interval:
    """Propagate a residual interval outward through the error formula."""

    values = [_error_function(residual.lo), _error_function(residual.hi)]
    if residual.lo <= 0.5 <= residual.hi:
        values.append(0.5)
    return Interval(min(values), max(values))


def feature_error_audit(
    feature_id: int,
    base: ReductionAudit,
    contribution: ReductionAudit,
) -> FeatureAudit:
    """Construct the specified subtraction and error interval for a feature."""

    if isinstance(feature_id, bool) or not isinstance(feature_id, int):
        raise AuditError("feature ID must be an integer")
    residual = base.value - contribution.value
    if not math.isfinite(residual):
        raise AuditError("audited residual is nonfinite")
    subtraction_allowance = (
        base.tolerance
        + contribution.tolerance
        + ulp32(round_f32(residual))
    )
    residual_interval = Interval(
        residual - subtraction_allowance,
        residual + subtraction_allowance,
    )
    error = _error_function(residual)
    return FeatureAudit(
        feature_id=feature_id,
        residual=residual,
        residual_interval=residual_interval,
        error=error,
        error_interval=propagate_error_interval(residual_interval),
    )


def feature_reference(
    feature_id: int,
    weights: Sequence[float],
    positive_classes: Sequence[bool],
    posting_rows: Iterable[int],
) -> FeatureAudit:
    """Audit one feature directly from canonical rows and postings."""

    if len(weights) != len(positive_classes):
        raise AuditError("weight and class lengths differ")
    base = reduction_reference(
        float(weight) * (1.0 if positive else 0.0)
        for weight, positive in zip(weights, positive_classes, strict=True)
    )
    contribution_terms: list[float] = []
    seen: set[int] = set()
    for row in posting_rows:
        if isinstance(row, bool) or not isinstance(row, int):
            raise AuditError("posting row must be an integer")
        if not 0 <= row < len(weights):
            raise AuditError("posting row is out of range")
        if row in seen:
            raise AuditError("duplicate posting row for a feature")
        seen.add(row)
        contribution_terms.append(
            float(weights[row]) * (1.0 if positive_classes[row] else -1.0)
        )
    contribution = reduction_reference(contribution_terms)
    return feature_error_audit(feature_id, base, contribution)


def candidate_feature_ids(
    error_intervals: Mapping[int, Interval],
) -> tuple[int, ...]:
    """Return ``C = {j | lo_j <= min_k(hi_k)}`` in feature-ID order."""

    if not error_intervals:
        raise AuditError("at least one feature interval is required")
    threshold = min(interval.hi for interval in error_intervals.values())
    return tuple(
        feature_id
        for feature_id, interval in sorted(error_intervals.items())
        if interval.lo <= threshold
    )


def unique_interval_winner(
    error_intervals: Mapping[int, Interval],
) -> int | None:
    """Return the unique strictly separated interval winner, if any."""

    if not error_intervals:
        raise AuditError("at least one feature interval is required")
    for feature_id, interval in sorted(error_intervals.items()):
        if all(
            feature_id == other_id or interval.hi < other.lo
            for other_id, other in error_intervals.items()
        ):
            return feature_id
    return None


def _hash_candidate_ids(candidate_ids: Iterable[int]) -> str:
    """Hash the canonical compact JSON array without materializing it."""

    digest = hashlib.sha256()
    digest.update(b"[")
    first = True
    for feature_id in candidate_ids:
        if not first:
            digest.update(b",")
        digest.update(str(feature_id).encode("ascii"))
        first = False
    digest.update(b"]")
    return digest.hexdigest()


def summarize_candidates(
    error_intervals: Mapping[int, Interval],
    selected_feature_ids: Iterable[int],
    *,
    sample_limit: int = 32,
) -> CandidateSummary:
    """Validate selections and produce a bounded near-tie diagnostic."""

    if (
        isinstance(sample_limit, bool)
        or not isinstance(sample_limit, int)
        or sample_limit < 0
    ):
        raise AuditError("sample limit must be a nonnegative integer")
    candidates = candidate_feature_ids(error_intervals)
    candidate_set = set(candidates)
    selected = tuple(sorted(set(selected_feature_ids)))
    if any(feature_id not in candidate_set for feature_id in selected):
        raise AuditError("a reducer selected a feature outside candidate set C")
    winner = unique_interval_winner(error_intervals)
    if winner is not None and any(value != winner for value in selected):
        raise AuditError("a reducer disagrees with the unique audited winner")
    return CandidateSummary(
        candidate_count=len(candidates),
        candidate_hash=_hash_candidate_ids(candidates),
        selected_members=selected,
        candidate_sample=candidates[:sample_limit],
        unique_winner=winner,
    )


def permitted_polarities(residual_interval: Interval) -> tuple[bool, ...]:
    """Return permitted polarities under the specified interval rule."""

    if residual_interval.hi < 0.5:
        return (True,)
    if residual_interval.lo >= 0.5:
        return (False,)
    return (False, True)


def validate_polarity(
    residual_interval: Interval, polarity: bool
) -> None:
    if not isinstance(polarity, bool):
        raise AuditError("polarity must be Boolean")
    if polarity not in permitted_polarities(residual_interval):
        raise AuditError("selected polarity is outside the audited candidates")


def update_reference(
    weight: float,
    positive_class: bool,
    selected_membership: bool,
    polarity: bool,
    error: float,
    *,
    normalization_factor: float | None = None,
) -> UpdateReference:
    """Independent binary64 reference for one chosen-feature row update."""

    numeric_weight = float(weight)
    numeric_error = float(error)
    if not math.isfinite(numeric_weight) or numeric_weight < 0.0:
        raise AuditError("reference weight must be finite and nonnegative")
    if not math.isfinite(numeric_error) or not 0.0 <= numeric_error <= 0.5:
        raise AuditError("reference error must be finite and in [0, 0.5]")
    if not all(
        isinstance(value, bool)
        for value in (positive_class, selected_membership, polarity)
    ):
        raise AuditError("class, membership, and polarity must be Boolean")
    amount = math.log(
        (1.0 - numeric_error) / (numeric_error + LEGACY_EPS)
    )
    score = amount * (1.0 if polarity else -1.0)
    boost = ((positive_class ^ selected_membership) == polarity)
    staged = numeric_weight * math.exp(amount * (1.0 if boost else 0.0))
    if not all(math.isfinite(value) for value in (amount, score, staged)):
        raise AuditError("reference update is nonfinite")
    normalized: float | None = None
    if normalization_factor is not None:
        factor = float(normalization_factor)
        if not math.isfinite(factor) or factor <= 0.0:
            raise AuditError("reference normalization factor must be positive")
        normalized = staged / factor
        if not math.isfinite(normalized):
            raise AuditError("reference normalized weight is nonfinite")
    return UpdateReference(amount, score, staged, normalized)


def normalization_audit(
    pre_update_weights: Iterable[float],
    staged_weights: Iterable[float],
    published_weights: Iterable[float],
    recorded_normalization_factor: float,
) -> NormalizationAudit:
    """Audit the three distinct normalization states."""

    pre = reduction_reference(pre_update_weights)
    staged = reduction_reference(staged_weights)
    published = reduction_reference(published_weights)
    factor_observation = observed_reduction(
        recorded_normalization_factor, staged
    )
    return NormalizationAudit(
        pre_update_sum=pre,
        staged_sum=staged,
        published_sum=published,
        recorded_normalization=factor_observation,
        pre_update_normalized=abs(pre.value - 1.0) <= pre.tolerance,
        staged_matches_factor=factor_observation.accepted,
        published_normalized=(
            abs(published.value - 1.0) <= published.tolerance
        ),
    )


def grouped_expanded_reference(
    group_weight: float, multiplicity: int
) -> tuple[float, float]:
    """Return per-copy weight and its expanded ``math.fsum`` total."""

    numeric_weight = float(group_weight)
    if not math.isfinite(numeric_weight) or numeric_weight < 0.0:
        raise AuditError("group weight must be finite and nonnegative")
    if (
        isinstance(multiplicity, bool)
        or not isinstance(multiplicity, int)
        or multiplicity < 1
    ):
        raise AuditError("multiplicity must be a positive integer")
    per_copy = numeric_weight / multiplicity
    expanded = math.fsum(per_copy for _ in range(multiplicity))
    return per_copy, expanded
