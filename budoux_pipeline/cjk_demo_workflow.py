"""Holdout, scoring, bootstrap, native-runner, and reporting for CJK demo."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
import tempfile
import time
from typing import Any
import unicodedata

from .cjk_demo import (
    APPROVED_DEMO_MANIFEST,
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    RADID_FEATURE_CONTRACT,
    SCHEMA_VERSION,
    DemoDataError,
    GoldRecord,
    PrefixSelection,
    ends_at_strict_terminal,
    iter_hkcancor_records,
    iter_scorer_normalized_records,
    verified_icwb2_gold_members,
    verified_icwb2_members,
)
from .encoding import INVALID_CONTEXT
from .fsutil import atomic_write_bytes, canonical_json_bytes
from .storage import iter_catalogue


FeatureFactory = Callable[[tuple[str, str, str, str, str, str]], tuple[str, ...]]


def _production_radid_features(
    context: tuple[str, str, str, str, str, str],
) -> tuple[str, ...]:
    """The sole adapter to the production RadID feature-contract API."""

    from .feature_contracts import get_cjk_radid_features

    return get_cjk_radid_features(context)


def _gold_counts(records: Iterable[GoldRecord]) -> dict[str, int]:
    result = {
        "sentences": 0,
        "tokens": 0,
        "chars": 0,
        "internal_decisions": 0,
        "positive_internal_decisions": 0,
        "negative_internal_decisions": 0,
    }
    for record in records:
        result["sentences"] += 1
        result["tokens"] += record.token_count
        result["chars"] += record.char_count
        result["internal_decisions"] += record.internal_decisions
        result["positive_internal_decisions"] += record.internal_positive
        result["negative_internal_decisions"] += record.internal_negative
    return result


def _official_holdout_manifest_value(
    *,
    view: str,
    records: Sequence[GoldRecord],
    source_order: Sequence[str],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "official_gold_and_hkcancor_holdout",
        "view": view,
        "source_order": list(source_order),
        "records": [
            {
                "source_id": record.source_id,
                "record_id": record.record_id,
                "tokens": record.token_count,
                "chars": record.char_count,
                "internal_decisions": record.internal_decisions,
                "canonical_sha256": record.canonical_sha256(),
            }
            for record in records
        ],
    }


@dataclass(frozen=True, slots=True)
class HoldoutSelection:
    view: str
    records: tuple[GoldRecord, ...]
    source_order: tuple[str, ...]
    manifest_sha256: str

    def records_by_source(self) -> dict[str, tuple[GoldRecord, ...]]:
        return {
            source_id: tuple(
                record for record in self.records if record.source_id == source_id
            )
            for source_id in self.source_order
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "view": self.view,
            "manifest_sha256": self.manifest_sha256,
            "by_source": {
                source_id: _gold_counts(records)
                for source_id, records in self.records_by_source().items()
            },
            "total": _gold_counts(self.records),
        }


def _selected_training_record_texts(
    archive: bytes,
    prefixes: Mapping[str, PrefixSelection],
    manifest: Mapping[str, Any],
) -> set[str]:
    members = verified_icwb2_members(archive, manifest)
    texts = {record.text for record in prefixes["hk"].records}
    for source_id, raw in members.items():
        cutoff = prefixes[source_id].raw_record_cutoff
        texts.update(
            record.text
            for record in iter_scorer_normalized_records(raw, source_id=source_id)
            if record.raw_end <= cutoff
        )
    return texts


def _preserve_as_terminal_clusters(
    records: Iterable[GoldRecord],
) -> Iterator[GoldRecord]:
    group = 1
    for record in records:
        yield GoldRecord(
            source_id=record.source_id,
            record_id=f"{record.record_id}:terminal-group:{group}",
            tokens=record.tokens,
            raw_start=record.raw_start,
            raw_end=record.raw_end,
        )
        if ends_at_strict_terminal(record.text):
            group += 1


def assemble_official_holdout_views(
    archive: bytes,
    hkcancor_directory: os.PathLike[str] | str,
    prefixes: Mapping[str, PrefixSelection],
    *,
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> dict[str, HoldoutSelection]:
    """Assemble official gold/HK canonical and exact-text-clean views.

    Official files use UTF-8-sig decode, splitlines, line.split over all
    Unicode whitespace, empty-token records dropped, and concatenated token
    text. HK uses every conversation except FC-R017_v. Strict evaluation
    removes a record exactly when its normalized text equals a selected raw
    prefix record from any source.
    """

    order = tuple(manifest["source_order"])
    if set(prefixes) != set(order):
        raise DemoDataError("official holdout requires all five verified prefixes")
    gold_members = verified_icwb2_gold_members(archive, manifest)
    canonical_by_source: dict[str, tuple[GoldRecord, ...]] = {}
    for source_id, raw in gold_members.items():
        records: Iterable[GoldRecord] = iter_scorer_normalized_records(
            raw, source_id=source_id
        )
        if source_id == "as":
            records = _preserve_as_terminal_clusters(records)
        canonical_by_source[source_id] = tuple(records)

    hk_spec = manifest["sources"]["hk"]
    excluded = str(hk_spec["gold"]["exclude_file"])
    root = Path(hkcancor_directory)
    conversation_files = [
        path
        for path in root.iterdir()
        if path.is_file() and ":" not in path.name
    ]
    if excluded not in {path.name for path in conversation_files}:
        raise DemoDataError("excluded HK training conversation is missing")
    observed_conversations = len(conversation_files) - 1
    if observed_conversations != hk_spec["gold"]["conversation_files"]:
        raise DemoDataError(
            f"HK gold conversation count changed: {observed_conversations}"
        )
    marker = f":{excluded}:sent:"
    canonical_by_source["hk"] = tuple(
        record
        for record in iter_hkcancor_records(
            root,
            source_id="hk",
            first_file=str(hk_spec["first_file"]),
        )
        if marker not in record.record_id
    )

    training_texts = _selected_training_record_texts(archive, prefixes, manifest)
    canonical = tuple(
        record
        for source_id in order
        for record in canonical_by_source[source_id]
    )
    strict = tuple(record for record in canonical if record.text not in training_texts)

    for source_id in order:
        gold_contract = manifest["sources"][source_id]["gold"]
        canonical_observed = sum(
            record.internal_decisions
            for record in canonical
            if record.source_id == source_id
        )
        if canonical_observed != gold_contract["canonical_internal_decisions"]:
            raise DemoDataError(
                f"{source_id} canonical holdout decisions changed: "
                f"expected {gold_contract['canonical_internal_decisions']}, "
                f"observed {canonical_observed}"
            )
        expected = gold_contract["strict_internal_decisions"]
        observed = sum(
            record.internal_decisions
            for record in strict
            if record.source_id == source_id
        )
        if observed != expected:
            raise DemoDataError(
                f"{source_id} strict holdout decisions changed: "
                f"expected {expected}, observed {observed}"
            )
    expected_total = manifest["holdout"]["strict_internal_decisions"]
    if sum(record.internal_decisions for record in strict) != expected_total:
        raise DemoDataError("strict five-source holdout decision total changed")

    result: dict[str, HoldoutSelection] = {}
    for view, records in (
        ("canonical_official", canonical),
        ("strict_exact_text_decontaminated", strict),
    ):
        value = _official_holdout_manifest_value(
            view=view,
            records=records,
            source_order=order,
        )
        result[view] = HoldoutSelection(
            view=view,
            records=records,
            source_order=order,
            manifest_sha256=hashlib.sha256(canonical_json_bytes(value)).hexdigest(),
        )
    return result


def write_holdout_manifest(
    selection: HoldoutSelection,
    destination: os.PathLike[str] | str,
) -> None:
    value = _official_holdout_manifest_value(
        view=selection.view,
        records=selection.records,
        source_order=selection.source_order,
    )
    digest = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    if digest != selection.manifest_sha256:
        raise DemoDataError("holdout selection changed before publication")
    atomic_write_bytes(destination, canonical_json_bytes(value), mode=0o600)


@dataclass(slots=True)
class _PendingExample:
    left: tuple[str, str, str]
    positive: bool
    right: list[str] = field(default_factory=list)


def _iter_character_labels(record: GoldRecord) -> Iterator[tuple[str, bool]]:
    for token in record.tokens:
        for index, character in enumerate(token):
            yield character, index == len(token) - 1


def _iter_context_examples_one_stream(
    records: Iterable[GoldRecord],
    feature_factory: FeatureFactory,
) -> Iterator[tuple[bool, tuple[str, ...]]]:
    history: deque[str] = deque(maxlen=3)
    pending: deque[_PendingExample] = deque()
    for record in records:
        for character, positive in _iter_character_labels(record):
            for boundary in pending:
                if len(boundary.right) < 3:
                    boundary.right.append(character)
            while pending and len(pending[0].right) == 3:
                boundary = pending.popleft()
                context = boundary.left + tuple(boundary.right)
                yield boundary.positive, feature_factory(context)  # type: ignore[arg-type]
            history.append(character)
            padding = (INVALID_CONTEXT,) * (3 - len(history))
            pending.append(
                _PendingExample(
                    left=padding + tuple(history),  # type: ignore[arg-type]
                    positive=positive,
                )
            )
    while pending:
        boundary = pending.popleft()
        right = tuple(boundary.right) + (INVALID_CONTEXT,) * (3 - len(boundary.right))
        yield boundary.positive, feature_factory(boundary.left + right)  # type: ignore[arg-type]


def iter_shared_radid_rows(
    records: Iterable[GoldRecord],
    *,
    label_scale: int,
    feature_factory: FeatureFactory | None = None,
    reset_context_per_record: bool = False,
) -> Iterator[bytes]:
    """Yield shared TSV rows through the production feature contract."""

    if (
        isinstance(label_scale, bool)
        or not isinstance(label_scale, int)
        or label_scale <= 0
    ):
        raise DemoDataError("label_scale must be a positive integer")
    factory = feature_factory or _production_radid_features
    streams: Iterable[Iterable[GoldRecord]]
    if reset_context_per_record:
        streams = ((record,) for record in records)
    else:
        streams = (records,)
    for stream in streams:
        for positive, features in _iter_context_examples_one_stream(stream, factory):
            if not features or len(features) != len(set(features)):
                raise DemoDataError("feature contract emitted empty or duplicate features")
            if any(
                not isinstance(feature, str)
                or not feature
                or ":" not in feature
                or any(delimiter in feature for delimiter in ("\t", "\r", "\n"))
                for feature in features
            ):
                raise DemoDataError("feature contract emitted an invalid TSV feature")
            label = label_scale if positive else -label_scale
            yield "\t".join((str(label), *features)).encode("utf-8") + b"\n"


@dataclass(frozen=True, slots=True)
class TsvIdentity:
    path: str
    feature_contract: str
    label_scale: int
    rows: int
    positive_rows: int
    negative_rows: int
    feature_occurrences: int
    size: int
    sha256: str
    context_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "feature_contract": self.feature_contract,
            "label_scale": self.label_scale,
            "rows": self.rows,
            "positive_rows": self.positive_rows,
            "negative_rows": self.negative_rows,
            "feature_occurrences": self.feature_occurrences,
            "size": self.size,
            "sha256": self.sha256,
            "context_scope": self.context_scope,
        }


def _write_radid_row_stream(
    rows_iterable: Iterable[bytes],
    destination: os.PathLike[str] | str,
    *,
    label_scale: int,
    context_scope: str,
    overwrite: bool,
) -> TsvIdentity:
    target = Path(destination)
    if not target.parent.is_dir():
        raise DemoDataError(f"TSV parent directory does not exist: {target.parent}")
    if target.exists() and not overwrite:
        raise DemoDataError(f"refusing to overwrite shared TSV: {target}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.tmp-", dir=target.parent
    )
    digest = hashlib.sha256()
    rows = positive = feature_occurrences = size = 0
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            for raw in rows_iterable:
                stream.write(raw)
                digest.update(raw)
                rows += 1
                positive += int(raw.startswith(f"{label_scale}	".encode("ascii")))
                feature_occurrences += raw.count(b"	")
                size += len(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if rows == 0:
            raise DemoDataError("shared RadID TSV would be empty")
        if target.exists() and not overwrite:
            raise DemoDataError(f"refusing to overwrite shared TSV: {target}")
        os.replace(temporary_name, target)
        parent_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return TsvIdentity(
        path=str(target),
        feature_contract=RADID_FEATURE_CONTRACT,
        label_scale=label_scale,
        rows=rows,
        positive_rows=positive,
        negative_rows=rows - positive,
        feature_occurrences=feature_occurrences,
        size=size,
        sha256=digest.hexdigest(),
        context_scope=context_scope,
    )


def write_shared_radid_tsv(
    records: Iterable[GoldRecord],
    destination: os.PathLike[str] | str,
    *,
    label_scale: int,
    feature_factory: FeatureFactory | None = None,
    reset_context_per_record: bool = False,
    overwrite: bool = False,
) -> TsvIdentity:
    """Write a generic record stream; demo prefixes use the scoped API below."""

    return _write_radid_row_stream(
        iter_shared_radid_rows(
            records,
            label_scale=label_scale,
            feature_factory=feature_factory,
            reset_context_per_record=reset_context_per_record,
        ),
        destination,
        label_scale=label_scale,
        context_scope="per_record" if reset_context_per_record else "single_stream",
        overwrite=overwrite,
    )


def write_shared_radid_tsv_prefixes(
    prefixes: Mapping[str, PrefixSelection],
    source_order: Sequence[str],
    destination: os.PathLike[str] | str,
    *,
    label_scale: int,
    feature_factory: FeatureFactory | None = None,
    overwrite: bool = False,
) -> TsvIdentity:
    """Concatenate source TSVs while resetting context at every source edge."""

    order = tuple(source_order)
    if not order or len(order) != len(set(order)) or set(order) != set(prefixes):
        raise DemoDataError("TSV source order must exactly match verified prefixes")

    def rows() -> Iterator[bytes]:
        for source_id in order:
            prefix = prefixes[source_id]
            if prefix.source_id != source_id:
                raise DemoDataError("prefix source ID changed before TSV encoding")
            yield from iter_shared_radid_rows(
                prefix.records,
                label_scale=label_scale,
                feature_factory=feature_factory,
                reset_context_per_record=False,
            )

    identity = _write_radid_row_stream(
        rows(),
        destination,
        label_scale=label_scale,
        context_scope="per_source_prefix",
        overwrite=overwrite,
    )
    expected_rows = sum(prefixes[source_id].char_count for source_id in order)
    expected_positive = sum(prefixes[source_id].token_count for source_id in order)
    if identity.rows != expected_rows or identity.positive_rows != expected_positive:
        raise DemoDataError("shared TSV counts changed from verified prefix identities")
    return identity


@dataclass(slots=True)
class Confusion:
    true_positive: int = 0
    true_negative: int = 0
    false_positive: int = 0
    false_negative: int = 0

    @property
    def decisions(self) -> int:
        return self.true_positive + self.true_negative + self.false_positive + self.false_negative

    @property
    def correct(self) -> int:
        return self.true_positive + self.true_negative

    def add(self, other: "Confusion") -> None:
        self.true_positive += other.true_positive
        self.true_negative += other.true_negative
        self.false_positive += other.false_positive
        self.false_negative += other.false_negative

    def to_dict(self) -> dict[str, int | float]:
        precision_denominator = self.true_positive + self.false_positive
        recall_denominator = self.true_positive + self.false_negative
        precision = self.true_positive / precision_denominator if precision_denominator else 0.0
        recall = self.true_positive / recall_denominator if recall_denominator else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "decisions": self.decisions,
            "correct": self.correct,
            "true_positive": self.true_positive,
            "true_negative": self.true_negative,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "accuracy": self.correct / self.decisions if self.decisions else 0.0,
            "boundary_precision": precision,
            "boundary_recall": recall,
            "boundary_f1": f1,
        }


@dataclass(frozen=True, slots=True)
class SentenceOutcome:
    source_id: str
    record_id: str
    cluster_id: str
    decisions: int
    correct_by_model: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    metrics: Mapping[str, Mapping[str, Any]]
    pairwise: Mapping[str, Mapping[str, Any]]
    outcomes: tuple[SentenceOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": dict(self.metrics),
            "pairwise_prediction_agreement": dict(self.pairwise),
            "record_outcomes": len(self.outcomes),
            "cluster_count": len({(value.source_id, value.cluster_id) for value in self.outcomes}),
        }


def _validate_integer_models(
    models: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> None:
    if not models:
        raise DemoDataError("at least one integer model is required")
    for model_name, model in models.items():
        if not model_name or not isinstance(model, Mapping):
            raise DemoDataError("integer model mapping is invalid")
        for group, values in model.items():
            if not isinstance(group, str) or not group or not isinstance(values, Mapping):
                raise DemoDataError("integer model feature group is invalid")
            for content, weight in values.items():
                if (
                    not isinstance(content, str)
                    or isinstance(weight, bool)
                    or not isinstance(weight, int)
                ):
                    raise DemoDataError("integer model weight is invalid")


def _model_active_sum(
    model: Mapping[str, Mapping[str, int]],
    features: Sequence[str],
) -> int:
    active_sum = 0
    for feature in features:
        group, separator, content = feature.partition(":")
        if not separator:
            raise DemoDataError("feature has no group separator")
        active_sum += model.get(group, {}).get(content, 0)
    return active_sum


def _record_internal_examples(
    record: GoldRecord,
    feature_factory: FeatureFactory,
) -> Iterator[tuple[bool, tuple[str, ...]]]:
    characters = tuple(record.text)
    token_ends: set[int] = set()
    offset = 0
    for token in record.tokens[:-1]:
        offset += len(token)
        token_ends.add(offset - 1)
    for index in range(max(len(characters) - 1, 0)):
        context_values: list[str] = []
        for relative in (-2, -1, 0, 1, 2, 3):
            position = index + relative
            context_values.append(
                characters[position] if 0 <= position < len(characters) else INVALID_CONTEXT
            )
        context = tuple(context_values)
        yield index in token_ends, feature_factory(context)  # type: ignore[arg-type]


def _pair_cells() -> dict[str, int]:
    return {
        "a_negative_b_negative": 0,
        "a_negative_b_positive": 0,
        "a_positive_b_negative": 0,
        "a_positive_b_positive": 0,
    }


def _pair_report(cells: Mapping[str, int]) -> dict[str, int | float]:
    decisions = sum(cells.values())
    agreement = cells["a_negative_b_negative"] + cells["a_positive_b_positive"]
    return {
        **cells,
        "decisions": decisions,
        "agreement": agreement,
        "agreement_rate": agreement / decisions if decisions else 0.0,
    }


def _evaluation_cluster_id(record: GoldRecord, as_group: int) -> str:
    if record.source_id == "hk":
        parts = record.record_id.split(":")
        if len(parts) >= 3:
            return f"hk:{parts[1]}"
    if record.source_id == "as":
        marker = ":terminal-group:"
        if marker in record.record_id:
            return f"as:terminal-group:{record.record_id.rsplit(marker, 1)[1]}"
        return f"as:terminal-group:{as_group}"
    return record.record_id


def evaluate_integer_models(
    records: Iterable[GoldRecord],
    models: Mapping[str, Mapping[str, Mapping[str, int]]],
    *,
    feature_factory: FeatureFactory | None = None,
) -> EvaluationResult:
    """Score integer models with the exact AdaBoost baseline decision rule."""

    _validate_integer_models(models)
    factory = feature_factory or _production_radid_features
    names = tuple(models)
    model_totals = {
        name: sum(weight for values in model.values() for weight in values.values())
        for name, model in models.items()
    }
    by_model_source: dict[str, dict[str, Confusion]] = {
        name: defaultdict(Confusion) for name in names
    }
    exact_records: dict[str, dict[str, list[int]]] = {
        name: defaultdict(lambda: [0, 0]) for name in names
    }
    vector_digests = {name: hashlib.sha256() for name in names}
    pairs = tuple(
        (names[left], names[right])
        for left in range(len(names))
        for right in range(left + 1, len(names))
    )
    pair_sources: dict[tuple[str, str], dict[str, dict[str, int]]] = {
        pair: defaultdict(_pair_cells) for pair in pairs
    }

    outcomes: list[SentenceOutcome] = []
    as_group = 1
    for record in records:
        cluster_id = _evaluation_cluster_id(record, as_group)
        if record.source_id == "as" and ends_at_strict_terminal(record.text):
            as_group += 1
        if not record.internal_decisions:
            continue
        sentence_confusions = {name: Confusion() for name in names}
        for gold_positive, features in _record_internal_examples(record, factory):
            predictions: dict[str, bool] = {}
            for name, model in models.items():
                active_sum = _model_active_sum(model, features)
                predicted_positive = 2 * active_sum - model_totals[name] > 0
                predictions[name] = predicted_positive
                vector_digests[name].update(b"1" if predicted_positive else b"0")
                confusion = sentence_confusions[name]
                if gold_positive and predicted_positive:
                    confusion.true_positive += 1
                elif gold_positive:
                    confusion.false_negative += 1
                elif predicted_positive:
                    confusion.false_positive += 1
                else:
                    confusion.true_negative += 1
            for model_a, model_b in pairs:
                key = (
                    ("positive" if predictions[model_a] else "negative"),
                    ("positive" if predictions[model_b] else "negative"),
                )
                pair_sources[(model_a, model_b)][record.source_id][
                    f"a_{key[0]}_b_{key[1]}"
                ] += 1

        correct_by_model: dict[str, int] = {}
        for name, confusion in sentence_confusions.items():
            if confusion.decisions != record.internal_decisions:
                raise DemoDataError("evaluation decision count is inconsistent")
            by_model_source[name][record.source_id].add(confusion)
            correct_by_model[name] = confusion.correct
            exact_records[name][record.source_id][1] += 1
            exact_records[name][record.source_id][0] += int(
                confusion.correct == confusion.decisions
            )
        outcomes.append(
            SentenceOutcome(
                source_id=record.source_id,
                record_id=record.record_id,
                cluster_id=cluster_id,
                decisions=record.internal_decisions,
                correct_by_model=correct_by_model,
            )
        )
    if not outcomes:
        raise DemoDataError("evaluation holdout contains no internal decisions")

    metrics: dict[str, Mapping[str, Any]] = {}
    for name, source_values in by_model_source.items():
        per_source: dict[str, dict[str, int | float]] = {}
        for source_id, confusion in sorted(source_values.items()):
            value = confusion.to_dict()
            exact_correct, exact_total = exact_records[name][source_id]
            value.update(
                {
                    "exact_record_correct": exact_correct,
                    "exact_record_total": exact_total,
                    "exact_record_accuracy": exact_correct / exact_total,
                }
            )
            per_source[source_id] = value
        micro_confusion = Confusion()
        for confusion in source_values.values():
            micro_confusion.add(confusion)
        micro = micro_confusion.to_dict()
        micro_exact_correct = sum(value[0] for value in exact_records[name].values())
        micro_exact_total = sum(value[1] for value in exact_records[name].values())
        micro.update(
            {
                "exact_record_correct": micro_exact_correct,
                "exact_record_total": micro_exact_total,
                "exact_record_accuracy": micro_exact_correct / micro_exact_total,
            }
        )
        metric_names = (
            "accuracy",
            "boundary_precision",
            "boundary_recall",
            "boundary_f1",
            "exact_record_accuracy",
        )
        macro = {
            metric_name: sum(float(value[metric_name]) for value in per_source.values())
            / len(per_source)
            for metric_name in metric_names
        }
        metrics[name] = {
            "total_model_weight": model_totals[name],
            "boundary_vector_encoding": "ascii_0_1_in_holdout_record_order",
            "boundary_vector_sha256": vector_digests[name].hexdigest(),
            "by_source": per_source,
            "micro": micro,
            "macro": macro,
        }

    pairwise: dict[str, Mapping[str, Any]] = {}
    for model_a, model_b in pairs:
        source_reports = {
            source_id: _pair_report(cells)
            for source_id, cells in sorted(pair_sources[(model_a, model_b)].items())
        }
        micro_cells = _pair_cells()
        for cells in pair_sources[(model_a, model_b)].values():
            for key, count in cells.items():
                micro_cells[key] += count
        pairwise[f"{model_a}__vs__{model_b}"] = {
            "model_a": model_a,
            "model_b": model_b,
            "by_source": source_reports,
            "micro": _pair_report(micro_cells),
            "macro_agreement_rate": sum(
                float(value["agreement_rate"]) for value in source_reports.values()
            )
            / len(source_reports),
        }
    return EvaluationResult(
        metrics=metrics,
        pairwise=pairwise,
        outcomes=tuple(outcomes),
    )


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if len(sorted_values) == 0:
        raise DemoDataError("cannot take a percentile of no values")
    position = probability * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def paired_clustered_bootstrap(
    evaluation: EvaluationResult,
    model_a: str,
    model_b: str,
    *,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: str = DEFAULT_BOOTSTRAP_SEED,
    equivalence_margin: float = 0.005,
) -> dict[str, Any]:
    """Bootstrap equal-source macro accuracy A minus B by native cluster."""

    if replicates != DEFAULT_BOOTSTRAP_REPLICATES:
        raise DemoDataError(
            f"approved comparison requires exactly {DEFAULT_BOOTSTRAP_REPLICATES} replicates"
        )
    if not math.isfinite(equivalence_margin) or equivalence_margin <= 0.0:
        raise DemoDataError("equivalence margin must be positive")
    clustered: dict[tuple[str, str], dict[str, Any]] = {}
    for outcome in evaluation.outcomes:
        if model_a not in outcome.correct_by_model or model_b not in outcome.correct_by_model:
            raise DemoDataError("bootstrap model is missing from evaluation outcomes")
        key = (outcome.source_id, outcome.cluster_id)
        value = clustered.setdefault(
            key,
            {
                "decisions": 0,
                "correct": {model_a: 0, model_b: 0},
            },
        )
        value["decisions"] += outcome.decisions
        value["correct"][model_a] += outcome.correct_by_model[model_a]
        value["correct"][model_b] += outcome.correct_by_model[model_b]
    strata: dict[str, list[SentenceOutcome]] = defaultdict(list)
    for (source_id, cluster_id), value in clustered.items():
        strata[source_id].append(
            SentenceOutcome(
                source_id=source_id,
                record_id=cluster_id,
                cluster_id=cluster_id,
                decisions=value["decisions"],
                correct_by_model=value["correct"],
            )
        )
    if not strata:
        raise DemoDataError("bootstrap has no source strata")

    source_points: dict[str, float] = {}
    total_decisions = 0
    for source_id, clusters in strata.items():
        decisions = sum(cluster.decisions for cluster in clusters)
        if not decisions:
            raise DemoDataError(f"bootstrap source has no decisions: {source_id}")
        delta_correct = sum(
            cluster.correct_by_model[model_a] - cluster.correct_by_model[model_b]
            for cluster in clusters
        )
        source_points[source_id] = delta_correct / decisions
        total_decisions += decisions
    point = sum(source_points.values()) / len(source_points)

    seed_digest = hashlib.sha256(seed.encode("utf-8")).digest()
    try:
        import numpy as np
    except ImportError as error:
        raise DemoDataError("NumPy is required for the 10k clustered bootstrap") from error
    generator = np.random.default_rng(int.from_bytes(seed_digest[:16], "big"))
    samples = np.zeros(replicates, dtype=np.float64)
    batch_size = 256
    source_count = len(strata)
    for source_id in sorted(strata):
        clusters = strata[source_id]
        decisions = np.asarray([value.decisions for value in clusters], dtype=np.int64)
        deltas = np.asarray(
            [
                value.correct_by_model[model_a] - value.correct_by_model[model_b]
                for value in clusters
            ],
            dtype=np.int64,
        )
        probabilities = np.full(len(clusters), 1.0 / len(clusters), dtype=np.float64)
        for batch_start in range(0, replicates, batch_size):
            batch_end = min(batch_start + batch_size, replicates)
            multiplicities = generator.multinomial(
                len(clusters),
                probabilities,
                size=batch_end - batch_start,
            )
            sampled_decisions = multiplicities @ decisions
            sampled_deltas = multiplicities @ deltas
            samples[batch_start:batch_end] += (
                sampled_deltas / sampled_decisions / source_count
            )
    samples.sort()
    lower = float(_percentile(samples, 0.025))
    upper = float(_percentile(samples, 0.975))
    half_width_pp = (upper - lower) * 50.0
    equivalent = lower >= -equivalence_margin and upper <= equivalence_margin
    materially_different = upper < -equivalence_margin or lower > equivalence_margin
    conclusion = (
        "equivalent"
        if equivalent
        else "materially_different"
        if materially_different
        else "inconclusive"
    )
    return {
        "method": "paired_native_clustered_source_stratified_percentile",
        "model_a": model_a,
        "model_b": model_b,
        "estimand": "equal_source_macro_internal_boundary_accuracy_delta_a_minus_b",
        "seed": seed,
        "seed_sha256": seed_digest.hex(),
        "replicates": replicates,
        "strata": {source: len(values) for source, values in sorted(strata.items())},
        "source_point_deltas": dict(sorted(source_points.items())),
        "decisions": total_decisions,
        "point_delta": point,
        "point_delta_percentage_points": point * 100.0,
        "confidence_level": 0.95,
        "ci_lower": lower,
        "ci_upper": upper,
        "ci_lower_percentage_points": lower * 100.0,
        "ci_upper_percentage_points": upper * 100.0,
        "ci_half_width_percentage_points": half_width_pp,
        "equivalence_margin": equivalence_margin,
        "equivalence_margin_percentage_points": equivalence_margin * 100.0,
        "target_met": equivalent,
        "equivalent": equivalent,
        "materially_different": materially_different,
        "conclusion": conclusion,
    }


@dataclass(frozen=True, slots=True)
class TrainerSpec:
    name: str
    argv: tuple[str, ...]
    cwd: str
    environment: Mapping[str, str] = field(default_factory=dict)
    artifacts: Mapping[str, str] = field(default_factory=dict)
    log_directory: str | None = None

    def __post_init__(self) -> None:
        safe_name = self.name and all(
            character.isalnum() or character in "-_" for character in self.name
        )
        if not safe_name or not self.argv or any(not item for item in self.argv):
            raise DemoDataError("trainer specification is invalid")
        if self.log_directory is not None and not self.log_directory:
            raise DemoDataError("trainer log directory is invalid")


@dataclass(frozen=True, slots=True)
class TrainerExecution:
    returncode: int
    stdout: bytes
    stderr: bytes
    telemetry: Mapping[str, Any] = field(default_factory=dict)
    stdout_path: str | None = None
    stderr_path: str | None = None


TrainerRunner = Callable[[TrainerSpec], TrainerExecution]


def _phase_log_paths(spec: TrainerSpec) -> tuple[Path, Path] | None:
    if spec.log_directory is None:
        return None
    root = Path(spec.log_directory)
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{spec.name}.stdout.log", root / f"{spec.name}.stderr.log"


def subprocess_trainer_runner(spec: TrainerSpec) -> TrainerExecution:
    """Run one explicit command, streaming durable logs without a watchdog."""

    environment = dict(os.environ)
    environment.update(spec.environment)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    log_paths = _phase_log_paths(spec)
    stdout_stream = None
    stderr_stream = None
    stdout_temporary: str | None = None
    stderr_temporary: str | None = None
    try:
        if log_paths is None:
            stdout_target: Any = subprocess.PIPE
            stderr_target: Any = subprocess.PIPE
        else:
            stdout_stream = tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=log_paths[0].parent,
                prefix=f".{spec.name}.stdout.",
                suffix=".partial",
                delete=False,
            )
            stderr_stream = tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=log_paths[1].parent,
                prefix=f".{spec.name}.stderr.",
                suffix=".partial",
                delete=False,
            )
            stdout_temporary = stdout_stream.name
            stderr_temporary = stderr_stream.name
            stdout_target = stdout_stream
            stderr_target = stderr_stream
        completed = subprocess.run(
            spec.argv,
            cwd=spec.cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stdout_target,
            stderr=stderr_target,
            check=False,
        )
    finally:
        if stdout_stream is not None and stderr_stream is not None:
            for stream in (stdout_stream, stderr_stream):
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
            assert log_paths is not None
            assert stdout_temporary is not None and stderr_temporary is not None
            os.replace(stdout_temporary, log_paths[0])
            os.replace(stderr_temporary, log_paths[1])
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return TrainerExecution(
        returncode=completed.returncode,
        stdout=completed.stdout if log_paths is None else b"",
        stderr=completed.stderr if log_paths is None else b"",
        telemetry={
            "wall_seconds": time.monotonic() - started,
            "child_user_cpu_seconds": after.ru_utime - before.ru_utime,
            "child_system_cpu_seconds": after.ru_stime - before.ru_stime,
            "child_max_rss_kib_observed_after": after.ru_maxrss,
        },
        stdout_path=str(log_paths[0]) if log_paths is not None else None,
        stderr_path=str(log_paths[1]) if log_paths is not None else None,
    )


def _file_identity(path: os.PathLike[str] | str) -> dict[str, Any]:
    target = Path(path)
    digest = hashlib.sha256()
    size = 0
    with target.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    return {
        "kind": "file",
        "path": str(target),
        "size": size,
        "sha256": digest.hexdigest(),
    }


def _artifact_identity(path: os.PathLike[str] | str) -> dict[str, Any]:
    target = Path(path)
    if target.is_file():
        return _file_identity(target)
    if target.is_dir():
        files = 0
        total = 0
        for candidate in target.rglob("*"):
            if candidate.is_file() and not candidate.is_symlink():
                files += 1
                total += candidate.stat().st_size
        return {
            "kind": "directory",
            "path": str(target),
            "files": files,
            "total_file_bytes": total,
        }
    return {"path": str(target), "missing": True}


def _execution_log_identity(
    spec: TrainerSpec,
    execution: TrainerExecution,
    *,
    stream_name: str,
) -> dict[str, Any] | None:
    supplied_path = (
        execution.stdout_path if stream_name == "stdout" else execution.stderr_path
    )
    payload = execution.stdout if stream_name == "stdout" else execution.stderr
    if supplied_path is not None:
        target = Path(supplied_path)
        if not target.is_file():
            raise DemoDataError(f"trainer {stream_name} log is missing: {target}")
        return _file_identity(target)
    paths = _phase_log_paths(spec)
    if paths is None:
        return None
    target = paths[0] if stream_name == "stdout" else paths[1]
    atomic_write_bytes(target, payload, mode=0o600)
    return _file_identity(target)


def run_native_trainers(
    specifications: Sequence[TrainerSpec],
    *,
    runner: TrainerRunner = subprocess_trainer_runner,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run native phases sequentially with durable logs and no watchdog."""

    if not specifications or len({spec.name for spec in specifications}) != len(specifications):
        raise DemoDataError("native trainer names must be nonempty and unique")
    started = clock()
    reports: list[dict[str, Any]] = []
    success = True
    for spec in specifications:
        disk_before = shutil.disk_usage(spec.cwd)
        command_started = clock()
        execution = runner(spec)
        wall_seconds = clock() - command_started
        stdout_log = _execution_log_identity(spec, execution, stream_name="stdout")
        stderr_log = _execution_log_identity(spec, execution, stream_name="stderr")
        stdout_size = stdout_log["size"] if stdout_log is not None else len(execution.stdout)
        stdout_sha256 = (
            stdout_log["sha256"]
            if stdout_log is not None
            else hashlib.sha256(execution.stdout).hexdigest()
        )
        stderr_size = stderr_log["size"] if stderr_log is not None else len(execution.stderr)
        stderr_sha256 = (
            stderr_log["sha256"]
            if stderr_log is not None
            else hashlib.sha256(execution.stderr).hexdigest()
        )
        artifacts = {
            artifact_name: _artifact_identity(path)
            for artifact_name, path in spec.artifacts.items()
        }
        disk_after = shutil.disk_usage(spec.cwd)
        reports.append(
            {
                "name": spec.name,
                "argv": list(spec.argv),
                "cwd": spec.cwd,
                "wall_seconds": wall_seconds,
                "returncode": execution.returncode,
                "stdout_size": stdout_size,
                "stdout_sha256": stdout_sha256,
                "stderr_size": stderr_size,
                "stderr_sha256": stderr_sha256,
                "logs": {"stdout": stdout_log, "stderr": stderr_log},
                "telemetry": dict(execution.telemetry),
                "disk": {
                    "total_bytes": disk_after.total,
                    "free_bytes_before": disk_before.free,
                    "free_bytes_after": disk_after.free,
                    "free_bytes_delta": disk_after.free - disk_before.free,
                },
                "artifacts": artifacts,
            }
        )
        if execution.returncode != 0:
            success = False
            break
    return {
        "wall_seconds": clock() - started,
        "success": success and len(reports) == len(specifications),
        "trainers": reports,
    }


GitRunner = Callable[[tuple[str, ...]], tuple[int, bytes, bytes]]


def _default_git_runner(argv: tuple[str, ...]) -> tuple[int, bytes, bytes]:
    completed = subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def _git_output(
    runner: GitRunner,
    argv: tuple[str, ...],
    *,
    allow_failure: bool = False,
) -> bytes:
    returncode, stdout, stderr = runner(argv)
    if returncode and not allow_failure:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise DemoDataError(f"read-only Git command failed: {detail}")
    return stdout if returncode == 0 else b""


def capture_repository_states(
    repositories: Mapping[str, os.PathLike[str] | str],
    *,
    runner: GitRunner = _default_git_runner,
) -> dict[str, Any]:
    """Capture commit, branch, dirty paths, and staged/unstaged diff hashes."""

    result: dict[str, Any] = {}
    for name, raw_path in repositories.items():
        path = str(Path(raw_path).resolve())
        prefix = ("git", "-C", path)
        head = _git_output(runner, prefix + ("rev-parse", "--verify", "HEAD"))
        branch = _git_output(
            runner,
            prefix + ("symbolic-ref", "--short", "-q", "HEAD"),
            allow_failure=True,
        )
        status = _git_output(
            runner,
            prefix + ("status", "--porcelain=v1", "-z", "--untracked-files=all"),
        )
        unstaged = _git_output(
            runner, prefix + ("diff", "--no-ext-diff", "--binary")
        )
        staged = _git_output(
            runner, prefix + ("diff", "--cached", "--no-ext-diff", "--binary")
        )
        entries = [
            entry.decode("utf-8", errors="replace")
            for entry in status.split(b"\0")
            if entry
        ]
        result[name] = {
            "path": path,
            "head": head.decode("ascii", errors="strict").strip(),
            "branch": branch.decode("utf-8", errors="replace").strip() or None,
            "dirty": bool(status),
            "status_entries": entries,
            "status_sha256": hashlib.sha256(status).hexdigest(),
            "unstaged_diff_size": len(unstaged),
            "unstaged_diff_sha256": hashlib.sha256(unstaged).hexdigest(),
            "staged_diff_size": len(staged),
            "staged_diff_sha256": hashlib.sha256(staged).hexdigest(),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "repository_state_snapshot",
        "repositories": result,
    }


def _feature_set_overlap(
    left: set[str],
    right: set[str],
    *,
    left_name: str,
    right_name: str,
) -> dict[str, Any]:
    union = left | right
    group_names = sorted(
        {feature.partition(":")[0] for feature in union}
    )
    by_group: dict[str, Any] = {}
    for group in group_names:
        left_values = {
            feature for feature in left if feature.partition(":")[0] == group
        }
        right_values = {
            feature for feature in right if feature.partition(":")[0] == group
        }
        group_union = left_values | right_values
        by_group[group] = {
            left_name: len(left_values),
            right_name: len(right_values),
            "intersection": len(left_values & right_values),
            f"only_{left_name}": len(left_values - right_values),
            f"only_{right_name}": len(right_values - left_values),
            "jaccard": len(left_values & right_values) / len(group_union)
            if group_union
            else 1.0,
        }
    return {
        left_name: len(left),
        right_name: len(right),
        "intersection": len(left & right),
        f"only_{left_name}": len(left - right),
        f"only_{right_name}": len(right - left),
        "union": len(union),
        "jaccard": len(left & right) / len(union) if union else 1.0,
        "by_group": by_group,
    }


def feature_catalogue_overlap(
    model_a: Mapping[str, Mapping[str, int]],
    model_b: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    """Report exported nonzero-model feature overlap, not training catalogues."""

    def features(model: Mapping[str, Mapping[str, int]]) -> set[str]:
        return {
            f"{group}:{content}"
            for group, values in model.items()
            for content in values
        }

    return _feature_set_overlap(
        features(model_a), features(model_b), left_name="model_a", right_name="model_b"
    )


def _ordered_catalogue_summary(features: Sequence[str]) -> dict[str, Any]:
    if len(features) != len(set(features)):
        raise DemoDataError("retained feature catalogue contains duplicates")
    ordered = canonical_json_bytes(list(features))
    sorted_set = canonical_json_bytes(sorted(features))
    return {
        "count": len(features),
        "ordered_features_sha256": hashlib.sha256(ordered).hexdigest(),
        "feature_set_sha256": hashlib.sha256(sorted_set).hexdigest(),
    }


def current_retained_catalogue(
    catalogue_path: os.PathLike[str] | str,
) -> tuple[str, ...]:
    entries = tuple(iter_catalogue(catalogue_path))
    if tuple(entry.feature_id for entry in entries) != tuple(range(len(entries))):
        raise DemoDataError("current retained catalogue IDs are not contiguous")
    return tuple(entry.feature for entry in entries)


def budoux_retained_catalogue(
    shared_tsv_path: os.PathLike[str] | str,
    *,
    feature_threshold: int,
) -> tuple[str, ...]:
    if isinstance(feature_threshold, bool) or feature_threshold < 0:
        raise DemoDataError("BudouX feature threshold must be nonnegative")
    counts: Counter[str] = Counter()
    with Path(shared_tsv_path).open("r", encoding="utf-8") as stream:
        for row in stream:
            columns = row.strip().split("\t")
            if len(columns) >= 2:
                counts.update(columns[1:])
    return tuple(
        feature for feature, count in counts.most_common() if count > feature_threshold
    )


def retained_feature_catalogue_comparison(
    current_catalogue_path: os.PathLike[str] | str,
    shared_tsv_path: os.PathLike[str] | str,
    *,
    feature_threshold: int,
) -> dict[str, Any]:
    """Compare the two native retained training catalogues and their order."""

    current = current_retained_catalogue(current_catalogue_path)
    budoux = budoux_retained_catalogue(
        shared_tsv_path, feature_threshold=feature_threshold
    )
    current_summary = _ordered_catalogue_summary(current)
    current_summary["artifact"] = _file_identity(current_catalogue_path)
    budoux_summary = _ordered_catalogue_summary(budoux)
    budoux_summary["derived_from_shared_tsv"] = _file_identity(shared_tsv_path)
    return {
        "kind": "native_retained_training_catalogues",
        "retention_rule": "occurrence_count_strictly_greater_than_threshold",
        "feature_threshold": feature_threshold,
        "current": current_summary,
        "budoux": budoux_summary,
        "ordered_equal": current == budoux,
        "set_overlap": _feature_set_overlap(
            set(current), set(budoux), left_name="current", right_name="budoux"
        ),
    }


def build_demo_report(
    *,
    manifest: Mapping[str, Any],
    prefixes: Mapping[str, PrefixSelection],
    holdouts: Mapping[str, HoldoutSelection],
    shared_tsv: TsvIdentity | None = None,
    evaluations: Mapping[str, EvaluationResult] | None = None,
    bootstraps: Mapping[str, Mapping[str, Any]] | None = None,
    training: Mapping[str, Any] | None = None,
    repositories: Mapping[str, Any] | None = None,
    retained_catalogues: Mapping[str, Any] | None = None,
    cross_runtime_conformance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "cjk_radid_native_workflow_comparison",
        "manifest_sha256": hashlib.sha256(canonical_json_bytes(manifest)).hexdigest(),
        "feature_contract": manifest.get("feature_contract"),
        "prefixes": {
            source_id: prefixes[source_id].to_dict()
            for source_id in manifest["source_order"]
        },
        "holdouts": {name: value.to_dict() for name, value in holdouts.items()},
        "shared_tsv": shared_tsv.to_dict() if shared_tsv is not None else None,
        "evaluations": {
            name: value.to_dict() for name, value in (evaluations or {}).items()
        },
        "paired_bootstraps": dict(bootstraps or {}),
        "native_training": dict(training or {}),
        "repository_state": dict(repositories or {}),
        "retained_feature_catalogues": dict(retained_catalogues or {}),
        "cross_runtime_conformance": dict(cross_runtime_conformance or {}),
    }


def render_demo_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# CJK RadID native-workflow comparison",
        "",
        f"Manifest: `{report.get('manifest_sha256', 'unknown')}`",
        "",
        "## Training prefixes",
        "",
        "| Source | Tokens | Characters | SHA-256 |",
        "| --- | ---: | ---: | --- |",
    ]
    for source_id, value in report.get("prefixes", {}).items():
        lines.append(
            f"| {source_id} | {value['selected_tokens']} | "
            f"{value['selected_chars']} | `{value['canonical_sha256']}` |"
        )
    lines.extend(("", "## Shared holdouts", ""))
    for view, value in report.get("holdouts", {}).items():
        total = value["total"]
        lines.append(
            f"- {view}: {total['sentences']} sentences, "
            f"{total['internal_decisions']} internal decisions, "
            f"manifest `{value['manifest_sha256']}`"
        )
    training = report.get("native_training") or {}
    if training:
        lines.extend(
            (
                "",
                "## Native training",
                "",
                f"- Success: {training.get('success')}",
                f"- Wall time: {training.get('wall_seconds')} seconds",
            )
        )
    for view, bootstrap in report.get("paired_bootstraps", {}).items():
        lines.extend(
            (
                "",
                f"## Paired result — {view}",
                "",
                f"- Accuracy delta: {bootstrap['point_delta_percentage_points']:.4f} pp",
                f"- 95% clustered CI: [{bootstrap['ci_lower_percentage_points']:.4f}, "
                f"{bootstrap['ci_upper_percentage_points']:.4f}] pp",
                f"- ±0.5 pp target met: {bootstrap['target_met']}",
            )
        )
    return "\n".join(lines) + "\n"


def write_demo_report_bundle(
    run_directory: os.PathLike[str] | str,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically publish canonical JSON and a human-readable Markdown view."""

    root = Path(run_directory)
    if not root.is_dir():
        raise DemoDataError(f"demo run directory does not exist: {root}")
    json_path = root / "report.json"
    markdown_path = root / "report.md"
    json_payload = canonical_json_bytes(report)
    markdown_payload = render_demo_markdown(report).encode("utf-8")
    atomic_write_bytes(json_path, json_payload, mode=0o600)
    atomic_write_bytes(markdown_path, markdown_payload, mode=0o600)
    return {
        "json": {
            "path": str(json_path),
            "size": len(json_payload),
            "sha256": hashlib.sha256(json_payload).hexdigest(),
        },
        "markdown": {
            "path": str(markdown_path),
            "size": len(markdown_payload),
            "sha256": hashlib.sha256(markdown_payload).hexdigest(),
        },
    }
