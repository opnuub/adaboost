"""Reproducible five-corpus CJK/RadID comparison helpers.

The module deliberately keeps acquisition, corpus preparation, feature
generation, native trainer invocation, and evaluation as separate operations.
Nothing runs at import time and network access is possible only through an
explicitly supplied fetcher.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import tempfile
import time
from typing import Any, BinaryIO
import unicodedata
import xml.etree.ElementTree as ElementTree
import zipfile

from .encoding import INVALID_CONTEXT, SEPARATOR
from .fsutil import atomic_write_bytes, canonical_json_bytes


SCHEMA_VERSION = 1
RADID_FEATURE_CONTRACT = "cjk_radid_u16_v1"
DEFAULT_HOLDOUT_SALT = b"shared-holdout-v1"
DEFAULT_BOOTSTRAP_SEED = "cjk-radid-paired-bootstrap-v1"
DEFAULT_BOOTSTRAP_REPLICATES = 10_000

_TERMINAL_CHARACTERS = frozenset(".!?。！？｡．…⋯")
_EXPLICIT_CLOSERS = frozenset(("'", '"', "»"))
_HK_IGNORED_WORDS = frozenset(("A:", "B:", "A", "B", "\uece1"))
_ASCII_LETTER = re.compile(r"[A-Za-z]")


class DemoDataError(ValueError):
    """A manifest, corpus, model, or generated artifact is invalid."""


APPROVED_DEMO_MANIFEST: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "name": "cjk-radid-native-five-source-2pct-v1",
    "feature_contract": RADID_FEATURE_CONTRACT,
    "source_order": ["hk", "pku", "msr", "cityu", "as"],
    "selection": {
        "numerator": 2,
        "denominator": 100,
        "rule": "ceil-token-target-then-first-strict-terminal-native-record",
    },
    "holdout": {
        "kind": "official_gold_and_57_hkcancor_conversations",
        "decontamination": "exact scorer-normalized record text in any selected raw prefix",
        "bootstrap_replicates": DEFAULT_BOOTSTRAP_REPLICATES,
        "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
        "primary_estimand": "equal_source_macro_internal_boundary_accuracy_delta",
        "equivalence_margin": 0.005,
        "strict_internal_decisions": 780_376,
    },
    "icwb2": {
        "url": "http://sighan.cs.uchicago.edu/bakeoff2005/data/icwb2-data.zip",
        "size": 52_640_127,
        "sha256": "296c54adf4abc3702eca0cbce70b55fe22a344ea02d33175a4d1183e074072b4",
    },
    "sources": {
        "hk": {
            "kind": "hkcancor_xml",
            "total_tokens": 158_147,
            "first_file": "FC-R017_v",
            "directory_manifest_sha256": "013ba3c924835ac30d60dc8cc1f3715adb1081dd769b3ac05774faf3cee151bf",
            "gold": {
                "kind": "hkcancor_conversations",
                "exclude_file": "FC-R017_v",
                "conversation_files": 57,
                "canonical_internal_decisions": 181_531,
                "strict_internal_decisions": 180_467,
            },
            "prefix": {
                "target_tokens": 3_163,
                "source_record_cutoff": 170,
                "raw_record_cutoff": 170,
                "selected_tokens": 3_213,
                "selected_chars": 4_257,
                "canonical_size": 22_458,
                "canonical_sha256": "9c37bd0106c6fa4524fbfd1d393a4bba78f54b48129091415b47c082d331a82e",
                "terminal": "。",
            },
        },
        "pku": {
            "kind": "icwb2_lines",
            "delimiter": "  ",
            "member": "icwb2-data/training/pku_training.utf8",
            "raw_size": 7_728_238,
            "raw_sha256": "a45a590f22a226a24d77760e9579fb8339aa2d9500678d43d97b812b60417135",
            "raw_lines": 19_056,
            "total_tokens": 1_109_947,
            "gold": {
                "member": "icwb2-data/gold/pku_test_gold.utf8",
                "raw_size": 718_331,
                "raw_sha256": "913f78b20b17ea1e154f6246644d7d624b2710641f109a15daee9d63c9fb88d4",
                "raw_lines": 1_945,
                "canonical_internal_decisions": 170_789,
                "strict_internal_decisions": 170_763,
            },
            "prefix": {
                "target_tokens": 22_199,
                "source_record_cutoff": 481,
                "raw_record_cutoff": 481,
                "selected_tokens": 22_219,
                "selected_chars": 37_014,
                "canonical_size": 177_689,
                "canonical_sha256": "5c55fb81a2fa3a2af5b0456ab0cf188b710741132df5d74c49f75039e52cffe9",
                "terminal": "。",
            },
        },
        "msr": {
            "kind": "icwb2_lines",
            "delimiter": "  ",
            "member": "icwb2-data/training/msr_training.utf8",
            "raw_size": 16_891_510,
            "raw_sha256": "872a24b0aa827fe5334370c5d9bf090902a948cc103c4775a3f61285c052e6ee",
            "raw_lines": 86_924,
            "total_tokens": 2_368_391,
            "parsed_native_tokens": 2_368_387,
            "gold": {
                "member": "icwb2-data/gold/msr_test_gold.utf8",
                "raw_size": 766_786,
                "raw_sha256": "cd1a8473841f1b2fcddd14d12599ad8872e6167feb64807af5bac2f6a32cb75d",
                "raw_lines": 3_985,
                "canonical_internal_decisions": 180_370,
                "strict_internal_decisions": 180_321,
            },
            "prefix": {
                "target_tokens": 47_368,
                "source_record_cutoff": 1_941,
                "raw_record_cutoff": 1_941,
                "selected_tokens": 47_379,
                "selected_chars": 72_257,
                "canonical_size": 358_904,
                "canonical_sha256": "5f109d34b1d49865926aa743721bdc43d2b9bdad101fd7a0f688af995825e9a9",
                "terminal": "。",
            },
        },
        "cityu": {
            "kind": "icwb2_lines",
            "delimiter": " ",
            "member": "icwb2-data/training/cityu_training.utf8",
            "raw_size": 8_549_669,
            "raw_sha256": "345ff13dc717c8e9876d2518087e46104110ac4cbd94d76b7295f8c2823ba47e",
            "raw_lines": 53_019,
            "total_tokens": 1_455_630,
            "parsed_native_tokens": 1_455_629,
            "gold": {
                "member": "icwb2-data/gold/cityu_test_gold.utf8",
                "raw_size": 240_767,
                "raw_sha256": "2785b66a6f7c0e72f34e35859da383a81d721deb1c673a85786f0152e014935a",
                "raw_lines": 1_493,
                "canonical_internal_decisions": 66_197,
                "strict_internal_decisions": 66_197,
            },
            "prefix": {
                "target_tokens": 29_113,
                "source_record_cutoff": 1_125,
                "raw_record_cutoff": 1_125,
                "selected_tokens": 29_142,
                "selected_chars": 47_843,
                "canonical_size": 226_546,
                "canonical_sha256": "558d2d1f9832475d0e7d403ee370010818b234ec6a3a0628ce29155b44f7a7b2",
                "terminal": "。",
            },
        },
        "as": {
            "kind": "icwb2_terminal_groups",
            "delimiter": "　",
            "member": "icwb2-data/training/as_training.utf8",
            "raw_size": 40_743_877,
            "raw_sha256": "7169e008e88a434a1c21212d5e379a85a5d3a136679eabe3ae0dd677edfb26f0",
            "raw_lines": 708_953,
            "total_tokens": 5_449_581,
            "gold": {
                "member": "icwb2-data/gold/as_testing_gold.utf8",
                "raw_size": 942_571,
                "raw_sha256": "75acac0f0d457187d4b5dbc66227fb887ad172bca617125054db10f56c72bc20",
                "raw_lines": 14_432,
                "canonical_internal_decisions": 183_252,
                "strict_internal_decisions": 182_628,
            },
            "prefix": {
                "target_tokens": 108_992,
                "source_record_cutoff": 3_925,
                "raw_record_cutoff": 12_304,
                "selected_tokens": 109_012,
                "selected_chars": 171_320,
                "canonical_size": 840_996,
                "canonical_sha256": "cb331819ae062ee696c7290e58fc10a581432d63f9cf1be36a483b95f1ad8dfb",
                "terminal": "。",
            },
        },
    },
    "combined_prefix": {
        "selected_tokens": 210_965,
        "selected_chars": 332_691,
        "encoded_rows": 332_691,
        "positive_rows": 210_965,
        "negative_rows": 121_726,
    },
}


def approved_demo_manifest() -> dict[str, Any]:
    """Return a caller-owned copy of the locked experiment manifest."""

    return copy.deepcopy(APPROVED_DEMO_MANIFEST)


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()


def _require_sha256(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DemoDataError(f"{field_name} must be a lowercase SHA-256 digest")
    return value


def validate_demo_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate structural and arithmetic invariants used by the demo."""

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise DemoDataError("unsupported demo manifest schema")
    order = manifest.get("source_order")
    sources = manifest.get("sources")
    if not isinstance(order, list) or not order or len(order) != len(set(order)):
        raise DemoDataError("source_order must contain unique source IDs")
    if not isinstance(sources, Mapping) or set(order) != set(sources):
        raise DemoDataError("sources must exactly match source_order")
    selection = manifest.get("selection")
    if not isinstance(selection, Mapping):
        raise DemoDataError("selection is missing")
    numerator = selection.get("numerator")
    denominator = selection.get("denominator")
    if (
        isinstance(numerator, bool)
        or not isinstance(numerator, int)
        or isinstance(denominator, bool)
        or not isinstance(denominator, int)
        or not 0 < numerator <= denominator
    ):
        raise DemoDataError("selection fraction is invalid")
    for source_id in order:
        source = sources[source_id]
        if not isinstance(source, Mapping):
            raise DemoDataError(f"source {source_id} is invalid")
        total = source.get("total_tokens")
        prefix = source.get("prefix")
        if not isinstance(total, int) or total <= 0 or not isinstance(prefix, Mapping):
            raise DemoDataError(f"source {source_id} counts are invalid")
        target = (total * numerator + denominator - 1) // denominator
        if prefix.get("target_tokens") != target:
            raise DemoDataError(f"source {source_id} has the wrong token target")
        for field_name in (
            "source_record_cutoff",
            "raw_record_cutoff",
            "selected_tokens",
            "selected_chars",
            "canonical_size",
        ):
            if not isinstance(prefix.get(field_name), int) or prefix[field_name] <= 0:
                raise DemoDataError(f"source {source_id} {field_name} is invalid")
        if prefix["selected_tokens"] < target:
            raise DemoDataError(f"source {source_id} prefix misses its target")
        _require_sha256(prefix.get("canonical_sha256"), "canonical_sha256")
        if source.get("kind", "").startswith("icwb2"):
            _require_sha256(source.get("raw_sha256"), "raw_sha256")
    icwb2 = manifest.get("icwb2")
    if not isinstance(icwb2, Mapping):
        raise DemoDataError("icwb2 identity is missing")
    _require_sha256(icwb2.get("sha256"), "icwb2.sha256")


@dataclass(frozen=True, slots=True)
class GoldRecord:
    """One source-native gold record or terminal-complete record group."""

    source_id: str
    record_id: str
    tokens: tuple[str, ...]
    raw_start: int
    raw_end: int

    def __post_init__(self) -> None:
        if not self.source_id or not self.record_id:
            raise DemoDataError("gold record identifiers cannot be empty")
        if self.raw_start <= 0 or self.raw_end < self.raw_start:
            raise DemoDataError("gold record raw bounds are invalid")
        if not self.tokens:
            raise DemoDataError("gold record cannot be empty")
        for token in self.tokens:
            if not isinstance(token, str) or not token:
                raise DemoDataError("gold tokens must be nonempty text")
            if any(character in token for character in (SEPARATOR, "\t", "\r", "\n")):
                raise DemoDataError("gold token contains a reserved delimiter")

    @property
    def text(self) -> str:
        return "".join(self.tokens)

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    @property
    def char_count(self) -> int:
        return sum(len(token) for token in self.tokens)

    @property
    def internal_decisions(self) -> int:
        return max(self.char_count - 1, 0)

    @property
    def internal_positive(self) -> int:
        return max(self.token_count - 1, 0)

    @property
    def internal_negative(self) -> int:
        return self.internal_decisions - self.internal_positive

    def canonical_bytes(self) -> bytes:
        return (SEPARATOR + SEPARATOR.join(self.tokens) + SEPARATOR).encode("utf-8")

    def canonical_sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class PrefixSelection:
    source_id: str
    records: tuple[GoldRecord, ...]
    full_token_count: int
    target_tokens: int
    token_count: int
    char_count: int
    raw_record_cutoff: int
    canonical_size: int
    canonical_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "full_token_count": self.full_token_count,
            "target_tokens": self.target_tokens,
            "source_record_cutoff": len(self.records),
            "raw_record_cutoff": self.raw_record_cutoff,
            "selected_tokens": self.token_count,
            "selected_chars": self.char_count,
            "encoded_rows": self.char_count,
            "positive_rows": self.token_count,
            "negative_rows": self.char_count - self.token_count,
            "canonical_size": self.canonical_size,
            "canonical_sha256": self.canonical_sha256,
            "terminal": _terminal_character(self.records[-1].text),
        }


def _terminal_character(text: str) -> str | None:
    value = text.rstrip()
    while value:
        character = value[-1]
        if character in _EXPLICIT_CLOSERS or unicodedata.category(character) in {
            "Pe",
            "Pf",
        }:
            value = value[:-1].rstrip()
            continue
        return character if character in _TERMINAL_CHARACTERS else None
    return None


def ends_at_strict_terminal(text: str) -> bool:
    """Apply the locked terminal-punctuation/closing-mark rule."""

    return _terminal_character(text) is not None


def canonical_token_stream(records: Iterable[GoldRecord]) -> bytes:
    tokens: list[str] = []
    for record in records:
        tokens.extend(record.tokens)
    if not tokens:
        raise DemoDataError("cannot canonicalize an empty record collection")
    return (SEPARATOR + SEPARATOR.join(tokens) + SEPARATOR).encode("utf-8")


def _decode_utf8(raw: bytes, description: str) -> str:
    try:
        return raw.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as error:
        raise DemoDataError(f"{description} is not strict UTF-8") from error


def iter_delimited_records(
    raw: bytes,
    *,
    source_id: str,
    delimiter: str,
) -> Iterator[GoldRecord]:
    """Yield nonempty official lines split by the corpus-native delimiter."""

    if not delimiter:
        raise DemoDataError("source delimiter cannot be empty")
    text = _decode_utf8(raw, source_id)
    for line_number, line in enumerate(text.splitlines(), start=1):
        tokens = tuple(token for token in line.split(delimiter) if token.strip())
        if not tokens:
            continue
        yield GoldRecord(
            source_id=source_id,
            record_id=f"{source_id}:line:{line_number}",
            tokens=tokens,
            raw_start=line_number,
            raw_end=line_number,
        )


def group_until_strict_terminal(
    records: Iterable[GoldRecord],
) -> Iterator[GoldRecord]:
    """Join consecutive native records until the locked terminal rule matches."""

    pending: list[GoldRecord] = []
    for record in records:
        if pending and record.source_id != pending[0].source_id:
            raise DemoDataError("cannot group records from different sources")
        pending.append(record)
        if not ends_at_strict_terminal(record.text):
            continue
        yield _merge_records(pending)
        pending.clear()
    if pending:
        # A final incomplete group is retained as an official-gold record, but
        # prefix extraction can never stop at it.
        yield _merge_records(pending)


def _merge_records(records: Sequence[GoldRecord]) -> GoldRecord:
    first = records[0]
    last = records[-1]
    tokens = tuple(token for record in records for token in record.tokens)
    return GoldRecord(
        source_id=first.source_id,
        record_id=f"{first.source_id}:group:{first.raw_start}-{last.raw_end}",
        tokens=tokens,
        raw_start=first.raw_start,
        raw_end=last.raw_end,
    )


def iter_scorer_normalized_records(
    raw: bytes,
    *,
    source_id: str,
) -> Iterator[GoldRecord]:
    """Decode UTF-8-sig and apply the locked evaluator line/token view."""

    text = _decode_utf8(raw, source_id)
    for line_number, line in enumerate(text.splitlines(), start=1):
        tokens = tuple(line.split())
        if not tokens:
            continue
        yield GoldRecord(
            source_id=source_id,
            record_id=f"{source_id}:gold-line:{line_number}",
            tokens=tokens,
            raw_start=line_number,
            raw_end=line_number,
        )


def iter_icwb2_source_records(
    raw: bytes,
    *,
    source_id: str,
    source_spec: Mapping[str, Any],
) -> Iterator[GoldRecord]:
    base = iter_delimited_records(
        raw,
        source_id=source_id,
        delimiter=str(source_spec["delimiter"]),
    )
    if source_spec.get("kind") == "icwb2_terminal_groups":
        yield from group_until_strict_terminal(base)
    else:
        yield from base


def _hkcancor_words(sent: ElementTree.Element) -> tuple[str, ...]:
    tag_text = sent.findtext("sent_tag") or ""
    words: list[str] = []
    for raw_line in tag_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        word = line.split("/", 1)[0]
        if word in _HK_IGNORED_WORDS or _ASCII_LETTER.search(word):
            continue
        words.append(word)
    return tuple(words)


def _ordered_hkcancor_paths(directory: Path, first_file: str) -> tuple[Path, ...]:
    paths = sorted((entry for entry in directory.iterdir() if entry.is_file()), key=lambda p: p.name)
    by_name = {path.name: path for path in paths}
    if len(by_name) != len(paths):
        raise DemoDataError("HKCanCor contains duplicate filenames")
    if first_file not in by_name:
        raise DemoDataError(f"HKCanCor first file is missing: {first_file}")
    return (by_name[first_file], *(path for path in paths if path.name != first_file))


def hkcancor_directory_manifest_sha256(directory: os.PathLike[str] | str) -> str:
    """Hash sorted ``filename NUL bytes NUL`` entries without modifying them."""

    root = Path(directory)
    digest = hashlib.sha256()
    for path in sorted((entry for entry in root.iterdir() if entry.is_file()), key=lambda p: p.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def iter_hkcancor_records(
    directory: os.PathLike[str] | str,
    *,
    source_id: str = "hk",
    first_file: str = "FC-R017_v",
) -> Iterator[GoldRecord]:
    """Yield HKCanCor ``<sent>`` records with the historical word filters."""

    root_path = Path(directory)
    global_record = 0
    for path in _ordered_hkcancor_paths(root_path, first_file):
        text = _decode_utf8(path.read_bytes(), f"HKCanCor {path.name}")
        try:
            root = ElementTree.fromstring(f"<root>\n{text}\n</root>")
        except ElementTree.ParseError as error:
            raise DemoDataError(f"invalid HKCanCor XML fragment: {path.name}") from error
        for sent_index, sent in enumerate(root.findall("sent"), start=1):
            tokens = _hkcancor_words(sent)
            if not tokens:
                continue
            global_record += 1
            yield GoldRecord(
                source_id=source_id,
                record_id=f"{source_id}:{path.name}:sent:{sent_index}",
                tokens=tokens,
                raw_start=global_record,
                raw_end=global_record,
            )


def extract_verified_prefix(
    records: Iterable[GoldRecord],
    *,
    source_id: str,
    source_spec: Mapping[str, Any],
) -> PrefixSelection:
    """Select the exact 2%-by-token native prefix and verify every identity."""

    expected = source_spec.get("prefix")
    if not isinstance(expected, Mapping):
        raise DemoDataError(f"source {source_id} has no prefix contract")
    target = expected.get("target_tokens")
    expected_full = source_spec.get("total_tokens")
    if not isinstance(target, int) or not isinstance(expected_full, int):
        raise DemoDataError(f"source {source_id} prefix counts are invalid")
    selected: list[GoldRecord] = []
    selected_tokens = 0
    full_tokens = 0
    finished = False
    for record in records:
        if record.source_id != source_id:
            raise DemoDataError(f"unexpected source ID in {source_id} records")
        full_tokens += record.token_count
        if finished:
            continue
        selected.append(record)
        selected_tokens += record.token_count
        if selected_tokens >= target and ends_at_strict_terminal(record.text):
            finished = True
    expected_parsed = source_spec.get("parsed_native_tokens", expected_full)
    if full_tokens != expected_parsed:
        raise DemoDataError(
            f"source {source_id} parsed native token count changed: "
            f"expected {expected_parsed}, observed {full_tokens}"
        )
    if not finished or not selected:
        raise DemoDataError(f"source {source_id} has no terminal-complete prefix")
    canonical = canonical_token_stream(selected)
    selection = PrefixSelection(
        source_id=source_id,
        records=tuple(selected),
        full_token_count=expected_full,
        target_tokens=target,
        token_count=selected_tokens,
        char_count=sum(record.char_count for record in selected),
        raw_record_cutoff=selected[-1].raw_end,
        canonical_size=len(canonical),
        canonical_sha256=hashlib.sha256(canonical).hexdigest(),
    )
    observed = selection.to_dict()
    for field_name in (
        "target_tokens",
        "source_record_cutoff",
        "raw_record_cutoff",
        "selected_tokens",
        "selected_chars",
        "canonical_size",
        "canonical_sha256",
        "terminal",
    ):
        if observed[field_name] != expected[field_name]:
            raise DemoDataError(
                f"source {source_id} {field_name} changed: "
                f"expected {expected[field_name]!r}, observed {observed[field_name]!r}"
            )
    return selection


def combined_prefix_identity(
    selections: Mapping[str, PrefixSelection],
    source_order: Sequence[str],
) -> dict[str, int]:
    values = [selections[source_id] for source_id in source_order]
    token_count = sum(value.token_count for value in values)
    char_count = sum(value.char_count for value in values)
    return {
        "selected_tokens": token_count,
        "selected_chars": char_count,
        "encoded_rows": char_count,
        "positive_rows": token_count,
        "negative_rows": char_count - token_count,
    }


def _read_fetch_result(value: object, expected_size: int) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
    elif hasattr(value, "read"):
        stream = value
        pieces: list[bytes] = []
        remaining = expected_size + 1
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))  # type: ignore[attr-defined]
            if not block:
                break
            if not isinstance(block, bytes):
                raise DemoDataError("archive fetcher stream must yield bytes")
            pieces.append(block)
            remaining -= len(block)
        raw = b"".join(pieces)
    else:
        raise DemoDataError("archive fetcher must return bytes or a binary stream")
    if len(raw) > expected_size:
        raise DemoDataError("ICWB2 archive exceeds its locked size")
    return raw


def verify_icwb2_archive(
    raw: bytes,
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> bytes:
    identity = manifest["icwb2"]
    expected_size = int(identity["size"])
    if len(raw) != expected_size:
        raise DemoDataError(
            f"ICWB2 archive size changed: expected {expected_size}, observed {len(raw)}"
        )
    observed_hash = hashlib.sha256(raw).hexdigest()
    if observed_hash != identity["sha256"]:
        raise DemoDataError("ICWB2 archive SHA-256 does not match the manifest")
    if not zipfile.is_zipfile(io.BytesIO(raw)):
        raise DemoDataError("verified ICWB2 payload is not a ZIP archive")
    return raw


def acquire_icwb2_archive(
    fetcher: Callable[[str], object],
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> bytes:
    """Acquire only through ``fetcher`` and return a hash-verified archive."""

    validate_demo_manifest(manifest)
    identity = manifest["icwb2"]
    raw = _read_fetch_result(fetcher(str(identity["url"])), int(identity["size"]))
    return verify_icwb2_archive(raw, manifest)


def publish_verified_icwb2_archive(
    fetcher: Callable[[str], object],
    destination: os.PathLike[str] | str,
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> dict[str, Any]:
    raw = acquire_icwb2_archive(fetcher, manifest)
    atomic_write_bytes(destination, raw, mode=0o600)
    return {"path": str(Path(destination)), "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def verified_icwb2_members(
    archive: bytes,
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> dict[str, bytes]:
    """Return the four exact official training members after member checks."""

    verify_icwb2_archive(archive, manifest)
    result: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(archive), "r") as bundle:
            for source_id in manifest["source_order"]:
                spec = manifest["sources"][source_id]
                if not str(spec.get("kind", "")).startswith("icwb2"):
                    continue
                member_name = str(spec["member"])
                try:
                    info = bundle.getinfo(member_name)
                except KeyError as error:
                    raise DemoDataError(f"ICWB2 member is missing: {member_name}") from error
                if info.is_dir() or info.file_size != spec["raw_size"]:
                    raise DemoDataError(f"ICWB2 member size changed: {member_name}")
                raw = bundle.read(info)
                if hashlib.sha256(raw).hexdigest() != spec["raw_sha256"]:
                    raise DemoDataError(f"ICWB2 member hash changed: {member_name}")
                result[source_id] = raw
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise DemoDataError("cannot read the verified ICWB2 archive") from error
    return result


def verified_icwb2_gold_members(
    archive: bytes,
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> dict[str, bytes]:
    """Return the four hash-verified official UTF-8 gold test members."""

    verify_icwb2_archive(archive, manifest)
    result: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(archive), "r") as bundle:
            for source_id in manifest["source_order"]:
                spec = manifest["sources"][source_id]
                if not str(spec.get("kind", "")).startswith("icwb2"):
                    continue
                gold = spec.get("gold")
                if not isinstance(gold, Mapping):
                    raise DemoDataError(f"gold member contract is missing: {source_id}")
                member_name = str(gold["member"])
                try:
                    info = bundle.getinfo(member_name)
                except KeyError as error:
                    raise DemoDataError(
                        f"ICWB2 gold member is missing: {member_name}"
                    ) from error
                if info.is_dir() or info.file_size != gold["raw_size"]:
                    raise DemoDataError(f"ICWB2 gold member size changed: {member_name}")
                raw = bundle.read(info)
                if hashlib.sha256(raw).hexdigest() != gold["raw_sha256"]:
                    raise DemoDataError(f"ICWB2 gold member hash changed: {member_name}")
                result[source_id] = raw
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise DemoDataError("cannot read the verified ICWB2 gold members") from error
    return result


def build_source_factories(
    archive: bytes,
    hkcancor_directory: os.PathLike[str] | str,
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> dict[str, Callable[[], Iterator[GoldRecord]]]:
    """Build restartable native-record factories for all five sources."""

    validate_demo_manifest(manifest)
    members = verified_icwb2_members(archive, manifest)
    hk_spec = manifest["sources"]["hk"]
    observed_hk_hash = hkcancor_directory_manifest_sha256(hkcancor_directory)
    if observed_hk_hash != hk_spec["directory_manifest_sha256"]:
        raise DemoDataError("HKCanCor directory identity changed")
    factories: dict[str, Callable[[], Iterator[GoldRecord]]] = {}

    def hk_factory() -> Iterator[GoldRecord]:
        return iter_hkcancor_records(
            hkcancor_directory,
            source_id="hk",
            first_file=str(hk_spec["first_file"]),
        )

    factories["hk"] = hk_factory
    for source_id, raw in members.items():
        source_spec = manifest["sources"][source_id]

        def factory(
            raw_data: bytes = raw,
            sid: str = source_id,
            spec: Mapping[str, Any] = source_spec,
        ) -> Iterator[GoldRecord]:
            return iter_icwb2_source_records(raw_data, source_id=sid, source_spec=spec)

        factories[source_id] = factory
    return factories


def build_verified_prefixes(
    factories: Mapping[str, Callable[[], Iterable[GoldRecord]]],
    manifest: Mapping[str, Any] = APPROVED_DEMO_MANIFEST,
) -> dict[str, PrefixSelection]:
    selections: dict[str, PrefixSelection] = {}
    for source_id in manifest["source_order"]:
        try:
            records = factories[source_id]()
        except KeyError as error:
            raise DemoDataError(f"record factory is missing: {source_id}") from error
        selections[source_id] = extract_verified_prefix(
            records,
            source_id=source_id,
            source_spec=manifest["sources"][source_id],
        )
    observed = combined_prefix_identity(selections, manifest["source_order"])
    if observed != manifest["combined_prefix"]:
        raise DemoDataError("combined five-source prefix identity changed")
    return selections
