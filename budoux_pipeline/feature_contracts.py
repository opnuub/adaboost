"""Versioned feature contracts shared by raw and encoded training inputs."""

from __future__ import annotations

import hashlib
import os
import stat
import struct
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .records import EncodedRecord, RecordError, checked_int32


BUDOUX_LEGACY_V1 = "budoux_legacy_v1"
CJK_RADID_U16_V1 = "cjk_radid_u16_v1"
SUPPORTED_FEATURE_CONTRACTS = frozenset(
    {BUDOUX_LEGACY_V1, CJK_RADID_U16_V1}
)

INVALID_CONTEXT = "\u2594"

_LEGACY_FEATURE_LAYOUT = (
    ("UW1", (0,)),
    ("UW2", (1,)),
    ("UW3", (2,)),
    ("UW4", (3,)),
    ("UW5", (4,)),
    ("UW6", (5,)),
    ("BW1", (1, 2)),
    ("BW2", (2, 3)),
    ("BW3", (3, 4)),
    ("TW1", (0, 1, 2)),
    ("TW2", (1, 2, 3)),
    ("TW3", (2, 3, 4)),
    ("TW4", (3, 4, 5)),
)
_CJK_BASE_LAYOUT = (
    ("UW2", (1,)),
    ("UW3", (2,)),
    ("UW4", (3,)),
    ("UW5", (4,)),
    ("BW2", (2, 3)),
)
_LEGACY_UNIGRAM_INDEX = {
    "UW1": 0,
    "UW2": 1,
    "UW3": 2,
    "UW4": 3,
    "UW5": 4,
    "UW6": 5,
}
_CJK_UNIGRAM_INDEX = {"UW2": 1, "UW3": 2, "UW4": 3, "UW5": 4}

_RADICAL_MAGIC = b"BDXRAD16"
_RADICAL_SCHEMA_VERSION = 1
_RADICAL_UNICODE_MAJOR = 16
_RADICAL_UNICODE_MINOR = 0
_RADICAL_SOURCE_SHA256 = (
    "4c993182773d942c42e8be5f93cfc117938bc5d6bb28de35e8a7f2957c12ad5e"
)
_RADICAL_ASSET_SHA256 = (
    "b64214d91d6b365f0d1162ea10804d4dfa1d69e8c4d7ac47aa77ffa5cd46479a"
)
_RADICAL_HEADER = struct.Struct("<8sIHHI32s")
_RADICAL_ENTRY = struct.Struct("<IH")
_RADICAL_ASSET = Path(__file__).with_name("data") / "cjk_radid_u16_v1.bin"
_MAX_RADICAL_ASSET_BYTES = 16 * 1024 * 1024


def _context_tuple(
    context: tuple[str, str, str, str, str, str],
) -> tuple[str, ...]:
    if len(context) != 6:
        raise ValueError("context must have exactly six characters")
    if any(not isinstance(value, str) or len(value) != 1 for value in context):
        raise ValueError("each context item must be exactly one Unicode scalar")
    return context


def _layout_features(
    context: tuple[str, ...],
    layout: tuple[tuple[str, tuple[int, ...]], ...],
) -> list[str]:
    features: list[str] = []
    for name, indices in layout:
        value = "".join(context[index] for index in indices)
        if INVALID_CONTEXT not in value:
            features.append(f"{name}:{value}")
    return features


def get_budoux_legacy_features(
    context: tuple[str, str, str, str, str, str],
) -> tuple[str, ...]:
    """Return schema-v1 BudouX features in their pinned insertion order."""

    normalized = _context_tuple(context)
    return tuple(_layout_features(normalized, _LEGACY_FEATURE_LAYOUT))


def _read_bound_asset(path: Path) -> bytes:
    try:
        before_path = os.lstat(path)
        if stat.S_ISLNK(before_path.st_mode) or not stat.S_ISREG(
            before_path.st_mode
        ):
            raise ValueError(
                "radical table must be a nonsymlinked regular file"
            )
        descriptor = os.open(
            path,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
        )
    except OSError as exc:
        raise ValueError(
            f"cannot open bundled radical table: {path}"
        ) from exc
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_dev != before_path.st_dev
            or before.st_ino != before_path.st_ino
            or before.st_size <= _RADICAL_HEADER.size
            or before.st_size > _MAX_RADICAL_ASSET_BYTES
        ):
            raise ValueError(
                "bundled radical table has an invalid identity or size"
            )
        remaining = before.st_size
        chunks: list[bytes] = []
        while remaining:
            block = os.read(descriptor, min(remaining, 1024 * 1024))
            if not block:
                raise ValueError("bundled radical table is truncated")
            chunks.append(block)
            remaining -= len(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("bundled radical table changed while it was read")
    return b"".join(chunks)


def _decode_radical_asset(
    raw: bytes,
) -> tuple[Mapping[str, int], int, int, int, str]:
    asset_digest = hashlib.sha256(raw).hexdigest()
    if asset_digest != _RADICAL_ASSET_SHA256:
        raise ValueError("bundled radical table digest is unexpected")
    if len(raw) < _RADICAL_HEADER.size:
        raise ValueError("bundled radical table is truncated")
    magic, schema, major, minor, count, source_digest = (
        _RADICAL_HEADER.unpack_from(raw)
    )
    if magic != _RADICAL_MAGIC or schema != _RADICAL_SCHEMA_VERSION:
        raise ValueError("bundled radical table header is unsupported")
    if (major, minor) != (
        _RADICAL_UNICODE_MAJOR,
        _RADICAL_UNICODE_MINOR,
    ):
        raise ValueError(
            "bundled radical table Unicode version is unsupported"
        )
    if source_digest.hex() != _RADICAL_SOURCE_SHA256:
        raise ValueError(
            "bundled radical table source digest is unexpected"
        )
    expected_size = _RADICAL_HEADER.size + count * _RADICAL_ENTRY.size
    if len(raw) != expected_size:
        raise ValueError(
            "bundled radical table byte size is inconsistent"
        )

    table: dict[str, int] = {}
    previous = -1
    offset = _RADICAL_HEADER.size
    for _ in range(count):
        codepoint, radical = _RADICAL_ENTRY.unpack_from(raw, offset)
        offset += _RADICAL_ENTRY.size
        if (
            codepoint <= previous
            or 0xD800 <= codepoint <= 0xDFFF
            or codepoint > 0x10FFFF
        ):
            raise ValueError(
                "bundled radical table codepoints are not canonical"
            )
        if not 1 <= radical <= 214:
            raise ValueError(
                "bundled radical table contains an invalid radical ID"
            )
        table[chr(codepoint)] = radical
        previous = codepoint
    return (
        MappingProxyType(table),
        major,
        minor,
        count,
        source_digest.hex(),
    )


@lru_cache(maxsize=1)
def load_cjk_radid_table() -> Mapping[str, int]:
    """Load and authenticate the bundled Unicode-16 radical table."""

    table, _, _, _, _ = _decode_radical_asset(
        _read_bound_asset(_RADICAL_ASSET)
    )
    return table


def cjk_radid_asset_identity() -> dict[str, int | str]:
    """Return the authenticated public identity of the radical table."""

    raw = _read_bound_asset(_RADICAL_ASSET)
    _, major, minor, count, source_digest = _decode_radical_asset(raw)
    return {
        "schema_version": _RADICAL_SCHEMA_VERSION,
        "unicode_version": f"{major}.{minor}.0",
        "entry_count": count,
        "source_sha256": source_digest,
        "asset_sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }


def radical_id(character: str) -> int | None:
    """Return the frozen Unicode-16 radical ID for one character."""

    if not isinstance(character, str) or len(character) != 1:
        raise ValueError(
            "character must be exactly one Unicode scalar"
        )
    return load_cjk_radid_table().get(character)


def is_cjk_character(character: str) -> bool:
    """Return whether one scalar is in Radaboost's exact CJK ranges."""

    if not isinstance(character, str) or len(character) != 1:
        raise ValueError(
            "character must be exactly one Unicode scalar"
        )
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x2A6DF
        or 0x2A700 <= codepoint <= 0x2B73F
        or 0x2B740 <= codepoint <= 0x2B81F
        or 0x2B820 <= codepoint <= 0x2CEAF
        or 0x2CEB0 <= codepoint <= 0x2EBEF
        or 0x2EBF0 <= codepoint <= 0x2EE5F
        or 0x30000 <= codepoint <= 0x3134F
        or 0x31350 <= codepoint <= 0x323AF
        or 0x2F800 <= codepoint <= 0x2FA1F
    )


def get_cjk_radid_features(
    context: tuple[str, str, str, str, str, str],
) -> tuple[str, ...]:
    """Return the eight-family UW3/UW4 RadID contract in canonical order."""

    normalized = _context_tuple(context)
    features = _layout_features(normalized, _CJK_BASE_LAYOUT)
    left = normalized[2]
    right = normalized[3]
    if (
        left != INVALID_CONTEXT
        and right != INVALID_CONTEXT
        and is_cjk_character(left)
        and is_cjk_character(right)
    ):
        left_radical = radical_id(left)
        right_radical = radical_id(right)
        left_value = -1 if left_radical is None else left_radical
        right_value = -1 if right_radical is None else right_radical
        features.extend(
            (
                f"RSRID:{left}:{right_value}",
                f"LSRID:{left_value}:{right}",
                f"RAD:{left_value}:{right_value}",
            )
        )
    return tuple(features)


def features_for_context(
    context: tuple[str, str, str, str, str, str],
    feature_contract: str,
) -> tuple[str, ...]:
    """Dispatch a six-scalar context through a declared contract."""

    if feature_contract == BUDOUX_LEGACY_V1:
        return get_budoux_legacy_features(context)
    if feature_contract == CJK_RADID_U16_V1:
        return get_cjk_radid_features(context)
    raise ValueError(
        f"unsupported feature contract: {feature_contract!r}"
    )


def validate_record_contract(
    record: EncodedRecord,
    *,
    feature_contract: str,
    label_scale: int,
) -> None:
    """Require a parsed record to be reproducible by its contract."""

    checked_int32(label_scale, "label_scale")
    if label_scale <= 0:
        raise ValueError("label_scale must be positive")
    if abs(record.label) != label_scale:
        raise RecordError(
            "encoded label magnitude must equal "
            f"source.label_scale={label_scale}"
        )
    if feature_contract == BUDOUX_LEGACY_V1:
        unigram_indices = _LEGACY_UNIGRAM_INDEX
    elif feature_contract == CJK_RADID_U16_V1:
        unigram_indices = _CJK_UNIGRAM_INDEX
    else:
        raise RecordError(
            f"unsupported feature contract: {feature_contract!r}"
        )

    context = [INVALID_CONTEXT] * 6
    seen_groups: set[str] = set()
    for feature in record.features:
        group, _, value = feature.partition(":")
        if group in seen_groups:
            raise RecordError(
                f"duplicate feature family: {group!r}"
            )
        seen_groups.add(group)
        index = unigram_indices.get(group)
        if index is not None:
            if len(value) != 1:
                raise RecordError(
                    f"{group} must contain exactly one Unicode scalar"
                )
            context[index] = value

    if context[2] == INVALID_CONTEXT:
        raise RecordError("encoded feature contract requires UW3")
    expected = features_for_context(
        tuple(context), feature_contract  # type: ignore[arg-type]
    )
    if record.features != expected:
        raise RecordError(
            "encoded features do not match the declared feature contract"
        )


__all__ = [
    "BUDOUX_LEGACY_V1",
    "CJK_RADID_U16_V1",
    "INVALID_CONTEXT",
    "SUPPORTED_FEATURE_CONTRACTS",
    "cjk_radid_asset_identity",
    "features_for_context",
    "get_budoux_legacy_features",
    "get_cjk_radid_features",
    "is_cjk_character",
    "load_cjk_radid_table",
    "radical_id",
    "validate_record_contract",
]
