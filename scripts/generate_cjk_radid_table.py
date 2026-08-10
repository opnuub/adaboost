#!/usr/bin/env python3
"""Generate the pinned Unicode-16 kRSUnicode radical asset."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


EXPECTED_SOURCE_SHA256 = (
    "4c993182773d942c42e8be5f93cfc117938bc5d6bb28de35e8a7f2957c12ad5e"
)
MAGIC = b"BDXRAD16"
HEADER = struct.Struct("<8sIHHI32s")
ENTRY = struct.Struct("<IH")


def build(source: Path) -> tuple[bytes, dict[str, int | str]]:
    raw_source = source.read_bytes()
    source_digest = hashlib.sha256(raw_source).hexdigest()
    if source_digest != EXPECTED_SOURCE_SHA256:
        raise ValueError(
            f"unexpected Unihan source digest: {source_digest}"
        )

    entries: list[tuple[int, int]] = []
    seen: set[int] = set()
    for line in raw_source.decode("utf-8", errors="strict").splitlines():
        if not line or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != 3 or columns[1] != "kRSUnicode":
            continue
        codepoint = int(columns[0].removeprefix("U+"), 16)
        first = columns[2].split()[0]
        radical_text = first.split("'", 1)[0].split(".", 1)[0]
        radical = int(radical_text, 10)
        if codepoint in seen:
            raise ValueError(
                f"duplicate kRSUnicode codepoint: U+{codepoint:04X}"
            )
        if not 1 <= radical <= 214:
            raise ValueError(
                f"invalid radical ID {radical} at U+{codepoint:04X}"
            )
        seen.add(codepoint)
        entries.append((codepoint, radical))
    if entries != sorted(entries):
        raise ValueError(
            "kRSUnicode source rows are not strictly codepoint-sorted"
        )

    payload = b"".join(ENTRY.pack(*entry) for entry in entries)
    asset = HEADER.pack(
        MAGIC,
        1,
        16,
        0,
        len(entries),
        bytes.fromhex(source_digest),
    ) + payload
    metadata: dict[str, int | str] = {
        "schema_version": 1,
        "contract": "cjk_radid_u16_v1",
        "unicode_version": "16.0.0",
        "source_filename": source.name,
        "source_sha256": source_digest,
        "normalization": (
            "first kRSUnicode token; strip apostrophe and dot suffix; "
            "decimal uint16"
        ),
        "entry_count": len(entries),
        "asset_size_bytes": len(asset),
        "asset_sha256": hashlib.sha256(asset).hexdigest(),
    }
    return asset, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    asset, metadata = build(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(asset)
    args.metadata.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
        newline="",
    )


if __name__ == "__main__":
    main()
