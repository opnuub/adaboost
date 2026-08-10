from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from budoux_pipeline.encoding import (
    SourceValidationError,
    encode_fixture_bytes,
    encode_to_chunks,
    get_features,
    rechunk_encoded_to_chunks,
    scan_encoded_source_for_preflight,
    scan_source,
    scan_source_for_preflight,
)
from budoux_pipeline.feature_contracts import (
    CJK_RADID_U16_V1,
    INVALID_CONTEXT,
    get_cjk_radid_features,
)
from budoux_pipeline.records import (
    EncodedRecord,
    ImmutableChunkWriter,
    RecordError,
    iter_records,
    parse_record,
    serialize_record,
)


FIXTURES = Path(__file__).parent / "fixtures"
GOLDENS = {
    key: base64.b64decode(value)
    for key, value in json.loads(
        (FIXTURES / "encoding_goldens.json").read_text("utf-8")
    ).items()
}


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("whitespace", "  A \n B  ".encode()),
        ("bom", "\ufeffA".encode()),
        ("sentinel", "A▔B".encode()),
        ("separators", "A▁▁B".encode()),
        ("unicode", "e\u0301😀".encode()),
        ("empty", b""),
        ("edge_newlines", b"\nA\n"),
    ],
)
def test_streaming_encoder_matches_oracle_goldens(
    tmp_path: Path, name: str, source: bytes
) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes(source)
    assert encode_fixture_bytes(path, scratch_dir=tmp_path) == GOLDENS[name]


@pytest.mark.parametrize(
    "source", [b"A\nB\nC\nD", b"A\rB\rC\rD", b"A\r\nB\r\nC\r\nD"]
)
def test_universal_newlines_are_byte_compatible(
    tmp_path: Path, source: bytes
) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes(source)
    assert encode_fixture_bytes(path, scratch_dir=tmp_path) == GOLDENS["newlines"]


def test_decoder_chunk_boundaries_do_not_change_bytes(tmp_path: Path) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes("  e\u0301\r\n😀▁Z  ".encode())
    expected = encode_fixture_bytes(
        path, scratch_dir=tmp_path, raw_chunk_bytes=1
    )
    for width in (2, 3, 4, 5, 8, 64):
        assert encode_fixture_bytes(
            path, scratch_dir=tmp_path, raw_chunk_bytes=width
        ) == expected


def test_micro_terminal_boundary_and_cross_line_context_are_isolated(
    tmp_path: Path,
) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes("AB▁\nCD\n".encode("utf-8"))
    encoded = encode_fixture_bytes(
        path,
        scratch_dir=tmp_path,
        raw_chunk_bytes=1,
    )

    # Newlines have the legacy boundary semantics without resetting the
    # rolling feature context: B is positive and its right context includes C.
    # The terminal D boundary is positive even without a trailing separator.
    records = encoded.splitlines()
    assert len(records) == 4
    assert records[1].startswith(b"1\t")
    assert b"BW2:BC" in records[1]
    assert records[-1].startswith(b"1\t")


def test_literal_invalid_sentinel_suppresses_every_affected_feature() -> None:
    features = get_features(("A", "▔", "B", "C", "▔", "D"))
    assert features == ("UW1:A", "UW3:B", "UW4:C", "UW6:D", "BW2:BC")
    assert all("▔" not in feature for feature in features)


def test_public_tab_rejection_and_private_legacy_bytes(tmp_path: Path) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes(b"A\tB")
    with pytest.raises(SourceValidationError, match="TAB"):
        scan_source(path, reject_tabs=True)
    with pytest.raises(SourceValidationError, match="TAB"):
        encode_fixture_bytes(path, scratch_dir=tmp_path, reject_tabs=True)
    assert (
        encode_fixture_bytes(path, scratch_dir=tmp_path, reject_tabs=False)
        == GOLDENS["legacy_tab"]
    )


def test_strict_utf8_rejected(tmp_path: Path) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes(b"A\xffB")
    with pytest.raises(SourceValidationError, match="UTF-8"):
        scan_source(path)


def test_source_identity_hashes_raw_bytes(tmp_path: Path) -> None:
    path = tmp_path / "source.txt"
    raw = b"A\r\nB"
    path.write_bytes(raw)
    identity = scan_source(path)
    assert identity.sha256 == hashlib.sha256(raw).hexdigest()
    assert identity.size == len(raw)
    assert scan_source(path, expected_identity=identity) == identity


@pytest.mark.parametrize(
    ("source", "expected_boundaries"),
    [
        (b"", 0),
        (b"  A \r\n B  ", 4),
        ("A▁▁B".encode(), 2),
        ("\ufeffA\n😀".encode(), 3),
        (b"\n\nA\n\n", 1),
    ],
)
def test_preflight_scan_counts_exact_normalized_boundaries(
    tmp_path: Path,
    source: bytes,
    expected_boundaries: int,
) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes(source)
    identity, boundaries = scan_source_for_preflight(
        path,
        scratch_dir=tmp_path,
        raw_chunk_bytes=1,
        pending_memory_bytes=2,
    )
    assert identity == scan_source(path)
    assert boundaries == expected_boundaries


def test_records_are_exact_canonical_utf8_tsv_lf() -> None:
    raw = serialize_record(-3, ("UW1:A", "BW1:AB"), 64)
    assert raw == b"-3\tUW1:A\tBW1:AB\n"
    assert parse_record(raw) == EncodedRecord(-3, ("UW1:A", "BW1:AB"))
    for malformed in (
        b"+1\tUW1:A\n",
        b"01\tUW1:A\n",
        b"0\tUW1:A\n",
        b"1\tUW1:A",
        b"1\tUW1:A\r\n",
        b"1\tUW1:A\tUW1:A\n",
        b"1\t\n",
    ):
        with pytest.raises(RecordError):
            parse_record(malformed)


def test_record_and_chunk_limits_count_all_framing(tmp_path: Path) -> None:
    first = serialize_record(1, ("A:x",))
    second = serialize_record(2, ("B:y",))
    with ImmutableChunkWriter(
        tmp_path / "chunks",
        chunk_target_bytes=len(first),
        max_record_bytes=len(first),
    ) as writer:
        writer.write(first)
        writer.write(second)
        chunks = writer.close()
    assert [item.byte_size for item in chunks] == [len(first), len(second)]
    assert [item.record_count for item in chunks] == [1, 1]
    envelopes = list(
        iter_records([item.path for item in chunks], len(first))
    )
    assert [item.raw for item in envelopes] == [first, second]
    with pytest.raises(RecordError, match="exceeding"):
        serialize_record(1, ("A:x",), len(first) - 1)


def test_encode_chunks_never_split_records(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("A▁B", encoding="utf-8")
    expected = GOLDENS["separators"].splitlines(keepends=True)
    limit = max(map(len, expected))
    result = encode_to_chunks(
        source,
        tmp_path / "encoded",
        label_scale=1,
        encoded_chunk_bytes=limit,
        max_record_bytes=limit,
        scratch_dir=tmp_path,
    )
    assert result.record_count == 2
    assert b"".join(Path(chunk.path).read_bytes() for chunk in result.chunks) == (
        GOLDENS["separators"]
    )
    assert all(chunk.byte_size <= limit for chunk in result.chunks)


def test_readme_smoke_encoding_hash_matches_pinned_oracle() -> None:
    source = FIXTURES / "readme_smoke_source.txt"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "47a9de04dd8921f36a8b1f1d12655411804e3f225436db8f347dd4084740f2f5"
    )
    encoded = encode_fixture_bytes(source)
    assert encoded.count(b"\n") == 146
    assert hashlib.sha256(encoded).hexdigest() == (
        "7dc53af0ee65d7883a17223dbfbe20589eaeeee5b8f6418362fd0a51a5278999"
    )


def _cjk_record(label: int, left: str, right: str) -> bytes:
    features = get_cjk_radid_features(
        (INVALID_CONTEXT, "前", left, right, "後", INVALID_CONTEXT)
    )
    return serialize_record(label, features)


def test_strict_encoded_scan_and_rechunk_preserve_exact_bytes(
    tmp_path: Path,
) -> None:
    raw = _cjk_record(1, "噉", "就") + _cjk_record(-1, "失", "業")
    record_limit = max(len(line) for line in raw.splitlines(keepends=True))
    source = tmp_path / "source.tsv"
    source.write_bytes(raw)

    identity, rows = scan_encoded_source_for_preflight(
        source,
        label_scale=1,
        feature_contract=CJK_RADID_U16_V1,
        max_record_bytes=1024,
    )
    assert rows == 2
    assert identity.sha256 == hashlib.sha256(raw).hexdigest()
    result = rechunk_encoded_to_chunks(
        source,
        tmp_path / "rechunked",
        label_scale=1,
        feature_contract=CJK_RADID_U16_V1,
        encoded_chunk_bytes=record_limit,
        max_record_bytes=record_limit,
        expected_identity=identity,
    )
    assert result.record_count == 2
    assert result.feature_occurrences == 16
    assert b"".join(
        Path(chunk.path).read_bytes() for chunk in result.chunks
    ) == raw


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"", "zero records"),
        (_cjk_record(1, "噉", "就").replace(b"\n", b"\r\n"), "CR or LF"),
        (_cjk_record(1, "噉", "就")[:-1], "terminal LF"),
        (_cjk_record(1, "噉", "就").replace(b"1\t", b"2\t", 1), "label magnitude"),
        (b"1\tUW3:A \n", "UW3 must contain exactly one Unicode scalar"),
        (b"1\tUW3:A\tUW4:B\tBW2:AX\n", "declared feature contract"),
    ],
)
def test_strict_encoded_scan_rejects_noncanonical_rows(
    tmp_path: Path,
    payload: bytes,
    message: str,
) -> None:
    source = tmp_path / "bad.tsv"
    source.write_bytes(payload)
    with pytest.raises(SourceValidationError, match=message):
        scan_encoded_source_for_preflight(
            source,
            label_scale=1,
            feature_contract=CJK_RADID_U16_V1,
            max_record_bytes=1024,
        )


def test_raw_cjk_contract_uses_same_feature_generator(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("噉就", encoding="utf-8")
    encoded = encode_fixture_bytes(
        source,
        feature_contract=CJK_RADID_U16_V1,
        scratch_dir=tmp_path,
    )
    records = [parse_record(raw + b"\n") for raw in encoded.splitlines()]
    assert records[0].features == get_cjk_radid_features(
        (INVALID_CONTEXT, INVALID_CONTEXT, "噉", "就", INVALID_CONTEXT, INVALID_CONTEXT)
    )
