from __future__ import annotations

from pathlib import Path

import pytest

import budoux_pipeline.feature_contracts as feature_contracts
from budoux_pipeline.feature_contracts import (
    CJK_RADID_U16_V1,
    INVALID_CONTEXT,
    cjk_radid_asset_identity,
    get_cjk_radid_features,
    is_cjk_character,
    load_cjk_radid_table,
    validate_record_contract,
)
from budoux_pipeline.integrity import implementation_inventory
from budoux_pipeline.records import EncodedRecord, RecordError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_unicode16_radical_asset_has_pinned_identity() -> None:
    identity = cjk_radid_asset_identity()

    assert identity == {
        "schema_version": 1,
        "unicode_version": "16.0.0",
        "entry_count": 98682,
        "source_sha256": (
            "4c993182773d942c42e8be5f93cfc117"
            "938bc5d6bb28de35e8a7f2957c12ad5e"
        ),
        "asset_sha256": (
            "b64214d91d6b365f0d1162ea10804d4d"
            "fa1d69e8c4d7ac47aa77ffa5cd46479a"
        ),
        "size_bytes": 592144,
    }
    table = load_cjk_radid_table()
    assert table["噉"] == 30
    assert table["就"] == 43
    with pytest.raises(TypeError):
        table["就"] = 1  # type: ignore[index]


def test_radical_asset_identity_and_loader_reject_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Path(feature_contracts._RADICAL_ASSET).read_bytes()
    corrupted = bytearray(original)
    corrupted[-1] ^= 1
    asset = tmp_path / "corrupted-radicals.bin"
    asset.write_bytes(corrupted)
    monkeypatch.setattr(feature_contracts, "_RADICAL_ASSET", asset)
    load_cjk_radid_table.cache_clear()
    try:
        with pytest.raises(ValueError, match="digest"):
            cjk_radid_asset_identity()
        with pytest.raises(ValueError, match="digest"):
            load_cjk_radid_table()
    finally:
        load_cjk_radid_table.cache_clear()


def test_cjk_radid_features_match_existing_cjk_hk_contract() -> None:
    context = (INVALID_CONTEXT, INVALID_CONTEXT, "噉", "就", "，", INVALID_CONTEXT)

    assert get_cjk_radid_features(context) == (
        "UW3:噉",
        "UW4:就",
        "UW5:，",
        "BW2:噉就",
        "RSRID:噉:43",
        "LSRID:30:就",
        "RAD:30:43",
    )


def test_cjk_missing_radical_uses_minus_one_and_noncjk_omits_rad() -> None:
    missing = "﩮"
    assert is_cjk_character(missing)
    assert missing not in load_cjk_radid_table()
    assert get_cjk_radid_features(
        (INVALID_CONTEXT, "前", missing, "就", "後", INVALID_CONTEXT)
    ) == (
        "UW2:前",
        f"UW3:{missing}",
        "UW4:就",
        "UW5:後",
        f"BW2:{missing}就",
        f"RSRID:{missing}:43",
        "LSRID:-1:就",
        "RAD:-1:43",
    )

    assert not is_cjk_character("A")
    assert get_cjk_radid_features(
        (INVALID_CONTEXT, "前", "A", "就", "後", INVALID_CONTEXT)
    ) == (
        "UW2:前",
        "UW3:A",
        "UW4:就",
        "UW5:後",
        "BW2:A就",
    )


def test_record_contract_requires_exact_order_values_and_label_scale() -> None:
    features = get_cjk_radid_features(
        (INVALID_CONTEXT, "前", "噉", "就", "後", INVALID_CONTEXT)
    )
    validate_record_contract(
        EncodedRecord(1, features),
        feature_contract=CJK_RADID_U16_V1,
        label_scale=1,
    )

    with pytest.raises(RecordError, match="label magnitude"):
        validate_record_contract(
            EncodedRecord(2, features),
            feature_contract=CJK_RADID_U16_V1,
            label_scale=1,
        )
    with pytest.raises(RecordError, match="declared feature contract"):
        validate_record_contract(
            EncodedRecord(1, tuple(reversed(features))),
            feature_contract=CJK_RADID_U16_V1,
            label_scale=1,
        )
    wrong = tuple(
        "RAD:30:44" if feature.startswith("RAD:") else feature
        for feature in features
    )
    with pytest.raises(RecordError, match="declared feature contract"):
        validate_record_contract(
            EncodedRecord(1, wrong),
            feature_contract=CJK_RADID_U16_V1,
            label_scale=1,
        )


def test_radical_assets_are_bound_into_implementation_inventory() -> None:
    paths = {
        item["path"]
        for item in implementation_inventory(PROJECT_ROOT)["files"]
    }
    assert "budoux_pipeline/data/cjk_radid_u16_v1.bin" in paths
    assert "budoux_pipeline/data/cjk_radid_u16_v1.meta.json" in paths
