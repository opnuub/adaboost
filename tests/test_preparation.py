from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import pytest

import budoux_pipeline.encoding as encoding_module
import budoux_pipeline.prepare as prepare_module
import budoux_pipeline.storage as storage_module
from budoux_pipeline.encoding import SourceValidationError, scan_source
from budoux_pipeline.external import (
    build_feature_catalogue,
    map_and_group_records,
    resolve_conflicts,
)
from budoux_pipeline.prepare import PreparationError, prepare_run
from budoux_pipeline.records import serialize_record
from budoux_pipeline.storage import (
    GroupRecord,
    StorageError,
    build_shards,
    iter_catalogue,
    iter_feature_posting_block,
    iter_feature_postings,
    iter_groups,
    iter_rows,
    iter_rows_with_weights,
    rational_to_binary32_bits,
    read_catalogue_feature,
    read_catalogue_id_to_feature,
    validate_posting_index_structure,
    write_catalogue,
    write_group_file,
)


def _write_records(path: Path, rows: list[tuple[int, tuple[str, ...]]]) -> Path:
    path.write_bytes(b"".join(serialize_record(label, features) for label, features in rows))
    return path


def _cleaned_bytes(
    tmp_path: Path,
    rows: list[tuple[int, tuple[str, ...]]],
    threshold: float,
    suffix: str = "",
) -> bytes:
    source = _write_records(tmp_path / f"input{suffix}.tsv", rows)
    result = resolve_conflicts(
        [source],
        tmp_path / f"cleaned{suffix}",
        threshold=threshold,
        chunk_target_bytes=128,
        max_record_bytes=128,
        scratch_dir=tmp_path,
        sort_memory_bytes=128,
    )
    return b"".join(Path(chunk.path).read_bytes() for chunk in result.chunks)


def test_micro_group_validation_rejects_duplicate_features_and_zero_mass() -> None:
    with pytest.raises(StorageError, match="duplicate feature ID"):
        GroupRecord(1, 1, 1, 0, (7, 7))
    with pytest.raises(StorageError, match="zero group labels"):
        GroupRecord(0, 1, 0, 0, ())
    with pytest.raises(StorageError, match="zero group multiplicity"):
        GroupRecord(1, 0, 0, 0, ())


def test_conflicts_use_weighted_masses_positive_tie_and_original_bytes(
    tmp_path: Path,
) -> None:
    rows = [
        (-1, ("K:x", "Q:y")),
        (1, ("N:z",)),
        (2, ("Q:y", "K:x")),
        (-1, ("Q:y", "K:x")),
        (-3, ("S:w",)),
        (-4, ("S:w",)),
    ]
    cleaned = _cleaned_bytes(tmp_path, rows, 0.5)
    expected = b"".join(
        serialize_record(*row) for row in (rows[1], rows[2], rows[4], rows[5])
    )
    assert cleaned == expected


def test_conflict_threshold_below_and_binary64_edge(tmp_path: Path) -> None:
    rows = [(2, ("A:x",)), (-1, ("A:x",))]
    assert _cleaned_bytes(tmp_path, rows, 0.75, "a") == b""
    exact = 2 / 3
    assert _cleaned_bytes(tmp_path, rows, exact, "b") == serialize_record(*rows[0])
    assert _cleaned_bytes(
        tmp_path, rows, math.nextafter(exact, 1.0), "c"
    ) == b""


def test_same_sign_duplicates_pass_unchanged(tmp_path: Path) -> None:
    rows = [(1, ("A:x",)), (7, ("A:x",)), (-2, ("B:y",))]
    assert _cleaned_bytes(tmp_path, rows, 1.0) == b"".join(
        serialize_record(*row) for row in rows
    )


def test_catalogue_count_desc_first_encounter_and_strict_threshold(
    tmp_path: Path,
) -> None:
    source = _write_records(
        tmp_path / "cleaned.tsv",
        [
            (2, ("A:x", "B:y", "D:w")),
            (-1, ("B:y", "C:z")),
            (2, ("E:v",)),
        ],
    )
    result = build_feature_catalogue(
        [source],
        tmp_path / "catalogue.bin",
        feature_threshold=1,
        max_record_bytes=256,
        scratch_dir=tmp_path,
        sort_memory_bytes=128,
    )
    entries = list(iter_catalogue(result.catalogue.path))
    # B=3; A/D/E=2 in first-encounter order; C=1 is strictly filtered.
    assert [(entry.feature_id, entry.feature, entry.weighted_count) for entry in entries] == [
        (0, "B:y", 3),
        (1, "A:x", 2),
        (2, "D:w", 2),
        (3, "E:v", 2),
    ]
    assert read_catalogue_feature(result.catalogue.path, 2).feature == "D:w"


def test_storage_publication_never_replaces_late_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary = tmp_path / ".artifact.tmp"
    final = tmp_path / "artifact.bin"
    temporary.write_bytes(b"candidate")
    identity = (temporary.stat().st_dev, temporary.stat().st_ino)
    real_rename = storage_module.rename_noreplace

    def target_appears(source: Path, target: Path) -> None:
        final.write_bytes(b"must-survive")
        real_rename(source, target)

    monkeypatch.setattr(storage_module, "rename_noreplace", target_appears)

    with pytest.raises(FileExistsError):
        storage_module._publish_readonly(
            temporary,
            final,
            expected_identity=identity,
        )

    assert final.read_bytes() == b"must-survive"
    assert temporary.read_bytes() == b"candidate"


def test_catalogue_reader_refuses_symlink_without_touching_target(
    tmp_path: Path,
) -> None:
    external = write_catalogue(
        [("A:x", 1, 0)],
        tmp_path / "external-catalogue.bin",
        feature_count=1,
    )
    external_path = Path(external.path)
    original = external_path.read_bytes()
    link = tmp_path / "catalogue-link.bin"
    link.symlink_to(external_path)

    with pytest.raises(StorageError, match="nonsymlinked regular file"):
        list(iter_catalogue(link))

    assert external_path.read_bytes() == original
    assert link.is_symlink()


def test_catalogue_multi_read_rejects_final_entry_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = write_catalogue(
        [("L:0", 2, 0), ("L:1", 1, 1)],
        tmp_path / "catalogue.bin",
        feature_count=2,
    )
    replacement = write_catalogue(
        [("R:0", 2, 0), ("R:1", 1, 1)],
        tmp_path / "replacement.bin",
        feature_count=2,
    )
    original_path = Path(original.path)
    replacement_path = Path(replacement.path)
    displaced = tmp_path / "catalogue-displaced.bin"
    real_read = storage_module._read_catalogue_entry
    swapped = False

    def swap_after_first_read(stream, count, entries_start, feature_id):
        nonlocal swapped
        entry = real_read(stream, count, entries_start, feature_id)
        if not swapped:
            original_path.rename(displaced)
            replacement_path.rename(original_path)
            swapped = True
        return entry

    monkeypatch.setattr(
        storage_module,
        "_read_catalogue_entry",
        swap_after_first_read,
    )

    with pytest.raises(StorageError, match="changed while it was open"):
        read_catalogue_id_to_feature(original_path, [0, 1])

    assert displaced.exists()
    assert original_path.exists()


def test_catalogue_and_mapping_use_legacy_whole_line_strip(tmp_path: Path) -> None:
    source = _write_records(
        tmp_path / "cleaned.tsv",
        [(1, ("A:x", "Z:  ")), (1, ("A:x", "Z:  "))],
    )
    catalogue = build_feature_catalogue(
        [source],
        tmp_path / "catalogue.bin",
        feature_threshold=0,
        max_record_bytes=256,
        scratch_dir=tmp_path,
        sort_memory_bytes=128,
    ).catalogue
    assert [entry.feature for entry in iter_catalogue(catalogue.path)] == [
        "A:x", "Z:"
    ]
    grouped = map_and_group_records(
        [source],
        catalogue.path,
        tmp_path / "groups.bin",
        max_record_bytes=256,
        scratch_dir=tmp_path,
        sort_memory_bytes=128,
    )
    group = next(iter(iter_groups(grouped.groups.path)))
    assert group.multiplicity == 2
    assert len(group.feature_ids) == 2


def test_mapping_groups_exact_ordered_ids_and_full_label(tmp_path: Path) -> None:
    rows = [
        (1, ("A:x", "B:y")),
        (1, ("A:x", "B:y")),
        (1, ("B:y", "A:x")),
        (2, ("A:x", "B:y")),
        (-1, ("A:x", "B:y")),
    ]
    source = _write_records(tmp_path / "cleaned.tsv", rows)
    catalogue = build_feature_catalogue(
        [source],
        tmp_path / "catalogue.bin",
        feature_threshold=0,
        max_record_bytes=256,
        scratch_dir=tmp_path,
        sort_memory_bytes=128,
    ).catalogue
    grouped = map_and_group_records(
        [source],
        catalogue.path,
        tmp_path / "groups.bin",
        max_record_bytes=256,
        scratch_dir=tmp_path,
        sort_memory_bytes=128,
    )
    groups = list(iter_groups(grouped.groups.path))
    assert len(groups) == 4
    assert groups[0].multiplicity == 2
    assert groups[0].combined_initial_mass == 2
    assert groups[0].first_ordinal == 0
    assert groups[1].feature_ids == tuple(reversed(groups[0].feature_ids))
    assert groups[2].label == 2
    assert groups[3].label == -1
    assert grouped.groups.expanded_row_count == len(rows)
    assert grouped.groups.total_initial_mass == 6


def test_iter_groups_parses_header_from_its_pinned_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups = [GroupRecord(1, 1, 1, 0, (0,))]
    group_file = write_group_file(groups, tmp_path / "groups.bin")

    def reject_path_reopen(_path):
        raise AssertionError("iter_groups reopened the group pathname")

    monkeypatch.setattr(
        storage_module,
        "read_group_header",
        reject_path_reopen,
    )

    assert list(iter_groups(group_file.path)) == groups


@pytest.mark.parametrize(
    ("numerator", "denominator"),
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 3),
        (1, 10),
        ((1 << 24) + 1, 1 << 25),
        (1, 1 << 127),
        (1, (1 << 128) - 1),
    ],
)
def test_exact_rational_to_binary32(numerator: int, denominator: int) -> None:
    observed = rational_to_binary32_bits(numerator, denominator)
    reference = struct.unpack(
        "<I", struct.pack("<f", numerator / denominator)
    )[0]
    assert observed == reference


def test_little_endian_shards_and_indexed_postings_are_deterministic(
    tmp_path: Path,
) -> None:
    groups = [
        GroupRecord(1, 2, 2, 0, (2, 0)),
        GroupRecord(-3, 1, 3, 2, (1,)),
        GroupRecord(2, 4, 8, 3, (0, 1)),
    ]
    group_file = write_group_file(groups, tmp_path / "groups.bin")
    first = build_shards(
        group_file.path,
        tmp_path / "first",
        feature_count=3,
        shard_target_bytes=100,
        posting_sort_memory_bytes=16,
    )
    second = build_shards(
        group_file.path,
        tmp_path / "second",
        feature_count=3,
        shard_target_bytes=100,
        posting_sort_memory_bytes=16,
    )
    assert len(first.shards) == len(second.shards) >= 2
    for left, right in zip(first.shards, second.shards, strict=True):
        assert Path(left.rows_path).read_bytes() == Path(right.rows_path).read_bytes()
        assert Path(left.postings_path).read_bytes() == Path(right.postings_path).read_bytes()
        assert Path(left.posting_index_path).read_bytes() == Path(
            right.posting_index_path
        ).read_bytes()
    restored = [
        row
        for shard in first.shards
        for row in iter_rows(shard.rows_path)
    ]
    assert restored == [
        (group.label, group.multiplicity, group.combined_initial_mass,
         group.first_ordinal, group.feature_ids)
        for group in groups
    ]
    assert list(iter_feature_postings(
        first.shards[0].postings_path,
        first.shards[0].posting_index_path,
        0,
    )) == [0]
    first_rows = list(iter_rows(first.shards[0].rows_path))
    expected_block = [
        (feature_id, row_index)
        for feature_id in range(3)
        for row_index, row in enumerate(first_rows)
        if feature_id in row.feature_ids
    ]
    posting_read_stats: dict[str, int] = {}
    assert list(
        iter_feature_posting_block(
            first.shards[0].postings_path,
            first.shards[0].posting_index_path,
            0,
            3,
            read_stats=posting_read_stats,
        )
    ) == expected_block
    assert posting_read_stats["index_bytes_read"] > 0
    assert posting_read_stats["posting_bytes_read"] > (
        len(expected_block) * 8
    )
    assert posting_read_stats["total_bytes_read"] == (
        posting_read_stats["index_bytes_read"]
        + posting_read_stats["posting_bytes_read"]
    )
    assert list(
        iter_feature_posting_block(
            first.shards[0].postings_path,
            first.shards[0].posting_index_path,
            1,
            2,
        )
    ) == [
        item for item in expected_block if item[0] == 1
    ]
    weighted = next(iter(iter_rows_with_weights(first.shards[0].rows_path)))
    assert weighted.initial_weight_bits == rational_to_binary32_bits(2, 13)
    assert Path(first.shards[0].rows_path).read_bytes().startswith(b"BDXROW01")


def test_posting_pair_rejects_swapped_shared_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group_file = write_group_file(
        [
            GroupRecord(1, 1, 1, 0, (0,)),
            GroupRecord(-1, 1, 1, 1, (1,)),
        ],
        tmp_path / "groups.bin",
    )
    original_parent = tmp_path / "posting-pair"
    built = build_shards(
        group_file.path,
        original_parent,
        feature_count=2,
        shard_target_bytes=1024,
        posting_sort_memory_bytes=64,
    )
    shard = built.shards[0]
    replacement = tmp_path / "replacement-pair"
    replacement.mkdir()
    (replacement / "sentinel").write_bytes(b"must-survive")
    displaced = tmp_path / "posting-pair-displaced"
    real_open_directory = storage_module.open_directory
    swapped = False

    def swap_after_parent_open(path):
        nonlocal swapped
        fd = real_open_directory(path)
        if (
            not swapped
            and Path(os.path.abspath(path)) == original_parent
        ):
            original_parent.rename(displaced)
            replacement.rename(original_parent)
            swapped = True
        return fd

    monkeypatch.setattr(
        storage_module,
        "open_directory",
        swap_after_parent_open,
    )

    with pytest.raises(StorageError, match="directory changed"):
        validate_posting_index_structure(
            shard.postings_path,
            shard.posting_index_path,
            expected_shard_id=shard.shard_id,
            row_count=shard.row_count,
            feature_count=2,
            expected_posting_count=shard.posting_count,
        )

    assert (original_parent / "sentinel").read_bytes() == b"must-survive"
    assert displaced.exists()


def test_posting_pair_refuses_symlinked_final_entry(
    tmp_path: Path,
) -> None:
    group_file = write_group_file(
        [GroupRecord(1, 1, 1, 0, (0,))],
        tmp_path / "groups.bin",
    )
    built = build_shards(
        group_file.path,
        tmp_path / "posting-pair",
        feature_count=1,
        shard_target_bytes=1024,
        posting_sort_memory_bytes=64,
    )
    shard = built.shards[0]
    index_path = Path(shard.posting_index_path)
    external = tmp_path / "external-index.bin"
    original = index_path.read_bytes()
    external.write_bytes(original)
    index_path.unlink()
    index_path.symlink_to(external)

    with pytest.raises(StorageError, match="nonsymlinked regular file"):
        list(
            iter_feature_posting_block(
                shard.postings_path,
                index_path,
                0,
                1,
            )
        )

    assert external.read_bytes() == original
    assert index_path.is_symlink()


def _prepare_config(source: Path) -> dict:
    return {
        "schema_version": 1,
        "source": {
            "path": str(source),
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 0,
            "encoded_chunk_bytes": 512,
            "max_record_bytes": 512,
        },
        "resources": {
            "shard_target_bytes": 512,
            "active_data_buffer_bytes": 2048,
        },
    }


def test_prepare_run_is_restartable_and_returns_trainer_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("A▁B\nA▁B\n", encoding="utf-8", newline="")
    source_info = os.stat(source)
    source_bytes_read = 0
    original_read = encoding_module.os.read

    def track_source_reads(descriptor: int, size: int) -> bytes:
        nonlocal source_bytes_read
        data = original_read(descriptor, size)
        try:
            observed = os.fstat(descriptor)
        except OSError:
            return data
        if (
            observed.st_dev == source_info.st_dev
            and observed.st_ino == source_info.st_ino
        ):
            source_bytes_read += len(data)
        return data

    monkeypatch.setattr(encoding_module.os, "read", track_source_reads)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _prepare_config(source)
    identity = scan_source(source)
    source_bytes_read = 0
    first = prepare_run(
        config,
        run_dir,
        identity,
        {"python": "test", "byte_order": "little"},
        "implementation-test-digest",
    )
    assert source_bytes_read == 2 * source_info.st_size
    source_bytes_read = 0
    second = prepare_run(
        config,
        run_dir,
        identity,
        {"python": "test", "byte_order": "little"},
        "implementation-test-digest",
    )
    # A reused preparation verifies and hashes the published artifacts but
    # does not re-encode the source. Its only source pass is identity
    # validation.
    assert source_bytes_read == source_info.st_size
    assert {
        key: value for key, value in second.items() if key != "measurements"
    } == {
        key: value for key, value in first.items() if key != "measurements"
    }
    for result in (first, second):
        measurements = result["measurements"]
        assert measurements["schema_version"] == 1
        assert measurements["seconds"] > 0
        assert measurements["encoded_rows"] == 4
        assert measurements["feature_occurrences"] > 0
        assert measurements["bytes_read"] > 0
        assert measurements["bytes_written"] > 0
    assert len(first["final_manifest_hash"]) == 64
    assert first["feature_count"] > 0
    assert first["group_count"] > 0
    assert first["expanded_row_count"] > 0
    assert int(first["total_initial_mass"]) > 0
    assert Path(first["catalogue_path"]).is_file()
    assert first["shards"]
    for shard in first["shards"]:
        assert Path(shard["rows_path"]).is_file()
        assert Path(shard["postings_path"]).is_file()
        assert Path(shard["posting_index_path"]).is_file()
    assert set(first["manifests"]) == {
        "01-encoded", "02-conflicts", "03-catalogue", "04-groups", "05-shards"
    }


def test_prepare_rejects_tab_before_any_stage_publication(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_bytes(b"A\tB")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(SourceValidationError, match="TAB"):
        prepare_run(
            _prepare_config(source),
            run_dir,
            None,
            {"python": "test"},
            "digest",
        )
    assert not (run_dir / "prepared").exists()


def test_prepare_detects_mutated_immutable_stage(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("A▁B\n", encoding="utf-8", newline="")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _prepare_config(source)
    identity = scan_source(source)
    result = prepare_run(config, run_dir, identity, {}, "digest")
    rows_path = Path(result["shards"][0]["rows_path"])
    os.chmod(rows_path, 0o600)
    raw = rows_path.read_bytes()
    rows_path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(PreparationError, match="identity changed"):
        prepare_run(config, run_dir, identity, {}, "digest")


def test_prepare_reuse_rejects_symlinks_and_unmanifested_directories(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("A▁B\n", encoding="utf-8", newline="")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _prepare_config(source)
    identity = scan_source(source)
    result = prepare_run(config, run_dir, identity, {}, "digest")

    stage = run_dir / "prepared" / "05-shards"
    extra = stage / "unmanifested-empty"
    extra.mkdir()
    with pytest.raises(PreparationError, match="directories"):
        prepare_run(config, run_dir, identity, {}, "digest")
    extra.rmdir()

    rows_path = Path(result["shards"][0]["rows_path"])
    outside = tmp_path / "outside.bin"
    outside.write_bytes(rows_path.read_bytes())
    rows_path.unlink()
    rows_path.symlink_to(outside)
    with pytest.raises(PreparationError, match="safely open|symlink"):
        prepare_run(config, run_dir, identity, {}, "digest")


def test_prepare_stage_hash_reads_use_active_data_buffer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("A▁B\n", encoding="utf-8", newline="")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _prepare_config(source)
    config["resources"]["active_data_buffer_bytes"] = 513
    identity = scan_source(source)
    observed: list[int] = []
    original = prepare_module._digest_file

    def measured(path: Path, *, buffer_bytes: int) -> tuple[int, str]:
        observed.append(buffer_bytes)
        return original(path, buffer_bytes=buffer_bytes)

    monkeypatch.setattr(prepare_module, "_digest_file", measured)
    prepare_run(config, run_dir, identity, {}, "digest")

    assert observed
    assert set(observed) == {513}


def test_prepare_reuse_rejects_noncanonical_manifest_output_path(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text("A▁B\n", encoding="utf-8", newline="")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = _prepare_config(source)
    identity = scan_source(source)
    prepare_run(config, run_dir, identity, {}, "digest")

    manifest_path = run_dir / "prepared" / "05-shards" / "MANIFEST.json"
    mirror_path = run_dir / "manifests" / "05-shards.json"
    manifest = json.loads(manifest_path.read_bytes())
    original = manifest["outputs"][0]["path"]
    first, remainder = original.split("/", 1)
    manifest["outputs"][0]["path"] = f"{first}//{remainder}"
    raw = prepare_module._canonical_json_bytes(manifest)
    for path in (manifest_path, mirror_path):
        os.chmod(path, 0o600)
        path.write_bytes(raw)

    with pytest.raises(PreparationError, match="unsafe stage output path"):
        prepare_run(config, run_dir, identity, {}, "digest")
