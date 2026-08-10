from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct

import pytest

import budoux_pipeline.trainer_worker as trainer_worker
from budoux_pipeline.errors import ArtifactIntegrityError
from budoux_pipeline.storage import (
    GroupRecord,
    build_shards,
    iter_rows_with_weights,
    write_group_file,
)
from budoux_pipeline.trainer_worker import handle_task


F32 = struct.Struct("<f")


def _identity(path: Path) -> dict[str, int]:
    info = os.stat(path, follow_symlinks=False)
    return {
        "device": info.st_dev,
        "inode": info.st_ino,
        "size": info.st_size,
    }


@dataclass(frozen=True)
class _WorkerFixture:
    rows: Path
    postings: Path
    posting_index: Path
    weights: Path
    class_path: Path
    scratch: Path
    row_count: int
    identities: dict[str, dict[str, int]]


def _worker_fixture(tmp_path: Path) -> _WorkerFixture:
    groups = [
        GroupRecord(1, 1, 1, 0, (0,)),
        GroupRecord(-1, 1, 1, 1, (0,)),
    ]
    group_file = write_group_file(groups, tmp_path / "groups.bin")
    built = build_shards(
        group_file.path,
        tmp_path / "prepared",
        feature_count=1,
        shard_target_bytes=1024 * 1024,
        posting_sort_memory_bytes=1024,
    )
    assert len(built.shards) == 1
    shard = built.shards[0]
    rows = Path(shard.rows_path)
    postings = Path(shard.postings_path)
    posting_index = Path(shard.posting_index_path)
    weights = tmp_path / "weights.f32"
    weights.write_bytes(
        b"".join(
            struct.pack("<I", row.initial_weight_bits)
            for row in iter_rows_with_weights(rows)
        )
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return _WorkerFixture(
        rows,
        postings,
        posting_index,
        weights,
        tmp_path / "classes.u8",
        scratch,
        shard.row_count,
        {
            "rows": _identity(rows),
            "postings": _identity(postings),
            "posting_index": _identity(posting_index),
        },
    )


def _feature_payload(
    fixture: _WorkerFixture,
    output: Path,
) -> dict[str, object]:
    return {
        "rows_path": str(fixture.rows),
        "postings_path": str(fixture.postings),
        "posting_index_path": str(fixture.posting_index),
        "weights_path": str(fixture.weights),
        "weights_operational_identity": _identity(fixture.weights),
        "class_path": str(fixture.class_path),
        "row_count": fixture.row_count,
        "feature_start": 0,
        "feature_end": 1,
        "shard_buffer_bytes": fixture.row_count * 5,
        "output_path": str(output),
        "scratch_root": str(fixture.scratch),
        "operational_identities": fixture.identities,
    }


def test_worker_rejects_declared_prepared_identity_mismatch(
    tmp_path: Path,
) -> None:
    fixture = _worker_fixture(tmp_path)
    identities = {
        name: dict(identity)
        for name, identity in fixture.identities.items()
    }
    identities["rows"]["inode"] += 1
    with pytest.raises(ValueError, match="operational identity changed"):
        handle_task(
            "base",
            {
                "rows_path": str(fixture.rows),
                "weights_path": str(fixture.weights),
                "weights_operational_identity": _identity(
                    fixture.weights
                ),
                "row_count": fixture.row_count,
                "operational_identities": identities,
            },
        )


def test_worker_rejects_symlinked_current_weight(
    tmp_path: Path,
) -> None:
    fixture = _worker_fixture(tmp_path)
    link = tmp_path / "weight-link.f32"
    link.symlink_to(fixture.weights)
    with pytest.raises(ArtifactIntegrityError):
        handle_task(
            "base",
            {
                "rows_path": str(fixture.rows),
                "weights_path": str(link),
                "weights_operational_identity": _identity(
                    fixture.weights
                ),
                "row_count": fixture.row_count,
                "operational_identities": fixture.identities,
            },
        )


def test_feature_sidecar_is_validated_once_then_identity_pinned(
    tmp_path: Path,
) -> None:
    fixture = _worker_fixture(tmp_path)
    first = handle_task(
        "feature_block",
        _feature_payload(fixture, fixture.scratch / "first.f32"),
    )
    assert first["class_sidecar_bytes_read"] == os.stat(
        fixture.rows
    ).st_size
    assert first["class_sidecar_bytes_written"] == fixture.row_count
    assert first["class_operational_identity"] == _identity(
        fixture.class_path
    )

    second_payload = _feature_payload(
        fixture,
        fixture.scratch / "second.f32",
    )
    second_payload["class_operational_identity"] = first[
        "class_operational_identity"
    ]
    second = handle_task("feature_block", second_payload)
    assert second["class_sidecar_bytes_read"] == 0
    assert second["class_sidecar_bytes_written"] == 0
    assert second["class_operational_identity"] == first[
        "class_operational_identity"
    ]


def test_feature_reduction_accepts_non_power_of_two_chunk_bound(
    tmp_path: Path,
) -> None:
    groups = [
        GroupRecord(
            1 if index % 2 == 0 else -1,
            1,
            1,
            index,
            (0,),
        )
        for index in range(5)
    ]
    group_file = write_group_file(groups, tmp_path / "groups.bin")
    shard = build_shards(
        group_file.path,
        tmp_path / "prepared",
        feature_count=1,
        shard_target_bytes=1024 * 1024,
        posting_sort_memory_bytes=1024,
    ).shards[0]
    rows = Path(shard.rows_path)
    weights = tmp_path / "weights.f32"
    weights.write_bytes(
        b"".join(
            struct.pack("<I", row.initial_weight_bits)
            for row in iter_rows_with_weights(rows)
        )
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    result = handle_task(
        "feature_block",
        {
            "rows_path": shard.rows_path,
            "postings_path": shard.postings_path,
            "posting_index_path": shard.posting_index_path,
            "weights_path": str(weights),
            "class_path": str(tmp_path / "classes.u8"),
            "row_count": shard.row_count,
            "feature_start": 0,
            "feature_end": 1,
            "shard_buffer_bytes": 0,
            "output_path": str(scratch / "contribution.f32"),
            "scratch_root": str(scratch),
            "buffer_chunk_values": 6,
        },
    )
    assert result["size_bytes"] == F32.size
    assert result["posting_reads"] == 5


def test_feature_rejects_precreated_wrong_or_symlinked_sidecar(
    tmp_path: Path,
) -> None:
    fixture = _worker_fixture(tmp_path)
    fixture.class_path.write_bytes(b"\x00" * fixture.row_count)
    with pytest.raises(ValueError, match="disagrees with prepared rows"):
        handle_task(
            "feature_block",
            _feature_payload(fixture, fixture.scratch / "wrong.f32"),
        )

    fixture.class_path.unlink()
    external = tmp_path / "external-classes.u8"
    external.write_bytes(b"\x01\x00")
    fixture.class_path.symlink_to(external)
    with pytest.raises(ValueError, match="unsafe"):
        handle_task(
            "feature_block",
            _feature_payload(fixture, fixture.scratch / "symlink.f32"),
        )
    assert external.read_bytes() == b"\x01\x00"


def test_feature_rejects_class_sidecar_path_swap_mid_operation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _worker_fixture(tmp_path)
    first = handle_task(
        "feature_block",
        _feature_payload(fixture, fixture.scratch / "first.f32"),
    )
    original = tmp_path / "classes-original.u8"
    sidecar_bytes = fixture.class_path.read_bytes()
    real_postings = trainer_worker.iter_feature_posting_block
    swapped = False

    def swap_then_iterate(*args, **kwargs):
        nonlocal swapped
        if not swapped:
            fixture.class_path.rename(original)
            fixture.class_path.write_bytes(sidecar_bytes)
            swapped = True
        yield from real_postings(*args, **kwargs)

    monkeypatch.setattr(
        trainer_worker,
        "iter_feature_posting_block",
        swap_then_iterate,
    )
    payload = _feature_payload(
        fixture,
        fixture.scratch / "second.f32",
    )
    payload["class_operational_identity"] = first[
        "class_operational_identity"
    ]
    payload["shard_buffer_bytes"] = 0
    with pytest.raises(
        ArtifactIntegrityError,
        match="changed while it was open",
    ):
        handle_task("feature_block", payload)


def test_normalize_rejects_staged_path_swap_mid_operation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    staged = tmp_path / "staged.f32"
    staged.write_bytes(F32.pack(0.25) + F32.pack(0.75))
    staged_identity = _identity(staged)
    backup = tmp_path / "staged-original.f32"
    real_normalize = trainer_worker.normalize_updated_weight_chunk
    swapped = False

    def swap_then_normalize(values, normalization):
        nonlocal swapped
        if not swapped:
            staged.rename(backup)
            staged.write_bytes(F32.pack(0.5) + F32.pack(0.5))
            swapped = True
        return real_normalize(values, normalization)

    monkeypatch.setattr(
        trainer_worker,
        "normalize_updated_weight_chunk",
        swap_then_normalize,
    )
    with pytest.raises(
        ArtifactIntegrityError,
        match="changed while it was open",
    ):
        handle_task(
            "normalize",
            {
                "staged_path": str(staged),
                "staged_operational_identity": staged_identity,
                "row_count": 2,
                "normalization_factor_f32_le": F32.pack(1.0).hex(),
                "buffer_chunk_values": 1,
                "output_path": str(scratch / "published.f32"),
                "scratch_root": str(scratch),
            },
        )


def test_worker_output_swap_never_writes_through_attacker_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    staged = tmp_path / "staged.f32"
    staged.write_bytes(F32.pack(0.25) + F32.pack(0.75))
    output = scratch / "published.f32"
    external = tmp_path / "external.txt"
    external.write_bytes(b"do-not-touch")
    real_write = trainer_worker._write_f32
    swapped = False

    def write_then_swap(stream, value, digest=None):
        nonlocal swapped
        written = real_write(stream, value, digest)
        if not swapped:
            output.unlink()
            output.symlink_to(external)
            swapped = True
        return written

    monkeypatch.setattr(trainer_worker, "_write_f32", write_then_swap)
    with pytest.raises(
        ArtifactIntegrityError,
        match="changed while it was open",
    ):
        handle_task(
            "normalize",
            {
                "staged_path": str(staged),
                "staged_operational_identity": _identity(staged),
                "row_count": 2,
                "normalization_factor_f32_le": F32.pack(1.0).hex(),
                "buffer_chunk_values": 1,
                "output_path": str(output),
                "scratch_root": str(scratch),
            },
        )
    assert external.read_bytes() == b"do-not-touch"


def test_worker_output_rejects_replaced_round_root_before_creation(
    tmp_path: Path,
) -> None:
    scratch = tmp_path / "round"
    output_parent = scratch / "weights"
    output_parent.mkdir(parents=True)
    scratch_info = scratch.stat()
    parent_info = output_parent.stat()
    staged = tmp_path / "staged.f32"
    staged.write_bytes(F32.pack(0.25) + F32.pack(0.75))

    displaced = tmp_path / "round-displaced"
    scratch.rename(displaced)
    counterfeit_parent = scratch / "weights"
    counterfeit_parent.mkdir(parents=True)
    (counterfeit_parent / "sentinel").write_bytes(b"preserve")

    with pytest.raises(
        ValueError,
        match="scratch root operational identity changed",
    ):
        handle_task(
            "normalize",
            {
                "staged_path": str(staged),
                "staged_operational_identity": _identity(staged),
                "row_count": 2,
                "normalization_factor_f32_le": F32.pack(1.0).hex(),
                "output_path": str(
                    counterfeit_parent / "published.f32"
                ),
                "scratch_root": str(scratch),
                "scratch_root_operational_identity": {
                    "device": scratch_info.st_dev,
                    "inode": scratch_info.st_ino,
                },
                "output_parent_operational_identity": {
                    "device": parent_info.st_dev,
                    "inode": parent_info.st_ino,
                },
            },
        )
    assert list(counterfeit_parent.iterdir()) == [
        counterfeit_parent / "sentinel"
    ]
