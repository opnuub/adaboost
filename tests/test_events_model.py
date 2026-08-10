from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
from urllib.parse import unquote, urlparse

import pytest

import budoux_pipeline.events as events_module
import budoux_pipeline.model as model_module
from budoux_pipeline.events import (
    EventIntegrityError,
    EventLog,
    ReplayScoreTable,
    ZERO_HASH,
    canonical_event_frame,
    canonical_event_payload,
    frame_sha256,
    make_event_payload,
    parse_event_frame,
    replay_scores,
)
from budoux_pipeline.model import (
    ModelBuildError,
    build_model_from_weight_lines,
    build_weights_and_model,
    legacy_model_event_line,
)
from budoux_pipeline.numerics import f32_add, f32_hex_le


def event_payload(
    round_number: int,
    feature_id: int,
    score: float,
    *,
    previous: str = ZERO_HASH,
    polarity: bool = True,
) -> dict[str, object]:
    return make_event_payload(
        previous_frame_sha256=previous,
        round_number=round_number,
        selected_feature_id=feature_id,
        polarity=polarity,
        score=score,
        weighted_error=0.25,
        normalization_factor=1.5,
    )


def test_raw_f32_score_hex_is_little_endian() -> None:
    assert f32_hex_le(1.0) == "0000803f"
    assert f32_hex_le(-2.5) == "000020c0"


def test_canonical_frame_exact_shape_and_parse() -> None:
    payload = event_payload(1, 7, -2.5)
    payload_bytes = canonical_event_payload(payload)
    frame = canonical_event_frame(payload)
    assert frame[:8] == f"{len(payload_bytes):08x}".encode("ascii")
    assert frame[8:9] == b"\t"
    assert frame.endswith(b"\n")
    assert (
        frame[-65:-1].decode("ascii")
        == hashlib.sha256(payload_bytes).hexdigest()
    )
    assert payload_bytes == json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    parsed = parse_event_frame(frame, expected_previous_hash=ZERO_HASH)
    assert parsed.payload == payload
    assert parsed.frame_hash == hashlib.sha256(frame).hexdigest()
    assert parsed.end_offset == len(frame)


def test_frame_parser_rejects_noncanonical_or_corrupt_bytes() -> None:
    frame = canonical_event_frame(event_payload(1, 0, 1.0))
    corrupt_hash = frame[:-66] + b"0" + frame[-65:]
    with pytest.raises(EventIntegrityError):
        parse_event_frame(corrupt_hash)
    uppercase_header = b"0000000A" + frame[8:]
    with pytest.raises(EventIntegrityError):
        parse_event_frame(uppercase_header)
    with pytest.raises(EventIntegrityError):
        parse_event_frame(frame[:-1])


def test_event_log_append_verify_offsets_chain_and_truncate(
    tmp_path: Path,
) -> None:
    path = tmp_path / "events.log"
    log = EventLog(path)
    first_state = log.append(event_payload(1, 3, 0.25))
    second_payload = event_payload(
        2, 5, -0.5, previous=first_state.last_hash, polarity=False
    )
    second_state = log.append(second_payload)
    third_payload = event_payload(
        3, 3, 0.125, previous=second_state.last_hash
    )
    final_state = log.append(third_payload)
    uninterrupted = path.read_bytes()

    assert final_state.offset == len(uninterrupted)
    assert final_state.count == 3
    assert EventLog(path).verify() == final_state
    assert [payload["round"] for payload in log.iter_payloads()] == [1, 2, 3]

    truncated = log.truncate(second_state.offset)
    assert truncated == second_state
    assert path.read_bytes() == uninterrupted[: second_state.offset]
    resumed = log.append(third_payload)
    assert resumed == final_state
    assert path.read_bytes() == uninterrupted


def test_event_log_rejects_fork_and_nonboundary_truncate(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "events.log")
    state = log.append(event_payload(1, 0, 1.0))
    with pytest.raises(EventIntegrityError):
        log.append(event_payload(2, 0, 1.0, previous=ZERO_HASH))
    with pytest.raises(EventIntegrityError):
        log.truncate(state.offset - 1)


def test_event_log_detects_payload_tampering(tmp_path: Path) -> None:
    path = tmp_path / "events.log"
    EventLog(path).append(event_payload(1, 0, 1.0))
    data = bytearray(path.read_bytes())
    payload_start = 9
    data[payload_start + 5] ^= 1
    path.write_bytes(data)
    with pytest.raises(EventIntegrityError):
        EventLog(path).verify()


def test_verified_event_log_rejects_same_size_inode_replacement(
    tmp_path: Path,
) -> None:
    path = tmp_path / "events.log"
    log = EventLog(path)
    first = log.append(event_payload(1, 0, 1.0))
    committed = path.read_bytes()
    replacement = tmp_path / "replacement.log"
    replacement.write_bytes(committed)
    os.replace(replacement, path)

    with pytest.raises(EventIntegrityError, match="changed"):
        log.append(
            event_payload(
                2,
                1,
                0.5,
                previous=first.last_hash,
            )
        )
    assert path.read_bytes() == committed


def test_event_truncate_preserves_replaced_ancestor_counterfeit(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "event-parent"
    parent.mkdir()
    path = parent / "events.log"
    log = EventLog(path)
    first = log.append(event_payload(1, 0, 1.0))
    second = log.append(
        event_payload(2, 1, 0.5, previous=first.last_hash)
    )
    committed = path.read_bytes()

    displaced = tmp_path / "event-parent-displaced"
    parent.rename(displaced)
    parent.mkdir()
    counterfeit = parent / path.name
    counterfeit.write_bytes(committed)

    with pytest.raises(EventIntegrityError, match="changed"):
        log.truncate(first.offset)
    assert counterfeit.read_bytes() == committed
    assert (displaced / path.name).stat().st_size == second.offset


def test_disk_backed_replay_adds_each_raw_event_in_float32(
    tmp_path: Path,
) -> None:
    first = event_payload(1, 4, 1e20)
    first_hash = frame_sha256(first)
    second = event_payload(2, 4, 1.0, previous=first_hash)
    second_hash = frame_sha256(second)
    third = event_payload(3, 4, -1e20, previous=second_hash)
    table = replay_scores([first, second, third], tmp_path / "scores.sqlite")
    try:
        expected = f32_add(f32_add(1e20, 1.0), -1e20)
        assert table.get(4) == expected
        assert list(table.iter_scores()) == [(4, expected)]
    finally:
        table.close()


def test_score_table_growth_reopens_with_exact_sparse_values(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scores.table"
    with ReplayScoreTable(path, create=True) as table:
        for feature_id in range(100):
            assert table.add(feature_id, feature_id / 8.0) == f32_add(
                0.0,
                feature_id / 8.0,
            )
    with ReplayScoreTable(path) as table:
        assert table.get(0) == 0.0
        assert table.get(99) == f32_add(0.0, 99 / 8.0)
        assert [item[0] for item in table.iter_scores()] == list(
            range(100)
        )


def test_score_table_rejects_replaced_name_without_touching_counterfeit(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scores.table"
    table = ReplayScoreTable(path, create=True)
    table.add(1, 0.25)
    displaced = tmp_path / "scores-displaced.table"
    path.rename(displaced)
    sentinel = b"external-sentinel"
    path.write_bytes(sentinel)
    try:
        with pytest.raises(EventIntegrityError, match="path changed"):
            table.add(2, 0.5)
    finally:
        table.close()
    assert path.read_bytes() == sentinel
    with ReplayScoreTable(displaced) as retained:
        assert list(retained.iter_scores()) == [(1, f32_add(0.0, 0.25))]


def test_score_table_create_refuses_symlink_without_mutating_target(
    tmp_path: Path,
) -> None:
    external = tmp_path / "external"
    external.write_bytes(b"preserve")
    path = tmp_path / "scores.table"
    path.symlink_to(external)
    with pytest.raises(FileExistsError):
        ReplayScoreTable(path, create=True)
    assert external.read_bytes() == b"preserve"


def test_score_table_close_attempts_file_and_parent_after_first_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = ReplayScoreTable(tmp_path / "scores.table", create=True)
    file_fd = table._fd
    parent_fd = table._parent_fd
    assert file_fd is not None
    assert parent_fd is not None
    real_close = os.close
    attempted: list[int] = []

    def fail_after_closing_file(descriptor: int) -> None:
        attempted.append(descriptor)
        real_close(descriptor)
        if descriptor == file_fd:
            raise OSError("injected score file close failure")

    monkeypatch.setattr(events_module.os, "close", fail_after_closing_file)

    with pytest.raises(OSError, match="score file close failure"):
        table.close()

    assert attempted == [file_fd, parent_fd]
    assert table._fd is None
    assert table._parent_fd is None


def test_score_table_constructor_preserves_primary_when_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_close = os.close
    attempted: list[int] = []
    cleanup_started = False

    def fail_binding(_self: ReplayScoreTable) -> None:
        nonlocal cleanup_started
        cleanup_started = True
        raise EventIntegrityError("injected constructor binding failure")

    def fail_first_close_after_closing(descriptor: int) -> None:
        if not cleanup_started:
            real_close(descriptor)
            return
        attempted.append(descriptor)
        real_close(descriptor)
        if len(attempted) == 1:
            raise OSError("injected constructor close failure")

    monkeypatch.setattr(ReplayScoreTable, "_verify_binding", fail_binding)
    monkeypatch.setattr(
        events_module.os,
        "close",
        fail_first_close_after_closing,
    )

    with pytest.raises(
        EventIntegrityError,
        match="constructor binding failure",
    ) as captured:
        ReplayScoreTable(tmp_path / "scores.table", create=True)

    assert len(attempted) == 2
    assert any(
        "constructor cleanup also failed" in note
        for note in getattr(captured.value, "__notes__", ())
    )


def test_score_replay_preserves_primary_when_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_close = ReplayScoreTable.close

    def broken_payloads():
        raise EventIntegrityError("injected score replay failure")
        yield {}

    def close_then_fail(table: ReplayScoreTable) -> None:
        real_close(table)
        raise OSError("injected score replay close failure")

    monkeypatch.setattr(ReplayScoreTable, "close", close_then_fail)

    with pytest.raises(
        EventIntegrityError,
        match="score replay failure",
    ) as captured:
        events_module.replay_scores(
            broken_payloads(),
            tmp_path / "scores.table",
        )

    assert any(
        "score replay cleanup also failed" in note
        for note in getattr(captured.value, "__notes__", ())
    )


def test_legacy_line_is_six_decimal_and_model_splits_first_colon() -> None:
    line = legacy_model_event_line("UW1:a:b", 0.1234567)
    assert line == "UW1:a:b\t0.123457\n"
    assert build_model_from_weight_lines([line], 1000) == (
        b'{"UW1":{"a:b":123}}'
    )


def test_model_aggregates_formatted_events_not_raw_scores(tmp_path: Path) -> None:
    # Each raw score rounds to 0.000500.  Two formatted events scale to 1,
    # while summing the raw binary32 scores first would truncate to zero.
    raw_score = struct.unpack("<f", struct.pack("<f", 0.0004996))[0]
    first = event_payload(1, 0, raw_score)
    first_hash = frame_sha256(first)
    second = event_payload(2, 0, raw_score, previous=first_hash)
    weights_path = tmp_path / "weights.txt"
    model_path = tmp_path / "model.json"

    result = build_weights_and_model(
        [first, second],
        {0: "UW1:x"},
        1000,
        weights_path,
        model_path,
    )
    assert weights_path.read_bytes() == b"UW1:x\t0.000500\nUW1:x\t0.000500\n"
    assert model_path.read_bytes() == b'{"UW1":{"x":1}}'
    assert int((raw_score + raw_score) * 1000) == 0
    assert result.event_count == 2
    assert result.retained_value_count == 1
    assert result.weights_sha256 == hashlib.sha256(
        weights_path.read_bytes()
    ).hexdigest()
    assert result.model_sha256 == hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()


def test_model_preserves_first_occurrence_order_and_omits_zero() -> None:
    lines = [
        "BW2:z\t0.001000\n",
        "UW1:a\t0.002000\n",
        "BW2:y\t-0.001000\n",
        "UW1:zero\t0.000499\n",
    ]
    assert build_model_from_weight_lines(lines, 1000) == (
        b'{"BW2":{"z":1,"y":-1},"UW1":{"a":2}}'
    )


def test_model_publication_is_idempotent_only_for_exact_bytes(
    tmp_path: Path,
) -> None:
    payload = event_payload(1, 0, 0.25)
    weights = tmp_path / "weights.txt"
    model = tmp_path / "model.json"
    first = build_weights_and_model(
        [payload],
        {0: "UW1:x"},
        1000,
        weights,
        model,
    )
    second = build_weights_and_model(
        [payload],
        {0: "UW1:x"},
        1000,
        weights,
        model,
    )
    assert second == first
    assert not list(tmp_path.glob(".model-aggregate-*"))
    assert not list(tmp_path.glob(".*.tmp-*"))


def test_model_rejects_symlink_destination_without_touching_sentinel(
    tmp_path: Path,
) -> None:
    sentinel = tmp_path / "counterfeit.txt"
    sentinel.write_bytes(b"counterfeit-sentinel")
    weights = tmp_path / "weights.txt"
    weights.symlink_to(sentinel)
    model = tmp_path / "model.json"
    with pytest.raises(
        ModelBuildError,
        match="nonsymlinked regular file",
    ):
        build_weights_and_model(
            [event_payload(1, 0, 0.25)],
            {0: "UW1:x"},
            1000,
            weights,
            model,
        )
    assert weights.is_symlink()
    assert sentinel.read_bytes() == b"counterfeit-sentinel"
    assert not model.exists()


def test_swapped_temporary_is_never_published_or_unlinked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = tmp_path / "counterfeit.txt"
    sentinel.write_bytes(b"counterfeit-sentinel")
    real_publish = model_module._publish_or_accept_exact
    attacked_name: str | None = None

    def swap_before_publish(temporary, destination, *, description):
        nonlocal attacked_name
        if description == "weights file" and attacked_name is None:
            attacked_name = temporary.active_name
            os.unlink(attacked_name, dir_fd=temporary.parent.fd)
            os.symlink(
                sentinel,
                attacked_name,
                dir_fd=temporary.parent.fd,
            )
        return real_publish(
            temporary,
            destination,
            description=description,
        )

    monkeypatch.setattr(
        model_module,
        "_publish_or_accept_exact",
        swap_before_publish,
    )
    with pytest.raises(Exception, match="changed while it was open"):
        build_weights_and_model(
            [event_payload(1, 0, 0.25)],
            {0: "UW1:x"},
            1000,
            tmp_path / "weights.txt",
            tmp_path / "model.json",
        )
    assert attacked_name is not None
    counterfeit = tmp_path / attacked_name
    assert counterfeit.is_symlink()
    assert sentinel.read_bytes() == b"counterfeit-sentinel"
    assert not (tmp_path / "weights.txt").exists()
    assert not (tmp_path / "model.json").exists()


def test_parent_swap_cannot_redirect_model_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    original = tmp_path / "original-output"
    real_publish = model_module._publish_or_accept_exact
    swapped = False

    def swap_parent(temporary, destination, *, description):
        nonlocal swapped
        if not swapped:
            output.rename(original)
            output.mkdir()
            (output / "weights.txt").write_bytes(
                b"counterfeit-sentinel"
            )
            swapped = True
        return real_publish(
            temporary,
            destination,
            description=description,
        )

    monkeypatch.setattr(
        model_module,
        "_publish_or_accept_exact",
        swap_parent,
    )
    with pytest.raises(Exception):
        build_weights_and_model(
            [event_payload(1, 0, 0.25)],
            {0: "UW1:x"},
            1000,
            output / "weights.txt",
            output / "model.json",
        )
    assert (output / "weights.txt").read_bytes() == (
        b"counterfeit-sentinel"
    )
    assert not (output / "model.json").exists()
    assert not list(original.glob(".*.tmp-*"))


def test_aggregate_database_swap_is_detected_before_sql_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = tmp_path / "counterfeit.sqlite"
    sentinel.write_bytes(b"counterfeit-sentinel")
    real_connect = model_module.sqlite3.connect
    attacked_path: Path | None = None

    def swap_database(database, *args, **kwargs):
        nonlocal attacked_path
        parsed = urlparse(str(database))
        attacked_path = Path(unquote(parsed.path))
        attacked_path.rename(
            attacked_path.with_name("aggregate-original.sqlite")
        )
        attacked_path.symlink_to(sentinel)
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(
        model_module.sqlite3,
        "connect",
        swap_database,
    )
    with pytest.raises(Exception):
        build_weights_and_model(
            [event_payload(1, 0, 0.25)],
            {0: "UW1:x"},
            1000,
            tmp_path / "weights.txt",
            tmp_path / "model.json",
        )
    assert attacked_path is not None
    assert attacked_path.is_symlink()
    assert sentinel.read_bytes() == b"counterfeit-sentinel"
    assert not (tmp_path / "weights.txt").exists()
    assert not (tmp_path / "model.json").exists()


def test_aggregate_workspace_ancestor_swap_cannot_redirect_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = tmp_path / "counterfeit.sqlite"
    sentinel.write_bytes(b"counterfeit-sentinel")
    real_connect = model_module.sqlite3.connect
    counterfeit_database: Path | None = None

    def swap_workspace(database, *args, **kwargs):
        nonlocal counterfeit_database
        parsed = urlparse(str(database))
        database_path = Path(unquote(parsed.path))
        workspace = database_path.parent
        workspace.rename(
            workspace.with_name(workspace.name + "-original")
        )
        workspace.mkdir()
        counterfeit_database = workspace / database_path.name
        counterfeit_database.symlink_to(sentinel)
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(
        model_module.sqlite3,
        "connect",
        swap_workspace,
    )
    with pytest.raises(Exception):
        build_weights_and_model(
            [event_payload(1, 0, 0.25)],
            {0: "UW1:x"},
            1000,
            tmp_path / "weights.txt",
            tmp_path / "model.json",
        )
    assert counterfeit_database is not None
    assert counterfeit_database.is_symlink()
    assert sentinel.read_bytes() == b"counterfeit-sentinel"
    assert not (tmp_path / "weights.txt").exists()
    assert not (tmp_path / "model.json").exists()


def test_second_destination_race_rolls_back_exact_first_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_publish = model_module._publish_or_accept_exact
    publication_count = 0
    model = tmp_path / "model.json"

    def race_second_destination(
        temporary,
        destination,
        *,
        description,
    ):
        nonlocal publication_count
        publication_count += 1
        if publication_count == 2:
            model.write_bytes(b"counterfeit-sentinel")
        return real_publish(
            temporary,
            destination,
            description=description,
        )

    monkeypatch.setattr(
        model_module,
        "_publish_or_accept_exact",
        race_second_destination,
    )
    weights = tmp_path / "weights.txt"
    with pytest.raises(
        ModelBuildError,
        match="disagrees with rebuilt bytes",
    ):
        build_weights_and_model(
            [event_payload(1, 0, 0.25)],
            {0: "UW1:x"},
            1000,
            weights,
            model,
        )
    assert not weights.exists()
    assert model.read_bytes() == b"counterfeit-sentinel"
