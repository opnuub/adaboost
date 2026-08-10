from __future__ import annotations

import ast
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
import struct
import sys
from typing import Any, BinaryIO

import numpy as np
import pytest

from budoux_pipeline.encoding import encode_to_chunks
from budoux_pipeline.external import (
    _legacy_training_features,
    build_feature_catalogue,
    resolve_conflicts,
)
from budoux_pipeline.model import (
    build_model_from_weight_lines,
    legacy_model_event_line,
)
from budoux_pipeline.numerics import compat_initial_weights, compat_update
from budoux_pipeline.records import ChunkInfo, iter_records
from budoux_pipeline.storage import iter_catalogue
from generator import exact_shadow_config, generate_source
from oracle_adapter import (
    EXPECTED_SMOKE,
    ORACLE_ROOT,
    PINNED_COMMIT,
    PROJECT_ROOT,
    run_exact_shadow,
    run_smoke,
)


README_SOURCE = PROJECT_ROOT / "tests" / "fixtures" / "readme_smoke_source.txt"
README_SOURCE_SHA256 = (
    "47a9de04dd8921f36a8b1f1d12655411804e3f225436db8f347dd4084740f2f5"
)
EXACT_SHADOW_ROUNDS = 500
FEATURE_THRESHOLD = 0
MAX_RECORD_BYTES = 1 << 20
CHUNK_TARGET_BYTES = 4 << 20
SORT_MEMORY_BYTES = 4 << 20


@dataclass(frozen=True)
class CandidateFixture:
    encoded_bytes: bytes
    cleaned_bytes: bytes
    features: tuple[str, ...]
    feature_ids: np.ndarray
    x_rows: np.ndarray
    x_cols: np.ndarray
    labels: np.ndarray
    initial_weights: Any
    zero_feature_scores: np.ndarray


def _chunk_bytes(chunks: tuple[ChunkInfo, ...]) -> bytes:
    return b"".join(Path(chunk.path).read_bytes() for chunk in chunks)


def _candidate_fixture(source: Path, root: Path) -> CandidateFixture:
    """Build the bounded candidate state without consuming oracle output."""

    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    scratch = root / "scratch"
    scratch.mkdir(mode=0o700)
    encoded = encode_to_chunks(
        source,
        root / "encoded",
        label_scale=1,
        encoded_chunk_bytes=CHUNK_TARGET_BYTES,
        max_record_bytes=MAX_RECORD_BYTES,
        scratch_dir=scratch,
        raw_chunk_bytes=113,
        pending_memory_bytes=257,
    )
    encoded_paths = tuple(Path(chunk.path) for chunk in encoded.chunks)
    conflicts = resolve_conflicts(
        encoded_paths,
        root / "cleaned",
        threshold=1.0,
        chunk_target_bytes=CHUNK_TARGET_BYTES,
        max_record_bytes=MAX_RECORD_BYTES,
        scratch_dir=scratch,
        sort_memory_bytes=SORT_MEMORY_BYTES,
    )
    cleaned_paths = tuple(Path(chunk.path) for chunk in conflicts.chunks)
    catalogue_path = root / "catalogue.bin"
    catalogue = build_feature_catalogue(
        cleaned_paths,
        catalogue_path,
        feature_threshold=FEATURE_THRESHOLD,
        max_record_bytes=MAX_RECORD_BYTES,
        scratch_dir=scratch,
        sort_memory_bytes=SORT_MEMORY_BYTES,
    )
    entries = tuple(iter_catalogue(catalogue_path))
    assert catalogue.retained_features == len(entries)
    assert tuple(entry.feature_id for entry in entries) == tuple(
        range(len(entries))
    )
    features = tuple(entry.feature for entry in entries)
    feature_index = {
        feature: feature_id for feature_id, feature in enumerate(features)
    }

    rows: list[int] = []
    columns: list[int] = []
    labels: list[int] = []
    for envelope in iter_records(cleaned_paths, MAX_RECORD_BYTES):
        labels.append(envelope.record.label)
        for feature in _legacy_training_features(envelope.raw):
            feature_id = feature_index.get(feature)
            if feature_id is not None:
                rows.append(envelope.ordinal)
                columns.append(feature_id)

    x_rows = np.asarray(rows, dtype=np.uint32)
    x_cols = np.asarray(columns, dtype=np.uint32)
    signed_labels = np.asarray(labels, dtype=np.int32)
    initial_weights = compat_initial_weights(signed_labels)
    zero_scores = np.zeros(len(features), dtype=np.float32)
    return CandidateFixture(
        encoded_bytes=_chunk_bytes(encoded.chunks),
        cleaned_bytes=_chunk_bytes(conflicts.chunks),
        features=features,
        feature_ids=np.asarray(
            tuple(entry.feature_id for entry in entries), dtype=np.uint32
        ),
        x_rows=x_rows,
        x_cols=x_cols,
        labels=signed_labels,
        initial_weights=initial_weights,
        zero_feature_scores=zero_scores,
    )


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _artifact_path(report: dict[str, Any], relative: str) -> Path:
    artifact = report["artifacts"][relative]
    path = Path(artifact["path"]).resolve(strict=True)
    assert stat.S_ISREG(os.lstat(path).st_mode)
    assert not path.is_symlink()
    assert os.stat(path).st_mode & 0o222 == 0
    assert path.stat().st_size == artifact["size_bytes"]
    assert _sha256_file(path) == artifact["sha256"]
    return path


def _read_exact(
    stream: BinaryIO, size: int, *, round_number: int, field: str
) -> bytes:
    raw = stream.read(size)
    assert len(raw) == size, (
        f"oracle {field} trace ended during round {round_number}"
    )
    return raw


def _as_raw_f32_vector(value: Any, expected_length: int) -> bytes:
    array = np.asarray(value)
    assert array.dtype == np.dtype("float32")
    assert array.shape == (expected_length,)
    return array.tobytes(order="C")


def _score_bytes(score: float) -> bytes:
    return struct.pack("<f", score)


def _polarity_byte(raw_score: bytes) -> bytes:
    score_bits = struct.unpack("<I", raw_score)[0]
    return bytes([(score_bits >> 31) == 0])


def test_candidate_callables_have_new_tree_provenance_and_no_oracle_imports() -> None:
    candidate_root = (PROJECT_ROOT / "budoux_pipeline").resolve(strict=True)
    callables = (
        encode_to_chunks,
        resolve_conflicts,
        build_feature_catalogue,
        _legacy_training_features,
        iter_records,
        iter_catalogue,
        compat_initial_weights,
        compat_update,
        legacy_model_event_line,
        build_model_from_weight_lines,
    )
    for candidate in callables:
        module = inspect.getmodule(candidate)
        source = inspect.getsourcefile(candidate)
        assert module is not None
        assert module.__name__.startswith("budoux_pipeline.")
        assert source is not None
        source_path = Path(source).resolve(strict=True)
        assert source_path.is_relative_to(candidate_root)
        assert not source_path.is_relative_to(ORACLE_ROOT.resolve(strict=True))

    explicit_interop_modules = frozenset(
        {
            "cjk_conformance.py",
            "cjk_demo.py",
            "cjk_demo_cli.py",
            "cjk_demo_workflow.py",
        }
    )
    for source_path in sorted(candidate_root.glob("*.py")):
        permits_explicit_budoux_literals = source_path.name in explicit_interop_modules
        source_text = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source_text, source_path.name)
        for node in ast.walk(tree):
            imported: tuple[str, ...] = ()
            if isinstance(node, ast.Import):
                imported = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported = (node.module or "",)
            assert all(name.split(".", 1)[0] != "budoux" for name in imported), (
                f"production module imports the adjacent oracle: {source_path}"
            )
            if (
                not permits_explicit_budoux_literals
                and isinstance(node, ast.Constant)
                and isinstance(node.value, str)
            ):
                assert node.value != "budoux"
                assert not node.value.startswith("budoux.")
                assert str(ORACLE_ROOT.resolve(strict=True)) not in node.value
                assert "../budoux" not in node.value

    loaded_oracle_modules = []
    oracle_root = ORACLE_ROOT.resolve(strict=True)
    for name, module in tuple(sys.modules.items()):
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        try:
            resolved = Path(module_file).resolve(strict=True)
        except (FileNotFoundError, OSError):
            continue
        if resolved.is_relative_to(oracle_root):
            loaded_oracle_modules.append(name)
    assert loaded_oracle_modules == []
    assert all(
        not Path(entry).resolve().is_relative_to(oracle_root)
        for entry in sys.path
        if entry
    )


def test_readme_smoke_runs_actual_four_script_oracle_hashes(
    demo_workspace: Path,
) -> None:
    source_raw = README_SOURCE.read_bytes()
    assert hashlib.sha256(source_raw).hexdigest() == README_SOURCE_SHA256
    report = run_smoke(README_SOURCE, demo_workspace / "oracle-readme-smoke")
    assert report["oracle_commit"] == PINNED_COMMIT
    assert report["encoded_records"] == 146
    assert set(report["outputs"]) == set(EXPECTED_SMOKE)
    for name, expected_hash in EXPECTED_SMOKE.items():
        output = report["outputs"][name]
        assert output["sha256"] == expected_hash
        path = Path(output["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash
        assert path.stat().st_mode & 0o222 == 0


def _assert_exact_shadow_matches_oracle(
    demo_workspace: Path,
    *,
    prefix: bool,
    rounds: int,
) -> None:
    profile = "exact-shadow-prefix" if prefix else "exact-shadow"
    source = demo_workspace / f"{profile}-source.txt"
    generation = generate_source(source, exact_shadow_config(prefix=prefix))
    assert generation["generated_boundaries"] == (2_000 if prefix else 5_000)

    # Candidate preprocessing is complete before any oracle output exists.
    candidate = _candidate_fixture(source, demo_workspace / "candidate")
    oracle = run_exact_shadow(
        source,
        demo_workspace / "oracle-exact-shadow",
        rounds=rounds,
        feature_threshold=FEATURE_THRESHOLD,
    )
    assert oracle["oracle_commit"] == PINNED_COMMIT
    metadata = oracle["metadata"]

    assert candidate.encoded_bytes == _artifact_path(
        oracle, "encoded.txt"
    ).read_bytes()
    assert candidate.cleaned_bytes == _artifact_path(
        oracle, "cleaned.txt"
    ).read_bytes()
    assert _canonical_json_bytes(candidate.features) == _artifact_path(
        oracle, "expected/features.json"
    ).read_bytes()

    assert metadata["rounds"] == rounds
    assert metadata["feature_threshold"] == FEATURE_THRESHOLD
    assert metadata["feature_count"] == len(candidate.features)
    assert metadata["row_count"] == candidate.labels.shape[0]
    assert metadata["posting_count"] == candidate.x_rows.shape[0]

    expected_arrays = (
        (
            "feature_ids",
            candidate.feature_ids,
            "expected/feature_ids.u32le",
            "<u4",
        ),
        (
            "X_rows",
            candidate.x_rows,
            "expected/x_rows.u32le",
            "<u4",
        ),
        (
            "X_cols",
            candidate.x_cols,
            "expected/x_cols.u32le",
            "<u4",
        ),
        (
            "Y",
            candidate.labels,
            "expected/labels.i32le",
            "<i4",
        ),
        (
            "initial_weights",
            np.asarray(candidate.initial_weights),
            "expected/initial_weights.f32le",
            "<f4",
        ),
        (
            "zero_feature_scores",
            candidate.zero_feature_scores,
            "expected/zero_feature_scores.f32le",
            "<f4",
        ),
    )
    for name, candidate_array, relative, expected_dtype in expected_arrays:
        expected = metadata["arrays"][name]
        assert candidate_array.dtype.str == expected_dtype == expected["dtype"]
        assert list(candidate_array.shape) == expected["shape"]
        candidate_raw = candidate_array.tobytes(order="C")
        assert candidate_raw == _artifact_path(oracle, relative).read_bytes()

    weights = candidate.initial_weights
    feature_scores: Any = candidate.zero_feature_scores
    candidate_lines: list[str] = []
    row_count = candidate.labels.shape[0]
    feature_count = len(candidate.features)
    trace = metadata["round_trace"]

    trace_paths = {
        "selected": _artifact_path(
            oracle, "expected/round_selected.u32le"
        ),
        "polarity": _artifact_path(
            oracle, "expected/round_polarity.u8"
        ),
        "raw_score": _artifact_path(
            oracle, "expected/round_raw_scores.f32le"
        ),
        "weights": _artifact_path(
            oracle, "expected/round_weights.f32le"
        ),
        "scores": _artifact_path(
            oracle, "expected/round_feature_scores.f32le"
        ),
        "lines": _artifact_path(oracle, "expected/model-lines.txt"),
    }
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context(path.open("rb", buffering=0))
            for name, path in trace_paths.items()
        }
        for round_number in range(1, rounds + 1):
            # The next candidate state depends only on prior candidate state
            # and candidate-owned preprocessing arrays. Expected bytes are read
            # only after this update has completed.
            weights, feature_scores, selected_id, raw_score = compat_update(
                weights,
                feature_scores,
                candidate.x_rows,
                candidate.x_cols,
                candidate.labels,
            )
            candidate_score_bytes = _score_bytes(raw_score)
            assert struct.pack("<I", selected_id) == _read_exact(
                streams["selected"],
                trace["selected_item_bytes"],
                round_number=round_number,
                field="selected feature",
            )
            assert _polarity_byte(candidate_score_bytes) == _read_exact(
                streams["polarity"],
                trace["polarity_item_bytes"],
                round_number=round_number,
                field="polarity",
            )
            assert candidate_score_bytes == _read_exact(
                streams["raw_score"],
                trace["raw_score_item_bytes"],
                round_number=round_number,
                field="raw score",
            )
            assert _as_raw_f32_vector(weights, row_count) == _read_exact(
                streams["weights"],
                trace["weights_per_round_bytes"],
                round_number=round_number,
                field="weights",
            )
            assert _as_raw_f32_vector(
                feature_scores, feature_count
            ) == _read_exact(
                streams["scores"],
                trace["cumulative_scores_per_round_bytes"],
                round_number=round_number,
                field="cumulative feature scores",
            )
            line = legacy_model_event_line(
                candidate.features[selected_id], raw_score
            )
            candidate_lines.append(line)
            assert line.encode("utf-8") == streams["lines"].readline()

        for name, stream in streams.items():
            assert stream.read(1) == b"", f"oracle {name} trace has extra bytes"

    candidate_model = build_model_from_weight_lines(candidate_lines, 1000)
    assert candidate_model == _artifact_path(oracle, "model.json").read_bytes()


def test_exact_shadow_matches_oracle_before_and_after_every_round(
    demo_workspace: Path,
) -> None:
    _assert_exact_shadow_matches_oracle(
        demo_workspace,
        prefix=False,
        rounds=EXACT_SHADOW_ROUNDS,
    )


@pytest.mark.manual
def test_exact_shadow_prefix_matches_oracle_for_10_000_rounds(
    demo_workspace: Path,
) -> None:
    _assert_exact_shadow_matches_oracle(
        demo_workspace,
        prefix=True,
        rounds=10_000,
    )
