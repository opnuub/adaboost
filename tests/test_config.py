from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from budoux_pipeline.config import load_config, load_run_config, strict_json_loads
from budoux_pipeline.errors import ArtifactIntegrityError, ConfigurationError


def _base_document(workspace: Path) -> dict[str, object]:
    return {
        "schema_version": 1,
        "source": {
            "path": "source.txt",
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {"run_dir": "run", "model_scale": 1000},
        "preparation": {
            "conflict_threshold": 1,
            "feature_threshold": 10,
            "encoded_chunk_bytes": 4096,
            "max_record_bytes": 1024,
        },
        "training": {"rounds": 100, "checkpoint_every_rounds": 10},
        "resources": {
            "workers": 1,
            "shard_target_bytes": 4096,
            "feature_block_size": 64,
            "active_data_buffer_bytes": 8192,
            "queue_capacity_items": 2,
            "queue_message_bytes": 1024,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 1024 * 1024,
            "retained_artifact_cap_bytes": 1024 * 1024,
            "minimum_free_disk_bytes": 1024 * 1024,
        },
    }


def _write_config(workspace: Path, document: dict[str, object]) -> Path:
    config_path = workspace / "config.json"
    config_path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return config_path


def test_resolves_and_hashes_exact_effective_configuration(demo_workspace: Path) -> None:
    (demo_workspace / "source.txt").write_bytes("あ▁い\r\nう".encode())
    config_path = _write_config(demo_workspace, _base_document(demo_workspace))

    resolved = load_config(
        config_path,
        host_rss_cap_bytes=4 * 1024 * 1024,
        logical_cpu_count=2,
    )

    assert resolved.source_path == demo_workspace / "source.txt"
    assert resolved.run_dir == demo_workspace / "run"
    assert resolved["preparation"]["conflict_threshold"] == 1.0
    expected = json.dumps(
        resolved.as_dict(),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    assert resolved.canonical_bytes == expected
    assert len(resolved.config_hash) == 64
    detached = resolved.data
    detached["training"]["rounds"] = 1
    assert resolved["training"]["rounds"] == 100


@pytest.mark.parametrize(
    "text",
    [
        '{"schema_version":1,"schema_version":1}',
        '{"value":NaN}',
        '{"value":Infinity}',
        '{"value":1e999}',
        '{"value":"\\ud800"}',
    ],
)
def test_strict_json_rejects_duplicates_and_nonfinite(text: str) -> None:
    with pytest.raises(ConfigurationError):
        strict_json_loads(text)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.pop("training"), "missing"),
        (lambda value: value.update({"legacy": True}), "unknown"),
        (lambda value: value["resources"].update({"workers": True}), "integer"),
        (
            lambda value: value["training"].update({"checkpoint_every_rounds": 101}),
            "must not exceed",
        ),
        (
            lambda value: value["preparation"].update({"max_record_bytes": 5000}),
            "relationship",
        ),
        (
            lambda value: value["resources"].update({"queue_capacity_items": 3}),
            "2 *",
        ),
        (
            lambda value: value["resources"].update({"queue_message_bytes": 5000}),
            "relationship",
        ),
    ],
)
def test_missing_unknown_type_range_and_cross_field_rejection(
    demo_workspace: Path,
    mutation,
    message: str,
) -> None:
    (demo_workspace / "source.txt").write_text("a", encoding="utf-8")
    document = _base_document(demo_workspace)
    mutation(document)
    path = _write_config(demo_workspace, document)
    with pytest.raises(ConfigurationError, match=message):
        load_config(path, host_rss_cap_bytes=4 * 1024 * 1024, logical_cpu_count=2)


def test_run_path_escape_and_symlink_are_rejected(demo_workspace: Path) -> None:
    (demo_workspace / "source.txt").write_text("a", encoding="utf-8")
    escaped = _base_document(demo_workspace)
    escaped["output"]["run_dir"] = "../../../escape"
    with pytest.raises(ConfigurationError, match="strict descendant"):
        load_config(
            _write_config(demo_workspace, escaped),
            host_rss_cap_bytes=4 * 1024 * 1024,
        )

    real = demo_workspace / "real"
    real.mkdir()
    link = demo_workspace / "link"
    link.symlink_to(real, target_is_directory=True)
    linked = _base_document(demo_workspace)
    linked["output"]["run_dir"] = "link/run"
    with pytest.raises(ConfigurationError, match="symlink"):
        load_config(
            _write_config(demo_workspace, linked),
            host_rss_cap_bytes=4 * 1024 * 1024,
        )


@pytest.mark.parametrize("payload", [b"\xff", b"a\tb"])
def test_invalid_utf8_and_public_tab_are_rejected(
    demo_workspace: Path,
    payload: bytes,
) -> None:
    (demo_workspace / "source.txt").write_bytes(payload)
    path = _write_config(demo_workspace, _base_document(demo_workspace))
    with pytest.raises(ConfigurationError):
        load_config(path, host_rss_cap_bytes=4 * 1024 * 1024)


def test_bom_and_nul_are_literal_valid_source_characters(demo_workspace: Path) -> None:
    (demo_workspace / "source.txt").write_bytes(b"\xef\xbb\xbfA\x00B")
    path = _write_config(demo_workspace, _base_document(demo_workspace))
    load_config(path, host_rss_cap_bytes=4 * 1024 * 1024)


def test_requested_rss_cap_must_not_exceed_host_cap(demo_workspace: Path) -> None:
    (demo_workspace / "source.txt").write_text("a", encoding="utf-8")
    document = _base_document(demo_workspace)
    document["resources"]["rss_cap_bytes"] = 200
    path = _write_config(demo_workspace, document)
    with pytest.raises(ConfigurationError, match="canonical host cap"):
        load_config(path, host_rss_cap_bytes=199)


def test_run_manifest_recomputes_and_authenticates_config(demo_workspace: Path) -> None:
    (demo_workspace / "source.txt").write_text("a", encoding="utf-8")
    path = _write_config(demo_workspace, _base_document(demo_workspace))
    resolved = load_config(path, host_rss_cap_bytes=4 * 1024 * 1024)
    resolved.run_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "resolved_effective_config": resolved.as_dict(),
        "canonical_configuration_hash": resolved.config_hash,
    }
    (resolved.run_dir / "RUN.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    loaded = load_run_config(
        resolved.run_dir,
        host_rss_cap_bytes=4 * 1024 * 1024,
    )
    assert loaded.config_hash == resolved.config_hash

    manifest["canonical_configuration_hash"] = "0" * 64
    (resolved.run_dir / "RUN.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="hash mismatch"):
        load_run_config(
            resolved.run_dir,
            host_rss_cap_bytes=4 * 1024 * 1024,
        )


def test_public_cli_exposes_only_the_four_commands_and_strict_arguments(
    demo_workspace: Path,
) -> None:
    pipeline = Path(__file__).resolve().parents[1] / "pipeline.py"
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    help_result = subprocess.run(
        [sys.executable, str(pipeline), "--help"],
        cwd=demo_workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "{train,resume,verify,benchmark}" in help_result.stdout
    for forbidden in ("legacy", "managed", "reference", "one-shard", "production"):
        assert forbidden not in help_result.stdout

    rejected = subprocess.run(
        [sys.executable, str(pipeline), "train", "--managed"],
        cwd=demo_workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rejected.returncode == 2


def test_bootstrap_rejects_duplicate_json_before_creating_target(
    demo_workspace: Path,
) -> None:
    pipeline = Path(__file__).resolve().parents[1] / "pipeline.py"
    config = demo_workspace / "duplicate.json"
    config.write_text(
        '{"schema_version":1,"schema_version":1,'
        '"source":{},"output":{"run_dir":"run","model_scale":1},'
        '"preparation":{},"training":{},"resources":{}}',
        encoding="utf-8",
    )
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, str(pipeline), "train", "--config", str(config)],
        cwd=demo_workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "duplicate JSON key" in result.stderr
    assert not (demo_workspace / "run").exists()
    assert not tuple(demo_workspace.glob(".invoke-run-*"))


def _v2_document(
    workspace: Path,
    *,
    kind: str,
    feature_contract: str,
) -> dict[str, object]:
    document = _base_document(workspace)
    document["schema_version"] = 2
    document["source"]["kind"] = kind
    document["source"]["feature_contract"] = feature_contract
    return document


def test_schema_v1_effective_shape_remains_exact(
    demo_workspace: Path,
) -> None:
    (demo_workspace / "source.txt").write_text("A", encoding="utf-8")
    document = _base_document(demo_workspace)
    resolved = load_config(
        _write_config(demo_workspace, document),
        host_rss_cap_bytes=4 * 1024 * 1024,
        logical_cpu_count=2,
    )

    expected = _base_document(demo_workspace)
    expected["source"]["path"] = str(demo_workspace / "source.txt")
    expected["output"]["run_dir"] = str(demo_workspace / "run")
    expected["preparation"]["conflict_threshold"] = 1.0
    assert resolved.as_dict() == expected
    assert "feature_contract" not in resolved["source"]
    assert resolved.canonical_bytes == json.dumps(
        expected,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


@pytest.mark.parametrize(
    ("kind", "feature_contract"),
    [
        ("segmented_text", "budoux_legacy_v1"),
        ("segmented_text", "cjk_radid_u16_v1"),
        ("encoded_tsv", "budoux_legacy_v1"),
        ("encoded_tsv", "cjk_radid_u16_v1"),
    ],
)
def test_schema_v2_accepts_declared_kind_contract_pairs(
    demo_workspace: Path,
    kind: str,
    feature_contract: str,
) -> None:
    source = demo_workspace / "source.txt"
    source.write_bytes(
        b"A" if kind == "segmented_text" else b"1\tUW3:A\n"
    )
    resolved = load_config(
        _write_config(
            demo_workspace,
            _v2_document(
                demo_workspace,
                kind=kind,
                feature_contract=feature_contract,
            ),
        ),
        host_rss_cap_bytes=4 * 1024 * 1024,
        logical_cpu_count=2,
    )

    assert resolved["schema_version"] == 2
    assert resolved["source"]["kind"] == kind
    assert resolved["source"]["feature_contract"] == feature_contract


@pytest.mark.parametrize(
    ("payload", "detail"),
    [
        (b"", "zero records"),
        (b"2\tUW3:A\n", "label magnitude"),
        (
            b"1\tUW4:B\tUW3:A\tBW2:AB\n",
            "declared feature contract",
        ),
    ],
)
def test_schema_v2_config_runs_strict_encoded_preflight(
    demo_workspace: Path,
    payload: bytes,
    detail: str,
) -> None:
    (demo_workspace / "source.txt").write_bytes(payload)
    document = _v2_document(
        demo_workspace,
        kind="encoded_tsv",
        feature_contract="cjk_radid_u16_v1",
    )
    with pytest.raises(
        ConfigurationError,
        match="encoded TSV source validation failed",
    ) as caught:
        load_config(
            _write_config(demo_workspace, document),
            host_rss_cap_bytes=4 * 1024 * 1024,
            logical_cpu_count=2,
        )
    assert detail in str(caught.value)


def test_schema_versions_reject_cross_version_and_unknown_source_fields(
    demo_workspace: Path,
) -> None:
    (demo_workspace / "source.txt").write_bytes(b"1\tUW3:A\n")

    v1_extra = _base_document(demo_workspace)
    v1_extra["source"]["feature_contract"] = "budoux_legacy_v1"
    with pytest.raises(ConfigurationError, match="unknown"):
        load_config(
            _write_config(demo_workspace, v1_extra),
            host_rss_cap_bytes=4 * 1024 * 1024,
        )

    v1_encoded = _base_document(demo_workspace)
    v1_encoded["source"]["kind"] = "encoded_tsv"
    with pytest.raises(ConfigurationError, match="schema-v1"):
        load_config(
            _write_config(demo_workspace, v1_encoded),
            host_rss_cap_bytes=4 * 1024 * 1024,
        )

    v2_missing = _base_document(demo_workspace)
    v2_missing["schema_version"] = 2
    with pytest.raises(ConfigurationError, match="missing"):
        load_config(
            _write_config(demo_workspace, v2_missing),
            host_rss_cap_bytes=4 * 1024 * 1024,
        )

    v2_unknown = _v2_document(
        demo_workspace,
        kind="encoded_tsv",
        feature_contract="unknown_contract",
    )
    with pytest.raises(ConfigurationError, match="feature_contract"):
        load_config(
            _write_config(demo_workspace, v2_unknown),
            host_rss_cap_bytes=4 * 1024 * 1024,
        )


def test_schema_v2_run_manifest_round_trips_kind_and_contract(
    demo_workspace: Path,
) -> None:
    (demo_workspace / "source.txt").write_bytes(b"1\tUW3:A\n")
    resolved = load_config(
        _write_config(
            demo_workspace,
            _v2_document(
                demo_workspace,
                kind="encoded_tsv",
                feature_contract="budoux_legacy_v1",
            ),
        ),
        host_rss_cap_bytes=4 * 1024 * 1024,
    )
    resolved.run_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "resolved_effective_config": resolved.as_dict(),
        "canonical_configuration_hash": resolved.config_hash,
    }
    (resolved.run_dir / "RUN.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )

    loaded = load_run_config(
        resolved.run_dir,
        host_rss_cap_bytes=4 * 1024 * 1024,
    )
    assert loaded["schema_version"] == 2
    assert loaded["source"]["kind"] == "encoded_tsv"
    assert loaded["source"]["feature_contract"] == "budoux_legacy_v1"
