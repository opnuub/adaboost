from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import budoux_pipeline.runtime as runtime_module
from budoux_pipeline.errors import ArtifactIntegrityError
from budoux_pipeline.runtime import (
    PACKAGE_CACHE_EXCLUSIONS,
    compare_package_inventories,
    package_inventory,
    package_inventory_hash,
)


def _synthetic_conda_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, tuple[Path, ...]]:
    monkeypatch.setattr(
        runtime_module.importlib.metadata,
        "distributions",
        lambda: (),
    )
    prefix = tmp_path / "synthetic-conda-prefix"
    metadata_dir = prefix / "conda-meta"
    package_dir = prefix / "lib" / "synthetic"
    bytecode_dir = package_dir / "__pycache__"
    pytest_cache_dir = package_dir / ".pytest_cache" / "v" / "cache"
    metadata_dir.mkdir(mode=0o700, parents=True)
    bytecode_dir.mkdir(mode=0o700, parents=True)
    pytest_cache_dir.mkdir(mode=0o700, parents=True)

    owned = package_dir / "data.bin"
    direct_bytecode = package_dir / "module.pyc"
    cached_bytecode = bytecode_dir / "module.cpython-test.pyc"
    cache_state = pytest_cache_dir / "nodeids"
    owned.write_bytes(b"owned-before")
    direct_bytecode.write_bytes(b"direct-bytecode-before")
    cached_bytecode.write_bytes(b"cached-bytecode-before")
    cache_state.write_bytes(b"cache-state-before")

    relative_paths = (
        owned.relative_to(prefix).as_posix(),
        direct_bytecode.relative_to(prefix).as_posix(),
        cached_bytecode.relative_to(prefix).as_posix(),
        cache_state.relative_to(prefix).as_posix(),
    )
    metadata = {
        "build": "test_0",
        "build_number": 0,
        "channel": "synthetic",
        "files": list(relative_paths),
        "name": "synthetic-package",
        "version": "1.0",
    }
    (metadata_dir / "synthetic-package-1.0-test_0.json").write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return prefix, owned, (direct_bytecode, cached_bytecode, cache_state)


def test_identical_synthetic_package_snapshots_compare_equal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix, owned, _ = _synthetic_conda_prefix(tmp_path, monkeypatch)

    first = package_inventory(prefix=prefix)
    second = package_inventory(prefix=prefix)

    assert first == second
    assert package_inventory_hash(first) == package_inventory_hash(second)
    assert first["cache_exclusions"] == [
        *PACKAGE_CACHE_EXCLUSIONS,
        "*.pyc",
        "*.pyo",
    ]
    assert first["conda_packages"][0]["owned_paths"] == [
        {
            "kind": "file",
            "path": owned.relative_to(prefix).as_posix(),
            "sha256": hashlib.sha256(b"owned-before").hexdigest(),
            "size": owned.stat().st_size,
        }
    ]
    assert compare_package_inventories(first, second) is None


def test_package_owned_noncache_mutation_is_detected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix, owned, _ = _synthetic_conda_prefix(tmp_path, monkeypatch)
    before = package_inventory(prefix=prefix)

    owned.write_bytes(b"owned-after-with-a-different-size")
    after = package_inventory(prefix=prefix)

    assert package_inventory_hash(after) != package_inventory_hash(before)
    with pytest.raises(
        ArtifactIntegrityError,
        match="environment package inventory changed during execution",
    ):
        compare_package_inventories(before, after)


def test_declared_cache_and_bytecode_mutations_are_excluded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix, _, excluded = _synthetic_conda_prefix(tmp_path, monkeypatch)
    before = package_inventory(prefix=prefix)

    for index, path in enumerate(excluded):
        path.write_bytes(f"excluded-mutation-{index}".encode("ascii"))
    after = package_inventory(prefix=prefix)

    assert before == after
    assert compare_package_inventories(before, after) is None
