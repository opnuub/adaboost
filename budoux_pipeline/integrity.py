"""Content identities used by preparation, checkpoints, and verification."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any, Iterable


HASH_BLOCK_BYTES = 1024 * 1024


def sha256_file(
    path: Path,
    *,
    buffer_bytes: int = HASH_BLOCK_BYTES,
) -> tuple[int, str]:
    if type(buffer_bytes) is not int or buffer_bytes <= 0:
        raise ValueError("hash buffer must be a positive integer")
    digest = hashlib.sha256()
    size = 0
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"not a regular file: {path}")
        while True:
            block = os.read(fd, buffer_bytes)
            if not block:
                break
            digest.update(block)
            size += len(block)
    finally:
        os.close(fd)
    return size, digest.hexdigest()


def stable_file_identity(path: Path, *, include_hash: bool = True) -> dict[str, Any]:
    path = Path(path)
    before = os.lstat(path)
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"source must be a nonsymlinked regular file: {path}")
    size, digest = sha256_file(path) if include_hash else (before.st_size, None)
    after = os.lstat(path)
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
        raise ValueError(f"file changed while it was scanned: {path}")
    identity: dict[str, Any] = {
        "resolved_path": str(path.resolve(strict=True)),
        "device": before.st_dev,
        "inode": before.st_ino,
        "size_bytes": size,
        "mtime_ns": before.st_mtime_ns,
        "mode": stat.S_IMODE(before.st_mode),
    }
    if digest is not None:
        identity["sha256"] = digest
    return identity


def verify_stable_identity(path: Path, expected: dict[str, Any]) -> None:
    observed = stable_file_identity(path)
    keys = ("device", "inode", "size_bytes", "mtime_ns", "sha256")
    changed = [key for key in keys if observed.get(key) != expected.get(key)]
    if changed:
        raise ValueError(f"source identity changed ({', '.join(changed)})")


def _product_files(project_root: Path) -> Iterable[Path]:
    direct = (project_root / "pipeline.py", project_root / "pyproject.toml")
    for path in direct:
        if path.is_file() and not path.is_symlink():
            yield path
    package = project_root / "budoux_pipeline"
    if package.exists():
        for path in sorted(package.rglob("*.py")):
            if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts:
                yield path
    assets = (
        package / "data" / "cjk_radid_u16_v1.bin",
        package / "data" / "cjk_radid_u16_v1.meta.json",
    )
    for path in assets:
        if path.is_file() and not path.is_symlink():
            yield path


def implementation_inventory(project_root: Path) -> dict[str, Any]:
    """Return the declared production source inventory and aggregate digest."""

    project_root = Path(project_root).resolve()
    records: list[dict[str, Any]] = []
    aggregate = hashlib.sha256()
    for path in _product_files(project_root):
        size, digest = sha256_file(path)
        relative = path.relative_to(project_root).as_posix()
        record_line = f"{relative}\t{size}\t{digest}\n".encode("utf-8")
        aggregate.update(record_line)
        records.append({"path": relative, "size_bytes": size, "sha256": digest})
    if not records:
        raise ValueError("declared production source inventory is empty")
    return {
        "schema_version": 1,
        "algorithm": "sha256(path-tab-size-tab-sha256-lf)",
        "files": records,
        "source_tree_digest": aggregate.hexdigest(),
    }


def verify_implementation_inventory(project_root: Path, expected: dict[str, Any]) -> None:
    observed = implementation_inventory(project_root)
    if observed != expected:
        raise ValueError("production implementation source digest changed")


def directory_inventory(
    root: Path,
    *,
    exclude_names: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Create a path/size/hash inventory without following symlinks."""

    root = Path(root)
    records: list[dict[str, Any]] = []
    aggregate = hashlib.sha256()
    for parent, directory_names, file_names in os.walk(root, followlinks=False):
        directory_names[:] = sorted(name for name in directory_names if name not in exclude_names)
        base = Path(parent)
        for name in sorted(file_names):
            if name in exclude_names:
                continue
            path = base / name
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode):
                raise ValueError(f"inventory refuses symlink: {path}")
            if not stat.S_ISREG(info.st_mode):
                continue
            size, digest = sha256_file(path)
            relative = path.relative_to(root).as_posix()
            aggregate.update(f"{relative}\t{size}\t{digest}\n".encode("utf-8"))
            records.append({"path": relative, "size_bytes": size, "sha256": digest})
    return {
        "schema_version": 1,
        "root": str(root.resolve()),
        "file_count": len(records),
        "total_bytes": sum(record["size_bytes"] for record in records),
        "aggregate_sha256": aggregate.hexdigest(),
        "files": records,
    }
