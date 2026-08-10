"""Symlink-safe, crash-conscious filesystem helpers.

All publication helpers operate in an already-existing parent directory and
use directory-relative syscalls where Python exposes them.  Callers retain the
sibling writer lock while using these helpers.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Mapping

from .errors import ArtifactIntegrityError, ConfigurationError, PipelineRuntimeError


CANONICAL_JSON_KWARGS = {
    "sort_keys": True,
    "ensure_ascii": False,
    "allow_nan": False,
    "separators": (",", ":"),
}
OWNERSHIP_SCHEMA_VERSION = 1
_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
_MAX_MARKER_BYTES = 64 * 1024
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_PROJECT_ROOT = Path(os.path.abspath(Path(__file__).parent.parent))
_RUNS_ROOT = _PROJECT_ROOT / "runs"


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical compact UTF-8 representation used by manifests."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PipelineRuntimeError(
            "value is not canonical-JSON serializable",
            detail=str(exc),
        ) from exc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_all(fd: int, data: bytes | bytearray | memoryview) -> None:
    """Write all bytes, handling EINTR and short writes."""

    view = memoryview(data)
    offset = 0
    while offset < len(view):
        try:
            written = os.write(fd, view[offset:])
        except InterruptedError:
            continue
        if written <= 0:
            raise OSError(errno.EIO, "write returned no progress")
        offset += written


def _lexical_absolute(path: os.PathLike[str] | str, *, base: Path | None = None) -> Path:
    raw = os.fspath(path)
    if "\x00" in raw:
        raise ConfigurationError("path contains a NUL byte")
    if not os.path.isabs(raw):
        raw = os.path.join(os.fspath(base or Path.cwd()), raw)
    return Path(os.path.abspath(raw))


def _same_object(left: os.stat_result, right: os.stat_result) -> bool:
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


def _lexically_contained(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath((os.fspath(root), os.fspath(path))) == os.fspath(root)
    except ValueError:
        return False


def _open_child_directory(parent_fd: int, name: str, *, display: Path) -> int:
    """Open one named child and prove stat/open still identify one directory."""

    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise ConfigurationError(
            "cannot inspect directory component",
            detail=f"{display}: {exc}",
        ) from exc
    if stat.S_ISLNK(before.st_mode):
        raise ConfigurationError("path contains a symlink", detail=str(display))
    if not stat.S_ISDIR(before.st_mode):
        raise ConfigurationError("path component is not a directory", detail=str(display))
    try:
        child_fd = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise ConfigurationError(
            "cannot safely open directory component",
            detail=f"{display}: {exc}",
        ) from exc
    try:
        opened = os.fstat(child_fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or not _same_object(before, opened)
            or not _same_object(opened, after)
        ):
            raise ConfigurationError(
                "directory component changed while it was opened",
                detail=str(display),
            )
    except BaseException:
        os.close(child_fd)
        raise
    return child_fd


def _open_absolute_directory(path: Path) -> int:
    """Open an absolute directory by walking from an already-open filesystem root."""

    absolute = _lexical_absolute(path)
    flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC
    try:
        current_fd = os.open(os.path.abspath(os.sep), flags)
    except OSError as exc:
        raise ConfigurationError(
            "cannot open the filesystem root",
            detail=str(exc),
        ) from exc
    try:
        root_stat = os.fstat(current_fd)
        if not stat.S_ISDIR(root_stat.st_mode):
            raise ConfigurationError("filesystem root is not a directory")
        current_path = Path(os.path.abspath(os.sep))
        for component in absolute.parts[1:]:
            current_path = current_path / component
            child_fd = _open_child_directory(
                current_fd,
                component,
                display=current_path,
            )
            os.close(current_fd)
            current_fd = child_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _operation_anchor(path: Path) -> Path:
    """Use RUNS_ROOT for product artifacts and filesystem root for generic tests."""

    if _lexically_contained(path, _RUNS_ROOT):
        return _RUNS_ROOT
    return Path(os.path.abspath(os.sep))


def _open_anchored_directory(path: Path, *, root: Path | None = None) -> int:
    """Open ``path`` beneath an anchored root without reopening any ancestor."""

    target = _lexical_absolute(path)
    anchor = _lexical_absolute(root) if root is not None else _operation_anchor(target)
    if not _lexically_contained(target, anchor):
        raise ConfigurationError(
            "path is outside its trusted root",
            detail=f"{target} is outside {anchor}",
        )
    anchor_fd = _open_absolute_directory(anchor)
    current_fd = anchor_fd
    current_path = anchor
    try:
        for component in target.relative_to(anchor).parts:
            current_path = current_path / component
            child_fd = _open_child_directory(
                current_fd,
                component,
                display=current_path,
            )
            os.close(current_fd)
            current_fd = child_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def _open_anchored_parent(path: Path, *, root: Path | None = None) -> int:
    target = _lexical_absolute(path)
    if target.name in {"", ".", ".."}:
        raise ConfigurationError("unsafe publication target name", detail=str(target))
    return _open_anchored_directory(target.parent, root=root)


def _verify_named_object(
    parent_fd: int,
    name: str,
    opened_fd: int,
    *,
    description: str,
) -> os.stat_result:
    """Require a directory entry to still name an already-open object."""

    try:
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise ArtifactIntegrityError(
            f"cannot inspect {description}",
            detail=f"{name}: {exc}",
        ) from exc
    opened = os.fstat(opened_fd)
    if stat.S_ISLNK(named.st_mode) or not _same_object(named, opened):
        raise ArtifactIntegrityError(
            f"{description} changed while it was open",
            detail=name,
        )
    return named


def _verify_anchored_directory(
    path: Path,
    opened_fd: int,
    *,
    root: Path | None = None,
    description: str,
) -> None:
    """Rewalk from the trust anchor and require the namespace to name ``opened_fd``."""

    check_fd: int | None = None
    try:
        check_fd = _open_anchored_directory(path, root=root)
        if not _same_object(os.fstat(check_fd), os.fstat(opened_fd)):
            raise ArtifactIntegrityError(
                f"{description} changed beneath its trusted root",
                detail=str(path),
            )
    except ConfigurationError as exc:
        raise ArtifactIntegrityError(
            f"{description} is no longer reachable beneath its trusted root",
            detail=f"{path}: {exc}",
        ) from exc
    finally:
        if check_fd is not None:
            os.close(check_fd)


def open_anchored_directory(
    path: os.PathLike[str] | str,
    *,
    root: os.PathLike[str] | str | None = None,
) -> int:
    """Public descriptor-walk primitive; the caller owns the returned fd."""

    return _open_anchored_directory(
        _lexical_absolute(path),
        root=None if root is None else _lexical_absolute(root),
    )


def open_anchored_parent(
    path: os.PathLike[str] | str,
    *,
    root: os.PathLike[str] | str | None = None,
) -> int:
    """Open a target's parent from a trusted anchor; caller owns the fd."""

    return _open_anchored_parent(
        _lexical_absolute(path),
        root=None if root is None else _lexical_absolute(root),
    )


def open_or_create_anchored_directory(
    path: os.PathLike[str] | str,
    *,
    root: os.PathLike[str] | str | None = None,
    mode: int = 0o700,
) -> int:
    """Descriptor-walk a directory, safely creating missing components."""

    target = _lexical_absolute(path)
    anchor = (
        _lexical_absolute(root)
        if root is not None
        else _operation_anchor(target)
    )
    if not _lexically_contained(target, anchor):
        raise ConfigurationError(
            "path is outside its trusted root",
            detail=f"{target} is outside {anchor}",
        )
    current_fd = _open_absolute_directory(anchor)
    current_path = anchor
    try:
        for component in target.relative_to(anchor).parts:
            current_path = current_path / component
            try:
                os.stat(
                    component,
                    dir_fd=current_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                child_fd = create_directory_at(
                    current_fd,
                    component,
                    mode=mode,
                )
            else:
                child_fd = _open_child_directory(
                    current_fd,
                    component,
                    display=current_path,
                )
            os.close(current_fd)
            current_fd = child_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def open_or_create_anchored_parent(
    path: os.PathLike[str] | str,
    *,
    root: os.PathLike[str] | str | None = None,
    mode: int = 0o700,
) -> int:
    """Open a target parent, safely creating missing directory components."""

    target = _lexical_absolute(path)
    if target.name in {"", ".", ".."}:
        raise ConfigurationError(
            "unsafe publication target name",
            detail=str(target),
        )
    return open_or_create_anchored_directory(
        target.parent,
        root=root,
        mode=mode,
    )


def verify_named_object(
    parent_fd: int,
    name: str,
    opened_fd: int,
    *,
    description: str,
) -> os.stat_result:
    return _verify_named_object(
        parent_fd,
        name,
        opened_fd,
        description=description,
    )


def verify_anchored_directory(
    path: os.PathLike[str] | str,
    opened_fd: int,
    *,
    root: os.PathLike[str] | str | None = None,
    description: str,
) -> None:
    _verify_anchored_directory(
        _lexical_absolute(path),
        opened_fd,
        root=None if root is None else _lexical_absolute(root),
        description=description,
    )


def open_directory(path: os.PathLike[str] | str) -> int:
    """Open an existing directory through a no-follow descriptor walk."""

    return _open_anchored_directory(_lexical_absolute(path))


def open_regular_file(path: os.PathLike[str] | str) -> int:
    """Open one regular file without following any path component."""

    target = _lexical_absolute(path)
    parent_fd = _open_anchored_parent(target)
    descriptor: int | None = None
    try:
        before = os.stat(
            target.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise ArtifactIntegrityError(
                "path is not a nonsymlinked regular file",
                detail=str(target),
            )
        descriptor = os.open(
            target.name,
            os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        opened = os.fstat(descriptor)
        after = os.stat(
            target.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (
            not _same_object(before, opened)
            or not _same_object(opened, after)
        ):
            raise ArtifactIntegrityError(
                "regular file changed while it was opened",
                detail=str(target),
            )
        _verify_anchored_directory(
            target.parent,
            parent_fd,
            description="regular-file parent",
        )
        result = descriptor
        descriptor = None
        return result
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot safely open regular file",
            detail=f"{target}: {exc}",
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)


def validate_contained_path(
    path: os.PathLike[str] | str,
    root: os.PathLike[str] | str,
    *,
    final_may_be_missing: bool,
    final_must_be_directory: bool = True,
) -> Path:
    """Validate a strict descendant through an anchored descriptor walk.

    Missing intermediate parents are rejected.  The returned path is lexical
    and absolute; no symlink is silently resolved.
    """

    root_path = _lexical_absolute(root)
    target = _lexical_absolute(path)
    try:
        inside = os.path.commonpath(
            (os.fspath(root_path), os.fspath(target))
        ) == os.fspath(root_path)
    except ValueError as exc:
        raise ConfigurationError("run path and runs root are on different volumes") from exc
    if not inside or target == root_path:
        raise ConfigurationError(
            "run directory must be a strict descendant of the runs root",
            detail=f"{target} is outside {root_path}",
        )

    parent_fd: int | None = None
    try:
        try:
            parent_fd = _open_anchored_directory(target.parent, root=root_path)
        except ConfigurationError as exc:
            raise ConfigurationError(
                "run directory parent does not exist or is unsafe",
                detail=str(exc),
            ) from exc
        try:
            entry_stat = os.stat(
                target.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            if final_may_be_missing:
                return target
            raise ConfigurationError(
                "run directory does not exist",
                detail=str(target),
            ) from None
        except OSError as exc:
            raise ConfigurationError(
                "cannot inspect run path",
                detail=f"{target}: {exc}",
            ) from exc
        if stat.S_ISLNK(entry_stat.st_mode):
            raise ConfigurationError("run path contains a symlink", detail=str(target))
        if final_must_be_directory:
            if not stat.S_ISDIR(entry_stat.st_mode):
                raise ConfigurationError(
                    "run path component is not a directory",
                    detail=str(target),
                )
            final_fd = _open_child_directory(parent_fd, target.name, display=target)
            os.close(final_fd)
        return target
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def require_target_state(path: Path, *, exists: bool) -> None:
    """Require a target to exist as a real directory, or not exist at all."""

    target = _lexical_absolute(path)
    parent_fd = _open_anchored_parent(target)
    try:
        try:
            target_stat = os.stat(
                target.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            if exists:
                raise ConfigurationError(
                    "run directory does not exist",
                    detail=str(target),
                ) from None
            return
        except OSError as exc:
            raise ConfigurationError(
                "cannot inspect run directory",
                detail=f"{target}: {exc}",
            ) from exc
        if not exists:
            raise ConfigurationError("run directory already exists", detail=str(target))
        if stat.S_ISLNK(target_stat.st_mode) or not stat.S_ISDIR(target_stat.st_mode):
            raise ConfigurationError(
                "run directory is not a nonsymlinked directory",
                detail=str(target),
            )
        directory_fd = _open_child_directory(
            parent_fd,
            target.name,
            display=target,
        )
        os.close(directory_fd)
    finally:
        os.close(parent_fd)


def fsync_file(file_or_fd: BinaryIO | int) -> None:
    fd = file_or_fd if isinstance(file_or_fd, int) else file_or_fd.fileno()
    os.fsync(fd)


def fsync_directory(path_or_fd: os.PathLike[str] | str | int) -> None:
    if isinstance(path_or_fd, int):
        fd = path_or_fd
        close_fd = False
    else:
        fd = open_directory(path_or_fd)
        close_fd = True
    try:
        os.fsync(fd)
    finally:
        if close_fd:
            os.close(fd)


def sha256_file(
    path: os.PathLike[str] | str,
    *,
    chunk_bytes: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot open file for hashing",
            detail=f"{path}: {exc}",
        ) from exc
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ArtifactIntegrityError(
                "artifact is not a regular file",
                detail=os.fspath(path),
            )
        while True:
            block = os.read(fd, chunk_bytes)
            if not block:
                return digest.hexdigest()
            digest.update(block)
    finally:
        os.close(fd)


def _fsync_tree_fd(directory_fd: int) -> None:
    with os.scandir(directory_fd) as entries:
        for entry in entries:
            try:
                entry_stat = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise ArtifactIntegrityError(
                    "cannot inspect staged artifact",
                    detail=f"{entry.name}: {exc}",
                ) from exc
            if stat.S_ISLNK(entry_stat.st_mode):
                raise ArtifactIntegrityError(
                    "staged trees may not contain symlinks",
                    detail=entry.name,
                )
            if stat.S_ISDIR(entry_stat.st_mode):
                child_fd = os.open(
                    entry.name,
                    os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=directory_fd,
                )
                try:
                    opened = os.fstat(child_fd)
                    if not _same_object(entry_stat, opened):
                        raise ArtifactIntegrityError(
                            "staged directory changed while it was opened",
                            detail=entry.name,
                        )
                    _fsync_tree_fd(child_fd)
                    os.fsync(child_fd)
                    _verify_named_object(
                        directory_fd,
                        entry.name,
                        child_fd,
                        description="staged directory",
                    )
                finally:
                    os.close(child_fd)
            elif stat.S_ISREG(entry_stat.st_mode):
                child_fd = os.open(
                    entry.name,
                    os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=directory_fd,
                )
                try:
                    opened = os.fstat(child_fd)
                    if not _same_object(entry_stat, opened):
                        raise ArtifactIntegrityError(
                            "staged file changed while it was opened",
                            detail=entry.name,
                        )
                    os.fsync(child_fd)
                    _verify_named_object(
                        directory_fd,
                        entry.name,
                        child_fd,
                        description="staged file",
                    )
                finally:
                    os.close(child_fd)
            else:
                raise ArtifactIntegrityError("unsupported staged artifact type", detail=entry.name)


def fsync_tree(path: os.PathLike[str] | str) -> None:
    fd = open_directory(path)
    try:
        _fsync_tree_fd(fd)
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes_at(
    parent_fd: int,
    name: str,
    data: bytes,
    *,
    mode: int = 0o600,
) -> None:
    """Write and atomically replace one simple name beneath an open directory."""

    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\x00" in name
    ):
        raise PipelineRuntimeError("atomic publication name is unsafe")
    temp_name = f".{name}.tmp-{secrets.token_hex(16)}"
    fd: int | None = None
    try:
        fd = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            mode,
            dir_fd=parent_fd,
        )
        os.fchmod(fd, mode)
        write_all(fd, data)
        os.fsync(fd)
        _verify_named_object(
            parent_fd,
            temp_name,
            fd,
            description="atomic temporary file",
        )
        os.replace(
            temp_name,
            name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        _verify_named_object(
            parent_fd,
            name,
            fd,
            description="atomically published file",
        )
        os.fsync(parent_fd)
    except OSError as exc:
        raise PipelineRuntimeError(
            "atomic file publication failed",
            detail=f"{name}: {exc}",
        ) from exc
    finally:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(temp_name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass


def atomic_write_bytes(
    path: os.PathLike[str] | str,
    data: bytes,
    *,
    mode: int = 0o600,
) -> None:
    """Write, fsync, replace, and fsync the anchored parent directory."""

    target = _lexical_absolute(path)
    parent_fd = _open_anchored_parent(target)
    try:
        _verify_anchored_directory(
            target.parent,
            parent_fd,
            description="atomic publication parent",
        )
        atomic_write_bytes_at(parent_fd, target.name, data, mode=mode)
        _verify_anchored_directory(
            target.parent,
            parent_fd,
            description="atomic publication parent",
        )
    finally:
        os.close(parent_fd)


def atomic_write_json(
    path: os.PathLike[str] | str,
    value: Any,
    *,
    mode: int = 0o600,
) -> None:
    atomic_write_bytes(path, canonical_json_bytes(value), mode=mode)


def atomic_write_json_at(
    parent_fd: int,
    name: str,
    value: Any,
    *,
    mode: int = 0o600,
) -> None:
    atomic_write_bytes_at(
        parent_fd,
        name,
        canonical_json_bytes(value),
        mode=mode,
    )


def _rename_noreplace(parent_fd: int, source_name: str, target_name: str) -> None:
    """Use the host's exclusive atomic rename primitive."""

    libc = ctypes.CDLL(None, use_errno=True)
    source = os.fsencode(source_name)
    target = os.fsencode(target_name)

    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is not None:
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        if renameat2(parent_fd, source, parent_fd, target, 1) == 0:  # RENAME_NOREPLACE
            return
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target_name)

    renameatx_np = getattr(libc, "renameatx_np", None)
    if renameatx_np is not None:
        renameatx_np.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameatx_np.restype = ctypes.c_int
        if renameatx_np(parent_fd, source, parent_fd, target, 0x00000004) == 0:  # RENAME_EXCL
            return
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target_name)

    raise OSError(errno.ENOTSUP, "host lacks an exclusive atomic directory rename")


def rename_noreplace_at(
    parent_fd: int,
    source_name: str,
    target_name: str,
) -> None:
    """Atomically rename one simple name without reopening its parent path."""

    for name in (source_name, target_name):
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or "/" in name
            or "\x00" in name
        ):
            raise ValueError("exclusive rename name is unsafe")
    if source_name == target_name:
        raise ValueError("exclusive rename requires distinct names")
    _rename_noreplace(parent_fd, source_name, target_name)


def _open_named_publication_source(
    parent_fd: int,
    name: str,
    *,
    display: Path,
) -> int:
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot inspect publication source",
            detail=f"{display}: {exc}",
        ) from exc
    if stat.S_ISLNK(before.st_mode):
        raise ArtifactIntegrityError(
            "publication source may not be a symlink",
            detail=str(display),
        )
    if stat.S_ISDIR(before.st_mode):
        flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC
    elif stat.S_ISREG(before.st_mode):
        flags = os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC
    else:
        raise ArtifactIntegrityError(
            "publication source has an unsupported type",
            detail=str(display),
        )
    try:
        source_fd = os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot safely open publication source",
            detail=f"{display}: {exc}",
        ) from exc
    try:
        opened = os.fstat(source_fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not _same_object(before, opened) or not _same_object(opened, after):
            raise ArtifactIntegrityError(
                "publication source changed while it was opened",
                detail=str(display),
            )
    except BaseException:
        os.close(source_fd)
        raise
    return source_fd


def rename_noreplace(
    source: os.PathLike[str] | str,
    target: os.PathLike[str] | str,
    *,
    expected_source_fd: int | None = None,
) -> None:
    """Atomically rename one same-parent entry without replacing a target."""

    source_path = _lexical_absolute(source)
    target_path = _lexical_absolute(target)
    if source_path.parent != target_path.parent or source_path == target_path:
        raise ValueError("exclusive rename requires distinct same-parent paths")
    parent_fd = _open_anchored_parent(source_path)
    source_fd: int | None = None
    close_source_fd = False
    try:
        if expected_source_fd is None:
            source_fd = _open_named_publication_source(
                parent_fd,
                source_path.name,
                display=source_path,
            )
            close_source_fd = True
        else:
            if (
                isinstance(expected_source_fd, bool)
                or not isinstance(expected_source_fd, int)
                or expected_source_fd < 0
            ):
                raise ValueError("expected_source_fd must be an open descriptor")
            source_fd = expected_source_fd
        _verify_named_object(
            parent_fd,
            source_path.name,
            source_fd,
            description="publication source",
        )
        _verify_anchored_directory(
            source_path.parent,
            parent_fd,
            description="publication parent",
        )
        _rename_noreplace(
            parent_fd,
            source_path.name,
            target_path.name,
        )
        os.fsync(parent_fd)
        _verify_anchored_directory(
            source_path.parent,
            parent_fd,
            description="publication parent",
        )
    finally:
        if source_fd is not None and close_source_fd:
            os.close(source_fd)
        os.close(parent_fd)


def atomic_publish_directory(
    stage: os.PathLike[str] | str,
    target: os.PathLike[str] | str,
    *,
    expected_stage_fd: int | None = None,
) -> None:
    """Durably publish a staged directory without replacing any target."""

    stage_path = _lexical_absolute(stage)
    target_path = _lexical_absolute(target)
    if stage_path.parent != target_path.parent:
        raise PipelineRuntimeError("stage and target must have the same parent directory")
    if stage_path == target_path:
        raise PipelineRuntimeError("stage and target directory must differ")
    parent_fd = _open_anchored_parent(stage_path)
    stage_fd: int | None = None
    close_stage_fd = False
    try:
        if expected_stage_fd is None:
            stage_fd = _open_child_directory(
                parent_fd,
                stage_path.name,
                display=stage_path,
            )
            close_stage_fd = True
        else:
            if (
                isinstance(expected_stage_fd, bool)
                or not isinstance(expected_stage_fd, int)
                or expected_stage_fd < 0
                or not stat.S_ISDIR(os.fstat(expected_stage_fd).st_mode)
            ):
                raise ValueError(
                    "expected_stage_fd must identify an open directory"
                )
            stage_fd = expected_stage_fd
            _verify_named_object(
                parent_fd,
                stage_path.name,
                stage_fd,
                description="publication stage",
            )
        _fsync_tree_fd(stage_fd)
        os.fsync(stage_fd)
        _verify_named_object(
            parent_fd,
            stage_path.name,
            stage_fd,
            description="publication stage",
        )
        _verify_anchored_directory(
            stage_path.parent,
            parent_fd,
            description="publication parent",
        )
        try:
            _rename_noreplace(parent_fd, stage_path.name, target_path.name)
        except FileExistsError as exc:
            raise ConfigurationError(
                "run directory already exists",
                detail=str(target_path),
            ) from exc
        os.fsync(parent_fd)
        _verify_anchored_directory(
            stage_path.parent,
            parent_fd,
            description="publication parent",
        )
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise ConfigurationError(
                "run directory already exists",
                detail=str(target_path),
            ) from exc
        raise PipelineRuntimeError(
            "atomic directory publication failed",
            detail=f"{target_path}: {exc}",
        ) from exc
    finally:
        if stage_fd is not None and close_stage_fd:
            os.close(stage_fd)
        os.close(parent_fd)


@dataclass(frozen=True)
class Ownership:
    schema_version: int
    purpose: str
    command: str
    resolved_target: str
    nonce: str
    uid: int
    created_time_ns: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "created_time_ns": self.created_time_ns,
            "nonce": self.nonce,
            "purpose": self.purpose,
            "resolved_target": self.resolved_target,
            "schema_version": self.schema_version,
            "uid": self.uid,
        }


def owned_directory_name(purpose: str, target_name: str, nonce: str) -> str:
    if purpose not in {"invoke", "stage"}:
        raise PipelineRuntimeError("unsupported owned-directory purpose", detail=purpose)
    if not target_name or target_name in {".", ".."} or "/" in target_name:
        raise ConfigurationError("unsafe run directory name", detail=target_name)
    if not _TOKEN_RE.fullmatch(nonce):
        raise PipelineRuntimeError("invalid owned-directory nonce")
    return f".{purpose}-{target_name}-{nonce}"


def create_owned_directory(
    target: os.PathLike[str] | str,
    *,
    purpose: str,
    command: str,
) -> tuple[Path, Ownership]:
    """Create and durably mark a unique same-parent invocation/stage directory."""

    target_path = _lexical_absolute(target)
    parent_fd = _open_anchored_parent(target_path)
    nonce = secrets.token_hex(16)
    name = owned_directory_name(purpose, target_path.name, nonce)
    ownership = Ownership(
        schema_version=OWNERSHIP_SCHEMA_VERSION,
        purpose=purpose,
        command=command,
        resolved_target=str(target_path),
        nonce=nonce,
        uid=os.getuid(),
        created_time_ns=time.time_ns(),
    )
    directory_fd: int | None = None
    directory_created = False
    created_stat: os.stat_result | None = None
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        directory_created = True
        created_stat = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(created_stat.st_mode):
            raise ArtifactIntegrityError(
                "owned control directory was replaced during creation",
                detail=name,
            )
        directory_fd = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        opened_stat = os.fstat(directory_fd)
        if not _same_object(created_stat, opened_stat):
            raise ArtifactIntegrityError(
                "owned control directory changed while it was opened",
                detail=name,
            )
        os.fchmod(directory_fd, 0o700)
        marker_fd = os.open(
            "OWNERSHIP.json",
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=directory_fd,
        )
        try:
            os.fchmod(marker_fd, 0o600)
            write_all(marker_fd, canonical_json_bytes(ownership.as_dict()))
            os.fsync(marker_fd)
        finally:
            os.close(marker_fd)
        if purpose == "invoke":
            os.mkdir("scratch", mode=0o700, dir_fd=directory_fd)
            scratch_fd = os.open(
                "scratch",
                os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                dir_fd=directory_fd,
            )
            try:
                os.fchmod(scratch_fd, 0o700)
                os.fsync(scratch_fd)
            finally:
                os.close(scratch_fd)
        os.fsync(directory_fd)
        _verify_named_object(
            parent_fd,
            name,
            directory_fd,
            description="owned control directory",
        )
        _verify_anchored_directory(
            target_path.parent,
            parent_fd,
            description="owned-directory parent",
        )
        os.fsync(parent_fd)
    except BaseException as exc:
        safe_to_remove_name = False
        if directory_fd is not None:
            try:
                _verify_named_object(
                    parent_fd,
                    name,
                    directory_fd,
                    description="owned control directory",
                )
                _remove_tree_fd(directory_fd)
                _verify_named_object(
                    parent_fd,
                    name,
                    directory_fd,
                    description="owned control directory",
                )
                safe_to_remove_name = True
            except BaseException:
                safe_to_remove_name = False
                pass
            os.close(directory_fd)
            directory_fd = None
        elif directory_created and created_stat is not None:
            try:
                named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                safe_to_remove_name = _same_object(created_stat, named)
            except OSError:
                pass
        if safe_to_remove_name:
            try:
                os.rmdir(name, dir_fd=parent_fd)
                os.fsync(parent_fd)
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise PipelineRuntimeError(
                "cannot create owned control directory",
                detail=f"{name}: {exc}",
            ) from exc
        raise
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
        os.close(parent_fd)
    return target_path.parent / name, ownership


def _read_marker(directory_fd: int) -> Mapping[str, Any]:
    marker_fd = os.open(
        "OWNERSHIP.json",
        os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
        dir_fd=directory_fd,
    )
    try:
        marker_stat = os.fstat(marker_fd)
        if not stat.S_ISREG(marker_stat.st_mode) or marker_stat.st_size > _MAX_MARKER_BYTES:
            raise ArtifactIntegrityError("invalid ownership marker file")
        data = b""
        while len(data) <= _MAX_MARKER_BYTES:
            block = os.read(marker_fd, min(8192, _MAX_MARKER_BYTES + 1 - len(data)))
            if not block:
                break
            data += block
    finally:
        os.close(marker_fd)

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, child in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = child
        return result

    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=reject_duplicates)
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError("invalid ownership marker JSON", detail=str(exc)) from exc
    if not isinstance(value, dict):
        raise ArtifactIntegrityError("ownership marker must be a JSON object")
    if canonical_json_bytes(value) != data:
        raise ArtifactIntegrityError("ownership marker is not canonical JSON")
    return value


def _validate_owned_directory_fd(
    directory_fd: int,
    *,
    purpose: str,
    command: str,
    target: Path,
    nonce: str,
) -> None:
    marker = _read_marker(directory_fd)
    expected = {
        "command": command,
        "nonce": nonce,
        "purpose": purpose,
        "resolved_target": str(target),
        "schema_version": OWNERSHIP_SCHEMA_VERSION,
        "uid": os.getuid(),
    }
    for key, value in expected.items():
        if marker.get(key) != value:
            raise ArtifactIntegrityError("ownership marker mismatch", detail=key)
    if type(marker.get("created_time_ns")) is not int or marker["created_time_ns"] <= 0:
        raise ArtifactIntegrityError("ownership marker has an invalid creation time")
    if set(marker) != {
        "command",
        "created_time_ns",
        "nonce",
        "purpose",
        "resolved_target",
        "schema_version",
        "uid",
    }:
        raise ArtifactIntegrityError("ownership marker has an unexpected field")


def _open_owned_directory(
    parent_fd: int,
    *,
    path: Path,
    purpose: str,
    command: str,
    target: Path,
    nonce: str,
) -> int:
    try:
        before = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot inspect owned control directory",
            detail=f"{path}: {exc}",
        ) from exc
    if (
        stat.S_ISLNK(before.st_mode)
        or not stat.S_ISDIR(before.st_mode)
        or before.st_uid != os.getuid()
        or stat.S_IMODE(before.st_mode) != 0o700
    ):
        raise ArtifactIntegrityError(
            "owned control directory has unsafe metadata",
            detail=str(path),
        )
    try:
        directory_fd = os.open(
            path.name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot safely open owned control directory",
            detail=f"{path}: {exc}",
        ) from exc
    try:
        opened = os.fstat(directory_fd)
        if not _same_object(before, opened):
            raise ArtifactIntegrityError(
                "owned control directory changed while it was opened",
                detail=str(path),
            )
        _validate_owned_directory_fd(
            directory_fd,
            purpose=purpose,
            command=command,
            target=target,
            nonce=nonce,
        )
        _verify_named_object(
            parent_fd,
            path.name,
            directory_fd,
            description="owned control directory",
        )
    except BaseException:
        os.close(directory_fd)
        raise
    return directory_fd


def validate_owned_directory(
    path: os.PathLike[str] | str,
    *,
    purpose: str,
    command: str,
    target: os.PathLike[str] | str,
    nonce: str,
) -> None:
    path_value = _lexical_absolute(path)
    target_value = _lexical_absolute(target)
    expected_name = owned_directory_name(purpose, target_value.name, nonce)
    if path_value.parent != target_value.parent or path_value.name != expected_name:
        raise ArtifactIntegrityError(
            "owned control directory name or parent does not match its target"
        )
    parent_fd = _open_anchored_parent(path_value)
    directory_fd: int | None = None
    try:
        directory_fd = _open_owned_directory(
            parent_fd,
            path=path_value,
            purpose=purpose,
            command=command,
            target=target_value,
            nonce=nonce,
        )
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
        os.close(parent_fd)


def open_validated_owned_directory(
    path: os.PathLike[str] | str,
    *,
    purpose: str,
    command: str,
    target: os.PathLike[str] | str,
    nonce: str,
) -> int:
    """Open and authenticate an owned directory; caller owns the returned fd."""

    path_value = _lexical_absolute(path)
    target_value = _lexical_absolute(target)
    expected_name = owned_directory_name(purpose, target_value.name, nonce)
    if path_value.parent != target_value.parent or path_value.name != expected_name:
        raise ArtifactIntegrityError(
            "owned control directory name or parent does not match its target"
        )
    parent_fd = _open_anchored_parent(path_value)
    try:
        return _open_owned_directory(
            parent_fd,
            path=path_value,
            purpose=purpose,
            command=command,
            target=target_value,
            nonce=nonce,
        )
    finally:
        os.close(parent_fd)


def create_directory_at(
    parent_fd: int,
    name: str,
    *,
    mode: int = 0o700,
) -> int:
    """Create and bind one simple child directory beneath an open parent."""

    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\x00" in name
    ):
        raise PipelineRuntimeError("directory name is unsafe")
    os.mkdir(name, mode=mode, dir_fd=parent_fd)
    descriptor: int | None = None
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(before.st_mode):
            raise ArtifactIntegrityError(
                "created directory was replaced",
                detail=name,
            )
        descriptor = os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        if not _same_object(before, os.fstat(descriptor)):
            raise ArtifactIntegrityError(
                "created directory changed while it was opened",
                detail=name,
            )
        os.fchmod(descriptor, mode)
        _verify_named_object(
            parent_fd,
            name,
            descriptor,
            description="created directory",
        )
        os.fsync(descriptor)
        os.fsync(parent_fd)
        result = descriptor
        descriptor = None
        return result
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        raise


def _remove_tree_fd(directory_fd: int) -> None:
    names: list[str] = []
    with os.scandir(directory_fd) as entries:
        names.extend(entry.name for entry in entries)
    for name in names:
        entry_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISDIR(entry_stat.st_mode):
            child_fd = os.open(
                name,
                os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                dir_fd=directory_fd,
            )
            try:
                opened = os.fstat(child_fd)
                if not _same_object(entry_stat, opened):
                    raise ArtifactIntegrityError(
                        "owned directory entry changed while it was opened",
                        detail=name,
                    )
                _remove_tree_fd(child_fd)
                _verify_named_object(
                    directory_fd,
                    name,
                    child_fd,
                    description="owned directory entry",
                )
                os.rmdir(name, dir_fd=directory_fd)
            finally:
                os.close(child_fd)
        else:
            if stat.S_ISLNK(entry_stat.st_mode):
                # Unlink the link itself; never follow it.
                os.unlink(name, dir_fd=directory_fd)
                continue
            if stat.S_ISREG(entry_stat.st_mode):
                item_fd = os.open(
                    name,
                    os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=directory_fd,
                )
                try:
                    opened = os.fstat(item_fd)
                    if not _same_object(entry_stat, opened):
                        raise ArtifactIntegrityError(
                            "owned file changed while it was opened",
                            detail=name,
                        )
                    _verify_named_object(
                        directory_fd,
                        name,
                        item_fd,
                        description="owned file",
                    )
                    os.unlink(name, dir_fd=directory_fd)
                finally:
                    os.close(item_fd)
                continue
            os.unlink(name, dir_fd=directory_fd)


def remove_tree_fd(directory_fd: int) -> None:
    """Remove a directory's children without following symlinks."""

    _remove_tree_fd(directory_fd)


def remove_owned_directory(
    path: os.PathLike[str] | str,
    *,
    purpose: str,
    command: str,
    target: os.PathLike[str] | str,
    nonce: str,
) -> None:
    """Remove only a marker-validated, explicitly named owned directory."""

    path_value = _lexical_absolute(path)
    target_value = _lexical_absolute(target)
    expected_name = owned_directory_name(purpose, target_value.name, nonce)
    if path_value.parent != target_value.parent or path_value.name != expected_name:
        raise ArtifactIntegrityError(
            "owned control directory name or parent does not match its target"
        )
    parent_fd = _open_anchored_parent(path_value)
    directory_fd: int | None = None
    try:
        directory_fd = _open_owned_directory(
            parent_fd,
            path=path_value,
            purpose=purpose,
            command=command,
            target=target_value,
            nonce=nonce,
        )
        _verify_named_object(
            parent_fd,
            path_value.name,
            directory_fd,
            description="owned control directory",
        )
        _verify_anchored_directory(
            path_value.parent,
            parent_fd,
            description="owned-directory parent",
        )
        _remove_tree_fd(directory_fd)
        _verify_named_object(
            parent_fd,
            path_value.name,
            directory_fd,
            description="owned control directory",
        )
        os.rmdir(path_value.name, dir_fd=parent_fd)
        os.fsync(parent_fd)
        _verify_anchored_directory(
            path_value.parent,
            parent_fd,
            description="owned-directory parent",
        )
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
        os.close(parent_fd)


@dataclass
class SiblingLock:
    target: Path
    path: Path
    fd: int
    shared: bool

    def close(self) -> None:
        if self.fd < 0:
            return
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "SiblingLock":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def acquire_sibling_lock(
    target: os.PathLike[str] | str,
    *,
    shared: bool,
    command: str,
) -> SiblingLock:
    """Acquire the persistent sibling lock without replacing its inode."""

    target_path = _lexical_absolute(target)
    parent_fd = _open_anchored_parent(target_path)
    lock_name = f"{target_path.name}.lock"
    try:
        lock_fd = os.open(
            lock_name,
            os.O_RDWR | os.O_CREAT | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        os.close(parent_fd)
        raise ConfigurationError(
            "cannot safely open sibling lock",
            detail=f"{lock_name}: {exc}",
        ) from exc
    lock_stat = os.fstat(lock_fd)
    try:
        named_lock = os.stat(
            lock_name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except OSError as exc:
        os.close(lock_fd)
        os.close(parent_fd)
        raise ConfigurationError(
            "cannot verify sibling lock",
            detail=f"{lock_name}: {exc}",
        ) from exc
    if (
        not stat.S_ISREG(lock_stat.st_mode)
        or lock_stat.st_nlink != 1
        or lock_stat.st_uid != os.getuid()
        or not _same_object(lock_stat, named_lock)
    ):
        os.close(lock_fd)
        os.close(parent_fd)
        raise ConfigurationError(
            "sibling lock is not a same-UID regular single-link file",
            detail=lock_name,
        )
    try:
        os.fsync(parent_fd)
        _verify_anchored_directory(
            target_path.parent,
            parent_fd,
            description="sibling-lock parent",
        )
    except BaseException:
        os.close(lock_fd)
        os.close(parent_fd)
        raise
    os.close(parent_fd)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        if not shared:
            diagnostics = canonical_json_bytes(
                {
                    "command": command,
                    "host": os.uname().nodename,
                    "pid": os.getpid(),
                    "start_time_ns": time.time_ns(),
                    "target": str(target_path),
                }
            )
            os.ftruncate(lock_fd, 0)
            os.lseek(lock_fd, 0, os.SEEK_SET)
            write_all(lock_fd, diagnostics)
            os.fsync(lock_fd)
    except BaseException:
        os.close(lock_fd)
        raise
    return SiblingLock(target_path, target_path.with_name(lock_name), lock_fd, shared)


@dataclass(frozen=True)
class SourceFileIdentity:
    device: int
    inode: int
    size: int
    mtime_ns: int

    def as_dict(self) -> dict[str, int]:
        return {
            "device": self.device,
            "inode": self.inode,
            "mtime_ns": self.mtime_ns,
            "size": self.size,
        }


@dataclass(frozen=True)
class SourceScan:
    path: Path
    sha256: str
    identity: SourceFileIdentity
    byte_count: int


def scan_utf8_source(
    path: os.PathLike[str] | str,
    *,
    reject_tabs: bool = True,
    chunk_bytes: int = 1024 * 1024,
) -> SourceScan:
    """Validate strict UTF-8 and public tab policy while hashing stable bytes."""

    import codecs

    source_path = _lexical_absolute(path)
    try:
        fd = open_regular_file(source_path)
    except ArtifactIntegrityError as exc:
        raise ConfigurationError(
            "cannot safely open source file",
            detail=f"{source_path}: {exc}",
        ) from exc
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ConfigurationError("source path is not a regular file", detail=str(source_path))
        byte_count = 0
        while True:
            block = os.read(fd, chunk_bytes)
            if not block:
                break
            byte_count += len(block)
            digest.update(block)
            try:
                text = decoder.decode(block, final=False)
            except UnicodeDecodeError as exc:
                raise ConfigurationError("source is not strict UTF-8", detail=str(exc)) from exc
            if reject_tabs and "\t" in text:
                raise ConfigurationError("public segmented-text source must not contain a tab")
        try:
            final_text = decoder.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise ConfigurationError("source is not strict UTF-8", detail=str(exc)) from exc
        if reject_tabs and "\t" in final_text:
            raise ConfigurationError("public segmented-text source must not contain a tab")
        after = os.fstat(fd)
    finally:
        os.close(fd)
    before_identity = SourceFileIdentity(
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    after_identity = SourceFileIdentity(
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if before_identity != after_identity or byte_count != before.st_size:
        raise ConfigurationError("source file changed while it was being validated")
    return SourceScan(source_path, digest.hexdigest(), before_identity, byte_count)


__all__ = [
    "CANONICAL_JSON_KWARGS",
    "OWNERSHIP_SCHEMA_VERSION",
    "Ownership",
    "SiblingLock",
    "SourceFileIdentity",
    "SourceScan",
    "acquire_sibling_lock",
    "atomic_publish_directory",
    "atomic_write_bytes",
    "atomic_write_bytes_at",
    "atomic_write_json",
    "atomic_write_json_at",
    "canonical_json_bytes",
    "create_directory_at",
    "create_owned_directory",
    "fsync_directory",
    "fsync_file",
    "fsync_tree",
    "open_anchored_directory",
    "open_anchored_parent",
    "open_directory",
    "open_or_create_anchored_directory",
    "open_or_create_anchored_parent",
    "open_regular_file",
    "open_validated_owned_directory",
    "owned_directory_name",
    "remove_tree_fd",
    "remove_owned_directory",
    "require_target_state",
    "scan_utf8_source",
    "sha256_bytes",
    "sha256_file",
    "validate_contained_path",
    "validate_owned_directory",
    "verify_anchored_directory",
    "verify_named_object",
    "write_all",
]
