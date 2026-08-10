"""Stdlib-only ownership and quarantine cleanup for test-created paths.

The helpers in this module never discover cleanup roots.  A caller must retain
the identity captured when it created a path.  Cleanup first binds an open file
descriptor to that identity, atomically moves the exact name to a private
same-parent quarantine, verifies the move still names the opened object, and
only then removes its contents through directory-relative operations.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import errno
import os
import secrets
import stat
from typing import Callable, Iterable


_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


@dataclass(frozen=True, slots=True)
class OwnedIdentity:
    """The stable fields needed to bind cleanup to one created object."""

    device: int
    inode: int
    file_type: int
    uid: int

    @classmethod
    def from_stat(cls, observed: os.stat_result) -> "OwnedIdentity":
        return cls(
            device=observed.st_dev,
            inode=observed.st_ino,
            file_type=stat.S_IFMT(observed.st_mode),
            uid=observed.st_uid,
        )

    def matches(self, observed: os.stat_result) -> bool:
        return (
            observed.st_dev == self.device
            and observed.st_ino == self.inode
            and stat.S_IFMT(observed.st_mode) == self.file_type
            and observed.st_uid == self.uid
        )


def _validate_simple_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\x00" in name
    ):
        raise AssertionError("cleanup target name is unsafe")


def _supported_identity(
    observed: os.stat_result,
    *,
    description: str,
    allow_symlink: bool = False,
) -> OwnedIdentity:
    if stat.S_ISLNK(observed.st_mode) and not allow_symlink:
        raise AssertionError(f"{description} is a symlink")
    if not (
        stat.S_ISDIR(observed.st_mode)
        or stat.S_ISREG(observed.st_mode)
        or (allow_symlink and stat.S_ISLNK(observed.st_mode))
    ):
        raise AssertionError(f"{description} is a special filesystem object")
    if observed.st_uid != os.getuid():
        raise AssertionError(f"{description} is not owned by the current uid")
    return OwnedIdentity.from_stat(observed)


def capture_identity_at(
    parent_fd: int,
    name: str,
    *,
    description: str,
) -> OwnedIdentity:
    """Capture one safe named object's identity beneath an open parent."""

    _validate_simple_name(name)
    observed = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    return _supported_identity(observed, description=description)


def _open_bound_object(
    parent_fd: int,
    name: str,
    expected: OwnedIdentity,
    *,
    description: str,
) -> int:
    before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    _supported_identity(before, description=description)
    if not expected.matches(before):
        raise AssertionError(f"{description} was replaced before cleanup")
    flags = os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC
    if stat.S_ISDIR(before.st_mode):
        flags |= _O_DIRECTORY
    descriptor = os.open(name, flags, dir_fd=parent_fd)
    try:
        opened = os.fstat(descriptor)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not expected.matches(opened) or not expected.matches(after):
            raise AssertionError(f"{description} changed while it was opened")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def open_relative_directory(
    root_fd: int,
    parts: Iterable[str],
    *,
    expected_identities: dict[str, OwnedIdentity] | None = None,
    description: str,
) -> int:
    """Open a relative directory chain without following or reopening names."""

    current_fd = os.dup(root_fd)
    prefix: list[str] = []
    try:
        for name in parts:
            _validate_simple_name(name)
            prefix.append(name)
            observed = os.stat(
                name,
                dir_fd=current_fd,
                follow_symlinks=False,
            )
            if stat.S_ISLNK(observed.st_mode) or not stat.S_ISDIR(
                observed.st_mode
            ):
                raise AssertionError(
                    f"{description} contains an unsafe directory component"
                )
            expected = (
                None
                if expected_identities is None
                else expected_identities.get("/".join(prefix))
            )
            if expected is not None and not expected.matches(observed):
                raise AssertionError(
                    f"{description} directory component was replaced"
                )
            child_fd = os.open(
                name,
                os.O_RDONLY
                | _O_DIRECTORY
                | _O_NOFOLLOW
                | _O_CLOEXEC,
                dir_fd=current_fd,
            )
            opened = os.fstat(child_fd)
            after = os.stat(
                name,
                dir_fd=current_fd,
                follow_symlinks=False,
            )
            if (
                opened.st_dev != observed.st_dev
                or opened.st_ino != observed.st_ino
                or after.st_dev != observed.st_dev
                or after.st_ino != observed.st_ino
                or (
                    expected is not None
                    and not expected.matches(opened)
                )
            ):
                os.close(child_fd)
                raise AssertionError(
                    f"{description} directory component changed while opened"
                )
            os.close(current_fd)
            current_fd = child_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def logical_tree_size_fd(directory_fd: int, *, description: str) -> int:
    """Count live logical payload bytes without following any owned symlink."""

    total = 0
    with os.scandir(directory_fd) as iterator:
        entries = sorted(iterator, key=lambda item: item.name)
    for entry in entries:
        try:
            observed = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(observed.st_mode):
            identity = _supported_identity(
                observed,
                description=f"{description}/{entry.name}",
            )
            try:
                child_fd = _open_bound_object(
                    directory_fd,
                    entry.name,
                    identity,
                    description=f"{description}/{entry.name}",
                )
            except FileNotFoundError:
                continue
            try:
                total += logical_tree_size_fd(
                    child_fd,
                    description=f"{description}/{entry.name}",
                )
                after = os.stat(
                    entry.name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
                if not identity.matches(after):
                    raise AssertionError(
                        f"{description}/{entry.name} changed during accounting"
                    )
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(observed.st_mode) or stat.S_ISLNK(observed.st_mode):
            total += observed.st_size
        elif not (
            stat.S_ISFIFO(observed.st_mode)
            or stat.S_ISSOCK(observed.st_mode)
            or stat.S_ISCHR(observed.st_mode)
            or stat.S_ISBLK(observed.st_mode)
        ):
            raise AssertionError(
                f"{description}/{entry.name} has an unknown filesystem type"
            )
    return total


def _private_quarantine_name(parent_fd: int) -> str:
    for _ in range(128):
        name = f".owned-cleanup-{secrets.token_hex(16)}"
        try:
            os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return name
    raise AssertionError("could not allocate a private cleanup quarantine")


def atomic_rename_noreplace_at(
    parent_fd: int,
    source_name: str,
    target_name: str,
) -> None:
    """Atomically rename one entry without replacing an existing target."""

    _validate_simple_name(source_name)
    _validate_simple_name(target_name)
    if source_name == target_name:
        raise AssertionError("exclusive cleanup rename requires distinct names")
    libc = ctypes.CDLL(None, use_errno=True)
    source = os.fsencode(source_name)
    target = os.fsencode(target_name)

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
        if (
            renameatx_np(
                parent_fd,
                source,
                parent_fd,
                target,
                0x00000004,
            )
            == 0
        ):
            return
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target_name)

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
        if renameat2(parent_fd, source, parent_fd, target, 1) == 0:
            return
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target_name)

    raise OSError(
        errno.ENOTSUP,
        "host lacks an exclusive atomic cleanup rename",
    )


def _move_to_private_quarantine(parent_fd: int, source_name: str) -> str:
    for _ in range(128):
        quarantine_name = _private_quarantine_name(parent_fd)
        try:
            atomic_rename_noreplace_at(
                parent_fd,
                source_name,
                quarantine_name,
            )
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                continue
            raise
        return quarantine_name
    raise AssertionError(
        "private cleanup quarantine repeatedly collided with existing names"
    )


def _restore_quarantine_if_possible(
    parent_fd: int,
    quarantine_name: str,
    original_name: str,
) -> None:
    try:
        atomic_rename_noreplace_at(
            parent_fd,
            quarantine_name,
            original_name,
        )
        os.fsync(parent_fd)
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno != errno.EEXIST:
            raise


def _refuse_recreated_original(
    parent_fd: int,
    original_name: str,
    *,
    description: str,
) -> None:
    try:
        os.stat(
            original_name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    raise AssertionError(
        f"{description} original name was recreated during cleanup"
    )


def _preflight_directory_contents(
    directory_fd: int,
    *,
    description: str,
) -> None:
    """Refuse unsafe descendants before cleanup mutates any owned name."""

    with os.scandir(directory_fd) as iterator:
        names = sorted(entry.name for entry in iterator)
    for name in names:
        entry_description = f"{description}/{name}"
        try:
            observed = os.stat(
                name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        identity = _supported_identity(
            observed,
            description=entry_description,
            allow_symlink=True,
        )
        if identity.file_type != stat.S_IFDIR:
            continue
        child_fd = _open_bound_object(
            directory_fd,
            name,
            identity,
            description=entry_description,
        )
        try:
            _preflight_directory_contents(
                child_fd,
                description=entry_description,
            )
            after = os.stat(
                name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
            if not identity.matches(after):
                raise AssertionError(
                    f"{entry_description} changed during cleanup preflight"
                )
        finally:
            os.close(child_fd)


def _cleanup_entry_order(name: str) -> tuple[int, str]:
    if name == "OWNERSHIP.json":
        return (2, name)
    if name == "OWNED-PATHS.json":
        return (1, name)
    return (0, name)


def _remove_directory_contents(directory_fd: int, *, description: str) -> None:
    with os.scandir(directory_fd) as iterator:
        entries = sorted(
            iterator,
            key=lambda item: _cleanup_entry_order(item.name),
        )
    for entry in entries:
        identity = _supported_identity(
            entry.stat(follow_symlinks=False),
            description=f"{description}/{entry.name}",
            allow_symlink=True,
        )
        if identity.file_type == stat.S_IFLNK:
            _quarantine_remove_symlink_at(
                directory_fd,
                entry.name,
                identity,
                description=f"{description}/{entry.name}",
            )
        else:
            quarantine_remove_at(
                directory_fd,
                entry.name,
                identity,
                description=f"{description}/{entry.name}",
            )
    with os.scandir(directory_fd) as iterator:
        if next(iterator, None) is not None:
            raise AssertionError(
                f"{description} changed while its owned contents were removed"
            )


def _quarantine_remove_symlink_at(
    parent_fd: int,
    name: str,
    expected: OwnedIdentity,
    *,
    description: str,
) -> None:
    before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if not expected.matches(before) or not stat.S_ISLNK(before.st_mode):
        raise AssertionError(f"{description} was replaced before cleanup")
    quarantine_name = ""
    renamed = False
    try:
        quarantine_name = _move_to_private_quarantine(parent_fd, name)
        renamed = True
        quarantined = os.stat(
            quarantine_name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if not expected.matches(quarantined):
            raise AssertionError(
                f"{description} changed during private quarantine"
            )
        os.unlink(quarantine_name, dir_fd=parent_fd)
        renamed = False
        os.fsync(parent_fd)
        _refuse_recreated_original(
            parent_fd,
            name,
            description=description,
        )
    except BaseException:
        if renamed:
            _restore_quarantine_if_possible(
                parent_fd,
                quarantine_name,
                name,
            )
        raise


def quarantine_remove_at(
    parent_fd: int,
    name: str,
    expected: OwnedIdentity,
    *,
    description: str,
    validate_opened: Callable[[int], None] | None = None,
) -> None:
    """Atomically quarantine and remove exactly ``expected`` beneath ``parent_fd``.

    If a namespace race is observed, the moved object is restored to its
    original name when that can be done without replacing anything.  Otherwise
    it remains under its private quarantine name as preserved failure evidence.
    """

    _validate_simple_name(name)
    descriptor = _open_bound_object(
        parent_fd,
        name,
        expected,
        description=description,
    )
    quarantine_name = ""
    renamed = False
    try:
        if validate_opened is not None:
            validate_opened(descriptor)
        opened = os.fstat(descriptor)
        if stat.S_ISDIR(opened.st_mode):
            _preflight_directory_contents(
                descriptor,
                description=description,
            )
        before_rename = os.stat(
            name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if not expected.matches(before_rename):
            raise AssertionError(f"{description} changed before quarantine")
        quarantine_name = _move_to_private_quarantine(parent_fd, name)
        renamed = True
        quarantined = os.stat(
            quarantine_name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        opened = os.fstat(descriptor)
        if not expected.matches(quarantined) or not expected.matches(opened):
            raise AssertionError(
                f"{description} changed during private quarantine"
            )
        if stat.S_ISDIR(opened.st_mode):
            _remove_directory_contents(
                descriptor,
                description=description,
            )
            final = os.stat(
                quarantine_name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
            if not expected.matches(final):
                raise AssertionError(
                    f"{description} changed before quarantined removal"
                )
            os.rmdir(quarantine_name, dir_fd=parent_fd)
        else:
            final = os.stat(
                quarantine_name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
            if not expected.matches(final):
                raise AssertionError(
                    f"{description} changed before quarantined removal"
                )
            os.unlink(quarantine_name, dir_fd=parent_fd)
        renamed = False
        os.fsync(parent_fd)
        _refuse_recreated_original(
            parent_fd,
            name,
            description=description,
        )
    except BaseException:
        if renamed:
            _restore_quarantine_if_possible(
                parent_fd,
                quarantine_name,
                name,
            )
        raise
    finally:
        os.close(descriptor)
