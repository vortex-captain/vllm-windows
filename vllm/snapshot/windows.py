# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only access to a private snapshot manifest on Windows."""

import msvcrt
import os
from contextlib import ExitStack
from pathlib import Path

import ntsecuritycon as rights
import pywintypes
import win32api
import win32con
import win32file
import win32security as security

from vllm.snapshot.manifest import SnapshotSecurityError

# Other users may traverse ancestors and create siblings (e.g. on C:\), but
# must not be able to replace an existing component or change its permissions.
_SAFE_ANCESTOR_RIGHTS = (
    rights.FILE_GENERIC_READ
    | rights.FILE_GENERIC_EXECUTE
    | rights.FILE_ADD_FILE
    | rights.FILE_ADD_SUBDIRECTORY
)
_OWNER_RIGHTS = security.CreateWellKnownSid(security.WinCreatorOwnerRightsSid)
_VOLUME_NAME_NONE = 4  # GetFinalPathNameByHandle: path relative to the volume.


def _check_acl(
    handle: pywintypes.HANDLEType,
    path: Path,
    trusted: tuple[pywintypes.SIDType, ...],
    *,
    private: bool,
) -> None:
    descriptor = security.GetSecurityInfo(
        handle,
        security.SE_FILE_OBJECT,
        security.OWNER_SECURITY_INFORMATION | security.DACL_SECURITY_INFORMATION,
    )
    owner = descriptor.GetSecurityDescriptorOwner()
    if owner not in trusted:
        raise SnapshotSecurityError(f"snapshot path has an untrusted owner: {path}")
    acl = descriptor.GetSecurityDescriptorDacl()
    if acl is None:  # A NULL DACL grants everyone full access.
        raise SnapshotSecurityError(f"snapshot path has no DACL: {path}")
    for index in range(acl.GetAceCount()):
        ace = acl.GetAce(index)
        kind, flags = ace[0]
        if flags & security.INHERIT_ONLY_ACE or kind == security.ACCESS_DENIED_ACE_TYPE:
            continue
        if kind != security.ACCESS_ALLOWED_ACE_TYPE:
            raise SnapshotSecurityError(f"unsupported snapshot access rule: {path}")
        _, mask, sid = ace
        if sid == _OWNER_RIGHTS:  # Used by Python's mkdir(mode=0o700).
            sid = owner
        if sid not in trusted and (private or mask & ~_SAFE_ANCESTOR_RIGHTS):
            raise SnapshotSecurityError(
                f"snapshot path grants untrusted access: {path}"
            )


def open_private_manifest(directory: Path) -> int:
    """Return a CRT descriptor for the same file whose DACL was validated."""
    directory = Path(os.path.abspath(directory))
    manifest = directory / "manifest.json"
    if len(directory.drive) != 2 or any(":" in part for part in directory.parts[1:]):
        raise SnapshotSecurityError("snapshot inspection requires a local drive path")

    path = directory
    try:
        if (
            win32file.GetDriveType(directory.anchor) != win32file.DRIVE_FIXED
            or not win32api.GetVolumeInformation(directory.anchor)[3]
            & win32con.FILE_PERSISTENT_ACLS
        ):
            raise SnapshotSecurityError(
                "snapshot inspection requires a local drive with persistent ACLs"
            )
        with ExitStack() as stack:
            token = security.OpenProcessToken(
                win32api.GetCurrentProcess(), rights.TOKEN_QUERY
            )
            stack.callback(token.Close)
            trusted = (
                security.GetTokenInformation(token, security.TokenUser)[0],
                security.CreateWellKnownSid(security.WinLocalSystemSid),
                security.CreateWellKnownSid(security.WinBuiltinAdministratorsSid),
                security.LookupAccountName(None, r"NT SERVICE\TrustedInstaller")[0],
            )
            # Pin each ancestor before opening its child.
            # OPEN_REPARSE_POINT applies only to the final component of an open.
            for path in (*reversed(manifest.parents), manifest):
                is_file = path == manifest
                access = rights.READ_CONTROL | rights.FILE_READ_ATTRIBUTES
                if is_file:
                    access |= rights.FILE_READ_DATA
                handle = win32file.CreateFile(
                    "\\\\?\\" + str(path),
                    access,
                    win32file.FILE_SHARE_READ,
                    None,
                    win32file.OPEN_EXISTING,
                    win32file.FILE_FLAG_OPEN_REPARSE_POINT
                    | win32file.FILE_FLAG_BACKUP_SEMANTICS,
                    None,
                )
                stack.callback(handle.Close)
                if path == Path(directory.anchor) and (
                    win32file.GetFinalPathNameByHandle(handle, _VOLUME_NAME_NONE)
                    != "\\"
                ):
                    # A SUBST drive would hide ancestors from this walk.
                    raise SnapshotSecurityError(
                        "snapshot drive must name a volume root"
                    )
                attributes = win32file.GetFileInformationByHandle(handle)[0]
                if attributes & win32con.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise SnapshotSecurityError(
                        f"snapshot path is a reparse point: {path}"
                    )
                if bool(attributes & win32con.FILE_ATTRIBUTE_DIRECTORY) == is_file:
                    raise SnapshotSecurityError(
                        f"unexpected snapshot path type: {path}"
                    )
                _check_acl(handle, path, trusted, private=path in (directory, manifest))

            fd = msvcrt.open_osfhandle(
                int(handle), os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT
            )
            handle.Detach()  # The descriptor now owns the handle.
            return fd
    except pywintypes.error as error:
        raise SnapshotSecurityError(
            f"cannot open private snapshot at {path}: {error}"
        ) from error
