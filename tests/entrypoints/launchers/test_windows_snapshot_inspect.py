# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from pathlib import Path

import pytest

from vllm.snapshot.manifest import SnapshotSecurityError, read_manifest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows ACLs")


@pytest.mark.parametrize("exposed", ["ancestor", "snapshot", "manifest.json"])
def test_inspect_rejects_untrusted_access(tmp_path: Path, exposed: str):
    import ntsecuritycon as rights
    import win32security as security

    ancestor = tmp_path / "ancestor"
    ancestor.mkdir(mode=0o700)
    artifact = ancestor / "snapshot"
    artifact.mkdir(mode=0o700)
    manifest = artifact / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    path = {p.name: p for p in (ancestor, artifact, manifest)}[exposed]
    info = security.DACL_SECURITY_INFORMATION
    descriptor = security.GetNamedSecurityInfo(str(path), security.SE_FILE_OBJECT, info)
    acl = descriptor.GetSecurityDescriptorDacl()
    acl.AddAccessAllowedAce(
        security.ACL_REVISION,
        rights.FILE_DELETE_CHILD if path == ancestor else rights.FILE_GENERIC_READ,
        security.CreateWellKnownSid(security.WinWorldSid),
    )
    security.SetNamedSecurityInfo(
        str(path), security.SE_FILE_OBJECT, info, None, None, acl, None
    )

    with pytest.raises(SnapshotSecurityError, match="grants untrusted access") as error:
        read_manifest(artifact)
    assert str(error.value).endswith(str(path))


def test_inspect_rejects_junction_ancestor(tmp_path: Path):
    import _winapi

    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (real / "snapshot").mkdir(mode=0o700)
    junction = tmp_path / "junction"
    _winapi.CreateJunction(str(real), str(junction))

    with pytest.raises(SnapshotSecurityError, match="reparse point") as error:
        read_manifest(junction / "snapshot")
    assert str(error.value).endswith(str(junction))
