"""Regression tests for removing read-only .git directories on Windows."""

import os
import stat

from objaverse.xl.github import _rmtree


def test_rmtree_removes_readonly_files(tmp_path):
    git_dir = tmp_path / ".git" / "objects" / "pack"
    git_dir.mkdir(parents=True)
    pack_file = git_dir / "pack-abc.idx"
    pack_file.write_bytes(b"pack")
    # Git marks pack files read-only; plain shutil.rmtree then raises
    # PermissionError on Windows.
    os.chmod(pack_file, stat.S_IREAD)
    os.chmod(git_dir, stat.S_IREAD | stat.S_IEXEC)

    _rmtree(str(tmp_path / ".git"))

    assert not (tmp_path / ".git").exists()
