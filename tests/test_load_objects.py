from pathlib import Path

import pytest

import objaverse


def _record_download(uid, object_path, total_downloads, start_file_count):
    # Exclusive creation fails if two jobs are scheduled for the same object.
    with open(object_path, "x") as handle:
        handle.write(str(total_downloads))
    return uid, object_path


@pytest.mark.parametrize("processes", [1, 2])
def test_load_objects_downloads_each_normalized_uid_once(
    tmp_path, monkeypatch, processes
):
    paths = {uid: str(tmp_path / (uid + ".glb")) for uid in ("first", "second")}
    monkeypatch.setattr(objaverse, "_VERSIONED_PATH", str(tmp_path))
    monkeypatch.setattr(objaverse, "_load_object_paths", lambda: paths)
    monkeypatch.setattr(objaverse, "_download_object", _record_download)

    result = objaverse.load_objects(
        ["first.glb", "second", "first", "second"], processes
    )

    assert result == paths
    assert all(Path(path).read_text() == "2" for path in result.values())
