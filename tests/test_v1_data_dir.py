import gzip
import json
from pathlib import Path
from typing import get_type_hints

import pytest

import objaverse


@pytest.mark.parametrize("download_processes", [1, 2])
def test_v1_uses_custom_data_dir(tmp_path, monkeypatch, download_processes):
    cache_dir = tmp_path / "custom"
    default_dir = tmp_path / "default"
    monkeypatch.setattr(objaverse, "_VERSIONED_PATH", str(default_dir))

    object_path = "glbs/000-000/example.glb"
    fixtures = {
        "object-paths.json.gz": {"example": object_path},
        "metadata/000-000.json.gz": {"example": {"name": "Example"}},
        "lvis-annotations.json.gz": {"chair": ["example"]},
    }

    def fake_urlretrieve(url, filename):
        relative = url.split("/resolve/main/", 1)[1]
        path = Path(filename)
        assert cache_dir in path.parents
        if relative == object_path:
            path.write_bytes(b"test object")
        else:
            with gzip.open(path, "wt", encoding="utf-8") as file:
                json.dump(fixtures[relative], file)

    class InlinePool:
        def __init__(self, processes):
            assert processes == download_processes

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            pass

        def starmap(self, download, args):
            return [download(*item) for item in args]

    monkeypatch.setattr(objaverse.urllib.request, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(objaverse.multiprocessing, "Pool", InlinePool)

    assert objaverse.load_uids(data_dir=cache_dir) == ["example"]
    assert objaverse.load_annotations(["example"], data_dir=cache_dir) == {
        "example": {"name": "Example"}
    }
    assert objaverse.load_lvis_annotations(data_dir=cache_dir) == {"chair": ["example"]}
    objects = objaverse.load_objects(
        ["example"], download_processes, data_dir=cache_dir
    )
    assert objects == {"example": str(cache_dir / object_path)}
    assert Path(objects["example"]).read_bytes() == b"test object"
    assert objaverse.load_objects(["example.glb"], data_dir=cache_dir) == objects
    assert not default_dir.exists()


def test_v1_uses_default_data_dir_when_omitted(tmp_path, monkeypatch):
    monkeypatch.setattr(objaverse, "_VERSIONED_PATH", str(tmp_path))
    with gzip.open(tmp_path / "object-paths.json.gz", "wt", encoding="utf-8") as file:
        json.dump({"cached": "glbs/000-000/cached.glb"}, file)

    assert objaverse.load_uids() == ["cached"]


def test_v1_data_dir_type_hint_can_be_resolved():
    assert "data_dir" in get_type_hints(objaverse.load_uids)
