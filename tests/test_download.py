"""A half-unpacked archive must not be taken for the finished data on the next run."""

import io
import tarfile

import pytest

from scripts import download


def fake_archive(url, path):
    with tarfile.open(path, "w:gz") as tar:
        for name in ["aclImdb/a.txt", "aclImdb/b.txt"]:
            tar.addfile(tarfile.TarInfo(name), io.BytesIO())


def test_interrupted_unpacking_is_not_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "DATA", tmp_path)
    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_archive)

    def breaks_off(tar, path, filter):
        tar.extract("aclImdb/a.txt", path, filter=filter)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(tarfile.TarFile, "extractall", breaks_off)
        with pytest.raises(KeyboardInterrupt):
            download.main()

    download.main()
    assert (tmp_path / "aclImdb" / "b.txt").exists()
