"""Fetch the Large Movie Review Dataset (Maas et al., 2011) into data/."""

import pathlib
import tarfile
import urllib.request

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    if (DATA / "aclImdb").exists():
        print("already have data/aclImdb")
        return
    DATA.mkdir(exist_ok=True)
    archive = DATA / "aclImdb_v1.tar.gz"
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(DATA, filter="data")
    archive.unlink()
    print("saved data/aclImdb")


if __name__ == "__main__":
    main()
