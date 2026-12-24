"""Fetch the Large Movie Review Dataset (Maas et al., 2011) into data/."""

import pathlib
import tarfile
import urllib.request

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    archive = DATA / "aclImdb_v1.tar.gz"
    # The archive is deleted last, so if it is still here the unpacking never finished.
    if (DATA / "aclImdb").exists() and not archive.exists():
        print("already have data/aclImdb")
        return
    DATA.mkdir(exist_ok=True)
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(DATA, filter="data")
    archive.unlink()
    print("saved data/aclImdb")


if __name__ == "__main__":
    main()
