# /// script
# requires-python = ">=3.10"
# dependencies = ["pooch", "tqdm"]
# ///
"""
Download the training data archive and extract it to ``data/``.

The archive is downloaded once, checked against its SHA-256 hash and kept in
the user cache directory (``pooch.os_cache``); later runs only restore files
missing from ``data/``. When the archive changes (new ``DATA_SHA256``), it is
downloaded again and its files overwrite the local copies.

Usage: ``python download_data.py [--force]`` from any directory. Pooch is a
dependency of Eradiate, so the training environment already has it.
"""

import argparse
import zipfile
from pathlib import Path

import pooch

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://www.eradiate.eu/data/eradiate-training-20261202-data.zip"
DATA_SHA256 = "cee11543f1240df7563434d83c1953893a0012c215c3d41b2176e99edb3299d3"


def extract(force: bool):
    """
    Return a Pooch processor extracting the ``data/`` members of the archive
    to the repository root.

    Parameters
    ----------
    force : bool
        If ``True``, overwrite existing files even if the cached archive is
        reused.
    """

    def processor(fname: str, action: str, _) -> str:
        overwrite = force or action in {"download", "update"}
        with zipfile.ZipFile(fname) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.startswith("data/"):
                    continue
                target = ROOT / member.filename
                if overwrite or not target.exists():
                    archive.extract(member, ROOT)  # sanitizes ".." and absolute paths
                    print(f"extracted {member.filename}")
        return fname

    return processor


def main(force: bool = False) -> None:
    if "TODO" in (DATA_URL, DATA_SHA256):
        raise RuntimeError("DATA_URL and DATA_SHA256 are not set in download_data.py")
    pooch.retrieve(
        url=DATA_URL,
        known_hash=f"sha256:{DATA_SHA256}",
        path=pooch.os_cache("eradiate-training-20261202"),
        processor=extract(force),
        progressbar=True,
    )
    print(f"Data ready in {ROOT / 'data'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing files in data/"
    )
    main(**vars(parser.parse_args()))
