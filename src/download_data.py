"""Download the dataset from Hugging Face into data/raw/.

Run from the repo root:
    python -m src.download_data

Dataset page: https://huggingface.co/datasets/vrithea/signspeak-lite
Files that are already there and correct are not downloaded again.
"""
import hashlib
import shutil
import urllib.request

from . import config

# A fixed dataset version, so everyone trains on exactly the same data.
# After uploading new files to Hugging Face, update REVISION and the checksums.
REVISION = "5b200444bb9f58b626918b4dcac58c7f4bce9d08"
BASE_URL = f"https://huggingface.co/datasets/vrithea/signspeak-lite/resolve/{REVISION}"

# file name -> SHA-256 checksum
FILES = {
    "islr_subset.npz": "be54ac564624739ff24380d53f4ac614d4407d50cc45c169680b992df0034894",
    "islr_subset_meta.csv": "9081acf753426033ad0a6c0cd49e7ea7db66658f2cefef8381e7de63f1aa598d",
}


def sha256(path):
    """Checksum of a file, to check that it was downloaded completely."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(name, checksum):
    """Download one file to data/raw/, unless a correct copy is already there."""
    path = config.DATA_RAW / name
    if path.exists():
        if sha256(path) == checksum:
            print(f"{name}: already downloaded")
            return
        raise SystemExit(f"{path} is different from the published file. Move or delete it, then run this again.")

    print(f"{name}: downloading...")
    # Use a temporary name until the file is checked, so a stopped download is never used by mistake.
    partial = path.with_name(name + ".part")
    with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=60) as response, open(partial, "wb") as file:
        shutil.copyfileobj(response, file)

    if sha256(partial) != checksum:
        partial.unlink()
        raise SystemExit(f"{name}: the download is damaged. Run this again.")
    partial.replace(path)
    print(f"{name}: saved to {path}")


def main():
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        download(name, checksum)


if __name__ == "__main__":
    main()
