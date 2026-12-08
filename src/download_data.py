"""Step 0 - make sure the raw dataset is present and is the expected file.

The CSV is already committed in data/raw/ (the CC BY 4.0 license allows
redistribution with attribution). If it is missing, this script downloads it
from the UCI Machine Learning Repository. Either way the SHA-256 checksum is
verified, so every run uses exactly the same data.
"""
import hashlib
import io
import urllib.request
import zipfile

from src.config import DATA_SHA256, DATA_URL, RAW_CSV


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    print(f"  downloading {DATA_URL}")
    with urllib.request.urlopen(DATA_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = next(n for n in zf.namelist() if n.endswith("ai4i2020.csv"))
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        RAW_CSV.write_bytes(zf.read(member))


def main() -> None:
    if not RAW_CSV.exists():
        download()
    digest = sha256(RAW_CSV)
    if digest != DATA_SHA256:
        raise RuntimeError(
            f"Checksum mismatch for {RAW_CSV.name}: got {digest}, expected {DATA_SHA256}. "
            "Delete the file and run again to re-download it."
        )
    print(f"  data OK: {RAW_CSV.relative_to(RAW_CSV.parents[2])} (sha256 verified)")


if __name__ == "__main__":
    main()
