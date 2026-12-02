"""Download the Credit Card Fraud Detection dataset into data/creditcard.csv.

Source: Kaggle dataset mlg-ulb/creditcardfraud (ULB Machine Learning Group).
- If Kaggle API credentials are configured (~/.kaggle/kaggle.json or the
  KAGGLE_USERNAME / KAGGLE_KEY environment variables), the Kaggle CLI is used.
- Otherwise the identical public copy hosted by TensorFlow is downloaded.
The file is then checked against its known SHA-256 hash, shape and fraud count.

Usage:  python scripts/download_data.py
"""
import hashlib
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "creditcard.csv"
KAGGLE_DATASET = "mlg-ulb/creditcardfraud"
MIRROR_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
EXPECTED_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def kaggle_available():
    has_creds = (Path.home() / ".kaggle" / "kaggle.json").exists() or (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    )
    return bool(has_creds) and shutil.which("kaggle") is not None


def download_from_kaggle():
    print(f"Downloading {KAGGLE_DATASET} with the Kaggle CLI ...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(DATA_DIR)],
        check=True,
    )
    zip_path = DATA_DIR / "creditcardfraud.zip"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract("creditcard.csv", DATA_DIR)
    zip_path.unlink()


def download_from_mirror():
    print(f"Kaggle credentials not found; downloading the public copy from\n  {MIRROR_URL}")
    urllib.request.urlretrieve(MIRROR_URL, CSV_PATH)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate():
    import pandas as pd

    digest = sha256(CSV_PATH)
    print("SHA-256:", digest, "(matches)" if digest == EXPECTED_SHA256 else "(DOES NOT MATCH expected hash)")
    df = pd.read_csv(CSV_PATH)
    assert df.shape == (284807, 31), f"Unexpected shape {df.shape}"
    assert int(df["Class"].sum()) == 492, "Unexpected number of fraud cases"
    print(f"Validated: {df.shape[0]:,} rows, {df.shape[1]} columns, {int(df['Class'].sum())} fraud cases")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    if CSV_PATH.exists():
        print(f"{CSV_PATH} already exists; skipping download.")
    elif kaggle_available():
        download_from_kaggle()
    else:
        download_from_mirror()
    validate()
