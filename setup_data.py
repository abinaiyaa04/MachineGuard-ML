from pathlib import Path
import hashlib
import sys
import zipfile
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/791/metropt%2B3%2Bdataset.zip"
ZIP_PATH = RAW / "metropt3_source.zip"


def find_csv():
    return next((p for p in RAW.rglob("*.csv") if p.name.lower() != "sample.csv"), None)


def download():
    temp = ZIP_PATH.with_suffix(".download")
    print("Downloading the official UCI MetroPT-3 archive (about 208 MB).")
    print("Please keep this terminal open until the download finishes. This download does not support resume.")
    try:
        with requests.get(URL, stream=True, timeout=(45, 180), headers={"User-Agent": "MachineGuard educational project"}) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            with temp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\rDownloaded {done/total:.1%} ({done/1024/1024:.1f} MB)", end="", flush=True)
        print()
        if not zipfile.is_zipfile(temp):
            raise ValueError("The server response is not a complete ZIP archive.")
        with zipfile.ZipFile(temp) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f"Archive integrity check failed at {bad}.")
        temp.replace(ZIP_PATH)
        print("Download verified.")
        return True
    except Exception as exc:
        temp.unlink(missing_ok=True)
        print(f"Download failed: {exc}")
        print("Open the official UCI page and download the ZIP in your browser:")
        print("https://archive.ics.uci.edu/dataset/791/metropt+3+dataset")
        print(f"Save the completed ZIP as: {ZIP_PATH}")
        return False


def main():
    existing = find_csv()
    if existing:
        print(f"Dataset already extracted: {existing}")
        return
    if not ZIP_PATH.exists() and not download():
        sys.exit(1)
    if not zipfile.is_zipfile(ZIP_PATH):
        print(f"{ZIP_PATH} is incomplete or invalid. Delete it and run this script again.")
        sys.exit(1)
    print("Extracting dataset. Please wait...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        bad = z.testzip()
        if bad:
            print(f"Corrupt archive member: {bad}")
            sys.exit(1)
        z.extractall(RAW)
    csv = find_csv()
    if not csv:
        print("No CSV file found after extraction. Check the UCI download.")
        sys.exit(1)
    import csv as csv_module
    with csv.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv_module.reader(handle), [])
    required = {"timestamp", "TP2", "TP3", "Oil_temperature", "Motor_current"}
    missing = required.difference(set(header))
    if missing:
        print(f"Downloaded CSV does not match MetroPT-3. Missing columns: {sorted(missing)}")
        sys.exit(1)
    if csv.stat().st_size < 50 * 1024 * 1024:
        print("The extracted CSV is unexpectedly small; the dataset may be incomplete.")
        sys.exit(1)
    print(f"Dataset ready: {csv}")
    print("Now run: python -m streamlit run app.py")


if __name__ == "__main__":
    main()
