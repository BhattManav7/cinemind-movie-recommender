"""Download and extract official GroupLens MovieLens (ml-latest-small) ratings & TMDB links."""
import io
import os
import ssl
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

URLS = [
    "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    "http://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ratings_path = DATA_DIR / "ml-latest-small" / "ratings.csv"
    links_path = DATA_DIR / "ml-latest-small" / "links.csv"
    if ratings_path.exists() and links_path.exists():
        print(f"Already downloaded: {ratings_path}")
        return

    raw_bytes = None
    last_err = None
    for url in URLS:
        try:
            print(f"Fetching {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            if url.startswith("https://"):
                try:
                    import certifi
                    ctx = ssl.create_default_context(cafile=certifi.where())
                except Exception:
                    ctx = ssl.create_default_context()
                with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
                    raw_bytes = resp.read()
            else:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw_bytes = resp.read()
            if raw_bytes and len(raw_bytes) > 500_000:
                break
        except Exception as exc:
            print(f"Attempt failed ({url}): {exc}")
            last_err = exc

    if not raw_bytes:
        raise RuntimeError(f"Failed to download MovieLens dataset: {last_err}")

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        names = zf.namelist()
        assert "ml-latest-small/ratings.csv" in names, "Missing ratings.csv in archive"
        assert "ml-latest-small/links.csv" in names, "Missing links.csv in archive"
        zf.extractall(DATA_DIR)

    print(f"Extracted MovieLens to {DATA_DIR / 'ml-latest-small'}")
    print(f"ratings.csv size: {os.path.getsize(ratings_path):,} bytes")
    print(f"links.csv size:   {os.path.getsize(links_path):,} bytes")


if __name__ == "__main__":
    main()
