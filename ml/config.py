"""Central configuration for the CineMind Hybrid Movie Recommendation System."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_TMDB_CSV = Path(
    os.getenv("MLR_RAW_TMDB_CSV", str(BASE_DIR / "TMDB_movie_dataset_v11.csv"))
)

# Primary artifacts folder inside project root, with workspace fallback when running in sandbox
LOCAL_ARTIFACTS_DIR = BASE_DIR / "artifacts"
FALLBACK_ARTIFACTS_DIR = Path(r"e:\System_External\resume_sources\cinemind_artifacts")


def get_artifacts_dir(for_write: bool = False) -> Path:
    env_dir = os.getenv("MLR_ARTIFACTS_DIR")
    if env_dir:
        return Path(env_dir)
    if for_write:
        try:
            LOCAL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            probe = LOCAL_ARTIFACTS_DIR / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return LOCAL_ARTIFACTS_DIR
        except OSError:
            FALLBACK_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            return FALLBACK_ARTIFACTS_DIR
    if (LOCAL_ARTIFACTS_DIR / "movies_catalog.parquet").exists() or (
        LOCAL_ARTIFACTS_DIR / "movies_catalog.pkl"
    ).exists():
        return LOCAL_ARTIFACTS_DIR
    if FALLBACK_ARTIFACTS_DIR.exists():
        return FALLBACK_ARTIFACTS_DIR
    return LOCAL_ARTIFACTS_DIR


# Catalog & model hyperparameters
MIN_VOTE_COUNT = int(os.getenv("MLR_MIN_VOTE_COUNT", "45"))
TFIDF_MAX_FEATURES = int(os.getenv("MLR_TFIDF_MAX_FEATURES", "35000"))
SVD_FACTORS = int(os.getenv("MLR_SVD_FACTORS", "48"))
SVD_EPOCHS = int(os.getenv("MLR_SVD_EPOCHS", "28"))
SVD_LR = float(os.getenv("MLR_SVD_LR", "0.012"))
SVD_REG = float(os.getenv("MLR_SVD_REG", "0.04"))
RANDOM_SEED = 42
