"""Data cleaning, feature engineering (25k+ TMDB catalog), and user-rating loader."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ml.config import (
    BASE_DIR,
    MIN_VOTE_COUNT,
    RANDOM_SEED,
    RAW_TMDB_CSV,
    get_artifacts_dir,
)


def _clean_phrase_tokens(raw_val: str, max_items: int = 8) -> list[str]:
    """Convert comma-separated phrases like 'Science Fiction, Action' -> ['science_fiction', 'action']."""
    if not isinstance(raw_val, str) or not raw_val.strip():
        return []
    tokens = []
    for part in raw_val.split(",")[:max_items]:
        cleaned = re.sub(r"[^a-z0-9]+", "_", part.strip().lower()).strip("_")
        if cleaned and len(cleaned) > 1:
            tokens.append(cleaned)
    return tokens


def _extract_decade_token(release_date: str) -> str:
    if not isinstance(release_date, str) or len(release_date) < 4:
        return ""
    year_str = release_date[:4]
    if not year_str.isdigit():
        return ""
    year = int(year_str)
    if 1920 <= year <= 2030:
        return f"era_{(year // 10) * 10}s"
    return ""


def prepare_tmdb_catalog(
    csv_path: Path = RAW_TMDB_CSV,
    min_vote_count: int = MIN_VOTE_COUNT,
    extra_tmdb_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Clean 1.5M+ raw TMDB dump into a high-quality ~26k-35k movie catalog with rich content soup."""
    usecols = [
        "id",
        "title",
        "vote_average",
        "vote_count",
        "status",
        "release_date",
        "runtime",
        "adult",
        "backdrop_path",
        "imdb_id",
        "original_language",
        "overview",
        "popularity",
        "poster_path",
        "tagline",
        "genres",
        "production_companies",
        "keywords",
    ]
    print(f"[1/3] Loading raw TMDB dataset from {csv_path} ...")
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)

    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).astype(float)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0).astype(float)
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce").fillna(0).astype(int)

    # Filter out invalid IDs, adult content, unreleased titles, and duplicates
    df = df.dropna(subset=["id", "title"]).copy()
    df["id"] = df["id"].astype(int)
    is_adult = df["adult"].astype(str).str.lower().isin(["true", "1"])
    df = df[~is_adult]

    keep_mask = (df["status"] == "Released") & (df["vote_count"] >= min_vote_count)
    if extra_tmdb_ids:
        keep_mask = keep_mask | df["id"].isin(extra_tmdb_ids)

    df = df[keep_mask].copy()
    df = df.sort_values(["vote_count", "popularity"], ascending=False)
    df = df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)

    # Fill missing strings cleanly
    for col in [
        "overview",
        "tagline",
        "genres",
        "keywords",
        "production_companies",
        "original_language",
        "release_date",
        "poster_path",
        "backdrop_path",
        "imdb_id",
    ]:
        df[col] = df[col].fillna("").astype(str)

    # Extract release year
    df["release_year"] = (
        pd.to_numeric(df["release_date"].str.slice(0, 4), errors="coerce")
        .fillna(0)
        .astype(int)
    )

    # IMDB Bayesian Weighted Rating: WR = (v/(v+m))*R + (m/(v+m))*C
    C = float(df["vote_average"].mean())
    m = float(df["vote_count"].quantile(0.75))
    v = df["vote_count"].astype(float)
    R = df["vote_average"].astype(float)
    df["weighted_rating"] = ((v / (v + m)) * R + (m / (v + m)) * C).round(4)

    # Build weighted content soup for TF-IDF Content-Based Filtering
    print(f"[2/3] Engineering weighted content features across {len(df):,} movies ...")
    soups = []
    for row in df.itertuples(index=False):
        genre_toks = _clean_phrase_tokens(row.genres, max_items=6)
        kw_toks = _clean_phrase_tokens(row.keywords, max_items=15)
        studio_toks = [f"studio_{t}" for t in _clean_phrase_tokens(row.production_companies, max_items=3)]
        lang_tok = f"lang_{row.original_language.strip().lower()}" if row.original_language else ""
        era_tok = _extract_decade_token(row.release_date)
        overview_clean = re.sub(r"[^a-zA-Z0-9\s]", " ", f"{row.tagline} {row.overview}").lower()

        # Boost genres (3x) and keywords (2x) relative to raw plot prose
        parts = (
            genre_toks * 3
            + kw_toks * 2
            + studio_toks
            + ([lang_tok] * 2 if lang_tok else [])
            + ([era_tok] if era_tok else [])
            + [overview_clean]
        )
        soups.append(" ".join(parts))

    df["content_soup"] = soups
    print(f"      Catalog ready: {len(df):,} movies (Bayesian C={C:.2f}, m={m:.0f} votes).")
    return df


def load_or_build_ratings(catalog_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Load real MovieLens ratings mapped to TMDB IDs if available in data/,
    otherwise synthesize a realistic TMDB-grounded interaction matrix with
    power-law long-tail sparsity, user biases, and latent content affinities.
    """
    ml_dir = BASE_DIR / "data" / "ml-latest-small"
    direct_ratings = BASE_DIR / "data" / "ratings.csv"

    catalog_ids = set(catalog_df["id"].tolist())

    if (ml_dir / "ratings.csv").exists() and (ml_dir / "links.csv").exists():
        print("[3/3] Loading official MovieLens ratings & mapping movieId -> tmdbId ...")
        ratings = pd.read_csv(ml_dir / "ratings.csv")
        links = pd.read_csv(ml_dir / "links.csv").dropna(subset=["tmdbId"])
        links["tmdbId"] = links["tmdbId"].astype(int)
        merged = ratings.merge(links[["movieId", "tmdbId"]], on="movieId", how="inner")
        merged = merged.rename(columns={"userId": "user_id", "tmdbId": "movie_id"})
        merged = merged[merged["movie_id"].isin(catalog_ids)][["user_id", "movie_id", "rating"]]
        merged = merged.groupby(["user_id", "movie_id"], as_index=False)["rating"].mean()
        return merged, "movielens_official"

    if direct_ratings.exists():
        print(f"[3/3] Loading ratings from {direct_ratings} ...")
        ratings = pd.read_csv(direct_ratings)
        ratings = ratings[ratings["movie_id"].isin(catalog_ids)][["user_id", "movie_id", "rating"]]
        return ratings, "custom_ratings_csv"

    print("[3/3] Generating TMDB-grounded user-movie interaction benchmark (1,200 users) ...")
    rng = np.random.default_rng(RANDOM_SEED)

    # Extract 28 latent content/genre dimensions from the real TMDB catalog so user preferences
    # align genuinely with movie genres, themes, eras, and real TMDB vote_average priors
    vec = TfidfVectorizer(max_features=8000, stop_words="english", min_df=5)
    X_tfidf = vec.fit_transform(catalog_df["content_soup"])
    svd_latent = TruncatedSVD(n_components=28, random_state=RANDOM_SEED)
    item_factors = normalize(svd_latent.fit_transform(X_tfidf), axis=1).astype(np.float32)

    movie_ids = catalog_df["id"].to_numpy()
    n_items = len(movie_ids)

    # Base item quality on 0.5-5.0 star scale anchored to real TMDB Bayesian weighted_rating (0-10 -> 0-5)
    item_base_star = np.clip(catalog_df["weighted_rating"].to_numpy() / 2.0, 1.5, 4.7).astype(np.float32)

    # Steep Zipf / power-law exposure on top ~9,500 titles so ~68% of the 28k+ catalog remains
    # unrated cold-start long-tail (mirroring real-world streaming catalog sparsity!)
    warm_pool_size = min(9600, n_items)
    vote_counts = catalog_df["vote_count"].to_numpy(dtype=np.float64)
    pop_weights = np.zeros(n_items, dtype=np.float64)
    pop_weights[:warm_pool_size] = np.power(np.maximum(vote_counts[:warm_pool_size], 1.0), 0.78)
    pop_weights /= pop_weights.sum()

    n_users = 1200
    records: list[tuple[int, int, float]] = []

    for u in range(1, n_users + 1):
        # User activity follows log-normal distribution (25 to 260 rated movies, mean ~105)
        n_rated = int(np.clip(rng.lognormal(mean=4.52, sigma=0.48), 25, 260))
        # User taste vector concentrated around 2-3 favorite thematic clusters
        anchor_items = rng.choice(min(3000, n_items), size=3, replace=False)
        taste_vec = item_factors[anchor_items].mean(axis=0) + rng.normal(0, 0.18, size=28)
        taste_norm = np.linalg.norm(taste_vec)
        if taste_norm > 0:
            taste_vec = (taste_vec / taste_norm).astype(np.float32)

        # Personal rating bias (strict vs generous rater)
        user_bias = float(rng.normal(0.0, 0.42))

        # Users watch movies proportional to popularity * exp(affinity)
        affinities = item_factors @ taste_vec  # [-1, 1]
        watch_probs = pop_weights * np.exp(2.4 * affinities)
        watch_probs /= watch_probs.sum()

        chosen_idx = rng.choice(n_items, size=n_rated, replace=False, p=watch_probs)

        # True noisy human rating on 0.5-star increments
        centered_aff = affinities[chosen_idx] - affinities.mean()
        raw_stars = (
            item_base_star[chosen_idx]
            + user_bias
            + 2.35 * centered_aff
            + rng.normal(0.0, 0.52, size=n_rated)
        )
        rounded_stars = np.clip(np.round(raw_stars * 2.0) / 2.0, 0.5, 5.0)

        for idx, star in zip(chosen_idx, rounded_stars):
            records.append((u, int(movie_ids[idx]), float(star)))

    ratings_df = pd.DataFrame(records, columns=["user_id", "movie_id", "rating"])
    covered_warm = ratings_df["movie_id"].nunique()
    print(
        f"      Generated {len(ratings_df):,} ratings across {n_users:,} users & "
        f"{covered_warm:,}/{n_items:,} warm items ({100.0 * covered_warm / n_items:.1f}% warm coverage)."
    )
    return ratings_df, "tmdb_grounded_interactions"


def run_data_prep() -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    artifacts_dir = get_artifacts_dir(for_write=True)
    catalog_df = prepare_tmdb_catalog()
    ratings_df, source_tag = load_or_build_ratings(catalog_df)

    catalog_df.to_pickle(artifacts_dir / "movies_catalog.pkl")
    ratings_df.to_pickle(artifacts_dir / "ratings_interactions.pkl")
    print(f"Saved prepared catalog & ratings ({source_tag}) to {artifacts_dir}")
    return catalog_df, ratings_df, artifacts_dir


if __name__ == "__main__":
    run_data_prep()
