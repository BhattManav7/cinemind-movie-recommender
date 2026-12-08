"""TF-IDF Content-Based Filtering engine with rating-weighted user profiles & explainability."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class ContentRecommender:
    """L2-normalized TF-IDF content recommender across the 25k+ TMDB movie catalog."""

    def __init__(
        self,
        tfidf_matrix: csr_matrix,
        movie_ids: np.ndarray,
        vectorizer: TfidfVectorizer,
    ) -> None:
        self.tfidf_matrix = normalize(tfidf_matrix.tocsr(), axis=1, copy=False)
        self.movie_ids = np.asarray(movie_ids, dtype=np.int64)
        self.id_to_idx: dict[int, int] = {
            int(mid): idx for idx, mid in enumerate(self.movie_ids)
        }
        self.vectorizer = vectorizer
        self._feature_names: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        catalog_df: pd.DataFrame,
        max_features: int = 35000,
    ) -> "ContentRecommender":
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.85,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        tfidf_matrix = vectorizer.fit_transform(catalog_df["content_soup"])
        movie_ids = catalog_df["id"].to_numpy(dtype=np.int64)
        return cls(
            tfidf_matrix=tfidf_matrix,
            movie_ids=movie_ids,
            vectorizer=vectorizer,
        )

    def save(self, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        save_npz(artifacts_dir / "content_tfidf.npz", self.tfidf_matrix)
        joblib.dump(self.vectorizer, artifacts_dir / "content_vectorizer.pkl")
        with (artifacts_dir / "content_movie_ids.json").open("w", encoding="utf-8") as fh:
            json.dump(self.movie_ids.tolist(), fh)

    @classmethod
    def load(cls, artifacts_dir: Path) -> "ContentRecommender":
        tfidf_matrix = load_npz(artifacts_dir / "content_tfidf.npz")
        vectorizer = joblib.load(artifacts_dir / "content_vectorizer.pkl")
        with (artifacts_dir / "content_movie_ids.json").open("r", encoding="utf-8") as fh:
            movie_ids = np.asarray(json.load(fh), dtype=np.int64)
        return cls(
            tfidf_matrix=tfidf_matrix,
            movie_ids=movie_ids,
            vectorizer=vectorizer,
        )

    @property
    def feature_names(self) -> np.ndarray:
        if self._feature_names is None:
            self._feature_names = self.vectorizer.get_feature_names_out()
        return self._feature_names

    def build_user_profile(
        self,
        user_ratings: dict[int, float],
    ) -> np.ndarray | None:
        """
        Build an L2-normalized dense preference vector (1, D) from a user's rated movies.
        Positive ratings receive strong positive weight; disliked items (<2.25) gently push away.
        """
        if not user_ratings:
            return None

        valid_pairs = [
            (self.id_to_idx[mid], float(r))
            for mid, r in user_ratings.items()
            if mid in self.id_to_idx
        ]
        if not valid_pairs:
            return None

        indices = [p[0] for p in valid_pairs]
        ratings = np.array([p[1] for p in valid_pairs], dtype=np.float32)

        # Anchor baseline around 2.65 stars so 4.5-5.0 movies dominate taste representation
        weights = ratings - 2.65
        pos_w = np.maximum(weights, 0.0) ** 1.25
        weights = np.where(weights >= 0, pos_w, 0.25 * weights)
        if np.all(weights <= 0):
            weights = np.maximum(ratings, 0.1)

        sub_matrix = self.tfidf_matrix[indices]  # (M, D) sparse
        weighted_profile = np.asarray(sub_matrix.T.dot(weights)).ravel().astype(np.float32)
        norm = float(np.linalg.norm(weighted_profile))
        if norm <= 1e-8:
            return None
        return weighted_profile / norm

    def score_all_from_profile(self, profile_vec: np.ndarray) -> np.ndarray:
        """Cosine similarity between dense unit user profile (D,) and all 25k+ catalog items."""
        scores = self.tfidf_matrix.dot(profile_vec)
        return np.asarray(scores, dtype=np.float32).ravel()

    def similar_movies(
        self,
        movie_id: int,
        n: int = 12,
        exclude_ids: Iterable[int] | None = None,
    ) -> list[dict]:
        """Find top-N content-similar movies to a given TMDB movie_id with shared tag explanations."""
        if movie_id not in self.id_to_idx:
            return []
        seed_idx = self.id_to_idx[movie_id]
        seed_vec = self.tfidf_matrix[seed_idx]  # (1, D) sparse
        sims = np.asarray(self.tfidf_matrix.dot(seed_vec.T).toarray()).ravel().astype(np.float32)

        sims[seed_idx] = -1.0
        if exclude_ids:
            for eid in exclude_ids:
                eidx = self.id_to_idx.get(int(eid))
                if eidx is not None:
                    sims[eidx] = -1.0

        k = min(n, len(sims))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]

        seed_dense = seed_vec.toarray().ravel()
        results = []
        for idx in top_idx:
            cand_dense = self.tfidf_matrix[idx].toarray().ravel()
            overlap = seed_dense * cand_dense
            top_term_ids = np.argsort(-overlap)[:4]
            shared_terms = [
                str(self.feature_names[tid]).replace("_", " ")
                for tid in top_term_ids
                if overlap[tid] > 0.01 and not str(self.feature_names[tid]).startswith(("lang_", "studio_", "era_"))
            ]
            results.append(
                {
                    "movie_id": int(self.movie_ids[idx]),
                    "content_score": float(sims[idx]),
                    "shared_features": shared_terms[:3],
                }
            )
        return results
