"""Dual-Pool Weighted Hybrid Recommender (Biased SVD CF + TF-IDF CBF + Cold-Start Fusion)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from ml.cf_model import BiasedSVDRecommender
from ml.config import get_artifacts_dir
from ml.content_model import ContentRecommender


@dataclass
class HybridWeights:
    cf_weight: float = 0.62
    cbf_weight: float = 0.30
    quality_weight: float = 0.08
    cold_start_slots: int = 2  # Dedicated long-tail discovery slots per Top-10/12 feed


class HybridRecommender:
    """
    Production Hybrid Recommender combining:
      1. Biased SVD Collaborative Filtering (user/item biases + 48 latent factors)
      2. L2-normalized TF-IDF Content-Based Filtering across all 29,900+ TMDB titles
      3. IMDB Bayesian Weighted Rating quality prior + online SVD fold-in for live web users
    """

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        cf_model: BiasedSVDRecommender,
        content_model: ContentRecommender,
        weights: HybridWeights | None = None,
    ) -> None:
        self.catalog_df = catalog_df.reset_index(drop=True)
        self.cf = cf_model
        self.content = content_model
        self.weights = weights or HybridWeights()

        self.movie_ids = self.catalog_df["id"].to_numpy(dtype=np.int64)
        self.id_to_cat_idx: dict[int, int] = {
            int(mid): idx for idx, mid in enumerate(self.movie_ids)
        }

        # Precompute normalized Bayesian quality prior [0, 1] across full catalog
        wr = self.catalog_df["weighted_rating"].to_numpy(dtype=np.float32)
        wr_min, wr_max = float(wr.min()), float(wr.max())
        self.quality_norm = (wr - wr_min) / max(wr_max - wr_min, 1e-6)

        # Track which catalog indices are warm (present in CF matrix) vs cold-start long-tail
        self.warm_cat_mask = np.array(
            [int(mid) in self.cf.item_to_idx for mid in self.movie_ids],
            dtype=bool,
        )

        # Map CF item order -> catalog index for O(1) vectorized alignment
        self.cf_to_cat_idx = np.array(
            [self.id_to_cat_idx.get(int(mid), -1) for mid in self.cf.idx_to_item],
            dtype=np.int32,
        )

        # Precompute normalized SVD item latent vectors for hybrid item-to-item similarity
        if self.cf.item_factors.size > 0:
            self._cf_item_factors_norm = normalize(self.cf.item_factors, axis=1)
        else:
            self._cf_item_factors_norm = np.empty((0, 1), dtype=np.float32)

    @classmethod
    def load(cls, artifacts_dir: Path | None = None) -> "HybridRecommender":
        adir = artifacts_dir or get_artifacts_dir(for_write=False)
        catalog_df = pd.read_pickle(adir / "movies_catalog.pkl")
        cf_model = BiasedSVDRecommender.load(adir)
        content_model = ContentRecommender.load(adir)

        weights = HybridWeights()
        meta_path = adir / "hybrid_meta.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            w_cfg = meta.get("weights", {})
            weights = HybridWeights(
                cf_weight=float(w_cfg.get("cf_weight", 0.62)),
                cbf_weight=float(w_cfg.get("cbf_weight", 0.30)),
                quality_weight=float(w_cfg.get("quality_weight", 0.08)),
                cold_start_slots=int(w_cfg.get("cold_start_slots", 2)),
            )
        return cls(
            catalog_df=catalog_df,
            cf_model=cf_model,
            content_model=content_model,
            weights=weights,
        )

    @staticmethod
    def _robust_normalize(arr: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
        """Percentile-clipped [0, 1] scaling so extreme outliers don't squash score resolution."""
        out = np.zeros_like(arr, dtype=np.float32)
        subset = arr[valid_mask] if valid_mask is not None else arr
        if subset.size == 0:
            return out
        lo = float(np.percentile(subset, 2.0))
        hi = float(np.percentile(subset, 99.5))
        if hi <= lo + 1e-6:
            lo, hi = float(subset.min()), float(subset.max())
        if hi <= lo + 1e-6:
            return out
        scaled = (arr - lo) / (hi - lo)
        return np.clip(scaled, 0.0, 1.0).astype(np.float32)

    def _compute_hybrid_catalog_scores(
        self,
        user_ratings: dict[int, float],
        cf_warm_scores: np.ndarray,
        cf_weight: float | None = None,
        cbf_weight: float | None = None,
        quality_weight: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute unified scores across ALL 29,900+ catalog movies:
          returns (hybrid_scores, cf_full_stars, cbf_raw_cosines)
        """
        w_cf = self.weights.cf_weight if cf_weight is None else cf_weight
        w_cbf = self.weights.cbf_weight if cbf_weight is None else cbf_weight
        w_q = self.weights.quality_weight if quality_weight is None else quality_weight

        n_cat = len(self.movie_ids)
        cf_full_stars = np.full(n_cat, -1.0, dtype=np.float32)
        valid_cf_map = self.cf_to_cat_idx >= 0
        cf_full_stars[self.cf_to_cat_idx[valid_cf_map]] = cf_warm_scores[valid_cf_map]

        warm_valid = cf_full_stars > 0
        cf_norm = self._robust_normalize(cf_full_stars, valid_mask=warm_valid)

        profile = self.content.build_user_profile(user_ratings)
        if profile is not None:
            cbf_cos = self.content.score_all_from_profile(profile)
            cbf_norm = self._robust_normalize(cbf_cos)
        else:
            cbf_cos = np.zeros(n_cat, dtype=np.float32)
            cbf_norm = np.zeros(n_cat, dtype=np.float32)

        hybrid_scores = np.zeros(n_cat, dtype=np.float32)
        # Warm items: weighted blend of CF + CBF + Bayesian Quality
        hybrid_scores[warm_valid] = (
            w_cf * cf_norm[warm_valid]
            + w_cbf * cbf_norm[warm_valid]
            + w_q * self.quality_norm[warm_valid]
        )
        # Cold-start items (0 CF ratings): scored via Content Profile + Bayesian Quality
        cold_mask = ~self.warm_cat_mask
        hybrid_scores[cold_mask] = (
            0.82 * cbf_norm[cold_mask] + 0.18 * self.quality_norm[cold_mask]
        )

        # Exclude already-rated movies
        for mid in user_ratings:
            cidx = self.id_to_cat_idx.get(int(mid))
            if cidx is not None:
                hybrid_scores[cidx] = -1.0

        return hybrid_scores, cf_full_stars, cbf_cos

    def recommend_for_user(
        self,
        user_id: int,
        n: int = 10,
        include_cold_start: bool = True,
        cf_weight: float | None = None,
        cbf_weight: float | None = None,
    ) -> list[dict]:
        """Personalized Top-N hybrid recommendations for an existing user_id."""
        user_ratings = self.cf.user_history.get(int(user_id), {})
        _, cf_warm_scores = self.cf.score_all_warm_items(int(user_id), exclude_rated=True)
        return self._select_and_format(
            user_ratings=user_ratings,
            cf_warm_scores=cf_warm_scores,
            n=n,
            include_cold_start=include_cold_start,
            cf_weight=cf_weight,
            cbf_weight=cbf_weight,
        )

    def recommend_from_session(
        self,
        session_ratings: dict[int, float],
        n: int = 12,
        include_cold_start: bool = True,
        cf_weight: float | None = None,
        cbf_weight: float | None = None,
    ) -> list[dict]:
        """
        Real-time personalized hybrid recommendations for a live web-app user
        given {tmdb_movie_id: star_rating_0.5_to_5.0}.
        """
        _, cf_warm_scores = self.cf.fold_in_session_ratings(session_ratings)
        return self._select_and_format(
            user_ratings=session_ratings,
            cf_warm_scores=cf_warm_scores,
            n=n,
            include_cold_start=include_cold_start,
            cf_weight=cf_weight,
            cbf_weight=cbf_weight,
        )

    def _select_and_format(
        self,
        user_ratings: dict[int, float],
        cf_warm_scores: np.ndarray,
        n: int,
        include_cold_start: bool,
        cf_weight: float | None,
        cbf_weight: float | None,
    ) -> list[dict]:
        hybrid_scores, cf_full_stars, cbf_cos = self._compute_hybrid_catalog_scores(
            user_ratings=user_ratings,
            cf_warm_scores=cf_warm_scores,
            cf_weight=cf_weight,
            cbf_weight=cbf_weight,
        )

        if not include_cold_start:
            scores = hybrid_scores.copy()
            scores[~self.warm_cat_mask] = -1.0
            k = min(n, int(np.sum(scores > 0)))
            if k <= 0:
                return []
            top_idx = np.argpartition(-scores, k - 1)[:k]
            chosen_indices = top_idx[np.argsort(-scores[top_idx])].tolist()
        else:
            cold_slots = min(self.weights.cold_start_slots, max(1, n // 4)) if user_ratings else 0
            warm_slots = n - cold_slots

            warm_scores = np.where(self.warm_cat_mask, hybrid_scores, -1.0)
            kw = min(warm_slots, int(np.sum(warm_scores > 0)))
            warm_top = np.argpartition(-warm_scores, max(kw - 1, 0))[:kw]
            warm_top = warm_top[np.argsort(-warm_scores[warm_top])].tolist()

            cold_top: list[int] = []
            if cold_slots > 0:
                cold_scores = np.where(~self.warm_cat_mask, hybrid_scores, -1.0)
                kc = min(cold_slots, int(np.sum(cold_scores > 0)))
                if kc > 0:
                    ct = np.argpartition(-cold_scores, kc - 1)[:kc]
                    cold_top = ct[np.argsort(-cold_scores[ct])].tolist()

            chosen_indices = warm_top + cold_top
            chosen_indices.sort(key=lambda idx: float(hybrid_scores[idx]), reverse=True)

        return [
            self._format_movie_card(
                cat_idx=idx,
                hybrid_score=float(hybrid_scores[idx]),
                cf_star=float(cf_full_stars[idx]),
                cbf_sim=float(cbf_cos[idx]),
            )
            for idx in chosen_indices[:n]
        ]

    def recommend_similar_hybrid(self, movie_id: int, n: int = 12) -> list[dict]:
        """
        Item-to-Item Hybrid Similarity ('More Like This' on movie detail page):
        Blends TF-IDF content cosine similarity (all 29,900+ titles) with
        SVD collaborative latent factor cosine similarity (when warm).
        """
        cat_idx = self.id_to_cat_idx.get(int(movie_id))
        if cat_idx is None:
            return []

        seed_vec = self.content.tfidf_matrix[cat_idx]
        cbf_sims = np.asarray(
            self.content.tfidf_matrix.dot(seed_vec.T).toarray()
        ).ravel().astype(np.float32)

        cf_sims = np.zeros_like(cbf_sims)
        cf_idx = self.cf.item_to_idx.get(int(movie_id))
        if cf_idx is not None and self._cf_item_factors_norm.shape[0] > 0:
            seed_cf = self._cf_item_factors_norm[cf_idx]
            warm_dots = self._cf_item_factors_norm.dot(seed_cf)
            valid = self.cf_to_cat_idx >= 0
            cf_sims[self.cf_to_cat_idx[valid]] = np.clip(warm_dots[valid], 0.0, 1.0)
            blended = 0.72 * cbf_sims + 0.20 * cf_sims + 0.08 * self.quality_norm
        else:
            blended = 0.88 * cbf_sims + 0.12 * self.quality_norm

        blended[cat_idx] = -1.0
        k = min(n, len(blended) - 1)
        top_idx = np.argpartition(-blended, k - 1)[:k]
        top_idx = top_idx[np.argsort(-blended[top_idx])]

        return [
            self._format_movie_card(
                cat_idx=int(idx),
                hybrid_score=float(blended[idx]),
                cf_star=float(self.cf.global_mean + self.cf.item_bias[self.cf.item_to_idx[int(self.movie_ids[idx])]])
                if int(self.movie_ids[idx]) in self.cf.item_to_idx
                else -1.0,
                cbf_sim=float(cbf_sims[idx]),
            )
            for idx in top_idx
        ]

    def search_catalog(
        self,
        query: str = "",
        genre: str = "",
        limit: int = 24,
    ) -> list[dict]:
        """Fast catalog search & genre filter for the web frontend."""
        df = self.catalog_df
        mask = pd.Series(True, index=df.index)
        if genre and genre.strip():
            mask &= df["genres"].str.contains(genre.strip(), case=False, na=False)
        if query and query.strip():
            q = query.strip()
            title_hit = df["title"].str.contains(q, case=False, na=False, regex=False)
            kw_hit = df["keywords"].str.contains(q, case=False, na=False, regex=False)
            sub = df[mask & (title_hit | kw_hit)].copy()
            # Boost exact/prefix title matches above keyword matches
            exact = sub["title"].str.lower() == q.lower()
            prefix = sub["title"].str.lower().str.startswith(q.lower())
            sub["_rank_score"] = (
                exact.astype(float) * 100.0
                + prefix.astype(float) * 30.0
                + title_hit.loc[sub.index].astype(float) * 10.0
                + np.log1p(sub["vote_count"])
            )
            sub = sub.sort_values("_rank_score", ascending=False).head(limit)
        else:
            sub = df[mask].sort_values(
                ["weighted_rating", "vote_count"], ascending=False
            ).head(limit)

        return [
            self._format_movie_card(cat_idx=int(idx), hybrid_score=0.0, cf_star=-1.0, cbf_sim=0.0)
            for idx in sub.index
        ]

    def _format_movie_card(
        self,
        cat_idx: int,
        hybrid_score: float,
        cf_star: float,
        cbf_sim: float,
    ) -> dict:
        row = self.catalog_df.iloc[cat_idx]
        is_cold = not bool(self.warm_cat_mask[cat_idx])
        return {
            "movie_id": int(row["id"]),
            "title": str(row["title"]),
            "release_year": int(row["release_year"]),
            "genres": [g.strip() for g in str(row["genres"]).split(",") if g.strip()],
            "vote_average": round(float(row["vote_average"]), 2),
            "vote_count": int(row["vote_count"]),
            "weighted_rating": round(float(row["weighted_rating"]), 2),
            "overview": str(row["overview"]),
            "tagline": str(row["tagline"]),
            "poster_path": str(row["poster_path"]),
            "backdrop_path": str(row["backdrop_path"]),
            "runtime": int(row["runtime"]),
            "language": str(row["original_language"]),
            "hybrid_score": round(hybrid_score, 4),
            "predicted_rating": round(cf_star, 2) if cf_star > 0 else None,
            "content_similarity": round(cbf_sim, 4),
            "is_cold_start_gem": is_cold,
        }
