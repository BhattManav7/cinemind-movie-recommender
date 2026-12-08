"""Pure-NumPy Serverless Hybrid Inference Engine (<60MB Vercel bundle, zero SciPy/Pandas/Sklearn)."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


class LiteHybridRecommender:
    """
    Exact pure-NumPy runtime execution of CineMind's Hybrid Recommender:
      - 48-factor Biased SVD Collaborative Filtering + Online Ridge Fold-In
      - 35,000-term L2-normalized CSR TF-IDF Content-Based Filtering via np.add.reduceat
      - IMDB Bayesian Weighted Rating prior + Cold-Start Long-Tail Discovery
    """

    def __init__(
        self,
        movies: list[dict[str, Any]],
        cf_npz: Any,
        tfidf_npz: Any,
        weights: dict[str, Any],
    ) -> None:
        self.movies = movies
        n_cat = len(movies)
        self.movie_ids = np.array([m["id"] for m in movies], dtype=np.int64)
        self.id_to_cat_idx: dict[int, int] = {int(m["id"]): i for i, m in enumerate(movies)}

        # Pre-lowercase strings once for <5ms search & filtering
        self._titles_lower = [m["t"].lower() for m in movies]
        self._genres_lower = [m["g"].lower() for m in movies]
        self._kw_lower = [m["kw"].lower() for m in movies]

        # Normalized Bayesian quality prior [0, 1]
        wr = np.array([m["wr"] for m in movies], dtype=np.float32)
        wr_min, wr_max = float(wr.min()), float(wr.max())
        self.quality_norm = (wr - wr_min) / max(wr_max - wr_min, 1e-6)

        # Unpack Biased SVD weights
        self.global_mean = float(cf_npz["global_mean"][0])
        self.idx_to_user = cf_npz["idx_to_user"].astype(np.int32)
        self.user_to_idx = {int(u): i for i, u in enumerate(self.idx_to_user)}
        self.idx_to_item = cf_npz["idx_to_item"].astype(np.int64)
        self.item_to_idx = {int(m): i for i, m in enumerate(self.idx_to_item)}

        self.user_bias = cf_npz["user_bias"].astype(np.float32)
        self.item_bias = cf_npz["item_bias"].astype(np.float32)
        self.user_factors = cf_npz["user_factors"].astype(np.float32)
        self.item_factors = cf_npz["item_factors"].astype(np.float32)
        self.n_factors = int(self.item_factors.shape[1])

        self.fav_ids = cf_npz["fav_ids"]
        self.fav_stars = cf_npz["fav_stars"].astype(np.float32)
        self.hist_counts = cf_npz["hist_counts"]

        # Pre-normalize SVD item latent vectors for hybrid item-to-item similarity
        norms = np.linalg.norm(self.item_factors, axis=1, keepdims=True)
        self._cf_item_factors_norm = self.item_factors / np.maximum(norms, 1e-8)

        # Unpack CSR TF-IDF matrix (data, indices, indptr)
        self.tfidf_data = tfidf_npz["data"].astype(np.float32)
        self.tfidf_indices = tfidf_npz["indices"].astype(np.int32)
        self.tfidf_indptr = tfidf_npz["indptr"].astype(np.int32)
        self.n_features = int(tfidf_npz["shape"][1])
        self._row_nonempty = np.diff(self.tfidf_indptr) > 0
        self._nonempty_starts = self.tfidf_indptr[:-1][self._row_nonempty]

        # Warm vs Cold-Start masks
        self.warm_cat_mask = np.array([int(mid) in self.item_to_idx for mid in self.movie_ids], dtype=bool)
        self.cf_to_cat_idx = np.array(
            [self.id_to_cat_idx.get(int(mid), -1) for mid in self.idx_to_item],
            dtype=np.int32,
        )

        self.cf_weight = float(weights.get("cf_weight", 0.62))
        self.cbf_weight = float(weights.get("cbf_weight", 0.30))
        self.quality_weight = float(weights.get("quality_weight", 0.08))
        self.cold_start_slots = int(weights.get("cold_start_slots", 2))

    @classmethod
    def load(cls, lite_dir: Path) -> "LiteHybridRecommender":
        with gzip.open(lite_dir / "catalog_slim.json.gz", "rt", encoding="utf-8") as gz:
            movies = json.load(gz)
        cf_npz = np.load(lite_dir / "cf_svd_lite.npz")
        tfidf_npz = np.load(lite_dir / "tfidf_csr_lite.npz")

        weights = {}
        meta_path = lite_dir / "hybrid_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            weights = meta.get("weights", {})

        return cls(movies=movies, cf_npz=cf_npz, tfidf_npz=tfidf_npz, weights=weights)

    @property
    def catalog_size(self) -> int:
        return len(self.movies)

    # ---------- Pure-NumPy Sparse CSR Operations ----------
    def _csr_dot_dense(self, dense_vec: np.ndarray) -> np.ndarray:
        """Compute exact CSR matrix @ dense_vec in ~2ms using C-level np.add.reduceat."""
        out = np.zeros(len(self.movies), dtype=np.float32)
        if self._nonempty_starts.size == 0:
            return out
        prod = self.tfidf_data * dense_vec[self.tfidf_indices]
        out[self._row_nonempty] = np.add.reduceat(prod, self._nonempty_starts)
        return out

    def _build_user_profile(self, user_ratings: dict[int, float]) -> np.ndarray | None:
        valid = [
            (self.id_to_cat_idx[int(mid)], float(r))
            for mid, r in user_ratings.items()
            if int(mid) in self.id_to_cat_idx
        ]
        if not valid:
            return None

        ratings = np.array([v[1] for v in valid], dtype=np.float32)
        weights = ratings - 2.65
        pos_w = np.maximum(weights, 0.0) ** 1.25
        weights = np.where(weights >= 0, pos_w, 0.25 * weights)
        if np.all(weights <= 0):
            weights = np.maximum(ratings, 0.1)

        profile = np.zeros(self.n_features, dtype=np.float32)
        for (cat_idx, _), w in zip(valid, weights):
            s = int(self.tfidf_indptr[cat_idx])
            e = int(self.tfidf_indptr[cat_idx + 1])
            if e > s:
                profile[self.tfidf_indices[s:e]] += float(w) * self.tfidf_data[s:e]

        norm = float(np.linalg.norm(profile))
        if norm <= 1e-8:
            return None
        return profile / norm

    # ---------- Collaborative Filtering (Biased SVD + Online Fold-In) ----------
    def _fold_in_session_ratings(self, session_ratings: dict[int, float]) -> np.ndarray:
        valid = [
            (self.item_to_idx[int(mid)], float(r))
            for mid, r in session_ratings.items()
            if int(mid) in self.item_to_idx
        ]
        if not valid:
            return np.clip(self.global_mean + self.item_bias, 0.5, 5.0).astype(np.float32)

        item_indices = np.array([v[0] for v in valid], dtype=np.int32)
        ratings = np.array([v[1] for v in valid], dtype=np.float32)

        residuals = ratings - self.global_mean - self.item_bias[item_indices]
        u_bias = float(residuals.mean()) * (len(valid) / (len(valid) + 3.0))
        centered_res = residuals - u_bias

        Q_sub = self.item_factors[item_indices]
        A = Q_sub.T @ Q_sub + 1.5 * np.eye(self.n_factors, dtype=np.float32)
        b = Q_sub.T @ centered_res
        u_vec = np.linalg.solve(A, b).astype(np.float32)

        scores = self.global_mean + u_bias + self.item_bias + self.item_factors.dot(u_vec)
        scores = np.clip(scores, 0.5, 5.0).astype(np.float32)
        scores[item_indices] = -1.0
        return scores

    @staticmethod
    def _robust_normalize(arr: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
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
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    # ---------- Hybrid Scoring & Recommendation APIs ----------
    def recommend_from_session(
        self,
        session_ratings: dict[int, float],
        n: int = 16,
        include_cold_start: bool = True,
        cf_weight: float | None = None,
        cbf_weight: float | None = None,
    ) -> list[dict[str, Any]]:
        cf_warm_scores = self._fold_in_session_ratings(session_ratings)
        return self._select_hybrid(
            user_ratings=session_ratings,
            cf_warm_scores=cf_warm_scores,
            n=n,
            include_cold_start=include_cold_start,
            cf_weight=cf_weight,
            cbf_weight=cbf_weight,
        )

    def recommend_for_benchmark_user(
        self,
        user_id: int,
        n: int = 14,
        include_cold_start: bool = True,
    ) -> dict[str, Any] | None:
        u_idx = self.user_to_idx.get(int(user_id))
        if u_idx is None:
            return None

        top_favs = []
        seed_ratings: dict[int, float] = {}
        for mid, star in zip(self.fav_ids[u_idx], self.fav_stars[u_idx]):
            if int(mid) > 0 and int(mid) in self.id_to_cat_idx:
                seed_ratings[int(mid)] = float(star)
                c = self.format_card(self.id_to_cat_idx[int(mid)])
                top_favs.append(
                    {
                        "movie_id": int(mid),
                        "title": c["title"],
                        "rating": round(float(star), 1),
                        "poster_path": c["poster_path"],
                    }
                )

        cf_warm_scores = (
            self.global_mean
            + self.user_bias[u_idx]
            + self.item_bias
            + self.item_factors.dot(self.user_factors[u_idx])
        )
        cf_warm_scores = np.clip(cf_warm_scores, 0.5, 5.0).astype(np.float32)
        for mid in seed_ratings:
            if mid in self.item_to_idx:
                cf_warm_scores[self.item_to_idx[mid]] = -1.0

        recs = self._select_hybrid(
            user_ratings=seed_ratings,
            cf_warm_scores=cf_warm_scores,
            n=n,
            include_cold_start=include_cold_start,
            cf_weight=None,
            cbf_weight=None,
        )
        return {
            "history_size": int(self.hist_counts[u_idx]),
            "top_favorites": top_favs,
            "recommendations": recs,
        }

    def _select_hybrid(
        self,
        user_ratings: dict[int, float],
        cf_warm_scores: np.ndarray,
        n: int,
        include_cold_start: bool,
        cf_weight: float | None,
        cbf_weight: float | None,
    ) -> list[dict[str, Any]]:
        w_cf = self.cf_weight if cf_weight is None else cf_weight
        w_cbf = self.cbf_weight if cbf_weight is None else cbf_weight
        w_q = self.quality_weight

        n_cat = len(self.movies)
        cf_full = np.full(n_cat, -1.0, dtype=np.float32)
        valid_cf = self.cf_to_cat_idx >= 0
        cf_full[self.cf_to_cat_idx[valid_cf]] = cf_warm_scores[valid_cf]

        warm_valid = cf_full > 0
        cf_norm = self._robust_normalize(cf_full, valid_mask=warm_valid)

        profile = self._build_user_profile(user_ratings)
        if profile is not None:
            cbf_cos = self._csr_dot_dense(profile)
            cbf_norm = self._robust_normalize(cbf_cos)
        else:
            cbf_cos = np.zeros(n_cat, dtype=np.float32)
            cbf_norm = np.zeros(n_cat, dtype=np.float32)

        hybrid = np.zeros(n_cat, dtype=np.float32)
        hybrid[warm_valid] = (
            w_cf * cf_norm[warm_valid]
            + w_cbf * cbf_norm[warm_valid]
            + w_q * self.quality_norm[warm_valid]
        )
        cold_mask = ~self.warm_cat_mask
        hybrid[cold_mask] = 0.82 * cbf_norm[cold_mask] + 0.18 * self.quality_norm[cold_mask]

        for mid in user_ratings:
            cidx = self.id_to_cat_idx.get(int(mid))
            if cidx is not None:
                hybrid[cidx] = -1.0

        if not include_cold_start:
            sc = np.where(self.warm_cat_mask, hybrid, -1.0)
            k = min(n, int(np.sum(sc > 0)))
            if k <= 0:
                return []
            top_idx = np.argpartition(-sc, k - 1)[:k]
            chosen = top_idx[np.argsort(-sc[top_idx])].tolist()
        else:
            cold_slots = min(self.cold_start_slots, max(1, n // 4)) if user_ratings else 0
            warm_slots = n - cold_slots

            w_sc = np.where(self.warm_cat_mask, hybrid, -1.0)
            kw = min(warm_slots, int(np.sum(w_sc > 0)))
            w_top = np.argpartition(-w_sc, max(kw - 1, 0))[:kw]
            w_top = w_top[np.argsort(-w_sc[w_top])].tolist()

            c_top: list[int] = []
            if cold_slots > 0:
                c_sc = np.where(~self.warm_cat_mask, hybrid, -1.0)
                kc = min(cold_slots, int(np.sum(c_sc > 0)))
                if kc > 0:
                    ct = np.argpartition(-c_sc, kc - 1)[:kc]
                    c_top = ct[np.argsort(-c_sc[ct])].tolist()

            chosen = w_top + c_top
            chosen.sort(key=lambda idx: float(hybrid[idx]), reverse=True)

        return [
            self.format_card(
                cat_idx=i,
                hybrid_score=float(hybrid[i]),
                cf_star=float(cf_full[i]),
                cbf_sim=float(cbf_cos[i]),
            )
            for i in chosen[:n]
        ]

    def recommend_similar_hybrid(self, movie_id: int, n: int = 12) -> list[dict[str, Any]]:
        cat_idx = self.id_to_cat_idx.get(int(movie_id))
        if cat_idx is None:
            return []

        # Build dense seed row from CSR
        seed_dense = np.zeros(self.n_features, dtype=np.float32)
        s = int(self.tfidf_indptr[cat_idx])
        e = int(self.tfidf_indptr[cat_idx + 1])
        if e > s:
            seed_dense[self.tfidf_indices[s:e]] = self.tfidf_data[s:e]

        cbf_sims = self._csr_dot_dense(seed_dense)
        cf_sims = np.zeros_like(cbf_sims)

        cf_idx = self.item_to_idx.get(int(movie_id))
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
            self.format_card(
                cat_idx=int(idx),
                hybrid_score=float(blended[idx]),
                cf_star=float(self.global_mean + self.item_bias[self.item_to_idx[int(self.movie_ids[idx])]])
                if int(self.movie_ids[idx]) in self.item_to_idx
                else -1.0,
                cbf_sim=float(cbf_sims[idx]),
            )
            for idx in top_idx
        ]

    def search_catalog(self, query: str = "", genre: str = "", limit: int = 30) -> list[dict[str, Any]]:
        q = query.strip().lower()
        g = genre.strip().lower()

        scored: list[tuple[float, int]] = []
        for i, m in enumerate(self.movies):
            if g and g not in self._genres_lower[i]:
                continue
            if q:
                tl = self._titles_lower[i]
                t_hit = q in tl
                k_hit = (not t_hit) and (q in self._kw_lower[i])
                if not t_hit and not k_hit:
                    continue
                rank = (
                    (100.0 if tl == q else 0.0)
                    + (30.0 if tl.startswith(q) else 0.0)
                    + (10.0 if t_hit else 0.0)
                    + math.log1p(m["vc"])
                )
            else:
                rank = m["wr"] * 10.0 + math.log1p(m["vc"]) * 0.15
            scored.append((rank, i))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [self.format_card(idx) for _, idx in scored[:limit]]

    def curated_row(
        self,
        genre_terms: tuple[str, ...] | None = None,
        lang: str | None = None,
        min_year: int = 0,
        min_votes: int = 1500,
        limit: int = 18,
    ) -> list[dict[str, Any]]:
        terms_low = tuple(t.lower() for t in genre_terms) if genre_terms else None
        candidates: list[tuple[float, float, int]] = []
        for i, m in enumerate(self.movies):
            if not m["pp"].startswith("/"):
                continue
            if m["vc"] < min_votes or m["y"] < min_year:
                continue
            if lang and m["lg"] != lang:
                continue
            if terms_low:
                gl = self._genres_lower[i]
                if not any(t in gl for t in terms_low):
                    continue
            candidates.append((m["wr"], m["pop"], i))

        candidates.sort(reverse=True)
        return [self.format_card(idx) for _, _, idx in candidates[:limit]]

    def format_card(
        self,
        cat_idx: int,
        hybrid_score: float = 0.0,
        cf_star: float = -1.0,
        cbf_sim: float = 0.0,
    ) -> dict[str, Any]:
        m = self.movies[cat_idx]
        return {
            "movie_id": int(m["id"]),
            "title": m["t"],
            "release_year": int(m["y"]),
            "genres": [g.strip() for g in m["g"].split(",") if g.strip()],
            "vote_average": float(m["va"]),
            "vote_count": int(m["vc"]),
            "weighted_rating": round(float(m["wr"]), 2),
            "overview": m["ov"],
            "tagline": m["tg"],
            "poster_path": m["pp"],
            "backdrop_path": m["bp"],
            "runtime": int(m["rt"]),
            "language": m["lg"],
            "hybrid_score": round(hybrid_score, 4),
            "predicted_rating": round(cf_star, 2) if cf_star > 0 else None,
            "content_similarity": round(cbf_sim, 4),
            "is_cold_start_gem": not bool(self.warm_cat_mask[cat_idx]),
        }
