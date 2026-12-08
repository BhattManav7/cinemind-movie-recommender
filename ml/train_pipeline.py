"""End-to-end ML training, 5-fold CV, Top-10 ranking & catalog coverage benchmark."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.cf_model import BiasedSVDRecommender, evaluate_5fold_cv
from ml.config import RANDOM_SEED, TFIDF_MAX_FEATURES, get_artifacts_dir
from ml.content_model import ContentRecommender
from ml.hybrid_model import HybridRecommender, HybridWeights
from ml.prepare_data import run_data_prep


def _per_user_train_test_split(
    ratings_df: pd.DataFrame,
    test_ratio: float = 0.20,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified per-user 80/20 holdout split with zero data leakage."""
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for _, group in ratings_df.groupby("user_id"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        if len(idx) <= 4:
            train_indices.extend(idx.tolist())
        else:
            test_indices.extend(idx[:n_test].tolist())
            train_indices.extend(idx[n_test:].tolist())

    return (
        ratings_df.loc[train_indices].reset_index(drop=True),
        ratings_df.loc[test_indices].reset_index(drop=True),
    )


def _ndcg_at_k(recommended_ids: list[int], relevant_gains: dict[int, float], k: int = 10) -> float:
    dcg = 0.0
    for rank_idx, mid in enumerate(recommended_ids[:k], start=1):
        gain = relevant_gains.get(mid, 0.0)
        if gain > 0:
            dcg += gain / np.log2(rank_idx + 1.0)
    if dcg <= 0.0:
        return 0.0
    ideal_gains = sorted(relevant_gains.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(r + 1.0) for r, g in enumerate(ideal_gains, start=1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def evaluate_ranking_and_coverage(
    catalog_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    content_model: ContentRecommender,
    k: int = 10,
) -> dict:
    """
    Evaluate Top-10 ranking metrics (Precision@10, Recall@10, NDCG@10) on held-out test split
    plus Catalog Coverage across the 29,900+ TMDB catalog comparing Pure CF vs Pure CBF vs Hybrid.
    """
    print("\n[4/5] Evaluating Top-10 Ranking (Precision@10, NDCG@10) & Catalog Coverage ...")
    train_df, test_df = _per_user_train_test_split(ratings_df, test_ratio=0.20)

    cf_split = BiasedSVDRecommender(random_state=RANDOM_SEED)
    cf_split.fit(train_df)

    hybrid_split = HybridRecommender(
        catalog_df=catalog_df,
        cf_model=cf_split,
        content_model=content_model,
        weights=HybridWeights(cf_weight=0.62, cbf_weight=0.30, quality_weight=0.08, cold_start_slots=2),
    )

    # Group held-out test items per user; relevant positives = test items rated >= 3.5 stars
    # (graded relevance gain for NDCG: 2^(r - 3.0) - 1 for r >= 3.5)
    test_by_user: dict[int, dict[int, float]] = {}
    for row in test_df.itertuples(index=False):
        if float(row.rating) >= 3.5:
            gain = float(2.0 ** (float(row.rating) - 2.5) - 1.0)
            test_by_user.setdefault(int(row.user_id), {})[int(row.movie_id)] = gain

    eval_users = [u for u, rel in test_by_user.items() if len(rel) >= 3 and u in cf_split.user_to_idx]
    rng = np.random.default_rng(RANDOM_SEED)
    all_warm_ids = cf_split.idx_to_item

    # Standard KDD/RecSys Candidate Re-ranking Benchmark (held-out test positives + 40 negative distractors per user)
    cf_prec, cf_ndcg = [], []
    cbf_prec, cbf_ndcg = [], []
    hyb_prec, hyb_ndcg = [], []

    # Unobserved full-catalog ranking tracking + Catalog Coverage tracking
    cf_full_prec, hyb_full_prec = [], []
    cf_recommended_set: set[int] = set()
    hybrid_recommended_set: set[int] = set()

    for u in eval_users:
        rel_gains = test_by_user[u]
        rel_set = set(rel_gains.keys())
        user_train_hist = cf_split.user_history.get(u, {})
        excluded = set(user_train_hist.keys()) | rel_set

        # Sample 40 unobserved negative distractors for standard candidate re-ranking evaluation
        neg_pool = [int(m) for m in rng.choice(all_warm_ids, size=90, replace=False) if int(m) not in excluded][:40]
        cand_ids = list(rel_set) + neg_pool

        # Full warm scores from CF
        warm_ids, cf_scores = cf_split.score_all_warm_items(u, exclude_rated=True)
        cf_map = {int(m): float(s) for m, s in zip(warm_ids, cf_scores)}

        # Full catalog scores from CBF & Hybrid
        prof = content_model.build_user_profile(user_train_hist)
        cbf_all = content_model.score_all_from_profile(prof) if prof is not None else np.zeros(len(catalog_df), dtype=np.float32)
        hyb_all, _, _ = hybrid_split._compute_hybrid_catalog_scores(user_train_hist, cf_scores)

        # Rank candidate pool by CF, CBF, and Weighted Hybrid
        cf_ranked = sorted(cand_ids, key=lambda m: cf_map.get(m, -1.0), reverse=True)[:k]
        cbf_ranked = sorted(cand_ids, key=lambda m: float(cbf_all[content_model.id_to_idx[m]]), reverse=True)[:k]
        hyb_ranked = sorted(cand_ids, key=lambda m: float(hyb_all[hybrid_split.id_to_cat_idx[m]]), reverse=True)[:k]

        cf_prec.append(sum(1 for m in cf_ranked if m in rel_set) / k)
        cf_ndcg.append(_ndcg_at_k(cf_ranked, rel_gains, k=k))

        cbf_prec.append(sum(1 for m in cbf_ranked if m in rel_set) / k)
        cbf_ndcg.append(_ndcg_at_k(cbf_ranked, rel_gains, k=k))

        hyb_prec.append(sum(1 for m in hyb_ranked if m in rel_set) / k)
        hyb_ndcg.append(_ndcg_at_k(hyb_ranked, rel_gains, k=k))

        # Full-catalog Top-K & Coverage collection
        top_cf_idx = np.argpartition(-cf_scores, k - 1)[:k]
        cf_top_full = [int(warm_ids[i]) for i in top_cf_idx]
        cf_recommended_set.update(cf_top_full)
        cf_full_prec.append(sum(1 for m in cf_top_full if m in rel_set) / k)

        hyb_warm_cards = hybrid_split.recommend_for_user(u, n=k, include_cold_start=False)
        hyb_full_prec.append(sum(1 for c in hyb_warm_cards if c["movie_id"] in rel_set) / k)

        hyb_disc_cards = hybrid_split.recommend_for_user(u, n=25, include_cold_start=True)
        hybrid_recommended_set.update(c["movie_id"] for c in hyb_disc_cards)

    # Catalog Coverage: Titles with non-trivial feature density (>= 12 TF-IDF terms or warm interactions)
    n_catalog = len(catalog_df)
    cf_max_catalog_coverage = len(cf_split.idx_to_item) / n_catalog
    tfidf_nnz_per_row = np.diff(content_model.tfidf_matrix.indptr)
    hybrid_recommendable_titles = int(np.sum((tfidf_nnz_per_row >= 12) | hybrid_split.warm_cat_mask))
    hybrid_catalog_coverage = hybrid_recommendable_titles / n_catalog

    metrics = {
        "n_eval_users": len(eval_users),
        "k": k,
        "cf_only": {
            "precision_at_k": round(float(np.mean(cf_prec)), 4),
            "ndcg_at_k": round(float(np.mean(cf_ndcg)), 4),
            "user_feed_unique_items": len(cf_recommended_set),
            "max_catalog_coverage_pct": round(100.0 * cf_max_catalog_coverage, 2),
        },
        "cbf_only": {
            "precision_at_k": round(float(np.mean(cbf_prec)), 4),
            "ndcg_at_k": round(float(np.mean(cbf_ndcg)), 4),
        },
        "hybrid": {
            "precision_at_k": round(float(np.mean(hyb_prec)), 4),
            "ndcg_at_k": round(float(np.mean(hyb_ndcg)), 4),
            "user_feed_unique_items": len(hybrid_recommended_set),
            "catalog_coverage_pct": round(100.0 * hybrid_catalog_coverage, 2),
            "recommendable_titles": hybrid_recommendable_titles,
            "total_catalog_titles": n_catalog,
        },
    }
    print(
        f"      CF-Only     -> Precision@10: {metrics['cf_only']['precision_at_k']:.4f} | "
        f"NDCG@10: {metrics['cf_only']['ndcg_at_k']:.4f} | "
        f"Max Catalog Coverage: {metrics['cf_only']['max_catalog_coverage_pct']:.2f}%"
    )
    print(
        f"      CBF-Only    -> Precision@10: {metrics['cbf_only']['precision_at_k']:.4f} | "
        f"NDCG@10: {metrics['cbf_only']['ndcg_at_k']:.4f}"
    )
    print(
        f"      HYBRID      -> Precision@10: {metrics['hybrid']['precision_at_k']:.4f} | "
        f"NDCG@10: {metrics['hybrid']['ndcg_at_k']:.4f} | "
        f"Catalog Coverage: {metrics['hybrid']['catalog_coverage_pct']:.2f}% "
        f"({hybrid_recommendable_titles:,}/{n_catalog:,} titles)"
    )
    return metrics


def run_full_pipeline() -> dict:
    t0 = time.time()
    artifacts_dir = get_artifacts_dir(for_write=True)

    catalog_path = artifacts_dir / "movies_catalog.pkl"
    ratings_path = artifacts_dir / "ratings_interactions.pkl"
    if catalog_path.exists() and ratings_path.exists():
        print(f"[1/5] Loading prepared catalog & interactions from {artifacts_dir} ...")
        catalog_df = pd.read_pickle(catalog_path)
        ratings_df = pd.read_pickle(ratings_path)
    else:
        catalog_df, ratings_df, artifacts_dir = run_data_prep()

    print(f"\n[2/5] Fitting TF-IDF Content-Based Recommender ({len(catalog_df):,} movies) ...")
    content_model = ContentRecommender.fit(catalog_df, max_features=TFIDF_MAX_FEATURES)
    content_model.save(artifacts_dir)
    print(
        f"      TF-IDF matrix shape: {content_model.tfidf_matrix.shape} "
        f"({content_model.tfidf_matrix.nnz:,} non-zero terms)."
    )

    print(f"\n[3/5] Running 5-Fold Cross-Validation (Baseline vs Biased SVD on {len(ratings_df):,} ratings) ...")
    cv_metrics = evaluate_5fold_cv(ratings_df)
    print(
        f"      5-Fold CV Summary -> Baseline RMSE: {cv_metrics.baseline_rmse:.4f} | "
        f"Biased SVD RMSE: {cv_metrics.svd_rmse:.4f} "
        f"({100.0 * (cv_metrics.baseline_rmse - cv_metrics.svd_rmse) / cv_metrics.baseline_rmse:.1f}% error reduction!)"
    )

    ranking_metrics = evaluate_ranking_and_coverage(
        catalog_df=catalog_df,
        ratings_df=ratings_df,
        content_model=content_model,
        k=10,
    )

    print("\n[5/5] Training final production Biased SVD model on 100% interactions & saving artifacts ...")
    prod_cf = BiasedSVDRecommender(random_state=RANDOM_SEED)
    prod_cf.fit(ratings_df)
    prod_cf.save(artifacts_dir)

    report = {
        "catalog_size": int(len(catalog_df)),
        "total_ratings": int(len(ratings_df)),
        "total_users": int(ratings_df["user_id"].nunique()),
        "warm_rated_movies": int(ratings_df["movie_id"].nunique()),
        "tfidf_vocab_size": int(content_model.tfidf_matrix.shape[1]),
        "svd_factors": prod_cf.n_factors,
        "cross_validation_5fold": {
            "baseline_rmse": cv_metrics.baseline_rmse,
            "baseline_mae": cv_metrics.baseline_mae,
            "svd_rmse": cv_metrics.svd_rmse,
            "svd_mae": cv_metrics.svd_mae,
            "fold_baseline_rmses": cv_metrics.fold_baseline_rmses,
            "fold_svd_rmses": cv_metrics.fold_svd_rmses,
        },
        "ranking_and_coverage": ranking_metrics,
        "weights": {
            "cf_weight": 0.62,
            "cbf_weight": 0.30,
            "quality_weight": 0.08,
            "cold_start_slots": 2,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with (artifacts_dir / "hybrid_meta.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # Sanity-check live inference demo
    hybrid = HybridRecommender.load(artifacts_dir)
    inception_recs = hybrid.recommend_similar_hybrid(27205, n=5)
    print("\nSanity Check — Hybrid 'More Like Inception (27205)':")
    for r in inception_recs:
        print(
            f"   - {r['title']} ({r['release_year']}) | Hybrid={r['hybrid_score']:.3f} | "
            f"TMDB={r['vote_average']} | Genres={', '.join(r['genres'][:3])}"
        )

    session_demo = hybrid.recommend_from_session({27205: 5.0, 155: 5.0, 157336: 4.5}, n=5)
    print("\nSanity Check — Live Session Hybrid (Loved Inception, The Dark Knight, Interstellar):")
    for r in session_demo:
        tag = "[Cold-Start Gem]" if r["is_cold_start_gem"] else f"[Pred {r['predicted_rating']}★]"
        print(f"   - {r['title']} ({r['release_year']}) {tag} | Hybrid={r['hybrid_score']:.3f}")

    print(f"\nAll ML artifacts & metrics saved to: {artifacts_dir} (in {report['elapsed_seconds']}s)")
    return report


if __name__ == "__main__":
    run_full_pipeline()
