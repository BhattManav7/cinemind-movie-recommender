"""Interactive CLI demo to inspect CineMind ML models, metrics, and recommendations."""
from __future__ import annotations

import json
import sys

from ml.config import get_artifacts_dir
from ml.hybrid_model import HybridRecommender


def main() -> None:
    adir = get_artifacts_dir(for_write=False)
    meta_path = adir / "hybrid_meta.json"
    if not meta_path.exists():
        print("Artifacts not found. Run `python -m ml.train_pipeline` first.")
        sys.exit(1)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print("=" * 72)
    print(" CINEMIND HYBRID RECOMMENDER — BENCHMARK METRICS")
    print("=" * 72)
    print(f" Catalog Size      : {meta['catalog_size']:,} TMDB Movies")
    print(f" User Ratings      : {meta['total_ratings']:,} across {meta['total_users']:,} users")
    cv = meta["cross_validation_5fold"]
    print(f" 5-Fold CV RMSE    : {cv['svd_rmse']:.4f} (Biased SVD) vs {cv['baseline_rmse']:.4f} (Baseline)")
    rk = meta["ranking_and_coverage"]
    print(
        f" Hybrid Ranking    : NDCG@10 = {rk['hybrid']['ndcg_at_k']:.4f} | "
        f"Precision@10 = {rk['hybrid']['precision_at_k']:.4f}"
    )
    print(
        f" Catalog Coverage  : {rk['hybrid']['catalog_coverage_pct']:.2f}% (Hybrid) "
        f"vs {rk['cf_only']['max_catalog_coverage_pct']:.2f}% (CF-Only)"
    )
    print("=" * 72)

    engine = HybridRecommender.load(adir)
    for seed_title, seed_id in [("Inception", 27205), ("Interstellar", 157336), ("3 Idiots", 20453)]:
        recs = engine.recommend_similar_hybrid(seed_id, n=5)
        if recs:
            print(f"\nTop 5 Hybrid 'More Like {seed_title}':")
            for idx, item in enumerate(recs, start=1):
                print(
                    f"  {idx}. {item['title']} ({item['release_year']}) | "
                    f"Score={item['hybrid_score']:.3f} | TMDB {item['vote_average']}★ | "
                    f"{', '.join(item['genres'][:3])}"
                )


if __name__ == "__main__":
    main()
