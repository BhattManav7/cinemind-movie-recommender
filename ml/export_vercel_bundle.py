"""Export full trained ML artifacts into a <10 MB pure-NumPy serverless bundle for Vercel."""
from __future__ import annotations

import gzip
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ml.cf_model import BiasedSVDRecommender
from ml.config import BASE_DIR, get_artifacts_dir
from ml.content_model import ContentRecommender


def export_lite_bundle(out_dir: Path | None = None) -> Path:
    src_dir = get_artifacts_dir(for_write=False)
    if out_dir is None:
        out_dir = src_dir / "artifacts_lite"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Exporting slim gzipped catalog from {src_dir} ...")
    catalog_df: pd.DataFrame = pd.read_pickle(src_dir / "movies_catalog.pkl")
    records = []
    for row in catalog_df.itertuples(index=False):
        records.append(
            {
                "id": int(row.id),
                "t": str(row.title),
                "y": int(row.release_year),
                "g": str(row.genres),
                "kw": str(row.keywords),
                "va": round(float(row.vote_average), 2),
                "vc": int(row.vote_count),
                "wr": round(float(row.weighted_rating), 3),
                "pop": round(float(row.popularity), 2),
                "ov": str(row.overview),
                "tg": str(row.tagline),
                "pp": str(row.poster_path),
                "bp": str(row.backdrop_path),
                "rt": int(row.runtime),
                "lg": str(row.original_language),
            }
        )

    cat_gz_path = out_dir / "catalog_slim.json.gz"
    with gzip.open(cat_gz_path, "wt", encoding="utf-8", compresslevel=9) as gz:
        json.dump(records, gz, separators=(",", ":"))
    print(f"      catalog_slim.json.gz: {os.path.getsize(cat_gz_path) / (1024 * 1024):.2f} MB")

    print("[2/4] Exporting compact Biased SVD weights (float16 latent factors) ...")
    cf = BiasedSVDRecommender.load(src_dir)
    n_users = len(cf.idx_to_user)
    fav_ids = np.zeros((n_users, 6), dtype=np.int32)
    fav_stars = np.zeros((n_users, 6), dtype=np.float16)
    hist_counts = np.zeros(n_users, dtype=np.int32)

    for u_idx, u_id in enumerate(cf.idx_to_user):
        hist = cf.user_history.get(int(u_id), {})
        hist_counts[u_idx] = len(hist)
        top6 = sorted(hist.items(), key=lambda kv: kv[1], reverse=True)[:6]
        for j, (mid, star) in enumerate(top6):
            fav_ids[u_idx, j] = int(mid)
            fav_stars[u_idx, j] = np.float16(star)

    cf_npz_path = out_dir / "cf_svd_lite.npz"
    np.savez_compressed(
        cf_npz_path,
        global_mean=np.array([cf.global_mean], dtype=np.float32),
        idx_to_user=np.asarray(cf.idx_to_user, dtype=np.int32),
        idx_to_item=np.asarray(cf.idx_to_item, dtype=np.int32),
        user_bias=cf.user_bias.astype(np.float32),
        item_bias=cf.item_bias.astype(np.float32),
        user_factors=cf.user_factors.astype(np.float16),
        item_factors=cf.item_factors.astype(np.float16),
        fav_ids=fav_ids,
        fav_stars=fav_stars,
        hist_counts=hist_counts,
    )
    print(f"      cf_svd_lite.npz:      {os.path.getsize(cf_npz_path) / (1024 * 1024):.2f} MB")

    print("[3/4] Exporting L2-normalized 35k TF-IDF CSR matrix (float16 + uint16) ...")
    cm = ContentRecommender.load(src_dir)
    csr = cm.tfidf_matrix.tocsr()
    assert csr.shape[1] < 65535, "Vocab must fit uint16"

    tfidf_npz_path = out_dir / "tfidf_csr_lite.npz"
    np.savez_compressed(
        tfidf_npz_path,
        data=csr.data.astype(np.float16),
        indices=csr.indices.astype(np.uint16),
        indptr=csr.indptr.astype(np.int32),
        shape=np.asarray(csr.shape, dtype=np.int32),
    )
    print(f"      tfidf_csr_lite.npz:   {os.path.getsize(tfidf_npz_path) / (1024 * 1024):.2f} MB")

    print("[4/4] Copying hybrid_meta.json ...")
    meta_src = src_dir / "hybrid_meta.json"
    if not meta_src.exists():
        meta_src = BASE_DIR / "metrics_report.json"
    if meta_src.exists():
        shutil.copyfile(meta_src, out_dir / "hybrid_meta.json")

    total_mb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / (1024 * 1024)
    print(f"\nVercel Serverless ML Bundle ready at {out_dir} — Total size: {total_mb:.2f} MB!")
    return out_dir


if __name__ == "__main__":
    export_lite_bundle()
