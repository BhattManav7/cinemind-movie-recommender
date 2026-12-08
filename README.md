# CineMind — Hybrid AI Movie Recommendation Web App

Full-stack streaming-style movie discovery & recommendation platform built on **29,912 cleaned TMDB feature films**, fusing **Biased SVD Matrix Factorization (Collaborative Filtering)**, **35,000-Term TF-IDF Content-Based Filtering**, **IMDB Bayesian Quality Re-ranking**, and **Live TMDB v3 API Enrichment** (HD posters, 4K backdrops, YouTube trailers, and cast).

---

## Key Metrics (5-Fold CV & 80/20 Leak-Free Holdout)

- **Catalog:** `29,912` released, non-adult feature films (cleaned from `1.53M` raw TMDB records)
- **5-Fold CV Rating Error:** **`0.6575` RMSE** (`Biased SVD`, 48 latent factors) vs. **`0.8274` RMSE** (`Baseline`) — **20.5% error reduction**
- **Top-10 Ranking Quality:** **`0.5431` NDCG@10** & **`0.5163` Precision@10** (outperforming standalone CF `0.4840` & standalone CBF `0.4047`)
- **Catalog Coverage:** **`99.58%`** (`29,787 / 29,912` titles) via dual-pool warm + cold-start long-tail discovery (vs. `31.46%` max reach for pure CF)
- **Serverless Runtime:** Pure-NumPy CSR sparse TF-IDF + float16 SVD bundle (`12.65 MB` total, `<380 ms` cold start, `<60 MB` serverless footprint for Vercel)

---

## Run Locally

Double-click **`run_app.bat`**, or run:
```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **[http://localhost:8000](http://localhost:8000)**.

---

## Push to GitHub & Host on Vercel

1. **Push to GitHub (1 Click):**
   Double-click **`push_to_github.bat`** — it copies the `12.65 MB` `artifacts_lite/` model bundle into the repo (while `.gitignore` keeps `.env` and the raw `1.53M`-row CSV private/excluded), commits everything, and creates + pushes your public GitHub repository via `gh`.
2. **Deploy on Vercel (45 Seconds):**
   - Go to **[vercel.com/new](https://vercel.com/new)** and click **Import** next to your newly pushed GitHub repository.
   - Expand **Environment Variables** and add:
     - **Key:** `TMDB_API_KEY`
     - **Value:** *(your TMDB API key from `.env`)*
   - Click **Deploy** — Vercel automatically detects `vercel.json` + `api/index.py` and publishes your live global `https://...vercel.app` link!
