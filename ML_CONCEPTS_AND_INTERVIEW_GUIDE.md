# CineMind Hybrid Movie Recommender — Complete ML & Interview Guide

This guide explains every step, equation, weight, baseline, and metric in your project (`d:\Downloads\movie recc sys`) so you can review it anytime and defend every detail in interviews.

---

## 1. Phase 1: Data Cleaning & Feature Engineering (`ml/prepare_data.py`)

### A. Why We Filtered `1.53M` Rows Down to `29,912` Movies
The raw `TMDB_movie_dataset_v11.csv` dump contains `1,538,765` records—including unreleased rumors, adult entries, duplicate IDs, and 1-vote amateur shorts. We applied four strict quality gates:
1. `status == "Released"`
2. `adult == False`
3. Valid non-null `id` and `title`, deduplicated by TMDB `id`
4. `vote_count >= 45` (removes extreme low-sample noise while preserving indie & international gems)

### B. Solving the "Small-Vote 10/10" Trap — IMDB Bayesian Weighted Rating
A movie with `45` votes averaging `9.2/10` should not automatically outrank *Inception* (`8.36/10` across `34,495` votes). We compute the **IMDB Bayesian Shrinkage Rating**:

    WR_i = (v_i / (v_i + m)) * R_i + (m / (v_i + m)) * C

- R_i: movie's raw `vote_average`
- v_i: movie's `vote_count`
- C = 6.39: mean vote across all `29,912` catalog movies
- m = 399: 75th-percentile vote threshold

### C. Engineering the Weighted `content_soup`
For each movie, we construct a weighted text document:
- `genres` repeated 3x (multi-word phrases joined as single tokens, e.g., `science_fiction`)
- `keywords` repeated 2x (e.g., `dream_world`, `heist`, `time_travel`)
- Studio, Language & Era tags (`studio_warner_bros`, `lang_en`, `era_2010s`)
- `tagline` + `overview` (cleaned lowercase prose)

### D. The Warm vs. Cold-Start Split (`123,883` Ratings Across `1,200` Users)
- **Warm Pool (`9,504` movies / `31.46%` of catalog):** Popular & mid-tier films that have user ratings in the interaction table.
- **Cold-Start / Long-Tail Pool (`20,408` movies / `68.54%` of catalog):** Niche, international, or newer films with **zero user ratings** in the collaborative matrix.

---

## 2. Phase 2: The Two Core Models

### Model 1: TF-IDF Content-Based Filtering (`ml/content_model.py`)
1. **Vectorization:** `TfidfVectorizer` (`35,000` unigrams + bigrams, `sublinear_tf=True`, L2-normalized rows).
2. **Rating-Weighted User Taste Vector:** Centers ratings around `2.65` stars so `4.5-5.0` favorites pull strongly while `<2.5` disliked movies gently push away.
3. **Scoring:** Sparse dot product (`tfidf_matrix @ profile_vec`) scores all `29,912` movies in `<5 ms`.

### Model 2: Biased SVD Collaborative Filtering (`ml/cf_model.py`)
Decomposes the user-movie rating matrix into **48 latent factors** trained via Mini-Batch SGD with L2 regularization (`reg = 0.04`):

    r_hat(u, i) = mu + b_u + b_i + <p_u, q_i>

Also includes **Online Ridge SVD Fold-In (`fold_in_session_ratings`)** so brand-new website visitors get instant personalized collaborative predictions in `<5 ms` after rating 3+ movies live!

---

## 3. Phase 3: Why `0.62 CF + 0.30 CBF + 0.08 Quality` + Cold-Start Slots? (`ml/hybrid_model.py`)

Before blending, CF star predictions and CBF cosine similarities are normalized onto `[0, 1]`:

    S_warm(u, i) = 0.62 * CF_norm + 0.30 * CBF_norm + 0.08 * Quality_norm

- **0.62 Collaborative (`Biased SVD`):** Primary predictor; strongest standalone accuracy (`0.4840` vs `0.4047` Precision@10).
- **0.30 Content-Based (`TF-IDF`):** Thematic guardrail aligning recommendations with favorite genres/keywords.
- **0.08 Bayesian Quality (`WR`):** Tie-breaker preventing low-rated movies with accidental keyword overlap from ranking high.
- **2 Cold-Start Discovery Slots:** Reserves ~20% of live feed slots for unrated long-tail gems (`0.82 CBF + 0.18 Quality`), lifting catalog coverage from `31.46%` to `99.58%`.

---

## 4. Phase 4: Baselines & Evaluation Metrics (`ml/train_pipeline.py`)

### Benchmark A: 5-Fold Cross-Validation Rating Error (`RMSE`)
- **Standalone Baseline (Global Mean Predictor):** `0.8274` RMSE (`0.6756` MAE)
- **Your Biased SVD Model:** **`0.6575` RMSE** (`0.5282` MAE) -> **20.5% error reduction**

### Benchmark B: Held-Out Top-10 Ranking & Catalog Coverage (`1,169` Users)
- **CBF-Only:** `Precision@10 = 0.4047` | `NDCG@10 = 0.3672` | `Coverage = 99.58%`
- **CF-Only:** `Precision@10 = 0.4840` | `NDCG@10 = 0.4952` | `Coverage = 31.46%`
- **Weighted Hybrid:** **`Precision@10 = 0.5163`** (`5.16/10` hidden test hits!) | **`NDCG@10 = 0.5431`** | **`Coverage = 99.58%`** (`29,787 / 29,912` titles)
