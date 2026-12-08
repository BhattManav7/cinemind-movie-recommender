# CineMind Hybrid ML Pipeline (`ml/`)

End-to-end Machine Learning engine built on the **29,912-title TMDB Movie Catalog** (`TMDB_movie_dataset_v11.csv`), combining **Biased SVD Collaborative Filtering**, **L2-Normalized TF-IDF Content-Based Filtering**, and **Dual-Pool Weighted Hybrid Re-ranking**.

## Architecture & Modules

1. **`ml/config.py`** — Hyperparameters (`SVD_FACTORS=48`, `TFIDF_MAX_FEATURES=35000`, `MIN_VOTE_COUNT=45`) and automatic artifact path resolution.
2. **`ml/prepare_data.py`** — Cleans the 1.53M raw TMDB dump to **29,912 released, non-adult feature films**, computes **IMDB Bayesian Weighted Ratings**:
   $$WR_i = \frac{v_i}{v_i + m} R_i + \frac{m}{v_i + m} C$$
   and engineers a weighted `content_soup` (`genres` $3\times$, `keywords` $2\times$, `studios`, `language`, `decade`, `tagline` + `overview`). Also loads `data/ml-latest-small/ratings.csv` if present or generates a TMDB-anchored user-rating benchmark (`1,200` users, `123,883` ratings across `9,504` warm titles and `20,408` cold-start long-tail titles).
3. **`ml/content_model.py`** (`ContentRecommender`) — Fits a `35,000`-feature unigram/bigram `TfidfVectorizer` (`sublinear_tf=True`) and builds **rating-weighted user preference vectors** (amplifying 4–5★ favorites while lightly discounting <2.5★ dislikes) + explainable item-to-item similarity.
4. **`ml/cf_model.py`** (`BiasedSVDRecommender`) — Mini-batch SGD Biased Matrix Factorization:
   $$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$$
   Includes **leak-free 5-fold cross-validation** against the non-personalized baseline and **real-time online ridge SVD fold-in** (`fold_in_session_ratings`) so brand-new web visitors get instant collaborative predictions after rating 3+ movies live.
5. **`ml/hybrid_model.py`** (`HybridRecommender`) — Fuses percentile-calibrated CF, CBF, and Bayesian quality scores across **both warm and cold-start pools**, supporting:
   - `recommend_for_user(user_id, n=10)`
   - `recommend_from_session({movie_id: star_rating}, n=12)`
   - `recommend_similar_hybrid(movie_id, n=12)`
   - `search_catalog(query, genre, limit)`
6. **`ml/train_pipeline.py`** — Runs data prep, TF-IDF fitting, 5-Fold CV (`RMSE` & `MAE`), held-out 80/20 Top-10 ranking evaluation (`Precision@10`, `NDCG@10`, `Catalog Coverage`), and saves production artifacts.

## Run From Scratch

```bash
python -m ml.train_pipeline
```
