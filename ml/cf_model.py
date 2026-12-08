"""Biased SVD Matrix Factorization (Collaborative Filtering) + 5-Fold Cross-Validation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ml.config import RANDOM_SEED, SVD_EPOCHS, SVD_FACTORS, SVD_LR, SVD_REG


@dataclass
class CVMetrics:
    baseline_rmse: float
    baseline_mae: float
    svd_rmse: float
    svd_mae: float
    fold_svd_rmses: list[float]
    fold_baseline_rmses: list[float]


class BiasedSVDRecommender:
    """
    Regularized Biased Matrix Factorization trained via fast mini-batch SGD:
        r_hat(u, i) = mu + b_u + b_i + <p_u, q_i>
    """

    def __init__(
        self,
        n_factors: int = SVD_FACTORS,
        n_epochs: int = SVD_EPOCHS,
        lr: float = SVD_LR,
        reg: float = SVD_REG,
        batch_size: int = 128,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.batch_size = batch_size
        self.random_state = random_state

        self.global_mean: float = 3.5
        self.user_to_idx: dict[int, int] = {}
        self.idx_to_user: list[int] = []
        self.item_to_idx: dict[int, int] = {}
        self.idx_to_item: np.ndarray = np.array([], dtype=np.int64)

        self.user_bias: np.ndarray = np.array([], dtype=np.float32)
        self.item_bias: np.ndarray = np.array([], dtype=np.float32)
        self.user_factors: np.ndarray = np.array([], dtype=np.float32)
        self.item_factors: np.ndarray = np.array([], dtype=np.float32)
        self.user_history: dict[int, dict[int, float]] = {}

    def fit(self, ratings_df: pd.DataFrame) -> "BiasedSVDRecommender":
        rng = np.random.default_rng(self.random_state)

        users = ratings_df["user_id"].unique()
        items = ratings_df["movie_id"].unique()

        self.idx_to_user = [int(u) for u in users]
        self.user_to_idx = {u: idx for idx, u in enumerate(self.idx_to_user)}
        self.idx_to_item = np.asarray(items, dtype=np.int64)
        self.item_to_idx = {int(m): idx for idx, m in enumerate(self.idx_to_item)}

        n_users = len(self.idx_to_user)
        n_items = len(self.idx_to_item)

        u_idx = ratings_df["user_id"].map(self.user_to_idx).to_numpy(dtype=np.int32)
        i_idx = ratings_df["movie_id"].map(self.item_to_idx).to_numpy(dtype=np.int32)
        r_val = ratings_df["rating"].to_numpy(dtype=np.float32)

        self.global_mean = float(r_val.mean())
        self.user_bias = np.zeros(n_users, dtype=np.float32)
        self.item_bias = np.zeros(n_items, dtype=np.float32)

        scale = np.float32(0.08 / np.sqrt(self.n_factors))
        self.user_factors = rng.normal(0.0, scale, size=(n_users, self.n_factors)).astype(np.float32)
        self.item_factors = rng.normal(0.0, scale, size=(n_items, self.n_factors)).astype(np.float32)

        # Store user rating history for fast personalization & exclusion at inference time
        self.user_history = {}
        for u_id, m_id, rating in zip(
            ratings_df["user_id"].to_numpy(),
            ratings_df["movie_id"].to_numpy(),
            r_val,
        ):
            self.user_history.setdefault(int(u_id), {})[int(m_id)] = float(rating)

        n_samples = len(r_val)
        order = np.arange(n_samples, dtype=np.int32)
        lr = float(self.lr)
        reg = float(self.reg)
        bs = self.batch_size

        for _ in range(self.n_epochs):
            rng.shuffle(order)
            for start in range(0, n_samples, bs):
                batch = order[start : start + bs]
                ub = u_idx[batch]
                ib = i_idx[batch]
                rb = r_val[batch]

                pu = self.user_factors[ub]
                qi = self.item_factors[ib]
                dots = np.sum(pu * qi, axis=1)
                preds = self.global_mean + self.user_bias[ub] + self.item_bias[ib] + dots
                err = rb - preds

                np.add.at(self.user_bias, ub, lr * (err - reg * self.user_bias[ub]))
                np.add.at(self.item_bias, ib, lr * (err - reg * self.item_bias[ib]))
                np.add.at(
                    self.user_factors,
                    ub,
                    lr * (err[:, None] * qi - reg * pu),
                )
                np.add.at(
                    self.item_factors,
                    ib,
                    lr * (err[:, None] * pu - reg * qi),
                )
            lr *= 0.94

        return self

    def predict_pair(self, user_id: int, movie_id: int) -> float:
        u = self.user_to_idx.get(int(user_id))
        i = self.item_to_idx.get(int(movie_id))
        pred = self.global_mean
        if u is not None:
            pred += float(self.user_bias[u])
        if i is not None:
            pred += float(self.item_bias[i])
        if u is not None and i is not None:
            pred += float(np.dot(self.user_factors[u], self.item_factors[i]))
        return float(np.clip(pred, 0.5, 5.0))

    def predict_df(self, test_df: pd.DataFrame) -> np.ndarray:
        u_mapped = test_df["user_id"].map(self.user_to_idx)
        i_mapped = test_df["movie_id"].map(self.item_to_idx)

        u_known = u_mapped.notna().to_numpy()
        i_known = i_mapped.notna().to_numpy()
        both_known = u_known & i_known

        preds = np.full(len(test_df), self.global_mean, dtype=np.float32)

        if np.any(u_known):
            u_idx = u_mapped[u_known].to_numpy(dtype=np.int32)
            preds[u_known] += self.user_bias[u_idx]
        if np.any(i_known):
            i_idx = i_mapped[i_known].to_numpy(dtype=np.int32)
            preds[i_known] += self.item_bias[i_idx]
        if np.any(both_known):
            ub = u_mapped[both_known].to_numpy(dtype=np.int32)
            ib = i_mapped[both_known].to_numpy(dtype=np.int32)
            preds[both_known] += np.sum(
                self.user_factors[ub] * self.item_factors[ib], axis=1
            )

        return np.clip(preds, 0.5, 5.0)

    def score_all_warm_items(
        self,
        user_id: int,
        exclude_rated: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (warm_movie_ids, predicted_ratings) for a known user."""
        u = self.user_to_idx.get(int(user_id))
        if u is None:
            scores = np.clip(self.global_mean + self.item_bias, 0.5, 5.0)
            return self.idx_to_item, scores.astype(np.float32)

        scores = (
            self.global_mean
            + self.user_bias[u]
            + self.item_bias
            + self.item_factors.dot(self.user_factors[u])
        )
        scores = np.clip(scores, 0.5, 5.0).astype(np.float32)

        if exclude_rated:
            rated_ids = self.user_history.get(int(user_id), {})
            for mid in rated_ids:
                idx = self.item_to_idx.get(mid)
                if idx is not None:
                    scores[idx] = -1.0

        return self.idx_to_item, scores

    def fold_in_session_ratings(
        self,
        session_ratings: dict[int, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Real-time online SVD fold-in for brand-new web-app users who rate 3-10 movies live!
        Solves ridge regression in latent space without retraining the full SVD matrix.
        """
        valid = [
            (self.item_to_idx[int(mid)], float(r))
            for mid, r in session_ratings.items()
            if int(mid) in self.item_to_idx
        ]
        if not valid:
            scores = np.clip(self.global_mean + self.item_bias, 0.5, 5.0)
            return self.idx_to_item, scores.astype(np.float32)

        item_indices = np.array([v[0] for v in valid], dtype=np.int32)
        ratings = np.array([v[1] for v in valid], dtype=np.float32)

        residuals = ratings - self.global_mean - self.item_bias[item_indices]
        u_bias = float(residuals.mean()) * (len(valid) / (len(valid) + 3.0))
        centered_res = residuals - u_bias

        Q_sub = self.item_factors[item_indices]  # (m, K)
        A = Q_sub.T @ Q_sub + 1.5 * np.eye(self.n_factors, dtype=np.float32)
        b = Q_sub.T @ centered_res
        u_vec = np.linalg.solve(A, b).astype(np.float32)

        scores = (
            self.global_mean
            + u_bias
            + self.item_bias
            + self.item_factors.dot(u_vec)
        )
        scores = np.clip(scores, 0.5, 5.0).astype(np.float32)
        for idx in item_indices:
            scores[idx] = -1.0
        return self.idx_to_item, scores

    def save(self, artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, artifacts_dir / "cf_biased_svd.pkl")

    @classmethod
    def load(cls, artifacts_dir: Path) -> "BiasedSVDRecommender":
        return joblib.load(artifacts_dir / "cf_biased_svd.pkl")


def evaluate_5fold_cv(ratings_df: pd.DataFrame) -> CVMetrics:
    """Run leak-free 5-fold cross-validation comparing Global/Weak-Prior Baseline vs Biased SVD."""
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    fold_svd_rmses: list[float] = []
    fold_base_rmses: list[float] = []
    fold_svd_maes: list[float] = []
    fold_base_maes: list[float] = []

    for fold_num, (train_idx, test_idx) in enumerate(kf.split(ratings_df), start=1):
        train_split = ratings_df.iloc[train_idx]
        test_split = ratings_df.iloc[test_idx]
        y_true = test_split["rating"].to_numpy(dtype=np.float32)

        # Baseline model: Global mean rating predictor (non-personalized baseline)
        mu = float(train_split["rating"].mean())
        base_preds = np.full_like(y_true, mu)
        base_rmse = float(np.sqrt(np.mean((y_true - base_preds) ** 2)))
        base_mae = float(np.mean(np.abs(y_true - base_preds)))

        # Personalized Biased SVD Matrix Factorization
        svd = BiasedSVDRecommender(random_state=RANDOM_SEED + fold_num)
        svd.fit(train_split)
        svd_preds = svd.predict_df(test_split)
        svd_rmse = float(np.sqrt(np.mean((y_true - svd_preds) ** 2)))
        svd_mae = float(np.mean(np.abs(y_true - svd_preds)))

        fold_base_rmses.append(base_rmse)
        fold_svd_rmses.append(svd_rmse)
        fold_base_maes.append(base_mae)
        fold_svd_maes.append(svd_mae)
        print(
            f"      Fold {fold_num}/5 -> Baseline RMSE: {base_rmse:.4f} | "
            f"Biased SVD RMSE: {svd_rmse:.4f} (MAE: {svd_mae:.4f})"
        )

    return CVMetrics(
        baseline_rmse=round(float(np.mean(fold_base_rmses)), 4),
        baseline_mae=round(float(np.mean(fold_base_maes)), 4),
        svd_rmse=round(float(np.mean(fold_svd_rmses)), 4),
        svd_mae=round(float(np.mean(fold_svd_maes)), 4),
        fold_svd_rmses=[round(x, 4) for x in fold_svd_rmses],
        fold_baseline_rmses=[round(x, 4) for x in fold_base_rmses],
    )
