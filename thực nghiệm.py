import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor


def load_movielens(data_dir: str = "ml-latest-small"):
    movies = pd.read_csv(f"{data_dir}/movies.csv")
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    tags = pd.read_csv(f"{data_dir}/tags.csv")
    return movies, ratings, tags


def build_content_features(
    movies: pd.DataFrame, tags: pd.DataFrame, n_components: int = 16
) -> pd.DataFrame:
    tags_grp = (
        tags.groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x.astype(str).str.lower()))
        .reset_index()
    )
    m_cont = movies.merge(tags_grp, on="movieId", how="left")
    m_cont["genres_clean"] = (
        m_cont["genres"]
        .fillna("")
        .str.lower()
        .str.replace("|", " ", regex=False)
    )
    m_cont["soup"] = m_cont["genres_clean"] + " " + m_cont["tag"].fillna("")

    tfidf = TfidfVectorizer(stop_words="english", max_features=500)
    tfidf_mat = tfidf.fit_transform(m_cont["soup"]).toarray()

    actual_cols = min(n_components, tfidf_mat.shape[1])
    cols = [f"tfidf_{i}" for i in range(actual_cols)]
    m_tfidf_df = pd.DataFrame(
        tfidf_mat[:, :actual_cols], index=m_cont["movieId"], columns=cols
    )
    if actual_cols < n_components:
        for i in range(actual_cols, n_components):
            m_tfidf_df[f"tfidf_{i}"] = 0.0
    return m_tfidf_df


def fit_and_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    m_tfidf_df: pd.DataFrame,
    k_svd: int = 25,
    dl_emb_dim: int = 16,
    alpha_l2: float = 0.1,
) -> dict:
    # 1. User/Item Bias Baseline
    mu = train_df["rating"].mean()
    u_mean = train_df.groupby("userId")["rating"].mean()
    m_mean = train_df.groupby("movieId")["rating"].mean()

    def pred_bias(df_sub: pd.DataFrame) -> np.ndarray:
        u_b = df_sub["userId"].map(u_mean).fillna(mu).values - mu
        m_b = df_sub["movieId"].map(m_mean).fillna(mu).values - mu
        return np.clip(mu + u_b + m_b, 0.5, 5.0)

    preds_bias = pred_bias(test_df)

    # 2. Truncated SVD (k = 25)
    R_pivot = train_df.pivot(index="userId", columns="movieId", values="rating")
    user_means_series = R_pivot.mean(axis=1)
    R_demeaned = R_pivot.sub(user_means_series, axis=0).fillna(0.0)

    actual_k = min(k_svd, min(R_demeaned.shape) - 1)
    svd = TruncatedSVD(n_components=actual_k, random_state=42)
    U_svd = svd.fit_transform(R_demeaned)
    Vt_svd = svd.components_

    R_pred_svd = pd.DataFrame(
        np.dot(U_svd, Vt_svd) + user_means_series.values[:, None],
        index=R_pivot.index,
        columns=R_pivot.columns,
    )

    def pred_svd(df_sub: pd.DataFrame) -> np.ndarray:
        out = []
        for r in df_sub.itertuples():
            if r.userId in R_pred_svd.index and r.movieId in R_pred_svd.columns:
                val = R_pred_svd.loc[r.userId, r.movieId]
                out.append(mu if np.isnan(val) else val)
            else:
                out.append(user_means_series.get(r.userId, mu))
        return np.clip(np.array(out, dtype=float), 0.5, 5.0)

    preds_svd = pred_svd(test_df)

    # 3. Hybrid NeuMF-MLP (64 -> 32 -> 16)
    emb_k = min(dl_emb_dim, actual_k)
    u_emb_df = pd.DataFrame(U_svd[:, :emb_k], index=R_pivot.index)
    m_emb_df = pd.DataFrame(Vt_svd[:emb_k, :].T, index=R_pivot.columns)

    def build_dl_features(df_sub: pd.DataFrame) -> np.ndarray:
        u_f = u_emb_df.reindex(df_sub["userId"]).fillna(0.0).values
        m_f = m_emb_df.reindex(df_sub["movieId"]).fillna(0.0).values
        if u_f.shape[1] < dl_emb_dim:
            u_f = np.pad(u_f, ((0, 0), (0, dl_emb_dim - u_f.shape[1])))
        if m_f.shape[1] < dl_emb_dim:
            m_f = np.pad(m_f, ((0, 0), (0, dl_emb_dim - m_f.shape[1])))
        c_f = m_tfidf_df.reindex(df_sub["movieId"]).fillna(0.0).values
        u_b = df_sub["userId"].map(u_mean).fillna(mu).values[:, None]
        m_b = df_sub["movieId"].map(m_mean).fillna(mu).values[:, None]
        return np.hstack([u_f, m_f, u_f * m_f, c_f, u_b, m_b])

    X_train_dl = build_dl_features(train_df)
    y_train_dl = train_df["rating"].values
    X_test_dl = build_dl_features(test_df)

    dl_model = MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        alpha=alpha_l2,
        batch_size=512,
        max_iter=20,
        random_state=42,
    )
    dl_model.fit(X_train_dl, y_train_dl)
    preds_dl = np.clip(dl_model.predict(X_test_dl), 0.5, 5.0)

    # 4. Hybrid Ensemble (0.50 DL + 0.35 SVD + 0.15 Bias)
    preds_hybrid = np.clip(
        0.50 * preds_dl + 0.35 * preds_svd + 0.15 * preds_bias, 0.5, 5.0
    )

    return {
        "Bias Baseline": preds_bias,
        "Truncated SVD": preds_svd,
        "Hybrid NeuMF-MLP": preds_dl,
        "Hybrid Ensemble": preds_hybrid,
    }


def compute_ranking_metrics(
    test_df: pd.DataFrame, preds: np.ndarray, k: int = 10, threshold: float = 4.0
) -> tuple:
    df_eval = test_df[["userId", "movieId", "rating"]].copy()
    df_eval["pred"] = preds

    precisions, recalls, ndcgs = [], [], []
    for _, grp in df_eval.groupby("userId"):
        relevant = set(grp[grp["rating"] >= threshold]["movieId"])
        if not relevant:
            continue
        top_k = grp.sort_values("pred", ascending=False).head(k)
        rec_items = list(top_k["movieId"])
        hits = [1.0 if m in relevant else 0.0 for m in rec_items]

        precisions.append(sum(hits) / k)
        recalls.append(sum(hits) / len(relevant))

        dcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(hits))
        ideal_hits = sorted(hits, reverse=True)
        idcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(ideal_hits))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(ndcgs))


def main():
    movies, ratings, tags = load_movielens("ml-latest-small")
    m_tfidf_df = build_content_features(movies, tags, n_components=16)

    # Split 80/20
    train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42)
    y_true = test_df["rating"].values
    pred_dict = fit_and_predict(
        train_df, test_df, m_tfidf_df, k_svd=25, dl_emb_dim=16, alpha_l2=0.1
    )

    print("=== KẾT QUẢ TRÊN TẬP KIỂM THỬ (80/20) ===")
    for name, p in pred_dict.items():
        rmse = np.sqrt(mean_squared_error(y_true, p))
        mae = mean_absolute_error(y_true, p)
        p10, r10, ndcg10 = compute_ranking_metrics(test_df, p, k=10)
        print(
            f"{name:18s} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | "
            f"P@10: {p10:.4f} | R@10: {r10:.4f} | NDCG@10: {ndcg10:.4f}"
        )

    # 5-Fold Cross-Validation
    print("\n=== KIỂM ĐỊNH CHÉO 5-FOLD ===")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_rmses, fold_maes = [], []
    for fold, (tr_idx, te_idx) in enumerate(kf.split(ratings), start=1):
        tr_f, te_f = ratings.iloc[tr_idx], ratings.iloc[te_idx]
        p_hyb = fit_and_predict(tr_f, te_f, m_tfidf_df)["Hybrid Ensemble"]
        rmse_f = np.sqrt(mean_squared_error(te_f["rating"].values, p_hyb))
        mae_f = mean_absolute_error(te_f["rating"].values, p_hyb)
        fold_rmses.append(rmse_f)
        fold_maes.append(mae_f)
        print(f"Fold {fold}: RMSE = {rmse_f:.4f} | MAE = {mae_f:.4f}")

    print(
        f"Trung bình 5-Fold: RMSE = {np.mean(fold_rmses):.4f} ± {np.std(fold_rmses):.4f} | "
        f"MAE = {np.mean(fold_maes):.4f} ± {np.std(fold_maes):.4f}"
    )


if __name__ == "__main__":
    main()