from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

# --- KONFIGURASI PATH (SESUAIKAN JIKA PERLU) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "kddcup99_10_percent_dedup.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 100, 2024, 777, 999]
SUBSAMPLE_SIZE = 15000  # Untuk model berat (LOF & Agglomerative) agar cepat & aman RAM


def load_and_preprocess(csv_path: Path):
    df = pd.read_csv(csv_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    raw_labels = (
        df["labels"]
        .astype(str)
        .str.replace(r"^b'|'$", "", regex=True)
        .str.rstrip(".")
    )
    y_bin = (raw_labels != "normal").astype(int).values
    y_multi = raw_labels.values
    X_raw = df.drop(columns=["labels"])

    cat_cols = [c for c in ["protocol_type", "service", "flag"] if c in X_raw.columns]
    X_enc = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)

    t0 = time.perf_counter()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_enc)
    preprocess_time = time.perf_counter() - t0

    return X_scaled, y_bin, y_multi, preprocess_time


def eval_clustering_metrics(X, labels, y_bin, seed, sample_sil=10000):
    unique_lbls = set(labels)
    n_clusters = len(unique_lbls - {-1}) if -1 in unique_lbls else len(unique_lbls)
    noise_pct = float(np.mean(labels == -1) * 100) if -1 in unique_lbls else 0.0

    sil = np.nan
    if n_clusters >= 2 and len(np.unique(labels)) >= 2:
        try:
            n_s = min(sample_sil, len(X))
            sil = silhouette_score(X, labels, sample_size=n_s, random_state=seed)
        except Exception:
            sil = np.nan

    return {
        "n_clusters": n_clusters,
        "noise_pct": noise_pct,
        "silhouette": sil,
        "ari_bin": adjusted_rand_score(y_bin, labels),
        "ami_bin": adjusted_mutual_info_score(y_bin, labels),
    }


def eval_anomaly_scores(y_bin, y_pred_bin, anomaly_scores):
    return {
        "ari_bin": adjusted_rand_score(y_bin, y_pred_bin),
        "ami_bin": adjusted_mutual_info_score(y_bin, y_pred_bin),
        "f1_bin": f1_score(y_bin, y_pred_bin, zero_division=0),
        "roc_auc": roc_auc_score(y_bin, anomaly_scores),
        "pr_auc": average_precision_score(y_bin, anomaly_scores),
    }


def run_experiments():
    print("Membaca dan memproses dataset:", DATA_PATH)
    X_scaled, y_bin, _, prep_time = load_and_preprocess(DATA_PATH)
    print(f"Selesai preprocessing dalam {prep_time:.2f}s | Shape: {X_scaled.shape}")

    rows = []

    for seed in SEEDS:
        # Stratified subsample berbeda tiap seed untuk uji stabilitas lintas seed & sampel
        sss = StratifiedShuffleSplit(n_splits=1, test_size=SUBSAMPLE_SIZE, random_state=seed)
        _, idx_sub = next(sss.split(X_scaled, y_bin))
        X_sub, y_sub = X_scaled[idx_sub], y_bin[idx_sub]

        # 1. K-Means (full data)
        t0 = time.perf_counter()
        km = KMeans(n_clusters=2, n_init=10, random_state=seed)
        lbl_km = km.fit_predict(X_scaled)
        dt = time.perf_counter() - t0
        m = eval_clustering_metrics(X_scaled, lbl_km, y_bin, seed)
        rows.append({"seed": seed, "model": "KMeans_full", "time_s": dt, **m})

        # 2. GMM (full data)
        t0 = time.perf_counter()
        gmm = GaussianMixture(n_components=2, covariance_type="diag", random_state=seed)
        lbl_gmm = gmm.fit_predict(X_scaled)
        dt = time.perf_counter() - t0
        m = eval_clustering_metrics(X_scaled, lbl_gmm, y_bin, seed)
        rows.append({"seed": seed, "model": "GMM_full", "time_s": dt, **m})

        # 3. Isolation Forest (full data)
        t0 = time.perf_counter()
        iso = IsolationForest(
            n_estimators=100, max_samples=10000, random_state=seed, n_jobs=-1
        )
        iso.fit(X_scaled)
        scores_iso = -iso.decision_function(X_scaled)
        pred_iso = (iso.predict(X_scaled) == -1).astype(int)
        dt = time.perf_counter() - t0
        m = eval_anomaly_scores(y_bin, pred_iso, scores_iso)
        rows.append({"seed": seed, "model": "IsolationForest_full", "time_s": dt, **m})

        # 4. Agglomerative (stratified subsample)
        t0 = time.perf_counter()
        agg = AgglomerativeClustering(n_clusters=2, linkage="ward")
        lbl_agg = agg.fit_predict(X_sub)
        dt = time.perf_counter() - t0
        m = eval_clustering_metrics(X_sub, lbl_agg, y_sub, seed)
        rows.append({"seed": seed, "model": "Agglomerative_strat15k", "time_s": dt, **m})

        # 5. LOF (stratified subsample)
        t0 = time.perf_counter()
        lof = LocalOutlierFactor(n_neighbors=20, n_jobs=-1)
        pred_lof = (lof.fit_predict(X_sub) == -1).astype(int)
        scores_lof = -lof.negative_outlier_factor_
        dt = time.perf_counter() - t0
        m = eval_anomaly_scores(y_sub, pred_lof, scores_lof)
        rows.append({"seed": seed, "model": "LOF_strat15k", "time_s": dt, **m})

        print(f"Seed {seed} selesai.")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "skenario3_raw_runs.csv", index=False)

    numeric_cols = [
        c for c in res_df.select_dtypes(include=[np.number]).columns if c != "seed"
    ]
    summary = res_df.groupby("model")[numeric_cols].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT_DIR / "skenario3_stability_summary.csv")

    print("\n=== RINGKASAN RATA-RATA & STD (5 SEED) ===")
    print(summary.to_string())
    print("\nFile tersimpan di folder 'outputs/'.")


if __name__ == "__main__":
    run_experiments()