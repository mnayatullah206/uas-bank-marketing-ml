"""Tahapan alur kerja end-to-end. Dipakai oleh notebook DAN oleh run_all.py (jalur kode yang sama)."""
import hashlib
import importlib.metadata as md
import json
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TimeSeriesSplit, cross_validate

from . import config as C
from .metrics import SCORING, _topk_idx, precision_at_k, recall_at_k
from .models import PARAM_GRIDS, build_pipeline, get_models

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> None:
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / f"{name}.csv", index=index)


# ----------------------------------------------------------------------------- lingkungan
def environment_log(save: bool = True) -> dict:
    pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib"]
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **{p: md.version(p) for p in pkgs},
        "seed": C.SEED,
        "data_file": C.DATA_PATH.name,
        "data_sha256": hashlib.sha256(C.DATA_PATH.read_bytes()).hexdigest(),
        "dijalankan_pada": datetime.now().isoformat(timespec="seconds"),
    }
    if save:
        C.LOGS.mkdir(parents=True, exist_ok=True)
        (C.LOGS / "environment.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info


# ----------------------------------------------------------------------------- data
def load_data():
    """Kembalikan X (fitur mentah), y (0/1), meta (periode hasil inferensi; BUKAN fitur)."""
    df = pd.read_csv(C.DATA_PATH, sep=";")
    y = (df[C.TARGET] == "yes").astype(int)
    X = df.drop(columns=[C.TARGET])
    mo = X["month"].map({m: i for i, m in enumerate(MONTHS, 1)}).to_numpy()
    # berkas terurut waktu & tanpa kolom tahun: tahun baru setiap bulan "mundur" (mis. des -> mar)
    year = 2008 + np.cumsum(np.r_[0, (mo[1:] < mo[:-1]).astype(int)])
    meta = pd.DataFrame({"year": year, "month": X["month"],
                         "period": [f"{y_}-{m:02d}" for y_, m in zip(year, mo)]})
    return X, y, meta


def temporal_split(X, y, meta, test_fraction: float = C.TEST_FRACTION):
    cut = int(len(X) * (1 - test_fraction))
    parts = {"train": slice(0, cut), "test": slice(cut, None)}
    return tuple(obj.iloc[parts[k]].reset_index(drop=True)
                 for obj in (X, y, meta) for k in ("train", "test"))


def audit_columns(X: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "dtype": X.dtypes.astype(str),
        "missing_NaN": X.isna().sum(),
        "unknown_label": [(X[c] == "unknown").sum() if X[c].dtype == object or str(X[c].dtype) == "str" else 0
                          for c in X.columns],
        "unique": X.nunique(),
    })
    out["unknown_pct"] = (out["unknown_label"] / len(X) * 100).round(2)
    return out


def period_profile(X, y, meta) -> pd.DataFrame:
    d = pd.DataFrame({"period": meta["period"], "y": y, "euribor3m": X["euribor3m"]})
    g = d.groupby("period", sort=True).agg(n=("y", "size"), positive_rate=("y", "mean"),
                                           euribor3m_mean=("euribor3m", "mean"))
    return g.round(4)


def consistency_checks(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Aturan konsistensi antar-kolom + duplikasi. Temuan dicatat, bukan dihapus diam-diam."""
    rows = [
        ("pdays=999 tetapi previous>0 (ada kontak lalu, tanggal tidak tercatat)", int(((X.pdays == 999) & (X.previous > 0)).sum())),
        ("pdays=999 tetapi poutcome='failure'", int(((X.pdays == 999) & (X.poutcome == "failure")).sum())),
        ("pdays!=999 tetapi poutcome='nonexistent'", int(((X.pdays != 999) & (X.poutcome == "nonexistent")).sum())),
        ("previous=0 tetapi poutcome!='nonexistent'", int(((X.previous == 0) & (X.poutcome != "nonexistent")).sum())),
        ("duration=0 (panggilan tanpa durasi)", int((X.duration == 0).sum())),
        ("baris duplikat penuh (21 kolom)", int(X.assign(y=y).duplicated().sum())),
        ("age di luar 18-100", int(((X.age < 18) | (X.age > 100)).sum())),
    ]
    return pd.DataFrame(rows, columns=["aturan", "jumlah_baris"]).set_index("aturan")


def shift_profile(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Perbandingan komposisi train vs test (pergeseran kovariat & label)."""
    def prof(X, y):
        return {"n": len(X), "positive_rate": y.mean(),
                "poutcome=success": (X.poutcome == "success").mean(),
                "poutcome=failure": (X.poutcome == "failure").mean(),
                "pdays tercatat (!=999)": (X.pdays != 999).mean(),
                "contact=cellular": (X.contact == "cellular").mean(),
                "usia 60+": (X.age >= 60).mean(),
                "job=student/retired": X.job.isin(["student", "retired"]).mean(),
                "euribor3m rata-rata": X.euribor3m.mean()}
    return pd.DataFrame({"train": prof(X_train, y_train), "test": prof(X_test, y_test)}).round(4)


# ----------------------------------------------------------------------------- validasi silang
def _tscv():
    return TimeSeriesSplit(n_splits=C.N_SPLITS)


def fold_profile(X_train, y_train, meta_train) -> pd.DataFrame:
    rows = []
    for i, (tr, va) in enumerate(_tscv().split(X_train), 1):
        rows.append({"fold": i, "n_train": len(tr), "n_val": len(va),
                     "val_positive_rate": round(float(y_train.iloc[va].mean()), 4),
                     "val_poutcome_success": round(float((X_train["poutcome"].iloc[va] == "success").mean()), 4),
                     "val_pdays_tercatat": round(float((X_train["pdays"].iloc[va] != 999).mean()), 4),
                     "val_periode": f"{meta_train['period'].iloc[va[0]]} .. {meta_train['period'].iloc[va[-1]]}"})
    return pd.DataFrame(rows).set_index("fold")


def _cv_rows(cv, X, y, feature_sets, models, tag):
    rows = []
    for fs in feature_sets:
        for name, est in models.items():
            pipe = build_pipeline(clone(est), fs)
            res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=1, error_score="raise")
            for i in range(len(res["fit_time"])):
                rows.append({"protokol": tag, "feature_set": fs, "model": name, "fold": i + 1,
                             "pr_auc": res["test_pr_auc"][i], "roc_auc": res["test_roc_auc"][i],
                             "recall_at_20": res["test_recall_at_20"][i],
                             "brier": -res["test_neg_brier"][i], "fit_time_s": res["fit_time"][i]})
    return pd.DataFrame(rows)


def temporal_cv(X_train, y_train, save: bool = True):
    """Validasi berurutan (expanding window) untuk SEMUA model & set fitur dengan split/metrik identik."""
    from .features import FEATURE_SETS
    long = _cv_rows(_tscv(), X_train, y_train, list(FEATURE_SETS), get_models(), "temporal")
    summ = summarize_cv(long)
    if save:
        save_table(long, "cv_temporal_per_fold", index=False)
        save_table(summ, "cv_temporal_ringkasan")
    return long, summ


def summarize_cv(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["feature_set", "model"], sort=False)
    out = g[["pr_auc", "roc_auc", "recall_at_20", "brier"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["fit_time_s_mean"] = g["fit_time_s"].mean()
    return out.round(4)


def random_cv_contrast(X_train, y_train, save: bool = True):
    """Kontras: CV acak-berstrata pada data train yang sama (HANYA validasi; test tidak disentuh)."""
    from .features import DEPLOYABLE_SETS
    cv = StratifiedKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED)
    long = _cv_rows(cv, X_train, y_train, DEPLOYABLE_SETS, get_models(), "acak_berstrata")
    summ = summarize_cv(long)
    if save:
        save_table(long, "cv_acak_per_fold", index=False)
        save_table(summ, "cv_acak_ringkasan")
    return long, summ


def select_final(summary: pd.DataFrame):
    """Pilih (model, feature_set) terbaik menurut PR-AUC CV temporal; baseline & benchmark dikecualikan."""
    from .features import DEPLOYABLE_SETS
    cand = summary.reset_index()
    cand = cand[cand["feature_set"].isin(DEPLOYABLE_SETS) & (cand["model"] != "baseline_dummy")]
    best = cand.sort_values(f"{C.PRIMARY_METRIC}_mean", ascending=False).iloc[0]
    return best["model"], best["feature_set"]


# ----------------------------------------------------------------------------- tuning
def tune(model_name, feature_set, X_train, y_train, save: bool = True):
    pipe = build_pipeline(clone(get_models()[model_name]), feature_set)
    search = GridSearchCV(pipe, PARAM_GRIDS[model_name], scoring="average_precision",
                          cv=_tscv(), n_jobs=1, refit=True, return_train_score=True)
    t0 = time.time()
    search.fit(X_train, y_train)
    secs = time.time() - t0
    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    top = res[["params", "mean_test_score", "std_test_score", "mean_train_score",
               "mean_fit_time", "rank_test_score"]].head(5).reset_index(drop=True)
    meta = {"model": model_name, "feature_set": feature_set,
            "n_kandidat": int(len(res)), "n_fit": int(len(res) * C.N_SPLITS),
            "waktu_total_detik": round(secs, 1), "best_params": {k: (v if not isinstance(v, np.generic) else v.item())
                                                                  for k, v in search.best_params_.items()},
            "best_cv_pr_auc": round(float(search.best_score_), 4)}
    if save:
        save_table(top.astype({"params": str}), "tuning_top5", index=False)
        save_table(res.astype({"params": str}), "tuning_semua", index=False)
        (C.LOGS / "tuning.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return search, top, meta


# ----------------------------------------------------------------------------- evaluasi test (SATU KALI)
def metrics_from_scores(y, s) -> dict:
    y = np.asarray(y)
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "recall_at_20": recall_at_k(y, s), "precision_at_20": precision_at_k(y, s),
            "brier": brier_score_loss(y, s), "base_rate": float(y.mean()),
            "mean_predicted": float(np.mean(s))}


def final_test(search, X_train, y_train, X_test, y_test, save: bool = True):
    """Evaluasi model final satu kali pada test. Baseline dilatih di train hanya sebagai rujukan."""
    final = search.best_estimator_
    s_final = final.predict_proba(X_test)[:, 1]
    base = build_pipeline(clone(get_models()["baseline_dummy"]), "A_tanpa_makro").fit(X_train, y_train)
    s_base = base.predict_proba(X_test)[:, 1]
    tab = pd.DataFrame({"model_final": metrics_from_scores(y_test, s_final),
                        "baseline_dummy": metrics_from_scores(y_test, s_base)}).T.round(4)
    if save:
        save_table(tab, "test_final")
        pd.DataFrame({"y_true": np.asarray(y_test), "score": s_final}).to_csv(
            C.TABLES / "test_predictions.csv", index=False)
    return final, s_final, tab


def bootstrap_ci(y, s, n_boot: int = C.N_BOOT, seed: int = C.SEED, save: bool = True) -> pd.DataFrame:
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("pr_auc", "roc_auc", "recall_at_20", "precision_at_20")}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        m = metrics_from_scores(y[i], s[i])
        for k in out:
            out[k].append(m[k])
    tab = pd.DataFrame({k: {"p2.5": np.percentile(v, 2.5), "median": np.median(v), "p97.5": np.percentile(v, 97.5)}
                        for k, v in out.items()}).T.round(4)
    if save:
        save_table(tab, "test_bootstrap_ci")
    return tab


def calibration_table(y, s, save: bool = True) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(s)})
    d["bin"] = pd.qcut(d["s"].rank(method="first"), 10, labels=False)
    tab = d.groupby("bin").agg(n=("y", "size"), mean_predicted=("s", "mean"), observed_rate=("y", "mean")).round(4)
    if save:
        save_table(tab, "test_kalibrasi_desil")
    return tab


# ----------------------------------------------------------------------------- analisis segmen
def add_segments(X_test: pd.DataFrame, meta_test: pd.DataFrame) -> pd.DataFrame:
    seg = pd.DataFrame(index=X_test.index)
    seg["usia"] = pd.cut(X_test["age"], [0, 29, 44, 59, 200], labels=["<30", "30-44", "45-59", "60+"]).astype(str)
    seg["pekerjaan"] = X_test["job"]
    seg["hasil_kampanye_lalu"] = X_test["poutcome"]
    seg["jenis_kontak"] = X_test["contact"]
    seg["tahun_test"] = meta_test["year"].astype(str)
    seg["pendidikan"] = X_test["education"]
    return seg


def segment_report(seg: pd.DataFrame, y, s, save: bool = True) -> pd.DataFrame:
    """Kinerja per segmen pada ambang global yang sama (top-20% skor test)."""
    y, s = np.asarray(y), np.asarray(s)
    sel = np.zeros(len(y), dtype=bool)
    sel[_topk_idx(s)] = True
    rows = []
    for dim in seg.columns:
        for grp, idx in seg.groupby(dim).indices.items():
            yy, ss, sl = y[idx], s[idx], sel[idx]
            pos = int(yy.sum())
            rows.append({
                "dimensi": dim, "kelompok": grp, "n": len(idx), "positif": pos,
                "base_rate": round(yy.mean(), 4), "selection_rate": round(sl.mean(), 4),
                "precision": round(yy[sl].mean(), 4) if sl.any() else np.nan,
                "recall_TPR": round(yy[sl].sum() / pos, 4) if pos else np.nan,
                "pr_auc": round(average_precision_score(yy, ss), 4) if 0 < pos < len(idx) else np.nan,
                "roc_auc": round(roc_auc_score(yy, ss), 4) if 0 < pos < len(idx) else np.nan,
                "andal": pos >= C.MIN_POS_SEGMEN and (len(idx) - pos) >= C.MIN_POS_SEGMEN,
            })
    tab = pd.DataFrame(rows)
    if save:
        save_table(tab, "test_segmen", index=False)
    return tab


def worst_errors(X_test, y, s, k: int = 8, save: bool = True):
    """Kasus galat paling parah: positif sebenarnya dengan skor terendah (FN) & negatif dengan skor tertinggi (FP)."""
    d = X_test.copy()
    d["y_true"], d["score"] = np.asarray(y), np.asarray(s)
    fn = d[d.y_true == 1].nsmallest(k, "score")
    fp = d[d.y_true == 0].nlargest(k, "score")
    cols = ["age", "job", "education", "contact", "month", "poutcome", "pdays", "previous", "y_true", "score"]
    if save:
        fn[cols].round(4).to_csv(C.TABLES / "test_fn_terparah.csv")
        fp[cols].round(4).to_csv(C.TABLES / "test_fp_terparah.csv")
    return fn[cols].round(4), fp[cols].round(4)


def exploratory_without_success(X_test, y, s, save: bool = True) -> pd.DataFrame:
    """EKSPLORATIF (pasca-hoc, bukan dasar pemilihan model): seberapa banyak kinerja test bergantung
    pada segmen poutcome='success'? Metrik dihitung ulang di dalam tiap himpunan bagian."""
    y, s = np.asarray(y), np.asarray(s)
    ok = (X_test["poutcome"] != "success").to_numpy()
    rows = {}
    for nama, m in (("semua test", np.ones(len(y), bool)), ("tanpa poutcome=success", ok),
                    ("hanya poutcome=success", ~ok)):
        mm = metrics_from_scores(y[m], s[m])
        rows[nama] = {"n": int(m.sum()), "base_rate": mm["base_rate"], "pr_auc": mm["pr_auc"],
                      "roc_auc": mm["roc_auc"], "recall_at_20": mm["recall_at_20"],
                      "precision_at_20": mm["precision_at_20"]}
    tab = pd.DataFrame(rows).T.round(4)
    if save:
        save_table(tab, "test_eksploratif_tanpa_success")
    return tab
