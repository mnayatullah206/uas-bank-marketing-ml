"""Figur untuk artikel. Membaca tabel dari outputs/tables (hasil run_all), menulis PNG ke outputs/figures.
Palet kategorikal tervalidasi (urutan tetap): biru, oranye, aqua, kuning; abu-abu = baseline.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from . import config as C

BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"logistic_regression": "Regresi logistik", "decision_tree": "Pohon keputusan",
         "random_forest": "Random forest", "hist_gradient_boosting": "Gradient boosting",
         "baseline_dummy": "Baseline (prior)"}
COLOR = {"logistic_regression": BLUE, "decision_tree": ORANGE, "random_forest": AQUA,
         "hist_gradient_boosting": YELLOW, "baseline_dummy": GRAY}
MARK = {"logistic_regression": "o", "decision_tree": "s", "random_forest": "^", "hist_gradient_boosting": "D"}
MODELS = ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting"]


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bdbdbd", "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    })


def _c(v, nd=2):
    """Format angka dengan koma desimal (konvensi tulisan Indonesia)."""
    return f"{v:.{nd}f}".replace(".", ",")


def _save(fig, name):
    C.FIGS.mkdir(parents=True, exist_ok=True)
    path = C.FIGS / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def _t(name):
    return pd.read_csv(C.TABLES / f"{name}.csv")


def fig_drift():
    d = _t("profil_periode")
    x = np.arange(len(d))
    cut = d.index[d.period == "2009-05"][0]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for a in ax:
        a.axvspan(cut, len(d) - 0.5, color="#f1f1f1", zorder=0)
    ax[0].bar(x, d.positive_rate * 100, color=BLUE, width=0.7)
    ax[0].set_ylabel("Pelanggan berlangganan (%)")
    ax[0].set_title("Tingkat berlangganan melonjak dari ±5% (2008) menjadi 35–57% (2009–2010)")
    ax[0].text(cut + 0.3, 62, "area test (20% baris terakhir; batas ada di dalam 2009-05)", color=INK2, fontsize=9, va="top")
    ax[0].text(0.0, 62, "area train", color=INK2, fontsize=9, va="top")
    ax[1].plot(x, d.euribor3m_mean, color=ORANGE, marker="o", ms=4.5, lw=2)
    ax[1].set_ylabel("Euribor 3 bulan (rata-rata)")
    ax[1].set_title("Suku bunga turun tajam pada periode yang sama")
    ax[1].set_xticks(x[::2])
    ax[1].set_xticklabels(d.period[::2], rotation=60, ha="right", fontsize=8)
    ax[1].set_xlabel("Periode (tahun disimpulkan dari urutan bulan; berkas tidak memuat kolom tahun)")
    fig.tight_layout()
    return _save(fig, "fig1_pergeseran_waktu")


def fig_cv_folds():
    cv = _t("cv_temporal_per_fold")
    cv = cv[cv.feature_set == "A_tanpa_makro"]
    fp = _t("profil_fold")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    base = cv[cv.model == "baseline_dummy"].sort_values("fold")
    ax.plot(base.fold, base.pr_auc, color=GRAY, ls="--", lw=2, marker="x", ms=6, label="Baseline = tingkat berlangganan fold")
    for m in MODELS:
        d = cv[cv.model == m].sort_values("fold")
        ax.plot(d.fold, d.pr_auc, color=COLOR[m], marker=MARK[m], ms=7, lw=2, label=LABEL[m])
    ax.set_xticks(fp.fold)
    ax.set_xticklabels([f"Fold {f}\n{p.split(' .. ')[0]}→{p.split(' .. ')[1]}" for f, p in zip(fp.fold, fp.val_periode)], fontsize=8)
    ax.set_ylabel("PR-AUC pada data validasi")
    ax.set_title("Validasi temporal: model nyaris tak melampaui baseline pada fold 1–4")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return _save(fig, "fig2_cv_temporal_per_fold")


def fig_protocols():
    t = _t("cv_temporal_ringkasan")
    r = _t("cv_acak_ringkasan")

    def lift(df, fs):
        d = df[df.feature_set == fs].set_index("model").pr_auc_mean
        return (d / d["baseline_dummy"]).loc[MODELS]

    sc = [("CV temporal, fitur sebelum panggilan (A)", lift(t, "A_tanpa_makro"), BLUE, None),
          ("CV acak berstrata, fitur yang sama (A)", lift(r, "A_tanpa_makro"), ORANGE, None),
          ("CV temporal + duration (C, pembanding bocor)", lift(t, "C_benchmark_duration"), AQUA, "//")]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w, x = 0.26, np.arange(len(MODELS))
    for i, (nm, v, col, h) in enumerate(sc):
        b = ax.bar(x + (i - 1) * w, v.values, w - 0.02, color=col, hatch=h, edgecolor="white", label=nm)
        for xi, vi in zip(x + (i - 1) * w, v.values):
            ax.text(xi, vi + 0.08, f"{_c(vi,1)}×", ha="center", fontsize=8, color=INK)
    ax.axhline(1, color=GRAY, ls="--", lw=1.5)
    ax.text(-0.48, 1.1, "baseline = 1×", color=INK2, fontsize=8, ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[m] for m in MODELS])
    ax.set_ylabel("Lift PR-AUC terhadap baseline (rata-rata fold)")
    ax.set_title("Cara validasi menentukan kesimpulan: lift 1,0–1,3× (temporal), 2,7–3,3× (acak), 5,7–6,6× (+duration)", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_ylim(0, 7.6)
    fig.tight_layout()
    return _save(fig, "fig3_protokol_validasi")


def fig_pr_test():
    p = _t("test_predictions")
    prec, rec, _ = precision_recall_curve(p.y_true, p.score)
    base = p.y_true.mean()
    k = int(round(len(p) * C.TOP_K))
    top = p.sort_values("score", ascending=False).head(k)
    pk, rk = top.y_true.mean(), top.y_true.sum() / p.y_true.sum()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(rec, prec, color=BLUE, lw=2.2, label="Model final (regresi logistik)")
    ax.axhline(base, color=GRAY, ls="--", lw=2, label=f"Baseline = tingkat berlangganan test ({_c(base)})")
    ax.scatter([rk], [pk], s=70, color=ORANGE, zorder=5, edgecolor="white", linewidth=1.5)
    ax.annotate(f"hubungi 20% teratas:\npresisi {_c(pk)}, recall {_c(rk)}", (rk, pk), xytext=(rk + 0.12, pk + 0.2),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Presisi")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Kurva presisi–recall pada test (dievaluasi satu kali)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    return _save(fig, "fig4_pr_test")


def fig_segments():
    s = _t("test_segmen")
    overall = _t("test_final").set_index("Unnamed: 0").loc["model_final", "recall_at_20"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})

    def panel(a, dims, title):
        d = s[s.dimensi.isin(dims)].copy()
        d["label"] = d.kelompok + "  (n=" + d.n.astype(str) + ")"
        d = d.sort_values("recall_TPR")
        y = np.arange(len(d))
        for yi, (_, r) in zip(y, d.iterrows()):
            a.barh(yi, r.recall_TPR, color=BLUE if r.andal else "white", edgecolor=BLUE, hatch=None if r.andal else "//", height=0.62)
            a.text(r.recall_TPR + 0.01, yi, _c(r.recall_TPR), va="center", fontsize=8, zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))
        a.axvline(overall, color=ORANGE, lw=2, ls="--", zorder=4, label=f"recall keseluruhan = {_c(overall)}")
        a.legend(frameon=False, fontsize=8, loc="lower right")
        a.set_yticks(y)
        a.set_yticklabels(d.label, fontsize=8)
        a.set_xlim(0, 0.95)
        a.set_xlabel("Recall (TPR) pada ambang top-20% global")
        a.set_title(title)
        a.grid(axis="y", visible=False)

    panel(ax[0], ["pekerjaan"], "Menurut pekerjaan")
    s2 = s.copy()
    s2["kelompok"] = s2.dimensi.map({"usia": "usia ", "hasil_kampanye_lalu": "kampanye lalu: ", "jenis_kontak": "kontak: ", "tahun_test": "tahun "}).fillna("") + s2.kelompok
    s_backup, s = s, s2
    panel(ax[1], ["usia", "hasil_kampanye_lalu", "jenis_kontak", "tahun_test"], "Menurut usia, kampanye lalu, kontak, tahun")
    s = s_backup
    fig.suptitle("Cakupan prospek positif tidak merata antar-kelompok (arsir = segmen dengan < 30 positif atau < 30 negatif)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, "fig5_segmen")


def fig_calibration():
    c = _t("test_kalibrasi_desil")
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 0.8], [0, 0.8], color=GRAY, ls="--", lw=1.5, label="Kalibrasi sempurna")
    ax.plot(c.mean_predicted, c.observed_rate, color=BLUE, marker="o", ms=7, lw=2, label="Model final (10 desil skor)")
    ax.set_xlabel("Probabilitas prediksi rata-rata")
    ax.set_ylabel("Tingkat berlangganan teramati")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    ax.set_title("Kalibrasi pada test: kelas rendah diremehkan, kelas teratas dilebihkan")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return _save(fig, "fig6_kalibrasi")


def make_all():
    _style()
    return [f() for f in (fig_drift, fig_cv_folds, fig_protocols, fig_pr_test, fig_segments, fig_calibration)]


if __name__ == "__main__":
    for p in make_all():
        print(p)
