"""Definisi fitur dan set fitur.

Titik keputusan: SEBELUM panggilan telepon dilakukan. Karena itu `duration` (durasi panggilan,
baru diketahui setelah panggilan) tidak boleh dipakai pada model realistis, dan `campaign`
(yang ikut menghitung kontak terakhir) diubah menjadi `campaign_prior` = campaign - 1.
Turunan di bawah ini bersifat deterministik (tidak belajar dari data), dan dijalankan
DI DALAM pipeline melalui FunctionTransformer.
"""
import numpy as np
import pandas as pd

CLIENT_NUM = ["age"]
CLIENT_CAT = ["job", "marital", "education", "default", "housing", "loan"]
CONTACT_CAT = ["contact", "month", "day_of_week"]
HIST_NUM = ["previous", "campaign_prior", "pdays_clean", "pdays_prev"]
HIST_CAT = ["poutcome"]
MACRO_NUM = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
DURATION_NUM = ["duration"]

# Set fitur: (numerik, kategorikal)
FEATURE_SETS = {
    "A_tanpa_makro": (CLIENT_NUM + HIST_NUM, CLIENT_CAT + CONTACT_CAT + HIST_CAT),
    "B_dengan_makro": (CLIENT_NUM + HIST_NUM + MACRO_NUM, CLIENT_CAT + CONTACT_CAT + HIST_CAT),
    # Hanya pembanding (benchmark) untuk mengukur kebocoran; TIDAK boleh dipilih sebagai model final.
    "C_benchmark_duration": (CLIENT_NUM + HIST_NUM + MACRO_NUM + DURATION_NUM,
                             CLIENT_CAT + CONTACT_CAT + HIST_CAT),
}
DEPLOYABLE_SETS = ["A_tanpa_makro", "B_dengan_makro"]


def derive_features(X: pd.DataFrame) -> pd.DataFrame:
    """Turunan deterministik; tidak memakai statistik data apa pun (aman dari leakage)."""
    X = X.copy()
    X["campaign_prior"] = X["campaign"] - 1                     # kontak sebelumnya dalam kampanye ini
    X["pdays_prev"] = (X["pdays"] != 999).astype(int)           # ada nilai pdays tercatat? (BUKAN sama dengan "pernah dikontak": lihat audit_konsistensi)
    X["pdays_clean"] = X["pdays"].where(X["pdays"] != 999, np.nan)  # 999 = tidak pernah -> NaN
    return X
