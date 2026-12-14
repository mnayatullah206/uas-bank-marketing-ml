"""Jalankan seluruh eksperimen dari awal:  python -m src.run_all

Urutan (terdokumentasi, tanpa state tersembunyi):
 1 lingkungan -> 2 muat & split temporal -> 3 audit -> 4 CV temporal semua model
 -> 5 CV acak (kontras) -> 6 pilih model -> 7 tuning -> 8 test SATU kali -> 9 analisis segmen.
"""
import json
import random

import numpy as np

from . import config as C
from . import workflow as W


def main():
    random.seed(C.SEED)
    np.random.seed(C.SEED)
    for p in (C.TABLES, C.FIGS, C.LOGS):
        p.mkdir(parents=True, exist_ok=True)

    print("[1] lingkungan:", W.environment_log())
    X, y, meta = W.load_data()
    Xtr, Xte, ytr, yte, mtr, mte = W.temporal_split(X, y, meta)
    print(f"[2] train={len(Xtr)} test={len(Xte)} base_rate train={ytr.mean():.4f} test={yte.mean():.4f}")

    W.save_table(W.audit_columns(X), "audit_kolom")
    W.save_table(W.consistency_checks(X, y), "audit_konsistensi")
    W.save_table(W.shift_profile(Xtr, Xte, ytr, yte), "profil_pergeseran_train_test")
    W.save_table(W.period_profile(X, y, meta), "profil_periode")
    W.save_table(W.fold_profile(Xtr, ytr, mtr), "profil_fold")

    print("[4] CV temporal ..."); long_t, summ_t = W.temporal_cv(Xtr, ytr); print(summ_t)
    print("[5] CV acak (kontras) ..."); _, summ_r = W.random_cv_contrast(Xtr, ytr); print(summ_r)

    name, fs = W.select_final(summ_t)
    print(f"[6] terpilih: {name} / {fs}")
    print("[7] tuning ..."); search, top5, tmeta = W.tune(name, fs, Xtr, ytr); print(top5, tmeta)

    print("[8] TEST (satu kali) ...")
    final, s, tab = W.final_test(search, Xtr, ytr, Xte, yte); print(tab)
    print(W.bootstrap_ci(yte, s)); print(W.calibration_table(yte, s))

    print("[9] segmen ...")
    seg = W.add_segments(Xte, mte)
    print(W.segment_report(seg, yte, s).to_string())
    fn, fp = W.worst_errors(Xte, yte, s)
    print(fn); print(fp)
    print(W.exploratory_without_success(Xte, yte, s))
    (C.LOGS / "model_terpilih.json").write_text(json.dumps({"model": name, "feature_set": fs}, indent=2))


if __name__ == "__main__":
    main()
