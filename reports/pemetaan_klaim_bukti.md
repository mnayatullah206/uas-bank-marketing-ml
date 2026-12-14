# Pemetaan Klaim → Bukti

| # | Klaim | Bukti (berkas di `outputs/`) | Sel notebook | Partisi | Keterbatasan |
|---|---|---|---|---|---|
| 1 | Tingkat berlangganan 3–6% (2008) → 35–57% (2009–2010); euribor 4,9 → 0,7 | `tables/profil_periode.csv`; `figures/fig1_pergeseran_waktu.png` | Bagian 5 | Seluruh data (deskriptif) | Tahun disimpulkan dari urutan bulan |
| 2 | Komposisi test ≠ train (`success` 0,51% → 14,63%; usia 60+ 1,05% → 10,27%) | `tables/profil_pergeseran_train_test.csv` | Bagian 6 | Train vs test (tanpa melatih) | — |
| 3 | 4.110 baris `pdays=999` & `previous>0`; 12 duplikat; `unknown` per kolom | `tables/audit_konsistensi.csv`, `audit_kolom.csv` | Bagian 5 | Seluruh data | Duplikat dipertahankan |
| 4 | Tidak ada model jelas unggul pada CV temporal; selisih ≪ SD fold | `tables/cv_temporal_ringkasan.csv`, `cv_temporal_per_fold.csv`; `fig2` | Bagian 9 | CV temporal 5 fold (train) | 5 fold; SD besar |
| 5 | CV acak lift 2,7–3,3× vs temporal 1,0–1,3× | `tables/cv_acak_ringkasan.csv`, `cv_temporal_ringkasan.csv`; `fig3` | Bagian 9.1 | Train | Penyebab dugaan |
| 6 | `duration` → lift 5,7–6,6× (kebocoran) | `tables/cv_temporal_ringkasan.csv` (set C); `fig3` | Bagian 9.1 | CV temporal | Pembanding |
| 7 | Makro tidak membantu pada validasi temporal (H1) | `cv_temporal_ringkasan.csv` set A vs B | Bagian 9.2 | CV temporal | Selisih ≪ SD |
| 8 | Non-linier tidak mengungguli linier (H2) | `cv_temporal_ringkasan.csv`, `cv_acak_ringkasan.csv` | Bagian 9.2 | CV | — |
| 9 | Tuning tidak mengubah hasil (`C=1,0`) | `tables/tuning_top5.csv`, `logs/tuning.json` | Bagian 10 | CV temporal | Grid kecil |
| 10 | Test: PR-AUC 0,4955; presisi@20% 0,5589; recall@20% 0,3626 | `tables/test_final.csv`, `test_bootstrap_ci.csv`; `fig4` | Bagian 11 | Test (sekali) | Interval = variasi sampel saja |
| 11 | Skor tidak terkalibrasi | `tables/test_kalibrasi_desil.csv`; `fig6` | Bagian 11 | Test | — |
| 12 | Kinerja bergantung pada `poutcome=success` | `tables/test_eksploratif_tanpa_success.csv` | Bagian 11 | Test (pasca-hoc) | Eksploratif |
| 13 | Cakupan berbeda antar-pekerjaan/usia/kanal/tahun | `tables/test_segmen.csv`; `fig5` | Bagian 12 | Test | Segmen kecil, tanpa uji signifikansi |
| 14 | Kasus galat terparah (FN: telepon+`failure`; FP: `success`, Oktober) | `tables/test_fn_terparah.csv`, `test_fp_terparah.csv` | Bagian 12 | Test | 8 kasus per tipe |
| 15 | Hasil dapat direproduksi | Dua kali `run_all` + satu kali notebook: tabel identik (kecuali waktu fit) | — | — | Mesin/pustaka lain bisa berbeda tipis |
