# UAS Pembelajaran Mesin — Memprioritaskan Nasabah Telemarketing Bank

Proyek *end-to-end* yang dapat dijalankan ulang: validasi temporal, ukuran kebocoran fitur `duration`, dan analisis kinerja antar-kelompok pada data Bank Marketing (UCI, CC BY 4.0).

> **Status:** artefak reproducibility untuk artikel UAS dan tugas P14 (Mochamad Nurul Ayatullah, 241730079, INF 5C). Artikel masih berstatus **draf**: URL repositori, jurnal, status/bukti submission, dan pernyataan kontribusi pribadi harus dilengkapi mahasiswa (notebook UAS Bagian 1, 15, 17; artikel bertanda kuning).

## Pertanyaan riset
- **RQ1.** Seberapa baik fitur pra-panggilan memeringkat nasabah bila divalidasi ke depan dalam waktu?
- **RQ2.** Seberapa besar CV acak dan fitur `duration` menggelembungkan kinerja?
- **RQ3.** Apakah cakupan prospek positif berbeda antar-kelompok (pekerjaan, usia, riwayat kampanye)?

Keputusan yang dibantu: memilih 20% prospek dengan skor tertinggi untuk dihubungi. Unit analisis: satu catatan kontak. Target: `y` (berlangganan deposito).

## Struktur folder
```
UAS_Bank_Marketing/
├── README.md                  ← berkas ini
├── MODEL_CARD.md              ← model card lengkap
├── requirements.txt           ← versi pustaka yang dipakai
├── data/
│   ├── README_DATA.md         ← sumber, lisensi, cara memperoleh, checksum
│   └── raw/                   ← data mentah (tidak pernah diubah) + SHA256SUMS.txt
├── src/                       ← kode (seluruh preprocessing & model ada di pipeline)
│   ├── config.py              ← seed & protokol evaluasi (dibekukan)
│   ├── features.py            ← definisi fitur + turunan deterministik
│   ├── models.py              ← pipeline, model, grid tuning
│   ├── metrics.py             ← PR-AUC, recall/presisi@20%, Brier
│   ├── workflow.py            ← tahapan: audit, split, CV, tuning, test, segmen
│   ├── figures.py             ← Gambar 1–6
│   └── run_all.py             ← jalankan semua dari awal
├── notebooks/
│   ├── 241730079_MOCHAMAD_NURUL_AYATULLAH_UAS_Pembelajaran_Mesin.ipynb   ← notebook UAS final (sudah dijalankan)
│   └── 241730079_MOCHAMAD_NURUL_AYATULLAH_P14_TugasML.ipynb              ← notebook tugas P14 (sudah dijalankan)
├── outputs/
│   ├── tables/                ← seluruh tabel hasil (CSV)
│   ├── figures/               ← Gambar 1–6 (PNG)
│   └── logs/                  ← environment.json, model_terpilih.json, tuning.json, run_all.log
└── reports/
    ├── 241730079_MOCHAMAD_NURUL_AYATULLAH_Artikel_UAS.docx / .pdf   ← artikel lengkap
    ├── draf_metode_hasil.md           ← draf Bagian Metode dan Hasil artikel
    ├── pemetaan_klaim_bukti.md        ← tabel klaim → bukti
    └── pernyataan_kontribusi_dan_AI.md
```

## Menjalankan ulang (dari awal, tanpa state tersembunyi)
Persyaratan: Python 3.13 (versi yang dipakai: 3.13.18).

```bash
# 1. lingkungan
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. data: sudah ada di data/raw/. Jika hilang, ikuti data/README_DATA.md
sha256sum -c data/raw/SHA256SUMS.txt          # jalankan dari akar proyek; harus "OK"

# 3a. seluruh eksperimen (tabel + log), ±1 menit pada 2 CPU
python -m src.run_all
python -m src.figures                # Gambar 1–6

# 3b. ATAU lewat notebook (Restart & Run All), menghasilkan tabel/gambar yang sama
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 241730079_MOCHAMAD_NURUL_AYATULLAH_UAS_Pembelajaran_Mesin.ipynb
```

Urutan eksekusi terdokumentasi di `src/run_all.py`: lingkungan → muat & split temporal → audit → CV temporal (semua model) → CV acak (kontras) → pilih model → tuning → **test satu kali** → analisis segmen. Seed = 42 di `src/config.py`.

### Hasil kunci yang harus muncul
| Butir | Nilai |
|---|---|
| Split | train 32.950 baris, test 8.238 baris (tingkat positif 6,37% vs 30,83%) |
| Model terpilih | regresi logistik, set fitur A (tanpa makro), `C = 1,0` |
| CV temporal (A): PR-AUC | baseline 0,0706; regresi logistik 0,0939 ± 0,0840 |
| CV acak (A): PR-AUC | baseline 0,0637; regresi logistik 0,2041 ± 0,0170 |
| Test: PR-AUC / presisi@20% / recall@20% | 0,4955 / 0,5589 / 0,3626 (baseline 0,3083 / 0,3076 / 0,1996) |

Dengan versi pustaka pada `requirements.txt`, seluruh tabel akan identik pada dua kali eksekusi (sudah diperiksa 3 kali: `run_all` dua kali dan satu kali lewat notebook), kecuali kolom waktu komputasi (`fit_time`, `mean_fit_time`) yang bergantung pada mesin.

## Catatan integritas dan etika
- Test set (20% baris terakhir) hanya dievaluasi sekali untuk model final; tidak dipakai untuk seleksi atau tuning.
- `duration` tidak dipakai pada model realistis; hanya set fitur C (pembanding).
- Tidak ada data pribadi, token, atau kredensial dalam proyek ini.
- Penggunaan AI generatif dicatat di `reports/pernyataan_kontribusi_dan_AI.md`.

## Pengumpulan
- **UAS:** `241730079_MOCHAMAD_NURUL_AYATULLAH_UAS_Pembelajaran_Mesin.zip` + notebook `...UAS_Pembelajaran_Mesin.ipynb`; artikel DOCX dan PDF serta bukti status artikel diunggah terpisah.
- **P14:** `241730079_MOCHAMAD_NURUL_AYATULLAH_Proyek_P14.zip` dengan notebook `...P14_TugasML.ipynb`.

## Sitasi
Lihat `data/README_DATA.md`. Pustaka: Pedregosa dkk. (2011), *scikit-learn: Machine Learning in Python*, JMLR 12, 2825–2830.
