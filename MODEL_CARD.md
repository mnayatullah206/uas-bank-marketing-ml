# Model Card — Pemeringkat Prospek Telemarketing Deposito Berjangka

Versi: 1.0 (11 Desember 2026) · Pemilik: `ISI: nama mahasiswa` · Kode: `src/` · Bukti: `outputs/tables/`

## 1. Tujuan dan ruang lingkup
- **Tujuan:** memeringkat catatan kontak kampanye telemarketing deposito berjangka agar tim pemasaran memprioritaskan 20% prospek dengan skor tertinggi.
- **Keluaran:** skor 0–1 untuk *peringkat*. Skor **bukan probabilitas terkalibrasi** (lihat bagian 8).
- **Di luar ruang lingkup:** keputusan otomatis tanpa peninjauan manusia, penilaian kredit, penetapan harga/bunga, penolakan layanan, atau produk selain deposito berjangka.
- **Jenis model:** regresi logistik (`C = 1,0`) di dalam pipeline scikit-learn; set fitur A (tanpa indikator makro, tanpa `duration`).

## 2. Data
| Butir | Keterangan |
|---|---|
| Sumber | UCI Machine Learning Repository, Bank Marketing (dengan konteks sosial-ekonomi), `bank-additional-full.csv`; https://archive.ics.uci.edu/dataset/222/bank+marketing; DOI 10.24432/C5K306 |
| Lisensi | CC BY 4.0 (atribusi: Moro, Rita, Cortez) |
| Karakteristik | 41.188 baris, 20 fitur + target; Mei 2008 – November 2010; satu bank ritel Portugal; telemarketing |
| Target | `y` = berlangganan deposito (11,27% positif keseluruhan; 6,37% di train, 30,83% di test) |
| Nilai hilang | Dikodekan `unknown`: `default` 20,87%, `education` 4,20%, `housing`/`loan` 2,40%, `job` 0,80% |
| Keterbatasan | Satu bank/negara/periode (berimpit dengan krisis keuangan global); tanpa ID nasabah (nasabah yang sama dapat muncul berkali-kali); tanpa kolom tahun; 12 baris duplikat; `pdays = 999` ambigu (4.110 baris punya `previous > 0`); pembuat menyatakan sebagian atribut dihapus demi privasi |
| Pergeseran | Komposisi test sangat berbeda dari train: `poutcome = success` 14,63% vs 0,51%, usia 60+ 10,27% vs 1,05%, euribor rata-rata 1,03 vs 4,27 |

## 3. Pengguna dan konteks penggunaan
- **Pengguna yang dituju:** analis dan manajer kampanye pemasaran bank, dengan peninjauan manusia.
- **Konteks:** memilih urutan kontak ketika kapasitas panggilan terbatas, pada kampanye yang mirip dengan data latih (kanal telepon, produk deposito, bank ritel Eropa).
- **Fitur yang boleh dipakai:** hanya yang diketahui **sebelum** panggilan.

## 4. Model, preprocessing, validasi, metrik
- **Pipeline:** turunan deterministik (`campaign_prior = campaign − 1`, `pdays_clean`, `pdays_prev`) → imputasi median + standardisasi (numerik) / one-hot (kategorikal) → regresi logistik.
- **Pembanding:** baseline prior; pohon keputusan; random forest; histogram gradient boosting. Semua memakai split, pipeline, fold, dan metrik yang sama.
- **Validasi:** split temporal (80% awal train, 20% akhir test, dikunci); `TimeSeriesSplit` 5 fold; seleksi berdasarkan PR-AUC CV temporal; tuning hanya model terpilih; test dievaluasi satu kali; seed 42.
- **Metrik:** PR-AUC (utama), ROC-AUC, recall dan presisi@20%, Brier; bootstrap 1.000 kali untuk interval test.

**Kinerja (test, 8.238 baris, 2009-05 s.d. 2010-11)**

| Metrik | Model final | Baseline | Interval bootstrap 95% |
|---|---|---|---|
| PR-AUC | 0,4955 | 0,3083 | 0,4761–0,5168 |
| ROC-AUC | 0,7002 | 0,5000 | 0,6874–0,7124 |
| Presisi@20% | 0,5589 | 0,3076 | 0,5346–0,5825 |
| Recall@20% | 0,3626 | 0,1996 | 0,3481–0,3779 |
| Brier | 0,2236 | 0,2731 | — |

**Keyakinan:** pada CV temporal (data latih) selisih antar-model (≤ 0,023 PR-AUC) jauh di bawah simpangan baku fold (0,04–0,08), dan ROC-AUC fold 1–4 berkisar 0,41–0,57. Model terpilih karena aturan seleksi yang dibekukan; bukti keunggulannya atas model lain **lemah**. Interval bootstrap hanya mencerminkan variasi sampel, bukan pergeseran waktu.

## 5. Kelompok atau kondisi yang berisiko dirugikan
(Test, ambang top-20% global; Tabel `test_segmen.csv`.)
- **Lansia (60+):** dipilih 39,36% vs 15,82% untuk usia 30–44 (2,5×) → risiko penawaran produk keuangan berlebihan pada kelompok rentan.
- **Pensiunan dan mahasiswa:** cakupan tinggi (recall 0,52 dan 0,53) sehingga paling sering dihubungi.
- **Pekerja kerah biru, jasa, wirausaha:** cakupan rendah (recall 0,23; 0,25; 0,18) sehingga dapat terlewat dari penawaran.
- **Kontak telepon (vs seluler)** dan klien dengan hasil kampanye lalu `failure`: recall 0,24 dan 0,20 vs keseluruhan 0,36.
- **Di bawah 18 tahun:** terdapat 5 baris berusia 17 tahun.
- Kelompok kecil (misalnya `unknown` job, n = 64; `illiterate`, n = 4) tidak dapat dinilai andal.
- Analisis bersifat deskriptif; tidak ada uji signifikansi dan tidak ada klaim bahwa model "adil" atau "tidak adil".

## 6. Batas penggunaan — model tidak boleh digunakan bila
1. Fitur `duration` (atau informasi lain yang baru ada setelah panggilan) dimasukkan.
2. Skor dibaca sebagai probabilitas (rata-rata prediksi 0,1742 vs tingkat positif 0,3083; desil teratas 0,745 diprediksi vs 0,518 teramati).
3. Dipakai pada negara, periode, produk, atau kanal lain tanpa validasi ulang.
4. Menyasar anak di bawah 18 tahun, atau menekan/menyesatkan nasabah rentan.
5. Dipakai sebagai satu-satunya dasar menolak atau menurunkan layanan bagi suatu kelompok.
6. Distribusi data baru bergeser jauh (misalnya euribor, komposisi `poutcome`) dan lift tidak dipantau.

## 7. Bias, risiko etika, privasi, penyalahgunaan
- **Bias data:** data historis satu bank; kelompok yang jarang dihubungi di masa lalu kurang terwakili; komposisi test sangat berbeda dari train.
- **Proxy:** pekerjaan, pendidikan, usia, dan status pernikahan dapat menjadi proxy atribut sensitif; atribut ini ada dalam fitur dan **tidak** dikoreksi.
- **Ketergantungan pada satu segmen:** tanpa klien `poutcome = success` ROC-AUC test turun dari 0,7002 ke 0,6301 dan presisi@20% dari 0,5589 ke 0,4030 (eksploratif, pasca-hoc).
- **Privasi:** data tidak memuat identitas langsung, tetapi kombinasi atribut dapat mengidentifikasi sebagian orang bila digabung dengan data lain; jangan menautkan ke data nasabah nyata tanpa dasar hukum dan persetujuan.
- **Penyalahgunaan:** menargetkan lansia atau orang berutang dengan tekanan penjualan; memakai skor untuk diskriminasi; melaporkan kinerja yang diperoleh dengan `duration` sebagai kinerja model.

## 8. Keterbatasan teknis yang diketahui
- Skor tidak terkalibrasi: probabilitas diremehkan pada sembilan desil pertama (prediksi 0,03–0,36 vs teramati 0,15–0,60) dan dilebihkan pada desil teratas (0,745 vs 0,518).
- Daya peringkat pada data 2008 sangat rendah; kemampuan model ditunjukkan terutama pada periode setelah pergeseran distribusi.
- Satu pembagian test; lima fold temporal dengan tingkat positif berbeda.
- Tahun disimpulkan dari urutan bulan, bukan kolom asli.

## 9. Pemantauan dan pembaruan
| Yang dipantau | Frekuensi | Pemicu tindakan (usulan; ditetapkan pemilik) |
|---|---|---|
| Lift presisi@20% terhadap acak | Bulanan | Turun mendekati 1× → hentikan pemakaian, selidiki |
| Kalibrasi (rata-rata prediksi vs teramati; Brier) | Bulanan | Selisih > 0,05 → kalibrasi ulang (isotonik/Platt) pada data terbaru |
| Selisih TPR dan laju seleksi antar-kelompok (usia, pekerjaan) | Bulanan | Rasio laju seleksi usia 60+ > ambang yang disetujui → terapkan kuota |
| Pergeseran kovariat (`poutcome`, `pdays`, usia, euribor) | Bulanan | Pergeseran besar → latih ulang pada jendela waktu terbaru |
| Keluhan nasabah, opt-out | Berkelanjutan | Tinjau etika dan kebijakan kontak |

**Pembaruan:** latih ulang tiap kuartal atau saat pemicu tercapai, dengan protokol validasi temporal yang sama dan test baru yang dikunci; simpan versi kode, data (hash), dan pustaka.

## 10. Reproduksi
Lihat `README.md`. Seluruh angka pada kartu ini bersumber dari `outputs/tables/`.
