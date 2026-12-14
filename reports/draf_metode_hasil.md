# Draf Bagian Metode dan Hasil (untuk artikel UAS)

> Draf awal. Mahasiswa wajib membaca, memahami, menyesuaikan gaya, dan memeriksa setiap angka terhadap `outputs/tables/` sebelum dipakai. Rujukan "Tabel/Gambar" mengacu ke berkas di `outputs/`. Sitasi diberi tanda `[...]`; tinjauan pustaka dan daftar pustaka lengkap belum ditulis dan harus disusun dari sumber yang benar-benar dibaca.

## 3. Metode Penelitian

### 3.1 Data
Penelitian memakai dataset *Bank Marketing* dengan konteks sosial-ekonomi (`bank-additional-full.csv`) dari UCI Machine Learning Repository, berlisensi CC BY 4.0 [Moro dkk., 2014]. Data berisi 41.188 catatan kontak telemarketing deposito berjangka sebuah bank ritel Portugal pada Mei 2008–November 2010, dengan 20 fitur dan target biner berlangganan (`y`). Satu baris mewakili satu catatan kontak; berkas tidak memuat identitas nasabah. Tingkat berlangganan keseluruhan 11,27%.

### 3.2 Keputusan, unit analisis, dan fitur
Keputusan yang dibantu adalah memilih 20% prospek dengan skor tertinggi untuk dihubungi. Karena keputusan dibuat sebelum panggilan, hanya fitur yang tersedia pada saat itu yang dipakai: profil nasabah (usia, pekerjaan, status pernikahan, pendidikan, kredit), riwayat kontak (`previous`, `pdays`, `poutcome`, jumlah kontak sebelumnya dalam kampanye = `campaign − 1`), serta kanal, bulan, dan hari kontak. Fitur durasi panggilan (`duration`) tidak dipakai pada model realistis karena baru diketahui setelah panggilan [Moro dkk., 2014]; fitur ini hanya dipakai pada satu set pembanding untuk mengukur besar kebocoran. Tiga set fitur dibandingkan: A (tanpa indikator makro), B (A + lima indikator makro-ekonomi), dan C (B + `duration`, pembanding).

### 3.3 Audit dan praproses
Tidak ada nilai kosong, tetapi nilai hilang dikodekan `unknown` (`default` 20,87%, `education` 4,20%, `housing` dan `loan` 2,40%, `job` 0,80%); nilai ini diperlakukan sebagai kategori. Ditemukan 12 baris duplikat penuh (dipertahankan), 4.110 baris dengan `pdays = 999` tetapi `previous > 0`, sehingga kode 999 diubah menjadi nilai kosong dan diimputasi median di dalam pipeline, disertai penanda ada tidaknya nilai `pdays`. Seluruh turunan fitur, imputasi median, standardisasi, dan one-hot dilakukan di dalam satu pipeline sehingga statistik dipelajari hanya dari data latih tiap fold.

### 3.4 Pembagian data dan validasi
Berkas terurut waktu dan memprediksi kampanye mendatang adalah penggunaan nyata, sehingga pembagian bersifat temporal: 80% baris pertama sebagai data latih (32.950 baris; 2008-05 s.d. 2009-05) dan 20% terakhir sebagai test (8.238 baris; 2009-05 s.d. 2010-11), dikunci sampai model final ditetapkan. Tahun tidak tersedia pada berkas; tahun disimpulkan dari urutan bulan dan hanya dipakai untuk pelaporan. Validasi di data latih memakai `TimeSeriesSplit` lima fold (*expanding window*). Sebagai kontras, validasi silang acak berstrata lima fold dijalankan pada data latih yang sama (tidak menyentuh test).

### 3.5 Model, metrik, dan prosedur
Satu baseline (`DummyClassifier` dengan strategi prior) dan empat model kandidat dibandingkan dengan data, split, pipeline, fold, dan metrik yang sama: regresi logistik, pohon keputusan (kedalaman 6), random forest (300 pohon), dan histogram gradient boosting. Hiperparameter awal ditetapkan sebelum eksperimen. Metrik utama adalah *area under the precision–recall curve* (PR-AUC), karena kelas positif jarang [Saito & Rehmsmeier, 2015]; metrik pendamping adalah ROC-AUC, recall dan presisi pada 20% skor tertinggi, dan skor Brier. Karena tingkat positif berbeda antar-fold, hasil dibaca juga sebagai *lift* (PR-AUC model dibagi PR-AUC baseline pada protokol yang sama). Model dipilih berdasarkan PR-AUC rata-rata validasi temporal di antara set A dan B (baseline dan set C dikecualikan); aturan ini dibekukan di kode sebelum hasil dilihat. *Grid search* hiperparameter hanya dilakukan pada model terpilih dengan validasi yang sama. Model final dievaluasi satu kali pada test dengan interval kepercayaan bootstrap 1.000 resampel baris. Seed acak 42; versi Python 3.13.18 dan pustaka dicatat di `outputs/logs/environment.json`.

### 3.6 Analisis kesalahan dan kelompok
Pada test, kinerja dihitung per kelompok (usia, pekerjaan, hasil kampanye lalu, jenis kontak, pendidikan, tahun) memakai ambang global yang sama (20% skor tertinggi seluruh test), disertai delapan negatif-palsu dan delapan positif-palsu terparah. Kelompok dengan kurang dari 30 positif atau negatif ditandai tidak andal. Analisis ini deskriptif.

## 4. Hasil dan Pembahasan

### 4.1 Distribusi data bergeser kuat menurut waktu
Tingkat berlangganan sekitar 3–6% pada 2008 dan 35–57% sejak 2009-06, sedangkan euribor 3 bulan turun dari sekitar 4,9 menjadi 0,7 (Gambar 1; `profil_periode.csv`). Komposisi test berbeda dari train: klien dengan hasil kampanye lalu `success` 14,63% vs 0,51%, usia 60+ 10,27% vs 1,05%, kanal seluler 87,95% vs 57,36% (`profil_pergeseran_train_test.csv`). Akibatnya, nilai PR-AUC mentah tidak sebanding antar-fold maupun antara CV dan test.

### 4.2 Perbandingan baseline dan model pada validasi temporal
**Tabel 1.** Validasi temporal 5 fold, set fitur A (rata-rata ± simpangan baku; `cv_temporal_ringkasan.csv`)

| Model | PR-AUC | ROC-AUC | Recall@20% | Waktu fit (detik) |
|---|---|---|---|---|
| Baseline (prior) | 0,0706 ± 0,0398 | 0,5000 ± 0,0000 | 0,2093 ± 0,0243 | 0,04 |
| Regresi logistik | 0,0939 ± 0,0840 | 0,5426 ± 0,0772 | 0,2393 ± 0,0703 | 0,07 |
| Pohon keputusan | 0,0710 ± 0,0506 | 0,4817 ± 0,0604 | 0,1749 ± 0,0557 | 0,06 |
| Random forest | 0,0855 ± 0,0714 | 0,5123 ± 0,0663 | 0,2266 ± 0,0576 | 1,25 |
| Gradient boosting | 0,0755 ± 0,0528 | 0,5017 ± 0,0500 | 0,2187 ± 0,0448 | 0,84 |

Skor per fold ada di `cv_temporal_per_fold.csv` dan Gambar 2. Selisih antar-model (≤ 0,023 PR-AUC) jauh di bawah simpangan baku antar-fold (0,04–0,08), sehingga urutan model tidak dapat dibedakan secara meyakinkan. Pada fold 1–4 (seluruhnya data 2008) ROC-AUC berkisar 0,41–0,57, termasuk di bawah 0,5; hanya fold 5 menunjukkan sinyal (PR-AUC regresi logistik 0,243 vs baseline 0,140). Regresi logistik dan random forest melampaui baseline pada 4 dari 5 fold, gradient boosting 2, dan pohon keputusan 1. Regresi logistik terpilih menurut aturan seleksi; bukti keunggulannya lemah.

### 4.3 Dugaan yang tidak terdukung
Dugaan bahwa indikator makro-ekonomi meningkatkan prediksi (sebagaimana dilaporkan dokumentasi dataset [Moro dkk., 2014]) tidak terdukung pada validasi temporal: selisih PR-AUC set B terhadap A adalah −0,0090 (regresi logistik), +0,0009 (pohon), +0,0034 (random forest), dan +0,0003 (gradient boosting), semuanya jauh di bawah simpangan baku fold, sementara Brier regresi logistik memburuk dari 0,0658 menjadi 0,1333. Dugaan bahwa model non-linier mengungguli regresi logistik juga tidak terdukung: pohon keputusan nyaris setara baseline, dan pada CV acak selisih random forest, regresi logistik, dan gradient boosting hanya 0,003 (0,2075; 0,2041; 0,2022; simpangan baku ±0,016). *Grid search* pada regresi logistik memilih `C = 1,0`, sama dengan nilai bawaan, sehingga tuning tidak memberi perbaikan. (Dugaan H1–H5 dirumuskan eksplisit setelah eksperimen pertama berjalan; protokol dan aturan seleksi dibekukan sebelum hasil dilihat.)

### 4.4 Cara validasi dan fitur `duration` menggelembungkan kinerja
**Tabel 2.** Lift PR-AUC terhadap baseline (rata-rata fold; `cv_temporal_ringkasan.csv`, `cv_acak_ringkasan.csv`; Gambar 3)

| Model | CV temporal, A | CV acak, A | CV temporal + `duration`, C |
|---|---|---|---|
| Regresi logistik | 1,33× | 3,20× | 5,65× |
| Pohon keputusan | 1,01× | 2,66× | 6,06× |
| Random forest | 1,21× | 3,26× | 6,64× |
| Gradient boosting | 1,07× | 3,17× | 6,27× |

Dengan fitur dan model yang sama, CV acak memberi lift 2,7–3,3× sedangkan validasi temporal 1,0–1,3×; PR-AUC CV acak regresi logistik 0,2041 (baseline 0,0637) vs 0,0939 (baseline 0,0706). Penambahan `duration` menaikkan PR-AUC temporal menjadi 0,40–0,47 dan ROC-AUC menjadi 0,85–0,90. Angka ini tidak boleh dilaporkan sebagai kinerja model karena `duration` tidak tersedia saat keputusan dibuat. Penyebab selisih CV acak dan temporal diduga karena pengacakan membiarkan model memanfaatkan periode yang sama dengan data validasi; dugaan ini tidak diuji terpisah.

### 4.5 Evaluasi final pada test
**Tabel 3.** Test, dievaluasi satu kali (`test_final.csv`, `test_bootstrap_ci.csv`; Gambar 4)

| Metrik | Regresi logistik (A, C = 1,0) | Baseline | Interval bootstrap 95% |
|---|---|---|---|
| PR-AUC | 0,4955 | 0,3083 | 0,4761–0,5168 |
| ROC-AUC | 0,7002 | 0,5000 | 0,6874–0,7124 |
| Presisi@20% | 0,5589 | 0,3076 | 0,5346–0,5825 |
| Recall@20% | 0,3626 | 0,1996 | 0,3481–0,3779 |
| Brier | 0,2236 | 0,2731 | — |

Prospek yang dipilih sekitar 1,8× lebih sering berlangganan daripada pemilihan acak (0,5589/0,3083). Dalam lift PR-AUC, test (1,61×) sedikit lebih tinggi daripada CV temporal (1,33×); nilai mentah tidak dapat dibandingkan karena tingkat positif test 30,8%. Skor tidak terkalibrasi: rata-rata prediksi 0,1742 vs tingkat positif 0,3083; desil terendah diprediksi 0,029 tetapi teramati 0,147, desil teratas diprediksi 0,745 tetapi teramati 0,518 (Gambar 6; `test_kalibrasi_desil.csv`). Analisis eksploratif pasca-hoc menunjukkan sebagian keunggulan berasal dari klien dengan `poutcome = success`: tanpa mereka ROC-AUC 0,6301, PR-AUC 0,3417 (tingkat positif 0,2430; lift 1,41×), presisi@20% 0,4030 (`test_eksploratif_tanpa_success.csv`). Selang bootstrap hanya mencerminkan variasi sampel baris, bukan ketidakpastian akibat pergeseran waktu.

### 4.6 Analisis kesalahan (ringkas; versi lengkap di notebook Bagian 12)
- **Segmen `poutcome = success` (n = 1.205):** 74,6% terpilih, presisi 0,6986, sehingga sekitar 30% yang dipilih tidak berlangganan; seluruh delapan positif-palsu terparah ada di segmen ini (skor 0,95–0,97). ROC-AUC di dalam segmen hanya 0,5570. Segmen ini hanya 0,51% data latih.
- **Pekerjaan:** recall mahasiswa 0,5349 dan pensiunan 0,5202 vs pekerja kerah biru 0,2315, jasa 0,2483, wirausaha 0,1778 (keseluruhan 0,3626).
- **Usia:** laju seleksi usia 60+ 0,3936 vs 0,1582 untuk 30–44 (2,5×).
- **Kanal dan riwayat:** kontak telepon presisi 0,3546 dan recall 0,2404 vs seluler 0,5780 dan 0,3735; dari delapan negatif-palsu terparah, tujuh kontak telepon dan tujuh berhasil kampanye lalu `failure`.
- **Waktu:** recall ambang global 0,2597 pada 2009 vs 0,5033 pada 2010.

Analisis kelompok bersifat deskriptif; kelompok kecil memiliki ketidakpastian lebar dan tidak diuji signifikansinya.

## Pemeriksaan yang masih harus dilakukan mahasiswa
1. Seluruh sitasi di tanda `[...]` dan daftar pustaka diverifikasi dari sumber asli.
2. Rumusan dugaan H1–H5 disesuaikan dengan pemikiran sendiri.
3. Tinjauan pustaka (Bagian 2) belum ada; harus ditulis dari sumber yang dibaca.
4. Format mengikuti template jurnal sasaran.
