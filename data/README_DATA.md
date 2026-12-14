# Petunjuk Data

## Dataset
**Bank Marketing (with social/economic context)** — berkas yang dipakai: `bank-additional-full.csv`

| Butir | Keterangan |
|---|---|
| Sumber resmi | UCI Machine Learning Repository, dataset 222: https://archive.ics.uci.edu/dataset/222/bank+marketing |
| DOI | https://doi.org/10.24432/C5K306 |
| Pembuat | S. Moro, P. Rita, P. Cortez |
| Lisensi | Creative Commons Attribution 4.0 International (CC BY 4.0) — boleh dibagikan dan diadaptasi dengan atribusi |
| Isi | 41.188 baris, 20 fitur + target `y`, terurut waktu (Mei 2008 – November 2010), tanpa kolom tahun |
| Data pribadi | Tidak ada identitas langsung (tanpa nama/ID/kontak). Pembuat menyatakan sebagian atribut asli tidak disertakan karena privasi |

## Cara memperoleh data (jika berkas di `data/raw/` hilang)
1. Buka halaman UCI di atas, klik **Download**.
2. Dari berkas zip, ambil `bank-additional.zip`, ekstrak, lalu salin **`bank-additional/bank-additional-full.csv`** ke `data/raw/bank-additional-full.csv` (pemisah kolom `;`).
3. Verifikasi integritas:
   ```bash
   sha256sum data/raw/bank-additional-full.csv
   # harus: 74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8
   ```

## Berkas lain dari UCI yang TIDAK dipakai (dan alasannya)
- `bank-additional.csv` — subset acak 10% dari `bank-additional-full.csv`; memakainya bersama berkas penuh akan menduplikasi baris.
- `bank-full.csv` / `bank.csv` — versi lama dengan 16 fitur, tanpa indikator makro dan `day_of_week`.

## Sitasi wajib
Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Dokumentasi atribut asli dari pembuat: `data/raw/bank-additional-names.txt`.

## Peringatan
`duration` (durasi panggilan) tidak diketahui sebelum panggilan dan **tidak boleh** dipakai pada model realistis (lihat dokumentasi pembuat). Proyek ini hanya memakainya sebagai pembanding untuk mengukur besar kebocoran.
