"""Konfigurasi tunggal proyek. Semua keputusan yang memengaruhi hasil dibekukan di sini."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "bank-additional-full.csv"
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
LOGS = OUT / "logs"

SEED = 42
TARGET = "y"

# Protokol evaluasi (dibekukan sebelum melihat hasil model apa pun)
TEST_FRACTION = 0.20   # 20% baris TERAKHIR (urutan waktu) = test, dikunci sampai model final ditetapkan
N_SPLITS = 5           # TimeSeriesSplit (expanding window) pada data train
TOP_K = 0.20           # anggaran kontak: hubungi 20% prospek dengan skor tertinggi
N_BOOT = 1000          # bootstrap untuk interval ketidakpastian hasil test
MIN_POS_SEGMEN = 30    # segmen dengan positif < ini ditandai "tidak andal"

PRIMARY_METRIC = "pr_auc"
