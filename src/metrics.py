"""Metrik. Keputusan yang dibantu: memilih prospek untuk dihubungi dengan anggaran terbatas (top-K)."""
import numpy as np
from sklearn.metrics import make_scorer

from .config import SEED, TOP_K


def _topk_idx(score, k_frac=TOP_K, seed=SEED):
    """Indeks k skor tertinggi. Seri dipecahkan acak (seed tetap) agar baseline konstan = acak."""
    score = np.asarray(score, dtype=float)
    n = len(score)
    k = max(1, int(round(n * k_frac)))
    tie = np.random.default_rng(seed).random(n)
    return np.lexsort((tie, -score))[:k]


def recall_at_k(y_true, y_score, k_frac=TOP_K):
    y = np.asarray(y_true)
    return float(y[_topk_idx(y_score, k_frac)].sum() / max(y.sum(), 1))


def precision_at_k(y_true, y_score, k_frac=TOP_K):
    y = np.asarray(y_true)
    return float(y[_topk_idx(y_score, k_frac)].mean())


SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall_at_20": make_scorer(recall_at_k, response_method="predict_proba"),
    "neg_brier": "neg_brier_score",
}
