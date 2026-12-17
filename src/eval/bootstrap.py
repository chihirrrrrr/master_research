"""重なりのある時系列の指標に、信頼区間をつける(ブロック・ブートストラップ)。

20日累積リターンは隣の日と大きく重なる。日を1つずつ独立に引き直すと、信頼区間が狭く出すぎる。
連続した block 日をひとまとまりで引き直して(円環状につなぐ)、指標の分布をつくる。
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def block_bootstrap_auc(y_true, score, block: int = 20, n_boot: int = 1000, seed: int = 0) -> dict:
    """時間順に並んだ y_true(0/1)と score の AUC の、95%区間。片方のクラスしかない標本は除く。"""
    y, s = np.asarray(y_true), np.asarray(score, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    aucs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        if 0 < y[idx].mean() < 1:
            aucs.append(roc_auc_score(y[idx], s[idx]))
    point = float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else float("nan")
    lo, hi = (np.percentile(aucs, [2.5, 97.5]) if aucs else (np.nan, np.nan))
    return {"auc": point, "lo": float(lo), "hi": float(hi), "n_boot_used": len(aucs)}
