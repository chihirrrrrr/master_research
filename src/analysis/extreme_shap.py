"""極端な日の分類モデルの SHAP(XGBoost の pred_contribs。対数オッズへの寄与)。

各回の学習で選ばれた設定(metrics.json の folds[].best)でモデルを学び直し、テスト行の寄与を集める。
    python -m src.analysis.extreme_shap   → results/analysis/extreme_shap.md
"""
import json
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from src.analysis._md import table
from src.analysis.extreme_runs import FEATS, REGS, ROOT, TAG, load_run, run_name
from src.eval import walk_forward as wf
from src.models import study1, study1_extreme as ex


def shap_for(feat, mode, q, reg, prefix="ext", cfgs=REGS):
    r = load_run(feat, mode, q, reg, prefix)
    split_cfg, model_cfg = study1.load_configs(str(ROOT / cfgs[reg]))
    cfg = model_cfg["model"]
    target = model_cfg["target"]
    df, cols = study1.load_dataset(feat, target, "common")
    y, yrs = df[target].to_numpy(), df["date"].dt.year.to_numpy()
    X = df[cols].to_numpy(float)
    parts = []
    for f, fr in zip(wf.make_folds(df["date"], list(range(2013, 2022)), 19), r["folds"]):
        center = float(np.median(y[f["train"]])) if model_cfg.get("label_center") == "median" else 0.0
        sub, lab = ex.training_labels(y[f["train"]], mode, q, yrs[f["train"]], center)
        pos = np.where(sub)[0]
        b = fr["best"]
        contrib = []
        for seed in cfg["seeds"]:
            m = ex.make_clf(cfg, b["max_depth"], b["min_child_weight"], seed, n_estimators=b["n_estimators"])
            m.fit(X[f["train"]][pos], lab[pos])
            contrib.append(m.get_booster().predict(xgb.DMatrix(X[f["test"]], feature_names=None), pred_contribs=True)[:, :-1])
        c = np.mean(contrib, axis=0)
        lo, hi = ex.extreme_thresholds(y[f["train"]], q)
        yt = y[f["test"]]
        parts.append(pd.DataFrame(c, columns=cols).assign(year=f["year"], ext=np.where(yt >= hi, "up", np.where(yt <= lo, "down", "mid"))))
    return pd.concat(parts, ignore_index=True), cols


def build_q(q: float) -> str:
    pct = int(q * 100)
    out = [f"# 上下 {pct}%\n"]
    for mode, mn in (("extreme", "A 全体の極端"), ("extreme_year", "B 年ごとの極端"), ("sign", "基準(全日・符号)")):
        cols_tab = {}
        for feat, fn in FEATS.items():
            s, cols = shap_for(feat, mode, q, "reg1")
            cols_tab[fn] = s[cols].astype(float).abs().mean()
        t = pd.DataFrame(cols_tab).fillna(0)
        t["A0m"] = t["A0m"].astype(float); t["A1m"] = t["A1m"].astype(float)
        t["A0m 割合"] = (t["A0m"] / t["A0m"].sum()).map("{:.0%}".format)
        t = t.sort_values("A1m", ascending=False)
        t[["A0m", "A1m"]] = t[["A0m", "A1m"]].round(3)
        out.append(f"## {pct}%・{mn}\n\n" + table(t.rename_axis("説明変数").head(12)) + "\n")
        if mode == "extreme_year":
            s, cols = shap_for("numeric", mode, q, "reg1")
            top = s[cols].abs().mean().sort_values(ascending=False).index[:6]
            g = s.groupby("ext")[list(top)].mean().astype(float).round(3)
            g["日数"] = s["ext"].value_counts()
            out.append(f"### B・A0m: テストの日の種類ごとの、寄与の平均(符号つき。上位6変数。正=上昇側)\n\n" + table(g.rename_axis("日の種類")) + "\n")
            g2 = s.groupby("year")[list(top)].mean().astype(float).round(3)
            out.append("### B・A0m: テスト年ごとの、寄与の平均(符号つき)\n\n" + table(g2.rename_axis("年")) + "\n")
    return "\n".join(out)


def build() -> str:
    head = ["# 極端な日の分類モデルの SHAP\n", "作成: 2026-12-17。20日累積リターン。各回の学習で選ばれた設定で学び直し、テスト行(2013〜2021)の寄与の絶対値を平均した値(対数オッズ)。reg1。\n"]
    return "\n".join(head + [build_q(0.10), build_q(0.20)])


def main() -> int:
    (ROOT / "results" / "analysis" / "extreme_shap.md").write_text(build(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
