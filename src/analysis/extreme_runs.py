"""極端な日の分類(研究1・20日累積リターン)。①年ごとの集まり方の分析 ②3通りの学習×2入力×2強さ×2割合(10%・20%)の実行 ③まとめの表。

    python -m src.analysis.extreme_runs concentration   # → results/analysis/extreme_concentration.md
    python -m src.analysis.extreme_runs run             # 24実行(results/runs/ に保存)
    python -m src.analysis.extreme_runs summary         # → results/analysis/extreme_runs.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis._md import table
from src.eval import walk_forward as wf
from src.models import study1, study1_extreme as ex

ROOT = study1.ROOT
TAG = "20261217"
FEATS = {"numeric": "A0m", "numeric+nyt": "A1m"}
MODES = {"sign": "全日・符号", "extreme": "A 全体の極端", "extreme_year": "B 年ごとの極端"}
REGS = {"reg1": "configs/study1_xgb_cls_reg1_cum20.yaml", "reg2": "configs/study1_xgb_cls_reg2_cum20.yaml"}
QS = (0.10, 0.20)


def run_name(feat, mode, q, reg, prefix="ext"):
    return f"{prefix}_{feat.replace('+', '_')}_{mode}_q{int(q * 100)}_{reg}"


def concentration() -> str:
    split_cfg, model_cfg = study1.load_configs(str(ROOT / REGS["reg1"]))
    df, _ = study1.load_dataset("numeric+nyt", "spx_cum_fwd20", "common")
    y, yr = df["spx_cum_fwd20"].to_numpy(), df["date"].dt.year.to_numpy()
    out = ["# 20日累積リターンの極端な日は、年ごとにどう集まるか\n", f"作成: 2026-12-17 / 行 {len(df):,}(2008〜2021、境界の空き19日)\n"]
    out.append("## 1. 全期間のしきい値で見た、各年の極端な日の数\n")
    for q in QS:
        lo, hi = ex.extreme_thresholds(y, q)
        t = pd.DataFrame({"日数": pd.Series(yr).value_counts().sort_index(),
                          "下位": pd.Series(yr[y <= lo]).value_counts(), "上位": pd.Series(yr[y >= hi]).value_counts()}).fillna(0).astype(int)
        t["下位の割合"] = (t["下位"] / t["日数"]).map("{:.0%}".format)
        t["上位の割合"] = (t["上位"] / t["日数"]).map("{:.0%}".format)
        out.append(f"### 上下 {int(q*100)}%(しきい値 {lo:.0f}bp / {hi:.0f}bp、全期間で決めた参考値)\n\n" + table(t.rename_axis("年")) + "\n")
    out.append("## 2. 各回の学習データだけで決めたしきい値で見た、テスト年の極端な日の数\n")
    folds = wf.make_folds(df["date"], list(range(2013, 2022)), 19)
    for q in QS:
        rows = []
        for f in folds:
            lo, hi = ex.extreme_thresholds(y[f["train"]], q)
            yt = y[f["test"]]
            rows.append({"テスト年": f["year"], "下位しきい値(bp)": round(lo), "上位しきい値(bp)": round(hi), "テスト日数": len(yt),
                         "下位": int((yt <= lo).sum()), "上位": int((yt >= hi).sum())})
        t = pd.DataFrame(rows).set_index("テスト年")
        out.append(f"### 上下 {int(q*100)}%\n\n" + table(t) + f"\n\n合計: 下位 {t['下位'].sum()}日 / 上位 {t['上位'].sum()}日\n")
    out.append("## 3. 学習データの中で、極端な日として選ばれる日の年別内訳(A=全体のしきい値、B=年ごと)\n")
    for last in (2013, 2021):
        f = [f for f in folds if f["year"] == last][0]
        tr_y, tr_yr = y[f["train"]], yr[f["train"]]
        for q in QS:
            ma, _ = ex.training_labels(tr_y, "extreme", q, tr_yr)
            mb, _ = ex.training_labels(tr_y, "extreme_year", q, tr_yr)
            t = pd.DataFrame({"日数": pd.Series(tr_yr).value_counts().sort_index(), "A: 選ばれる日": pd.Series(tr_yr[ma]).value_counts(),
                              "B: 選ばれる日": pd.Series(tr_yr[mb]).value_counts()}).fillna(0).astype(int)
            t["A の割合"] = (t["A: 選ばれる日"] / t["日数"]).map("{:.0%}".format)
            t["B の割合"] = (t["B: 選ばれる日"] / t["日数"]).map("{:.0%}".format)
            out.append(f"### {last}年のテストに使う学習データ・上下 {int(q*100)}%(合計 A {ma.sum()}日 / B {mb.sum()}日)\n\n" + table(t.rename_axis("年")) + "\n")
    return "\n".join(out)


def run_all() -> None:
    for feat in FEATS:
        for mode in MODES:
            for q in QS:
                for reg, cfg in REGS.items():
                    if mode == "sign" and q == QS[0] and False:
                        continue
                    r = ex.run(feat, mode, "all", True, name=run_name(feat, mode, q, reg), model_config=str(ROOT / cfg), quantile=q)
                    print(run_name(feat, mode, q, reg), f"① {r['all_days_sign']['auc']:.3f} ② {r['extreme_days']['auc']:.3f}", flush=True)


def load_run(feat, mode, q, reg, prefix="ext"):
    d = ROOT / "results" / "runs" / f"{TAG}_{run_name(feat, mode, q, reg, prefix)}"
    return json.loads((d / "metrics.json").read_text(encoding="utf-8"))


def auc_excl(feat, mode, q, reg, drop_year, prefix="ext"):
    """② を、ある年を除いて計算(1つの局面に結果が引っ張られていないかの確認)。"""
    from sklearn.metrics import roc_auc_score
    d = ROOT / "results" / "runs" / f"{TAG}_{run_name(feat, mode, q, reg, prefix)}" / "artifacts" / "predictions.parquet"
    p = pd.read_parquet(d)
    p = p[p["year"] != drop_year]
    e = p[(p["y"] >= p["hi"]) | (p["y"] <= p["lo"])]
    lab = (e["y"] >= e["hi"]).astype(int)
    return float(roc_auc_score(lab, e["prob"])) if 0 < lab.mean() < 1 else float("nan")


def fmt(a):
    return f"{a['auc']:.3f} ({a['lo']:.3f}〜{a['hi']:.3f})"


def summary() -> str:
    out = ["# 極端な日の分類:実行結果の表\n", "作成: 2026-12-17。20日累積リターン。95%区間は20日ブロック・ブートストラップ。\n"]
    for q in QS:
        rows = []
        for feat, fn in FEATS.items():
            for mode, mn in MODES.items():
                for reg in REGS:
                    r = load_run(feat, mode, q, reg)
                    e = r["extreme_days"]
                    rows.append({"入力": fn, "学習": mn, "強さ": reg, "① 全日AUC(95%区間)": fmt(r["all_days_sign"]),
                                 "② 極端な日AUC(95%区間)": fmt(e), "② 上位/下位": f"{e['n_up']}/{e['n_down']}",
                                 "② dev": round(r["dev"]["auc_extreme"], 3) if r["dev"]["auc_extreme"] else "-",
                                 "② confirm": round(r["confirm"]["auc_extreme"], 3) if r["confirm"]["auc_extreme"] else "-",
                                 "② 2020年を除く": round(auc_excl(feat, mode, q, reg, 2020), 3),
                                 "確率>0.5の割合": f"{r['share_prob_over_half']:.0%}"})
        out.append(f"## 上下 {int(q*100)}%\n\n" + table(pd.DataFrame(rows), index=False) + "\n")
    return "\n".join(out)


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "concentration":
        (ROOT / "results" / "analysis" / "extreme_concentration.md").write_text(concentration(), encoding="utf-8")
    elif cmd == "run":
        run_all()
    elif cmd == "summary":
        (ROOT / "results" / "analysis" / "extreme_runs.md").write_text(summary(), encoding="utf-8")
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
