"""研究1: 20日後の実現ボラティリティ(spx_rvfwd20)で、極端な日(高ボラ・低ボラ)の分類を、リターン版と同じ手順で行う。

  - ラベル: 1=高ボラ / 0=低ボラ。基準(全日)は「学習データの中央値より高いか」。A/B は上下 q(学習データだけでしきい値)
  - 評価① 全日で「中央値(学習データ)より高いか」のAUC / ② 極端な日だけで「高ボラか低ボラか」のAUC
  - 比べる相手: 説明変数を (a) spx_rv_20d のみ(いまのボラ=持続性) (b) vix_level のみ (c) 両方 に絞った XGBoost、と学習なしの値そのもののAUC

    python -m src.analysis.vol_runs run | summary    → results/analysis/vol_runs.md、vol_shap.md
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analysis._md import table
from src.analysis.extreme_runs import FEATS, QS, ROOT, TAG, auc_excl, fmt, load_run, run_name
from src.analysis.extreme_shap import shap_for
from src.eval import walk_forward as wf
from src.models import study1, study1_extreme as ex

P = "vol"
MODES = {"sign": "基準(全日・中央値)", "extreme": "A 全体の極端", "extreme_year": "B 年ごとの極端"}
REGS = {"reg1": "configs/study1_xgb_cls_reg1_rv20.yaml", "reg2": "configs/study1_xgb_cls_reg2_rv20.yaml"}
SETS = {"rv20のみ": ["spx_rv_20d"], "VIXのみ": ["vix_level"], "rv20+VIX": ["spx_rv_20d", "vix_level"]}
SETKEY = {"rv20のみ": "rv", "VIXのみ": "vix", "rv20+VIX": "rvvix"}


def run_all() -> None:
    for feat in FEATS:
        for mode in MODES:
            for q in QS:
                for reg, cfg in REGS.items():
                    r = ex.run(feat, mode, "all", True, name=run_name(feat, mode, q, reg, P), model_config=str(ROOT / cfg), quantile=q)
                    print(run_name(feat, mode, q, reg, P), f"① {r['all_days_sign']['auc']:.3f} ② {r['extreme_days']['auc']:.3f}", flush=True)
    df, cols = study1.load_dataset("numeric", "spx_rvfwd20", "common")
    for q in QS:
        for mode in ("extreme", "extreme_year"):
            for sn, keep in SETS.items():
                nm = f"volbase_{SETKEY[sn]}_{mode}_q{int(q*100)}_reg1"
                r = ex.run("numeric", mode, "all", True, name=nm, model_config=str(ROOT / REGS["reg1"]), quantile=q,
                           drop=tuple(c for c in cols if c not in keep))
                print(nm, f"① {r['all_days_sign']['auc']:.3f} ② {r['extreme_days']['auc']:.3f}", flush=True)


def raw_auc(q: float) -> pd.DataFrame:
    df, _ = study1.load_dataset("numeric", "spx_rvfwd20", "common")
    y = df["spx_rvfwd20"].to_numpy()
    rows = []
    for col in ("spx_rv_20d", "vix_level", "spx_range_1d", "vix_term"):
        sc, lab, sa, la = [], [], [], []
        for f in wf.make_folds(df["date"], list(range(2013, 2022)), 19):
            lo, hi = ex.extreme_thresholds(y[f["train"]], q)
            med = np.median(y[f["train"]])
            yt, xt = y[f["test"]], df[col].to_numpy()[f["test"]]
            m = (yt >= hi) | (yt <= lo)
            sc += list(xt[m]); lab += list((yt[m] >= hi).astype(int)); sa += list(xt); la += list((yt > med).astype(int))
        rows.append({"変数": col, "① 全日 AUC": round(roc_auc_score(la, sa), 3), "② 極端な日 AUC": round(roc_auc_score(lab, sc), 3)})
    return pd.DataFrame(rows).set_index("変数")


def summary() -> tuple[str, str]:
    out = ["# ボラティリティ版: 極端な日の分類の結果\n", "作成: 2026-12-17。目的変数=20日後の実現ボラティリティ(`spx_rvfwd20`)。95%区間は20日ブロック・ブートストラップ。\n"]
    for q in QS:
        pct = int(q * 100)
        rows = []
        for feat, fn in FEATS.items():
            for mode, mn in MODES.items():
                for reg in REGS:
                    r = load_run(feat, mode, q, reg, P)
                    e = r["extreme_days"]
                    rows.append({"入力": fn, "学習": mn, "強さ": reg, "① 全日AUC(95%区間)": fmt(r["all_days_sign"]), "② 極端な日AUC(95%区間)": fmt(e),
                                 "② 高/低": f"{e['n_up']}/{e['n_down']}", "② dev": (round(r["dev"]["auc_extreme"], 3) if r["dev"]["auc_extreme"] is not None else "-"),
                                 "② confirm": round(r["confirm"]["auc_extreme"], 3), "② 2020年を除く": round(auc_excl(feat, mode, q, reg, 2020, P), 3)})
        out.append(f"## 上下 {pct}%\n\n" + table(pd.DataFrame(rows), index=False) + "\n")
        rows = []
        for mode, mn in (("extreme", "A"), ("extreme_year", "B")):
            full = load_run("numeric", mode, q, "reg1", P)
            rows.append({"入力": "18列すべて", "学習": mn, "① 全日AUC": f"{full['all_days_sign']['auc']:.3f}", "② 極端な日AUC": fmt(full["extreme_days"])})
            for sn in SETS:
                nm = f"volbase_{SETKEY[sn]}_{mode}_q{pct}_reg1"
                r = json.loads((ROOT / "results" / "runs" / f"{TAG}_{nm}" / "metrics.json").read_text(encoding="utf-8"))
                rows.append({"入力": sn, "学習": mn, "① 全日AUC": f"{r['all_days_sign']['auc']:.3f}", "② 極端な日AUC": fmt(r["extreme_days"])})
        out.append(f"### 上下 {pct}%: 変数を絞ったモデルとの比較(A0m・reg1)\n\n" + table(pd.DataFrame(rows), index=False) + "\n")
        out.append(f"### 上下 {pct}%: 学習なしで、変数の値そのもの(高いほど高ボラと見る)をスコアにしたAUC\n\n" + table(raw_auc(q)) + "\n")
    sh = ["# ボラティリティ版: SHAP\n", "作成: 2026-12-17。テスト行(2013〜2021)の寄与の絶対値の平均(対数オッズ)。reg1。\n"]
    for q in QS:
        pct = int(q * 100)
        sh.append(f"## 上下 {pct}%\n")
        for mode, mn in MODES.items():
            tab = {}
            for feat, fn in FEATS.items():
                s, cols = shap_for(feat, mode, q, "reg1", P, REGS)
                tab[fn] = s[cols].astype(float).abs().mean()
            t = pd.DataFrame(tab).fillna(0).sort_values("A1m", ascending=False)
            t["A0m 割合"] = (t["A0m"] / t["A0m"].sum()).map("{:.0%}".format)
            t[["A0m", "A1m"]] = t[["A0m", "A1m"]].round(3)
            sh.append(f"### {pct}%・{mn}\n\n" + table(t.rename_axis("説明変数").head(10)) + "\n")
    return "\n".join(out), "\n".join(sh)


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run":
        run_all()
    elif cmd == "summary":
        a, b = summary()
        (ROOT / "results" / "analysis" / "vol_runs.md").write_text(a, encoding="utf-8")
        (ROOT / "results" / "analysis" / "vol_shap.md").write_text(b, encoding="utf-8")
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
