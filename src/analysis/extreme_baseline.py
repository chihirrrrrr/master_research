"""極端な日の分類:少ない変数だけの基準モデルとの比較(②極端な日のAUCが、ボラティリティの水準だけで説明できるか)。

  - 1変数: vix_level / spx_rv_20d をそのままスコアにした、学習なしのAUC(符号は固定せず、AUCと 1-AUC の両方を示す)
  - 少数変数のXGBoost: vix_level のみ / vix_level+spx_rv_20d、A・B、10%・20%、reg1(A0m の行と同じ分け方)
    python -m src.analysis.extreme_baseline → results/analysis/extreme_baseline.md
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analysis._md import table
from src.analysis.extreme_runs import ROOT, REGS, TAG, QS, load_run, run_name, auc_excl
from src.eval import walk_forward as wf
from src.models import study1, study1_extreme as ex

SETS = {"VIXのみ": ["vix_level"], "VIX+実現ボラ": ["vix_level", "spx_rv_20d"]}


def raw_score_auc(q: float) -> pd.DataFrame:
    df, cols = study1.load_dataset("numeric", "spx_cum_fwd20", "common")
    y = df["spx_cum_fwd20"].to_numpy()
    rows = []
    for col in ("vix_level", "spx_rv_20d", "vix_term", "tnx_level"):
        sc, lab, yr = [], [], []
        for f in wf.make_folds(df["date"], list(range(2013, 2022)), 19):
            lo, hi = ex.extreme_thresholds(y[f["train"]], q)
            yt, xt = y[f["test"]], df[col].to_numpy()[f["test"]]
            m = (yt >= hi) | (yt <= lo)
            sc += list(xt[m]); lab += list((yt[m] >= hi).astype(int)); yr += [f["year"]] * int(m.sum())
        sc, lab, yr = np.array(sc), np.array(lab), np.array(yr)
        a = roc_auc_score(lab, sc)
        a_x = roc_auc_score(lab[yr != 2020], sc[yr != 2020])
        rows.append({"変数": col, "② AUC(値が高いほど上位と見る)": round(a, 3), "2020年を除く": round(a_x, 3)})
    return pd.DataFrame(rows).set_index("変数")


def run_all() -> None:
    for q in QS:
        for mode in ("extreme", "extreme_year"):
            for sn, keep in SETS.items():
                df, cols = study1.load_dataset("numeric", "spx_cum_fwd20", "common")
                drop = tuple(c for c in cols if c not in keep)
                nm = f"extbase_{'vix' if len(keep) == 1 else 'vixrv'}_{mode}_q{int(q*100)}_reg1"
                r = ex.run("numeric", mode, "all", True, name=nm, model_config=str(ROOT / REGS["reg1"]), quantile=q, drop=drop)
                print(nm, f"① {r['all_days_sign']['auc']:.3f} ② {r['extreme_days']['auc']:.3f}", flush=True)


def build() -> str:
    from sklearn.metrics import roc_auc_score as _r  # noqa: F401
    out = ["# 極端な日の分類:少ない変数だけの基準モデルとの比較\n", "作成: 2026-12-17。20日累積リターン、A0m、reg1。② は極端な日だけの上位/下位 AUC(95%区間は20日ブロック)。\n"]
    for q in QS:
        pct = int(q * 100)
        rows = []
        for mode, mn in (("extreme", "A"), ("extreme_year", "B")):
            full = load_run("numeric", mode, q, "reg1")
            rows.append({"入力": "18列すべて", "学習": mn, "① 全日AUC": f"{full['all_days_sign']['auc']:.3f}",
                         "② 極端な日AUC(95%区間)": f"{full['extreme_days']['auc']:.3f} ({full['extreme_days']['lo']:.3f}〜{full['extreme_days']['hi']:.3f})",
                         "② dev": round(full["dev"]["auc_extreme"], 3), "② confirm": round(full["confirm"]["auc_extreme"], 3),
                         "② 2020年を除く": round(auc_excl("numeric", mode, q, "reg1", 2020), 3)})
            for sn, keep in SETS.items():
                nm = f"extbase_{'vix' if len(keep) == 1 else 'vixrv'}_{mode}_q{pct}_reg1"
                import json
                d = ROOT / "results" / "runs" / f"{TAG}_{nm}"
                r = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                p = pd.read_parquet(d / "artifacts" / "predictions.parquet")
                p = p[p["year"] != 2020]
                e = p[(p["y"] >= p["hi"]) | (p["y"] <= p["lo"])]
                lab = (e["y"] >= e["hi"]).astype(int)
                x20 = roc_auc_score(lab, e["prob"])
                rows.append({"入力": sn, "学習": mn, "① 全日AUC": f"{r['all_days_sign']['auc']:.3f}",
                             "② 極端な日AUC(95%区間)": f"{r['extreme_days']['auc']:.3f} ({r['extreme_days']['lo']:.3f}〜{r['extreme_days']['hi']:.3f})",
                             "② dev": round(r["dev"]["auc_extreme"], 3), "② confirm": round(r["confirm"]["auc_extreme"], 3),
                             "② 2020年を除く": round(x20, 3)})
        out.append(f"## 上下 {pct}%:XGBoost(学習の違い × 入力の違い)\n\n" + table(pd.DataFrame(rows), index=False) + "\n")
        out.append(f"## 上下 {pct}%:学習なしで、変数の値そのものをスコアにしたAUC\n\n" + table(raw_score_auc(q)) + "\n")
    return "\n".join(out)


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run":
        run_all()
    else:
        (ROOT / "results" / "analysis" / "extreme_baseline.md").write_text(build(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
