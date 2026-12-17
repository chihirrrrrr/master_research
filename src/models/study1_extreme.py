"""研究1: 20日累積リターンの「極端な日」(上位10%・下位10%)を学習する分類。数値のみ / 数値+NYT。

使い方(リポジトリのルートから):
    python -m src.models.study1_extreme --features numeric --mode extreme --periods all --final \
        --model-config configs/study1_xgb_cls_reg1_cum20.yaml --name 任意の名前

- mode=extreme : 学習データのうち、下位10%(ラベル0=下落)と上位10%(ラベル1=上昇)の日**だけ**で、上昇か下落かを学習する。
- mode=extreme_year : 学習データの**各年の中**で下位・上位 q を選ぶ(危機の年への偏りを減らす)。評価のラベルは extreme と同じ(学習全体のしきい値)。
- --quantile 0.20 で上下20%版。
- mode=sign    : 基準。学習データの**全日**で、リターンの符号(>0 を上昇)を学習する。同じモデル・同じ分割。
- しきい値(10%点・90%点)は、**各回の学習データだけ**で決める(テストの分布は使わない)。
- 分け方は研究1と同じ walk-forward(年ごとに学習を足す)。境界の空きは設定ファイルの embargo_days(20日なら19)。
- 評価:
    ① 全テスト日で、「上昇(>0)か下落か」の AUC(これまでの結果と比べられる)
    ② テストの極端な日(学習のしきい値で決める)だけで、「上位か下位か」の AUC(2013〜2021をまとめる)
  どちらも、ブロック・ブートストラップ(20日)で 95% 区間をつける(重なりがあるため)。
- 2013〜2021 を評価する(--periods all)には --final が要る(確認期間 2018〜2021 は開封済み。探索的な結果として扱う)。
"""
import argparse
import json
import sys
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src.eval import walk_forward as wf
from src.eval.bootstrap import block_bootstrap_auc
from src.models import study1

ROOT = study1.ROOT


def extreme_thresholds(y_train, q: float = 0.10):
    """学習データだけで決める、下位 q と上位 q のしきい値。"""
    lo, hi = np.quantile(np.asarray(y_train, dtype=float), [q, 1.0 - q])
    return float(lo), float(hi)


def training_labels(y_train, mode: str, q: float, years=None, center: float = 0.0):
    """(学習に使う行のマスク, ラベル 1=上昇 / 0=下落)。
    sign: 全日・符号 / extreme: 学習全体のしきい値 / extreme_year: 学習データの各年の中でしきい値を決める(年ごとに同じ割合)。"""
    y = np.asarray(y_train, dtype=float)
    if mode == "sign":
        return np.ones(len(y), dtype=bool), (y > center).astype(int)
    if mode == "extreme_year":
        yrs = np.asarray(years)
        mask, label = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=int)
        for yr in np.unique(yrs):
            m = yrs == yr
            lo, hi = extreme_thresholds(y[m], q)
            mask[m] = (y[m] <= lo) | (y[m] >= hi)
            label[m] = (y[m] >= hi).astype(int)
        return mask, label
    lo, hi = extreme_thresholds(y, q)
    mask = (y <= lo) | (y >= hi)
    return mask, (y >= hi).astype(int)


def make_clf(cfg: dict, depth: int, mcw: float, seed: int, n_estimators=None, early=False):
    from xgboost import XGBClassifier
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", n_estimators=n_estimators or cfg["n_estimators_max"],
        learning_rate=cfg["learning_rate"], max_depth=depth, min_child_weight=mcw, subsample=cfg["subsample"],
        colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"], tree_method="hist", random_state=seed, n_jobs=1,
        early_stopping_rounds=cfg["early_stopping_rounds"] if early else None)


def fit_predict_cls(Xtr, ytr_label, subset, Xte, cfg: dict, share: float, embargo: int):
    """学習期間の内側(時間順)で設定を選び、学習に使う行すべてで学び直して、テストの「上昇の確率」を返す。"""
    pos = np.where(subset)[0]
    inner_tr, inner_va = wf.inner_split(len(Xtr), share, embargo)
    tr_sel, va_sel = np.intersect1d(inner_tr, pos), np.intersect1d(inner_va, pos)

    def ok(idx):  # 両方のクラスが、ある程度ある
        return len(idx) > 0 and min(ytr_label[idx].sum(), (1 - ytr_label[idx]).sum()) >= 5

    grid = list(product(cfg["grid"]["max_depth"], cfg["grid"]["min_child_weight"]))
    fallback = not (ok(tr_sel) and ok(va_sel))
    if fallback:  # 内側の検証で、どちらかのクラスが少なすぎる → 設定選びをやめ、最も控えめな設定を固定
        best = {"max_depth": grid[0][0], "min_child_weight": grid[-1][1], "n_estimators": 100, "inner_val_logloss": None}
    else:
        best, best_score = None, np.inf
        for depth, mcw in grid:
            m = make_clf(cfg, depth, mcw, cfg["seeds"][0], early=True)
            m.fit(Xtr[tr_sel], ytr_label[tr_sel], eval_set=[(Xtr[va_sel], ytr_label[va_sel])], verbose=False)
            score = float(m.best_score)
            if score < best_score:
                best, best_score = {"max_depth": depth, "min_child_weight": mcw, "n_estimators": int(m.best_iteration) + 1,
                                    "inner_val_logloss": score}, score
    probs = []
    for seed in cfg["seeds"]:
        m = make_clf(cfg, best["max_depth"], best["min_child_weight"], seed, n_estimators=best["n_estimators"])
        m.fit(Xtr[pos], ytr_label[pos])
        probs.append(m.predict_proba(Xte)[:, 1])
    return np.mean(probs, axis=0), {**best, "fallback": bool(fallback), "n_fit_rows": int(len(pos)),
                                    "n_fit_up": int(ytr_label[pos].sum())}


def evaluate(p: pd.DataFrame) -> dict:
    """p: date, year, y, prob, lo, hi(各行の学習しきい値)。全日の上昇/下落AUC と、極端な日の上位/下位AUC。"""
    p = p.sort_values("date").reset_index(drop=True)
    sign = (p["y"] > p["mid"]).astype(int).to_numpy()
    ext = p[(p["y"] >= p["hi"]) | (p["y"] <= p["lo"])]
    ext_label = (ext["y"] >= ext["hi"]).astype(int).to_numpy()
    out = {"all_days_sign": block_bootstrap_auc(sign, p["prob"].to_numpy()),
           "extreme_days": {**block_bootstrap_auc(ext_label, ext["prob"].to_numpy()), "n": int(len(ext)),
                            "n_up": int(ext_label.sum()), "n_down": int((1 - ext_label).sum())},
           "prob_mean": float(p["prob"].mean()), "prob_sd": float(p["prob"].std()),
           "share_prob_over_half": float((p["prob"] > 0.5).mean()), "n_test": int(len(p))}
    for name, q in (("dev", p[p["year"] <= 2017]), ("confirm", p[p["year"] >= 2018])):
        if len(q) and 0 < (q["y"] > q["mid"]).mean() < 1:
            e = q[(q["y"] >= q["hi"]) | (q["y"] <= q["lo"])]
            el = (e["y"] >= e["hi"]).astype(int)
            out[name] = {"auc_sign": float(roc_auc_score((q["y"] > q["mid"]).astype(int), q["prob"])),
                         "auc_extreme": float(roc_auc_score(el, e["prob"])) if 0 < el.mean() < 1 else None,
                         "n": int(len(q)), "n_extreme": int(len(e)), "n_extreme_down": int((1 - el).sum())}
    return out


def run(feature_set: str, mode: str, periods: str, final: bool = False, row_set=None, name=None, out_root=None,
        dataset=None, split=None, model=None, model_config=None, drop=(), quantile=None) -> dict:
    if periods == "all" and not final:
        raise SystemExit("確認期間(2018〜2021)を含む実行には --final が要る。")
    split_cfg, model_cfg = (split, model) if split is not None else study1.load_configs(model_config)
    target, q = model_cfg["target"], float(quantile if quantile is not None else model_cfg.get("extreme_quantile", 0.10))
    embargo = int(model_cfg.get("embargo_days", split_cfg["embargo_days"]))
    if dataset is not None:
        df, cols = dataset
    else:
        if row_set is None:
            row_set = "common" if (study1.PROC / "nyt_features.parquet").exists() else "numeric"
        df, cols = study1.load_dataset(feature_set, target, row_set, drop)
    dev, conf = split_cfg["development"], split_cfg["confirmation"]
    first, last = {"dev": (dev["first"], dev["last"]), "all": (dev["first"], conf["last"])}[periods]
    folds = wf.make_folds(df["date"], list(range(first, last + 1)), embargo)
    X, y = df[cols].to_numpy(float), df[target].to_numpy(float)
    share = split_cfg["inner_validation"]["share"]

    rows, per_fold = [], []
    for f in folds:
        center = float(np.median(y[f["train"]])) if model_cfg.get("label_center") == "median" else 0.0  # リターンは0、ボラは学習データの中央値
        subset, label = training_labels(y[f["train"]], mode, q, df["date"].dt.year.to_numpy()[f["train"]], center)
        prob, best = fit_predict_cls(X[f["train"]], label, subset, X[f["test"]], model_cfg["model"], share, embargo)
        lo, hi = extreme_thresholds(y[f["train"]], q)
        yt = y[f["test"]]
        rows.append(pd.DataFrame({"date": df["date"].iloc[f["test"]].to_numpy(), "year": f["year"], "y": yt, "prob": prob,
                                  "lo": lo, "hi": hi, "mid": center}))
        n_dn, n_up = int((yt <= lo).sum()), int((yt >= hi).sum())
        auc_year = float(roc_auc_score((yt > center).astype(int), prob)) if 0 < (yt > center).mean() < 1 else None
        per_fold.append({"year": f["year"], "n_train": int(len(f["train"])), "n_test": int(len(f["test"])), "lo": lo, "hi": hi,
                         "test_extreme_down": n_dn, "test_extreme_up": n_up, "auc_sign_year": auc_year, "best": best})
    p = pd.concat(rows, ignore_index=True)
    result = {"feature_set": feature_set, "mode": mode, "periods": periods, "target": target, "quantile": q, "embargo_days": embargo,
              "n_features": len(cols), "features": cols, "n_rows": int(len(df)), "folds": per_fold, **evaluate(p)}

    if out_root is not False:
        out_root = Path(out_root) if out_root else ROOT / "results" / "runs"
        run_dir = out_root / f"{date.today():%Y%m%d}_{name or f'study1_ext_{feature_set}_{mode}_q{int(q*100)}_{periods}'.replace('+', '_')}"
        k = 2
        while run_dir.exists():
            run_dir = run_dir.with_name(f"{run_dir.name.rsplit('_v', 1)[0]}_v{k}")
            k += 1
        (run_dir / "artifacts").mkdir(parents=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(
            {"args": {"features": feature_set, "mode": mode, "periods": periods, "final": final, "row_set": row_set,
                      "model_config": str(model_config) if model_config else None, "drop": list(drop)},
             "split": split_cfg, "embargo_days_used": embargo, "model": model_cfg}, allow_unicode=True, sort_keys=False), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "git_commit.txt").write_text(study1.git_state() + "\n", encoding="utf-8")
        p.to_parquet(run_dir / "artifacts" / "predictions.parquet", index=False)
        a, e = result["all_days_sign"], result["extreme_days"]
        (run_dir / "notes.md").write_text(
            f"# {run_dir.name}\n\n- 入力: {feature_set}({len(cols)}列) / 学習: {mode} / 目的変数: {target} / 期間: {periods} / 行: {len(df):,}\n"
            f"- ① 全日の上昇/下落 AUC {a['auc']:.3f}(95%区間 {a['lo']:.3f}〜{a['hi']:.3f})\n"
            f"- ② 極端な日の上位/下位 AUC {e['auc']:.3f}(95%区間 {e['lo']:.3f}〜{e['hi']:.3f}、上位 {e['n_up']}日・下位 {e['n_down']}日)\n\n"
            f"## 考察(要記入)\n", encoding="utf-8")
        result["run_dir"] = str(run_dir)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["numeric", "numeric+nyt"], required=True)
    ap.add_argument("--mode", choices=["extreme", "extreme_year", "sign"], required=True)
    ap.add_argument("--periods", choices=["dev", "all"], default="all")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--row-set", choices=["numeric", "common"], default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--drop", default="")
    ap.add_argument("--quantile", type=float, default=None, help="極端な日の割合(片側)。既定は設定ファイル(0.10)")
    a = ap.parse_args()
    r = run(a.features, a.mode, a.periods, a.final, a.row_set, a.name, model_config=a.model_config,
            drop=tuple(c for c in a.drop.split(",") if c), quantile=a.quantile)
    print(f"入力 {a.features}({r['n_features']}列) / 学習 {a.mode} / 目的変数 {r['target']} / 行 {r['n_rows']:,} / 空き {r['embargo_days']}日")
    print(f"{'年':>5} {'学習':>5} {'テスト':>5} {'下位':>4} {'上位':>4} {'AUC(全日)':>9}  学習に使った行(上昇) / 設定")
    for f in r["folds"]:
        b = f["best"]
        auc = f"{f['auc_sign_year']:.3f}" if f["auc_sign_year"] is not None else "  -  "
        print(f"{f['year']:>5} {f['n_train']:>5} {f['n_test']:>5} {f['test_extreme_down']:>4} {f['test_extreme_up']:>4} {auc:>9}  "
              f"{b['n_fit_rows']}({b['n_fit_up']}) / 深さ{b['max_depth']} 葉{b['min_child_weight']} 木{b['n_estimators']}{' (設定固定)' if b['fallback'] else ''}")
    s, e = r["all_days_sign"], r["extreme_days"]
    print(f"① 全日の上昇/下落 AUC {s['auc']:.3f}(95%区間 {s['lo']:.3f}〜{s['hi']:.3f})")
    print(f"② 極端な日の上位/下位 AUC {e['auc']:.3f}(95%区間 {e['lo']:.3f}〜{e['hi']:.3f})  上位 {e['n_up']}日・下位 {e['n_down']}日")
    print(f"確率の平均 {r['prob_mean']:.3f} / 標準偏差 {r['prob_sd']:.3f} / 確率>0.5 の割合 {r['share_prob_over_half']:.0%}")
    for k in ("dev", "confirm"):
        if k in r:
            print(f"  {k}: AUC(全日) {r[k]['auc_sign']:.3f} / AUC(極端) {r[k]['auc_extreme'] if r[k]['auc_extreme'] is None else round(r[k]['auc_extreme'], 3)}"
                  f" / 極端な日 {r[k]['n_extreme']}(下位 {r[k]['n_extreme_down']})")
    print("保存:", r["run_dir"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
