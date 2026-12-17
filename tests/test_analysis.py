"""分析スクリプト(src/analysis/)のテスト。小さい合成データで、計算の定義を確かめる。"""
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import feature_distribution as fd
from src.analysis import label_balance as lb
from src.analysis import summarize_runs as sr


def test_label_balance_counts_up_and_down_by_year():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2021-01-04"]),
                       "y": [1.0, -1.0, 2.0, -3.0]})
    b = lb.balance(df, "y", other="none").set_index("year")
    assert b.loc[2020, "up"] == 2 and b.loc[2020, "down"] == 1 and b.loc[2020, "ratio"] == pytest.approx(2.0)
    assert b.loc["全体", "n"] == 4 and b.loc["全体", "up_share"] == pytest.approx(0.5)


def test_feature_distribution_flags_a_level_shift_between_periods():
    dates = pd.bdate_range("2010-01-01", "2016-12-30")
    level = np.where(dates.year < 2013, 3.0, 1.0) + np.random.default_rng(0).normal(0, 0.1, len(dates))
    df = pd.DataFrame({"date": dates, "lvl": level, "noise": np.random.default_rng(1).normal(size=len(dates))})
    d = fd.describe(df, ["lvl", "noise"])
    assert d.loc["lvl", "shift"] < -1 and abs(d.loc["noise", "shift"]) < 0.2


def test_summarize_runs_per_year_matches_a_hand_calculation(tmp_path):
    p = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=6), "year": 2020,
                      "y": [1.0, -1.0, 2.0, -2.0, 1.0, 3.0], "pred": [1.0, -1.0, 2.0, -2.0, 1.0, 3.0], "hist": 0.0})
    (tmp_path / "artifacts").mkdir()
    p.to_parquet(tmp_path / "artifacts" / "predictions.parquet")
    (tmp_path / "metrics.json").write_text(json.dumps({"folds": [{"year": 2020, "n_train": 10, "n_test": 6}]}), encoding="utf-8")
    r = sr.per_year(tmp_path).iloc[0]
    assert r["r2"] == pytest.approx(1.0) and r["auc"] == pytest.approx(1.0) and r["hit"] == pytest.approx(1.0)
    assert r["always_up"] == pytest.approx(4 / 6)


def test_compare_horizons_builds_a_table_from_runs(tmp_path):
    from src.analysis import compare_horizons as ch
    rng = np.random.default_rng(0)
    for name in ("20261119_study1_numeric_reg1_cum10_all", "20261119_study1_numeric_nyt_reg1_cum10_all"):
        d = tmp_path / name
        (d / "artifacts").mkdir(parents=True)
        yrs = np.repeat([2017, 2018], 50)
        y = rng.normal(size=100)
        pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=100), "year": yrs, "y": y,
                      "pred": rng.normal(size=100) * 0.1, "hist": 0.0}).to_parquet(d / "artifacts" / "predictions.parquet")
        (d / "metrics.json").write_text(json.dumps({
            "n_rows": 100, "folds": [{"year": 2017, "n_train": 10, "n_test": 50}, {"year": 2018, "n_train": 60, "n_test": 50}],
            "pooled": {"clark_west_vs_hist": {"p_one_sided": 0.5}, "direction": {"balanced_accuracy": 0.5}},
            "shap_mean_abs_test": {"tnx_level": 1.0, "vix_level": 0.5, "x": 0.1, "y": 0.0}}), encoding="utf-8")
    res = ch.build(tmp_path)
    assert (10, "A0m", "reg1") in res and (5, "A0m", "reg1") not in res
    assert res[(10, "A0m", "reg1")]["shap_top"] == ["tnx_level", "vix_level", "x"]
    assert "10日" in ch.to_markdown(res) and "A1m − A0m" in ch.to_markdown(res)


def test_target_relation_cumulative_is_about_h_times_the_mean():
    from src.analysis import target_relation as tr
    close = pd.Series(100 * np.cumprod(1 + np.random.default_rng(0).normal(0.0003, 0.01, 400)), index=pd.bdate_range("2020-01-01", periods=400))
    rel = tr.relation(close, horizons=(5,)).iloc[0]
    assert rel["相関"] > 0.99 and 4.8 < rel["比(累積/平均、中央値)"] < 5.2 and rel["符号の一致"] > 0.95


def test_return_distribution_definitions():
    from src.analysis import return_distribution as rd
    close = pd.Series([100.0, 110.0, 99.0, 99.0, 120.0, 130.0], index=pd.bdate_range("2020-01-01", periods=6))
    fr = rd.forward_returns(close, horizons=(1, 2))
    assert fr["1日"].iloc[0] == pytest.approx(10.0) and fr["2日"].iloc[0] == pytest.approx(-1.0)  # 終値(t+h)/終値(t)−1 [%]
    assert fr["2日"].iloc[-2:].isna().all()                                                      # 末尾の h 行は欠損
    ep = rd.a4_episodes(close)                                                                    # 110 → 99 → (回復) 120
    assert ep.iloc[0]["最大下落率"] == pytest.approx(99 / 110 - 1) and ep.iloc[0]["高値→底(営業日)"] == 1
    r = pd.Series([1, 1, -1, 1, 1, 1, -1, -1], dtype=float, index=pd.bdate_range("2020-01-01", periods=8))
    st = rd.a4_streaks(r, maxlen=3)
    assert st.attrs["longest"] == {"上昇": 3, "下落": 2}


def test_return_distribution_tail_and_mixture():
    from src.analysis import return_distribution as rd
    rng = np.random.default_rng(0)
    x = pd.Series(np.concatenate([rng.normal(0, 0.5, 900), rng.normal(0, 3.0, 100)]))   # 静かな日と荒れた日の混合
    bic, comp, _ = rd.a3_mixture(x)
    assert bic.set_index("成分数")["BIC"].idxmin() >= 2 and comp.iloc[1]["標準偏差"] > 3 * comp.iloc[0]["標準偏差"] * 0.5
    d = rd.a1_describe(pd.DataFrame({"1日": x}))
    assert d.loc[0, "超過尖度"] > 1 and d.loc[0, "±3σ超の割合"] > 0.0027


def test_extreme_labels_use_train_only_and_year_balance():
    import numpy as np
    from src.models import study1_extreme as ex
    rng = np.random.default_rng(0)
    y = rng.normal(0, 100, 2000)
    yrs = np.repeat(np.arange(2008, 2016), 250)
    m, lab = ex.training_labels(y, "extreme", 0.1, yrs)
    assert abs(m.mean() - 0.2) < 0.01 and set(lab[m]) == {0, 1}
    y2 = y.copy(); y2[yrs == 2008] *= 5  # 危機の年だけ大きくする
    ma, _ = ex.training_labels(y2, "extreme", 0.1, yrs)
    mb, _ = ex.training_labels(y2, "extreme_year", 0.1, yrs)
    assert ma[yrs == 2008].mean() > 0.5          # A は危機の年に偏る
    assert abs(mb[yrs == 2008].mean() - 0.2) < 0.02  # B は年ごとに約20%
    ms, ls = ex.training_labels(y, "sign", 0.1, yrs)
    assert ms.all() and ls.sum() == (y > 0).sum()
