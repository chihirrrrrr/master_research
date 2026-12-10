"""S&P500のリターン(日次・5日・10日・20日)の性質を調べる(記述的な分析 A1〜A6)。予測モデルは使わない。

使い方(リポジトリのルートから):
    python -m src.analysis.return_distribution [--out results/analysis/return_distribution.md] [--fig results/figures]

入力: data/interim/market_base.parquet(S&P500の終値)、data/processed/market_features.parquet(VIX など。局面分け用)
出力: 表(Markdown)と図(PNG)。単位は % (リターン) 。

  A1 基本統計・ヒストグラム・QQ : 平均、標準偏差、歪度、尖度、分位点、正規分布との比較
  A2 年別の分布                 : 年ごとの平均・標準偏差・上昇の割合
  A3 局面別の分布               : t 時点の VIX の水準別に、その先のリターン分布。混合分布のあてはめ
  A4 上昇・下落の局面の長さ     : ドローダウン、連続上昇・下落の日数、200日移動平均の上下
  A5 時間的な性質               : 自己相関(リターンと絶対値)、前日の動き後の分布、曜日・月
  A6 累積リターンの重なり       : 独立な観測数、分散比

h日リターン = 終値(t+h) / 終値(t) − 1 (t の終値から h 営業日先)。記述的な分析なので、確認期間を含む全期間を使う。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from src.analysis._md import table

ROOT = Path(__file__).resolve().parents[2]
HORIZONS = (1, 5, 10, 20)
VIX_BINS = [0, 15, 20, 30, np.inf]
VIX_LABELS = ["VIX<15", "15≦VIX<20", "20≦VIX<30", "VIX≧30"]


def load() -> pd.DataFrame:
    base = pd.read_parquet(ROOT / "data" / "interim" / "market_base.parquet")[["date", "spx_close"]]
    feat = pd.read_parquet(ROOT / "data" / "processed" / "market_features.parquet")[["date", "vix_level"]]
    return base.merge(feat, on="date", how="left").sort_values("date").set_index("date")


def forward_returns(close: pd.Series, horizons=HORIZONS) -> pd.DataFrame:
    """行 t に、t の終値から h 営業日先までの累積リターン(%)。末尾の h 行は欠損。"""
    return pd.DataFrame({f"{h}日": (close.shift(-h) / close - 1) * 100 for h in horizons})


def daily_returns(close: pd.Series) -> pd.Series:
    """行 t の日次リターン(%)= 前日終値 → 当日終値。"""
    return close.pct_change() * 100


# ---------------------------------------------------------------- A1
def a1_describe(fr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in fr:
        x = fr[c].dropna()
        z = (x - x.mean()) / x.std()
        rows.append({"期間": c, "日数": len(x), "平均": x.mean(), "中央値": x.median(), "標準偏差": x.std(),
                     "歪度": x.skew(), "超過尖度": x.kurt(), "最小": x.min(), "1%点": x.quantile(.01), "5%点": x.quantile(.05),
                     "25%点": x.quantile(.25), "75%点": x.quantile(.75), "95%点": x.quantile(.95), "99%点": x.quantile(.99),
                     "最大": x.max(), "上昇の割合": float((x > 0).mean()),
                     "±2σ超の割合": float((z.abs() > 2).mean()), "±3σ超の割合": float((z.abs() > 3).mean()),
                     "JB検定p": float(stats.jarque_bera(x).pvalue)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A2
def a2_by_year(fr: pd.DataFrame) -> dict:
    g = fr.groupby(fr.index.year)
    return {"平均(%)": g.mean(), "標準偏差(%)": g.std(), "上昇の割合": g.agg(lambda s: (s.dropna() > 0).mean())}


# ---------------------------------------------------------------- A3
def a3_regimes(fr: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    reg = pd.cut(vix, VIX_BINS, labels=VIX_LABELS, right=False)
    rows = []
    for lab in VIX_LABELS:
        for c in fr:
            x = fr.loc[reg == lab, c].dropna()
            if len(x) >= 20:
                rows.append({"局面(t のVIX)": lab, "期間": c, "日数": len(x), "平均": x.mean(), "標準偏差": x.std(),
                             "上昇の割合": float((x > 0).mean()), "5%点": x.quantile(.05), "95%点": x.quantile(.95)})
    return pd.DataFrame(rows)


def a3_vix_share(vix: pd.Series) -> pd.DataFrame:
    reg = pd.cut(vix.dropna(), VIX_BINS, labels=VIX_LABELS, right=False)
    return reg.value_counts().reindex(VIX_LABELS).rename("日数").to_frame().assign(割合=lambda d: d["日数"] / d["日数"].sum())


def a3_mixture(x: pd.Series, ks=(1, 2, 3), seed=0) -> tuple:
    """混合正規分布を1〜3成分であてはめる。BICが小さいほど良い。k=2 の各成分も返す。"""
    v = x.dropna().to_numpy().reshape(-1, 1)
    fits = {k: GaussianMixture(k, n_init=5, random_state=seed).fit(v) for k in ks}
    bic = pd.DataFrame({"成分数": list(ks), "BIC": [fits[k].bic(v) for k in ks]})
    g = fits[2] if 2 in fits else fits[ks[-1]]
    order = np.argsort(g.covariances_.ravel())
    comp = pd.DataFrame({"成分": ["静か(標準偏差が小さい)", "荒れ(標準偏差が大きい)"][:len(order)],
                         "割合": g.weights_[order], "平均": g.means_.ravel()[order], "標準偏差": np.sqrt(g.covariances_.ravel()[order])})
    return bic, comp, fits


# ---------------------------------------------------------------- A4
def a4_drawdown_share(close: pd.Series) -> pd.DataFrame:
    dd = close / close.cummax() - 1
    return pd.DataFrame({"深さ": ["−5%以下", "−10%以下", "−20%以下"],
                         "日数": [int((dd <= -t).sum()) for t in (.05, .10, .20)],
                         "割合": [float((dd <= -t).mean()) for t in (.05, .10, .20)]}), dd


def a4_episodes(close: pd.Series, top: int = 6) -> pd.DataFrame:
    """高値から次の高値更新までを1エピソードとして、深さの大きい順に並べる。"""
    peak_val, peak_date, rows = close.iloc[0], close.index[0], []
    trough_val, trough_date = peak_val, peak_date
    for d, v in close.items():
        if v >= peak_val:
            if trough_val < peak_val:
                rows.append((peak_date, trough_date, d, trough_val / peak_val - 1))
            peak_val, peak_date, trough_val, trough_date = v, d, v, d
        elif v < trough_val:
            trough_val, trough_date = v, d
    if trough_val < peak_val:
        rows.append((peak_date, trough_date, None, trough_val / peak_val - 1))
    df = pd.DataFrame(rows, columns=["高値の日", "底の日", "回復の日", "最大下落率"])
    df["高値→底(営業日)"] = [int(close.index.get_loc(b) - close.index.get_loc(a)) for a, b in zip(df["高値の日"], df["底の日"])]
    df["底→回復(営業日)"] = [str(close.index.get_loc(r) - close.index.get_loc(b)) if not pd.isna(r) else "未回復"
                       for b, r in zip(df["底の日"], df["回復の日"])]
    return df.sort_values("最大下落率").head(top).reset_index(drop=True)


def a4_streaks(r: pd.Series, maxlen: int = 8) -> pd.DataFrame:
    """連続して上昇(下落)した日数の分布。独立な 61% のコイン投げなら、長さ k の連続の割合は p^(k-1)(1-p)。"""
    up = (r.dropna() > 0).to_numpy()
    p = up.mean()
    rows, longest = [], {}
    for name, val, prob in (("上昇", True, p), ("下落", False, 1 - p)):
        runs, n = [], 0
        for u in up:
            if u == val:
                n += 1
            elif n:
                runs.append(n)
                n = 0
        if n:
            runs.append(n)
        runs = np.array(runs)
        longest[name] = runs.max()
        for k in range(1, maxlen + 1):
            obs = float((runs >= maxlen).mean()) if k == maxlen else float((runs == k).mean())
            exp = prob ** (maxlen - 1) if k == maxlen else prob ** (k - 1) * (1 - prob)
            rows.append({"方向": name, "連続日数": f"{k}日以上" if k == maxlen else f"{k}日", "割合(実際)": obs, "割合(独立なら)": exp})
    out = pd.DataFrame(rows)
    out.attrs["longest"] = {name: int(max_len) for name, max_len in longest.items()}
    return out


def a4_ma200(close: pd.Series, fr: pd.DataFrame) -> pd.DataFrame:
    above = (close > close.rolling(200).mean()).where(close.rolling(200).mean().notna())
    rows = []
    for lab, mask in (("200日平均より上", above == True), ("200日平均より下", above == False)):  # noqa: E712
        for c in fr:
            x = fr.loc[mask, c].dropna()
            rows.append({"状態(t)": lab, "期間": c, "日数": len(x), "平均": x.mean(), "標準偏差": x.std(), "上昇の割合": float((x > 0).mean())})
    return pd.DataFrame(rows), float(above.dropna().mean())


# ---------------------------------------------------------------- A5
def a5_acf(r: pd.Series, nlags: int = 10) -> pd.DataFrame:
    x = r.dropna()
    n = len(x)
    out = pd.DataFrame({"ラグ": range(1, nlags + 1),
                        "リターン": acf(x, nlags=nlags)[1:], "|リターン|": acf(x.abs(), nlags=nlags)[1:],
                        "リターン²": acf(x ** 2, nlags=nlags)[1:]})
    out.attrs["band"] = 1.96 / np.sqrt(n)
    out.attrs["ljung_p"] = {k: float(acorr_ljungbox(v, lags=[nlags]).iloc[0]["lb_pvalue"])
                            for k, v in (("リターン", x), ("|リターン|", x.abs()))}
    return out


def a5_after_moves(r: pd.Series) -> pd.DataFrame:
    """前日(または直近数日)の動きの後の、翌日リターンの分布。"""
    r = r.dropna()
    nxt = r.shift(-1)
    up, down = r > 0, r < 0
    up3 = up & up.shift(1, fill_value=False) & up.shift(2, fill_value=False)
    down3 = down & down.shift(1, fill_value=False) & down.shift(2, fill_value=False)
    rows = []
    for lab, m in (("すべての日", pd.Series(True, index=r.index)), ("前日が上昇", up), ("前日が下落", down),
                   ("3日連続上昇のあと", up3), ("3日連続下落のあと", down3), ("前日が−2%以下", r <= -2), ("前日が+2%以上", r >= 2)):
        x = nxt[m].dropna()
        rows.append({"条件": lab, "日数": len(x), "翌日の平均(%)": x.mean(), "翌日の上昇の割合": float((x > 0).mean()), "翌日の標準偏差(%)": x.std()})
    return pd.DataFrame(rows)


def a5_calendar(r: pd.Series) -> tuple:
    x = r.dropna()
    wd = x.groupby(x.index.dayofweek).agg(["count", "mean", lambda s: (s > 0).mean(), "std"])
    wd.columns = ["日数", "平均(%)", "上昇の割合", "標準偏差(%)"]
    wd.index = ["月", "火", "水", "木", "金"][:len(wd)]
    mo = x.groupby(x.index.month).agg(["count", "mean", lambda s: (s > 0).mean(), "std"])
    mo.columns = ["日数", "平均(%)", "上昇の割合", "標準偏差(%)"]
    mo.index = [f"{m}月" for m in mo.index]
    return wd, mo


# ---------------------------------------------------------------- A6
def a6_overlap(close: pd.Series, horizons=(5, 10, 20)) -> pd.DataFrame:
    r1 = close.pct_change().dropna()
    var1 = r1.var()
    rows = []
    for h in horizons:
        cum = (close.shift(-h) / close - 1).dropna()                    # 重なりあり(毎日)
        non = (close.iloc[::h].shift(-1) / close.iloc[::h] - 1).dropna()  # 重ならない(h日ごと)
        rows.append({"期間": f"{h}日", "重なりありの日数": len(cum), "重ならない窓の数": len(non),
                     "1日後の自己相関(重なりあり)": float(cum.autocorr(1)), "(重なりだけで出る値 (h−1)/h)": (h - 1) / h,
                     "次の窓との相関(重ならない)": float(non.autocorr(1)),
                     "分散比 VR(重なりあり)": float(cum.var() / (h * var1)), "分散比 VR(重ならない)": float(non.var() / (h * var1))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def _setup_font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def make_figures(close, fr, r, vix, fig_dir: Path, fits) -> list:
    plt = _setup_font()
    fig_dir.mkdir(parents=True, exist_ok=True)
    files = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=130)
        plt.close(fig)
        files.append(name)

    # 1 ヒストグラム(正規分布を重ねる)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, c in zip(axes.ravel(), fr):
        x = fr[c].dropna()
        ax.hist(x, bins=80, density=True, color="#4C78A8", alpha=.8)
        g = np.linspace(x.min(), x.max(), 300)
        ax.plot(g, stats.norm.pdf(g, x.mean(), x.std()), color="#E45756", lw=1.5, label="正規分布")
        ax.axvline(0, color="k", lw=.8)
        ax.set_title(f"{c}リターン(%)  歪度 {x.skew():.2f} / 超過尖度 {x.kurt():.1f}")
        ax.legend()
    save(fig, "fig_hist_horizons.png")

    # 2 QQ
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, c in zip(axes.ravel(), fr):
        stats.probplot(fr[c].dropna(), dist="norm", plot=ax)
        ax.set_title(f"{c}リターン: 正規分布とのQQ")
    save(fig, "fig_qq_horizons.png")

    # 3 年別の箱ひげ(5日)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    yrs = sorted(fr.index.year.unique())
    ax.boxplot([fr.loc[fr.index.year == y, "5日"].dropna() for y in yrs], tick_labels=yrs, showfliers=True, flierprops={"markersize": 2})
    ax.axhline(0, color="k", lw=.8)
    ax.set_title("5日リターン(%)の年別の分布")
    save(fig, "fig_by_year_box.png")

    # 4 VIX 水準別の5日リターンの分布
    reg = pd.cut(vix, VIX_BINS, labels=VIX_LABELS, right=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    for lab, col in zip(VIX_LABELS, ["#54A24B", "#4C78A8", "#F58518", "#E45756"]):
        x = fr.loc[reg == lab, "5日"].dropna()
        if len(x) > 20:
            ax.hist(x, bins=np.linspace(-20, 20, 81), density=True, histtype="step", lw=1.8, color=col, label=f"{lab} (n={len(x)})")
    ax.axvline(0, color="k", lw=.8)
    ax.set_title("t のVIXの水準別: 5日リターン(%)の分布")
    ax.legend()
    save(fig, "fig_regime_density.png")

    # 5 日次リターンと混合分布
    x = r.dropna()
    g = np.linspace(x.min(), x.max(), 600)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(x, bins=120, density=True, color="#4C78A8", alpha=.6, label="日次リターン")
    ax.plot(g, stats.norm.pdf(g, x.mean(), x.std()), color="#E45756", lw=1.5, label="正規分布(1成分)")
    gm = fits[2]
    ax.plot(g, np.exp(gm.score_samples(g.reshape(-1, 1))), color="#54A24B", lw=1.8, label="混合正規分布(2成分)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2)
    ax.set_title("日次リターン(%): 対数目盛(裾を見る)")
    ax.legend()
    save(fig, "fig_mixture_daily.png")

    # 6 価格とドローダウン
    dd = close / close.cummax() - 1
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(close.index, close, color="#4C78A8", lw=1)
    a1.plot(close.index, close.rolling(200).mean(), color="#F58518", lw=1, label="200日平均")
    a1.set_yscale("log")
    a1.set_title("S&P500 の終値(対数目盛)")
    a1.legend()
    a2.fill_between(dd.index, dd * 100, 0, color="#E45756", alpha=.7)
    a2.set_title("高値からの下落率(%)")
    save(fig, "fig_drawdown.png")

    # 7 自己相関
    a = a5_acf(r, 20)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, col in zip(axes, ["リターン", "|リターン|"]):
        ax.bar(a["ラグ"], a[col], color="#4C78A8")
        b = a.attrs["band"]
        ax.axhline(b, color="#E45756", ls="--", lw=1)
        ax.axhline(-b, color="#E45756", ls="--", lw=1)
        ax.set_title(f"{col}の自己相関(破線は偶然の範囲 ±{b:.3f})")
        ax.set_xlabel("ラグ(日)")
    save(fig, "fig_acf.png")

    # 8 曜日・月
    wd, mo = a5_calendar(r)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(wd.index, wd["上昇の割合"], color="#4C78A8")
    axes[0].axhline(float((r.dropna() > 0).mean()), color="k", lw=.8)
    axes[0].set_ylim(.4, .65)
    axes[0].set_title("曜日別: 上昇の割合(線は全体)")
    axes[1].bar(mo.index, mo["平均(%)"], color="#4C78A8")
    axes[1].axhline(0, color="k", lw=.8)
    axes[1].set_title("月別: 日次リターンの平均(%)")
    save(fig, "fig_weekday_month.png")
    return files


# ---------------------------------------------------------------- まとめ
def fmt(df: pd.DataFrame, nd: int = 3, pct_cols=(), index: bool = False) -> str:
    d = df.copy()
    for c in d.columns:
        if c in pct_cols:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
        elif d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    return table(d, index=index)


def build(fig_dir=None) -> dict:
    """全部の表(Markdown)を作って返す。fig_dir を渡すと図も保存する。"""
    d = load()
    close, vix = d["spx_close"], d["vix_level"]
    fr, r = forward_returns(close), daily_returns(close)
    out = {"n_days": int(len(close)), "first": str(close.index.min().date()), "last": str(close.index.max().date())}
    a1 = a1_describe(fr)
    out["a1_main"] = fmt(a1[["期間", "日数", "平均", "中央値", "標準偏差", "歪度", "超過尖度", "上昇の割合"]], 2, pct_cols=["上昇の割合"])
    out["a1_quant"] = fmt(a1[["期間", "最小", "1%点", "5%点", "25%点", "75%点", "95%点", "99%点", "最大"]], 2)
    out["a1_tail"] = fmt(a1[["期間", "±2σ超の割合", "±3σ超の割合", "JB検定p"]].assign(
        **{"正規なら±2σ超": 2 * (1 - stats.norm.cdf(2)), "正規なら±3σ超": 2 * (1 - stats.norm.cdf(3))}),
        4, pct_cols=["±2σ超の割合", "±3σ超の割合", "正規なら±2σ超", "正規なら±3σ超"])
    y = a2_by_year(fr)
    out["a2_mean"] = fmt(y["平均(%)"].round(2).rename_axis("年"), 2, index=True)
    out["a2_sd"] = fmt(y["標準偏差(%)"].round(2).rename_axis("年"), 2, index=True)
    out["a2_up"] = fmt(y["上昇の割合"].rename_axis("年"), 3, pct_cols=list(y["上昇の割合"].columns), index=True)
    out["a3_share"] = fmt(a3_vix_share(vix).rename_axis("局面(t のVIX)"), 3, pct_cols=["割合"], index=True)
    out["a3_regime"] = fmt(a3_regimes(fr, vix), 2, pct_cols=["上昇の割合"])
    bic_d, comp_d, fits = a3_mixture(r)
    bic_20, comp_20, _ = a3_mixture(fr["20日"])
    out["a3_bic_daily"], out["a3_comp_daily"] = fmt(bic_d, 1), fmt(comp_d, 3, pct_cols=["割合"])
    out["a3_bic_20"], out["a3_comp_20"] = fmt(bic_20, 1), fmt(comp_20, 3, pct_cols=["割合"])
    share, dd = a4_drawdown_share(close)
    out["a4_dd_share"] = fmt(share, 3, pct_cols=["割合"])
    ep = a4_episodes(close)
    out["a4_episodes"] = fmt(ep.assign(**{"高値の日": ep["高値の日"].dt.date.astype(str), "底の日": ep["底の日"].dt.date.astype(str),
                                          "回復の日": [str(x.date()) if not pd.isna(x) else "未回復" for x in ep["回復の日"]],
                                          "最大下落率": ep["最大下落率"].map("{:.1%}".format)}).fillna(""), 2)
    st = a4_streaks(r)
    out["a4_streaks"] = fmt(st, 3, pct_cols=["割合(実際)", "割合(独立なら)"])
    out["a4_longest"] = st.attrs["longest"]
    ma, share_above = a4_ma200(close, fr)
    out["a4_ma"], out["a4_share_above"] = fmt(ma, 2, pct_cols=["上昇の割合"]), share_above
    ac = a5_acf(r, 10)
    out["a5_acf"] = fmt(ac, 3)
    out["a5_band"], out["a5_ljung"] = ac.attrs["band"], ac.attrs["ljung_p"]
    out["a5_after"] = fmt(a5_after_moves(r), 3, pct_cols=["翌日の上昇の割合"])
    wd, mo = a5_calendar(r)
    out["a5_weekday"] = fmt(wd.rename_axis("曜日"), 3, pct_cols=["上昇の割合"], index=True)
    out["a5_month"] = fmt(mo.rename_axis("月"), 3, pct_cols=["上昇の割合"], index=True)
    out["a6"] = fmt(a6_overlap(close), 3)
    if fig_dir is not None:
        out["figures"] = make_figures(close, fr, r, vix, Path(fig_dir), fits)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/analysis/return_distribution.md")
    ap.add_argument("--fig", default="results/figures")
    a = ap.parse_args()
    o = build(Path(a.fig))
    parts = [f"# S&P500 リターンの性質(記述的な分析)\n\n期間 {o['first']}〜{o['last']}、{o['n_days']:,} 営業日。リターンの単位は %。"]
    titles = {"a1_main": "A1 基本統計", "a1_quant": "A1 分位点", "a1_tail": "A1 裾の重さ", "a2_mean": "A2 年別の平均(%)",
              "a2_sd": "A2 年別の標準偏差(%)", "a2_up": "A2 年別の上昇の割合", "a3_share": "A3 VIX水準別の日数",
              "a3_regime": "A3 VIX水準別の分布", "a3_bic_daily": "A3 混合分布(日次): BIC", "a3_comp_daily": "A3 混合分布(日次): 2成分",
              "a3_bic_20": "A3 混合分布(20日): BIC", "a3_comp_20": "A3 混合分布(20日): 2成分", "a4_dd_share": "A4 ドローダウン",
              "a4_episodes": "A4 大きな下落のエピソード", "a4_streaks": "A4 連続上昇・下落", "a4_ma": "A4 200日平均の上下",
              "a5_acf": "A5 自己相関", "a5_after": "A5 前日の動きの後", "a5_weekday": "A5 曜日別", "a5_month": "A5 月別", "a6": "A6 累積リターンの重なり"}
    for k, t in titles.items():
        parts.append(f"## {t}\n\n{o[k]}")
    parts.append(f"## その他\n\n- 200日平均より上にいた日の割合: {o['a4_share_above']:.1%}\n- 自己相関の偶然の範囲: ±{o['a5_band']:.3f}\n"
                 f"- 連続上昇・下落の最長(日): {o['a4_longest']}\n"
                 f"- Ljung-Box(ラグ10)のp値: " + ", ".join(f"{k} {v:.1e}" for k, v in o["a5_ljung"].items()) + f"\n- 図: {', '.join(o['figures'])}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print("保存:", a.out, "/ 図:", a.fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
