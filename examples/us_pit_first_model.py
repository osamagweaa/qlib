"""First model on the US point-in-time dataset (scripts/data_collector/pit_us).

Two runs, so the result is interpretable rather than just a number:

  baseline : Alpha158 price/volume features only
  +pit     : Alpha158 plus 16 fundamental factors built from the point-in-time
             database — profitability (ROE, ROA, margins), leverage, cash
             generation, value (book yield), investment (R&D intensity),
             growth, and working-capital efficiency

If the PIT features add nothing, that is worth knowing before building more
on them. Both runs share the model, the split, and the universe, so the
difference is attributable to the added features.

Split is strictly temporal, and the test window is never touched during
training or model selection.

Usage
-----
    python examples/us_pit_first_model.py \
        --provider_uri ~/.qlib/qlib_data/us_data

``provider_uri`` must contain both a price dataset (``scripts/get_data.py
qlib_data --region us``) and the PIT tree (``scripts/data_collector/pit_us``,
copied to ``<provider_uri>/financial``) — see
``scripts/data_collector/pit_us/README.md``.

Recorded result (591-symbol universe, train 2010-2016, valid 2017-2018,
test 2019-01-01..2020-11-06 — the last date the prepared US price dataset
covers). Verified reproducible each pass: two independent runs with a fixed
seed and ``deterministic=True`` produced byte-identical output.

11-factor pass (superseded by the 16-factor result below, kept for the
comparison that follows it):

                    ic       ric    icir      ann   sharpe       dd
    baseline  +0.00639  +0.00960  +0.671  +0.25591  +0.986  -0.36307
    +pit      +0.00664  +0.00881  +0.714  +0.22192  +0.941  -0.37192

16-factor pass (adds BOOKYIELD, GROSSMARGIN, RNDINTENSITY, FCFYIELD,
ARTURNOVER — value, cost structure, investment, and working-capital
factors the first 11 didn't cover):

                    ic       ric    icir      ann50   sharpe50    dd50   ann150  sharpe150   dd150
    baseline  +0.00639  +0.00960  +0.671  +0.25591    +0.986  -0.363  +0.16752    +0.881  -0.282
    +pit      +0.00517  +0.00861  +0.551  +0.21836    +0.847  -0.381  +0.17721    +0.964  -0.273

Two findings, and neither is the one a first read suggests:

1. Broadening the factor set made things *worse*, not better. Going from 11
   to 16 fundamentals dropped raw ICIR from 0.714 to 0.551 and Rank ICIR
   from 1.039 to 0.997 (see the 11-factor table above) — more features did
   not buy more signal on a fixed-size dataset, and two of the five new
   factors have the weakest coverage in the set (GROSSMARGIN 52%,
   RNDINTENSITY 44%). The natural reading is added noise, not added
   information — worth remembering before reaching for "add more factors"
   as a strategy.

2. Widening the portfolio from top-50 to top-150 changes which arm wins.
   At top-50, baseline beats +pit on every measure (ann 25.6% vs 21.8%,
   Sharpe 0.99 vs 0.85). At top-150, +pit modestly beats baseline (ann
   17.7% vs 16.8%, Sharpe 0.96 vs 0.88, better drawdown too) — consistent
   with the standing hypothesis that the fundamentals sharpen the middle of
   the ranking, which a top-50/bottom-50 split never touches. It is *not*
   a clean win: baseline's top-50 Sharpe (0.99) is still the best single
   number in the whole table. What this shows is a pattern worth re-testing
   with more data, not a result to act on.

On one 468-day test window, an effect that reverses sign depending on
portfolio width and gets weaker as the factor set grows is exactly what
noise looks like. This does not support a claim that these fundamentals
help a cross-sectional model, and it doesn't rule it out either. What both
passes show, reliably, is that neither the specific factor set nor the
specific portfolio construction tried here produces a result strong enough
to survive being tested two different ways — which is the point of testing
it two different ways.

Reaching a number worth trusting at all took two corrections, both left in
the code because they are easy to reproduce by accident:

1. Alpha158 applies no feature normalisation by default. Checked directly
   against this dataset (591 symbols, 2015-2016): median ROE across all
   symbol-days is 0.035, but the max is 538; median earnings yield is 0.15,
   max 18,778,660; median leverage is 0.61, max 3,363. Companies with
   near-zero book equity or assets produce ratios in those ranges —
   arithmetically correct, statistically toxic to a tree model's splits,
   since a handful of extreme rows can dominate where a tree chooses to
   cut. ``RobustZScoreNorm`` (median/MAD rather than mean/std) with
   ``clip_outlier`` is the fix; see ``build_handler`` below. (This
   normalisation requirement is a property of the raw fundamentals data,
   not of the model comparison, so it doesn't carry the same "verify with a
   seed" caveat as point 2 — the outlier values above are exact and
   reproducible from the data alone.)
2. An early draft left LightGBM's seed unset. That run's Rank IC delta had a
   different *sign* than the seeded run above — not evidence of anything
   about the features, just evidence that an unseeded comparison between two
   models proves nothing. See the ``seed=0, ..., deterministic=True`` note
   on ``LGB_KWARGS`` below.

Separately, recent MLflow refuses qlib's default filesystem tracking backend
(``MlflowException: The filesystem tracking backend ... is in maintenance
mode``) — no qlib code involved, LightGBM's own metric logging hits it. Run
with ``MLFLOW_ALLOW_FILE_STORE=true`` set, or point ``qlib.workflow`` at a
database URI instead.

Known caveats, in order of how much they should discount the result above:

- Single test regime (Jan 2019 - Nov 2020, COVID crash and recovery
  included) and no repeated resampling. One number from one window is not
  strong evidence either way, which is the whole point of the result above.
- No transaction costs anywhere in this script. Real trading would erode
  every return figure shown.
- LightGBM's ``feature_name()`` returns synthetic ``Column_N`` labels here
  rather than the names passed to the data loader, so per-factor importance
  is not currently recoverable from this script — with 16 candidate
  fundamentals now in play, and finding #1 above suggesting some of them
  are actively hurting, this is a real gap: there's no way from here to
  tell which of the 16 to keep and which to drop.
- The prepared US price dataset ends 2020-11-10. This is a research-window
  result, not a claim about current markets, and every finding above needs
  re-testing once real 2021+ data exists before it means anything about
  how these features behave outside one COVID-shaped year.

Not yet tried: an IC-weighted portfolio (weight by rank rather than an
in/out cutoff), which would use the entire ranking the way Rank IC itself
does rather than approximating it with a top/bottom-k split; and per-factor
ablation, to find out which of the 16 fundamentals is responsible for
finding #1 rather than treating them as one block. Both are more useful
next steps than testing a third portfolio width or a fourth factor
combination on data that ends in 2020.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import qlib
from qlib.constant import REG_US
from qlib.contrib.data.handler import Alpha158
from qlib.contrib.model.gbdt import LGBModel
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP

TRAIN = ("2010-01-01", "2016-12-31")
VALID = ("2017-01-01", "2018-12-31")
TEST = ("2019-01-01", "2020-11-06")

# Fundamental factors from the PIT database. All are ratios or yields —
# scale-free, so they are comparable across companies in a cross-sectional
# model. Raw dollar amounts would just proxy for market cap.
#
# The last five (BOOKYIELD through ARTURNOVER) were added in a second pass,
# once the "wash" result below made clear that 11 margin/leverage-style
# factors weren't enough to draw any conclusion from. They cover factor
# families the first set didn't touch at all: value relative to market
# price (BOOKYIELD — the first factor here actually using $close together
# with a fundamental, rather than only ratios of fundamentals to each
# other), cost structure (GROSSMARGIN), investment (RNDINTENSITY), cash
# conversion net of capex (FCFYIELD), and working-capital efficiency
# (ARTURNOVER).
#
# Coverage on the 633-symbol universe: GROSSMARGIN 52%, RNDINTENSITY 44% —
# both genuinely sector-limited (a bank has no R&D line item to report),
# not a collection bug. `RobustZScoreNorm` runs before `Fillna(0)` in
# build_handler, so a missing value is imputed as the population median
# *after* normalisation, not as a raw zero — a non-disclosing bank reads
# as "average gross margin" for that factor, not "zero gross margin".
# Defensible, but worth being explicit about: it was already happening
# silently for REVGROWTH's 17% coverage in the first pass.
PIT_FIELDS = [
    "P($$netincome_q)/P($$equity_q)",  # ROE
    "P($$netincome_q)/P($$assets_q)",  # ROA
    "P($$netincome_q)/P($$revenue_q)",  # net margin
    "P($$opincome_q)/P($$revenue_q)",  # operating margin
    "P($$liabilities_q)/P($$assets_q)",  # leverage
    "P($$revenue_q)/P($$assets_q)",  # asset turnover
    "P($$cashflowops_q)/P($$assets_q)",  # cash generation
    "P($$eps_q)/$close",  # earnings yield
    "P($$equity_q)/P($$assets_q)",  # equity ratio
    # Growth: this quarter vs ~4 quarters ago (252 trading days).
    "P($$revenue_q)/Ref(P($$revenue_q), 252) - 1",
    "P($$netincome_q)/Ref(P($$netincome_q), 252) - 1",
    # Second pass: value, cost structure, investment, cash, efficiency.
    "P($$equity_q)/(P($$shares_q)*$close)",  # book yield (inverse P/B)
    "P($$grossprofit_q)/P($$revenue_q)",  # gross margin
    "P($$randd_q)/P($$revenue_q)",  # R&D intensity
    "(P($$cashflowops_q)-P($$capex_q))/P($$assets_q)",  # FCF yield
    "P($$revenue_q)/P($$receivables_q)",  # receivables turnover
]
PIT_NAMES = [
    "ROE", "ROA", "NETMARGIN", "OPMARGIN", "LEVERAGE", "ASSETTURN",
    "CASHGEN", "EARNYIELD", "EQUITYRATIO", "REVGROWTH", "NIGROWTH",
    "BOOKYIELD", "GROSSMARGIN", "RNDINTENSITY", "FCFYIELD", "ARTURNOVER",
]

LGB_KWARGS = dict(
    loss="mse", colsample_bytree=0.8879, learning_rate=0.05, subsample=0.8789,
    lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210,
    num_threads=8, early_stopping_rounds=50, num_boost_round=500,
    # seed/bagging_seed/feature_fraction_seed/deterministic are ordinary
    # LightGBM params, passed straight through by LGBModel.__init__ (see
    # qlib/contrib/model/gbdt.py). An early unseeded draft of this script
    # gave a Rank IC delta of a different sign than a later seeded run —
    # unsurprising once noticed (no seed means a fresh random one each
    # time), but a reminder that "the model favours PIT features" is not a
    # claim to make from a single run. `deterministic=True` is LightGBM's
    # documented safeguard against multi-threaded reduction-order variance
    # on top of the fixed seed; with both set, two independent runs of this
    # script produced byte-identical output.
    seed=0, bagging_seed=0, feature_fraction_seed=0, deterministic=True,
)


def pit_universe() -> list:
    """Symbols with both price history and PIT fundamentals.

    Neither dataset alone is enough: Alpha158 needs price history, and the
    PIT factors above are undefined without a matching financial/<symbol>
    tree. Built from what's actually on disk rather than a fixed list, so
    the script runs against any provider_uri that has both.
    """
    from qlib.config import C

    fin_dir = C.dpm.get_data_uri() / "financial"
    if not fin_dir.exists():
        raise FileNotFoundError(
            f"No PIT data at {fin_dir}. Copy scripts/data_collector/pit_us "
            "output there first — see scripts/data_collector/pit_us/README.md."
        )
    pit_symbols = {p.name.upper() for p in fin_dir.iterdir() if p.is_dir()}
    price_symbols = {s.upper() for s in D.list_instruments(D.instruments("all"), as_list=True)}
    universe = sorted(pit_symbols & price_symbols)
    if not universe:
        raise ValueError("No overlap between price and PIT symbols under provider_uri.")
    return universe


class Alpha158WithPIT(Alpha158):
    """Alpha158 plus the point-in-time fundamental factors.

    Subclassing rather than rebuilding the data_loader keeps Alpha158's own
    normalisation and label config, so the only difference between the two
    runs is the extra feature columns.
    """

    def get_feature_config(self):
        fields, names = super().get_feature_config()
        return fields + PIT_FIELDS, names + PIT_NAMES


def build_handler(universe: list, with_pit: bool):
    """Alpha158, optionally extended with the PIT fundamental factors.

    Alpha158 applies no feature normalisation by default. That is survivable
    for price-derived features, which are already bounded ratios, but not for
    fundamentals: a company with near-zero book equity produces an ROE in the
    hundreds, and an earnings yield six orders of magnitude off. Those values
    are arithmetically correct and statistically useless — they dominate tree
    splits without carrying information. RobustZScoreNorm uses median/MAD
    rather than mean/std, so the fit is not dragged by the tails, and
    clip_outlier clips what remains. Applied whether or not PIT features are
    present, so the comparison stays attributable to the features themselves.
    """
    cls = Alpha158WithPIT if with_pit else Alpha158
    processors = [
        {
            "class": "RobustZScoreNorm",
            "module_path": "qlib.data.dataset.processor",
            "kwargs": {
                "fields_group": "feature",
                "clip_outlier": True,
                "fit_start_time": TRAIN[0],
                "fit_end_time": TRAIN[1],
            },
        },
        {
            "class": "Fillna",
            "module_path": "qlib.data.dataset.processor",
            "kwargs": {"fields_group": "feature"},
        },
    ]
    return cls(
        instruments=universe,
        start_time=TRAIN[0],
        end_time=TEST[1],
        fit_start_time=TRAIN[0],
        fit_end_time=TRAIN[1],
        infer_processors=processors,
    )


def _flatten(label: pd.DataFrame) -> pd.DataFrame:
    """dataset.prepare returns a 2-level column index; predictions have one."""
    out = label.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.droplevel(0)
    return out


def evaluate(pred: pd.DataFrame, label: pd.DataFrame, tag: str) -> dict:
    """Report IC and rank IC on the held-out test window."""
    joined = pred.join(_flatten(label), how="inner").dropna()
    joined.columns = ["score", "label"]
    by_day = joined.groupby(level="datetime")

    ic = by_day.apply(lambda g: g["score"].corr(g["label"]))
    ric = by_day.apply(lambda g: g["score"].corr(g["label"], method="spearman"))
    ic, ric = ic.dropna(), ric.dropna()

    print(f"\n--- {tag}: signal quality on TEST ({TEST[0]} .. {TEST[1]}) ---")
    print(f"  observations   : {len(joined):,} stock-days over {len(ic)} days")
    print(f"  IC (mean)      : {ic.mean():+.5f}")
    print(f"  ICIR           : {ic.mean() / ic.std() * np.sqrt(252):+.3f}")
    print(f"  Rank IC (mean) : {ric.mean():+.5f}")
    print(f"  Rank ICIR      : {ric.mean() / ric.std() * np.sqrt(252):+.3f}")
    print(f"  IC > 0 on      : {(ic > 0).mean():.1%} of days")
    return {"ic": ic.mean(), "ric": ric.mean(), "icir": ic.mean() / ic.std() * np.sqrt(252)}


def long_short_return(pred: pd.DataFrame, label: pd.DataFrame, k: int = 50) -> pd.Series:
    """Daily return of an equal-weight top-k minus bottom-k portfolio.

    Deliberately crude — no costs, no constraints. It answers "is there
    anything here at all", not "what would this earn". k=150 on a 591-name
    universe trades roughly the top/bottom half; unlike k=50 it leaves only
    a thin middle excluded, so it is a genuinely different test of whether
    Rank IC gains (which score every name) translate into a tradeable
    portfolio, not just a smaller version of the same one.
    """
    joined = pred.join(_flatten(label), how="inner").dropna()
    joined.columns = ["score", "label"]

    def one_day(g):
        if len(g) < 2 * k:
            return np.nan
        s = g.sort_values("score", ascending=False)
        return s["label"].head(k).mean() - s["label"].tail(k).mean()

    return joined.groupby(level="datetime").apply(one_day).dropna()


def _portfolio_stats(daily: pd.Series) -> dict:
    ann = daily.mean() * 252
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0
    cum = (1 + daily).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return {"ann": ann, "sharpe": sharpe, "dd": dd, "cum": cum.iloc[-1] - 1}


def run(universe: list, with_pit: bool) -> dict:
    tag = "+pit" if with_pit else "baseline"
    print(f"\n{'=' * 70}\nRUN: {tag}\n{'=' * 70}")

    handler = build_handler(universe, with_pit)
    dataset = DatasetH(handler, segments={"train": TRAIN, "valid": VALID, "test": TEST})

    df_train = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
    print(f"  train shape: {df_train['feature'].shape}")

    model = LGBModel(**LGB_KWARGS)
    model.fit(dataset)

    pred = model.predict(dataset, segment="test").to_frame("score")
    label = dataset.prepare("test", col_set=["label"], data_key=DataHandlerLP.DK_R)

    stats = evaluate(pred, label, tag)

    for k in (50, 150):
        port = _portfolio_stats(long_short_return(pred, label, k=k))
        print(f"\n  long-short top{k}/bottom{k}, no costs:")
        print(f"    annualised return : {port['ann']:+.2%}")
        print(f"    Sharpe            : {port['sharpe']:+.2f}")
        print(f"    max drawdown      : {port['dd']:.2%}")
        print(f"    total (cum)       : {port['cum']:+.2%}")
        stats[f"ann{k}"] = port["ann"]
        stats[f"sharpe{k}"] = port["sharpe"]
        stats[f"dd{k}"] = port["dd"]

    stats["tag"] = tag
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--provider_uri", default="~/.qlib/qlib_data/us_data",
        help="qlib_dir containing both price data and the PIT financial/ tree.",
    )
    args = parser.parse_args()

    qlib.init(provider_uri=args.provider_uri, region=REG_US,
               expression_cache=None, dataset_cache=None)

    universe = pit_universe()
    print(f"Universe: {len(universe)} symbols with price + PIT fundamentals")

    results = [run(universe, with_pit=False), run(universe, with_pit=True)]

    print(f"\n{'=' * 70}\nCOMPARISON\n{'=' * 70}")
    frame = pd.DataFrame(results).set_index("tag")
    print(frame.to_string(float_format=lambda x: f"{x:+.5f}"))
    print(f"\nRank IC delta from adding PIT fundamentals: {results[1]['ric'] - results[0]['ric']:+.5f}")


if __name__ == "__main__":
    main()
