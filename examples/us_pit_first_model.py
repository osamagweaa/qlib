"""First model on the US point-in-time dataset (scripts/data_collector/pit_us).

Two runs, so the result is interpretable rather than just a number:

  baseline : Alpha158 price/volume features only
  +pit     : Alpha158 plus fundamental factors built from the point-in-time
             database (ROE, ROA, margins, leverage, earnings yield, growth)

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
covers). Verified reproducible: two independent runs with a fixed seed and
``deterministic=True`` produced byte-identical output.

                    ic       ric    icir      ann   sharpe       dd
    baseline  +0.00639  +0.00960  +0.671  +0.25591  +0.986  -0.36307
    +pit      +0.00664  +0.00881  +0.714  +0.22192  +0.941  -0.37192

The result is a wash, not a win. Raw IC/ICIR improve modestly with the PIT
features (+0.00025 IC, ICIR 0.671 -> 0.714); Rank IC/ICIR get modestly
*worse* (-0.00079, ICIR 1.090 -> 1.039); the naive top-50/bottom-50
long-short return, Sharpe, and drawdown are all worse with PIT too. On one
468-day test window, that pattern of small moves in different directions
across four related metrics is exactly what noise looks like — it does not
support a claim that these fundamentals help, and it does not clearly show
they hurt either. What it does show, reliably, is that this specific
in-sample factor set through this specific model configuration produces a
result close enough to the baseline that concluding anything from it would
be overfitting to one number.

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
  is not currently recoverable from this script.
- The prepared US price dataset ends 2020-11-10. This is a research-window
  result, not a claim about current markets.

The natural next step is not to tune this further — it is to test whether
the PIT features change anything on a portfolio construction that actually
uses the middle of the ranking (e.g. top-150 or IC-weighted) rather than
only the extremes a top-50/bottom-50 split trades, and to test across more
than one regime before drawing any conclusion about these factors at all.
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
]
PIT_NAMES = [
    "ROE", "ROA", "NETMARGIN", "OPMARGIN", "LEVERAGE", "ASSETTURN",
    "CASHGEN", "EARNYIELD", "EQUITYRATIO", "REVGROWTH", "NIGROWTH",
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
    anything here at all", not "what would this earn".
    """
    joined = pred.join(_flatten(label), how="inner").dropna()
    joined.columns = ["score", "label"]

    def one_day(g):
        if len(g) < 2 * k:
            return np.nan
        s = g.sort_values("score", ascending=False)
        return s["label"].head(k).mean() - s["label"].tail(k).mean()

    return joined.groupby(level="datetime").apply(one_day).dropna()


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

    daily = long_short_return(pred, label, k=50)
    ann = daily.mean() * 252
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0
    cum = (1 + daily).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    print("\n  long-short top50/bottom50, no costs:")
    print(f"    annualised return : {ann:+.2%}")
    print(f"    Sharpe            : {sharpe:+.2f}")
    print(f"    max drawdown      : {dd:.2%}")
    print(f"    total (cum)       : {cum.iloc[-1] - 1:+.2%}")

    stats.update({"ann": ann, "sharpe": sharpe, "dd": dd, "tag": tag})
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
