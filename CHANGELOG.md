# Changelog

Changes specific to this fork ([osamagweaa/qlib](https://github.com/osamagweaa/qlib)).
Upstream Microsoft releases are tracked separately in [CHANGES.rst](CHANGES.rst);
this file is empty there, so it's used here for fork-specific work instead.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — 2026-08

### Added

- **US point-in-time fundamentals collector**
  (`scripts/data_collector/pit_us`). qlib's only PIT collector
  (`scripts/data_collector/pit`) sources from baostock — China A-shares
  only, over a raw TCP protocol. This adds a US collector on SEC EDGAR's
  XBRL `companyfacts` API: free, HTTPS, no key. Every SEC fact carries the
  filing date and the period it describes as separate fields, which is
  exactly the split qlib's PIT format needs (`date` = when the market could
  have known it, `period` = what it describes) — treating a fundamental's
  period end as its publication date is the classic look-ahead bug, handing
  a backtest a quarter's earnings up to six weeks before they existed
  publicly. Restatements are kept, not deduplicated, so a query for a past
  date returns whichever version was actually on the tape that day.
  (#1, merged)

- **PIT look-ahead validator** (`scripts/data_collector/pit_us/validate.py`).
  Checks a dumped PIT database against the two properties that define
  point-in-time correctness — a period invisible before its filing date,
  visible on it — using qlib's own `read_period_data`, not a reimplementation.
  Run against the 633-symbol dataset built from this collector: **0 leaks
  across 14,181 (symbol, field, period) checks**, 9,107 of them periods with
  at least one restatement. Exits non-zero on any leak, so a data build can
  be gated on it. Re-run after the field set grew (see below): **0 leaks
  across 20,594 checks**, 12,792 with a restatement — the property held
  after adding five more fields, not just for the original eight.

- **First model on the dataset** (`examples/us_pit_first_model.py`).
  LightGBM + Alpha158, run two ways on a 591-symbol universe (591 = names
  with both prices and PIT fundamentals, out of 8,994 priced / 633 with
  fundamentals): price features alone, and price features plus 11
  fundamental ratios built from the PIT data (ROE, ROA, margins, leverage,
  asset turnover, earnings yield, revenue/income growth). Train
  2010–2016, validate 2017–2018, test 2019-01-01 .. 2020-11-06 (the test
  window is never touched during training or model selection). Seeded and
  run with `deterministic=True`; verified reproducible across two
  independent runs before any number below was trusted.

  Result: **a wash.** Adding the PIT features moves raw IC/ICIR up slightly
  (ICIR 0.671 → 0.714) and Rank IC/ICIR down slightly (1.090 → 1.039); the
  naive top-50/bottom-50 long-short return, Sharpe, and drawdown are all
  marginally worse with PIT. Small moves in different directions across
  four related metrics, on one 468-day window, is what noise looks like —
  this result does not support a claim that these fundamentals help a
  cross-sectional model, and it doesn't clearly show they hurt either. An
  earlier, unseeded draft of this same comparison produced a Rank IC delta
  of the *opposite sign* — worth stating plainly, since it's the reason the
  seeded number above is the one worth trusting and the earlier one
  wasn't. Full numbers, the normalisation bug that had to be fixed first,
  and the reproducibility fix are in the script's module docstring.

- **Broadened the search on the same (still 2020-capped) dataset**: five
  more PIT fields collected (`shares`, `grossprofit`, `randd`, `capex`,
  `receivables` — see `scripts/data_collector/pit_us/README.md`), taking
  the model's fundamental factor set from 11 to 16, plus a top-150/
  bottom-150 long-short test alongside the original top-50/bottom-50.
  Both new runs reproducible (seeded, `deterministic=True`, diffed
  byte-identical across two runs each).

  Two findings, both against the instinct a first read produces: **more
  factors made the ranking worse, not better** (raw ICIR 0.714 → 0.551,
  Rank ICIR 1.039 → 0.997, going from 11 to 16 fundamentals) — two of the
  five additions have the weakest coverage in the set (44-52%), and the
  net effect reads as noise added, not signal. Separately, **widening the
  portfolio flips which arm wins**: baseline beats +pit at top-50 (Sharpe
  0.99 vs 0.85) but +pit beats baseline at top-150 (Sharpe 0.96 vs 0.88) —
  consistent with the standing hypothesis that these fundamentals sharpen
  the middle of the ranking rather than the extremes, but not a clean win
  either way, since baseline's top-50 Sharpe is still the best single
  number across both tests. Full tables and the reasoning behind both
  readings are in the script's module docstring.

### Fixed (upstream, documented rather than patched)

- `scripts/dump_pit.py`'s constructor argument is `--csv_path`, but
  `scripts/data_collector/pit/README.md` documents `--data_path`. The
  documented flag fails with `received no value for the required argument:
  self`, which gives no hint what's wrong.
- `scripts/dump_pit.py:123` casts fundamental values to `float32` before
  writing, though the storage dtype is `float64`
  (`C.pit_record_type["value"] == "d"`). $2,043,000,000 stores as
  $2,043,000,064 — immaterial for ratios, worth knowing for raw amounts.
- The note that qlib's official prepared datasets are disabled is stale:
  `scripts/get_data.py qlib_data --region us` still works, pulling from
  GitHub releases (8,994 symbols, 1999-12-31 .. **2020-11-10** — the
  dataset is not maintained to the present, which caps every result above
  at that date).
- Recent MLflow refuses qlib's default filesystem tracking backend
  (`LGBModel.fit()` → `R.log_metrics()` → `MlflowException: The filesystem
  tracking backend ... is in maintenance mode`). No qlib code changed;
  `MLFLOW_ALLOW_FILE_STORE=true` is the working opt-out, noted in
  `examples/us_pit_first_model.py` since it will otherwise stop anyone's
  first model run cold.

### Known limitations

- Delisted-company coverage in the PIT collector is incomplete: SEC's
  ticker map lists current registrants only, so ~27% of a survivorship-
  bias-free S&P 500 universe (875 names: current members ∪ historical
  removals) doesn't resolve, concentrated in exactly the names a bias-free
  study needs.
- The example model's per-factor importance is not currently recoverable —
  LightGBM's `feature_name()` returns synthetic `Column_N` labels rather
  than the names passed to the data loader. No longer moot after the
  broadened search: finding #1 above (more factors, worse ranking) is
  exactly the kind of result this gap prevents digging into — there's no
  way from here to tell which of the 16 fundamentals is actually hurting.
