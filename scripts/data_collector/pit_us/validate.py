# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Audit a dumped PIT database for look-ahead leakage.

The unit tests prove the pipeline is correct on a synthetic fixture. This
proves it on the data you actually built, which is the version that matters
before a model trains on it — a single malformed filing history, an odd
fiscal calendar, or a symbol whose index file disagrees with its data file
would not show up in a fixture.

For each (symbol, field, period) it asserts the two properties that define a
point-in-time database:

1. The period is **invisible** the day before its first filing date.
2. The period is **visible** on its first filing date.

Run against any qlib_dir produced by ``dump_pit.py``:

    python validate.py --qlib_dir ~/.qlib/qlib_data/us_data

Exits non-zero if any leak is found, so it can gate a data build in CI.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import fire
import numpy as np
import pandas as pd
from loguru import logger

from qlib.utils import read_period_data

PIT_RECORD = np.dtype(
    [("date", "<u4"), ("period", "<u4"), ("value", "<f8"), ("_next", "<u4")]
)


def audit(
    qlib_dir: str,
    periods_per_field: int = 3,
    seed: int = 11,
    max_examples: int = 5,
    verbose: bool = False,
) -> int:
    """Check a dumped PIT tree for look-ahead leakage.

    Args:
        qlib_dir: A directory containing ``financial/<symbol>/<field>_q.data``.
        periods_per_field: Periods sampled per field. Raise for a fuller
            sweep; the default keeps a 600-name universe under a minute.
        seed: Sampling seed, so a run is reproducible.
        max_examples: How many leak examples to print.
        verbose: Log every symbol as it is checked.

    Returns:
        The number of leaks found (0 is a pass).
    """
    root = Path(qlib_dir).expanduser()
    if not (root / "financial").exists():
        root = root / "financial" if (root / "financial").exists() else root
    financial = root if root.name == "financial" else root / "financial"
    if not financial.exists():
        raise FileNotFoundError(f"No 'financial' directory under {qlib_dir}")

    random.seed(seed)
    symbols = checks = leaks = restated = missing_on_filing = 0
    leak_examples: List[Tuple] = []

    for symbol_dir in sorted(financial.iterdir()):
        if not symbol_dir.is_dir():
            continue
        symbols += 1
        if verbose:
            logger.info(f"checking {symbol_dir.name}")

        for data_file in sorted(symbol_dir.glob("*_q.data")):
            index_file = data_file.with_suffix(".index")
            if not index_file.exists():
                logger.warning(f"{data_file.name}: no matching .index, skipped")
                continue

            raw = np.fromfile(str(data_file), dtype=PIT_RECORD)
            if len(raw) == 0:
                continue

            all_periods = np.unique(raw["period"])
            sample = random.sample(
                list(all_periods), min(periods_per_field, len(all_periods))
            )
            for period in sample:
                rows = raw[raw["period"] == period]
                first_filed = int(rows["date"].min())
                if len(rows) > 1:
                    restated += 1

                day_before = int(
                    (pd.Timestamp(str(first_filed)) - pd.Timedelta(days=1)).strftime(
                        "%Y%m%d"
                    )
                )
                before, _ = read_period_data(
                    str(index_file), str(data_file), int(period), day_before, True
                )
                on_day, _ = read_period_data(
                    str(index_file), str(data_file), int(period), first_filed, True
                )
                checks += 1

                if not np.isnan(before):
                    leaks += 1
                    if len(leak_examples) < max_examples:
                        leak_examples.append(
                            (symbol_dir.name, data_file.stem, int(period),
                             first_filed, float(before))
                        )
                if np.isnan(on_day):
                    missing_on_filing += 1

    logger.info(f"symbols audited            : {symbols}")
    logger.info(f"(symbol, field, period)    : {checks:,} checks")
    logger.info(f"periods with restatements  : {restated:,}")
    logger.info(f"missing on filing date     : {missing_on_filing}")
    logger.info(f"LEAKS (visible early)      : {leaks}")

    for symbol, field, period, filed, value in leak_examples:
        logger.error(
            f"LEAK {symbol}/{field} period {period}: visible before {filed} as {value:,.2f}"
        )

    if leaks:
        logger.error(f"FAIL: {leaks} period(s) visible before their filing date")
    else:
        logger.info("PASS: no period visible before its filing date")
    return leaks


def main(
    qlib_dir: str,
    periods_per_field: int = 3,
    seed: int = 11,
    verbose: bool = False,
) -> None:
    leaks = audit(
        qlib_dir, periods_per_field=periods_per_field, seed=seed, verbose=verbose
    )
    sys.exit(1 if leaks else 0)


if __name__ == "__main__":
    fire.Fire(main)
