# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Point-in-time fundamentals for US equities, from SEC EDGAR XBRL.

Why this exists
---------------
qlib ships one PIT collector (``scripts/data_collector/pit``) and it sources
from baostock, which covers China A-shares only and speaks a raw TCP protocol
on port 10030.  There is no US equivalent, so qlib's point-in-time database —
the thing that makes its backtests honest — has no US data to run on.

SEC EDGAR's XBRL ``companyfacts`` API is a natural fit, because every fact it
returns carries both dates qlib's PIT format needs, kept separate:

    {"start": "2023-01-30", "end": "2023-04-30", "val": 2043000000,
     "accn": "0001045810-23-000093", "fy": 2024, "fp": "Q1",
     "form": "10-Q", "filed": "2023-05-26"}

``filed`` is when the market could first have known the number; ``end`` is the
period it describes.  Using ``end`` as though it were ``filed`` is the classic
fundamentals look-ahead bug — it hands a backtest a quarter's earnings up to
six weeks before they were published.

Restatements are preserved deliberately.  The same period is often filed more
than once (an original 10-Q, then a revised figure in a later comparative
filing).  Emitting every version, ordered by ``filed``, is what lets
``dump_pit.py`` build the revision linked-list that ``read_period_data``
walks — so a query for 2023-06-01 returns what was on the tape that day, not
the number the company settled on a year later.

Output
------
One CSV per symbol, matching what ``scripts/dump_pit.py`` reads:

    date,period,field,value
    2023-05-26,202302,netincomeloss_q,2043000000.0

Then:

    python scripts/dump_pit.py dump \
        --data_path <normalize_dir> --qlib_dir <qlib_dir> --interval quarterly

Usage
-----
    python collector.py download_data --source_dir ~/.qlib/pit_us/source \
        --symbols NVDA,AAPL,MSFT
    python collector.py normalize_data --source_dir ~/.qlib/pit_us/source \
        --normalize_dir ~/.qlib/pit_us/normalized

SEC asks for a descriptive User-Agent with contact details and rate-limits at
10 requests/second; both are honoured below.  Set ``SEC_USER_AGENT`` to your
own name and email.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import fire
import pandas as pd
from loguru import logger

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# SEC's published limit is 10 requests/second. One every 0.15s leaves headroom
# and still pulls a 500-name universe in about two minutes.
REQUEST_INTERVAL = 0.15

DEFAULT_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT", "qlib-pit-us research contact@example.com"
)

# Core us-gaap concepts, mapped to qlib field names. Kept deliberately small:
# these are the tags with the best cross-company coverage. Concepts vary by
# filer (a bank's income statement differs from a chipmaker's), so anything
# missing for a given company is skipped rather than guessed at.
#
# Each entry maps a qlib field name to the us-gaap tags to try, in priority
# order — the first tag with data wins.
DEFAULT_FIELDS: Dict[str, List[str]] = {
    "netincome": ["NetIncomeLoss", "ProfitLoss"],
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "opincome": ["OperatingIncomeLoss"],
    "cashflowops": ["NetCashProvidedByUsedInOperatingActivities"],
    # Added for a broader factor search (value, quality, cash-conversion,
    # working-capital families beyond the margin/leverage ratios above).
    # Coverage surveyed across 636 downloaded companies before adding:
    # shares 99%, capex 82%, receivables 80%, gross profit 52%, R&D 44%.
    # The last two are genuinely sector-limited — a bank has no R&D line —
    # not a collection bug, same shape as the existing low-coverage
    # REVGROWTH field.
    "shares": [
        "CommonStockSharesOutstanding",
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "CommonStockSharesIssued",
    ],
    "grossprofit": ["GrossProfit"],
    "randd": ["ResearchAndDevelopmentExpense"],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsForCapitalImprovements",
    ],
    "receivables": [
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "AccountsReceivableNetCurrentAndNoncurrent",
    ],
}

# Duration facts (income, cash flow) carry start+end; a quarter is ~91 days.
# The window is wide because fiscal quarters genuinely vary (13 vs 14 weeks,
# 52/53-week retail calendars).
QUARTER_MIN_DAYS = 60
QUARTER_MAX_DAYS = 115


class SecClient:
    """Minimal rate-limited SEC EDGAR client."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, timeout: int = 60):
        self.user_agent = user_agent
        self.timeout = timeout
        self._last_request = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < REQUEST_INTERVAL:
            time.sleep(REQUEST_INTERVAL - elapsed)
        self._last_request = time.monotonic()

    def get_json(self, url: str, retries: int = 3) -> Optional[dict]:
        """Fetch and parse JSON, returning None on a permanent 404.

        A missing company is normal (delisted, never filed XBRL) and must not
        abort a universe-wide run, so it is logged and skipped. Transient
        errors are retried with linear backoff.
        """
        for attempt in range(retries):
            self._throttle()
            request = urllib.request.Request(
                url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip"}
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                    if response.headers.get("Content-Encoding") == "gzip":
                        import gzip

                        raw = gzip.decompress(raw)
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                logger.warning(f"HTTP {exc.code} for {url} (attempt {attempt + 1})")
            except Exception as exc:  # noqa: BLE001 - network flakiness is expected
                logger.warning(f"{type(exc).__name__} for {url} (attempt {attempt + 1}): {exc}")
            time.sleep(2 * (attempt + 1))
        return None


def load_ticker_map(client: SecClient) -> Dict[str, int]:
    """Return ``{TICKER: CIK}`` from SEC's official mapping."""
    payload = client.get_json(SEC_TICKERS_URL)
    if not payload:
        raise RuntimeError("Could not download SEC ticker->CIK map")
    return {
        str(row["ticker"]).upper(): int(row["cik_str"]) for row in payload.values()
    }


def period_to_qlib(period_end: pd.Timestamp) -> int:
    """Map a period end date to qlib's ``<year><quarter>`` integer.

    The **calendar** quarter of the period end is used, not the company's own
    fiscal label. Fiscal calendars differ wildly — NVIDIA's "Q1 FY2024" ends
    2023-04-30 while Apple's Q1 ends in December — and qlib's period index has
    to be monotonic and comparable across companies. Anchoring on the calendar
    quarter of the period end achieves that; the fiscal label does not.
    """
    return int(period_end.year) * 100 + int((period_end.month - 1) // 3 + 1)


def _is_quarterly(start: Optional[str], end: str) -> bool:
    """Whether a fact covers roughly one quarter.

    Instant facts (balance sheet items) have no ``start`` and are treated as
    quarterly, since they describe the balance as of the period end.
    """
    if not start:
        return True
    span = (pd.Timestamp(end) - pd.Timestamp(start)).days
    return QUARTER_MIN_DAYS <= span <= QUARTER_MAX_DAYS


def extract_facts(
    companyfacts: dict,
    fields: Optional[Dict[str, List[str]]] = None,
) -> pd.DataFrame:
    """Flatten a companyfacts payload into qlib PIT rows.

    Returns a frame of ``date, period, field, value`` where ``date`` is the
    SEC filing date. Every filed version of a period is kept — deduplicating
    to the latest would destroy exactly the revision history that makes the
    database point-in-time.
    """
    fields = fields or DEFAULT_FIELDS
    facts = companyfacts.get("facts", {}).get("us-gaap", {})
    rows: List[dict] = []

    for qlib_field, tags in fields.items():
        for tag in tags:
            concept = facts.get(tag)
            if not concept:
                continue

            collected = []
            for unit_facts in concept.get("units", {}).values():
                for fact in unit_facts:
                    end, filed, value = fact.get("end"), fact.get("filed"), fact.get("val")
                    if not end or not filed or value is None:
                        continue
                    if not _is_quarterly(fact.get("start"), end):
                        continue
                    collected.append(
                        {
                            "date": filed,
                            "period": period_to_qlib(pd.Timestamp(end)),
                            # No frequency suffix here: dump_pit.py appends
                            # `_q` / `_a` from --interval when it names the
                            # binary. Writing `netincome_q` produces
                            # `netincome_q_q.data`, which no expression can
                            # address, since the reader strips only `$$` and
                            # then requires a single trailing `_q`/`_a`
                            # (qlib/data/data.py:779).
                            "field": qlib_field,
                            "value": float(value),
                        }
                    )

            if collected:
                rows.extend(collected)
                break  # first tag with data wins; don't mix definitions

    if not rows:
        return pd.DataFrame(columns=["date", "period", "field", "value"])

    frame = pd.DataFrame(rows)
    # A single filing can report the same period+field more than once (e.g. the
    # same figure in two statements). Collapse those, but never collapse across
    # different filing dates.
    frame = frame.drop_duplicates(subset=["date", "period", "field"], keep="first")
    return frame.sort_values(["field", "date", "period"]).reset_index(drop=True)


class Run:
    """Fire CLI, mirroring the shape of the baostock PIT collector."""

    def download_data(
        self,
        source_dir: str,
        symbols: str = "",
        symbol_file: str = "",
        user_agent: str = DEFAULT_USER_AGENT,
        limit_nums: Optional[int] = None,
        overwrite: bool = False,
    ) -> None:
        """Download raw companyfacts JSON for each symbol.

        Resumes by default: a symbol whose JSON is already present is skipped,
        so an interrupted universe-wide run picks up where it stopped instead
        of re-fetching everything.

        Args:
            source_dir: Where raw ``<TICKER>.json`` files are written.
            symbols: Comma-separated tickers, e.g. ``NVDA,AAPL``.
            symbol_file: Path to a newline-separated ticker file (alternative
                to ``symbols``).
            user_agent: SEC requires a descriptive UA with contact details.
            limit_nums: Cap the number of symbols, for a quick trial.
            overwrite: Re-download symbols already on disk.
        """
        source = Path(source_dir).expanduser()
        source.mkdir(parents=True, exist_ok=True)

        tickers = self._resolve_symbols(symbols, symbol_file)
        if limit_nums:
            tickers = tickers[:limit_nums]
        if not tickers:
            raise ValueError("No symbols given: pass --symbols or --symbol_file")

        client = SecClient(user_agent=user_agent)
        logger.info(f"Resolving {len(tickers)} ticker(s) to CIK…")
        ticker_map = load_ticker_map(client)

        ok, skipped, missing = 0, 0, []
        for position, ticker in enumerate(tickers, start=1):
            ticker = ticker.upper()
            out_path = source / f"{ticker}.json"
            if out_path.exists() and not overwrite:
                skipped += 1
                continue

            cik = ticker_map.get(ticker)
            if cik is None:
                # Common and expected for delisted names: SEC's ticker map
                # lists current registrants only, so a company acquired in
                # 2015 will not resolve. Recorded, not treated as an error.
                missing.append(ticker)
                continue
            payload = client.get_json(SEC_COMPANYFACTS_URL.format(cik=cik))
            if payload is None:
                missing.append(ticker)
                continue
            out_path.write_text(json.dumps(payload), encoding="utf-8")
            ok += 1
            if position % 25 == 0 or position == len(tickers):
                logger.info(
                    f"[{position}/{len(tickers)}] downloaded={ok} "
                    f"skipped={skipped} unresolved={len(missing)}"
                )

        logger.info(
            f"Done: {ok} downloaded, {skipped} already present, "
            f"{len(missing)} unresolved -> {source}"
        )
        if missing:
            preview = ", ".join(missing[:20])
            more = f" (+{len(missing) - 20} more)" if len(missing) > 20 else ""
            logger.warning(f"No SEC XBRL data for: {preview}{more}")
            (source.parent / "unresolved.txt").write_text(
                "\n".join(missing), encoding="utf-8"
            )

    def normalize_data(
        self,
        source_dir: str,
        normalize_dir: str,
        fields: str = "",
    ) -> None:
        """Convert raw companyfacts JSON into dump_pit-ready CSVs.

        Args:
            source_dir: Directory of ``<TICKER>.json`` from ``download_data``.
            normalize_dir: Where ``<TICKER>.csv`` files are written.
            fields: Optional comma-separated subset of the qlib field names in
                DEFAULT_FIELDS.
        """
        source = Path(source_dir).expanduser()
        target = Path(normalize_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)

        selected = DEFAULT_FIELDS
        if fields:
            wanted = {f.strip() for f in fields.split(",") if f.strip()}
            unknown = wanted - set(DEFAULT_FIELDS)
            if unknown:
                raise ValueError(
                    f"Unknown field(s): {', '.join(sorted(unknown))}. "
                    f"Available: {', '.join(sorted(DEFAULT_FIELDS))}"
                )
            selected = {k: v for k, v in DEFAULT_FIELDS.items() if k in wanted}

        files = sorted(source.glob("*.json"))
        if not files:
            raise FileNotFoundError(f"No .json files in {source}")

        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            frame = extract_facts(payload, selected)
            if frame.empty:
                logger.warning(f"{path.stem}: no usable facts, skipped")
                continue
            out = target / f"{path.stem}.csv"
            frame.to_csv(out, index=False)
            logger.info(
                f"{path.stem}: {len(frame)} rows, "
                f"{frame['field'].nunique()} field(s), "
                f"{frame['date'].min()}..{frame['date'].max()} -> {out.name}"
            )

        logger.info(f"Normalized {len(files)} file(s) into {target}")

    @staticmethod
    def _resolve_symbols(symbols: str, symbol_file: str) -> List[str]:
        if symbol_file:
            text = Path(symbol_file).expanduser().read_text(encoding="utf-8")
            return [s.strip().upper() for s in text.splitlines() if s.strip()]
        if isinstance(symbols, (list, tuple)):
            return [str(s).strip().upper() for s in symbols if str(s).strip()]
        return [s.strip().upper() for s in str(symbols).split(",") if s.strip()]


if __name__ == "__main__":
    fire.Fire(Run)
