# Point-in-Time Fundamentals for US Equities (SEC EDGAR)

qlib's existing PIT collector (`scripts/data_collector/pit`) sources from
[baostock](http://baostock.com), which covers **China A-shares only** and
speaks a raw TCP protocol on port 10030. This collector fills the US gap using
SEC EDGAR's XBRL `companyfacts` API — free, official, over HTTPS, no key.

## Why SEC EDGAR fits qlib's PIT format exactly

Every fact SEC returns carries both dates qlib needs, kept separate:

```json
{"start": "2023-01-30", "end": "2023-04-30", "val": 2043000000,
 "accn": "0001045810-23-000093", "fy": 2024, "fp": "Q1",
 "form": "10-Q", "filed": "2023-05-26"}
```

- `filed` → qlib's `date` — when the market could first have known the number
- `end` → qlib's `period` — the period it describes

Treating `end` as though it were `filed` is the classic fundamentals
look-ahead bug: it hands a backtest a quarter's earnings up to six weeks
before publication.

**Restatements are preserved deliberately.** The same period is often filed
more than once — an original 10-Q, then a revised figure in a later
comparative filing. Every version is emitted, ordered by `filed`, which is
what lets `dump_pit.py` build the revision linked-list that
`read_period_data` walks. A query for 2023-06-01 then returns what was on the
tape that day, not the number the company settled on a year later.

## Usage

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your@email.com"   # SEC requires a contact UA
```

**1. Download raw companyfacts JSON**

```bash
python collector.py download_data \
    --source_dir ~/.qlib/pit_us/source \
    --symbols NVDA,AAPL,MSFT
```

Or from a file of tickers, one per line:

```bash
python collector.py download_data \
    --source_dir ~/.qlib/pit_us/source \
    --symbol_file sp500.txt
```

**2. Normalize into dump-ready CSVs**

```bash
python collector.py normalize_data \
    --source_dir ~/.qlib/pit_us/source \
    --normalize_dir ~/.qlib/pit_us/normalized
```

**3. Dump into qlib's PIT binary format**

```bash
cd ../../..    # repo root
python scripts/dump_pit.py \
    --csv_path=~/.qlib/pit_us/normalized \
    --qlib_dir=~/.qlib/qlib_data/us_data \
    dump --interval=quarterly
```

> Note: `dump_pit.py`'s constructor argument is `--csv_path`, not
> `--data_path` as `scripts/data_collector/pit/README.md` states. Passing
> `--data_path` fails with *"received no value for the required argument:
> self"*.

**4. Query**

```python
import qlib
from qlib.data import D

qlib.init(provider_uri="~/.qlib/qlib_data/us_data", region="us")
D.features(["NVDA"], ["P($$netincome_q)", "P($$revenue_q)"],
           start_time="2023-05-01", end_time="2023-06-30")
```

The `P()` operator is required — it collapses `<period, value>` data to
`<observe_time, value>` as of each date. Querying `$$netincome_q` directly
raises, by design.

## Fields

| qlib field | us-gaap tags (first with data wins) |
|---|---|
| `netincome` | `NetIncomeLoss`, `ProfitLoss` |
| `revenue` | `RevenueFromContractWithCustomerExcludingAssessedTax`, `Revenues`, `SalesRevenueNet` |
| `assets` | `Assets` |
| `liabilities` | `Liabilities` |
| `equity` | `StockholdersEquity`, `…IncludingPortionAttributableToNoncontrollingInterest` |
| `eps` | `EarningsPerShareDiluted`, `EarningsPerShareBasic` |
| `opincome` | `OperatingIncomeLoss` |
| `cashflowops` | `NetCashProvidedByUsedInOperatingActivities` |

Fields are written **without** a frequency suffix — `dump_pit.py` appends
`_q`/`_a` from `--interval`. Writing `netincome_q` yields
`netincome_q_q.data`, which no expression can address, because the reader
strips only `$$` and then requires a single trailing `_q`/`_a`
(`qlib/data/data.py:779`).

Extend `DEFAULT_FIELDS` in `collector.py` to add concepts. Tag availability
varies by filer — a bank's income statement differs from a chipmaker's — so
missing concepts are skipped rather than guessed at.

## Verified behaviour

NVDA, fiscal Q1 FY2024 (period ends 2023-04-30, calendar Q2 2023 → `202302`),
read back through qlib's own `read_period_data`:

```
filings for period 202302:
  filed=20230526  value=   2,043,000,064
  filed=20240529  value=   2,043,000,064

  as of 20230501:            nan   [correctly BLANK]
  as of 20230525:            nan   [correctly BLANK]
  as of 20230526:  2,043,000,064   [visible]
```

Invisible the day before it was filed. Visible on the filing date.

## Known limitations

- **Period mapping uses the calendar quarter of the period end**, not the
  company's fiscal label. Fiscal calendars differ wildly — NVIDIA's "Q1
  FY2024" ends in April, Apple's Q1 ends in December — and qlib's period index
  must be monotonic and comparable across companies. A consequence: a company
  whose fiscal quarters straddle calendar quarter boundaries may map two
  fiscal quarters onto one calendar quarter; the later filing wins.
- **`dump_pit.py:123` casts values to float32** before writing, though the
  storage dtype is float64 (`C.pit_record_type["value"] == "d"`). Precision is
  lost for no space saved — about 7 significant digits, so $2,043,000,000
  stores as $2,043,000,064 (relative error 3e-08). Immaterial for ratios and
  factor construction; be aware if you need exact dollar amounts.
- **XBRL coverage starts around 2009.** Large filers were phased in 2009–2011;
  earlier history is not available through this API.
- **Amended filings (10-K/A, 10-Q/A) are included** as ordinary revisions,
  which is correct for PIT but means a period can have several entries.
- Only `us-gaap` taxonomy concepts are read; `ifrs-full` filers are skipped.

## Rate limits

SEC permits 10 requests/second and requires a descriptive `User-Agent` with
contact details. The client throttles to ~6.7 req/s and sends the UA from
`SEC_USER_AGENT`. One request per company fetches all facts, so a 500-name
universe takes roughly two minutes.
