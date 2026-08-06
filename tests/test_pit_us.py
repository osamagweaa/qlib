# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for the SEC EDGAR point-in-time collector.

The load-bearing test here is :class:`TestNoLookAhead`, which drives a
synthetic filing history all the way through ``dump_pit.py`` and reads it
back with qlib's own ``read_period_data``.  Everything else in the pipeline
can be subtly wrong and still produce plausible-looking numbers; only an
as-of query proves the database does not leak the future.

No network access is required — SEC payloads are constructed inline.
"""

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.joinpath("scripts")))
from dump_pit import DumpPitData

sys.path.append(str(Path(__file__).resolve().parent.parent.joinpath("scripts/data_collector/pit_us")))
from collector import (
    DEFAULT_FIELDS,
    extract_facts,
    period_to_qlib,
    _is_quarterly,
)

from qlib.utils import read_period_data

DATA_DIR = Path(__file__).parent.joinpath("test_pit_us_data")


def _fact(end, filed, val, start=None, form="10-Q"):
    """One XBRL fact in SEC's companyfacts shape."""
    fact = {"end": end, "filed": filed, "val": val, "form": form, "accn": f"acc-{filed}"}
    if start:
        fact["start"] = start
    return fact


def _companyfacts(tag_to_facts, unit="USD"):
    return {
        "cik": 1045810,
        "facts": {"us-gaap": {tag: {"units": {unit: facts}} for tag, facts in tag_to_facts.items()}},
    }


class TestPeriodMapping(unittest.TestCase):
    def test_calendar_quarter_of_period_end(self):
        self.assertEqual(period_to_qlib(pd.Timestamp("2023-01-31")), 202301)
        self.assertEqual(period_to_qlib(pd.Timestamp("2023-03-31")), 202301)
        self.assertEqual(period_to_qlib(pd.Timestamp("2023-04-30")), 202302)
        self.assertEqual(period_to_qlib(pd.Timestamp("2023-06-30")), 202302)
        self.assertEqual(period_to_qlib(pd.Timestamp("2023-09-30")), 202303)
        self.assertEqual(period_to_qlib(pd.Timestamp("2023-12-31")), 202304)

    def test_fiscal_label_is_ignored(self):
        # NVIDIA's "Q1 FY2024" ends 2023-04-30. The fiscal label says Q1; the
        # index must say calendar Q2, or cross-sectional factors comparing
        # NVDA to a December-year-end filer would be comparing different
        # points in time.
        self.assertEqual(period_to_qlib(pd.Timestamp("2023-04-30")), 202302)


class TestQuarterlyDetection(unittest.TestCase):
    def test_quarter_duration_accepted(self):
        self.assertTrue(_is_quarterly("2023-01-30", "2023-04-30"))  # 90 days

    def test_annual_duration_rejected(self):
        self.assertFalse(_is_quarterly("2022-05-01", "2023-04-30"))  # ~364 days

    def test_half_year_rejected(self):
        self.assertFalse(_is_quarterly("2022-11-01", "2023-04-30"))  # ~180 days

    def test_instant_fact_accepted(self):
        # Balance sheet items have no `start`; they describe the position as
        # of the period end and belong to that quarter.
        self.assertTrue(_is_quarterly(None, "2023-04-30"))

    def test_53_week_quarter_accepted(self):
        # Retail 52/53-week calendars produce 14-week quarters.
        self.assertTrue(_is_quarterly("2023-01-29", "2023-05-06"))  # 97 days


class TestExtractFacts(unittest.TestCase):
    def test_uses_filing_date_not_period_end(self):
        payload = _companyfacts(
            {"NetIncomeLoss": [_fact("2023-04-30", "2023-05-26", 2043e6, "2023-01-30")]}
        )
        frame = extract_facts(payload, {"netincome": ["NetIncomeLoss"]})
        self.assertEqual(len(frame), 1)
        row = frame.iloc[0]
        self.assertEqual(row["date"], "2023-05-26")  # filed
        self.assertEqual(row["period"], 202302)  # period end -> calendar Q2
        self.assertEqual(row["value"], 2043e6)

    def test_restatements_are_all_retained(self):
        # The whole point of a PIT database: keep every version so an as-of
        # query can return the one that was current.
        payload = _companyfacts(
            {
                "NetIncomeLoss": [
                    _fact("2023-04-30", "2023-05-26", 100.0, "2023-01-30"),
                    _fact("2023-04-30", "2023-08-15", 120.0, "2023-01-30"),
                    _fact("2023-04-30", "2024-05-29", 125.0, "2023-01-30"),
                ]
            }
        )
        frame = extract_facts(payload, {"netincome": ["NetIncomeLoss"]})
        self.assertEqual(len(frame), 3)
        self.assertEqual(sorted(frame["value"]), [100.0, 120.0, 125.0])

    def test_same_filing_duplicate_collapsed(self):
        # One filing reporting the same figure twice (e.g. in two statements)
        # is noise, not a revision.
        payload = _companyfacts(
            {
                "NetIncomeLoss": [
                    _fact("2023-04-30", "2023-05-26", 100.0, "2023-01-30"),
                    _fact("2023-04-30", "2023-05-26", 100.0, "2023-01-30"),
                ]
            }
        )
        frame = extract_facts(payload, {"netincome": ["NetIncomeLoss"]})
        self.assertEqual(len(frame), 1)

    def test_annual_facts_excluded(self):
        payload = _companyfacts(
            {
                "NetIncomeLoss": [
                    _fact("2023-04-30", "2023-05-26", 100.0, "2023-01-30"),
                    _fact("2023-01-29", "2023-02-24", 400.0, "2022-01-31", form="10-K"),
                ]
            }
        )
        frame = extract_facts(payload, {"netincome": ["NetIncomeLoss"]})
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["value"], 100.0)

    def test_tag_priority_first_with_data_wins(self):
        # Mixing tag definitions within one field would silently blend
        # different accounting concepts, so the first tag with data wins.
        payload = _companyfacts(
            {
                "Revenues": [_fact("2023-04-30", "2023-05-26", 999.0, "2023-01-30")],
                "RevenueFromContractWithCustomerExcludingAssessedTax": [
                    _fact("2023-04-30", "2023-05-26", 111.0, "2023-01-30")
                ],
            }
        )
        frame = extract_facts(
            payload,
            {"revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"]},
        )
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["value"], 111.0)

    def test_field_name_carries_no_frequency_suffix(self):
        # dump_pit.py appends _q/_a from --interval. A suffix here produces
        # `netincome_q_q.data`, which no expression can address.
        payload = _companyfacts(
            {"NetIncomeLoss": [_fact("2023-04-30", "2023-05-26", 1.0, "2023-01-30")]}
        )
        frame = extract_facts(payload, {"netincome": ["NetIncomeLoss"]})
        self.assertEqual(frame.iloc[0]["field"], "netincome")

    def test_missing_tag_skipped_not_faked(self):
        payload = _companyfacts(
            {"NetIncomeLoss": [_fact("2023-04-30", "2023-05-26", 1.0, "2023-01-30")]}
        )
        frame = extract_facts(payload, {"revenue": ["Revenues"]})
        self.assertTrue(frame.empty)

    def test_empty_payload(self):
        self.assertTrue(extract_facts({"facts": {"us-gaap": {}}}).empty)
        self.assertTrue(extract_facts({}).empty)

    def test_facts_missing_required_keys_skipped(self):
        payload = _companyfacts(
            {
                "NetIncomeLoss": [
                    {"end": "2023-04-30", "val": 1.0},  # no `filed`
                    {"filed": "2023-05-26", "val": 1.0},  # no `end`
                    {"end": "2023-04-30", "filed": "2023-05-26"},  # no `val`
                    _fact("2023-04-30", "2023-05-26", 7.0, "2023-01-30"),
                ]
            }
        )
        frame = extract_facts(payload, {"netincome": ["NetIncomeLoss"]})
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["value"], 7.0)

    def test_default_fields_have_no_suffix(self):
        for name in DEFAULT_FIELDS:
            self.assertFalse(
                name.endswith("_q") or name.endswith("_a"),
                f"DEFAULT_FIELDS key {name!r} must not carry a frequency suffix",
            )


class TestNoLookAhead(unittest.TestCase):
    """Drive a synthetic filing history through the real dump and reader.

    This is the test that would catch a regression that matters: if any stage
    started keying on the period end rather than the filing date, the as-of
    assertions below fail.
    """

    SYMBOL = "TESTCO"

    @classmethod
    def setUpClass(cls):
        cls.source = DATA_DIR / "normalized"
        cls.qlib_dir = DATA_DIR / "qlib_data"
        cls.source.mkdir(parents=True, exist_ok=True)
        cls.qlib_dir.mkdir(parents=True, exist_ok=True)

        # Q2 2023 filed 2023-05-26 at 100, then restated 2023-08-15 to 120.
        # Q3 2023 filed 2023-08-15 at 200.
        payload = _companyfacts(
            {
                "NetIncomeLoss": [
                    _fact("2023-04-30", "2023-05-26", 100.0, "2023-01-30"),
                    _fact("2023-04-30", "2023-08-15", 120.0, "2023-01-30"),
                    _fact("2023-07-31", "2023-08-15", 200.0, "2023-05-01"),
                ]
            }
        )
        frame = extract_facts(payload, {"netincome": ["NetIncomeLoss"]})
        frame.to_csv(cls.source / f"{cls.SYMBOL}.csv", index=False)

        DumpPitData(csv_path=str(cls.source), qlib_dir=str(cls.qlib_dir), max_workers=1).dump(
            interval="quarterly"
        )

        base = cls.qlib_dir / "financial" / cls.SYMBOL.lower()
        cls.data_path = str(base / "netincome_q.data")
        cls.index_path = str(base / "netincome_q.index")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(str(DATA_DIR.resolve()), ignore_errors=True)

    def _as_of(self, period, date_int):
        value, _ = read_period_data(self.index_path, self.data_path, period, date_int, True)
        return value

    def test_binaries_were_written(self):
        self.assertTrue(Path(self.data_path).exists())
        self.assertTrue(Path(self.index_path).exists())

    def test_period_invisible_before_it_was_filed(self):
        # The single most important assertion in this file.
        self.assertTrue(np.isnan(self._as_of(202302, 20230501)))
        self.assertTrue(np.isnan(self._as_of(202302, 20230525)))

    def test_period_visible_on_its_filing_date(self):
        self.assertAlmostEqual(self._as_of(202302, 20230526), 100.0, places=3)

    def test_original_value_returned_before_restatement(self):
        # 100, not 120 — the restatement had not happened yet on 2023-08-14.
        self.assertAlmostEqual(self._as_of(202302, 20230814), 100.0, places=3)

    def test_restated_value_returned_after_restatement(self):
        self.assertAlmostEqual(self._as_of(202302, 20230815), 120.0, places=3)
        self.assertAlmostEqual(self._as_of(202302, 20240101), 120.0, places=3)

    def test_later_period_invisible_before_its_own_filing(self):
        self.assertTrue(np.isnan(self._as_of(202303, 20230814)))
        self.assertAlmostEqual(self._as_of(202303, 20230815), 200.0, places=3)

    def test_no_period_leaks_at_any_probe_date(self):
        # Sweep the whole window and assert nothing is ever visible before it
        # was filed, for either period.
        first_filed = {202302: 20230526, 202303: 20230815}
        for period, filed in first_filed.items():
            for probe in range(20230401, 20230432):  # April 2023, before both
                value = self._as_of(period, probe)
                self.assertTrue(
                    np.isnan(value),
                    f"period {period} leaked as {value} on {probe} (filed {filed})",
                )


if __name__ == "__main__":
    unittest.main()
