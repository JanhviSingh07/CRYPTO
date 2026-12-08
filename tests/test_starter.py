import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
from pandas.testing import assert_frame_equal

from src.demo import make_fixture
from src.features.engineering import FEATURE_COLUMNS, build_features
from src.ingestion.historical_loader import collect
from src.synthetic.inject_pump_dump import inject_pump_dump


def bar(stamp, unit):
    minute = 60_000 if unit == 1_000 else 60_000_000
    start = pd.Timestamp(stamp).value // (1_000_000 if unit == 1_000 else 1_000)
    return [start, 1, 2, 1, 2, 3, start + minute - 1, 5, 4, 1, 2, 0]


class StarterTests(unittest.TestCase):
    @patch("src.ingestion.binance_client.request_page")
    def test_rest_paginates_and_excludes_end(self, request):
        start, mid, end = ("2025-01-01T00:00Z", "2025-01-01T00:01Z", "2025-01-01T00:02Z")
        request.side_effect = [[bar(start, 1_000)], [bar(mid, 1_000), bar(end, 1_000)]]
        result = collect("BTCUSDT", start, end)
        self.assertEqual(list(result.open_time), [pd.Timestamp(start), pd.Timestamp(mid)])
        self.assertEqual(request.call_args_list[1].args[1], int(pd.Timestamp(mid).timestamp()) * 1_000)

    def test_archive_accepts_microseconds(self):
        start = "2025-01-01T00:00Z"
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "BTCUSDT-1m-2025-01.zip"
            with ZipFile(archive, "w") as output:
                output.writestr(archive.stem + ".csv", ",".join(map(str, bar(start, 1_000_000))))
            result = collect("BTCUSDT", start, "2025-01-01T00:01Z", [archive])
        self.assertEqual(result.open_time.iloc[0], pd.Timestamp(start))
        self.assertEqual(result.close_time.iloc[0].microsecond, 999_999)

    def test_features_are_causal_and_reset_at_gaps(self):
        source = make_fixture()
        modified = source.copy()
        modified.loc[61:, ["open", "high", "low", "close"]] *= 2
        assert_frame_equal(build_features(source).iloc[:61], build_features(modified).iloc[:61])
        result = build_features(source.drop(index=60)).set_index("open_time")
        self.assertFalse(result.loc[source.open_time.iloc[90], "feature_ready"])
        self.assertTrue(result.loc[source.open_time.iloc[91], "feature_ready"])
        self.assertEqual(len(FEATURE_COLUMNS), 14)

    def test_simulation_keeps_source_and_background_intact(self):
        source = make_fixture()
        before = source.copy()
        settings = (source, "DEMOUSDT", "2025-01-01T01:00Z", 42)
        first, metadata = inject_pump_dump(*settings)
        second, _ = inject_pump_dump(*settings)
        assert_frame_equal(first, second)
        assert_frame_equal(source, before)
        background = first.synthetic_phase.eq("background")
        assert_frame_equal(first.loc[background, source.columns], source.loc[background])
        self.assertEqual(metadata["kind"], "synthetic")
        self.assertEqual(first.synthetic_phase.value_counts()["rise"], 5)
        self.assertEqual(first.synthetic_phase.value_counts()["recovery"], 10)
        self.assertTrue(build_features(first).feature_ready.iloc[-1])
        with self.assertRaisesRegex(ValueError, "contiguous"):
            inject_pump_dump(source.drop(index=65), *settings[1:])


if __name__ == "__main__":
    unittest.main()
