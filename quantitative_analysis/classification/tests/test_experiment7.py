import unittest

import numpy as np
import pandas as pd

from quantitative_analysis.classification.src import task7_next_hour_classification as experiment7


def make_hourly(opens, closes, timestamps=None, colors=None):
    if timestamps is None:
        timestamps = pd.date_range("2024-01-01", periods=len(opens), freq="h", tz="UTC")
    if colors is None:
        colors = ["green" if close > open_value else "red" for open_value, close in zip(opens, closes)]
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) + 1,
            "low": np.minimum(opens, closes) - 1,
            "close": closes,
            "volume": np.ones(len(opens)),
            "candle color": colors,
        },
        index=pd.DatetimeIndex(timestamps),
    )


class Experiment7TargetTests(unittest.TestCase):
    def test_exact_next_hour_target_and_doji_is_red(self):
        frame = make_hourly([100, 101, 100], [100, 101, 102])
        target, audit = experiment7.build_next_hour_targets(frame)

        self.assertEqual(target.iloc[0], 0)
        self.assertEqual(target.iloc[1], 1)
        self.assertEqual(audit.iloc[1]["exclusion_reason"], "valid")
        self.assertEqual(audit.iloc[-1]["exclusion_reason"], "missing_next_hour")

    def test_missing_hour_is_not_replaced_by_next_available_row(self):
        timestamps = pd.to_datetime(
            ["2024-01-01 00:00Z", "2024-01-01 02:00Z", "2024-01-01 03:00Z"]
        )
        frame = make_hourly([100, 102, 103], [101, 103, 104], timestamps=timestamps)
        target, audit = experiment7.build_next_hour_targets(frame)

        self.assertTrue(pd.isna(target.iloc[0]))
        self.assertEqual(audit.iloc[0]["exclusion_reason"], "missing_next_hour")
        self.assertEqual(target.iloc[1], 1)

    def test_label_mismatch_is_audited_and_excluded(self):
        frame = make_hourly([100, 100], [101, 99], colors=["green", "green"])
        target, audit = experiment7.build_next_hour_targets(frame)

        self.assertTrue(pd.isna(target.iloc[0]))
        self.assertEqual(audit.iloc[0]["exclusion_reason"], "next_candle_color_mismatch")

    def test_feature_grid_preserves_missing_hours_as_nan(self):
        timestamps = pd.to_datetime(
            ["2024-01-01 00:00Z", "2024-01-01 02:00Z", "2024-01-01 03:00Z"]
        )
        frame = make_hourly([100, 102, 103], [101, 103, 104], timestamps=timestamps)
        features = experiment7.build_feature_frame(frame)

        self.assertTrue(pd.isna(features.loc[timestamps[1], "return_lag_1h"]))
        self.assertEqual(list(features.columns), experiment7.FEATURE_COLUMNS)
        self.assertNotIn("candle color", features.columns)

    def test_conflicting_duplicate_timestamps_fail_fast(self):
        timestamp = pd.Timestamp("2024-01-01", tz="UTC")
        frame = make_hourly([100, 100], [101, 102], timestamps=[timestamp, timestamp])
        frame = frame.reset_index(names="datetime")

        with self.assertRaisesRegex(ValueError, "Conflicting rows"):
            experiment7.load_hourly_dataset_from_frame(frame)


class Experiment7ValidationTests(unittest.TestCase):
    def test_walk_forward_folds_are_chronological_and_reserve_final_window(self):
        timestamps = pd.date_range("2024-01-01", "2026-11-01", freq="h", tz="UTC")
        folds, test_start, test_end = experiment7.build_walk_forward_folds(timestamps)

        self.assertEqual(folds[0]["validation_start"], pd.Timestamp("2025-01-01", tz="UTC"))
        self.assertEqual(folds[-1]["validation_end_exclusive"], pd.Timestamp("2026-04-01", tz="UTC"))
        self.assertEqual(test_start, pd.Timestamp("2026-06-01", tz="UTC"))
        self.assertEqual(test_end, timestamps[-1] + pd.Timedelta(hours=1))

    def test_metrics_report_both_class_precisions_and_confusion_counts(self):
        metrics = experiment7.calculate_metrics([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.2], threshold=0.5)

        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["green_precision"], 0.5)
        self.assertEqual(metrics["red_precision"], 0.5)
        self.assertAlmostEqual(metrics["pr_auc"], 7 / 12)

    def test_final_test_requires_provenance_confirmation(self):
        with self.assertRaisesRegex(ValueError, "provenance_confirmed"):
            experiment7.validate_final_test_config(
                {"final_test": {"enabled": True, "provenance_confirmed": False}}
            )
        experiment7.validate_final_test_config(
            {"final_test": {"enabled": False, "provenance_confirmed": False}}
        )


if __name__ == "__main__":
    unittest.main()