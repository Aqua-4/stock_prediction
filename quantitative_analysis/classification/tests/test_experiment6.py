import unittest

import numpy as np
import pandas as pd
from unittest.mock import patch

from quantitative_analysis.classification.src import (
    task4_temporal_robustness as experiment4,
    task6_multi_horizon as experiment6,
)


def make_hourly_ohlcv(opens, closes, timestamps=None):
    if timestamps is None:
        timestamps = pd.date_range("2023-01-01", periods=len(opens), freq="h")
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": np.ones(len(opens)),
        },
        index=pd.DatetimeIndex(timestamps),
    )


class Experiment6TargetTests(unittest.TestCase):
    def test_one_hour_target_uses_next_open_and_next_close(self):
        frame = make_hourly_ohlcv([100, 101, 102], [100, 103, 101])
        targets, audit = experiment6.build_horizon_targets(frame, horizons=[1])

        self.assertAlmostEqual(targets.loc[frame.index[0], "return_1h"], (103 - 101) / 101)
        self.assertEqual(targets.loc[frame.index[0], "target_1h"], 1)
        self.assertEqual(audit.iloc[0]["exclusion_reason"], "valid")

    def test_three_hour_target_uses_next_open_and_exact_third_close(self):
        frame = make_hourly_ohlcv([100, 101, 102, 103], [100, 102, 103, 105])
        targets, _ = experiment6.build_horizon_targets(frame, horizons=[3])

        self.assertAlmostEqual(targets.loc[frame.index[0], "return_3h"], (105 - 101) / 101)
        self.assertEqual(targets.loc[frame.index[0], "target_3h"], 1)

    def test_24_hour_target_uses_exact_24th_close(self):
        opens = np.full(25, 100.0)
        closes = np.full(25, 100.0)
        opens[1] = 110.0
        closes[24] = 121.0
        frame = make_hourly_ohlcv(opens, closes)
        targets, _ = experiment6.build_horizon_targets(frame, horizons=[24])

        self.assertAlmostEqual(targets.loc[frame.index[0], "return_24h"], 0.1)
        self.assertEqual(targets.loc[frame.index[0], "target_24h"], 1)

    def test_negative_and_zero_returns_are_labeled_or_audited(self):
        frame = make_hourly_ohlcv([100, 100, 100], [100, 99, 100])
        targets, audit = experiment6.build_horizon_targets(frame, horizons=[1])

        self.assertEqual(targets.loc[frame.index[0], "target_1h"], 0)
        self.assertTrue(pd.isna(targets.loc[frame.index[1], "target_1h"]))
        self.assertEqual(targets.loc[frame.index[1], "exclusion_reason_1h"], "zero_return")
        self.assertEqual(audit["exclusion_reason"].value_counts()["zero_return"], 1)

    def test_missing_entry_candle_is_audited(self):
        times = pd.to_datetime(["2023-01-01 00:00", "2023-01-01 02:00"])
        frame = make_hourly_ohlcv([100, 102], [100, 103], timestamps=times)
        _, audit = experiment6.build_horizon_targets(
            frame, horizons=[1], candidate_timestamps=[times[0]]
        )

        self.assertEqual(audit.iloc[0]["exclusion_reason"], "missing_entry_candle")

    def test_missing_exact_exit_does_not_substitute_later_row(self):
        times = pd.to_datetime(
            ["2023-01-01 00:00", "2023-01-01 01:00", "2023-01-01 02:00", "2023-01-01 04:00"]
        )
        frame = make_hourly_ohlcv([100, 101, 102, 104], [100, 101, 102, 110], timestamps=times)
        targets, audit = experiment6.build_horizon_targets(
            frame, horizons=[3], candidate_timestamps=[times[0]]
        )

        self.assertTrue(pd.isna(targets.loc[times[0], "target_3h"]))
        self.assertEqual(audit.iloc[0]["exclusion_reason"], "missing_exit_candle")

    def test_invalid_entry_and_exit_prices_are_audited(self):
        entry_invalid = make_hourly_ohlcv([100, 0, 102], [100, 101, 102])
        _, entry_audit = experiment6.build_horizon_targets(entry_invalid, horizons=[1])
        self.assertEqual(entry_audit.iloc[0]["exclusion_reason"], "invalid_entry_price")

        exit_invalid = make_hourly_ohlcv([100, 101, 102], [100, np.nan, 102])
        _, exit_audit = experiment6.build_horizon_targets(
            exit_invalid, horizons=[1], candidate_timestamps=[exit_invalid.index[0]]
        )
        self.assertEqual(exit_audit.iloc[0]["exclusion_reason"], "invalid_exit_price")

    def test_audit_reconciles_every_candidate_and_horizon(self):
        frame = make_hourly_ohlcv([100, 101, 102, 103], [100, 102, 101, 105])
        _, audit = experiment6.build_horizon_targets(frame, horizons=[1, 3])

        self.assertEqual(len(audit), len(frame) * 2)
        self.assertEqual(
            len(audit),
            int((audit["exclusion_reason"] == "valid").sum())
            + int((audit["exclusion_reason"] != "valid").sum()),
        )
        self.assertEqual(audit.groupby("horizon_hours").size().to_dict(), {1: 4, 3: 4})


class Experiment6ValidationTests(unittest.TestCase):
    def test_purge_removes_boundary_and_retains_safe_sample(self):
        timestamps = pd.to_datetime(
            ["2023-01-01 00:00", "2023-01-01 01:00", "2023-01-01 02:00"]
        )
        retained = experiment6.purge_training_samples(
            timestamps, validation_start=pd.Timestamp("2023-01-01 03:00"), horizon_hours=1
        )

        self.assertEqual(list(retained), [timestamps[0], timestamps[1]])

    def test_longer_horizon_purges_at_least_as_many_samples(self):
        timestamps = pd.date_range("2023-01-01", periods=30, freq="h")
        validation_start = timestamps[-1] + pd.Timedelta(hours=1)
        short = experiment6.purge_training_samples(timestamps, validation_start, 1)
        long = experiment6.purge_training_samples(timestamps, validation_start, 24)

        self.assertGreaterEqual(len(short), len(long))
        self.assertTrue((long + pd.Timedelta(hours=24) < validation_start).all())

    def test_metrics_handle_single_class_auc_and_reject_invalid_probabilities(self):
        metrics = experiment6.calculate_horizon_metrics([1, 1], [0.8, 0.7])
        self.assertTrue(np.isnan(metrics["roc_auc"]))
        self.assertTrue(np.isnan(metrics["balanced_accuracy"]))
        self.assertEqual(metrics["positive_class_prevalence"], 1.0)
        self.assertEqual(metrics["majority_class_baseline_accuracy"], 1.0)

        for probabilities in ([0.2, np.nan], [-0.1, 0.9], [0.2, 1.1]):
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(ValueError):
                    experiment6.calculate_horizon_metrics([0, 1], probabilities)

    def test_probability_metrics_are_present_for_valid_inputs(self):
        metrics = experiment6.calculate_horizon_metrics([0, 1, 1, 0], [0.1, 0.8, 0.6, 0.4])

        self.assertIn("log_loss", metrics)
        self.assertIn("brier_score", metrics)
        self.assertIn("ece_10", metrics)
        self.assertTrue(np.isfinite(metrics["log_loss"]))
        self.assertTrue(np.isfinite(metrics["brier_score"]))

    def test_fold_model_fits_only_training_features(self):
        train = pd.DataFrame({"feature": [1.0, 2.0]}, index=pd.date_range("2023-01-01", periods=2, freq="h"))
        validation = pd.DataFrame({"feature": [3.0]}, index=pd.date_range("2023-01-02", periods=1, freq="h"))
        captured = {}

        class PipelineSpy:
            def fit(self, features, labels):
                captured["fit_index"] = features.index
                return self

            def predict_proba(self, features):
                captured["predict_index"] = features.index
                return np.array([[0.4, 0.6]])

        model = {"model": "hist_gradient_boosting", "features": ["feature"]}
        with patch.object(experiment4, "make_pipeline", return_value=PipelineSpy()):
            probabilities = experiment6.fit_fold_model(
                train, pd.Series([0, 1], index=train.index), validation, model
            )

        self.assertTrue(captured["fit_index"].equals(train.index))
        self.assertTrue(captured["predict_index"].equals(validation.index))
        np.testing.assert_array_equal(probabilities, [0.6])

    def test_config_has_exact_fixed_matrix_and_feature_counts(self):
        config = experiment6.load_experiment_config()

        self.assertEqual(config["horizons_hours"], [1, 3, 6, 12, 24])
        self.assertEqual([model["id"] for model in config["models"]], ["E00-HGB", "E08-B-HGB"])
        self.assertEqual(
            [len(experiment6._resolve_features(model)) for model in config["models"]],
            [18, 10],
        )

    def test_feature_frame_is_not_filtered_by_next_candle_target(self):
        index = pd.date_range("2023-01-01", periods=100, freq="h", tz="UTC")
        close = np.linspace(100, 110, len(index))
        open_values = close.copy()
        close[81] = open_values[81]
        hourly = pd.DataFrame(
            {
                "open": open_values,
                "high": np.maximum(open_values, close) + 1,
                "low": np.minimum(open_values, close) - 1,
                "close": close,
                "volume": np.ones(len(index)),
            },
            index=index,
        )
        feature_frame = experiment4.build_feature_frame(hourly)

        self.assertIn(index[80], feature_frame.index)
        self.assertFalse(any(column.startswith("target") for column in feature_frame.columns))
        self.assertEqual(len(experiment4.BASE_FEATURES), 18)
        self.assertEqual(
            len([feature for feature in experiment4.E08_FEATURES if feature != "body_pct"]),
            10,
        )


if __name__ == "__main__":
    unittest.main()