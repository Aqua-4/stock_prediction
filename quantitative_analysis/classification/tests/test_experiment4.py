import unittest

import numpy as np

from quantitative_analysis.classification.src import (
    task4_temporal_robustness as experiment4,
)


class Experiment4Tests(unittest.TestCase):
    def test_requested_models_and_correlated_feature_ablations_are_configured(self):
        configurations = {
            (configuration, model): features
            for configuration, model, features in experiment4.MODEL_CONFIGS
        }
        self.assertIn(("E00-corrected", "hist_gradient_boosting"), configurations)
        self.assertIn(("E08", "hist_gradient_boosting"), configurations)
        self.assertIn(("E08", "logistic_regression"), configurations)
        self.assertNotIn("body_pct", configurations[("E08-B-no-body_pct", "hist_gradient_boosting")])
        self.assertNotIn("candle_return", configurations[("E08-C-no-candle_return", "hist_gradient_boosting")])

    def test_probability_metrics_include_calibration_and_discrimination(self):
        metrics = experiment4.calculate_metrics(
            np.array([0, 1, 1, 0]),
            np.array([0.1, 0.8, 0.6, 0.4]),
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertIn("log_loss", metrics)
        self.assertIn("brier_score", metrics)
        self.assertIn("ece_10", metrics)

    def test_actual_fold_rows_are_strictly_chronological(self):
        frame = experiment4.load_model_frame()
        validation_rows = 0
        for _, validation_start, validation_end in experiment4.FOLDS:
            start = experiment4.pd.Timestamp(validation_start, tz="UTC")
            end = experiment4.pd.Timestamp(validation_end, tz="UTC")
            train = frame.loc[frame.index < start - experiment4.pd.Timedelta(hours=1)]
            validation = frame.loc[(frame.index >= start) & (frame.index < end)]
            self.assertGreater(len(train), 0)
            self.assertGreater(len(validation), 0)
            self.assertLess(
                train.index.max() + experiment4.pd.Timedelta(hours=1),
                validation.index.min(),
            )
            self.assertFalse(train.index.intersection(validation.index).size)
            validation_rows += len(validation)
        self.assertEqual(validation_rows, 17334)


if __name__ == "__main__":
    unittest.main()