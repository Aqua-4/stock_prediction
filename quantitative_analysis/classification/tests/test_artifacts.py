import json
import unittest
from pathlib import Path

import joblib
import pandas as pd


CLASSIFICATION_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = CLASSIFICATION_DIR / "artifacts"


class ClassificationArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((ARTIFACT_DIR / "run_summary.json").read_text())
        cls.predictions = pd.read_csv(
            ARTIFACT_DIR / "test_predictions.csv",
            parse_dates=["datetime"],
        )
        cls.test_metrics = pd.read_csv(ARTIFACT_DIR / "test_metrics.csv")
        cls.validation_metrics = pd.read_csv(
            ARTIFACT_DIR / "validation_model_selection.csv"
        )

    def test_chronological_split_is_complete_and_disjoint(self):
        splits = self.summary["split_dates"]
        train = splits["train"]
        validation = splits["validation"]
        test = splits["test"]

        self.assertLessEqual(train["end"], validation["start"])
        self.assertLessEqual(validation["end"], test["start"])
        self.assertEqual(
            train["rows"] + validation["rows"] + test["rows"],
            sum(split["rows"] for split in splits.values()),
        )

    def test_test_predictions_match_recorded_test_rows_and_are_sorted(self):
        test_split = self.summary["split_dates"]["test"]

        self.assertEqual(len(self.predictions), test_split["rows"])
        self.assertTrue(self.predictions["datetime"].is_monotonic_increasing)
        self.assertEqual(
            self.predictions["datetime"].min(),
            pd.Timestamp("2023-04-08 08:00:00+00:00"),
        )
        self.assertEqual(
            self.predictions["datetime"].max(),
            pd.Timestamp("2023-12-27 10:00:00+00:00"),
        )

    def test_saved_models_and_final_metrics_are_consistent(self):
        selected = self.summary["selected_model"]

        self.assertEqual(len(self.test_metrics), 3)
        self.assertIn(selected, set(self.test_metrics["model"]))
        self.assertEqual(len(self.validation_metrics), 3)

        selected_test = self.test_metrics.set_index("model").loc[selected]
        recorded = self.summary["test_metrics"]
        for metric, value in recorded.items():
            self.assertAlmostEqual(selected_test[metric], value)

        bundle = joblib.load(ARTIFACT_DIR / "selected_pipeline.joblib")
        self.assertEqual(bundle["model_name"], selected)
        self.assertEqual(bundle["threshold"], self.summary["validation_selected_threshold"])


if __name__ == "__main__":
    unittest.main()
