import json
import unittest
from pathlib import Path

import pandas as pd


CLASSIFICATION_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = CLASSIFICATION_DIR / "artifacts" / "experiment_003"


class Experiment3ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(ARTIFACT_DIR / "validation_experiment_metrics.csv")
        cls.ranking = pd.read_csv(ARTIFACT_DIR / "validation_experiment_ranking.csv")
        cls.bootstrap = pd.read_csv(ARTIFACT_DIR / "reversal_block_bootstrap.csv")
        cls.monthly = pd.read_csv(ARTIFACT_DIR / "reversal_by_month.csv")
        cls.regime = pd.read_csv(ARTIFACT_DIR / "reversal_by_volatility_regime.csv")
        cls.summary = json.loads(
            (
                CLASSIFICATION_DIR / "reports" / "experiment_003" / "experiment_003_summary.json"
            ).read_text()
        )

    def test_all_experiments_and_models_are_present(self):
        expected = {f"E{i:02d}" for i in range(1, 10)}
        expected |= {"E00-original", "E00-corrected"}
        self.assertTrue(expected.issubset(set(self.metrics["experiment"])))
        self.assertEqual(set(self.metrics["model"]), {"hist_gradient_boosting", "logistic_regression"})

    def test_validation_ranking_selects_e08(self):
        hgb = self.ranking[self.ranking["model"] == "hist_gradient_boosting"]
        self.assertEqual(hgb.iloc[0]["experiment"], "E08")
        self.assertEqual(self.summary["selected_experiment"], "E08")

    def test_reversal_block_bootstrap_is_positive(self):
        row = self.bootstrap.iloc[0]
        self.assertGreater(row["difference_red_minus_green"], 0.07)
        self.assertGreater(row["ci_low"], 0)

    def test_monthly_and_regime_reversal_are_stable(self):
        monthly_diff = (
            self.monthly.pivot(index="month", columns="current_candle", values="green_next_probability")
            .assign(difference=lambda frame: frame["red"] - frame["green"])
        )
        self.assertTrue((monthly_diff["difference"] > 0).all())

        regime_diff = (
            self.regime.pivot(index="volatility_regime", columns="current_candle", values="green_next_probability")
            .assign(difference=lambda frame: frame["red"] - frame["green"])
        )
        self.assertTrue((regime_diff["difference"] > 0).all())

    def test_split_row_counts(self):
        self.assertEqual(self.summary["train_rows"], 29467)
        self.assertEqual(self.summary["validation_rows"], 6314)
        self.assertEqual(self.summary["historical_test_rows"], 6315)


if __name__ == "__main__":
    unittest.main()
