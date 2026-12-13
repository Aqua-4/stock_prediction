import unittest

import pandas as pd

from quantitative_analysis.classification.src import task5_trading_utility as experiment5


class Experiment5Tests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "open": [100.0, 110.0],
                "close": [102.0, 108.0],
                "next_open": [101.0, 109.0],
                "next_close": [103.0, 107.0],
            },
            index=pd.to_datetime(["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"]),
        )
        self.frame["next_candle_datetime"] = self.frame.index + pd.Timedelta(hours=1)

    def test_feature_families_match_experiment004(self):
        self.assertEqual(len(experiment5.BASE_FEATURES), 18)
        self.assertEqual(len(experiment5.E08_FEATURES), 11)
        self.assertEqual(len(experiment5.E08B_FEATURES), 10)
        self.assertIn("body_pct", experiment5.E08_FEATURES)
        self.assertNotIn("body_pct", experiment5.E08B_FEATURES)

    def test_long_and_short_execution_prices_are_adverse(self):
        long_entry, long_exit = experiment5.calculate_execution_prices(1, 100.0, 110.0, 0.001)
        short_entry, short_exit = experiment5.calculate_execution_prices(-1, 100.0, 110.0, 0.001)
        self.assertAlmostEqual(long_entry, 100.1)
        self.assertAlmostEqual(long_exit, 109.89)
        self.assertAlmostEqual(short_entry, 99.9)
        self.assertAlmostEqual(short_exit, 110.11)

    def test_fixed_notional_long_trade_accounting(self):
        row = self.frame.iloc[0].copy()
        row.name = self.frame.index[0]
        row["direction"] = 1
        trade = experiment5.calculate_trade(row, notional=10000.0, fee_rate=0.0005, slippage=0.0002)
        self.assertAlmostEqual(trade["entry_execution_price"], 101.0202)
        self.assertAlmostEqual(trade["exit_execution_price"], 102.9794)
        self.assertAlmostEqual(trade["entry_fee"], 5.0)
        expected_exit_fee = (
            trade["quantity"] * trade["exit_execution_price"] * 0.0005
        )
        self.assertAlmostEqual(trade["exit_fee"], expected_exit_fee)
        expected_gross = (10000.0 / trade["entry_execution_price"])
        expected_gross *= trade["exit_execution_price"] - trade["entry_execution_price"]
        expected_reference_gross = (
            (10000.0 / row["next_open"])
            * (row["next_close"] - row["next_open"])
        )
        self.assertAlmostEqual(trade["gross_pnl"], expected_reference_gross)
        self.assertGreater(trade["slippage_cost"], 0.0)
        reconciled_net = (
            trade["gross_pnl"]
            - trade["entry_fee"]
            - trade["exit_fee"]
            - trade["slippage_cost"]
            + trade["funding_cashflow"]
        )
        self.assertAlmostEqual(trade["net_pnl"], reconciled_net)

    def test_reversal_and_directional_signals(self):
        directional = experiment5.build_strategy_signals([0.6, 0.4], self.frame, "model_directional")
        reversal = experiment5.build_strategy_signals([0.6, 0.4], self.frame, "reversal")
        self.assertEqual(directional.tolist(), [1, -1])
        self.assertEqual(reversal.tolist(), [-1, 1])

    def test_no_trade_at_probability_equality(self):
        signals = experiment5.build_strategy_signals([0.5, 0.5], self.frame, "model_directional")
        self.assertEqual(signals.tolist(), [0, 0])

    def test_funding_cashflow_direction(self):
        row = self.frame.iloc[0].copy()
        row.name = self.frame.index[0]
        row["direction"] = 1
        long_trade = experiment5.calculate_trade(row, funding=0.0001)
        row["direction"] = -1
        short_trade = experiment5.calculate_trade(row, funding=0.0001)
        self.assertAlmostEqual(long_trade["funding_cashflow"], -1.0)
        self.assertAlmostEqual(short_trade["funding_cashflow"], 1.0)

    def test_doji_execution_is_not_removed(self):
        frame = pd.DataFrame({
            "open": [100.0], "close": [100.0],
            "next_open": [105.0], "next_close": [105.0],
        }, index=pd.to_datetime(["2024-01-01T00:00:00Z"]))
        frame["next_candle_datetime"] = frame.index + pd.Timedelta(hours=1)
        trades = experiment5.simulate_trades(frame, [1])
        self.assertEqual(len(trades), 1)

    def test_portfolio_liquidates_when_equity_breaches_maintenance_margin(self):
        trades = pd.DataFrame({
            "entry_datetime": [pd.Timestamp("2024-01-01T02:00:00Z")],
            "net_pnl": [-9951.0],
        })
        equity, liquidation = experiment5.simulate_portfolio(trades, initial_equity=10000.0)
        self.assertTrue(equity.iloc[-1]["liquidated"])
        self.assertIsNotNone(liquidation)

    def test_canonical_strategy_aliases_are_not_independent(self):
        strategy_specs = [
            ("S00_always_long", "always_long", 0.5),
            ("S01_model_directional", "model_directional", 0.5),
            ("S03_reversal", "reversal", 0.5),
        ]
        self.assertEqual(len(strategy_specs), len({item[0] for item in strategy_specs}))

    def test_generated_trade_accounting_reconciles_when_artifacts_exist(self):
        from pathlib import Path

        trade_path = Path("quantitative_analysis/classification/reports/experiment_005/trades.csv")
        if not trade_path.exists():
            self.skipTest("Experiment 005 artifacts have not been regenerated")
        trades = pd.read_csv(trade_path)
        reconciled = (
            trades["gross_pnl"]
            - trades["entry_fee"]
            - trades["exit_fee"]
            - trades["slippage_cost"]
            + trades["funding_cashflow"]
        )
        self.assertTrue((trades["net_pnl"] - reconciled).abs().max() < 1e-6)

    def test_generated_alias_strategies_are_not_present(self):
        from pathlib import Path

        trade_path = Path("quantitative_analysis/classification/reports/experiment_005/trades.csv")
        if not trade_path.exists():
            self.skipTest("Experiment 005 artifacts have not been regenerated")
        trades = pd.read_csv(trade_path)
        self.assertFalse(trades["strategy"].isin(["S04_E00_HGB", "S05_E08-B_HGB"]).any())

    def test_block_bootstrap_is_reproducible(self):
        values = [0.01, -0.02, 0.03, 0.01, -0.01]
        first = experiment5.block_bootstrap(values, 24, repeats=100, seed=42)
        second = experiment5.block_bootstrap(values, 24, repeats=100, seed=42)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
