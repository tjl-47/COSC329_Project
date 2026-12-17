import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluate import FEATURES, load_data, run_cross_validation, summarize


class EvaluationTests(unittest.TestCase):
    def test_load_data_accepts_binary_labels_and_rejects_invalid_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.csv"
            data = pd.DataFrame({
                **{feature: [0.0, 1.0] for feature in FEATURES},
                "at_risk": [0, 1],
            })
            data.to_csv(path, index=False)

            x, y = load_data(path)
            self.assertEqual(x.shape, (2, len(FEATURES)))
            self.assertEqual(y.tolist(), [0, 1])

            data["at_risk"] = [0, 2]
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "at_risk"):
                load_data(path)

    def test_two_fold_run_evaluates_all_models_and_metrics(self):
        labels = pd.Series([index % 2 for index in range(60)])
        features = pd.DataFrame({
            feature: [((index * (column + 3)) % 31) / 31 for index in range(60)]
            for column, feature in enumerate(FEATURES)
        })
        features["assessment_submission_rate"] += labels

        fold_metrics = run_cross_validation(
            features,
            labels,
            trials=1,
            folds=2,
            seed=42,
        )
        summary = summarize(fold_metrics)

        self.assertEqual(len(fold_metrics), 10)
        self.assertEqual(fold_metrics["model"].nunique(), 5)
        self.assertEqual(set(fold_metrics.groupby("model").size()), {2})
        for metric in ("precision", "recall", "f1", "roc_auc"):
            values = pd.to_numeric(fold_metrics[metric], errors="coerce")
            self.assertTrue(values.notna().all(), metric)
            self.assertTrue(values.between(0, 1).all(), metric)

        self.assertEqual(len(summary), 5)
        self.assertIn("roc_auc_mean", summary.columns)
        self.assertIn("roc_auc_std", summary.columns)


if __name__ == "__main__":
    unittest.main()
