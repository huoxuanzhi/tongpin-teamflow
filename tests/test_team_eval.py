import tempfile
import unittest
from pathlib import Path

from tongpin.teamflow import TeamFlowStore


class TeamEvaluationTests(unittest.TestCase):
    def test_demo_regression_set_meets_quality_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = TeamFlowStore(Path(temp_dir) / "team.sqlite3")
            result = store.evaluation(limit=3)

        self.assertEqual(36, result["sample_count"])
        self.assertGreaterEqual(result["top1_percent"], 85)
        self.assertGreaterEqual(result["recall_percent"], 95)
        self.assertGreaterEqual(result["kind_percent"], 80)
        self.assertGreaterEqual(result["positive_progress_percent"], 85)


if __name__ == "__main__":
    unittest.main()


