import csv
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


spec = importlib.util.spec_from_file_location(
    "evaluate_te", Path(__file__).resolve().parents[1] / "scripts" / "evaluate_te.py"
)
te = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)


class TestTE(unittest.TestCase):
    def setUp(self):
        self.items = [
            {"sequence": "first_description_1", "task": "description", "reference": "A", "candidate": "A"},
            {"sequence": "future_1", "task": "future", "reference": "B", "candidate": "B"},
        ]

    def test_gpt4o_scoring_and_summary(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="[[5,5,5],[0,0,0,0]]"))]
        )
        records = te.score_batch(client, "gpt-4o", self.items, 1800, 1)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["model"], "gpt-4o")
        self.assertEqual([r["te"] for r in records], [100, 0])
        summary = te.summarize("SatMind", records)
        self.assertAlmostEqual(summary["overall"]["te"], 42.8571)
        with tempfile.TemporaryDirectory() as directory:
            te.write_summary(Path(directory), [summary], "gpt-4o")
            payload = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(payload["judge_model"], "gpt-4o")
            with (Path(directory) / "summary.csv").open() as handle:
                self.assertIn("overall_te", next(csv.DictReader(handle)))

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            te.parse_score_array("[[6,0,0],[0,0,0,0]]", self.items)

    def test_missing_task_has_no_overall(self):
        records = [{"task": "description", "te": 100, "tc": 5, "std": 5, "hd": 5}]
        self.assertIsNone(te.summarize("SatMind", records)["overall"]["te"])
