"""Cache integration tests with a tiny in-memory retriever (no JDK required)."""
import contextlib
import importlib.metadata
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "official_baseline.py"
spec = importlib.util.spec_from_file_location("baseline_under_test", SCRIPT)
baseline = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"pytrec_eval": types.ModuleType("pytrec_eval"),
                              "tqdm": types.SimpleNamespace(tqdm=lambda x, **kw: x)}):
    spec.loader.exec_module(baseline)


class FakeBM25:
    searches = []
    fail_after = None
    indexes = 0

    def __init__(self, documents, ids):
        FakeBM25.indexes += 1

    def search(self, queries, qids, desc=""):
        if self.fail_after is not None and len(self.searches) >= self.fail_after:
            raise RuntimeError("simulated interruption")
        self.searches.append(desc)
        return {qid: {"d1": 1.0} for qid in qids}


def fake_metrics(scores, qrels):
    return {"NDCG@10": 1.0, "MAP@10": 1.0, "Recall@10": 1.0,
            "MRR": 1.0, "num_topics": len(scores)}


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.domain = self.data / "track1_tempo" / "iota"
        self.domain.mkdir(parents=True)
        (self.data / "track2_recor").mkdir()
        self.out = self.root / "out"
        self.write("documents.jsonl", {"id": "d1", "content": "text"})
        for split in ("train", "dev"):
            self.write(f"examples_{split}.jsonl",
                       {"id": f"q_{split}", "query": "test", "gold_ids": ["d1"]})
            self.write(f"steps_{split}.jsonl",
                       {"id": f"q_{split}", "query": "test", "steps": [
                           {"step_id": f"s_{split}", "step_instruction": "test",
                            "gold_ids": ["d1"]}]})
        FakeBM25.searches, FakeBM25.fail_after, FakeBM25.indexes = [], None, 0

    def write(self, name, obj):
        (self.domain / name).write_text(json.dumps(obj) + "\n", encoding="utf-8")

    def run_baseline(self, splits, out=None):
        argv = ["official_baseline.py", "--data", str(self.data), "--out",
                str(out or self.out), "--track1", "iota", "--track2",
                "--splits", *splits]
        with patch.object(sys, "argv", argv), patch.object(baseline, "OfficialBM25", FakeBM25), \
             patch.object(baseline, "calculate_retrieval_metrics", fake_metrics), \
             contextlib.redirect_stdout(io.StringIO()):
            baseline.main()

    def results(self, out=None):
        return json.loads(((out or self.out) / "track1_tempo" / "iota" /
                           "results.json").read_text())

    def test_sequential_splits_match_combined_and_reuse(self):
        self.run_baseline(["train"])
        self.assertEqual(len(FakeBM25.searches), 2)
        self.run_baseline(["dev"])
        self.assertEqual(len(FakeBM25.searches), 4)
        self.assertEqual(set(self.results()), {"1a_train", "1a_dev", "1b_train", "1b_dev"})
        self.run_baseline(["train", "dev"])
        self.assertEqual(len(FakeBM25.searches), 4)
        self.assertEqual(FakeBM25.indexes, 2)
        combined = self.root / "combined"
        self.run_baseline(["train", "dev"], combined)
        self.assertEqual(self.results(), self.results(combined))
        self.assertEqual(json.loads((self.out / "summary.json").read_text()),
                         json.loads((combined / "summary.json").read_text()))
        for sub in ("1a", "1b"):
            for split in ("train", "dev"):
                relative = Path("track1_tempo") / "iota" / f"run_{sub}_{split}.trec"
                self.assertEqual((self.out / relative).read_bytes(),
                                 (combined / relative).read_bytes())

    def test_interruption_resumes_completed_jobs(self):
        FakeBM25.fail_after = 1
        with self.assertRaises(RuntimeError):
            self.run_baseline(["train", "dev"])
        self.assertEqual(len(self.results()), 1)
        FakeBM25.fail_after = None
        self.run_baseline(["train", "dev"])
        self.assertEqual(len(FakeBM25.searches), 4)
        self.assertEqual(len(self.results()), 4)

    def test_inputs_environment_and_artifacts_invalidate(self):
        self.run_baseline(["train", "dev"])
        self.write("examples_dev.jsonl",
                   {"id": "changed", "query": "changed", "gold_ids": ["d1"]})
        self.run_baseline(["dev"])
        self.assertEqual(len(FakeBM25.searches), 5)
        self.assertIn("changed", (self.out / "track1_tempo/iota/run_1a_dev.trec").read_text())
        (self.out / "track1_tempo/iota/run_1b_train.trec").unlink()
        self.run_baseline(["train"])
        self.assertEqual(len(FakeBM25.searches), 6)
        self.write("documents.jsonl", {"id": "d1", "content": "changed"})
        self.run_baseline(["dev"])
        self.assertEqual(len(FakeBM25.searches), 8)
        self.assertEqual(set(self.results()), {"1a_dev", "1b_dev"})
        with patch.object(baseline, "cache_environment", return_value={"changed": True}):
            self.run_baseline(["dev"])
        self.assertEqual(len(FakeBM25.searches), 10)

    def test_legacy_and_corrupt_cache_are_not_trusted(self):
        path = self.out / "track1_tempo" / "iota"
        path.mkdir(parents=True)
        (path / "results.json").write_text('{"1a_train":{"NDCG@10":999}}')
        self.run_baseline(["train"])
        self.assertEqual(len(FakeBM25.searches), 2)
        (path / "cache_metadata.json").write_text("{")
        self.run_baseline(["train"])
        self.assertEqual(len(FakeBM25.searches), 4)

    def test_changed_metrics_or_run_are_not_trusted(self):
        self.run_baseline(["train"])
        path = self.out / "track1_tempo" / "iota"
        entry = json.loads((path / "results.json").read_text())
        entry["1a_train"]["NDCG@10"] = 0.123
        (path / "results.json").write_text(json.dumps(entry))
        (path / "run_1b_train.trec").write_text("tampered\n")
        self.run_baseline(["train"])
        self.assertEqual(len(FakeBM25.searches), 4)
        self.assertEqual(self.results()["1a_train"]["NDCG@10"], 1.0)

    def test_unrequested_stale_split_removed_from_summary(self):
        self.run_baseline(["train", "dev"])
        self.write("examples_train.jsonl",
                   {"id": "new_train", "query": "changed", "gold_ids": ["d1"]})
        self.run_baseline(["dev"])
        self.assertEqual(len(FakeBM25.searches), 4)
        self.assertNotIn("1a_train", self.results())
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertNotIn("1a_train", summary["macro_average"]["track1_tempo"])
        self.assertTrue((self.out / "track1_tempo/iota/run_1a_train.trec").exists())
        self.run_baseline(["train"])
        self.assertEqual(len(FakeBM25.searches), 5)

    def test_conversational_subtracks_share_input_but_are_cached_separately(self):
        domain = self.data / "track2_recor" / "drones"
        domain.mkdir(parents=True)
        (domain / "documents.jsonl").write_text(
            json.dumps({"doc_id": "d1", "content": "text"}) + "\n")
        for split in ("train", "dev"):
            (domain / f"benchmark_{split}.json").write_text(json.dumps([{
                "id": "conversation", "turns": [{"turn_id": 1, "query": "test",
                    "conversation_history": "history", "gold_doc_ids": ["d1"]}]}]))
        argv = ["official_baseline.py", "--data", str(self.data), "--out", str(self.out),
                "--track1", "--track2", "drones", "--splits", "dev"]
        with patch.object(sys, "argv", argv), patch.object(baseline, "OfficialBM25", FakeBM25), \
             patch.object(baseline, "calculate_retrieval_metrics", fake_metrics), \
             contextlib.redirect_stdout(io.StringIO()):
            baseline.main()
            baseline.main()
        self.assertEqual(len(FakeBM25.searches), 2)
        entry = json.loads((self.out / "track2_recor/drones/results.json").read_text())
        self.assertEqual(set(entry), {"2a_dev", "2a_hist_dev"})


if __name__ == "__main__":
    unittest.main()
