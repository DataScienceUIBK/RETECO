import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_runs
import scorer

try:
    import pytrec_eval
except ImportError:
    pytrec_eval = None


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def domain(self, name, qrels, track="track1_tempo", key="id", qrels_name="qrels_dev.txt"):
        root = self.root / "data" / track / name
        self.write(root / qrels_name, qrels)
        self.write(root / "documents.jsonl", "".join(
            json.dumps({key: doc, "content": ""}) + "\n" for doc in ("good", "other")))

    def runfile(self, name, content, track="track1_tempo", sub="1a"):
        return self.write(self.root / "runs" / track / name / f"run_{sub}_dev.trec", content)

    def test_rank_order_unknown_and_duplicates(self):
        path = self.write(self.root / "run", (
            "q Q0 good 4 99 tag\nq Q0 good 2 1 tag\n"
            "q Q0 missing 1 100 tag\nq Q0 other 3 1 tag\n"
            "unknown Q0 good 1 1 tag\n"))
        run, counts = score_runs.read_run(path, {"q"}, {"good", "other"})
        self.assertEqual(list(run["q"]), ["good", "other"])
        self.assertEqual(counts, {"unknown_topics": 1, "unknown_documents": 1,
                                  "duplicate_documents": 1})

    def test_invalid_runs(self):
        for line in ("q Q0 x 1 nan tag\n", "q Q0 x 0 1 tag\n",
                     "q Q0 x 1 1 tag\nq Q0 y 1 0 tag\n", "bad\n"):
            with self.subTest(line=line):
                path = self.write(self.root / "run", line)
                with self.assertRaises(ValueError):
                    score_runs.read_run(path, {"q"}, {"x"})

    def test_qrels_validation(self):
        for qrels in ("", "q 0 d nope\n", "q 0 d -1\n", "q 0 d 1\nq 0 d 0\n"):
            with self.subTest(qrels=qrels):
                with self.assertRaises(ValueError):
                    score_runs.read_qrels(self.write(self.root / "qrels", qrels))

    def test_approximate_scorer_missing_topics_and_duplicates(self):
        qrels = self.write(self.root / "qrels", "q1 0 good 1\nq2 0 good 1\n")
        run = self.write(self.root / "run", "q1 Q0 good 1 2 tag\nq1 Q0 good 2 1 tag\n")
        cmd = [sys.executable, str(Path(scorer.__file__)), "--track", "2",
               "--qrels", str(qrels), "--run", str(run), "--json"]
        result = json.loads(subprocess.check_output(cmd, text=True))
        self.assertEqual(result["num_topics"], 2)
        self.assertEqual(result["nDCG@10"], 0.5)

    def test_checker_orders_by_rank(self):
        path = self.write(self.root / "run", "q Q0 a 2 1 tag\nq Q0 b 1 2 tag\n")
        checker = Path(scorer.__file__).with_name("format_checker.py")
        result = subprocess.run([sys.executable, str(checker), str(path)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("warnings: 0", result.stdout)

    def test_checker_empty_nonfinite_and_duplicate(self):
        checker = Path(scorer.__file__).with_name("format_checker.py")
        for content in ("", "q Q0 a 1 nan tag\n"):
            path = self.write(self.root / "run", content)
            result = subprocess.run([sys.executable, str(checker), str(path)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
        path = self.write(self.root / "run", "q Q0 a 1 2 tag\nq Q0 a 2 1 tag\n")
        result = subprocess.run([sys.executable, str(checker), str(path)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("duplicate docid", result.stdout)

    @unittest.skipUnless(pytrec_eval, "pytrec_eval not installed")
    def test_missing_topics_domains_and_macro_average(self):
        self.domain("a", "q1 0 good 1\nq2 0 good 1\n")
        self.domain("b", "q3 0 good 1\n")
        self.runfile("a", "q1 Q0 good 1 5 tag\n")
        result = score_runs.score_release(self.root / "data", self.root / "runs",
                                          "1a", "dev", None,
                                          pytrec_eval.RelevanceEvaluator)
        self.assertEqual(result["per_domain"]["a"]["ndcg_cut_10"], 0.5)
        self.assertEqual(result["per_domain"]["b"]["ndcg_cut_10"], 0)
        self.assertFalse(result["per_domain"]["b"]["run_present"])
        self.assertEqual(result["macro_ndcg_cut_10"], 0.25)
        partial = score_runs.score_release(self.root / "data", self.root / "runs",
                                           "1a", "dev", ["a"],
                                           pytrec_eval.RelevanceEvaluator)
        self.assertTrue(partial["partial_domains"])
        self.assertEqual(partial["macro_ndcg_cut_10"], 0.5)

    @unittest.skipUnless(pytrec_eval, "pytrec_eval not installed")
    def test_pytrec_graded_ndcg_and_rank_ties(self):
        self.domain("a", "q 0 good 2\nq 0 other 1\n")
        self.runfile("a", "q Q0 other 2 10 tag\nq Q0 good 1 10 tag\n")
        result = score_runs.score_release(self.root / "data", self.root / "runs",
                                          "1a", "dev", None,
                                          pytrec_eval.RelevanceEvaluator)
        self.assertAlmostEqual(result["macro_ndcg_cut_10"], 1.0)
        self.runfile("a", "q Q0 other 1 10 tag\nq Q0 good 2 10 tag\n")
        result = score_runs.score_release(self.root / "data", self.root / "runs",
                                          "1a", "dev", None,
                                          pytrec_eval.RelevanceEvaluator)
        self.assertAlmostEqual(result["macro_ndcg_cut_10"],
                               (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))

    @unittest.skipUnless(pytrec_eval, "pytrec_eval not installed")
    def test_cleaned_run_matches_direct_pytrec_eval(self):
        self.domain("a", "q 0 good 1\nq 0 other 0\n")
        self.runfile("a", "q Q0 missing 1 9 tag\nq Q0 other 2 8 tag\n"
                          "q Q0 other 3 7 tag\nq Q0 good 4 6 tag\n")
        result = score_runs.score_release(self.root / "data", self.root / "runs",
                                          "1a", "dev", None,
                                          pytrec_eval.RelevanceEvaluator)
        expected = pytrec_eval.RelevanceEvaluator(
            {"q": {"good": 1, "other": 0}}, {"ndcg_cut.10"}
        ).evaluate({"q": {"other": 2.0, "good": 1.0}})["q"]["ndcg_cut_10"]
        domain = result["per_domain"]["a"]
        self.assertAlmostEqual(domain["ndcg_cut_10"], expected)
        self.assertEqual(domain["unknown_documents"], 1)
        self.assertEqual(domain["duplicate_documents"], 1)

    @unittest.skipUnless(pytrec_eval, "pytrec_eval not installed")
    def test_randomized_scores_match_pytrec(self):
        rng = random.Random(2027)
        for case in range(50):
            docs = [f"d{i}" for i in range(rng.randint(2, 25))]
            grades = {doc: rng.randint(0, 3) for doc in docs}
            rng.shuffle(docs)
            run = {"q": {doc: float(len(docs) - i) for i, doc in enumerate(docs)}}
            qrels = {"q": grades, "missing": {"d0": 1}}
            expected = pytrec_eval.RelevanceEvaluator(
                qrels, {"ndcg_cut.10"}).evaluate(run)["q"]["ndcg_cut_10"] / 2
            with self.subTest(case=case):
                self.assertAlmostEqual(
                    score_runs.score_domain(qrels, run, pytrec_eval.RelevanceEvaluator),
                    expected)

    @unittest.skipUnless(pytrec_eval, "pytrec_eval not installed")
    def test_sample_data_cli_smoke(self):
        # Sample contains only positive evidence: this tests formats, not retrieval.
        samples = Path(__file__).resolve().parents[2] / "docs" / "sample_data"
        for track, sub in (("track1_tempo", "1a"), ("track2_recor", "2a")):
            with self.subTest(track=track):
                source = samples / track
                domain = self.root / "data" / track / "sample"
                domain.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / "documents.jsonl", domain / "documents.jsonl")
                shutil.copyfile(source / "qrels.txt", domain / "qrels_dev.txt")
                qrels = score_runs.read_qrels(domain / "qrels_dev.txt")
                lines = []
                for qid, docs in qrels.items():
                    for rank, docid in enumerate(docs, 1):
                        lines.append(f"{qid} Q0 {docid} {rank} {1000-rank} sample\n")
                self.runfile("sample", "".join(lines), track=track, sub=sub)
                cmd = [sys.executable, str(Path(score_runs.__file__)),
                       "--data", str(self.root / "data"), "--runs", str(self.root / "runs"),
                       "--subtrack", sub, "--split", "dev"]
                result = json.loads(subprocess.check_output(cmd, text=True))
                self.assertAlmostEqual(result["macro_ndcg_cut_10"], 1.0)
                self.assertEqual(result["per_domain"]["sample"]["unknown_documents"], 0)

    @unittest.skipUnless(pytrec_eval, "pytrec_eval not installed")
    def test_track1b_and_track2_layout(self):
        self.domain("steps", "s 0 good 1\n", qrels_name="qrels_steps_dev.txt")
        self.runfile("steps", "s Q0 good 1 1 tag\n", sub="1b")
        self.domain("conv", "c_turn_1 0 good 1\n", track="track2_recor", key="doc_id")
        self.runfile("conv", "c_turn_1 Q0 good 1 1 tag\n", track="track2_recor", sub="2c")
        for sub in ("1b", "2c"):
            result = score_runs.score_release(self.root / "data", self.root / "runs",
                                              sub, "dev", None,
                                              pytrec_eval.RelevanceEvaluator)
            self.assertEqual(result["macro_ndcg_cut_10"], 1.0)

    @unittest.skipUnless(pytrec_eval, "pytrec_eval not installed")
    def test_cli_and_missing_run_error(self):
        self.domain("a", "q 0 good 1\n")
        cmd = [sys.executable, str(Path(score_runs.__file__)),
               "--data", str(self.root / "data"), "--runs", str(self.root / "runs"),
               "--subtrack", "1a", "--split", "dev"]
        missing = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("no run files found", missing.stderr)
        self.runfile("a", "q Q0 good 1 1 tag\n")
        output = subprocess.check_output(cmd, text=True)
        self.assertEqual(json.loads(output)["macro_ndcg_cut_10"], 1.0)


if __name__ == "__main__":
    unittest.main()
