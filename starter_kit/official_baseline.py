#!/usr/bin/env python3
"""RETECO official BM25 baseline -- upstream code, run over the RETECO release.

Retrieval is the *verbatim* `retrieval_bm25` from the official benchmark repos
(github.com/tempo-bench/Tempo and github.com/RECOR-Benchmark/RECOR, which ship
byte-identical implementations): the Lucene analyzer via pyserini, gensim's
LuceneBM25Model with k1=0.9 / b=0.4, top-1000 cut. Scoring is the upstream
`calculate_retrieval_metrics`, i.e. pytrec_eval with ndcg_cut/map_cut/recall/P
and recip_rank.

Query construction follows upstream exactly:
  1a  examples['query']
  1b  f"{base_query}\n\nStep: {step_instruction}"      (Tempo/run_step.py)
  2a  turn['query'], topic id "{conv_id}_turn_{turn_id}" (RECOR/run_retrieval.py)

The corpus is analysed and indexed once per domain and reused for both splits,
which is the only deviation from upstream's per-invocation flow -- it changes
nothing about the scores, only the wall clock.

Usage:
    JAVA_HOME=... JVM_PATH=... python official_baseline.py \
        --data ../../reteco_data --out ../../baselines --splits train dev

--data defaults to a reteco_data folder next to the repository.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from collections import defaultdict

import pytrec_eval
from tqdm import tqdm

K_VALUES = [1, 5, 10, 25, 50, 100]


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def cache_environment():
    """Changes to implementation or dependency versions invalidate all jobs."""
    versions = {}
    for package in ("pytrec_eval", "pytrec-eval-terrier", "pyserini", "gensim", "numpy", "scipy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"script": file_hash(__file__), "python": platform.python_version(),
            "packages": versions, "java_home": os.environ.get("JAVA_HOME"),
            "jvm_path": os.environ.get("JVM_PATH")}


def atomic_write(path, write):
    """Replace a file only after its complete contents have been written."""
    directory = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=".reteco-", dir=directory, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_cache(path):
    try:
        with open(path, encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def task_path(ddir, sub, split):
    prefix = {"1a": "examples", "1b": "steps", "2a": "benchmark",
              "2a_hist": "benchmark"}[sub]
    ext = "json" if prefix == "benchmark" else "jsonl"
    return os.path.join(ddir, f"{prefix}_{split}.{ext}")


def job_fingerprint(ddir, sub, split, environment, hashes):
    paths = (os.path.join(ddir, "documents.jsonl"), task_path(ddir, sub, split))
    for path in paths:
        if path not in hashes:
            hashes[path] = file_hash(path)
    return object_hash({"environment": environment,
                        "inputs": [hashes[path] for path in paths],
                        "subtrack": sub, "split": split})


# ---------------------------------------------------------------------------
# Upstream scoring (Tempo/retrievers.py :: calculate_retrieval_metrics, and the
# byte-identical copy in RECOR/experiments/retrieval/retrievers.py), trimmed to
# the metrics RETECO reports -- the oracle-reranker block is upstream diagnostic
# output and is not part of the official RETECO leaderboard.
# ---------------------------------------------------------------------------
def calculate_retrieval_metrics(results, qrels, k_values=K_VALUES):
    ndcg, _map, recall, precision = {}, {}, {}, {}
    mrr = {"MRR": 0}
    for k in k_values:
        ndcg[f"NDCG@{k}"] = 0.0
        _map[f"MAP@{k}"] = 0.0
        recall[f"Recall@{k}"] = 0.0
        precision[f"P@{k}"] = 0.0

    ks = ",".join(str(k) for k in k_values)
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {f"map_cut.{ks}", f"ndcg_cut.{ks}", f"recall.{ks}", f"P.{ks}",
                "recip_rank"})
    scores = evaluator.evaluate(results)
    if not scores:
        return {}

    for qid in scores:
        for k in k_values:
            ndcg[f"NDCG@{k}"] += scores[qid][f"ndcg_cut_{k}"]
            _map[f"MAP@{k}"] += scores[qid][f"map_cut_{k}"]
            recall[f"Recall@{k}"] += scores[qid][f"recall_{k}"]
            precision[f"P@{k}"] += scores[qid][f"P_{k}"]
        mrr["MRR"] += scores[qid]["recip_rank"]

    n = len(scores)
    for k in k_values:
        ndcg[f"NDCG@{k}"] = round(ndcg[f"NDCG@{k}"] / n, 5)
        _map[f"MAP@{k}"] = round(_map[f"MAP@{k}"] / n, 5)
        recall[f"Recall@{k}"] = round(recall[f"Recall@{k}"] / n, 5)
        precision[f"P@{k}"] = round(precision[f"P@{k}"] / n, 5)
    mrr["MRR"] = round(mrr["MRR"] / n, 5)
    return {**ndcg, **_map, **recall, **precision, **mrr, "num_topics": n}


# ---------------------------------------------------------------------------
# Upstream retrieval (retrieval_bm25), split so the index is built once.
# ---------------------------------------------------------------------------
JDK_HELP = """official_baseline.py needs a Java 21 JDK for pyserini's Lucene analyzer ({err}).
Install one, e.g.  conda install -c conda-forge openjdk=21  (or apt install openjdk-21-jdk), then
  export JAVA_HOME=/path/to/jdk
  export JVM_PATH=$JAVA_HOME/lib/server/libjvm.so
No Java? run_release.py is a dependency-free starter (lower scores, not the reference numbers)."""


class OfficialBM25:
    def __init__(self, documents, doc_ids):
        try:
            from pyserini import analysis
        except Exception as e:  # pyjnius raises a bare Exception when no JDK is found
            sys.exit(JDK_HELP.format(err=e))
        from gensim.corpora import Dictionary
        from gensim.models import LuceneBM25Model
        from gensim.similarities import SparseMatrixSimilarity

        self.analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
        self.doc_ids = doc_ids
        corpus = [self.analyzer.analyze(x) for x in
                  tqdm(documents, desc="  analyze corpus", unit="doc", leave=False)]
        self.dictionary = Dictionary(corpus)
        self.model = LuceneBM25Model(dictionary=self.dictionary, k1=0.9, b=0.4)
        bm25_corpus = self.model[list(map(self.dictionary.doc2bow, corpus))]
        self.index = SparseMatrixSimilarity(
            bm25_corpus, num_docs=len(corpus), num_terms=len(self.dictionary),
            normalize_queries=False, normalize_documents=False)

    def search(self, queries, query_ids, desc=""):
        all_scores = {}
        for qid, query in tqdm(list(zip(query_ids, queries)), desc=desc,
                               unit="q", leave=False):
            toks = self.analyzer.analyze(query)
            sims = self.index[self.model[self.dictionary.doc2bow(toks)]].tolist()
            pairs = sorted(zip(self.doc_ids, sims), key=lambda x: x[1],
                           reverse=True)[:1000]
            all_scores[str(qid)] = {d: s for d, s in pairs}
        return all_scores


# ------------------------------------------------------------------ loaders --
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_corpus(path, key):
    ids, texts = [], []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                d = json.loads(ln)
                ids.append(d[key])
                texts.append(d["content"])
    return ids, texts


def topics_1a(domain_dir, split):
    recs = read_jsonl(os.path.join(domain_dir, f"examples_{split}.jsonl"))
    gt = {r["id"]: {g: 1 for g in r["gold_ids"]} for r in recs}
    return [r["query"] for r in recs], [r["id"] for r in recs], gt


def topics_1b(domain_dir, split):
    recs = read_jsonl(os.path.join(domain_dir, f"steps_{split}.jsonl"))
    queries, ids, gt = [], [], {}
    for r in recs:
        for st in r["steps"]:
            # Tempo/run_step.py: combined_query = f"{base_query}\n\nStep: {step_text}"
            queries.append(f"{r['query']}\n\nStep: {st['step_instruction']}")
            ids.append(st["step_id"])
            gt[st["step_id"]] = {g: 1 for g in st["gold_ids"]}
    return queries, ids, gt


def _recor_topics(domain_dir, split, append_history):
    """RECOR/experiments/retrieval/ablation_eval.py query construction."""
    with open(os.path.join(domain_dir, f"benchmark_{split}.json"), encoding="utf-8") as f:
        convs = json.load(f)
    queries, ids, gt = [], [], {}
    for c in convs:
        for t in c["turns"]:
            gold = t.get("gold_doc_ids") or t.get("supporting_doc_ids") or []
            if not gold:                       # upstream skips turns with no gold
                continue
            parts = [t["query"]]
            if append_history:
                hist = t.get("conversation_history", "")
                if hist and hist != "No previous conversation.":
                    parts.append(f"Conversation History:\n{hist}")
            qid = f"{c['id']}_turn_{t['turn_id']}"
            queries.append("\n\n".join(parts))
            ids.append(qid)
            gt[qid] = {g: 1 for g in gold}
    return queries, ids, gt


def topics_2a(domain_dir, split):
    """Paper Table 3/4 'Base': current turn only."""
    return _recor_topics(domain_dir, split, append_history=False)


def topics_2a_hist(domain_dir, split):
    """Paper Table 3/4 '+Hist': query + conversation history."""
    return _recor_topics(domain_dir, split, append_history=True)


def restrict_to_corpus(gt, corpus_ids):
    """Upstream gold occasionally names a doc absent from the corpus; such a
    judgment is unreachable and is dropped (also dropped from the release qrels)."""
    out = {}
    for qid, docs in gt.items():
        keep = {d: r for d, r in docs.items() if d in corpus_ids}
        if keep:
            out[qid] = keep
    return out


# --------------------------------------------------------------------- main --

def find_data(explicit, here):
    """Return the release folder: --data if given, else the first reteco_data
    found next to the repository (README quick start) or inside it."""
    cands = [explicit] if explicit else [
        os.path.join(here, "..", "..", "reteco_data"),
        os.path.join(here, "..", "reteco_data"),
        "reteco_data",
    ]
    for c in cands:
        if os.path.isdir(os.path.join(c, "track1_tempo")):
            return os.path.abspath(c)
    sys.exit("RETECO data not found in: " + ", ".join(os.path.abspath(c) for c in cands)
             + "\nDownload it with\n  hf download DataScience-UIBK/RETECO-SemEval2027"
             " --repo-type dataset --local-dir reteco_data\nand pass --data <that folder>.")


def check_domains(root, wanted):
    have = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if wanted is None:
        return have
    bad = [d for d in wanted if d not in have]
    if bad:
        sys.exit(f"unknown domain(s) {bad} in {root}; available: {' '.join(have)}")
    return wanted


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data", help="release folder (default: reteco_data next to the repo)")
    ap.add_argument("--out", default=os.path.join(here, "..", "baselines_official"))
    ap.add_argument("--splits", nargs="+", choices=["train", "dev"],
                    default=["train", "dev"])
    ap.add_argument("--track1", nargs="*")
    ap.add_argument("--track2", nargs="*")
    args = ap.parse_args()

    data, out = find_data(args.data, here), os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    results = defaultdict(lambda: defaultdict(dict))
    environment = cache_environment()

    jobs = []
    t1 = os.path.join(data, "track1_tempo")
    for dom in check_domains(t1, args.track1):
        jobs.append(("track1_tempo", dom, os.path.join(t1, dom), "id",
                     {"1a": topics_1a, "1b": topics_1b}))
    t2 = os.path.join(data, "track2_recor")
    for dom in check_domains(t2, args.track2):
        jobs.append(("track2_recor", dom, os.path.join(t2, dom), "doc_id",
                     {"2a": topics_2a, "2a_hist": topics_2a_hist}))

    for track, dom, ddir, corpus_key, subtracks in jobs:
        cache = os.path.join(out, track, dom, "results.json")
        metadata_path = os.path.join(out, track, dom, "cache_metadata.json")
        os.makedirs(os.path.dirname(cache), exist_ok=True)

        old_entry, old_meta = read_cache(cache), read_cache(metadata_path)
        entry, metadata, hashes = {}, {}, {}
        # Validate every previously cached job, including unrequested splits, so
        # summary.json cannot silently mix results from different inputs.
        for sub, loader in subtracks.items():
            for split in ("train", "dev"):
                key = f"{sub}_{split}"
                run_path = os.path.join(out, track, dom, f"run_{key}.trec")
                meta = old_meta.get(key)
                if key not in old_entry or not isinstance(meta, dict):
                    continue
                try:
                    fingerprint = job_fingerprint(ddir, sub, split, environment, hashes)
                    valid = (meta.get("fingerprint") == fingerprint
                             and meta.get("run_hash") == file_hash(run_path)
                             and meta.get("metrics_hash") == object_hash(old_entry[key]))
                except OSError:
                    valid = False
                if valid:
                    entry[key], metadata[key] = old_entry[key], meta

        invalidated = sorted(set(old_entry) - set(entry))
        if invalidated:
            print(f"  [cache invalidated] {track}/{dom}: {', '.join(invalidated)}; "
                  "old run files are left in place until recomputed", flush=True)
        pending = [(sub, split, loader) for sub, loader in subtracks.items()
                   for split in dict.fromkeys(args.splits) if f"{sub}_{split}" not in entry]
        if pending:
            print(f"\n=== {track}/{dom} ===", flush=True)
            doc_ids, documents = load_corpus(os.path.join(ddir, "documents.jsonl"),
                                             corpus_key)
            corpus_ids = set(doc_ids)
            print(f"  indexing {len(documents)} documents", flush=True)
            bm25 = OfficialBM25(documents, doc_ids)
            for sub, split, loader in pending:
                queries, qids, gt = loader(ddir, split)
                if not qids:
                    continue
                gt = restrict_to_corpus(gt, corpus_ids)
                scores = bm25.search(queries, qids, desc=f"  {sub}/{split}")
                scores = {q: v for q, v in scores.items() if q in gt}
                m = calculate_retrieval_metrics(scores, gt)
                key = f"{sub}_{split}"
                run_path = os.path.join(out, track, dom, f"run_{key}.trec")

                def write_run(f):
                    for qid, docs in scores.items():
                        for rank, (d, s) in enumerate(
                                sorted(docs.items(), key=lambda x: -x[1])[:100], 1):
                            f.write(f"{qid}\tQ0\t{d}\t{rank}\t{s:.6f}\tbm25\n")
                atomic_write(run_path, write_run)
                entry[key] = m
                metadata[key] = {
                    "fingerprint": job_fingerprint(ddir, sub, split, environment, hashes),
                    "run_hash": file_hash(run_path),
                    "metrics_hash": object_hash(m),
                }
                # Checkpoint each finished job, not just the whole domain.
                atomic_write(cache, lambda f: json.dump(entry, f, indent=2))
                atomic_write(metadata_path, lambda f: json.dump(metadata, f, indent=2))
                print(f"  {sub}/{split:<5} nDCG@10 {m['NDCG@10']:.4f}  "
                      f"({m['num_topics']} topics)", flush=True)
        else:
            print(f"[cached] {track}/{dom}", flush=True)
        # Also remove stale entries if no requested job needed recomputing.
        atomic_write(cache, lambda f: json.dump(entry, f, indent=2))
        atomic_write(metadata_path, lambda f: json.dump(metadata, f, indent=2))
        results[track][dom] = entry

    # ---- aggregate: macro-average over domains, as upstream run.py does ----
    summary = {"per_domain": {k: dict(v) for k, v in results.items()},
               "macro_average": {}}
    for track, doms in results.items():
        keys = sorted({k for d in doms.values() for k in d})
        summary["macro_average"][track] = {}
        for key in keys:
            vals = [d[key] for d in doms.values() if key in d]
            if not vals:
                continue
            summary["macro_average"][track][key] = {
                m: round(sum(v[m] for v in vals) / len(vals), 5)
                for m in vals[0] if m != "num_topics"}
            summary["macro_average"][track][key]["num_topics"] = sum(
                v["num_topics"] for v in vals)

    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("MACRO-AVERAGE nDCG@10 (official BM25, pytrec_eval)")
    print("=" * 70)
    for track, subs in summary["macro_average"].items():
        for key, m in sorted(subs.items()):
            print(f"  {track:<14} {key:<10} nDCG@10 {m['NDCG@10']:.4f}   "
                  f"MAP@10 {m['MAP@10']:.4f}  Recall@10 {m['Recall@10']:.4f}  "
                  f"MRR {m['MRR']:.4f}  ({m['num_topics']} topics)")
    print(f"\nwrote {os.path.join(out, 'summary.json')}")


if __name__ == "__main__":
    main()
