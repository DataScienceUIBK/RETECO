#!/usr/bin/env python3
"""Score per-domain retrieval runs against a RETECO train/dev release.

See README.md for the input layout, ranking policy and limitations.
"""
import argparse
import json
import math
from pathlib import Path


TRACKS = {"1a": ("track1_tempo", "id", "qrels"),
          "1b": ("track1_tempo", "id", "qrels_steps"),
          "2a": ("track2_recor", "doc_id", "qrels"),
          "2c": ("track2_recor", "doc_id", "qrels")}


def read_qrels(path):
    qrels = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"{path}:{line_no}: expected four qrels columns")
            qid, _, docid, grade = parts
            try:
                grade = int(grade)
            except ValueError:
                raise ValueError(f"{path}:{line_no}: invalid relevance grade") from None
            if grade < 0:
                raise ValueError(f"{path}:{line_no}: negative relevance grade")
            docs = qrels.setdefault(qid, {})
            if docid in docs and docs[docid] != grade:
                raise ValueError(f"{path}:{line_no}: conflicting qrels for {qid}/{docid}")
            docs[docid] = grade
    if not qrels:
        raise ValueError(f"{path}: no judged topics")
    return qrels


def read_corpus_ids(path, key):
    ids = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                docid = json.loads(line)[key]
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{path}:{line_no}: invalid corpus record: {e}") from e
            if not isinstance(docid, str):
                raise ValueError(f"{path}:{line_no}: document ID must be a string")
            ids.add(docid)
    return ids


def read_run(path, topics, corpus):
    """Sort by unique rank, then drop duplicates and unknown IDs.

    Convert ranks to distinct scores for pytrec_eval so score ties and its own
    tie-breaking cannot change the submitted ranking.
    """
    rows = {}
    counts = {"unknown_topics": 0, "unknown_documents": 0, "duplicate_documents": 0}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"{path}:{line_no}: expected six run columns")
            qid, _, docid, rank, score, _ = parts
            try:
                rank, score = int(rank), float(score)
            except ValueError:
                raise ValueError(f"{path}:{line_no}: invalid rank or score") from None
            if rank <= 0 or not math.isfinite(score):
                raise ValueError(f"{path}:{line_no}: rank must be positive and score finite")
            rows.setdefault(qid, []).append((rank, line_no, docid))

    run = {}
    for qid, entries in rows.items():
        ranks = [rank for rank, _, _ in entries]
        if len(ranks) != len(set(ranks)):
            raise ValueError(f"{path}: duplicate rank in topic {qid}")
        if qid not in topics:
            counts["unknown_topics"] += len(entries)
            continue
        seen, docs = set(), []
        for _, _, docid in sorted(entries):
            if docid in seen:
                counts["duplicate_documents"] += 1
                continue
            seen.add(docid)
            if docid not in corpus:
                counts["unknown_documents"] += 1
                continue
            docs.append(docid)
        if docs:
            run[qid] = {docid: float(len(docs) - i) for i, docid in enumerate(docs)}
    return run, counts


def score_domain(qrels, run, evaluator_class):
    # pytrec_eval returns only submitted topics; explicitly include missing ones.
    scores = evaluator_class(qrels, {"ndcg_cut.10"}).evaluate(run) if run else {}
    return sum(scores.get(qid, {}).get("ndcg_cut_10", 0.0)
               for qid in qrels) / len(qrels)


def score_release(data, runs, subtrack, split, domains, evaluator_class):
    track, key, qrels_name = TRACKS[subtrack]
    root = data / track
    if not root.is_dir():
        raise ValueError(f"release directory not found: {root}")
    available = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not available:
        raise ValueError(f"no domains found in {root}")
    selected = sorted(domains) if domains else available
    if len(selected) != len(set(selected)) or any(d not in available for d in selected):
        raise ValueError("domains must be unique and exist in the release")
    run_root = runs / track
    unexpected = sorted(p.name for p in run_root.iterdir()
                        if p.is_dir() and p.name not in available) if run_root.is_dir() else []
    if unexpected:
        raise ValueError(f"unknown run domains: {', '.join(unexpected)}")
    result = {"subtrack": subtrack, "split": split, "partial_domains": bool(domains),
              "scoring_policy": {
                  "ranking": "ascending unique rank; scores do not determine ordering",
                  "topic_universe": "topics present in each domain's qrels",
                  "domain_universe": "selected domains, or all domain directories in the release",
                  "missing_topics_and_domains": "zero",
                  "duplicate_documents": "keep first by rank",
                  "unknown_documents_and_topics": "discard",
              },
              "per_domain": {}}
    found_run = False
    for domain in selected:
        folder = root / domain
        qrels = read_qrels(folder / f"{qrels_name}_{split}.txt")
        corpus = read_corpus_ids(folder / "documents.jsonl", key)
        path = run_root / domain / f"run_{subtrack}_{split}.trec"
        if path.is_file():
            found_run = True
            run, counts = read_run(path, qrels, corpus)
        else:
            run = {}
            counts = {"unknown_topics": 0, "unknown_documents": 0, "duplicate_documents": 0}
        result["per_domain"][domain] = {
            "ndcg_cut_10": score_domain(qrels, run, evaluator_class),
            "topics": len(qrels), "topics_with_results": len(run),
            "run_present": path.is_file(), **counts,
        }
    if not found_run:
        raise ValueError("no run files found for the selected sub-track and domains")
    result["macro_ndcg_cut_10"] = sum(
        d["ndcg_cut_10"] for d in result["per_domain"].values()) / len(selected)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="RETECO release root")
    parser.add_argument("--runs", required=True, type=Path, help="run directory root")
    parser.add_argument("--subtrack", required=True, choices=sorted(TRACKS))
    parser.add_argument("--split", required=True, choices=("train", "dev"))
    parser.add_argument("--domains", nargs="+", help="score only these domains (partial score)")
    args = parser.parse_args()
    try:
        import pytrec_eval
    except ImportError:
        parser.exit(2, "error: install pytrec_eval to use score_runs.py\n")
    try:
        result = score_release(args.data, args.runs, args.subtrack, args.split,
                               args.domains, pytrec_eval.RelevanceEvaluator)
    except (OSError, ValueError) as e:
        parser.exit(2, f"error: {e}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
