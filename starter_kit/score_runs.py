#!/usr/bin/env python3
"""Score per-domain retrieval runs against a RETECO train/dev release.

Applies the leaderboard rules: pytrec_eval nDCG@10 per topic, averaged over the
topics of each domain, then over the domains. See README.md for the layout.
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


COUNT_KEYS = ("malformed_lines", "unknown_topics", "duplicate_documents",
              "unknown_documents", "duplicate_ranks", "rank_score_disagreements")


def read_run(path, topics, corpus):
    """Read a run file with the leaderboard's run-handling rules.

    A line needs six columns and a finite score; other lines are skipped and
    counted. Lines for topics outside the qrels are ignored. Within a topic a
    document id counts only at its first occurrence in the file, and ids that
    are not in the domain corpus are discarded. The submitted scores go to
    pytrec_eval unchanged, so the order is score descending with ties broken by
    document id descending, as in trec_eval. The rank column is not used for
    ordering; duplicate ranks and ranks that disagree with the scores are only
    counted, as warnings.
    """
    run, seen, ranked = {}, {}, {}
    counts = dict.fromkeys(COUNT_KEYS, 0)
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 6:
                counts["malformed_lines"] += 1
                continue
            qid, _, docid, rank, score, _ = parts
            try:
                score = float(score)
                if not math.isfinite(score):
                    raise ValueError
            except ValueError:
                counts["malformed_lines"] += 1
                continue
            if qid not in topics:
                counts["unknown_topics"] += 1
                continue
            try:
                ranked.setdefault(qid, []).append((int(rank), score))
            except ValueError:
                pass
            docs = seen.setdefault(qid, set())
            if docid in docs:
                counts["duplicate_documents"] += 1
                continue
            docs.add(docid)
            if docid not in corpus:
                counts["unknown_documents"] += 1
                continue
            run.setdefault(qid, {})[docid] = score
    for entries in ranked.values():
        counts["duplicate_ranks"] += len(entries) - len({r for r, _ in entries})
        entries.sort()
        counts["rank_score_disagreements"] += sum(
            1 for (_, a), (_, b) in zip(entries, entries[1:]) if b > a)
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
                  "ranking": "score descending, ties by document id descending "
                             "(pytrec_eval / trec_eval); the rank column is not used",
                  "topic_universe": "topics present in each domain's qrels",
                  "domain_universe": "selected domains, or all domain directories in the release",
                  "missing_topics_and_domains": "zero",
                  "duplicate_documents": "keep the first occurrence in the file",
                  "unknown_documents_and_topics": "discard",
                  "malformed_lines": "skip (not six columns, or a score that is not a finite number)",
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
            counts = dict.fromkeys(COUNT_KEYS, 0)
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
