# RETECO starter kit

Reference code for SemEval-2027 Task 1. Two levels:

| | Dependencies | Use |
| --- | --- | --- |
| **Official baseline** (`official_baseline.py`) | pyserini + JDK, gensim, pytrec_eval | Reproduces the published RETECO baseline numbers |
| **Pure-Python starter** (`bm25_baseline.py` + `scorer.py`) | none | Zero-install starting point; approximate |
| **Local retrieval scoring** (`score_runs.py`) | pytrec_eval | Score per-domain runs and macro-average across domains |

## Official baseline

Retrieval is the verbatim `retrieval_bm25` from the two upstream benchmark
repos, which ship byte-identical implementations:

- https://github.com/tempo-bench/Tempo — `retrievers.py`
- https://github.com/RECOR-Benchmark/RECOR — `experiments/retrieval/retrievers.py`

That is: the Lucene analyzer via pyserini, gensim `LuceneBM25Model` with
`k1=0.9, b=0.4`, top-1000 cut. Scoring is the upstream `calculate_retrieval_metrics`
— `pytrec_eval` with `ndcg_cut`, `map_cut`, `recall`, `P` and `recip_rank`.
**nDCG@10 from `pytrec_eval` is the official RETECO metric.**

Query construction follows upstream exactly:

| Sub-track | Query | Topic id |
| --- | --- | --- |
| 1a | `examples['query']` | `id` |
| 1b | `f"{base_query}\n\nStep: {step_instruction}"` | `step_id` |
| 2a | `turn['query']` (current turn only) | `{conversation_id}_turn_{turn_id}` |

```bash
export JAVA_HOME=/path/to/jdk
export JVM_PATH=$JAVA_HOME/lib/server/libjvm.so
python official_baseline.py --data ../reteco_data --out ../baselines_official \
    --splits train dev
# one domain only:
python official_baseline.py --track1 iota --track2 drones --splits dev
```

Per-domain `results.json` is cached, so the run is resumable. The corpus is
analysed and indexed once per domain and reused across splits — the only
deviation from upstream's per-invocation flow, and it changes wall clock only,
not scores.

## Pure-Python starter

No dependencies at all. Approximates the official setup (same `k1`/`b`, simpler
tokenisation) and adds RETECO's temporal and turn-depth diagnostics, which are
not part of the upstream retrieval metrics.

```bash
python run_release.py --data ../reteco_data --split dev --track1 iota --track2 drones
```

## Building the release from upstream

```bash
python download_raw.py                     # pinned TEMPO + RECOR snapshots
python build_release.py --raw ../hf_raw --out ../reteco_data_v1.0
python dedup_track1.py --src ../reteco_data_v1.0 --dst ../reteco_data       # data v1.1
python verify_dedup_track1.py --old ../reteco_data_v1.0 --new ../reteco_data
```

`build_release.py` is deterministic: same seed, same splits, and it re-verifies
every published count on each run. It produces data v1.0.

`dedup_track1.py` turns v1.0 into v1.1. In every Track 1 corpus it keeps one
copy of each text (identical ignoring whitespace), always keeping a gold ID
when a group of copies contains one, and renames removed IDs to the kept ID in
every task file. It writes `duplicate_map.json` (removed ID -> kept ID) per
domain. Track 2 is copied unchanged. `verify_dedup_track1.py` checks the result
against v1.0: no gold text lost, qrels and task files equal to v1.0 with IDs
mapped, Track 2 byte-identical.

## Format checker

`format_checker.py` validates a submission before you send it. Run it on every
run file — a submission that fails validation should never reach the
competition platform.

## Scoring your retrieval runs

`score_runs.py` uses `pytrec_eval`'s `ndcg_cut_10`, the official retrieval
metric, and averages first over topics in each domain, then equally over domains.
It does not need a JDK. Install `pytrec_eval` separately or use
`requirements.txt`. A minimal installation is `pip install numpy pytrec_eval`
(`pytrec_eval` may need a C++ compiler).

Place one TREC run file per domain under a directory matching the official
baseline's output layout. For example, for Track 1a on dev:

```text
my_runs/
  track1_tempo/
    iota/run_1a_dev.trec
    bitcoin/run_1a_dev.trec
    ...
```

```bash
python score_runs.py --data ../reteco_data --runs ../my_runs \
    --subtrack 1a --split dev
# For a smoke test only (not the full leaderboard aggregate):
python score_runs.py --data ../reteco_data --runs ../my_runs \
    --subtrack 1a --split dev --domains iota
```

The same layout uses `run_1b_dev.trec` for 1b, and
`track2_recor/<domain>/run_2a_dev.trec` or `run_2c_dev.trec` for 2a/2c;
replace `dev` with `train` as needed. The output is JSON with per-domain scores,
topic and cleanup counts, the macro average, and the scoring policy. Missing topics and missing
domain files are scored as zero; at least one selected run file must exist.
`--domains` explicitly limits the aggregate, which is marked as partial.
Only domains present in the supplied release are counted: use the complete
release for a full-domain score.

Within each topic, unique positive ranks define the order, irrespective of file
order or score ties. The scorer drops duplicate document IDs after their first
ranked occurrence, discards IDs not in the domain corpus, and ignores unknown
topics, reporting counts. It translates the cleaned ranking into unique scores
for `pytrec_eval`; rank/score disagreements therefore follow rank, not score.
The checker warns about disagreements.

### Explicit assumptions

The competition platform is not available here, so this scorer makes the
following operational assumptions without requiring organizer access:

- A topic appearing in a domain's qrels belongs in that domain's average, even
  if the run has no results for it. Topics absent from qrels cannot be scored.
- Every domain directory in the supplied release belongs in the aggregate,
  unless `--domains` selects a subset. A missing domain run scores zero.
- The rank column defines ordering, even if scores disagree or are tied. Ties
  in rank are invalid. Duplicates are kept at their first rank; unknown corpus
  IDs are then discarded before scoring.
- Per-domain nDCG@10 is calculated by `pytrec_eval`; domain scores have equal
  weight. Relevance grades are passed through as provided in qrels.

These choices follow the published evaluation description where it is specific
and resolve unspecified details deterministically. They are **not verified
against the unreleased competition platform**. The supplied corpus and qrels
define what is known locally; the scorer cannot validate hidden-test IDs.

`scorer.py` remains a dependency-free, single-domain **approximation** for
binary relevance and temporal/turn diagnostics. It cannot check unknown
documents without a corpus, does not macro-average domains, and is not the
official implementation. Neither tool evaluates generation.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

Tests requiring `pytrec_eval` are skipped if it is not installed.
