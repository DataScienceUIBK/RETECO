#!/usr/bin/env python3
"""Download full TEMPO and RECOR releases at the revisions pinned in the RETECO manifest.

    python download_raw.py                   # -> ../hf_raw (what build_release.py reads)
    python download_raw.py --out /some/dir
"""
import argparse
import os

from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = {
    "tempo": ("tempo26/Tempo", "f9df06c05688225e37701974d23c8e3c5d4efaf6"),
    "recor": ("RECOR-Benchmark/RECOR", "d9faa639019dcfa1a1fea2aece55ebcba3083c00"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "hf_raw"))
    args = ap.parse_args()
    for name, (repo, rev) in PINS.items():
        dest = os.path.abspath(os.path.join(args.out, name))
        print(f"[{name}] {repo}@{rev[:8]} -> {dest}", flush=True)
        p = snapshot_download(repo_id=repo, repo_type="dataset", revision=rev,
                              local_dir=dest, max_workers=8)
        print(f"[{name}] done: {p}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
