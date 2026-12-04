#!/usr/bin/env python3
"""Download the paper's training datasets from the Hugging Face Hub (raw files, no conversion).

  pretrain : stingning/ultrachat (*.jsonl, ~9.3 GB)
             fnlp/moss-003-sft-data (moss-003-sft-no-tools.jsonl.zip, ~2.7 GB)
             LinkSoul/instruction_merge_set (data/*.parquet, ~7.1 GB)
  sft      : Magpie-Align/Magpie-Pro-300K-Filtered (data/*.parquet, ~0.6 GB)
  sft-mt   : Magpie-Align/Magpie-Pro-MT-300K-v0.1 (multi-turn, ~1.8 GB) -- optional extra, see README

  python train/download_data.py pretrain sft          # -> data/raw/ (run from the repo root)
Downloads resume if interrupted. If a dataset turns out to be gated, log in once with
  python -c "from huggingface_hub import login; login()"      (the token is typed hidden)
"""
import argparse
import os
import sys

SETS = {
    "pretrain": [("ultrachat", "stingning/ultrachat", ["*.jsonl"]),
                 ("moss", "fnlp/moss-003-sft-data", ["moss-003-sft-no-tools.jsonl.zip"]),
                 ("linksoul", "LinkSoul/instruction_merge_set", ["data/*.parquet"])],
    "sft": [("magpie", "Magpie-Align/Magpie-Pro-300K-Filtered", ["data/*.parquet"])],
    "sft-mt": [("magpie_mt", "Magpie-Align/Magpie-Pro-MT-300K-v0.1", ["data/*.parquet"])],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="+", choices=sorted(SETS))
    ap.add_argument("--dest", default="data/raw")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    for w in a.which:
        for name, repo, patterns in SETS[w]:
            target = os.path.join(a.dest, name)
            print(f"== {repo} -> {target}", flush=True)
            try:
                snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=patterns, local_dir=target,
                                  max_workers=8)
            except Exception as e:                                # noqa: BLE001
                msg = str(e)
                hint = ("\n   -> looks gated / needs login: run  python -c \"from huggingface_hub import login; login()\""
                        if any(s in msg for s in ("401", "403", "gated", "Unauthorized")) else "")
                sys.exit(f"download failed for {repo}: {msg[:300]}{hint}")
            size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(target) for f in fs
                       if ".cache" not in dp)
            print(f"   ok, {size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
