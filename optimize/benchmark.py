#!/usr/bin/env python3
"""Compare inference optimizations on size, speed and whether the answers stay the same.

Every optimization trades something. This script measures the three things that matter:
  size      bytes of weights in memory
  speed     median time for a 12-token greedy answer (and time to the first token)
  answers   how many prompts give exactly the same greedy answer as the fp32 original

Variants: fp32 (baseline), bf16 (half the memory; best on the GPU), int8 (PyTorch dynamic quantization of
the linear layers; CPU only). Run each on the device where you would deploy it.

  python optimize/benchmark.py                          # best device; int8 is skipped on the GPU
  python optimize/benchmark.py --device cpu             # all three on the CPU (phones, laptops)
"""
import argparse
import io
import json
import os
import statistics
import sys
import warnings

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ulm import common  # noqa: E402
from ulm.generate import generate  # noqa: E402

PROMPTS = ["What is the capital of France?", "How do vaccines work?", "Why is the sky blue?",
           "Give me tips for better sleep.", "What is machine learning?", "How do I start running?",
           "How can I save money on groceries?", "Explain photosynthesis simply.",
           "What should I pack for a beach trip?", "How do I make good coffee at home?"]


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def measure(name, model, tok, reps):
    generate(tok, model, "Hi", greedy=True, max_new=4)                      # warm-up
    answers, totals, firsts = [], [], []
    for q in PROMPTS:
        best = None
        for _ in range(reps):
            ids, _, _, first, secs = generate(tok, model, q, greedy=True, max_new=12)
            best = (ids, first, secs) if best is None or secs < best[2] else best
        answers.append(best[0])
        firsts.append(best[1] * 1000)
        totals.append(best[2] * 1000)
    return {"variant": name, "size_mb": round(size_mb(model), 1), "first_ms": round(statistics.median(firsts), 1),
            "answer_ms": round(statistics.median(totals), 1), "answers": answers}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=common.LLAMA)
    ap.add_argument("--device", default=common.device())
    ap.add_argument("--reps", type=int, default=3, help="runs per prompt; the fastest counts")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--out", default="results/benchmark.json")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    tok = common.load_tokenizer(a.model_dir)
    rows = []

    base = common.load_model(a.model_dir, as_llama=True).to(a.device).eval()
    rows.append(measure("fp32", base, tok, a.reps))
    rows.append(measure("bf16", common.load_model(a.model_dir, as_llama=True, dtype=torch.bfloat16).to(a.device).eval(),
                        tok, a.reps))
    if a.device == "cpu":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q8 = torch.ao.quantization.quantize_dynamic(common.load_model(a.model_dir, as_llama=True).eval(),
                                                        {torch.nn.Linear}, dtype=torch.qint8)
        rows.append(measure("int8", q8, tok, a.reps))
    else:
        print("int8 dynamic quantization runs on the CPU only: use --device cpu to include it")

    ref = rows[0]["answers"]
    print(f"\n{a.model_dir} on {a.device} ({len(PROMPTS)} prompts, greedy, 12 new tokens)\n")
    print(f"| {'variant':7} | {'size MB':>7} | {'first token ms':>14} | {'answer ms':>9} | {'same answers as fp32':>20} |")
    print(f"|{'-' * 9}|{'-' * 9}|{'-' * 16}|{'-' * 11}|{'-' * 22}|")
    for r in rows:
        same = sum(x == y for x, y in zip(r["answers"], ref))
        r["same_as_fp32"] = same
        print(f"| {r['variant']:7} | {r['size_mb']:7.1f} | {r['first_ms']:14.1f} | {r['answer_ms']:9.1f} | "
              f"{f'{same}/{len(PROMPTS)}':>20} |")
    for r in rows[1:]:
        for q, x, y in zip(PROMPTS, r["answers"], ref):
            if x != y:
                print(f"\n{r['variant']} changed: {q}\n  fp32: {tok.decode(y, skip_special_tokens=True)!r}"
                      f"\n  {r['variant']}: {tok.decode(x, skip_special_tokens=True)!r}")
                break
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"model": a.model_dir, "device": a.device, "rows": [{k: v for k, v in r.items() if k != "answers"}
                                                                   for r in rows]}, open(a.out, "w"), indent=2)
    print(f"\nsaved {a.out}. Changed answers are not automatically worse: check quality with eval/zero_shot.py.")


if __name__ == "__main__":
    main()
