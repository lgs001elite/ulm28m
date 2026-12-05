#!/usr/bin/env python3
"""Run uLM-28M the way its model card describes: chat template, sampling with temperature 0.5 and
top-p 0.9, stop after about 8 words and keep the first 8 (the "instant opening").

  python inference/ulm_run.py check                        greedy test against the model card
  python inference/ulm_run.py ask "How do vaccines work?"   one opening + timing
  python inference/ulm_run.py chat                         type questions (empty line quits)
  python inference/ulm_run.py bench 20                     latency over 20 prompts

--model-dir picks the model: models/uLM-28M-llama (default when present), models/uLM-28M (official,
custom code), or any folder written by train/train.py.
"""
import argparse
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ulm import common  # noqa: E402
from ulm.generate import REF_IDS, REF_QUESTION, REF_TEXT, generate  # noqa: E402

BENCH_PROMPTS = [
    "How do vaccines work?", "What is the capital of France?", "Give me tips for better sleep.",
    "Why is the sky blue?", "How can I save money on groceries?", "Explain photosynthesis simply.",
    "What should I pack for a beach trip?", "How do I start running?", "What is machine learning?",
    "How do I make good coffee at home?",
]


def default_model_dir():
    f = os.path.join(common.LLAMA, "model.safetensors")
    return common.LLAMA if os.path.exists(f) and os.path.getsize(f) > 1000 else common.OFFICIAL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "ask", "chat", "bench"])
    ap.add_argument("arg", nargs="?", help="question for ask; number of prompts for bench")
    ap.add_argument("--model-dir", default=default_model_dir())
    ap.add_argument("--device", default=common.device())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--words", type=int, default=8, help="length of the opening (the card suggests 4-8)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tok = common.load_tokenizer(a.model_dir)
    model = common.load_model(a.model_dir).to(a.device).eval()
    n = common.count_params(model)
    gpu = f" ({torch.cuda.get_device_name(0)})" if a.device == "cuda" else ""
    print(f"{os.path.basename(os.path.normpath(a.model_dir))} [{type(model).__name__}] on {a.device}{gpu} | "
          f"{n:,} parameters | torch {torch.__version__}")
    generate(tok, model, "Hi", greedy=True, max_new=4)                     # warm-up

    if a.mode == "check":
        ids, text, _, _, secs = generate(tok, model, REF_QUESTION, greedy=True)
        print(f"question : {REF_QUESTION}\nanswer   : {text}\ntoken ids: {ids}")
        ok_t, ok_i = text == REF_TEXT, ids[:len(REF_IDS)] == REF_IDS
        print(f"text: {'ok' if ok_t else 'DIFFERENT'} | token ids: {'ok' if ok_i else 'DIFFERENT'} | "
              f"{secs * 1000:.0f} ms   (a fine-tuned model is expected to differ)")
        sys.exit(0 if (ok_t and ok_i) else 1)
    if a.mode == "ask":
        if not a.arg:
            sys.exit('usage: python inference/ulm_run.py ask "your question"')
        _, text, opening, first, secs = generate(tok, model, a.arg, words=a.words)
        print(f"opening  : {opening}\nfull text: {text}\nfirst token {first * 1000:.0f} ms | done {secs * 1000:.0f} ms")
    elif a.mode == "chat":
        print("type a question (empty line quits)")
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                break
            if not q:
                break
            _, _, opening, first, secs = generate(tok, model, q, words=a.words)
            print(f"  {opening}   [{first * 1000:.0f} ms first token, {secs * 1000:.0f} ms total]")
    else:
        k = int(a.arg or 10)
        firsts, totals = [], []
        for i in range(k):
            q = BENCH_PROMPTS[i % len(BENCH_PROMPTS)]
            _, _, opening, first, secs = generate(tok, model, q, words=a.words)
            firsts.append(first * 1000)
            totals.append(secs * 1000)
            print(f"{i + 1:3d}. {q[:40]:40s} -> {opening}")
        print(f"\nfirst token: median {statistics.median(firsts):.0f} ms | {a.words}-word opening: median "
              f"{statistics.median(totals):.0f} ms, max {max(totals):.0f} ms  ({k} prompts, {a.device})")


if __name__ == "__main__":
    main()
