#!/usr/bin/env python3
"""Run Sensente/uLM-28M (the 28.8M micro language model from "Micro Language Models Enable Instant
Responses") the way its model card describes: chat template, no extra special tokens, sampling with
temperature 0.5 / top-p 0.9, stop after about 8 words and keep the first 8.

  python ulm_run.py check                      greedy test against the model card's reference output
  python ulm_run.py ask "How do vaccines work?"  one opening (first 8 words) + timing
  python ulm_run.py chat                       type questions, get openings (empty line quits)
  python ulm_run.py bench 20                   latency over 20 prompts (first token, 8 words)
"""
import argparse
import os
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
# Reference from the model card: greedy answer to "What is the capital of France?"
REF_Q = "What is the capital of France?"
REF_TEXT = "The capital of France is Paris."
REF_IDS = [1168, 5118, 297, 6850, 327, 4462, 16, 2]
BENCH_PROMPTS = [
    "How do vaccines work?", "What is the capital of France?", "Give me tips for better sleep.",
    "Why is the sky blue?", "How can I save money on groceries?", "Explain photosynthesis simply.",
    "What should I pack for a beach trip?", "How do I start running?", "What is machine learning?",
    "How do I make good coffee at home?",
]


def load(model_dir, device):
    try:   # the card loads the tokenizer with use_fast=False; fall back if this copy has no slow tokenizer
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False)
    except (ValueError, OSError, TypeError):
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32)
    return tok, model.to(device).eval()


def encode(tok, question, device):
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_tensors="pt")
    enc.pop("token_type_ids", None)
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def generate(tok, model, question, device, greedy=False, words=8, max_new=32, temperature=0.5, top_p=0.9):
    """Token-by-token decoding with the KV cache: greedy, or the card's sampling (temperature 0.5, top-p 0.9).
    Stops at the end-of-sequence token, after max_new tokens, or (sampling) once `words` words are complete."""
    cur = encode(tok, question, device)["input_ids"]
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    past, out, first = None, [], None
    sync()
    t0 = time.perf_counter()
    for _ in range(max_new):
        o = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = o.past_key_values
        logits = o.logits[0, -1].float()
        if greedy:
            t = int(logits.argmax())
        else:
            probs = torch.softmax(logits / temperature, -1)
            sp, si = probs.sort(descending=True)
            sp = sp * ((sp.cumsum(-1) - sp) < top_p)          # nucleus: smallest set with mass >= top_p
            t = int(si[torch.multinomial(sp / sp.sum(), 1)])
        sync()
        if first is None:
            first = time.perf_counter() - t0
        out.append(t)
        if t == tok.eos_token_id:
            break
        if not greedy and len(tok.decode(out, skip_special_tokens=True).split()) > words:
            break                                          # one word past the limit = the last word is complete
        cur = torch.tensor([[t]], device=device)
    secs = time.perf_counter() - t0
    text = tok.decode(out, skip_special_tokens=True).strip()
    return out, text, " ".join(text.split()[:words]), first, secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "ask", "chat", "bench"])
    ap.add_argument("arg", nargs="?", help="question for ask; number of prompts for bench")
    ap.add_argument("--model-dir", default=os.path.join(HERE, "uLM-28M"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--words", type=int, default=8)
    a = ap.parse_args()
    if not os.path.isdir(a.model_dir):
        sys.exit(f"model folder not found: {a.model_dir} (run ulm_conda_setup.sh first)")
    torch.manual_seed(a.seed)
    tok, model = load(a.model_dir, a.device)
    n = sum(p.numel() for p in model.parameters())
    print(f"uLM-28M on {a.device}{' (' + torch.cuda.get_device_name(0) + ')' if a.device == 'cuda' else ''} "
          f"| {n:,} parameters | torch {torch.__version__}")
    generate(tok, model, "Hi", a.device, greedy=True, max_new=4)          # warm-up (CUDA kernels)

    if a.mode == "check":
        ids, text, _, _, secs = generate(tok, model, REF_Q, a.device, greedy=True)
        print(f"question : {REF_Q}\nanswer   : {text}\ntoken ids: {ids}")
        ok_n = n == 28_844_544
        ok_t = text == REF_TEXT
        ok_i = ids[:len(REF_IDS)] == REF_IDS
        print(f"parameters 28,844,544: {'ok' if ok_n else 'DIFFERENT'} | text: {'ok' if ok_t else 'DIFFERENT'} "
              f"| token ids: {'ok' if ok_i else 'DIFFERENT'} | {secs * 1000:.0f} ms")
        sys.exit(0 if (ok_n and ok_t and ok_i) else 1)
    if a.mode == "ask":
        if not a.arg:
            sys.exit('usage: python ulm_run.py ask "your question"')
        _, text, opening, first, secs = generate(tok, model, a.arg, a.device, words=a.words)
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
            _, _, opening, first, secs = generate(tok, model, q, a.device, words=a.words)
            print(f"  {opening}   [{first * 1000:.0f} ms first token, {secs * 1000:.0f} ms total]")
    elif a.mode == "bench":
        k = int(a.arg or 10)
        firsts, totals = [], []
        for i in range(k):
            q = BENCH_PROMPTS[i % len(BENCH_PROMPTS)]
            _, _, opening, first, secs = generate(tok, model, q, a.device, words=a.words)
            firsts.append(first * 1000)
            totals.append(secs * 1000)
            print(f"{i + 1:3d}. {q[:40]:40s} -> {opening}")
        print(f"\nfirst token: median {statistics.median(firsts):.0f} ms | {a.words}-word opening: median "
              f"{statistics.median(totals):.0f} ms, max {max(totals):.0f} ms  ({k} prompts, {a.device})")


if __name__ == "__main__":
    main()
