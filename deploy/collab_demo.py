#!/usr/bin/env python3
"""The paper's deployment idea in one script: the local micro model writes the first ~8 words at once,
a large model continues from that prefix. Shows both latencies, so you can see the effect.

The large model is any OpenAI-compatible chat endpoint; by default your local Ollama
(http://127.0.0.1:11434/v1). The prompts are the ones in the authors' demo (demo/backend/app.py).

  python deploy/collab_demo.py "How do vaccines work?"
  python deploy/collab_demo.py --chat                                   # several questions
  python deploy/collab_demo.py --big-model qwen2.5:32b-instruct "Why is the sky blue?"
  OPENAI_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=... python deploy/collab_demo.py --big-model gpt-4o "..."
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ulm import common  # noqa: E402
from ulm.generate import generate  # noqa: E402

SYSTEM = ("Continue the assistant reply naturally from the provided prefix. Do not repeat the prefix. Keep the tone "
          "coherent, directly answer the user, and produce a helpful continuation.")


def continuation_prompt(question, prefix):
    return (f"User question:\n{question}\n\nAssistant prefix already shown to the user:\n{prefix}\n\n"
            "Write ONLY the continuation that should come after that prefix. "
            "Do not repeat the prefix. Start naturally from the next token onward.")


def stream_chat(base_url, api_key, model, messages, max_tokens):
    """Yields text pieces from an OpenAI-compatible /chat/completions stream (standard library only)."""
    body = json.dumps({"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens,
                       "temperature": 0.7}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                piece = json.loads(data)["choices"][0].get("delta", {}).get("content")
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if piece:
                yield piece


def answer(question, tok, model, a):
    t0 = time.perf_counter()
    _, _, prefix, _, _ = generate(tok, model, question, words=a.words)
    t_local = time.perf_counter() - t0
    print(f"\n[local uLM, {t_local * 1000:.0f} ms] {prefix}", end=" ", flush=True)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": continuation_prompt(question, prefix)}]
    t_first = None
    try:
        for piece in stream_chat(a.base_url, a.api_key, a.big_model, msgs, a.max_tokens):
            if t_first is None:
                t_first = time.perf_counter() - t0
            print(piece, end="", flush=True)
    except OSError as e:
        print(f"\n[could not reach {a.base_url}: {e}] -- is Ollama running (ollama-start) and the model pulled?")
        return
    if t_first is None:
        print("\n[the large model returned no text]")
        return
    print(f"\n\n  first words on screen: {t_local * 1000:.0f} ms (local uLM)   |   large model's first token: "
          f"{t_first * 1000:.0f} ms   |   head start: {(t_first - t_local) * 1000:.0f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--chat", action="store_true", help="ask several questions (empty line quits)")
    ap.add_argument("--model-dir", default=common.LLAMA, help="the local micro model")
    ap.add_argument("--device", default=common.device())
    ap.add_argument("--words", type=int, default=8, help="length of the local opening")
    ap.add_argument("--big-model", default=os.environ.get("BIG_MODEL", "qwen2.5:7b-instruct"))
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "ollama"))
    ap.add_argument("--max-tokens", type=int, default=300)
    a = ap.parse_args()
    if not a.question and not a.chat:
        ap.error('give a question, e.g. python deploy/collab_demo.py "How do vaccines work?", or use --chat')
    torch.manual_seed(0)
    tok = common.load_tokenizer(a.model_dir)
    model = common.load_model(a.model_dir).to(a.device).eval()
    generate(tok, model, "Hi", greedy=True, max_new=4)                   # warm-up
    print(f"local: {os.path.basename(os.path.normpath(a.model_dir))} on {a.device} | large: {a.big_model} at {a.base_url}")
    if a.question:
        answer(a.question, tok, model, a)
    while a.chat:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if not q:
            break
        answer(q, tok, model, a)


if __name__ == "__main__":
    main()
