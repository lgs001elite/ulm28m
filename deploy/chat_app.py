#!/usr/bin/env python3
"""A chat box in the browser for uLM-28M (Python standard library only, no web framework).

  browser (deploy/chat.html)  --POST /api/chat-->  this server  --> uLM-28M: the opening, at once
                              <--stream of events--               --> large model (Ollama): the rest

Each answer arrives as a stream of server-sent events:
  opening  {"text", "ms"}         uLM's first ~8 words and how long they took
  delta    {"text"}               the large model's continuation, piece by piece
  done     {"local_ms", "big_first_ms", "total_ms"}
  error    {"message"}

  python deploy/chat_app.py                                  # then open http://127.0.0.1:7860
  python deploy/chat_app.py --big-model qwen2.5:32b-instruct
  python deploy/chat_app.py --model-dir runs/mine/final      # your fine-tuned model

The server listens on 127.0.0.1 only. From the Mac, forward the port over SSH (see docs/GUIDE.zh.md).
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from collab_demo import SYSTEM, continuation_prompt, stream_chat  # noqa: E402
from ulm import common  # noqa: E402
from ulm.generate import generate  # noqa: E402

STATE = {}                       # model, tokenizer, settings (filled in main)
LOCK = threading.Lock()          # one generation on the model at a time


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):            # quieter console: one line per chat, printed below
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = open(os.path.join(HERE, "chat.html"), "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/info":
            self._json({"model": STATE["name"], "device": STATE["device"], "big_model": STATE["big_model"],
                        "words": STATE["words"]})
        else:
            self.send_error(404)

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/chat":
            return self.send_error(404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            history = [m for m in req.get("messages", []) if m.get("role") in ("user", "assistant")]
            question = history[-1]["content"].strip()
            mode = req.get("mode", "collab")
        except (ValueError, KeyError, IndexError):
            return self.send_error(400, "expected {messages: [..., {role: user, content}], mode}")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self._answer(question, history, mode)
        except (BrokenPipeError, ConnectionResetError):
            pass                                     # the browser closed the page or pressed Stop

    def _answer(self, question, history, mode):
        t0 = time.perf_counter()
        with LOCK:                                   # uLM: the opening for the latest question
            _, _, opening, _, _ = generate(STATE["tok"], STATE["model"], question, words=STATE["words"])
        local_ms = (time.perf_counter() - t0) * 1000
        self.wfile.write(sse("opening", {"text": opening, "ms": round(local_ms)}))
        self.wfile.flush()
        big_first = None
        if mode == "collab":
            # the large model sees the earlier turns, then the authors' "continue after this prefix" prompt
            msgs = [{"role": "system", "content": SYSTEM}] + history[:-1] + \
                   [{"role": "user", "content": continuation_prompt(question, opening)}]
            try:
                for piece in stream_chat(STATE["base_url"], STATE["api_key"], STATE["big_model"], msgs,
                                         STATE["max_tokens"]):
                    if big_first is None:
                        big_first = (time.perf_counter() - t0) * 1000
                    self.wfile.write(sse("delta", {"text": piece}))
                    self.wfile.flush()
            except OSError as e:
                if isinstance(e, (BrokenPipeError, ConnectionResetError)):
                    raise
                self.wfile.write(sse("error", {"message": f"large model not reachable at {STATE['base_url']} "
                                                          f"({e}). Is Ollama running?"}))
        total = (time.perf_counter() - t0) * 1000
        self.wfile.write(sse("done", {"local_ms": round(local_ms), "total_ms": round(total),
                                      "big_first_ms": round(big_first) if big_first else None}))
        self.wfile.flush()
        print(f"[{time.strftime('%H:%M:%S')}] {mode}: {question[:60]!r} -> opening {local_ms:.0f} ms"
              f"{f', large model {big_first:.0f} ms' if big_first else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=common.LLAMA)
    ap.add_argument("--device", default=common.device())
    ap.add_argument("--words", type=int, default=8)
    ap.add_argument("--big-model", default=os.environ.get("BIG_MODEL", "qwen2.5:7b-instruct"))
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "ollama"))
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 makes it reachable by anyone on the network")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    torch.manual_seed(0)
    tok = common.load_tokenizer(a.model_dir)
    model = common.load_model(a.model_dir).to(a.device).eval()
    generate(tok, model, "Hi", greedy=True, max_new=4)                   # warm-up
    STATE.update(tok=tok, model=model, name=os.path.basename(os.path.normpath(a.model_dir)), device=a.device,
                 words=a.words, big_model=a.big_model, base_url=a.base_url, api_key=a.api_key,
                 max_tokens=a.max_tokens)
    if a.host not in ("127.0.0.1", "localhost"):
        print("warning: listening beyond this machine -- anyone who can reach the port can use the models")
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"uLM chat: {STATE['name']} on {a.device} + {a.big_model} at {a.base_url}\n"
          f"open http://127.0.0.1:{a.port}   (Ctrl-C stops the server)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
