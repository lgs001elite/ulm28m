#!/usr/bin/env python3
"""Turn chat datasets into token files for train.py, following the paper's recipe:

  * English only; each dialogue rendered with the model's ChatML chat template
  * long dialogues split at turn boundaries into sub-dialogues of <= max_len tokens
    (every sub-dialogue gets the system header again, as at inference time)
  * pretraining: UltraChat + MOSS-003 + LinkSoul instruction_merge_set (paper: 1.485B tokens, len 1024)
  * SFT: Magpie (paper: 323.4M tokens; the released checkpoint was fine-tuned at len 512)

Output directory:  tokens.bin (uint16)  index.npy (int64 offsets)  [mask.bin (uint8, 1 = assistant token)]
                   val/ (same layout)   meta.json (counts, token totals, sources)

Any .jsonl / .json / .parquet / .zip with chats works: OpenAI style {"messages": [{"role", "content"}, ...]},
ShareGPT {"conversations": [{"from", "value"}]}, Alpaca {"instruction", "output"}, UltraChat, MOSS.

Examples (run from the repo root)
  python train/prepare_data.py --inspect --source mine=train/examples
  python train/prepare_data.py --out data/pretrain --max_len 1024 \
      --source ultrachat=data/raw/ultrachat --source moss=data/raw/moss --source linksoul=data/raw/linksoul
  python train/prepare_data.py --out data/sft --max_len 512 --mask --source magpie=data/raw/magpie
  python train/prepare_data.py --out data/sft_mine --max_len 512 --mask --val_size 20 --source mine=train/examples
"""
import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ulm.common import LLAMA, OFFICIAL, load_tokenizer  # noqa: E402

# The model's chat template (models/*/chat_template.jinja) written out, so the assistant part can be masked
SYSTEM_PREFIX = "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n"
USER_TMPL = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
ASSIST_TMPL = "{}<|im_end|>\n"

SPECIAL_STRINGS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿＀-￯]")
MOSS_TAGS = re.compile(r"^\s*<\|(Human|MOSS)\|>\s*:\s*|\s*<(eoh|eom|eoc|eot|eor)>\s*$")

USER_ROLES = {"user", "human", "prompter", "question"}
ASSIST_ROLES = {"assistant", "gpt", "bot", "moss", "chatgpt", "model", "answer"}


# --------------------------------------------------------------------------- readers
def iter_records(path):
    """Yields dicts from .jsonl / .json / .parquet files, or .zip files holding them."""
    files = [path] if os.path.isfile(path) else sorted(
        f for ext in ("*.jsonl", "*.json", "*.parquet", "*.zip") for f in glob.glob(os.path.join(path, "**", ext), recursive=True))
    if not files:
        sys.exit(f"no .jsonl/.json/.parquet/.zip files under {path}")
    for f in files:
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=2048):
                yield from batch.to_pylist()
        elif f.endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                for name in z.namelist():
                    if name.endswith((".jsonl", ".json")) and not name.startswith("__MACOSX"):
                        with z.open(name) as fh:
                            yield from _json_lines(io.TextIOWrapper(fh, encoding="utf-8"), name)
        elif f.endswith((".jsonl", ".json")):
            if os.path.basename(f) in ("dataset_info.json", "state.json", "README.json") or "/.cache/" in f:
                continue
            with open(f, encoding="utf-8") as fh:
                yield from _json_lines(fh, f)


def _json_lines(fh, name):
    first = fh.read(1)
    while first and first.isspace():
        first = fh.read(1)
    if first == "[":                                   # a JSON array file
        data = json.loads(first + fh.read())
        yield from (d for d in data if isinstance(d, dict))
        return
    buf = first
    for line in fh:
        line = buf + line
        buf = ""
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            yield d


# --------------------------------------------------------------------------- converters
def _clean(text):
    if not isinstance(text, str):
        return ""
    for s in SPECIAL_STRINGS:
        text = text.replace(s, "")
    return text.strip()


def to_turns(rec):
    """Any of the supported schemas -> [(role, text), ...] with role in {user, assistant}, or None."""
    turns = []
    if isinstance(rec.get("chat"), dict):                                         # MOSS-003
        keys = sorted(rec["chat"], key=lambda k: int(re.sub(r"\D", "", k) or 0))
        for k in keys:
            t = rec["chat"][k] or {}
            turns.append(("user", MOSS_TAGS.sub("", t.get("Human", "") or "")))
            turns.append(("assistant", MOSS_TAGS.sub("", t.get("MOSS", "") or "")))
    elif isinstance(rec.get("conversations"), list) or isinstance(rec.get("messages"), list):  # sharegpt / openai
        for m in rec.get("conversations") or rec.get("messages"):
            if not isinstance(m, dict):
                continue
            role = str(m.get("from", m.get("role", ""))).lower()
            text = m.get("value", m.get("content", ""))
            if role in USER_ROLES:
                turns.append(("user", text))
            elif role in ASSIST_ROLES:
                turns.append(("assistant", text))
    elif isinstance(rec.get("data"), list):                                       # UltraChat
        turns = [("user" if i % 2 == 0 else "assistant", t) for i, t in enumerate(rec["data"])]
    elif "instruction" in rec and ("output" in rec or "response" in rec):         # alpaca-style
        q = rec["instruction"] + (("\n\n" + rec["input"]) if rec.get("input") else "")
        turns = [("user", q), ("assistant", rec.get("output", rec.get("response")))]
    else:
        return None
    # normalise: clean, merge consecutive same-role turns, start with user, end with assistant
    out = []
    for role, text in turns:
        text = _clean(text)
        if not text:
            continue
        if out and out[-1][0] == role:
            out[-1] = (role, out[-1][1] + "\n\n" + text)
        else:
            out.append((role, text))
    while out and out[0][0] != "user":
        out.pop(0)
    while out and out[-1][0] != "assistant":
        out.pop()
    return out or None


def is_english(turns, max_non_ascii=0.05):
    text = " ".join(t for _, t in turns)
    if CJK.search(text):
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if not c.isascii()) / len(letters) <= max_non_ascii


def render(turns):
    """ChatML text + char spans of each user/assistant pair (pairs are the split units)."""
    parts = [SYSTEM_PREFIX]
    for i in range(0, len(turns), 2):
        parts.append(USER_TMPL.format(turns[i][1]))
        parts.append(ASSIST_TMPL.format(turns[i + 1][1]))
    return "".join(parts)


# --------------------------------------------------------------------------- tokenisation / splitting
class Writer:
    def __init__(self, d, mask):
        os.makedirs(d, exist_ok=True)
        self.d, self.mask = d, mask
        self.tok = open(os.path.join(d, "tokens.bin"), "wb")
        self.msk = open(os.path.join(d, "mask.bin"), "wb") if mask else None
        self.offsets = [0]
        self.n_tokens = 0
        self.n_target = 0

    def add(self, ids, m=None):
        self.tok.write(np.asarray(ids, dtype=np.uint16).tobytes())
        if self.msk is not None:
            self.msk.write(np.asarray(m, dtype=np.uint8).tobytes())
            self.n_target += int(np.sum(m))
        self.n_tokens += len(ids)
        self.offsets.append(self.n_tokens)

    def close(self):
        self.tok.close()
        if self.msk:
            self.msk.close()
        np.save(os.path.join(self.d, "index.npy"), np.asarray(self.offsets, dtype=np.int64))
        return {"samples": len(self.offsets) - 1, "tokens": self.n_tokens,
                **({"assistant_tokens": self.n_target} if self.mask else {})}


def split_dialogue(enc, im_start_id, max_len, overlong, need_mask, asst_prefix_len):
    """enc: token ids of the whole rendered dialogue. Splits at <|im_start|> of each user turn."""
    ids = np.asarray(enc, dtype=np.int64)
    starts = np.flatnonzero(ids == im_start_id).tolist()        # system, user1, asst1, user2, asst2, ...
    if len(starts) < 3 or (len(starts) - 1) % 2:
        return []
    header = ids[:starts[1]]
    bounds = starts[1:] + [len(ids)]
    pairs = []                                                   # (user_ids, asst_ids)
    for i in range(0, len(bounds) - 1, 2):
        pairs.append((ids[bounds[i]:bounds[i + 1]], ids[bounds[i + 1]:bounds[i + 2]]))
    out, cur = [], []
    budget = max_len - len(header)

    def flush():
        if cur:
            seq = np.concatenate([header] + [np.concatenate(p) for p in cur])
            m = None
            if need_mask:
                m = np.zeros(len(seq), dtype=np.uint8)
                pos = len(header)
                for u, a in cur:
                    pos += len(u)
                    m[pos + asst_prefix_len: pos + len(a)] = 1   # assistant content + <|im_end|> + \n
                    pos += len(a)
            out.append((seq, m))

    used = 0
    for u, a in pairs:
        n = len(u) + len(a)
        if n > budget:                                         # a single exchange longer than max_len
            flush(); cur, used = [], 0
            if overlong == "truncate" and len(u) + asst_prefix_len < budget:
                cur = [(u, a[:budget - len(u)])]
                flush(); cur = []
            continue
        if used + n > budget:
            flush(); cur, used = [], 0
        cur.append((u, a)); used += n
    flush()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True, metavar="NAME=PATH",
                    help="dataset folder or file (jsonl/json/parquet/zip); repeat for several")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--mask", action="store_true", help="store assistant-token mask (needed for SFT loss)")
    ap.add_argument("--overlong", choices=["truncate", "drop"], default="truncate",
                    help="a single user+assistant exchange longer than max_len: cut its answer, or drop it")
    ap.add_argument("--no_english_filter", action="store_true")
    ap.add_argument("--max_non_ascii", type=float, default=0.05, help="max share of non-ASCII letters")
    ap.add_argument("--no_dedup", action="store_true", help="keep exact duplicate dialogues")
    ap.add_argument("--val_size", type=int, default=2000, help="dialogues held out for validation loss")
    ap.add_argument("--limit", type=int, default=0, help="max dialogues per source (0 = all; for tests)")
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--inspect", type=int, nargs="?", const=3, default=0,
                    help="print N converted examples per source and exit")
    a = ap.parse_args()

    tok = load_tokenizer(LLAMA if os.path.exists(os.path.join(LLAMA, "tokenizer.json")) else OFFICIAL)
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    asst_prefix_len = len(tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"])

    if a.inspect:
        for spec in a.source:
            name, path = spec.split("=", 1)
            shown = 0
            for rec in iter_records(path):
                turns = to_turns(rec)
                if not turns:
                    continue
                text = render(turns)
                ids = tok(text, add_special_tokens=False)["input_ids"]
                print(f"===== {name}  keys={list(rec)[:8]}  turns={len(turns)}  tokens={len(ids)}  "
                      f"english={is_english(turns, a.max_non_ascii)}")
                print(text[:1200] + (" ..." if len(text) > 1200 else ""))
                shown += 1
                if shown >= a.inspect:
                    break
            if shown == 0:
                print(f"===== {name}: no records converted -- unknown schema? first keys:",
                      list(next(iter_records(path), {}))[:12])
        return

    if not a.out:
        sys.exit("--out is required")
    os.makedirs(a.out, exist_ok=True)
    train_w, val_w = Writer(a.out, a.mask), Writer(os.path.join(a.out, "val"), a.mask)
    seen = set()
    stats = {}
    counter = [0]
    t0 = time.time()
    for spec in a.source:
        name, path = spec.split("=", 1)
        st = stats.setdefault(name, {"records": 0, "unparsed": 0, "non_english": 0, "duplicate": 0,
                                     "dialogues": 0, "samples": 0, "tokens": 0, "dropped_split": 0})
        pending = []

        def process(batch):
            texts = [render(t) for t in batch]
            encs = tok(texts, add_special_tokens=False)["input_ids"]
            for enc in encs:
                pieces = split_dialogue(enc, im_start, a.max_len, a.overlong, a.mask, asst_prefix_len)
                if not pieces:
                    st["dropped_split"] += 1
                    continue
                counter[0] += 1                      # every 100th dialogue goes to val until val_size samples
                w = val_w if (counter[0] % 100 == 1 and len(val_w.offsets) - 1 < a.val_size) else train_w
                for seq, m in pieces:
                    w.add(seq, m)
                    if w is train_w:
                        st["samples"] += 1
                        st["tokens"] += len(seq)

        for rec in iter_records(path):
            st["records"] += 1
            turns = to_turns(rec)
            if not turns:
                st["unparsed"] += 1
                continue
            if not a.no_english_filter and not is_english(turns, a.max_non_ascii):
                st["non_english"] += 1
                continue
            if not a.no_dedup:
                h = hashlib.blake2b("\x00".join(t for _, t in turns).encode("utf-8", "ignore"), digest_size=8).digest()
                if h in seen:
                    st["duplicate"] += 1
                    continue
                seen.add(h)
            st["dialogues"] += 1
            pending.append(turns)
            if len(pending) >= a.batch:
                process(pending); pending = []
                if st["dialogues"] % (a.batch * 50) == 0:
                    print(f"  {name}: {st['dialogues']:,} dialogues, {st['tokens'] / 1e6:,.1f}M tokens "
                          f"({time.time() - t0:,.0f}s)", flush=True)
            if a.limit and st["dialogues"] >= a.limit:
                break
        if pending:
            process(pending)
        print(f"[{name}] {json.dumps(st)}", flush=True)

    tr, va = train_w.close(), val_w.close()
    meta = {"max_len": a.max_len, "mask": a.mask, "english_filter": not a.no_english_filter,
            "dedup": not a.no_dedup, "overlong": a.overlong, "train": tr, "val": va, "sources": stats,
            "tokenizer": "models/uLM-28M (12,288 tokens)",
            "paper_reference": "pretrain 1.485B non-padding tokens (len 1024); SFT 323.4M tokens"}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    avg = tr["tokens"] / max(1, tr["samples"])
    print(f"\nDONE  train: {tr['samples']:,} samples, {tr['tokens'] / 1e6:,.1f}M tokens (avg {avg:.0f}/sample)"
          f"   val: {va['samples']:,} samples   -> {a.out}   ({time.time() - t0:,.0f}s)")
    if tr.get("assistant_tokens") is not None:
        print(f"      assistant (loss) tokens: {tr['assistant_tokens']:,}")


if __name__ == "__main__":
    main()
