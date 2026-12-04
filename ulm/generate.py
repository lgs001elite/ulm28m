"""Text generation the way the model card describes, written out step by step.

  prompt -> chat template -> token ids -> [model -> logits -> pick next token -> append] x N -> text

The loop keeps the key/value cache (`past_key_values`), so each step only runs the one new token.
"""
import time

import torch

REF_QUESTION = "What is the capital of France?"
REF_TEXT = "The capital of France is Paris."                  # model card: greedy reference answer
REF_IDS = [1168, 5118, 297, 6850, 327, 4462, 16, 2]


def encode(tok, question, device, system=None):
    """Chat template -> token ids. No extra special tokens and no token_type_ids, as the card requires."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_tensors="pt")
    return enc["input_ids"].to(device)


def pick(logits, greedy, temperature, top_p):
    """Greedy: the most likely token. Sampling: temperature, then nucleus (top-p) sampling."""
    if greedy:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, -1)
    sp, si = probs.sort(descending=True)
    sp = sp * ((sp.cumsum(-1) - sp) < top_p)                 # smallest set of tokens with mass >= top_p
    return int(si[torch.multinomial(sp / sp.sum(), 1)])


@torch.no_grad()
def generate(tok, model, question, greedy=False, words=8, max_new=32, temperature=0.5, top_p=0.9, system=None):
    """-> (token ids, full text, first `words` words, seconds to first token, total seconds).
    Stops at <|im_end|>, after max_new tokens, or (sampling) once `words` words are complete."""
    dev = next(model.parameters()).device
    cur = encode(tok, question, dev, system)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    past, out, first = None, [], None
    sync()
    t0 = time.perf_counter()
    for _ in range(max_new):
        o = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = o.past_key_values
        t = pick(o.logits[0, -1].float(), greedy, temperature, top_p)
        sync()
        if first is None:
            first = time.perf_counter() - t0
        out.append(t)
        if t == tok.eos_token_id:
            break
        if not greedy and len(tok.decode(out, skip_special_tokens=True).split()) > words:
            break                                            # one word past the limit = the last word is complete
        cur = torch.tensor([[t]], device=dev)
    secs = time.perf_counter() - t0
    text = tok.decode(out, skip_special_tokens=True).strip()
    return out, text, " ".join(text.split()[:words]), first, secs
