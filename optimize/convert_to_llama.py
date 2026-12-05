#!/usr/bin/env python3
"""Convert the official uLM-28M (custom "Swen" code) to the standard Llama format.

The layers are the same as Llama's, so the weights map one-to-one; in fact the weight file comes out
byte-identical and only config.json changes (SwenForCausalLM -> LlamaForCausalLM). The result loads
without trust_remote_code and works with standard tools (transformers, vLLM, llama.cpp/Ollama via
GGUF, ONNX, ExecuTorch). The script checks that both versions give the same logits before saving.

  python optimize/convert_to_llama.py                     # models/uLM-28M -> models/uLM-28M-llama
  python optimize/convert_to_llama.py --src A --out B
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ulm import common  # noqa: E402
from ulm.generate import REF_QUESTION, encode  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=common.OFFICIAL)
    ap.add_argument("--out", default=common.LLAMA)
    a = ap.parse_args()

    src = common.load_model(a.src).eval()                     # official code (trust_remote_code)
    dst = common.swen_to_llama(src).eval()
    tok = common.load_tokenizer(a.src)
    ids = encode(tok, REF_QUESTION, "cpu")
    with torch.no_grad():
        diff = (src(input_ids=ids).logits - dst(input_ids=ids).logits).abs().max().item()
    print(f"max |logit difference| original vs Llama format: {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("the converted model does not match; not saved")
    common.save_model(dst, a.out, tokenizer_from=a.src)
    print(f"saved {a.out} (LlamaForCausalLM, {common.count_params(dst):,} parameters, no custom code)")


if __name__ == "__main__":
    main()
