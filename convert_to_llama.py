#!/usr/bin/env python3
"""Convert uLM-28M to the standard Llama format (no custom code needed to load it afterwards).

uLM-28M's layers are the same as Llama's: RMSNorm, rotary embeddings (theta 1e6), grouped-query attention
(8 query / 2 key-value heads), SwiGLU feed-forward and tied input/output embeddings. Saving it as
LlamaForCausalLM lets standard tools use it: plain transformers (no trust_remote_code), vLLM, llama.cpp /
Ollama (via GGUF), ONNX, ExecuTorch. The script checks that both versions give the same logits.

  python convert_to_llama.py                          # uLM-28M/ -> uLM-28M-llama/
  python convert_to_llama.py --src uLM-28M --out uLM-28M-llama
"""
import argparse
import os
import shutil

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                   "vocab.json", "merges.txt", "generation_config.json", "LICENSE"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(HERE, "uLM-28M"))
    ap.add_argument("--out", default=os.path.join(HERE, "uLM-28M-llama"))
    a = ap.parse_args()

    src = AutoModelForCausalLM.from_pretrained(a.src, trust_remote_code=True, dtype=torch.float32).eval()
    c = src.config
    if getattr(c, "rope_scaling", None) or getattr(c, "inference_rope_scaling", False):
        raise SystemExit("this copy uses rope scaling (YaRN); the plain Llama conversion does not cover it")
    cfg = LlamaConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size, intermediate_size=c.intermediate_size,
        num_hidden_layers=c.num_hidden_layers, num_attention_heads=c.num_attention_heads,
        num_key_value_heads=c.num_key_value_heads, hidden_act=c.hidden_act, rms_norm_eps=c.rms_norm_eps,
        rope_theta=c.rope_theta, max_position_embeddings=c.max_position_embeddings, tie_word_embeddings=True,
        bos_token_id=c.bos_token_id, eos_token_id=c.eos_token_id, pad_token_id=c.pad_token_id,
        attention_bias=False, mlp_bias=False, torch_dtype="float32")
    dst = LlamaForCausalLM(cfg).eval()

    sd = {k: v for k, v in src.state_dict().items() if "freqs_" not in k}   # rotary tables are recomputed
    missing, unexpected = dst.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]                   # tied to the embeddings
    if missing or unexpected:
        raise SystemExit(f"weight names differ: missing {missing[:5]} unexpected {unexpected[:5]}")
    dst.tie_weights()

    tok = AutoTokenizer.from_pretrained(a.src, trust_remote_code=True)
    text = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        diff = (src(input_ids=ids).logits - dst(input_ids=ids).logits).abs().max().item()
    print(f"max |logit difference| original vs Llama format: {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("the converted model does not match; not saved")

    os.makedirs(a.out, exist_ok=True)
    dst.save_pretrained(a.out, safe_serialization=True)
    for f in TOKENIZER_FILES:
        if os.path.exists(os.path.join(a.src, f)):
            shutil.copy2(os.path.join(a.src, f), a.out)
    print(f"saved {a.out} (LlamaForCausalLM, {sum(p.numel() for p in dst.parameters()):,} parameters, "
          f"no custom code)")


if __name__ == "__main__":
    main()
