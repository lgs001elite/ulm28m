"""Paths, model sizes, loading and the learning-rate schedule shared by every script.

uLM-28M has exactly the Llama layout (RMSNorm, rotary positions, grouped-query attention, SwiGLU,
tied embeddings), so training and deployment here use the standard `LlamaForCausalLM` class.
The official release (models/uLM-28M, custom "Swen" code) loads too and is mapped onto Llama.
"""
import math
import os

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(REPO, "models")
OFFICIAL = os.path.join(MODELS, "uLM-28M")          # Hugging Face release (needs trust_remote_code)
LLAMA = os.path.join(MODELS, "uLM-28M-llama")       # same weights, standard Llama format
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "LICENSE",
                   "vocab.json", "merges.txt", "generation_config.json"]

# The paper's five sizes: "hidden-layers" -> (hidden size, layers). 512-8 is the released 28M model.
VARIANTS = {"512-8": (512, 8), "384-8": (384, 8), "256-16": (256, 16), "384-16": (384, 16), "256-8": (256, 8)}

# Paper, zero-shot accuracy (acc_norm; acc for BoolQ). Overall = mean of the five tasks.
PAPER_BENCH = {
    "512-8":  {"params_m": 28.85, "hellaswag": 0.285, "piqa": 0.572, "boolq": 0.598, "arc_challenge": 0.252,
               "openbookqa": 0.242, "overall": 0.390},
    "384-8":  {"params_m": 17.11, "hellaswag": 0.282, "piqa": 0.546, "boolq": 0.621, "arc_challenge": 0.238,
               "openbookqa": 0.250, "overall": 0.387},
    "256-16": {"params_m": 14.43, "hellaswag": 0.268, "piqa": 0.542, "boolq": 0.605, "arc_challenge": 0.261,
               "openbookqa": 0.252, "overall": 0.386},
    "384-16": {"params_m": 29.50, "hellaswag": 0.285, "piqa": 0.535, "boolq": 0.613, "arc_challenge": 0.233,
               "openbookqa": 0.256, "overall": 0.384},
    "256-8":  {"params_m": 8.79, "hellaswag": 0.276, "piqa": 0.529, "boolq": 0.434, "arc_challenge": 0.248,
               "openbookqa": 0.236, "overall": 0.345},
}


def check_weights(model_dir):
    """Git LFS leaves a ~130-byte text pointer instead of the 115 MB weights if git-lfs was not installed."""
    f = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(f) and os.path.getsize(f) < 1000:
        raise SystemExit(f"{f} is a Git LFS pointer, not the weights. Run `git lfs install && git lfs pull`, "
                         f"or `bash ulm_conda_setup.sh` to download them from Hugging Face.")


def device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(model_dir=LLAMA):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir)


def llama_config(hidden=512, layers=8, heads=8, kv_heads=2, vocab=12288):
    """The paper's architecture for a given size: 8 query / 2 key-value heads at every size, SwiGLU width
    8/3 x hidden rounded up to 64 (1408 for 512), rotary base 1e6, tied input/output embeddings.
    Parameter counts match the paper: 512-8 28.84M, 384-8 17.11M, 256-8 8.79M."""
    from transformers import LlamaConfig
    return LlamaConfig(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=64 * ((int(hidden * 8 / 3) + 63) // 64),
        num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads, hidden_act="silu",
        rms_norm_eps=1e-5, rope_theta=1e6, max_position_embeddings=32768, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, attention_bias=False, mlp_bias=False)


def swen_to_llama(src):
    """Official Swen model (custom code) -> LlamaForCausalLM with the same weights."""
    from transformers import LlamaForCausalLM
    c = src.config
    if getattr(c, "rope_scaling", None) or getattr(c, "inference_rope_scaling", False):
        raise SystemExit("this copy uses rope scaling (YaRN); the plain Llama mapping does not cover it")
    cfg = llama_config(c.hidden_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads,
                       c.vocab_size)
    cfg.intermediate_size, cfg.rms_norm_eps, cfg.rope_theta = c.intermediate_size, c.rms_norm_eps, c.rope_theta
    dst = LlamaForCausalLM(cfg)
    sd = {k: v for k, v in src.state_dict().items() if "freqs_" not in k}   # rotary tables are recomputed
    missing, unexpected = dst.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]                   # tied to the embeddings
    if missing or unexpected:
        raise SystemExit(f"weight names differ: missing {missing[:5]} unexpected {unexpected[:5]}")
    dst.tie_weights()
    return dst


def load_model(model_dir=LLAMA, as_llama=False, dtype=torch.float32):
    """Any uLM folder: the Llama copy, a training output, or the official release (custom code)."""
    import json
    from transformers import AutoModelForCausalLM
    check_weights(model_dir)
    mtype = json.load(open(os.path.join(model_dir, "config.json"))).get("model_type")
    if mtype == "llama":
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    # trust_remote_code runs the Python files in the folder: only for folders you trust (pinned download)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=dtype)
    return swen_to_llama(model).to(dtype) if as_llama else model


def save_model(model, out_dir, tokenizer_from=LLAMA):
    """save_pretrained + the tokenizer/chat-template files, so the folder works on its own."""
    import shutil
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for f in TOKENIZER_FILES:
        p = os.path.join(tokenizer_from, f)
        if os.path.exists(p) and not os.path.exists(os.path.join(out_dir, f)):
            shutil.copy2(p, out_dir)


def count_params(model):
    """Unique parameters (the tied embedding counted once): 28,844,544 for 512-8."""
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            n += p.numel()
    return n


def lr_at(step, total, peak, warmup_frac=0.02, min_warmup=10, floor_frac=0.10):
    """The paper's schedule: linear warmup over 2% of the steps (at least 10), cosine decay to 10% of peak."""
    warm = max(min_warmup, int(warmup_frac * total))
    if step < warm:
        return peak * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return peak * (floor_frac + (1 - floor_frac) * 0.5 * (1 + math.cos(math.pi * prog)))
