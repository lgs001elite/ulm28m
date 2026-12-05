# ulm28m

A hands-on repository for learning the full life cycle of a small language model — **run → train → evaluate →
optimize → deploy** — with [uLM-28M](https://huggingface.co/Sensente/uLM-28M), the 28.8M-parameter model from
*Micro Language Models Enable Instant Responses* (Cheng et al., EMNLP 2026, [arXiv 2604.19642](https://arxiv.org/abs/2604.19642)).

uLM-28M writes only the first ~8 words of a reply, almost instantly and on small devices; a large model then
continues from that prefix. Its layers are exactly those of a small Llama, so this repository trains and deploys it
with the standard `LlamaForCausalLM` class and needs no custom model code.

中文学习指南（训练、优化、部署的原理与对应代码）：[docs/GUIDE.zh.md](docs/GUIDE.zh.md)

## Structure

```
ulm28m/
├── ulm_conda_setup.sh        one-time setup: conda env, packages, weights, check
├── requirements.txt          tested versions (transformers must stay 4.x)
├── ulm/                      shared code used by every script
│   ├── common.py                 paths, the five model sizes, loading/saving, LR schedule
│   └── generate.py               generation loop written out step by step (chat template, KV cache, sampling)
├── models/
│   ├── uLM-28M/                  official release (custom "Swen" code, needs trust_remote_code)
│   └── uLM-28M-llama/            the same weights in standard Llama format (no custom code)
├── inference/ulm_run.py      run the model: check / ask / chat / bench
├── train/
│   ├── download_data.py          the paper's datasets (~20 GB)
│   ├── prepare_data.py           chats -> token files (chat template, splitting, assistant mask)
│   ├── train.py                  pretraining, SFT, or fine-tuning with the paper's recipe
│   └── examples/my_chats.jsonl   32 example chats in the format your own data should have
├── eval/zero_shot.py         the paper's five zero-shot benchmarks, next to the paper's numbers
├── optimize/
│   ├── convert_to_llama.py       official -> Llama format (checks the logits match)
│   └── benchmark.py              fp32 vs bf16 vs int8: size, speed, and whether answers change
├── deploy/
│   ├── collab_demo.py            the paper's idea in the terminal: local uLM opening + large-model continuation
│   ├── chat_app.py               the same as a chat box in the browser (standard library web server)
│   └── chat.html                 the chat page
└── docs/GUIDE.zh.md          learning guide (Chinese)
```

## Setup

The weights are stored with Git LFS. Install it before cloning, or let the setup script download them from
Hugging Face:

```bash
git lfs install                                   # once per machine, so clones get the real 115 MB weights
git clone https://github.com/lgs001elite/ulm28m && cd ulm28m
bash ulm_conda_setup.sh                           # conda env "ulm" + PyTorch (CUDA 13 on the DGX Spark) + check
conda activate ulm
```

The check prints `text: ok | token ids: ok` for both model folders when everything is right.

## The life cycle, one command per stage

Run everything from the repository root inside `conda activate ulm`.

```bash
# 1. Run
python inference/ulm_run.py check                          # greedy answer must match the model card exactly
python inference/ulm_run.py ask "How do vaccines work?"    # an 8-word opening + timing
python inference/ulm_run.py bench 20                       # latency baseline

# 2. Train: fine-tune the released model on your own chats (minutes)
python train/prepare_data.py --out data/sft_mine --max_len 512 --mask --val_size 20 --source mine=train/examples
python train/train.py --data data/sft_mine --out runs/mine --init models/uLM-28M-llama \
    --lr 5e-5 --seq 512 --loss_on assistant --batch 16 --micro_batch 8
python inference/ulm_run.py chat --model-dir runs/mine/final

# 2b. Train from scratch with the paper's data (about a day per model on the DGX Spark)
python train/download_data.py pretrain sft
python train/prepare_data.py --out data/pretrain --max_len 1024 --source ultrachat=data/raw/ultrachat \
    --source moss=data/raw/moss --source linksoul=data/raw/linksoul
python train/prepare_data.py --out data/sft --max_len 512 --mask --source magpie=data/raw/magpie
python train/train.py --data data/pretrain --out runs/pt_512-8 --variant 512-8          # lr 5e-4, seq 1024
python train/train.py --data data/sft --out runs/sft_512-8 --init runs/pt_512-8/final --lr 1e-4 --seq 512 --loss_on assistant

# 3. Evaluate (pip install lm-eval==0.4.13)
python eval/zero_shot.py --model models/uLM-28M-llama      # paper: overall 0.390

# 4. Optimize
python optimize/benchmark.py --device cpu                  # fp32 / bf16 / int8 trade-offs

# 5. Deploy: local opening + large-model continuation (start Ollama first)
python deploy/collab_demo.py "How do vaccines work?"
python deploy/chat_app.py                                  # chat box at http://127.0.0.1:7860
```

To open the chat box on another computer, forward the port over SSH, for example
`ssh -J <jump-host> -L 7860:127.0.0.1:7860 <spark>`, then browse to http://127.0.0.1:7860 there.

Training runs resume when started again with the same command. Use `nohup … > train.log 2>&1 &` for long runs.

## Things worth knowing

- **The weight file is the same in both model folders.** `models/uLM-28M/model.safetensors` and
  `models/uLM-28M-llama/model.safetensors` are byte-identical (sha256 `a8443932…`); conversion only replaces
  `config.json` and drops the custom code.
- **Optimizations change answers.** On a cloud CPU (4 threads), `optimize/benchmark.py` gave: fp32 115.4 MB,
  179 ms per 12-token answer; bf16 57.7 MB, same answers on 10/10 prompts; int8 54.1 MB, 134 ms, but the same
  answer on only 2/10 prompts. Measure on your own device, and check quality with `eval/zero_shot.py`.
- **Five sizes.** `--variant` accepts the paper's sizes 512-8 (28.84M), 384-8 (17.11M), 256-16 (14.43M),
  384-16 (29.50M) and 256-8 (8.79M); the parameter counts match the paper exactly.
- **Not yet covered:** GGUF/Ollama export of uLM itself, mobile (ExecuTorch), vLLM serving.

## Credits and licence

uLM-28M, its tokenizer and the official model code are by the paper's authors (MIT, `models/uLM-28M/LICENSE`;
[Hugging Face](https://huggingface.co/Sensente/uLM-28M), [GitHub](https://github.com/Sensente/micro-language-model-project)).
The scripts here are MIT-licensed (`LICENSE`). Data downloaded by `train/download_data.py` keeps its own licences.
