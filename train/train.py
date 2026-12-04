#!/usr/bin/env python3
"""Train uLM models with the paper's recipe: pretraining from scratch, instruction tuning (SFT),
or fine-tuning the released model on your own chats. Uses the standard LlamaForCausalLM class
(uLM-28M is exactly a small Llama), so every output folder loads in transformers without custom
code and works with inference/ulm_run.py and the deployment tools.

Recipe (Cheng et al., EMNLP 2026): AdamW betas (0.9, 0.95), eps 1e-8, weight decay 0.1, gradient
clipping 1.0, global batch 64, bf16, linear warmup over 2% of steps then cosine decay to 10% of the
peak. Pretraining: lr 5e-4, sequence length 1024, 3 epochs. SFT: lr 1e-4, length 512, 3 epochs,
loss on the assistant's words only.

  # pretrain the released size from scratch (data from train/prepare_data.py)
  python train/train.py --data data/pretrain --out runs/pt_512-8 --variant 512-8
  # SFT on top of it
  python train/train.py --data data/sft --out runs/sft_512-8 --init runs/pt_512-8/final \\
                        --lr 1e-4 --seq 512 --loss_on assistant
  # fine-tune the released model on your own chats
  python train/train.py --data data/sft_mine --out runs/mine --init models/uLM-28M-llama \\
                        --lr 5e-5 --seq 512 --loss_on assistant --batch 16

Output folders: <out>/last (resume point), <out>/epochN, <out>/final -- each a complete model folder.
Run again with the same command to resume from <out>/last. Logs: <out>/log.jsonl, <out>/run.json.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ulm import common  # noqa: E402


class TokenData:
    """Token files written by prepare_data.py: tokens.bin (uint16), index.npy (offsets), mask.bin (1 = assistant)."""

    def __init__(self, d, need_mask):
        if not os.path.exists(os.path.join(d, "tokens.bin")):
            sys.exit(f"no prepared data in {d}: run train/prepare_data.py first")
        self.tokens = np.memmap(os.path.join(d, "tokens.bin"), dtype=np.uint16, mode="r")
        self.index = np.load(os.path.join(d, "index.npy"))
        mp = os.path.join(d, "mask.bin")
        self.mask = np.memmap(mp, dtype=np.uint8, mode="r") if os.path.exists(mp) else None
        if need_mask and self.mask is None:
            sys.exit(f"--loss_on assistant needs {mp}: re-run prepare_data.py with --mask")

    def __len__(self):
        return len(self.index) - 1

    def batch(self, idxs, seq, need_mask):
        """Inputs x and targets y (= x shifted by one). Positions that must not count are -100:
        padding, and with --loss_on assistant everything except the assistant's reply."""
        rows = [(int(self.index[i]), min(int(self.index[i + 1]), int(self.index[i]) + seq)) for i in idxs]
        T = max(e - s for s, e in rows)
        x = np.zeros((len(rows), T), dtype=np.int64)                  # pad id 0 = <|endoftext|>
        y = np.full((len(rows), T), -100, dtype=np.int64)
        for r, (s, e) in enumerate(rows):
            ids = self.tokens[s:e].astype(np.int64)
            x[r, :len(ids)] = ids
            tgt = ids[1:].copy()                                       # next-token targets
            if need_mask:
                tgt[~self.mask[s + 1:e].astype(bool)] = -100
            y[r, :len(ids) - 1] = tgt
        return torch.from_numpy(x), torch.from_numpy(y)


def loss_sum(model, x, y, amp_dtype, dev):
    """Cross-entropy summed over target positions. Right padding needs no attention mask: attention is
    causal, so real tokens never see the padding after them, and padding never counts in the loss."""
    with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(input_ids=x).logits
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")


def evaluate(model, data, args, dev, amp_dtype, max_batches=50):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for b in range(0, min(len(data), max_batches * args.micro_batch), args.micro_batch):
            x, y = data.batch(range(b, min(b + args.micro_batch, len(data))), args.seq, args.loss_on == "assistant")
            x, y = x.to(dev), y.to(dev)
            tot += loss_sum(model, x, y, amp_dtype, dev).item()
            n += int((y != -100).sum())
    model.train()
    return tot / max(1, n)


def save(model, opt, path, state, tokenizer_from):
    """A complete model folder + optimizer and progress, written to a temp folder then swapped in."""
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    common.save_model(model, tmp, tokenizer_from=tokenizer_from)
    if opt is not None:
        torch.save(opt.state_dict(), os.path.join(tmp, "optimizer.pt"))
    json.dump(state, open(os.path.join(tmp, "train_state.json"), "w"), indent=2)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder written by prepare_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="512-8", choices=sorted(common.VARIANTS),
                    help="size when training from scratch (hidden-layers); 512-8 is the released model")
    ap.add_argument("--init", help="start from this model folder (fine-tuning / SFT) instead of from scratch")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=64, help="global batch (sequences per optimizer step)")
    ap.add_argument("--micro_batch", type=int, default=16, help="sequences per forward pass (lower if out of memory)")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min_lr_frac", type=float, default=0.10)
    ap.add_argument("--warmup_frac", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--loss_on", choices=["all", "assistant"], default="all")
    ap.add_argument("--scale_steps", action="store_true", help="paper's budgets for smaller sizes: steps x (28.85M / params)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (quick tests)")
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(common.device())
    torch.manual_seed(args.seed)
    amp_dtype = torch.bfloat16 if (args.precision == "bf16" and dev.type == "cuda") else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    need_mask = args.loss_on == "assistant"
    train = TokenData(args.data, need_mask)
    vdir = os.path.join(args.data, "val")
    val = TokenData(vdir, need_mask) if os.path.exists(os.path.join(vdir, "index.npy")) else None
    val = val if val is not None and len(val) > 0 else None

    last = os.path.join(args.out, "last")
    tokenizer_from = args.init or (common.LLAMA if os.path.exists(os.path.join(common.LLAMA, "tokenizer.json"))
                                   else common.OFFICIAL)
    if os.path.exists(os.path.join(last, "train_state.json")):
        model = common.load_model(last)
        print(f"resuming from {last}")
    elif args.init:
        model = common.load_model(args.init, as_llama=True)      # official release is mapped onto Llama
        print(f"starting from {args.init}")
    else:
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM(common.llama_config(*common.VARIANTS[args.variant]))
        print(f"new {args.variant} model, random weights")
    variant = f"{model.config.hidden_size}-{model.config.num_hidden_layers}"
    n_params = common.count_params(model)
    model.to(dev).train()

    accum = max(1, args.batch // args.micro_batch)
    steps_per_epoch = len(train) // args.batch
    if steps_per_epoch == 0:
        sys.exit(f"only {len(train)} samples -- fewer than one batch of {args.batch} (lower --batch)")
    total = int(math.ceil(args.epochs * steps_per_epoch))
    if args.scale_steps:
        total = int(round(total * 28.85e6 / n_params))
    if args.max_steps:
        total = min(total, args.max_steps)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.wd,
                            fused=dev.type == "cuda")
    step = 0
    if os.path.exists(os.path.join(last, "train_state.json")):
        st = json.load(open(os.path.join(last, "train_state.json")))
        step, total = int(st["step"]), int(st["total_steps"])
        if os.path.exists(os.path.join(last, "optimizer.pt")):
            opt.load_state_dict(torch.load(os.path.join(last, "optimizer.pt"), map_location=dev, weights_only=True))
        print(f"resumed at step {step}/{total}")

    run_model = torch.compile(model) if args.compile else model
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump({"variant": variant, "params": n_params, "train_samples": len(train),
                   "steps_per_epoch": steps_per_epoch, "total_steps": total, "device": str(dev),
                   "torch": torch.__version__, "args": vars(args)}, f, indent=2)
    print(f"device {dev} | {variant}: {n_params:,} params | {len(train):,} samples | {steps_per_epoch:,} steps/epoch "
          f"| total {total:,} steps | batch {args.batch} = {accum} x {args.micro_batch} | seq {args.seq} | lr {args.lr} "
          f"| loss on {args.loss_on}", flush=True)

    def state(epoch):
        return {"step": step, "total_steps": total, "epoch": epoch, "variant": variant}

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    rng_epoch, perm = -1, None
    t_last, tok_count = time.time(), 0
    while step < total:
        epoch = step // steps_per_epoch
        if epoch != rng_epoch:                                         # new shuffle every epoch
            perm = np.random.default_rng(args.seed + epoch).permutation(len(train))
            rng_epoch = epoch
        pos = (step % steps_per_epoch) * args.batch
        idxs = perm[pos:pos + args.batch]
        lr = common.lr_at(step, total, args.lr, args.warmup_frac, 10, args.min_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr

        # one optimizer step = one global batch, run as micro-batches; loss averaged over all target tokens
        batches = [train.batch(idxs[i:i + args.micro_batch], args.seq, need_mask)
                   for i in range(0, len(idxs), args.micro_batch)]
        n_tgt = sum(int((y != -100).sum()) for _, y in batches)
        step_loss = 0.0
        for x, y in batches:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = loss_sum(run_model, x, y, amp_dtype, dev) / max(1, n_tgt)
            loss.backward()                                            # gradients add up across micro-batches
            step_loss += loss.item()
            tok_count += int((x != 0).sum())
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0 or step == total or step == 1:
            dt = time.time() - t_last
            eta_h = (total - step) * (dt / (args.log_every if step > 1 else 1)) / 3600
            rec = {"step": step, "epoch": round(step / steps_per_epoch, 3), "loss": round(step_loss, 4), "lr": lr,
                   "grad_norm": round(float(gnorm), 3), "tok_per_s": int(tok_count / max(dt, 1e-9)),
                   "eta_h": round(eta_h, 2)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t_last, tok_count = time.time(), 0
        if val is not None and (step % args.eval_every == 0 or step == total):
            vl = evaluate(run_model, val, args, dev, amp_dtype)
            rec = {"step": step, "val_loss": round(vl, 4), "val_ppl": round(math.exp(min(vl, 20)), 2)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.save_every == 0 or step == total:
            save(model, opt, last, state(step // steps_per_epoch), tokenizer_from)
        if step % steps_per_epoch == 0:
            save(model, None, os.path.join(args.out, f"epoch{step // steps_per_epoch}"),
                 state(step // steps_per_epoch), tokenizer_from)

    final = os.path.join(args.out, "final")
    save(model, None, final, state(int(math.ceil(step / steps_per_epoch))), tokenizer_from)
    print(f"done: {final}\n  try it:  python inference/ulm_run.py chat --model-dir {final}")


if __name__ == "__main__":
    main()
