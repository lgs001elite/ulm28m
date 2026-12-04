#!/usr/bin/env python3
"""The paper's zero-shot benchmarks with lm-evaluation-harness, printed next to the paper's numbers.
Metrics as in the paper: acc_norm for HellaSwag, PIQA, ARC-Challenge, OpenBookQA; acc for BoolQ;
Overall = mean of the five. The five datasets download from Hugging Face on first use.

  python eval/zero_shot.py --model models/uLM-28M-llama                 # released model (~30 min on GPU)
  python eval/zero_shot.py --model runs/mine/final --variant 512-8      # your trained model
  python eval/zero_shot.py --model models/uLM-28M-llama --limit 200     # quick look (not comparable)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ulm import common  # noqa: E402

TASKS = ["hellaswag", "piqa", "boolq", "arc_challenge", "openbookqa"]
METRIC = {"hellaswag": "acc_norm", "piqa": "acc_norm", "boolq": "acc", "arc_challenge": "acc_norm",
          "openbookqa": "acc_norm"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=common.LLAMA, help="model folder")
    ap.add_argument("--variant", default="512-8", choices=sorted(common.VARIANTS), help="paper row to compare with")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--batch_size", default="64")
    ap.add_argument("--device", default=None, help="cuda / cpu / mps (default: best available)")
    ap.add_argument("--limit", type=float, default=None, help="examples per task (quick look only)")
    ap.add_argument("--include_path", default=None, help="extra lm-eval task folder")
    ap.add_argument("--out", default=None, help="results JSON (default: results/<model name>.json)")
    a = ap.parse_args()
    common.check_weights(a.model)

    import lm_eval
    from lm_eval.tasks import TaskManager

    custom = json.load(open(os.path.join(a.model, "config.json"))).get("model_type") != "llama"
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    t0 = time.time()
    res = lm_eval.simple_evaluate(
        model="hf", model_args=f"pretrained={a.model},dtype=float32" + (",trust_remote_code=True" if custom else ""),
        tasks=tasks, num_fewshot=0, batch_size=a.batch_size, device=a.device or common.device(), limit=a.limit,
        task_manager=TaskManager(include_path=a.include_path) if a.include_path else None, log_samples=False)
    scores = {}
    for t in tasks:
        r = res["results"].get(t, {})
        m = METRIC.get(t, "acc_norm" if "acc_norm,none" in r else "acc")
        scores[t] = r.get(f"{m},none")
    if all(scores.get(t) is not None for t in TASKS):
        scores["overall"] = sum(scores[t] for t in TASKS) / len(TASKS)
    paper = common.PAPER_BENCH.get(a.variant, {})

    name = os.path.basename(os.path.normpath(a.model))
    out = a.out or os.path.join("results", f"{name}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"model": a.model, "variant": a.variant, "limit": a.limit, "scores": scores, "paper": paper,
               "lm_eval_version": getattr(lm_eval, "__version__", "?"), "raw": res["results"],
               "seconds": round(time.time() - t0)}, open(out, "w"), indent=2, default=str)

    print(f"\nZero-shot results for {a.model}" + (f"  (limit={a.limit}: NOT comparable to the paper)" if a.limit else ""))
    print(f"| {'task':<14} | metric   | {'yours':>6} | {'paper ' + a.variant:>12} | {'diff':>6} |")
    print(f"|{'-' * 16}|----------|{'-' * 8}|{'-' * 14}|{'-' * 8}|")
    for t, y in scores.items():
        p = paper.get(t)
        ys = f"{y:.3f}" if isinstance(y, float) else "  n/a"
        ps = f"{p:.3f}" if isinstance(p, float) else "n/a"
        ds = f"{y - p:+.3f}" if isinstance(y, float) and isinstance(p, float) else ""
        print(f"| {t:<14} | {METRIC.get(t, 'mean'):<8} | {ys:>6} | {ps:>12} | {ds:>6} |")
    print(f"\nsaved {out}  ({time.time() - t0:,.0f}s)")


if __name__ == "__main__":
    main()
