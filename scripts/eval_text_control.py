"""Text-domain control with the same visual readout.

Runs the same VLM backend, letter readout and L0 on a text-only state, using a
20-intent BANKING77 subset. This isolates the domain shift: the model, readout
and option labels are held fixed; only the state changes from an image to text.

    python scripts/eval_text_control.py --models Qwen/Qwen3-VL-2B-Instruct \
        --limit 300 --out-dir research/visual_bias/text_control
"""
import argparse
import gc
import json
import platform
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_visual_bias import boot_summary, default_batch, model_slug, summarise, tv_distance

from anyjev import Decider, Question, VisualState

_ROOT = Path(__file__).resolve().parents[1]


def load_banking(limit, k, seed):
    from datasets import load_dataset

    ds = load_dataset("mteb/banking77")
    train, test = ds["train"], ds["test"]
    def label(row):
        return str(row.get("label_text") or row["label"])

    counts = Counter(label(r) for r in train)
    subset = sorted(counts, key=lambda c: (-counts[c], c))[:k]
    subset = sorted(subset)
    keep = set(subset)
    rows = [(r["text"], label(r)) for r in test if label(r) in keep]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order[:limit]]
    return subset, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/text_control"))
    args = ap.parse_args()

    import torch
    import transformers

    import anyjev
    from anyjev.backends.hf_vlm import HFVLMBackend

    subset, rows = load_banking(args.limit, args.k, args.seed)
    print(f"items={len(rows)} classes={len(subset)}", flush=True)
    truth = [y for _, y in rows]
    states = [VisualState(text=f"Customer request: {x}") for x, _ in rows]
    q = Question.choice("What does the customer want?", subset, name="intent")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for model in models:
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=None)
        runs, rev = {}, {}
        timings = {}
        for level in ("raw", "L0"):
            t0 = time.time()
            runs[level] = [Decider(backend, prior="none").decide(s, [q], level=level)["intent"]
                           for s in states]
            timings[level] = time.time() - t0
        # the reversed read uses a reversed option list, not the same Question
        for level in ("raw", "L0"):
            qr = Question.choice(q.text, subset[::-1], name="intent")
            rev[level] = [Decider(backend, prior="none").decide(s, [qr], level=level)["intent"]
                          for s in states]
        result = {
            "model": model, "dataset": "mteb/banking77", "subset": subset,
            "n": len(rows), "limit": args.limit, "seed": args.seed,
            "env": {
                "date": datetime.now().isoformat(timespec="seconds"),
                "python": platform.python_version(), "anyjev": anyjev.__version__,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "dtype": args.dtype, "batch_size": batch_size,
            },
            "metrics": {},
            "bootstrap": {},
        }
        for level in ("raw", "L0"):
            result["metrics"][level] = {**summarise(runs[level], truth),
                                        "seconds": timings[level]}
            flip = np.asarray([a.argmax != b.argmax
                               for a, b in zip(runs[level], rev[level])], int)
            tv = np.asarray([tv_distance(a.probs, b.probs[::-1])
                             for a, b in zip(runs[level], rev[level])], float)
            result["metrics"][level]["flip"] = float(flip.mean())
            result["metrics"][level]["tv"] = float(tv.mean())
            result["bootstrap"][level] = {
                "acc": boot_summary(np.asarray([d.argmax == t for d, t in zip(runs[level], truth)], int)),
                "flip": boot_summary(flip),
            }
        out = out_dir / f"banking20_{model_slug(model)}.json"
        out.write_text(json.dumps(result, indent=1))
        print(model, result["metrics"], flush=True)
        print("wrote", out, flush=True)
        del backend
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
