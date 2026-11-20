"""Slot-randomization ablation on fixed-option datasets.

On EuroSAT/Pets the class list is fixed, so slot = class. This script keeps the
same items but permutes the class-to-slot mapping per item, then re-reads raw and
L0. If L0's loss on the original list disappears under the randomized mapping,
the loss is the position/class confound rather than a pure position effect.

    python scripts/eval_visual_slotrandom.py --dataset eurosat \
        --models Qwen/Qwen3-VL-4B-Instruct --limit 300
"""
import argparse
import json
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_visual_bias import boot_summary, default_batch, model_slug, summarise

from anyjev import Decider, Question, VisualState

_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["eurosat", "pets"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data-root", default="/tmp/anyjev_data")
    ap.add_argument("--image-dir", default=str(_ROOT / "research/visual_bias/stage2_images"))
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/pilot_slotrandom"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    import transformers
    from visual_datasets import load_items

    import anyjev
    from anyjev.backends.hf_vlm import HFVLMBackend

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_items(args.dataset, limit=args.limit, seed=args.seed,
                       image_dir=str(_ROOT / "research/visual_bias/stage2_images"),
                       data_root=args.data_root)
    truth = [it["answer"] for it in items]
    print(f"dataset={args.dataset} items={len(items)} slot-random models={models}", flush=True)

    for model in models:
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=args.max_pixels)
        t0 = time.time()
        orig_raw, orig_l0, rand_raw, rand_l0 = [], [], [], []
        per_item = []
        for idx, it in enumerate(items):
            state = VisualState(text=it.get("state", ""), images=tuple(it["images"]))
            options = list(it["options"])
            q = Question.choice(it["question"], options, name="answer")
            o_raw = Decider(backend, prior="none").decide(state, [q], level="raw")["answer"]
            o_l0 = Decider(backend, prior="none").decide(state, [q], level="L0")["answer"]
            rng = random.Random(args.seed + idx)
            perm = list(range(len(options)))
            rng.shuffle(perm)
            choices = [options[i] for i in perm]
            qr = Question.choice(it["question"], choices, name="answer")
            r_raw = Decider(backend, prior="none").decide(state, [qr], level="raw")["answer"]
            r_l0 = Decider(backend, prior="none").decide(state, [qr], level="L0")["answer"]
            orig_raw.append(o_raw)
            orig_l0.append(o_l0)
            rand_raw.append(r_raw)
            rand_l0.append(r_l0)
            per_item.append({"id": it["id"], "answer": it["answer"], "perm": perm,
                             "orig_raw": o_raw.argmax, "orig_L0": o_l0.argmax,
                             "rand_raw": r_raw.argmax, "rand_L0": r_l0.argmax})
        correct = lambda ds: np.asarray([d.argmax == t for d, t in zip(ds, truth)], int)
        oraw, ol0, rraw, rl0 = map(correct, (orig_raw, orig_l0, rand_raw, rand_l0))
        metrics = {
            "orig_raw": summarise(orig_raw, truth), "orig_L0": summarise(orig_l0, truth),
            "rand_raw": summarise(rand_raw, truth), "rand_L0": summarise(rand_l0, truth),
        }
        deltas = {
            "orig_L0_minus_raw": ol0 - oraw,
            "rand_L0_minus_raw": rl0 - rraw,
            "rand_raw_minus_orig_raw": rraw - oraw,
            "rand_L0_minus_orig_L0": rl0 - ol0,
        }
        result = {
            "dataset": args.dataset, "model": model, "n": len(items),
            "limit": args.limit, "seed": args.seed,
            "env": {
                "date": datetime.now().isoformat(timespec="seconds"),
                "python": platform.python_version(), "anyjev": anyjev.__version__,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "dtype": args.dtype, "batch_size": batch_size, "max_pixels": args.max_pixels,
            },
            "metrics": metrics,
            "bootstrap": {k: boot_summary(v) for k, v in deltas.items()},
            "seconds": round(time.time() - t0, 3),
            "per_item": per_item,
        }
        out = Path(args.out) if args.out and len(models) == 1 else \
            out_dir / f"{args.dataset}_{model_slug(model)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        for k, v in metrics.items():
            print(f"{model} {k} {v}", flush=True)
        for k, v in result["bootstrap"].items():
            print(f"{model} delta {k} {v}", flush=True)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
