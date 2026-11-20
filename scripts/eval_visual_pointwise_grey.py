"""Pointwise content-free prior: score each option alone on a grey image.

For each item the real pointwise scores are read back from the pilot JSON; this
script only runs the grey pass. With
    f_real(o) = log P(yes|x,q,o) - log P(no|x,q,o)
    f_grey(o) = the same on a uniform grey image
the corrected distribution is
    pi_alpha(o) = softmax_o [ f_real(o) - alpha * f_grey(o) ]
which is the pointwise analogue of `prior="content_free"`.

    python scripts/eval_visual_pointwise_grey.py --dataset aokvqa \
        --models Qwen/Qwen3-VL-4B-Instruct --limit 0
"""
import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_visual_bias import default_batch, model_slug, summarise
from eval_visual_pointwise import POINTWISE_SYSTEM, label_id_sets, pointwise_probs, score_pointwise

from anyjev import Decision, Question

_ROOT = Path(__file__).resolve().parents[1]


def grey_paths(item, image_dir):
    """Create (or reuse) a uniform grey image per real image."""
    from PIL import Image

    out = []
    for j, path in enumerate(item["images"]):
        grey = Path(image_dir) / f"{item['id']}_grey_{j}.png"
        if not grey.exists():
            with Image.open(path) as im:
                Image.new("RGB", im.size, (128, 128, 128)).save(grey)
        out.append(str(grey))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["aokvqa", "scienceqa", "mmmu", "cvbench", "eurosat", "pets",
                             "aokvqa-k8", "aokvqa-k16"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--pointwise-dir",
                    default=str(_ROOT / "research/visual_bias/pilot_pointwise"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data-root", default="/tmp/anyjev_data")
    ap.add_argument("--image-dir", default=str(_ROOT / "research/visual_bias/stage2_images"))
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/pilot_pointwise_grey"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    import transformers
    from visual_datasets import load_items

    import anyjev
    from anyjev.backends.hf_vlm import HFVLMBackend

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_items(args.dataset, limit=args.limit, seed=args.seed,
                       image_dir=str(_ROOT / "research/visual_bias/stage2_images"),
                       data_root=args.data_root)
    truth = [it["answer"] for it in items]
    print(f"dataset={args.dataset} items={len(items)} pointwise-grey models={models}", flush=True)

    for model in models:
        base = Path(args.pointwise_dir) / f"{args.dataset}_{model_slug(model)}.json"
        prev = json.load(open(base))
        saved = {x["id"]: x for x in prev["per_item"]}
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=args.max_pixels)
        yes_ids, no_ids = label_id_sets(backend.tokenizer)

        t0 = time.time()
        greys, masses, per_item = [], [], []
        for it in items:
            g = dict(it)
            g["images"] = tuple(grey_paths(it, args.image_dir))
            fg, pi_g, mass = score_pointwise(backend, g, yes_ids, no_ids)
            greys.append(pi_g)
            masses.append(mass)
            per_item.append((it, fg, pi_g))

        variants = {}
        for alpha in [0.0] + alphas:
            decs = []
            for it, fg, pi_g in per_item:
                x = saved[it["id"]]
                f_real = np.asarray(x["f"], dtype=float)
                pi = pointwise_probs(f_real - alpha * fg)
                q = Question.choice(it["question"], it["options"], name="answer")
                decs.append(Decision(q, pi, "L0",
                                     {"readout": "pointwise_grey", "alpha": alpha,
                                      "answer_mass": 1.0}))
            variants[f"pw_grey_a{alpha:g}"] = {
                **summarise(decs, truth), "seconds": round(time.time() - t0, 3)}

        # content-free baseline: how well does the grey image alone rank options?
        grey_decs = []
        for it, _, pi_g in per_item:
            q = Question.choice(it["question"], it["options"], name="answer")
            grey_decs.append(Decision(q, pi_g, "L0", {"readout": "grey_only"}))
        variants["grey_only"] = {**summarise(grey_decs, truth),
                                 "seconds": round(time.time() - t0, 3)}

        result = {
            "dataset": args.dataset, "model": model, "readout": "pointwise_grey",
            "n": len(items), "limit": args.limit, "seed": args.seed,
            "env": {
                "date": datetime.now().isoformat(timespec="seconds"),
                "python": platform.python_version(), "anyjev": anyjev.__version__,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "dtype": args.dtype, "batch_size": batch_size, "max_pixels": args.max_pixels,
                "alphas": alphas, "system": POINTWISE_SYSTEM,
                "yes_ids": yes_ids, "no_ids": no_ids,
            },
            "metrics": variants,
            "mean_grey_yes_no_mass": float(np.mean(masses)),
            "per_item": [
                {"id": it["id"], "k": len(it["options"]), "answer": it["answer"],
                 "options": list(it["options"]),
                 "f_grey": [float(x) for x in fg],
                 "pi_grey": [float(x) for x in pi_g],
                 "pi_real": [float(x) for x in saved[it["id"]]["pointwise"]],
                 "pw_grey_a0.75": [float(x) for x in pointwise_probs(
                     np.asarray(saved[it["id"]]["f"], float) - 0.75 * fg)]}
                for it, fg, pi_g in per_item
            ],
        }
        out = Path(args.out) if args.out and len(models) == 1 else \
            out_dir / f"{args.dataset}_{model_slug(model)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        for name, met in variants.items():
            print(f"{model} {name} {met}", flush=True)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
