"""L0 prior variants for visual decisions, from three forward passes per item.

  raw        one read, caller order
  L0         K cyclic shifts of the caller's listing, log-mean
  L0_sorted  K cyclic shifts of the text-sorted listing, log-mean

Two batch label priors are then applied offline, before marginalization exactly
as `Decider` does it:
  * per-question ("batch"): the running mean of p(position) for the same Question
    key, so it only activates where question and options repeat (Pets, EuroSAT);
  * pooled: the mean of p(position) over every item with the same K.

    python scripts/eval_visual_priors.py --dataset pets \
        --models Qwen/Qwen3-VL-4B-Instruct --limit 300
"""
import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_visual_bias import default_batch, model_slug, summarise

from anyjev import Decider, Decision, Question, VisualState
from anyjev.calibrate.contextual import apply_contextual
from anyjev.calibrate.permute import marginalize

_ROOT = Path(__file__).resolve().parents[1]


def _corrected(decisions, prior_by_item, level):
    """Apply per-item priors [P,K] to diagnostics["p_pos_raw"], then marginalize."""
    out = []
    for d, prior in zip(decisions, prior_by_item):
        p_pos = d.diagnostics["p_pos_raw"]
        perms = d.diagnostics["perms"]
        if prior is None:
            probs = marginalize(p_pos, perms, "logmean")
        else:
            probs = marginalize(apply_contextual(p_pos, prior), perms, "logmean")
        out.append(Decision(d.question, np.asarray(probs), level,
                            {"prior_method": "none" if prior is None else "prior",
                             "permutations": len(perms)}))
    return out


def batch_prior(decisions, strength, min_n, level):
    """Running per-question mean of p_pos, including the current item."""
    acc, priors, active, counts = {}, [], [], []
    for d in decisions:
        key = d.question.key
        s, c = acc.get(key, (np.zeros_like(d.diagnostics["p_pos_raw"]), 0))
        s, c = s + d.diagnostics["p_pos_raw"], c + 1
        acc[key] = (s, c)
        counts.append(c)
        if c >= min_n:
            priors.append(np.power(s / c, strength))
            active.append(True)
        else:
            priors.append(None)
            active.append(False)
    return _corrected(decisions, priors, level), active, counts


def pooled_prior(decisions, strength, level):
    """Mean p_pos over every item with the same K."""
    by_k = {}
    for d in decisions:
        by_k.setdefault(d.question.k, []).append(d.diagnostics["p_pos_raw"])
    means = {k: np.mean(np.stack(rows), axis=0) for k, rows in by_k.items()}
    priors = [np.power(means[d.question.k], strength) for d in decisions]
    return _corrected(decisions, priors, level)


def run_level(decider, items, level):
    out = []
    for it in items:
        q = Question.choice(it["question"], it["options"], name="answer")
        out.append(decider.decide(VisualState(text=it.get("state", ""),
                                              images=tuple(it["images"])), [q],
                                  level=level)["answer"])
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
    ap.add_argument("--strength", type=float, default=0.75)
    ap.add_argument("--min-prior-n", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data-root", default="/tmp/anyjev_data")
    ap.add_argument("--image-dir", default=str(_ROOT / "research/visual_bias/stage2_images"))
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/pilot_prior"))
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
    print(f"dataset={args.dataset} items={len(items)} priors models={models}", flush=True)

    for model in models:
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=args.max_pixels)
        t0 = time.time()

        raw = run_level(Decider(backend, prior="none"), items, "raw")
        l0 = run_level(Decider(backend, prior="none"), items, "L0")
        l0s = run_level(Decider(backend, prior="none", canonical_order=True), items, "L0")

        raw_pooled = pooled_prior(raw, args.strength, "raw")
        l0_batch, l0_active, l0_counts = batch_prior(l0, args.strength, args.min_prior_n, "L0")
        l0_pooled = pooled_prior(l0, args.strength, "L0")
        l0s_batch, l0s_active, l0s_counts = batch_prior(l0s, args.strength, args.min_prior_n, "L0")
        l0s_pooled = pooled_prior(l0s, args.strength, "L0")

        variants = {
            "raw": raw, "raw_pooled": raw_pooled,
            "L0": l0, "L0_batch": l0_batch, "L0_pooled": l0_pooled,
            "L0_sorted": l0s, "L0_sorted_batch": l0s_batch,
            "L0_sorted_pooled": l0s_pooled,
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
                "strength": args.strength, "min_prior_n": args.min_prior_n,
            },
            "metrics": {name: {**summarise(d, truth),
                               "seconds": round(time.time() - t0, 3)}
                        for name, d in variants.items()},
            "batch_prior_active_items": {
                "L0": int(sum(l0_active)), "L0_sorted": int(sum(l0s_active))},
            "per_item": [
                {"id": it["id"], "k": len(it["options"]), "answer": it["answer"],
                 **{f"{name}_probs": [float(x) for x in variants[name][i].probs]
                    for name in variants},
                 "L0_batch_prior_n": int(l0_counts[i]),
                 "L0_sorted_batch_prior_n": int(l0s_counts[i])}
                for i, it in enumerate(items)
            ],
        }
        out = Path(args.out) if args.out and len(models) == 1 else \
            out_dir / f"{args.dataset}_{model_slug(model)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        for name, met in result["metrics"].items():
            print(f"{model} {name} {met}", flush=True)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
