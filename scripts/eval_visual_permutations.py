"""Random-permutation probe for visual choice readouts.

The L0 grid only rotates the option list (and the reversal pass reverses it).
Zong et al. (ICML 2024) show that arbitrary permutations are a stronger probe;
Paruchuri et al. (2026) report cross-ordering flip rates over multiple orderings.
This script samples M random permutations per item and compares:
  * the caller-order raw read,
  * the K cyclic shifts (L0),
  * the log-mean and arithmetic mean over the M random permutations,
  * the best and worst permutation (an oracle bound).

    python scripts/eval_visual_permutations.py --dataset aokvqa \
        --models Qwen/Qwen3-VL-4B-Instruct --limit 300
"""
import argparse
import itertools
import json
import math
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from eval_visual_bias import default_batch, model_slug, summarise, tv_distance

from anyjev import Decider, Decision, Question, VisualState

_ROOT = Path(__file__).resolve().parents[1]


def sample_perms(k, m, rng):
    """M distinct non-identity permutations of range(k)."""
    if k <= 1:
        return []
    total = math.factorial(k) - 1
    if total <= 200000:
        allp = [p for p in itertools.permutations(range(k)) if p != tuple(range(k))]
        rng.shuffle(allp)
        return [list(p) for p in allp[: min(m, len(allp))]]
    seen, out = {tuple(range(k))}, []
    while len(out) < min(m, total):
        p = list(range(k))
        rng.shuffle(p)
        if tuple(p) not in seen:
            seen.add(tuple(p))
            out.append(p)
    return out


def combine_logmean(probs):
    z = np.log(np.clip(np.asarray(probs, dtype=float), 1e-12, None)).mean(axis=0)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def combine_mean(probs):
    p = np.asarray(probs, dtype=float).mean(axis=0)
    return p / p.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["aokvqa", "scienceqa", "mmmu", "cvbench", "eurosat", "pets",
                             "aokvqa-k8", "aokvqa-k16"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data-root", default="/tmp/anyjev_data")
    ap.add_argument("--image-dir", default=str(_ROOT / "research/visual_bias/stage2_images"))
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/pilot_permutations"))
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
    print(f"dataset={args.dataset} items={len(items)} permutations={args.n_perm} "
          f"models={models}", flush=True)

    for model in models:
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=args.max_pixels)
        t0 = time.time()
        raw_q, l0_q = [], []
        rand_log, rand_mean = [], []
        per_item, flips, tvs, perm_accs = [], [], [], []
        oracle = all_agree = 0

        for idx, it in enumerate(items):
            options = list(it["options"])
            q = Question.choice(it["question"], options, name="answer")
            state = VisualState(text=it.get("state", ""), images=tuple(it["images"]))
            raw = Decider(backend, prior="none").decide(state, [q], level="raw")["answer"]
            l0 = Decider(backend, prior="none").decide(state, [q], level="L0")["answer"]
            raw_q.append(raw)
            l0_q.append(l0)
            raw_pick = raw.argmax
            rng = random.Random(args.seed + idx)
            perms = sample_perms(len(options), args.n_perm, rng)
            p_opts, picks = [], []
            for perm in perms:
                choices = [options[i] for i in perm]
                d = Decider(backend, prior="none").decide(
                    state, [Question.choice(it["question"], choices, name="answer")],
                    level="raw")["answer"]
                p_opt = np.empty(len(options))
                p_opt[list(perm)] = d.probs
                p_opts.append(p_opt)
                picks.append(choices[int(np.argmax(d.probs))])
            if p_opts:
                pl = combine_logmean(p_opts)
                pm = combine_mean(p_opts)
            else:
                pl = pm = np.asarray(raw.probs)
            rand_log.append(Decision(q, pl, "L0", {}))
            rand_mean.append(Decision(q, pm, "L0", {}))
            item_flips = [pick != raw_pick for pick in picks]
            item_tvs = [tv_distance(raw.probs, p) for p in p_opts]
            flips.append(float(np.mean(item_flips)) if item_flips else 0.0)
            tvs.append(float(np.mean(item_tvs)) if item_tvs else 0.0)
            perm_accs.append([pick == it["answer"] for pick in picks])
            oracle += int(any(pick == it["answer"] for pick in picks) or raw_pick == it["answer"])
            all_agree += int(all(pick == raw_pick for pick in picks))
            per_item.append({
                "id": it["id"], "k": len(options), "answer": it["answer"],
                "raw": raw_pick, "L0": l0.argmax,
                "perms": perms,
                "perm_picks": picks,
                "perm_flip": [bool(x) for x in item_flips],
                "perm_tv": [float(x) for x in item_tvs],
                "rand_logmean": pl.tolist(), "rand_mean": pm.tolist(),
                "raw_probs": [float(x) for x in raw.probs],
            })

        variants = {
            "raw": raw_q,
            "L0": l0_q,
            "rand_logmean": rand_log,
            "rand_mean": rand_mean,
        }
        metrics = {name: summarise(decs, truth) for name, decs in variants.items()}
        n = len(items)
        metrics["perm_mean_acc"] = float(np.mean([np.mean(a) for a in perm_accs]))
        metrics["perm_min_acc"] = float(np.mean([min(a) for a in perm_accs]))
        metrics["perm_max_acc"] = float(np.mean([max(a) for a in perm_accs]))
        metrics["perm_oracle_acc"] = oracle / n
        metrics["perm_all_agree"] = all_agree / n
        metrics["mean_flip_vs_raw"] = float(np.mean(flips))
        metrics["mean_tv_vs_raw"] = float(np.mean(tvs))
        result = {
            "dataset": args.dataset, "model": model, "n": n,
            "limit": args.limit, "seed": args.seed, "n_perm": args.n_perm,
            "env": {
                "date": datetime.now().isoformat(timespec="seconds"),
                "python": platform.python_version(), "anyjev": anyjev.__version__,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "dtype": args.dtype, "batch_size": batch_size, "max_pixels": args.max_pixels,
            },
            "metrics": {k: ({**v, "seconds": round(time.time() - t0, 3)}
                            if isinstance(v, dict) else v)
                        for k, v in metrics.items()},
            "per_item": per_item,
        }
        out = Path(args.out) if args.out and len(models) == 1 else \
            out_dir / f"{args.dataset}_{model_slug(model)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        for k, v in result["metrics"].items():
            print(f"{model} {k} {v}", flush=True)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
