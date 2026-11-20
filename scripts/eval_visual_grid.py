"""Stage 2 visual decision grid: one dataset x one model per cell.

    python scripts/eval_visual_grid.py --dataset scienceqa --models Qwen/Qwen3-VL-4B-Instruct \
        --batch-size 1 --limit 0

The raw/L0/reversed/grey protocol and metrics are the same as
`scripts/eval_visual_bias.py`; this runner adds the Stage 2 dataset adapters and
writes a checkpoint before the grey pass.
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
from eval_visual_bias import (
    align_reversed,
    boot_summary,
    default_batch,
    divide_prior,
    model_slug,
    pair_stats,
    position_prior,
    prior_entropy,
    summarise,
    tv_distance,
)
from visual_datasets import canonical_options, load_items

from anyjev import Decider, Question, VisualState

_ROOT = Path(__file__).resolve().parents[1]

LICENSES = {
    "aokvqa": "A-OKVQA official repository Apache-2.0; COCO images keep COCO's image terms",
    "scienceqa": "ScienceQA HF card CC-BY-SA-4.0; official repository MIT",
    "mmmu": "MMMU Apache-2.0",
    "cvbench": "CV-Bench Apache-2.0",
    "eurosat": "EuroSAT MIT (official repository)",
    "pets": "Oxford-IIIT Pets CC-BY-SA-4.0",
    "aokvqa-k8": "A-OKVQA Apache-2.0; synthetic 8-option expansion",
    "aokvqa-k16": "A-OKVQA Apache-2.0; synthetic 16-option expansion",
}


def _driver_version():
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["aokvqa", "scienceqa", "mmmu", "cvbench", "eurosat", "pets",
                             "aokvqa-k8", "aokvqa-k16"])
    ap.add_argument("--models", required=True, help="comma-separated model ids")
    ap.add_argument("--limit", type=int, default=0, help="0 = whole evaluation set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--strength", type=float, default=0.75)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data-root", default="/tmp/anyjev_data")
    ap.add_argument("--image-dir", default=str(_ROOT / "research/visual_bias/stage2_images"))
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/stage2"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-grey", action="store_true")
    ap.add_argument("--sort-options", action="store_true",
                    help="sort every option set to canonical text order before the readout; "
                         "the reversal becomes a no-op")
    ap.add_argument("--canonical-order", action="store_true",
                    help="rotate a canonical (text-sorted) listing in L0 instead of the caller's; "
                         "the raw level keeps the caller's order, so its reversal still measures "
                         "listing sensitivity")
    args = ap.parse_args()

    import torch
    import transformers

    import anyjev
    from anyjev.backends.hf_vlm import HFVLMBackend

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_items(args.dataset, limit=args.limit, seed=args.seed,
                       image_dir=str(image_dir), data_root=args.data_root)
    ks = Counter(len(it["options"]) for it in items)
    modal_k = ks.most_common(1)[0][0]
    truth = [it["answer"] for it in items]
    print(f"dataset={args.dataset} items={len(items)} k_counts={dict(ks)} "
          f"sort_options={args.sort_options} canonical_order={args.canonical_order} "
          f"models={models}", flush=True)

    def grey_images(item):
        paths = []
        from PIL import Image
        for j, path in enumerate(item["images"]):
            grey = image_dir / f"{item['id']}_grey_{j}.png"
            if not grey.exists():
                with Image.open(path) as im:
                    Image.new("RGB", im.size, (128, 128, 128)).save(grey)
            paths.append(str(grey))
        return tuple(paths)

    def run(backend, level, reversed_options=False, grey=False):
        decider = Decider(backend, shared_prefix=False, prior="none",
                          canonical_order=args.canonical_order)
        out, t0 = [], time.time()
        for it in items:
            if args.sort_options:
                choices = canonical_options(it["options"])   # reversal is a no-op
            else:
                choices = it["options"][::-1] if reversed_options else it["options"]
            q = Question.choice(it["question"], choices, name="answer")
            images = grey_images(it) if grey else tuple(it["images"])
            out.append(decider.decide(VisualState(text=it.get("state", ""), images=images),
                                      [q], level=level)["answer"])
        return out, time.time() - t0

    combined = {"dataset": args.dataset, "n": len(items), "k_counts": dict(ks),
                "modal_k": modal_k, "limit": args.limit, "seed": args.seed,
                "sort_options": args.sort_options,
                "canonical_order": args.canonical_order, "models": {}}

    for model in models:
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=args.max_pixels)
        result = {
            "dataset": args.dataset, "model": model, "license": LICENSES[args.dataset],
            "n": len(items), "k_counts": dict(ks), "modal_k": modal_k,
            "limit": args.limit, "seed": args.seed,
            "env": {
                "date": datetime.now().isoformat(timespec="seconds"),
                "python": platform.python_version(), "anyjev": anyjev.__version__,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "dtype": args.dtype, "batch_size": batch_size, "max_pixels": args.max_pixels,
                "sort_options": args.sort_options, "canonical_order": args.canonical_order,
                "driver": _driver_version(),
            },
            "metrics": {}, "position_prior": {},
        }

        runs, reversed_runs = {}, {}
        for level in ("raw", "L0"):
            runs[level], secs = run(backend, level)
            result["metrics"][level] = {**summarise(runs[level], truth), "seconds": secs}
            result["position_prior"][level] = position_prior(runs[level], modal_k)
            if level == "L0":
                result["metrics"]["cyclic_flip_raw"] = float(
                    np.mean([d.diagnostics.get("order_flip_raw", 0.0) for d in runs[level]]))
                result["metrics"]["cyclic_flip_l0"] = float(
                    np.mean([d.diagnostics.get("order_flip_l0", 0.0) for d in runs[level]]))
            print(f"{model} {level:3s} {result['metrics'][level]}", flush=True)

        for level in ("raw", "L0"):
            reversed_runs[level], secs = run(backend, level, reversed_options=True)
            result["metrics"][f"{level}_reversed"] = {
                **summarise(reversed_runs[level], truth), "seconds": secs,
                "flip_vs_original": float(np.mean([a.argmax != b.argmax
                                                   for a, b in zip(runs[level], reversed_runs[level])])),
            }
            print(f"{model} {level} reversed {result['metrics'][f'{level}_reversed']}", flush=True)

        def pair_choices(it):
            return canonical_options(it["options"]) if args.sort_options else it["options"]

        raw_pair = [pair_stats(a, b, pair_choices(it), it["answer"], align=not args.sort_options)
                    for a, b, it in zip(runs["raw"], reversed_runs["raw"], items)]
        l0_pair = [pair_stats(a, b, pair_choices(it), it["answer"], align=not args.sort_options)
                   for a, b, it in zip(runs["L0"], reversed_runs["L0"], items)]
        for level, pairs in (("raw", raw_pair), ("L0", l0_pair)):
            result["metrics"][level].update({
                "tv_mean": float(np.mean([p["tv"] for p in pairs])),
                "kl_mean": float(np.mean([p["kl"] for p in pairs])),
                "margin_change_mean": float(np.mean([p["margin_change"] for p in pairs])),
                "abs_margin_change_mean": float(np.mean([p["abs_margin_change"] for p in pairs])),
                "p_correct_change_mean": float(np.mean([p["correct_change"] for p in pairs])),
            })

        # Sorting makes the reversal-flip metric zero by construction; this measures
        # what L0 actually changes when the listing is already canonical.
        correction_tv = [tv_distance(a.probs, b.probs) for a, b in zip(runs["raw"], runs["L0"])]
        result["metrics"]["L0_correction_tv_mean"] = float(np.mean(correction_tv))

        correct_raw = np.asarray([d.argmax == t for d, t in zip(runs["raw"], truth)], dtype=int)
        correct_l0 = np.asarray([d.argmax == t for d, t in zip(runs["L0"], truth)], dtype=int)
        flip_raw = np.asarray([a.argmax != b.argmax for a, b in zip(runs["raw"], reversed_runs["raw"])], dtype=int)
        flip_l0 = np.asarray([a.argmax != b.argmax for a, b in zip(runs["L0"], reversed_runs["L0"])], dtype=int)
        result["bootstrap"] = {
            "raw_acc": boot_summary(correct_raw), "L0_acc": boot_summary(correct_l0),
            "acc_delta": boot_summary(correct_l0 - correct_raw),
            "raw_flip": boot_summary(flip_raw), "L0_flip": boot_summary(flip_l0),
            "flip_delta": boot_summary(flip_l0 - flip_raw),
            "raw_tv": boot_summary([p["tv"] for p in raw_pair]),
            "L0_tv": boot_summary([p["tv"] for p in l0_pair]),
            "raw_margin_change": boot_summary([p["margin_change"] for p in raw_pair]),
            "L0_margin_change": boot_summary([p["margin_change"] for p in l0_pair]),
            "L0_correction_tv": boot_summary(correction_tv),
        }

        if args.out and len(models) == 1:
            out = Path(args.out)
        else:
            out = out_dir / f"{args.dataset}_{model_slug(model)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)

        def align_for_read(probs):
            return np.asarray(probs, dtype=float) if args.sort_options else align_reversed(probs)

        def build_per_item(with_grey: bool):
            return [
                {
                    "id": it["id"], "k": len(it["options"]), "answer": it["answer"],
                    "raw": runs["raw"][i].argmax, "L0": runs["L0"][i].argmax,
                    "raw_reversed": reversed_runs["raw"][i].argmax,
                    "L0_reversed": reversed_runs["L0"][i].argmax,
                    "raw_grey": None if not with_grey else grey[i].argmax,
                    "raw_probs": [float(x) for x in runs["raw"][i].probs],
                    "L0_probs": [float(x) for x in runs["L0"][i].probs],
                    "raw_reversed_aligned": [float(x) for x in align_for_read(reversed_runs["raw"][i].probs)],
                    "L0_reversed_aligned": [float(x) for x in align_for_read(reversed_runs["L0"][i].probs)],
                    "raw_grey_probs": None if not with_grey else [float(x) for x in grey[i].probs],
                    "raw_confidence": runs["raw"][i].confidence, "L0_confidence": runs["L0"][i].confidence,
                    "raw_pair": raw_pair[i], "L0_pair": l0_pair[i],
                }
                for i, it in enumerate(items)
            ]

        grey = None
        result["per_item"] = build_per_item(False)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"wrote checkpoint {out}", flush=True)

        if not args.no_grey:
            grey, secs = run(backend, "raw", grey=True)
            result["metrics"]["raw_grey_image"] = {
                **summarise(grey, truth), "seconds": secs,
                "flip_vs_real": float(np.mean([a.argmax != b.argmax for a, b in zip(runs["raw"], grey)])),
            }
            result["position_prior"]["raw_grey_image"] = position_prior(grey, modal_k)
            result["position_prior"]["raw_grey_entropy"] = prior_entropy(position_prior(grey, modal_k))
            for level in ("raw", "L0"):
                corrected = divide_prior(runs[level], [d.probs for d in grey], args.strength)
                result["metrics"][f"{level}_grey_prior"] = summarise(corrected, truth)
            result["per_item"] = build_per_item(True)
            print(f"{model} raw grey {result['metrics']['raw_grey_image']}", flush=True)

        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"wrote {out}", flush=True)
        combined["models"][model] = {"metrics": result["metrics"], "bootstrap": result["bootstrap"],
                                     "position_prior": result["position_prior"], "env": result["env"],
                                     "out": str(out)}
        del backend
        gc.collect()
        torch.cuda.empty_cache()

    summary = out_dir / f"{args.dataset}_summary.json"
    summary.write_text(json.dumps(combined, indent=1), encoding="utf-8")
    print(f"wrote {summary}", flush=True)


if __name__ == "__main__":
    main()
