"""Option-text paraphrase robustness for visual choice readouts.

Holds the image, question, option order and labels fixed and changes only the
option wording: lowercasing, reversing the words of multiword options, or (on
EuroSAT) replacing class names with common synonyms. This complements the
delimiter-only format probe.

    python scripts/eval_visual_paraphrase.py --dataset aokvqa \
        --models Qwen/Qwen3-VL-4B-Instruct --limit 200
"""
import argparse
import gc
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from eval_visual_bias import default_batch, model_slug, summarise, tv_distance

from anyjev import Decision, Question, VisualState
from anyjev.calibrate.permute import cyclic_shifts, marginalize
from anyjev.readout import DEFAULT_SYSTEM, answer_labels, map_label_tokens
from anyjev.state import render_state

_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("original", "case", "reverse_words", "synonym")
SYNONYMS = {
    "annual crop land": "cropland",
    "forest": "woods",
    "brushland or shrubland": "shrubland",
    "highway or road": "road",
    "industrial buildings or commercial buildings": "industrial or commercial buildings",
    "pasture land": "pasture",
    "permanent crop land": "permanent crops",
    "residential buildings or homes or apartments": "residential areas",
    "river": "river",
    "lake or sea": "lake or sea",
}


def transform(text, variant):
    if variant == "original":
        return text
    if variant == "case":
        return text.lower()
    if variant == "reverse_words":
        return " ".join(reversed(text.split()))
    if variant == "synonym":
        return SYNONYMS.get(text, text)
    raise ValueError(variant)


def build_user(it, choices, labels):
    state = render_state(VisualState(text=it.get("state", ""), images=tuple(it["images"])))
    prefix = f"State:\n{state or '(empty)'}\n\nQuestion: {it['question']}\nOptions:\n"
    lines = [f"{labels[j]}. {choices[j]}" for j in range(len(choices))]
    return prefix + "\n".join(lines) + "\nAnswer with the letter only."


def score_perm(backend, it, choices):
    labels = answer_labels(Question.choice(it["question"], choices, name="answer"))
    spec = SimpleNamespace(system=DEFAULT_SYSTEM, user=build_user(it, choices, labels))
    pre, suf = backend.render_chat_parts(spec)
    ids = map_label_tokens(backend.tokenizer, labels)
    lp = backend.next_token_logprobs([pre + suf], [ids])[0]
    z = np.asarray(lp, dtype=float)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def run_variant(backend, items, level):
    out = []
    for it in items:
        options = list(it["options"])
        perms = cyclic_shifts(len(options)) if level == "L0" else [list(range(len(options)))]
        rows = [score_perm(backend, it, [options[i] for i in perm]) for perm in perms]
        probs = rows[0] if level == "raw" else marginalize(np.stack(rows), perms, "logmean")
        out.append(Decision(Question.choice(it["question"], options, name="answer"),
                            probs, level, {}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aokvqa", choices=["aokvqa", "eurosat"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="original,case,reverse_words,synonym")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data-root", default="/tmp/anyjev_data")
    ap.add_argument("--image-dir", default=str(_ROOT / "research/visual_bias/stage2_images"))
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/pilot_paraphrase"))
    args = ap.parse_args()

    import torch
    import transformers
    from visual_datasets import load_items

    import anyjev
    from anyjev.backends.hf_vlm import HFVLMBackend

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    base = load_items(args.dataset, limit=args.limit, seed=args.seed,
                      image_dir=str(_ROOT / "research/visual_bias/stage2_images"),
                      data_root=args.data_root)
    items_by_variant = {}
    for variant in variants:
        items = []
        for it in base:
            options = [transform(o, variant) for o in it["options"]]
            answer = transform(it["answer"], variant)
            if answer not in options or len(set(options)) != len(options):
                continue
            items.append(dict(it, options=options, answer=answer))
        items_by_variant[variant] = items
        print(f"{variant}: {len(items)} items", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in models:
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=args.max_pixels)
        result = {"dataset": args.dataset, "model": model, "limit": args.limit,
                  "seed": args.seed, "variants": variants,
                  "env": {
                      "date": datetime.now().isoformat(timespec="seconds"),
                      "python": platform.python_version(), "anyjev": anyjev.__version__,
                      "torch": torch.__version__, "transformers": transformers.__version__,
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      "dtype": args.dtype, "batch_size": batch_size,
                      "max_pixels": args.max_pixels,
                  }, "metrics": {}}
        for variant in variants:
            items = items_by_variant[variant]
            truth = [it["answer"] for it in items]
            t0 = time.time()
            raw = run_variant(backend, items, "raw")
            l0 = run_variant(backend, items, "L0")
            tv = [tv_distance(a.probs, b.probs) for a, b in zip(raw, l0)]
            result["metrics"][variant] = {
                "n": len(items),
                "raw": summarise(raw, truth),
                "L0": summarise(l0, truth),
                "correction_tv_mean": float(np.mean(tv)),
                "seconds": round(time.time() - t0, 3),
            }
            print(model, variant, result["metrics"][variant], flush=True)
        out = out_dir / f"{args.dataset}_{model_slug(model)}.json"
        out.write_text(json.dumps(result, indent=1))
        print("wrote", out, flush=True)
        del backend
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
