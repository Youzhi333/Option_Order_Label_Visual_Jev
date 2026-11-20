"""Prompt-format robustness for visual choice readouts.

Rosenthal et al. (2026) show that option-ID sets, delimiters and separators
change MC-VQA rankings. This script holds the state, question and options fixed
and varies only the listing format, then measures raw / L0 accuracy, reversal
flip and the L0 correction TV.

    python scripts/eval_visual_formats.py --dataset aokvqa \
        --models Qwen/Qwen3-VL-4B-Instruct --limit 300
"""
import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from eval_visual_bias import boot_summary, default_batch, model_slug, summarise, tv_distance

from anyjev import Decision, Question, VisualState
from anyjev.calibrate.permute import cyclic_shifts, marginalize
from anyjev.readout import DEFAULT_SYSTEM, answer_labels, map_label_tokens
from anyjev.state import render_state

_ROOT = Path(__file__).resolve().parents[1]
FORMATS = ("dot", "paren", "colon", "option")


def format_option(label, option, fmt):
    if fmt == "dot":
        return f"{label}. {option}"
    if fmt == "paren":
        return f"{label}) {option}"
    if fmt == "colon":
        return f"{label}: {option}"
    if fmt == "option":
        return f"Option {label}: {option}"
    raise ValueError(fmt)


def build_user(it, choices, labels, fmt):
    state = render_state(VisualState(text=it.get("state", ""), images=tuple(it["images"])))
    prefix = f"State:\n{state or '(empty)'}\n\nQuestion: {it['question']}\nOptions:\n"
    lines = [format_option(labels[j], choices[j], fmt) for j in range(len(choices))]
    return prefix + "\n".join(lines) + "\nAnswer with the letter only."


def score_perm(backend, it, choices, fmt):
    labels = answer_labels(Question.choice(it["question"], choices, name="answer"))
    spec = SimpleNamespace(system=DEFAULT_SYSTEM, user=build_user(it, choices, labels, fmt))
    pre, suf = backend.render_chat_parts(spec)
    ids = map_label_tokens(backend.tokenizer, labels)
    lp = backend.next_token_logprobs([pre + suf], [ids])[0]
    z = np.asarray(lp, dtype=float)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def run_format(backend, items, fmt, level):
    out = []
    for it in items:
        options = list(it["options"])
        if level == "raw":
            choices = options
            p_pos = score_perm(backend, it, choices, fmt)
            out.append(Decision(Question.choice(it["question"], options, name="answer"),
                                p_pos, "raw", {}))
            continue
        perms = cyclic_shifts(len(options))
        p_rows = []
        for perm in perms:
            p_rows.append(score_perm(backend, it, [options[i] for i in perm], fmt))
        probs = marginalize(np.stack(p_rows), perms, "logmean")
        out.append(Decision(Question.choice(it["question"], options, name="answer"),
                            probs, "L0", {}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aokvqa",
                    choices=["aokvqa", "scienceqa", "cvbench", "eurosat", "pets"])
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--formats", default=",".join(FORMATS))
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data-root", default="/tmp/anyjev_data")
    ap.add_argument("--image-dir", default=str(_ROOT / "research/visual_bias/stage2_images"))
    ap.add_argument("--out-dir", default=str(_ROOT / "research/visual_bias/pilot_formats"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    import transformers
    from visual_datasets import load_items

    import anyjev
    from anyjev.backends.hf_vlm import HFVLMBackend

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_items(args.dataset, limit=args.limit, seed=args.seed,
                       image_dir=str(_ROOT / "research/visual_bias/stage2_images"),
                       data_root=args.data_root)
    truth = [it["answer"] for it in items]
    print(f"dataset={args.dataset} items={len(items)} formats={formats} models={models}",
          flush=True)

    for model in models:
        batch_size = args.batch_size if args.batch_size is not None else default_batch(model)
        backend = HFVLMBackend(model, device=args.device, dtype=args.dtype,
                               batch_size=batch_size, max_pixels=args.max_pixels)
        result = {"dataset": args.dataset, "model": model, "n": len(items),
                  "limit": args.limit, "seed": args.seed, "formats": formats,
                  "env": {
                      "date": datetime.now().isoformat(timespec="seconds"),
                      "python": platform.python_version(), "anyjev": anyjev.__version__,
                      "torch": torch.__version__, "transformers": transformers.__version__,
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      "dtype": args.dtype, "batch_size": batch_size,
                      "max_pixels": args.max_pixels,
                  }, "metrics": {}, "per_item": []}

        for fmt in formats:
            t0 = time.time()
            raw = run_format(backend, items, fmt, "raw")
            l0 = run_format(backend, items, fmt, "L0")
            # reversed listing, for the reversal flip
            rev_items = [dict(it, options=list(it["options"])[::-1]) for it in items]
            raw_rev = run_format(backend, rev_items, fmt, "raw")
            l0_rev = run_format(backend, rev_items, fmt, "L0")
            flip_raw = float(np.mean([a.argmax != b.argmax for a, b in zip(raw, raw_rev)]))
            flip_l0 = float(np.mean([a.argmax != b.argmax for a, b in zip(l0, l0_rev)]))
            tv = [tv_distance(a.probs, b.probs) for a, b in zip(raw, l0)]
            result["metrics"][fmt] = {
                "raw": summarise(raw, truth), "L0": summarise(l0, truth),
                "flip_raw": flip_raw, "flip_L0": flip_l0,
                "correction_tv_mean": float(np.mean(tv)),
                "seconds": round(time.time() - t0, 3),
            }
            result["metrics"][fmt]["bootstrap"] = {
                "raw_acc": boot_summary(np.asarray([d.argmax == t for d, t in zip(raw, truth)], int)),
                "L0_acc": boot_summary(np.asarray([d.argmax == t for d, t in zip(l0, truth)], int)),
            }
            print(f"{model} {fmt} {result['metrics'][fmt]}", flush=True)

        out = Path(args.out) if args.out and len(models) == 1 else \
            out_dir / f"{args.dataset}_{model_slug(model)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
