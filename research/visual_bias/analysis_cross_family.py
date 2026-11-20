"""Cross-family check: the Qwen grid versus non-Qwen VLMs.

Reads the reduced grids under ``nonqwen/`` (LLaVA-OneVision-7B) and
``nonqwen2/`` (LLaVA-NeXT-Mistral-7B), plus the matching pointwise runs, and
writes ``analysis/cross_family.json``. Missing cells are skipped, so the script
is safe to run while a queue is still filling.

    python research/visual_bias/analysis_cross_family.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VB = ROOT / "research" / "visual_bias"
DIRS = {
    "llava-onevision-7b": VB / "nonqwen",
    "llava-next-mistral-7b": VB / "nonqwen2",
    "idefics3-8b": VB / "nonqwen3",
}
DATASETS = ["aokvqa", "scienceqa", "eurosat", "pets"]


def boot_ci(delta, n_boot=4000, seed=0):
    delta = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(seed)
    means = [delta[rng.integers(0, len(delta), len(delta))].mean()
             for _ in range(n_boot)]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def cell_rows(root, ds):
    """id -> per-item row, and model -> id list, for one dataset."""
    rows, ids = {}, {}
    for p in sorted((root / "stage2").glob(f"{ds}_*.json")):
        if p.name.endswith("_summary.json"):
            continue
        j = json.load(open(p))
        model = j["model"]
        ids[model] = [r["id"] for r in j["per_item"]]
        for r in j["per_item"]:
            rows[(model, r["id"])] = r
    return rows, ids


def stage2_cell(root, ds):
    p = root / "stage2" / f"{ds}_summary.json"
    if not p.exists():
        return None
    j = json.load(open(p))
    rows, ids = cell_rows(root, ds)
    out = {}
    for model, v in j.get("models", {}).items():
        mt = v["metrics"]
        delta = [rows[(model, i)]["L0"] == rows[(model, i)]["answer"]
                 for i in ids.get(model, [])]
        raw = [rows[(model, i)]["raw"] == rows[(model, i)]["answer"]
               for i in ids.get(model, [])]
        delta = np.asarray(delta, int) - np.asarray(raw, int)
        out[model] = {
            "n": j.get("n"),
            "raw": mt["raw"]["acc"],
            "L0": mt["L0"]["acc"],
            "delta": float(delta.mean()) if len(delta) else None,
            "delta_ci95": boot_ci(delta) if len(delta) else None,
            "flip_raw": mt["raw_reversed"]["flip_vs_original"],
            "flip_L0": mt["L0_reversed"]["flip_vs_original"],
        }
    return out


def pointwise_cell(root, ds):
    rows, _ = cell_rows(root, ds)
    out = {}
    d = root / "pointwise"
    for p in sorted(d.glob(f"{ds}_*.json")):
        j = json.load(open(p))
        mt = j.get("metrics", {})
        if "pointwise" not in mt:
            continue
        model = j["model"]
        rec = {
            "pointwise": mt["pointwise"]["acc"],
            "pointwise_batch": mt.get("pointwise_batch", {}).get("acc"),
            "pointwise_pooled": mt.get("pointwise_pooled", {}).get("acc"),
        }
        for key in ("pointwise", "pointwise_batch"):
            delta = []
            for r in j.get("per_item", []):
                base = rows.get((model, r["id"]))
                if base is None or key not in r:
                    continue
                pred = r["options"][int(np.argmax(r[key]))]
                delta.append(int(pred == r["answer"])
                             - int(base["L0"] == base["answer"]))
            if delta:
                rec[f"{key}_vs_L0"] = float(np.mean(delta))
                rec[f"{key}_vs_L0_ci95"] = boot_ci(delta)
        out[model] = rec
    return out


def main():
    out = {}
    for family, root in DIRS.items():
        out[family] = {}
        if not root.exists():
            continue
        for ds in DATASETS:
            s = stage2_cell(root, ds)
            if s:
                out[family][ds] = {"stage2": s, "pointwise": pointwise_cell(root, ds)}
    path = VB / "analysis" / "cross_family.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    for family, dsets in out.items():
        for ds, v in dsets.items():
            for model, s in v["stage2"].items():
                if s["delta"] is None:
                    continue
                lo, hi = s["delta_ci95"]
                print(f"{family:22s} {ds:9s} raw={s['raw']:.4f} "
                      f"L0={s['L0']:.4f} d={s['delta']:+.4f} "
                      f"[{lo:+.4f},{hi:+.4f}] "
                      f"flip={s['flip_raw']:.4f}->{s['flip_L0']:.4f}")


if __name__ == "__main__":
    main()
