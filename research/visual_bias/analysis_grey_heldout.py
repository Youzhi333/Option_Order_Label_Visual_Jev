"""Held-out selection of the grey-prior strength.

The pilot grey numbers selected alpha on the evaluation set. This script splits
each cell's items 50/50 (seed 0), chooses alpha on the first half, and reports
the second half. It reads only the stored per-item pi_real and f_grey; no GPU.

    python research/visual_bias/analysis_grey_heldout.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VB = ROOT / "research" / "visual_bias"
MODELS = {"2B": "Qwen3-VL-2B-Instruct", "4B": "Qwen3-VL-4B-Instruct",
          "8B": "Qwen3-VL-8B-Instruct", "7B": "Qwen2_5-VL-7B-Instruct"}
DS = ["aokvqa", "scienceqa", "cvbench", "aokvqa-k8", "aokvqa-k16",
      "eurosat", "pets", "mmmu"]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def softmax(z):
    z = np.asarray(z, float)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def probs(f_real, f_grey, alpha):
    return softmax(f_real - alpha * np.asarray(f_grey, float))


def main():
    out = {}
    for ds in DS:
        out[ds] = {}
        for tag, stem in MODELS.items():
            j = json.load(open(VB / "pilot_pointwise_grey" / f"{ds}_{stem}.json"))
            rows = j["per_item"]
            n = len(rows)
            rng = np.random.default_rng(0)
            idx = rng.permutation(n)
            dev, test = idx[: n // 2], idx[n // 2:]
            acc = {a: [] for a in ALPHAS}
            for i in idx:
                x = rows[i]
                f_real = np.log(np.clip(np.asarray(x["pi_real"], float), 1e-300, None))
                for a in ALPHAS:
                    p = probs(f_real, x["f_grey"], a)
                    pred = x["options"][int(np.argmax(p))]
                    acc[a].append(int(pred == x["answer"]))
            acc = {a: np.asarray(v) for a, v in acc.items()}
            dev_acc = {a: float(acc[a][dev].mean()) for a in ALPHAS}
            test_acc = {a: float(acc[a][test].mean()) for a in ALPHAS}
            best = max(ALPHAS, key=lambda a: dev_acc[a])
            out[ds][tag] = {
                "n": n, "dev": len(dev), "test": len(test),
                "chosen_alpha": best, "dev_acc": dev_acc[best],
                "test_acc": test_acc[best],
                "test_acc_alpha0": test_acc[0.0],
                "test_acc_alpha1": test_acc[1.0],
                "test_acc_oracle": max(test_acc.values()),
            }
    (VB / "analysis" / "grey_heldout.json").write_text(json.dumps(out, indent=1))
    print("dataset   heldout  a=1    pointwise(a=0)  chosen alphas")
    for ds in DS:
        held = np.mean([out[ds][t]["test_acc"] for t in MODELS])
        a1 = np.mean([out[ds][t]["test_acc_alpha1"] for t in MODELS])
        a0 = np.mean([out[ds][t]["test_acc_alpha0"] for t in MODELS])
        print(f"{ds:9s} {held:.4f}  {a1:.4f}  {a0:.4f}  "
              f"{[out[ds][t]['chosen_alpha'] for t in MODELS]}")


if __name__ == "__main__":
    main()
