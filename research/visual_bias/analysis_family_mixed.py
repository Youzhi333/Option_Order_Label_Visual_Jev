"""Family-level mixed model over full-scale cells.

Qwen: all Stage 2 cells. Non-Qwen: full A-OKVQA/ScienceQA/EuroSAT/Pets cells
where available. Random intercept for family; dataset variance component.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
VB = ROOT / "research" / "visual_bias"
FILES = [
    ("LLaVA-OneVision", "nonqwen/stage2_full_aokvqa/aokvqa_summary.json"),
    ("LLaVA-OneVision", "nonqwen_full/stage2_scienceqa/scienceqa_summary.json"),
    ("LLaVA-OneVision", "nonqwen_full/stage2/eurosat_summary.json"),
    ("LLaVA-OneVision", "nonqwen_full/stage2/pets_summary.json"),
    ("LLaVA-NeXT", "nonqwen2_full/stage2_vqa/stage2/aokvqa_summary.json"),
    ("LLaVA-NeXT", "nonqwen2_full/stage2_vqa/stage2/scienceqa_summary.json"),
    ("LLaVA-NeXT", "nonqwen2_full/stage2/eurosat_summary.json"),
    ("LLaVA-NeXT", "nonqwen2_full/stage2/pets_summary.json"),
    ("Idefics3", "nonqwen3_full/stage2/stage2/aokvqa_summary.json"),
    ("Idefics3", "nonqwen3_full/stage2/stage2/scienceqa_summary.json"),
    ("Idefics3", "nonqwen3_full/stage2/stage2/eurosat_1000_summary.json"),
    ("Idefics3", "nonqwen3_full/stage2/pets_summary.json"),
]


def main():
    rows = []
    j = json.load(open(VB / "stage2/overall_grid_summary.json"))["datasets"]
    for ds, v in j.items():
        for model, x in v["models"].items():
            mt = x["metrics"]
            ci = x["bootstrap"]["acc_delta"]["ci95"]
            rows.append(dict(family="Qwen", dataset=ds, model=model,
                             delta=100 * (mt["L0"]["acc"] - mt["raw"]["acc"]),
                             lo=100 * ci[0], hi=100 * ci[1]))
    for fam, rel in FILES:
        p = VB / rel
        if not p.exists():
            continue
        x = json.load(open(p))
        model = next(iter(x["models"]))
        mt = x["models"][model]["metrics"]
        ci = x["models"][model]["bootstrap"]["acc_delta"]["ci95"]
        rows.append(dict(family=fam, dataset=x["dataset"], model=model,
                         delta=100 * (mt["L0"]["acc"] - mt["raw"]["acc"]),
                         lo=100 * ci[0], hi=100 * ci[1]))
    df = pd.DataFrame(rows).drop_duplicates(["family", "dataset", "model"])
    stats = {}
    rng = np.random.default_rng(0)
    for fam, g in df.groupby("family"):
        vals = g["delta"].to_numpy()
        boots = [float(rng.choice(vals, size=len(vals), replace=True).mean())
                 for _ in range(10000)]
        stats[fam] = {"cells": int(len(g)), "mean_delta": float(vals.mean()),
                      "mean_ci95_cells": [float(np.percentile(boots, 2.5)),
                                          float(np.percentile(boots, 97.5))],
                      "sig_gains": int(((g["lo"] > 0)).sum()),
                      "sig_losses": int(((g["hi"] < 0)).sum())}
    out = {"cells": len(df), "families": df["family"].value_counts().to_dict(),
           "means": df.groupby("family")["delta"].mean().to_dict(),
           "family_stats": stats, "overall_mean": float(df["delta"].mean())}
    fit = smf.mixedlm("delta ~ 1", df, groups=df["family"],
                      vc_formula={"dataset": "0+C(dataset)"}).fit(reml=True)
    out["mixed"] = {"mean": float(fit.params["Intercept"]),
                    "ci95": [float(x) for x in fit.conf_int().loc["Intercept"]],
                    "p": float(fit.pvalues["Intercept"])}
    (VB / "analysis/family_mixed.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
