"""Cell-level mixed-effects analysis of the Stage 2 readout effects.

Each of the 28 dataset x model cells contributes one delta. The model has a
random intercept for dataset and fixed effects for model; this treats the seven
datasets as exchangeable clusters rather than 28 independent cells. It is a
small-groups model (seven datasets, four models), so the interval is reported
as a descriptive hierarchical summary, not a substitute for the per-cell
intervals.

    pip install statsmodels
    python research/visual_bias/analysis_mixed.py
"""
import json
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
VB = ROOT / "research" / "visual_bias"
OUT = VB / "analysis" / "mixed_effects.json"


def rows():
    j = json.load(open(VB / "stage2" / "overall_grid_summary.json"))["datasets"]
    out = []
    for ds, v in j.items():
        for model, cell in v["models"].items():
            mt = cell["metrics"]
            out.append({
                "dataset": ds,
                "model": model.split("/")[-1],
                "delta_acc_pp": 100 * (mt["L0"]["acc"] - mt["raw"]["acc"]),
                "delta_flip_pp": 100 * (
                    mt["raw_reversed"]["flip_vs_original"]
                    - mt["L0_reversed"]["flip_vs_original"]),
                "delta_tv_pp": 100 * (mt["raw"]["tv_mean"] - mt["L0"]["tv_mean"]),
            })
    return out


def main():
    df = pd.DataFrame(rows())
    out = {"n_cells": len(df), "groups": int(df["dataset"].nunique()),
           "model": "random intercept for dataset; fixed effects for model",
           "terms": {}}
    for col in ("delta_acc_pp", "delta_flip_pp", "delta_tv_pp"):
        fit = smf.mixedlm(f"{col} ~ C(model)", df, groups=df["dataset"]).fit(reml=True)
        ci = fit.conf_int().loc["Intercept"].tolist()
        out["terms"][col] = {
            "mean": float(fit.params["Intercept"]),
            "ci95": [float(ci[0]), float(ci[1])],
            "p": float(fit.pvalues["Intercept"]),
            "dataset_var": float(fit.cov_re.iloc[0, 0]),
            "model_effects": {k: float(v) for k, v in fit.params.items()
                              if k.startswith("C(model)")},
        }
    OUT.write_text(json.dumps(out, indent=1))
    for k, v in out["terms"].items():
        print(f"{k:14s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] "
              f"p={v['p']:.3f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
