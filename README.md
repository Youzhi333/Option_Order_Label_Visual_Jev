# VisualJevOptionBias

Code and result data for the paper:

> **Option Order and Labels in Jev-Style Visual Decisions:  
> What Training-Free Debiasing Transfers from Text to Vision**  
> CVPR 2027 submission

This repository accompanies the paper's experiments on **Jev-style visual
decisions**: a typed, label-restricted readout in which one prefill produces a
probability for every supplied option, with no token generation, parsing, or
training. It contains the training-free readout used in the paper, the dataset
adapters and experiment drivers, CPU tests, and the result JSONs behind the
reported tables.

The self-distilled path is outside the paper's scope and is not included.

---

## Highlights

- **Position bias transfers to vision.** Reversing the option list changes
  3.5--36% of answers on the non-MMMU datasets and 30--45% on MMMU.
- **L0 removes much of the reversal instability.** Cyclic log-space averaging
  cuts the reversal flip by 1.1--6.6x across the Qwen Stage 2 grid.
- **Accuracy gains are family-dependent.** L0's accuracy improvement is not
  uniform across model families or datasets; stability transfers more reliably
  than accuracy.
- **Pointwise scoring usually loses** on the Qwen grid, but the ranking on
  full-cell non-Qwen evaluations is family- and dataset-dependent (Pets is one
  exception).
- **A label prior helps only when it is estimable.** Per-item VQA supplies too
  few repeated question/option keys; on open-set VQA the pooled "prior" tracks
  correctness rather than bias.
- **A content-free grey prior works only when it is aligned** with the real
  marginal; otherwise it can overcorrect.

---

## Repository layout

```text
.
├── anyjev/                     training-free readout and HF VLM backend
│   ├── decider.py              raw / L0 decision pipeline
│   ├── readout.py              prompt construction and label-token mapping
│   ├── state.py                visual-state rendering
│   ├── calibrate/              cyclic permutation, priors, stopping
│   └── backends/               fake, HF text, and HF vision-language backends
├── scripts/                    dataset loaders and experiment drivers
│   ├── visual_datasets.py
│   ├── eval_visual_grid.py
│   ├── eval_visual_pointwise.py
│   ├── eval_visual_priors.py
│   ├── eval_visual_pointwise_grey.py
│   ├── eval_visual_permutations.py
│   ├── eval_visual_formats.py
│   ├── eval_visual_paraphrase.py
│   ├── eval_visual_slotrandom.py
│   └── eval_text_control.py
├── tests/                      CPU tests for the readout and metrics
├── research/visual_bias/       result JSONs and aggregation scripts
│   ├── analysis/               bootstraps, family/mixed models, runtime
│   ├── stage2/                 Qwen-grid per-cell summaries
│   ├── stage2_canonical/       canonical-order summaries
│   ├── stage2_sorted/          rotation-probe run
│   ├── nonqwen*/               reduced and full non-Qwen cells
│   ├── pilot_*                 priors, grey, permutations, formats, ...
│   └── all_methods_summary.json
├── pyproject.toml
├── requirements.txt
├── THIRD_PARTY.md
└── LICENSE
```

The working tree is about **142 MB** uncompressed; Git metadata is additional.
It contains no model weights and no dataset images: the loaders download public
checkpoints and evaluation splits at run time.

---

## Installation

The reported runs used Python 3.12.4, torch 2.14.1+cu126,
transformers 5.20.2, AnyJev 0.3.0, and one NVIDIA RTX 4090 D (24 GB).
All model runs used bfloat16, `model.eval()`, no gradients, and a
`448 x 448` pixel budget.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[hf,vlm,data,dev,analysis]"
```

Or install the tested dependency ranges directly:

```bash
python -m pip install -r requirements.txt
```

A CPU-only install is enough for the unit tests:

```bash
python -m pip install -e ".[dev]"
pytest -q tests/test_visual*.py
```

Expected result: **51 passed, 1 skipped**.

---

## Quick start

Run commands from the repository root. Dataset images are cached under
`research/visual_bias/stage2_images/` and datasets under `/tmp/anyjev_data` by
default; both are configurable with `--image-dir` and `--data-root`.

### Raw / L0 / reversal grid

```bash
python scripts/eval_visual_grid.py \
  --dataset scienceqa \
  --models Qwen/Qwen3-VL-4B-Instruct \
  --limit 2017 \
  --batch-size 1 \
  --out-dir research/visual_bias/stage2
```

Use `--canonical-order` for the canonical (text-sorted) L0 grid.

### Pointwise yes/no readout

```bash
python scripts/eval_visual_pointwise.py \
  --dataset aokvqa \
  --models Qwen/Qwen3-VL-4B-Instruct \
  --limit 1145 \
  --batch-size 1 \
  --out-dir research/visual_bias/pilot_pointwise
```

### Per-question and pooled priors

```bash
python scripts/eval_visual_priors.py \
  --dataset pets \
  --models Qwen/Qwen3-VL-4B-Instruct \
  --limit 1000 \
  --batch-size 1 \
  --out-dir research/visual_bias/pilot_prior
```

### Grey content-free prior

The grey driver needs an existing pointwise directory for the same dataset and
model. This example uses the included LLaVA-NeXT EuroSAT pointwise file:

```bash
python scripts/eval_visual_pointwise_grey.py \
  --dataset eurosat \
  --models llava-hf/llava-v1.6-mistral-7b-hf \
  --limit 1000 \
  --batch-size 1 \
  --pointwise-dir research/visual_bias/nonqwen2_full/pointwise_full \
  --out-dir research/visual_bias/grey_demo
```

Additional flags: `--alphas 0.25,0.5,0.75,1.0`.

### Arbitrary permutations

```bash
python scripts/eval_visual_permutations.py \
  --dataset aokvqa \
  --models Qwen/Qwen3-VL-4B-Instruct \
  --limit 300 \
  --n-perm 5 \
  --batch-size 1 \
  --out-dir research/visual_bias/pilot_permutations
```

The remaining drivers are `eval_visual_formats.py`,
`eval_visual_paraphrase.py`, `eval_visual_slotrandom.py`, and
`eval_text_control.py`.

---

## Models

| Model | Parameters | Batch | Role |
|---|---:|---:|---|
| Qwen3-VL-2B-Instruct | 2B | 4 | main Qwen grid |
| Qwen3-VL-4B-Instruct | 4B | 1 | main Qwen grid |
| Qwen3-VL-8B-Instruct | 8B | 1 | main Qwen grid |
| Qwen2.5-VL-7B-Instruct | 7B | 1 | main Qwen grid |
| LLaVA-OneVision-7B | 7B | 1 | cross-family full cells |
| LLaVA-NeXT-Mistral-7B | 7B | 1 | cross-family full protocol |
| Idefics3-8B-Llama3 | 8B | 1 | cross-family full cells |

---

## Results and data

`research/visual_bias/` contains the JSONs behind the paper. Per-cell files hold
`metrics`, `per_item`, and an `env` block with the date, Python/torch/transformers
versions, GPU, dtype, batch size, and image budget. Summary files hold the same
metrics without the per-item arrays.

| Paper element | Data |
|---|---|
| Main per-cell grid | `stage2/overall_grid_summary.json`, `stage2_canonical/overall_grid_summary.json`, `all_methods_summary.json` |
| Method means | `all_methods_summary.json` |
| Full-cell non-Qwen pointwise | `nonqwen*_full/pointwise_full/*.json` plus matching full L0 summaries |
| EuroSAT per-class analysis | `analysis/eurosat_class_analysis.json` |
| Cross-family family model | `analysis/family_mixed.json`, `analysis/cross_family.json` |
| Prior bootstrap and base rate | `analysis/prior_bootstrap.json`, `analysis/aokvqa_prior_baserate.json` |
| Grey bootstrap and held-out alpha | `analysis/grey_bootstrap.json`, `analysis/grey_heldout.json` |
| Runtime | `analysis/runtime.json` |
| Reduced cross-family table | `nonqwen*/stage2/*_summary.json`, `nonqwen*/pointwise/*.json`, `analysis/cross_family.json` |
| LLaVA-NeXT protocol | `nonqwen2_full/{canonical_full,priors_full,grey_full,context_full}/` |
| Grey diagnostic | `pilot_pointwise_grey/` |
| Arbitrary permutations | `pilot_permutations/` |
| Prompt-format and batch controls | `pilot_formats/`, `pilot_pointwise_batch/` |
| Batch-prior activation counts | `pilot_prior/activation_counts.json` |

The Qwen per-item grids are represented by per-cell summaries to keep the
repository compact. Full-cell non-Qwen pointwise records and the ablation
per-item records are retained.

### Reproducing a summary

The included analysis scripts are:

- `research/visual_bias/analysis_cross_family.py`
- `research/visual_bias/analysis_family_mixed.py`
- `research/visual_bias/analysis_mixed.py`
- `research/visual_bias/analysis_grey_heldout.py`

Run them from the repository root, for example:

```bash
python research/visual_bias/analysis_cross_family.py
```

The model-based scripts need `pandas` and `statsmodels`; install them with
`python -m pip install -e ".[analysis]"`. Derived JSONs are already included, so
running the scripts is optional.

---

## Method notes

- **Raw**: one prefill; the option list is the caller's listing.
- **L0**: all K cyclic shifts, log-space averaging, then softmax.
- **Canonical L0**: sort options by `str(option)` with caller index as tie-break,
  then rotate the sorted listing.
- **Pointwise**: score each option alone with a yes/no prompt and softmax the
  yes/no log-odds over options.
- **Batch prior**: per-question running mean over at least 8 states, strength
  0.75, divided out before marginalization.
- **Pooled prior**: same strength, keyed by option count for L0 or option text
  for pointwise.
- **Grey prior**: content-free prior from uniform-grey images; the sweep uses
  `alpha in {0.25, 0.5, 0.75, 1.0}`, and the main table uses `alpha=1`.

The readout never samples tokens. Labels are restricted to single-token A--Z
forms; pointwise yes/no scoring sums all single-token case/space variants.

---

## Tests

```bash
pytest -q tests/test_visual*.py
ruff check --line-length 120 anyjev scripts tests
```

The tests use a fake backend and run on CPU. Real-engine smoke tests are omitted
because they require a GPU and a model download.

---

## Licenses and third-party resources

This code is released under the **Apache License 2.0**; see `LICENSE`.
Dataset and model terms are summarized in `THIRD_PARTY.md`. The repository does
not redistribute dataset images or model weights. Users are responsible for
following the original dataset and checkpoint licenses.

---

## Citation

Citation information will be updated after publication.

```bibtex
@misc{visualjevoptionbias2027,
  title  = {Option Order and Labels in Jev-Style Visual Decisions:
            What Training-Free Debiasing Transfers from Text to Vision},
  year   = {2027},
  note   = {CVPR 2027 submission}
}
```

---

## Acknowledgements

The implementation builds on the AnyJev typed-decision interface and the public
Qwen, LLaVA, and Idefics model families. Dataset and model credits are listed in
`THIRD_PARTY.md`.
