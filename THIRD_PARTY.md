# Third-party data, models, and code

This repository contains no dataset images, no model weights, and no third-party
source code. The loaders download the following public resources at run time.
Licenses are those recorded from the official cards/repositories at the time of
the experiments; users should re-check them before redistribution.

| Resource | Access | License | Use here |
|---|---|---|---|
| A-OKVQA | Hugging Face `HuggingFaceM4/A-OKVQA`, validation split | Apache-2.0 repository; images are COCO images under COCO terms | open-set VQA reference and synthetic K=8/16 cells |
| ScienceQA | Hugging Face `derek-thomas/ScienceQA`, test split, image items | CC-BY-SA-4.0 (card) | per-item VQA cell |
| CV-Bench | Hugging Face `nyu-visionx/CV-Bench`, test split | Apache-2.0 | per-item VQA cell |
| EuroSAT | `tanganke/eurosat` mirror; official EuroSAT release | MIT | fixed 10-class cell |
| Oxford-IIIT Pets | torchvision `OxfordIIITPet`, test split | CC-BY-SA-4.0 | fixed 26-class cell |
| MMMU | Hugging Face `MMMU/MMMU`, validation multiple-choice | Apache-2.0 | multi-image VQA cell |
| Qwen3-VL-2B/4B/8B-Instruct | Hugging Face | Apache-2.0 | main model grid |
| Qwen2.5-VL-7B-Instruct | Hugging Face | Apache-2.0 | main model grid |
| LLaVA-OneVision-7B | Hugging Face `llava-hf/llava-onevision-qwen2-7b-ov-hf` | Apache-2.0 | cross-family full cells |
| LLaVA-NeXT-Mistral-7B | Hugging Face `llava-hf/llava-v1.6-mistral-7b-hf` | Apache-2.0 | cross-family full protocol |
| Idefics3-8B-Llama3 | Hugging Face `HuggingFaceM4/Idefics3-8B-Llama3` | Apache-2.0 | cross-family full cells |

The code in this folder is released under the Apache License 2.0 (see
`LICENSE`). It implements the training-free readout used in the paper; no
third-party implementation is vendored.

## Methods implemented

- Cyclic log-space averaging (L0) over option-list rotations.
- Text-canonical ordering and canonical correction TV.
- Per-question, pooled, and content-free (grey-image) label priors.
- Pointwise yes/no scoring over one option at a time.
- Reversal, arbitrary-permutation, delimiter, paraphrase, and slot-randomization
  probes.
