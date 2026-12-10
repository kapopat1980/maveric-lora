# MAVERIC-LoRA: Gujarati vocabulary extension for small language models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25015840.svg)](https://doi.org/10.5281/zenodo.25015840)

Code, Kaggle notebook, per-run logs and analysis scripts for the article

> Dimple Thakar and Kalpesh Popat. *Accuracy–Efficiency Trade-offs of Akshara-Safe, Morphology-Aware
> Vocabulary Extension for Gujarati Small Language Models.* Manuscript submitted for publication, 2026.

MAVERIC-LoRA (Morphology-Aware Vocabulary Extension with cRoss-script Initialisation and Coupled LoRA)
adds Gujarati tokens to a small language model and adapts it with LoRA. It has six components:

| Component | What it does | Code |
|---|---|---|
| A | Tokenizer audit: fertility, characters per token, byte-fallback rate, akshara-split rate | `audit/fertility_audit.py` |
| B | Grapheme-safe candidates and akshara-constrained minimum-token segmentation (never lengthens a word, exactly invertible) | `src/maveric/candidates.py`, `src/maveric/tokenizer.py` |
| C | Morphology-aware utility with exact lazy-greedy selection | `src/maveric/utility.py` |
| D | Cross-Script Anchored Initialisation (CSAI) through the Gujarati→Devanagari code-point map; also random, mean and FOCUS-style initialisation | `src/maveric/gujarati.py`, `src/maveric/model.py` |
| E | LoRA with new rows held as separate parameters, anchor regulariser and frequency weights | `src/maveric/model.py`, `src/maveric/train.py` |
| F | Exact merge into a standard checkpoint | `src/maveric/model.py` |

## Main findings

- Byte-level BPE tokenizers (Qwen2.5, Llama 3.2, SmolLM2) need 8.4–14.9 tokens per Gujarati word and split every multi-code-point akshara.
- With K = 8,000 new tokens, Qwen2.5 needs 64% fewer tokens per word. Input length falls by 55–62% and prefill latency by up to 65%.
- On Qwen2.5-0.5B with 20M stage-1 tokens (3 seeds), the extension beats compute-matched LoRA with continued pre-training on sentiment (+6.3 points) but loses on NLI (−6.9). Headline and QA differences are not significant.
- On Qwen2.5-1.5B (one seed), LoRA with continued pre-training stays ahead on QA and NLI.
- CSAI, the anchor regulariser and the frequency weights gave no gain over mean initialisation of the same tokens.

## Repository layout

```
audit/            tokenizer audit (A), vocabulary census, Gujarati→Devanagari mapping table
src/maveric/      gujarati.py    akshara grammar, D(·) map with exceptions, suffix list
                  candidates.py  B: unigram training, grapheme-safe filtering
                  utility.py     C: utility and lazy-greedy selection
                  tokenizer.py   akshara-constrained segmentation wrapper
                  model.py       D–F: initialisations, extension modules, anchor penalty, merging
                  data.py        task loaders, Gujarati prompts, splits, stage-1 text packing
                  train.py       training driver for MAVERIC and all baselines (stage 1 and 2)
                  evaluate.py    accuracy, macro-F1, EM/F1, latency, throughput, memory
                  stats.py       bootstrap, Holm and other statistics
kaggle/           MAVERIC_LoRA_kaggle.ipynb (the notebook used for every reported run),
                  plan.py (experiment tiers), runner.py (2-GPU scheduler), prepare_corpus.py
scripts/          vocabulary building, data statistics, final_stats.py, final_figures.py,
                  graphical_abstract.py, encoder baselines, original-grid helpers
configs/          experiments.yaml (original full grid)
tests/            unit, smoke and equivalence tests
data/pilot/       pilot audit texts (UD GujTB, CC BY-SA 4.0; NLTK UDHR)
results/          audit outputs, figures, final statistics and all run directories
```

## Reproducing the paper

### 1. Experiments (free Kaggle GPUs)

1. Create a Kaggle notebook from `kaggle/MAVERIC_LoRA_kaggle.ipynb` (File → Import Notebook).
2. Set the accelerator to **GPU T4 × 2** and add a Hugging Face read token as the secret `HF_TOKEN`.
3. In the first cell, set `TIERS`. The paper used `"T1"` (5M-token stage 1), `"D"` (ablations), `"D2"` and `"M20"` (20M-token stage 1, compute- and text-matched baselines).
4. Run all cells. Each session stops before Kaggle's 12-hour limit and saves `maveric_results.zip`. To continue, attach the previous notebook's output as input; finished runs are restored and skipped.

The reported runs took about 135 T4 GPU-hours in total.

### 2. Statistics, figures and graphical abstract (CPU)

```bash
pip install -r requirements.txt
python -I scripts/final_stats.py results results/final/final_stats.json
python -I scripts/final_figures.py results results/final/final_stats.json results/figures results/full_audit_kaggle_20261130.json
python -I scripts/graphical_abstract.py results/final/final_stats.json graphical_abstract.png
```

`results/runs/` holds one directory per run, named `MAIN-…`, `SWEEP-…` (20M budget) or `ABL-…`. Each contains:
- `config.json`, the full command-line configuration;
- `train_log.jsonl`, the loss, tokens and FLOPs during training;
- `eval.json`, with per-item predictions and the protocol version;
- `efficiency.json`, with latency, throughput, memory, wall time and energy.

The shared stage-1 runs are in `results/runs/S1/`. Model weights are not included.

### 3. Tests

```bash
PYTHONPATH=src pytest -q tests/test_units.py tests/test_tail_equivalence.py
# the smoke tests also need a local Gemma SentencePiece file:
GEMMA_SPM=/path/to/gemma/tokenizer.model PYTHONPATH=src pytest -q tests/test_smoke.py tests/test_train_smoke.py
```

## Data

- **Raw Gujarati text:** Sangraha, verified Gujarati portion (ai4bharat/sangraha). It is downloaded by `kaggle/prepare_corpus.py`, deduplicated, filtered and decontaminated against all test sets with 13-gram matching.
- **Tasks:**
  - IndicGLUE iNLTK headlines (`inltkh.gu`);
  - IndicSentiment (gu);
  - IndicXNLI (gu, forward);
  - IndicQA (gu).

  All are loaded from the Hugging Face Hub under their own licences. No dataset text is redistributed here.
- **Models:** Qwen/Qwen2.5-0.5B and Qwen/Qwen2.5-1.5B (Apache-2.0). Llama 3.2, SmolLM2 and Gemma 2 were audited only.

## Citation

See `CITATION.cff`. Please cite the article once it is published, and the archived release:
DOI [10.5281/zenodo.25015840](https://doi.org/10.5281/zenodo.25015840).

## Contact

Dr. Kalpesh Popat, Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India. kapopat@gmail.com

## Licence

The code is released under the MIT licence (`LICENSE`). Run logs and derived results are released under CC BY 4.0. The datasets and models remain under their original licences.
