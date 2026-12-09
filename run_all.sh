#!/usr/bin/env bash
# Full original grid (six models, all baselines) for a large single GPU.
# The experiments reported in the paper were run with kaggle/MAVERIC_LoRA_kaggle.ipynb instead (see README).
# End-to-end reproduction of MAVERIC-LoRA (Sections 3-6). Single GPU.
set -euo pipefail
export PYTHONPATH=src
python scripts/env_report.py
python scripts/prepare_data.py --out data                       # corpora + decontaminated splits
python scripts/data_stats.py                                     # Table 5 sizes
for M in Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B meta-llama/Llama-3.2-1B meta-llama/Llama-3.2-3B google/gemma-2-2b HuggingFaceTB/SmolLM2-1.7B; do
  python audit/fertility_audit.py --corpus gu_held=data/gu_held.txt --devanagari --hf $M --out results/AUDIT-$(basename $M).json
done
# vocabulary building (A-C); folder names must match configs/experiments.yaml model keys
declare -A KEY=([Qwen/Qwen2.5-0.5B]=qwen0.5b [Qwen/Qwen2.5-1.5B]=qwen1.5b [meta-llama/Llama-3.2-1B]=llama1b [meta-llama/Llama-3.2-3B]=llama3b [google/gemma-2-2b]=gemma2b [HuggingFaceTB/SmolLM2-1.7B]=smol1.7b)
for M in "${!KEY[@]}"; do
  python scripts/build_vocab.py --model $M --corpus data/gu_cand.txt --sample data/gu_stats_sample.txt --heldout data/gu_held.txt --K 2000 4000 8000 16000 --out vocab/${KEY[$M]}
done
for M in Qwen/Qwen2.5-1.5B meta-llama/Llama-3.2-1B; do   # lambda = 0 vocabularies for ablation noC
  python scripts/build_vocab.py --model $M --corpus data/gu_cand.txt --sample data/gu_stats_sample.txt --heldout data/gu_held.txt --K 8000 --lam 0.0 --out vocab/${KEY[$M]}
done
python scripts/run_all.py --run                                  # 1,702 decoder runs (MAIN, CEIL, ABL, SWEEP)
for E in google/muril-base-cased ai4bharat/IndicBERTv2-MLM-only FacebookAI/xlm-roberta-large; do
  for T in headline sentiment xnli qa; do for S in 13 21 42 87 101; do
    python scripts/encoder_baselines.py --encoder $E --task $T --seed $S --exp_id ENC-$(basename $E)-$T-s$S; done; done; done
python scripts/make_tables.py && python scripts/make_figures.py && python scripts/error_analysis.py qwen1.5b qa
python -I scripts/final_stats.py results results/final/final_stats.json
