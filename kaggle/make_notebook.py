"""Generate MAVERIC_LoRA_kaggle.ipynb with all source files embedded (%%writefile cells)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["src/maveric/__init__.py", "src/maveric/gujarati.py", "src/maveric/candidates.py", "src/maveric/utility.py",
         "src/maveric/tokenizer.py", "src/maveric/model.py", "src/maveric/data.py", "src/maveric/train.py",
         "src/maveric/evaluate.py", "src/maveric/stats.py", "audit/fertility_audit.py", "scripts/build_vocab.py",
         "scripts/build_focus_aux.py", "scripts/encoder_baselines.py", "scripts/make_tables.py", "scripts/make_figures.py",
         "scripts/error_analysis.py", "scripts/data_stats.py", "kaggle/prepare_corpus.py", "kaggle/plan.py", "kaggle/runner.py",
         "tests/test_units.py", "tests/test_tail_equivalence.py"]
cells = []
def md(s): cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)))
def code(s): cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True)))

md("""
# MAVERIC-LoRA on Kaggle — Gujarati SLM experiments

**Before you press Run** (right-hand panel → *Settings*):
1. **Accelerator:** `GPU T4 x2` (preferred: two jobs run in parallel) or `GPU P100`.
2. **Internet:** *On* (needs a phone-verified Kaggle account).
3. **Secrets** (*Add-ons → Secrets*): add `HF_TOKEN` = a Hugging Face read token. For tier T2/T4, first accept the licences of
   `meta-llama/Llama-3.2-1B`, `meta-llama/Llama-3.2-3B` and `google/gemma-2-2b` on huggingface.co with the same account.
4. **Long runs:** use *Save Version → Save & Run All (Commit)*. It runs in the background for up to 12 h; the runner stops
   starting new jobs after `BUDGET_H` hours so that everything in `/kaggle/working` is saved.
5. **Resume next session:** open the notebook, *Add Input* → *Your Work* → *Notebooks* → this notebook's previous version
   (its output). Cell 5 copies the finished runs back; finished jobs are skipped automatically.

Kaggle limits (about 30 GPU-hours per week, 12 h per session, 16 GB GPU) mean the protocol is reduced compared with the
manuscript draft: **Tier T1** (2 models × 6 methods × 4 tasks × 3 seeds, 5 M stage-1 tokens) is the minimum that tests H1–H3.
Record whatever you actually run; the manuscript text will be revised to match it.
""")
code("""
# ---- 1. Configuration -------------------------------------------------------------
import time; SESSION_START = time.time()   # the 12 h Kaggle limit counts from here
TIERS = ["M20", "D2"]          # M20 = main table at 20M stage-1 tokens (0.5B x3 seeds, 1.5B seed 13); D2 = 1 XNLI run left
SEEDS = [13, 21, 42]
CPT_TOKENS = 5_000_000         # stage-1 budget (tokens under the extended tokenizer); report this exact number
BUDGET_H = 11.2                # every job ends by SESSION_START + BUDGET_H (Kaggle hard limit: 12 h); results are packed after
RUN_AUDIT = False              # tokenizer audit already completed (numbers recorded); set True to recompute
SANGRAHA_SHARDS = 2            # ~370 MB each; 2 shards give far more text than T1-T3 need
RUN_GPU_SMOKE = True           # 10-minute real-GPU check (skipped automatically once it has passed)
ROOT = "/kaggle/working/maveric"
""")
code("""
# ---- 2. Packages (pinned to the versions the code was tested with) ----------------
!pip install -q "transformers==4.46.3" "peft==0.13.2" "accelerate>=0.34" "datasets>=2.20,<4" sentencepiece tiktoken regex gensim pynvml bitsandbytes umap-learn scikit-learn scipy pyyaml 2>&1 | tail -n 3
""")
code("""
# ---- 3. GPU check and Hugging Face login --------------------------------------------
import torch, os, subprocess
print(torch.__version__, "CUDA:", torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
print("compute capability:", cap, "->", "bf16" if cap[0] >= 8 else "fp16 + GradScaler (T4/P100)")
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    from huggingface_hub import login; login(os.environ["HF_TOKEN"]); print("HF login ok")
except Exception as e:
    print("No HF_TOKEN secret found; ungated models (Qwen, SmolLM2) still work.", e)
os.makedirs(ROOT, exist_ok=True); os.chdir(ROOT)

def sh(cmd, check=False):
    \"\"\"Run a shell command in ROOT and stream its output into the notebook.\"\"\"
    p = subprocess.Popen(cmd, shell=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=dict(os.environ, PYTHONPATH=f"{ROOT}/src", TOKENIZERS_PARALLELISM="false",
                                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
    for line in p.stdout: print(line, end="")
    rc = p.wait()
    if check and rc: raise RuntimeError(f"command failed ({rc}): {cmd}")
    return rc
""")
md("## 4. Source code (written to /kaggle/working/maveric)")
for f in FILES:
    src = open(os.path.join(ROOT, f), encoding="utf-8").read()
    if not src.strip():
        src = "# (intentionally empty)\n"
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                      source=[f"%%writefile /kaggle/working/maveric/{f}\n"] + src.splitlines(True)))
# %%writefile needs the directories to exist: insert a mkdir cell before the source cells
cells.insert([i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and c["source"][0].startswith("## 4.")][0] + 1,
             dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                  source=["import os\n", "for d in ['src/maveric', 'audit', 'scripts', 'kaggle', 'tests', 'runs', 'results', 'vocab', 'data', 'cache']:\n",
                          "    os.makedirs(os.path.join('/kaggle/working/maveric', d), exist_ok=True)\n"]))
code("""
# ---- 5. Restore outputs of a previous session (if attached as input) ----------------
import glob, shutil, os
prevs = []
for base, dirs, _ in os.walk("/kaggle/input"):           # attached outputs can sit 1-4 levels deep
    if base.count(os.sep) - "/kaggle/input".count(os.sep) > 4:
        dirs[:] = []; continue
    if os.path.basename(base) == "maveric" and ("runs" in dirs or "vocab" in dirs):
        prevs.append(base); dirs[:] = []
if not prevs:
    print("no previous output attached - starting from scratch")

def _protocol(run_dir):
    try: return json.load(open(os.path.join(run_dir, "eval.json"))).get("protocol", 0)
    except Exception: return -1

import json
for prev in prevs:                    # merge several inputs: never overwrite, except a stage-2 run
    n_new = 0                         # directory is replaced by one with a newer evaluation protocol
    for sub in ["runs", "vocab", "data", "results", "cache", "smoke"]:
        src_root = os.path.join(prev, sub)
        if not os.path.isdir(src_root): continue
        for base, dirs, files in os.walk(src_root):
            rel = os.path.relpath(base, prev); dst_base = os.path.join(ROOT, rel)
            if sub == "runs" and os.path.dirname(rel) == "runs" and os.path.exists(os.path.join(base, "eval.json")):
                if os.path.exists(os.path.join(dst_base, "eval.json")) and _protocol(dst_base) >= _protocol(base):
                    dirs[:] = []; continue
                shutil.copytree(base, dst_base, dirs_exist_ok=True); n_new += 1; dirs[:] = []; continue
            os.makedirs(dst_base, exist_ok=True)
            for f in files:
                d = os.path.join(dst_base, f)
                if not os.path.exists(d):
                    shutil.copy2(os.path.join(base, f), d); n_new += 1
    print(f"restored from {prev} ({n_new} new files/run folders)")
import sys; sys.path.insert(0, f"{ROOT}/src"); sys.path.insert(0, f"{ROOT}/kaggle")
os.environ["PYTHONPATH"] = f"{ROOT}/src"
""")
code("""
# ---- 6. Unit tests (CPU, < 1 min) ----------------------------------------------------
sh("python tests/test_units.py && python tests/test_tail_equivalence.py", check=True)
""")
code("""
# ---- 7a. Check that all four Gujarati task datasets load (CPU, ~2 min) ----------------
sh("python scripts/data_stats.py > results/data_stats.log", check=True)
import json; d = json.load(open(f"{ROOT}/results/data_stats.json"))
for t in ("headline", "sentiment", "xnli", "qa"):
    print(t, {s: v["n"] for s, v in d[t].items()}, d[t].get("test", {}).get("labels"))  # split sizes and test label counts
""")
code("""
# ---- 7b. Gujarati corpus from Sangraha + decontamination (CPU, ~20-40 min, once) -------
if not os.path.exists(f"{ROOT}/data/split_report.json"):
    sh(f"python kaggle/prepare_corpus.py --out data --files {SANGRAHA_SHARDS}", check=True)
print(open(f"{ROOT}/data/split_report.json").read())
""")
code("""
# ---- 8. Component A: tokenizer fertility audit of all six SLMs (CPU, ~10 min) ---------
from plan import MODELS
for key, (hf, _) in (MODELS.items() if RUN_AUDIT else []):
    out = f"results/AUDIT-{key}.json"
    if not os.path.exists(f"{ROOT}/{out}"):
        if sh(f"python audit/fertility_audit.py --corpus gu_held=data/gu_held.txt --devanagari --hf {hf} --out {out}"):
            print("audit failed for", hf, "(gated model? accept the licence on huggingface.co)")
""")
code("""
# ---- 9. Components B-C: Gujarati unigram model + morphology-aware selection (CPU) -----
from plan import MODELS, vocab_models
SP = "vocab/gu_unigram.model"
common = f"--corpus data/gu_cand.txt --sample data/gu_stats_sample.txt --heldout data/gu_held.txt --sp_model {SP}"
for key in vocab_models(TIERS):
    hf = MODELS[key][0]; out = f"vocab/{key}"
    Ks = "2000 4000 8000 16000" if (key == "qwen1.5b" and "T3" in TIERS) else "8000"
    if not os.path.exists(f"{ROOT}/{out}/tokens_K{Ks.split()[-1]}.json"):
        sh(f"python scripts/build_vocab.py --model {hf} {common} --K {Ks} --out {out}", check=True)
    if key == "qwen1.5b" and "T3" in TIERS and not os.path.exists(f"{ROOT}/{out}/tokens_K8000_lam0.0.json"):
        sh(f"python scripts/build_vocab.py --model {hf} {common} --K 8000 --lam 0.0 --out {out}", check=True)
    if key == "qwen1.5b" and "T2" in TIERS and not os.path.exists(f"{ROOT}/{out}/focus_aux.kv"):
        sh(f"python scripts/build_focus_aux.py --model {hf} --tokens {out}/tokens_K8000.json --corpus data/gu_stats_sample.txt --out {out}/focus_aux.kv", check=True)
    print(key, json.load(open(f"{ROOT}/{out}/fertility_report.json"))["by_K"])
""")
code("""
# ---- 10. Real-GPU smoke test (~10 min): one stage-1 + one stage-2 run on Qwen2.5-0.5B --
if RUN_GPU_SMOKE and not os.path.exists(f"{ROOT}/smoke/MAIN-smoke/eval.json"):
    v = "--new_tokens vocab/qwen0.5b/tokens_K8000.json --K 8000 --grad_ckpt --out smoke --model Qwen/Qwen2.5-0.5B --method maveric"
    sh(f"python -m maveric.train --exp_id S1-smoke --stage 1 {v} --cpt_corpus data/gu_cpt.txt --cpt_tokens 200000 --cpt_bs 4 --cpt_accum 8", check=True)
    sh(f"python -m maveric.train --exp_id MAIN-smoke --stage 2 --task headline --init_from S1-smoke {v} --epochs 1 --max_eval 200 --max_len 512", check=True)
    m = json.load(open(f"{ROOT}/smoke/S1/S1-smoke/meta.json"))
    print(f"stage-1 throughput: {m['cpt_tokens'] / (m['cpt_wall_h'] * 3600):.0f} tokens/s on {m['gpu']} ({m['load_dtype']}, amp {m['amp']})")
    print(f"-> {CPT_TOKENS:,} stage-1 tokens on Qwen2.5-0.5B ~ {CPT_TOKENS / (m['cpt_tokens'] / m['cpt_wall_h']):.2f} h per run (1.5B: roughly 3x)")
""")
code("""
# ---- 11. Run the selected tiers (parallel over GPUs, resumable) -----------------------
import importlib, plan, runner; importlib.reload(plan); importlib.reload(runner)
JOBS = plan.jobs(TIERS, seeds=SEEDS, cpt_tokens=CPT_TOKENS, root=ROOT)
from collections import Counter; print(len(JOBS), "jobs", Counter(p for p, _, _ in JOBS))
runner.estimate(JOBS, root=ROOT)
try:
    summary = runner.run(JOBS, root=ROOT, deadline=SESSION_START + BUDGET_H * 3600)
except Exception as e:                       # never block the packing cells below
    print("runner stopped:", e)
runner.estimate(JOBS, root=ROOT)
""")
code("""
# ---- 12. Failures (if any): last lines of each failed job's log ------------------------
fp = f"{ROOT}/runs/failed.json"
if os.path.exists(fp):
    for k, v in json.load(open(fp)).items(): print("=" * 80, "\\n", k, "\\n", v["tail"][-800:])
""")
code("""
# ---- 13. Tables, statistics, figures, error analysis -----------------------------------
sh("python scripts/make_tables.py; python scripts/make_figures.py")
sh("python scripts/error_analysis.py qwen1.5b qa")
sh("ls results/tables results/figures")
""")
code("""
# ---- 14. Pack results for download (send this zip back for the manuscript update) -------
sh("cd /kaggle/working && zip -qr maveric_results.zip maveric/runs maveric/results maveric/vocab/*/fertility_report*.json "
   "maveric/vocab/*/tokens_K*.json maveric/data/split_report.json -x '*/state.pt' && ls -lh maveric_results.zip")
""")
md("""
### After each session
* Download `maveric_results.zip` from the *Output* tab (or keep the version as input for the next session).
* `runs/failed.json` lists failed jobs with the end of their logs. Common fixes: out-of-memory → halve `bs` / `cpt_bs`
  and double the accumulation in `kaggle/plan.py`; non-finite loss in fp16 → add `dtype="float32"` for that model.
* Then set `TIERS` to the next tier and run again with the previous version attached as input.
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
          language_info=dict(name="python"), kaggle=dict(accelerator="nvidiaTeslaT4", isInternetEnabled=True, isGpuEnabled=True)),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(ROOT, "kaggle", "MAVERIC_LoRA_kaggle.ipynb"), "w"), indent=1, ensure_ascii=False)
print(len(cells), "cells")
