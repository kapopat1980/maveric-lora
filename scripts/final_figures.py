"""Figures for the final manuscript, from the Kaggle result folder (argv[1]) and final_stats.json (argv[2]).
Writes PNG (300 dpi) into argv[3]."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, S, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
st = json.load(open(S))
AUD = json.load(open(sys.argv[4]))
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"LoRA": "#257de0", "LoRA+CPT": "#f47230", "VX-mean": "#00b894", "MAVERIC": "#f2a600", "VX-random": "#ee7fac"}
HATCH = {"LoRA": "", "LoRA+CPT": "//", "VX-mean": "..", "MAVERIC": "xx", "VX-random": "\\\\"}
TASKS = ["headline", "sentiment", "xnli", "qa"]
TNAME = {"headline": "Headline (acc.)", "sentiment": "Sentiment (acc.)", "xnli": "NLI (acc.)", "qa": "QA (F1)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "hatch.linewidth": 0.5})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ---------------- Fig 2: full audit
res = AUD["results"]; seen = {}
for r in res:
    fam = {"Qwen/Qwen2.5-0.5B": "Qwen2.5", "meta-llama/Llama-3.2-1B": "Llama-3.2", "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2",
           "google/gemma-2-2b": "Gemma-2"}.get(r["model"])
    if fam: seen[fam] = r
fams = ["SmolLM2", "Llama-3.2", "Qwen2.5", "Gemma-2"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
x = np.arange(len(fams)); w = 0.38
g = [seen[f]["gu"]["fertility"] for f in fams]; d = [seen[f]["devanagari_image"]["fertility"] for f in fams]
b1 = ax[0].bar(x - w / 2 - 0.01, g, w, color="#257de0", label="Gujarati text")
b2 = ax[0].bar(x + w / 2 + 0.01, d, w, color="#f47230", hatch="//", edgecolor="white", label="Devanagari image D(text)")
for b, v in list(zip(b1, g)) + list(zip(b2, d)):
    ax[0].text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", fontsize=7.5, color=TXT)
ax[0].bar([4], [AUD["vocab_K8000_qwen"]["fertility"]], w, color="#00b894", hatch="..", edgecolor="white", label="Extended tokenizer (MAVERIC)")
ax[0].text(4, AUD["vocab_K8000_qwen"]["fertility"] + 0.25, f"{AUD['vocab_K8000_qwen']['fertility']:.2f}", ha="center", fontsize=7.5)
ax[0].set_xticks(list(x) + [4]); ax[0].set_xticklabels(fams + ["Qwen2.5\n+8k tokens"], fontsize=8); ax[0].set_ylabel("Tokens per word"); ax[0].set_ylim(0, 17)
ax[0].legend(fontsize=7.5, loc="upper right"); ax[0].set_title("(a) Fertility", loc="left", fontsize=9, color=TXT)
bfr = [100 * seen[f]["gu"]["bfr"] for f in fams]; asr = [100 * seen[f]["gu"]["asr"] for f in fams]
c1 = ax[1].bar(x - w / 2 - 0.01, bfr, w, color="#257de0", label="Byte-fallback rate")
c2 = ax[1].bar(x + w / 2 + 0.01, asr, w, color="#f2a600", hatch="xx", edgecolor="white", label="Akshara-split rate")
for b, v in list(zip(c1, bfr)) + list(zip(c2, asr)):
    ax[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.5, color=TXT)
ax[1].set_xticks(x); ax[1].set_xticklabels(fams, fontsize=7.5, rotation=20); ax[1].set_ylabel("% of tokens / aksharas"); ax[1].set_ylim(0, 118)
ax[1].legend(fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13)); ax[1].set_title("(b) Fragmentation", loc="left", fontsize=9, color=TXT, pad=16)
save(fig, "fig2_fertility.png")

# ---------------- Fig 4: main results (0.5B, 20M, 3 seeds)
M = ["LoRA", "LoRA+CPT", "VX-mean", "MAVERIC"]
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.5))
for a, t in zip(axs, TASKS):
    ms = [st["main05"][f"{m}|{t}"]["mean"] for m in M]; sd = [st["main05"][f"{m}|{t}"]["sd"] for m in M]
    seeds = [st["main05"][f"{m}|{t}"]["seeds"] for m in M]
    for i, m in enumerate(M):
        a.bar(i, ms[i], 0.72, color=COL[m], hatch=HATCH[m], edgecolor="white", linewidth=0)
        a.errorbar(i, ms[i], yerr=sd[i], color=TXT, capsize=2, lw=0.8)
        a.scatter([i] * 3, seeds[i], s=7, color=TXT, zorder=3, alpha=0.6, linewidths=0)
    lo = min(min(s) for s in seeds); hi = max(max(s) for s in seeds)
    a.set_ylim(max(0, lo - (hi - lo) * 0.9 - 2), hi + (hi - lo) * 0.25 + 1)
    a.set_xticks(range(4)); a.set_xticklabels(["LoRA", "LoRA\n+CPT", "VX-\nmean", "MAV-\nERIC"], fontsize=7.5)
    a.set_title(TNAME[t], fontsize=9, color=TXT)
axs[0].set_ylabel("Score (%)")
save(fig, "fig4_main.png")

# ---------------- Fig 5: budget effect (seed 13)
def ev(eid):
    p = f"{R}/runs/{eid}/eval.json"
    e = json.load(open(p)); return 100 * e.get("f1", e.get("accuracy"))
cfg = {"qwen0.5b": "Qwen2.5-0.5B", "qwen1.5b": "Qwen2.5-1.5B"}
fig, axs = plt.subplots(2, 4, figsize=(7.4, 4.3), sharex=True)
for r_, (m, mname) in enumerate(cfg.items()):
    for c_, t in enumerate(TASKS):
        a = axs[r_, c_]
        lora = ev(f"MAIN-{m}-lora-{t}-s13")
        a.axhline(lora, color=COL["LoRA"], lw=1, ls="--", label="LoRA (no stage 1)")
        for meth, k5, k20, mk in (("LoRA+CPT", "lora_cpt", "lora_cpt_cpt20000000", "s"), ("VX-mean", "vx_mean", "vx_mean_cpt20000000", "o"),
                                  ("MAVERIC", "maveric", "maveric_cpt20000000", "D")):
            y = [ev(f"MAIN-{m}-{k5}-{t}-s13"), ev(f"SWEEP-{m}-{k20}-{t}-s13")]
            a.plot([5, 20], y, marker=mk, color=COL[meth], lw=1.4, ms=4, label=meth)
        a.set_xticks([5, 20]); a.set_xlim(2.5, 22.5)
        if r_ == 0: a.set_title(TNAME[t], fontsize=9, color=TXT)
        if c_ == 0: a.set_ylabel(f"{mname}\nscore (%)")
        if r_ == 1: a.set_xlabel("Stage-1 tokens (M)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
save(fig, "fig5_budget.png")

# ---------------- Fig 6: stage-1 loss per corpus line vs lines read (0.5B, 20M, seed 13)
def curve(s1):
    L = [json.loads(l) for l in open(f"{R}/runs/S1/{s1}/train_log.jsonl")]
    meta = json.load(open(f"{R}/runs/S1/{s1}/meta.json"))
    tpl = meta["cpt_tokens"] / meta["cpt_lines"]
    tok = np.array([d["tokens"] for d in L]); loss = np.array([d["loss"] for d in L])
    k = 41; sm = np.convolve(loss, np.ones(k) / k, mode="valid"); tk = tok[k - 1:]
    return tk / tpl / 1000, sm * tpl, tpl
fig, ax = plt.subplots(figsize=(5.2, 3.0))
runs = [("LoRA+CPT, 20M base tokens", "S1-SWEEP-qwen0.5b-lora_cpt_cpt20000000-s13", COL["LoRA+CPT"], "-"),
        ("LoRA+CPT, same text as MAVERIC", "S1-SWEEP-qwen0.5b-lora_cpt_textmatch20M-s13", COL["LoRA+CPT"], ":"),
        ("VX-mean, 20M tokens", "S1-SWEEP-qwen0.5b-vx_mean_cpt20000000-s13", COL["VX-mean"], "-"),
        ("MAVERIC, 20M tokens*", "S1-SWEEP-qwen0.5b-maveric_cpt20000000-s13", COL["MAVERIC"], "--")]
TPL = {}
for lab, s1, c, ls in runs:
    x_, y_, tpl = curve(s1); TPL[s1] = tpl
    ax.plot(x_, y_, color=c, ls=ls, lw=1.4, label=lab)
ax.set_xlabel("Corpus lines read (thousands)"); ax.set_ylabel("Training loss per corpus line (nats)")
ax.legend(fontsize=7.5); ax.set_ylim(bottom=300)
save(fig, "fig6_convergence.png")
json.dump(TPL, open(os.path.join(OUT, "tokens_per_line.json"), "w"), indent=1)

# ---------------- Fig 7: efficiency (seed 13)
E = st["efficiency"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
groups = [("0.5B\nNLI", "LoRA|xnli", "MAVERIC 20M|xnli"), ("0.5B\nQA", "LoRA|qa", "MAVERIC 20M|qa"),
          ("1.5B\nNLI", "1.5B LoRA|xnli", "1.5B MAVERIC 20M|xnli"), ("1.5B\nQA", "1.5B LoRA|qa", "1.5B MAVERIC 20M|qa")]
for a, key, lab in ((axs[0], "mean_input_tokens", "Mean input length (tokens)"), (axs[1], "prefill_latency_ms", "Prefill latency (ms)")):
    for i, (g, kb, km) in enumerate(groups):
        vb, vm = E[kb][key], E[km][key]
        a.bar(i - 0.19, vb, 0.36, color=COL["LoRA"], label="Base tokenizer (LoRA)" if i == 0 else None)
        a.bar(i + 0.19, vm, 0.36, color=COL["MAVERIC"], hatch="xx", edgecolor="white", label="Extended tokenizer (MAVERIC)" if i == 0 else None)
        a.text(i - 0.19, vb * 1.02, f"{vb:.0f}", ha="center", fontsize=7); a.text(i + 0.19, vm * 1.02, f"{vm:.0f}", ha="center", fontsize=7)
    a.set_xticks(range(4)); a.set_xticklabels([g[0] for g in groups], fontsize=8); a.set_ylabel(lab)
    a.set_ylim(0, a.get_ylim()[1] * 1.12)
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(h, l, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
save(fig, "fig7_efficiency.png")

# ---------------- Fig 8: ablations at 5M (seed 13): change vs full MAVERIC
A = st["ablation_5M_s13"]
rows = ["no CSAI (alpha=1)", "no anchor (beta=0)", "no freq. weights (gamma=0)"]
lab = {"no CSAI (alpha=1)": "No CSAI (α = 1)", "no anchor (beta=0)": "No anchor term (β = 0)", "no freq. weights (gamma=0)": "No frequency weights (γ = 0)"}
fig, ax = plt.subplots(figsize=(6.4, 2.6))
cols = ["#257de0", "#f47230", "#00b894"]; hat = ["", "//", ".."]
for j, r_ in enumerate(rows):
    dlt = [A[f"{r_}|{t}"] - A[f"MAVERIC (full)|{t}"] for t in TASKS]
    xs = np.arange(4) + (j - 1) * 0.26
    bars = ax.bar(xs, dlt, 0.25, color=cols[j], hatch=hat[j], edgecolor="white", label=lab[r_])
    for xx, v in zip(xs, dlt): ax.text(xx, v + (0.3 if v >= 0 else -0.9), f"{v:+.1f}", ha="center", fontsize=6.5)
ax.set_ylim(-13, 6); ax.axhline(0, color=TXT, lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels([TNAME[t] for t in TASKS])
ax.set_ylabel("Change vs full MAVERIC (points)"); ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
save(fig, "fig8_ablation.png")
print("ok", TPL)
