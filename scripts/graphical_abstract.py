import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
S = json.load(open(sys.argv[1])); out = sys.argv[2]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig = plt.figure(figsize=(12, 6), dpi=150)
fig.text(0.5, 0.95, "Vocabulary extension for Gujarati small language models", ha="center", fontsize=15, weight="bold", color=TXT)
# panel 1
a = fig.add_axes([0.05, 0.14, 0.25, 0.66])
fams = ["SmolLM2", "Llama 3.2", "Qwen2.5", "Gemma 2", "Qwen2.5\n+ 8k tokens"]; v = [14.93, 9.37, 8.40, 3.72, 3.02]
c = ["#257de0"] * 4 + ["#00b894"]
b = a.bar(range(5), v, color=c, width=0.7)
for i, x in enumerate(v): a.text(i, x + 0.3, f"{x:.2f}", ha="center", fontsize=9)
a.set_xticks(range(5)); a.set_xticklabels(fams, fontsize=8); a.set_ylabel("Tokens per Gujarati word")
for s in ("top", "right"): a.spines[s].set_visible(False)
a.set_title("1  The problem", loc="left", weight="bold", color=TXT)
a.text(0.98, 0.95, "Byte-level BPE splits\n100% of aksharas", transform=a.transAxes, ha="right", va="top", fontsize=9, color=TXT2)
# panel 2
p = fig.add_axes([0.36, 0.14, 0.27, 0.66]); p.axis("off"); p.set_xlim(0, 1); p.set_ylim(0, 1)
p.set_title("2  The method", loc="left", weight="bold", color=TXT)
steps = ["A  Tokenizer audit", "B  Grapheme-safe candidates\n    + akshara-constrained segmentation", "C  Morphology-aware selection (K = 8,000)",
         "D  Initialise new rows (CSAI or mean)", "E  LoRA + isolated new rows", "F  Merge into a standard checkpoint"]
for i, t in enumerate(steps):
    y = 0.9 - i * 0.16
    col = "#e8f2fd" if i < 3 else "#fff4e0"
    p.add_patch(FancyBboxPatch((0.02, y - 0.06), 0.96, 0.12, boxstyle="round,pad=0.01", fc=col, ec="#999999", lw=0.8))
    p.text(0.05, y, t, va="center", fontsize=9, color=TXT)
    if i < 5: p.annotate("", xy=(0.5, y - 0.075), xytext=(0.5, y - 0.06), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=0.8))
# panel 3
r = fig.add_axes([0.70, 0.14, 0.27, 0.66])
tasks = ["Headline", "Sentiment", "NLI", "QA (F1)"]; key = ["headline", "sentiment", "xnli", "qa"]
d = {c_["task"]: c_["diff"] for c_ in S["comparisons"] if c_["a"] == "MAVERIC" and c_["b"] == "LoRA+CPT"}
ps = {c_["task"]: c_["p_holm"] for c_ in S["comparisons"] if c_["a"] == "MAVERIC" and c_["b"] == "LoRA+CPT"}
vals = [d[k] for k in key]
cols = ["#00b894" if x > 0 else "#f47230" for x in vals]
r.barh(range(4), vals, color=cols, height=0.6)
for i, x in enumerate(vals): r.text(x + (0.3 if x > 0 else -0.3), i, f"{x:+.1f}" + (" (n.s.)" if ps[key[i]] >= 0.05 else ""), va="center", ha="left" if x > 0 else "right", fontsize=9)
r.axvline(0, color=TXT, lw=0.8); r.set_yticks(range(4)); r.set_yticklabels(tasks); r.invert_yaxis(); r.set_xlim(-10, 10)
r.set_xlabel("Points vs compute-matched LoRA+CPT\n(Qwen2.5-0.5B, 20M stage-1 tokens, 3 seeds)", fontsize=8.5)
for s in ("top", "right"): r.spines[s].set_visible(False)
r.set_title("3  The outcome", loc="left", weight="bold", color=TXT)
r.text(0.5, 1.12, "64% fewer tokens · 65% lower prefill latency (1.5B QA)\nCross-script initialisation: no gain over mean", transform=r.transAxes, ha="center", fontsize=8.5, color=TXT2)
fig.savefig(out, dpi=150, facecolor="white")
