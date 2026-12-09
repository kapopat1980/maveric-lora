"""Figures. Figures 1-3 and 11 are built from executed code/logs available now
(architecture schematic; pilot audit results/pilot_audit*.json; vocab census).
Figures 4-10 are drawn from runs/ when present; otherwise a labelled
[[FIGURE_PENDING: id]] panel is written so that nothing is illustrated with
invented numbers."""
import glob, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = "results/figures"; os.makedirs(OUT, exist_ok=True)
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

def pending(name, eid, caption):
    fig, ax = plt.subplots(figsize=(6.5, 2.6)); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.9, boxstyle="round,pad=0.01", fc="#f6f6f6", ec="#999999", ls="--"))
    ax.text(0.5, 0.62, f"[[FIGURE_PENDING: {eid}]]", ha="center", fontsize=11, color=TXT, family="monospace")
    ax.text(0.5, 0.35, caption, ha="center", fontsize=8.5, color=TXT2, wrap=True)
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Figure 1: architecture ---------------------------------------------------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 4.0)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 60)
    def box(x, y, w, h, t, c, sub=""):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=c + "22", ec=c, lw=1.2))
        ax.text(x + w / 2, y + h / 2 + (1.6 if sub else 0), t, ha="center", va="center", fontsize=8.2, color=TXT, weight="bold")
        if sub: ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center", fontsize=6.8, color=TXT2)
    def arr(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#555555", lw=1))
    ax.text(1, 57, "Tokenizer side (offline, CPU)", fontsize=8, color=TXT2)
    box(1, 44, 20, 9, "A. Fertility audit", S[0], "F, CPT, BFR, ASR")
    box(26, 44, 22, 9, "B. Grapheme-safe", S[0], "unigram candidates")
    box(53, 44, 22, 9, "C. Utility selection", S[0], "f·ΔF + λ·MB − μ·Red")
    box(80, 44, 19, 9, "Extended tokenizer", S[0], "akshara-constrained")
    for a, b in ((21, 26), (48, 53), (75, 80)): arr(a + 0.6, 48.5, b - 0.6, 48.5)
    ax.text(1, 37, "Model side (GPU)", fontsize=8, color=TXT2)
    box(1, 23, 22, 10, "D. CSAI init", S[1], "α·m(t) + (1−α)·m(D(t))")
    box(28, 23, 24, 10, "E. Coupled LoRA", S[2], "LoRA on q,k,v,o,gate,up,down\n+ K new rows (masked)")
    box(57, 23, 20, 10, "Two-stage training", S[2], "1: Gujarati CPT\n2: instruction SFT")
    box(81, 23, 18, 10, "F. Merge", S[3], "plain HF model")
    arr(89.5, 44, 89.5, 34); arr(89.5, 44, 12, 34)
    for a, b in ((23, 28), (52, 57), (77, 81)): arr(a + 0.6, 28, b - 0.6, 28)
    box(28, 5, 24, 9, "Losses", S[4], "weighted CE + β·anchor")
    box(1, 5, 22, 9, "Script map D(·)", S[5], "Gujarati → Devanagari")
    arr(12, 14, 12, 23); arr(40, 14, 40, 23)
    fig.savefig(f"{OUT}/fig1_architecture.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Figure 2: pilot fertility --------------------------------------------------------
def fig2():
    R = json.load(open("results/pilot_audit.json"))
    corp = [("gu_ud", "Gujarati\n(UD GujTB)"), ("gu_udhr", "Gujarati\n(UDHR)"), ("gu_ud->D(dev)", "D(Gujarati)\n(UD, mapped)"),
            ("hi_udhr", "Hindi\n(UDHR)"), ("en_udhr", "English\n(UDHR)")]
    toks = [("llama3", "Llama-3 (128k BPE)"), ("qwen2", "Qwen2 (151k BPE)"), ("gemma", "Gemma (256k SP)")]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, key, lab in ((axs[0], "fertility", "Tokens per word"), (axs[1], "byte_fallback_rate", "Byte-fallback rate")):
        w = 0.26
        for j, (tk, tl) in enumerate(toks):
            ys = [next(r[key] for r in R if r["corpus"] == c and r["tokenizer"] == tk) for c, _ in corp]
            xs = [i + (j - 1) * (w + 0.02) for i in range(len(corp))]
            ax.bar(xs, ys, w, color=S[j], label=tl)
            if key == "fertility":
                for x, y in zip(xs, ys): ax.text(x, y + 0.15, f"{y:.1f}", ha="center", fontsize=6, color=TXT)
        ax.set_xticks(range(len(corp))); ax.set_xticklabels([c[1] for c in corp], fontsize=6.6); ax.set_ylabel(lab)
        ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    axs[0].legend(fontsize=6.6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_fertility.png", dpi=300); plt.close(fig)

# ---- Figure 3 (census): vocabulary entries per script --------------------------------
def fig11():
    C = json.load(open("results/vocab_census.json"))
    toks = [("llama3", "Llama-3"), ("qwen2", "Qwen2"), ("gemma", "Gemma")]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    labels = ["Gujarati\nentries", "Gujarati entries with\nletter+mark", "Devanagari\nentries", "Devanagari entries with\nletter+mark"]
    keys = [("gujarati", "tokens_with_script"), ("gujarati", "with_letter_plus_mark"), ("devanagari", "tokens_with_script"), ("devanagari", "with_letter_plus_mark")]
    w = 0.26
    for j, (tk, tl) in enumerate(toks):
        ys = [C[tk][a][b] for a, b in keys]; xs = [i + (j - 1) * (w + 0.02) for i in range(4)]
        ax.bar(xs, [max(y, 0.0) for y in ys], w, color=S[j], label=tl)
        for x, y in zip(xs, ys): ax.text(x, y + 20, str(y), ha="center", fontsize=6, color=TXT)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6.6); ax.set_ylabel("Vocabulary entries")
    ax.legend(fontsize=7, frameon=False); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_vocab_census.png", dpi=300); plt.close(fig)

# ---- Figures from runs (written only when the runs exist) ------------------------------
def from_runs():
    import numpy as np, pandas as pd
    if os.path.exists("results/tables/main.csv"):
        agg = pd.read_csv("results/tables/main.csv")
        piv = agg.pivot_table(index="method", columns=["model", "task"], values="mean")
        fig, ax = plt.subplots(figsize=(10, 4)); im = ax.imshow(piv.values, cmap="Blues", aspect="auto")
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index, fontsize=7)
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{m}\n{t}" for m, t in piv.columns], fontsize=5.5, rotation=90)
        fig.colorbar(im, ax=ax, fraction=0.02); fig.tight_layout(); fig.savefig(f"{OUT}/fig5_heatmap.png", dpi=300); plt.close(fig)
        df = pd.read_csv("results/tables/all_runs.csv")
        if "params_trainable" in df:
            g = df.groupby("method").agg(score=("score", "mean"), p=("params_trainable", "mean")).reset_index()
            fig, ax = plt.subplots(figsize=(5, 3.4)); ax.scatter(g.p, g.score, color=S[0])
            for _, r in g.iterrows(): ax.annotate(r.method, (r.p, r.score), fontsize=6)
            front = g.sort_values("p"); best = -1; fx, fy = [], []
            for _, r in front.iterrows():
                if r.score > best: best = r.score; fx.append(r.p); fy.append(r.score)
            ax.plot(fx, fy, color=S[1], lw=1.5); ax.set_xscale("log"); ax.set_xlabel("Trainable parameters"); ax.set_ylabel("Mean primary score")
            fig.tight_layout(); fig.savefig(f"{OUT}/fig6_pareto.png", dpi=300); plt.close(fig)
    logs = {}
    for init, meth in (("random", "vx_random"), ("mean", "vx_mean"), ("FOCUS-style", "vx_focus"), ("CSAI", "maveric")):
        curves = []
        for f in glob.glob(f"runs/MAIN-qwen1.5b-{meth}-headline-s*/train_log.jsonl"):
            rows = [json.loads(l) for l in open(f) if '"cpt"' in l]
            if rows: curves.append(([r["tokens"] for r in rows], [r["loss"] for r in rows]))
        if curves: logs[init] = curves
    if logs:
        fig, ax = plt.subplots(figsize=(5.4, 3.2))
        for j, (k, cs) in enumerate(logs.items()):
            n = min(len(c[0]) for c in cs); x = np.array(cs[0][0][:n]); Y = np.array([c[1][:n] for c in cs])
            ax.plot(x, Y.mean(0), color=S[j], label=k, lw=2); ax.fill_between(x, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), color=S[j], alpha=0.15)
        ax.set_xlabel("Stage-1 tokens"); ax.set_ylabel("Loss"); ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(f"{OUT}/fig4_convergence.png", dpi=300); plt.close(fig)
    abl = {}
    for f in glob.glob("runs/ABL-*/eval.json"):
        eid = f.split(os.sep)[-2]; k, m, t = eid.split("-")[1:4]; r = json.load(open(f))
        abl.setdefault((k, m, t), []).append(r.get("f1", r.get("accuracy")))
    if abl:
        full = {}
        for (k, m, t) in abl:
            fs = [json.load(open(f)).get("f1", json.load(open(f)).get("accuracy")) for f in glob.glob(f"runs/MAIN-{m}-maveric-{t}-s*/eval.json")]
            if fs: full[(m, t)] = np.mean(fs)
        keys = sorted({k for k, _, _ in abl}); fig, ax = plt.subplots(figsize=(5.4, 3))
        d = [np.mean([100 * (np.mean(v) - full[(m, t)]) for (k2, m, t), v in abl.items() if k2 == k and (m, t) in full]) for k in keys]
        ax.barh(keys, d, color=S[0]); ax.axvline(0, color="#999999", lw=0.8); ax.set_xlabel("Δ primary metric (points) vs full MAVERIC-LoRA")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig8_ablation.png", dpi=300); plt.close(fig)
    sw = {}
    for f in glob.glob("runs/SWEEP-*/eval.json"):
        eid = f.split(os.sep)[-2]; pv, _, t, _ = eid.split("-")[1:5]; r = json.load(open(f))
        p = re.match(r"([a-z_]+)([\d.e+]+)", pv); sw.setdefault((p.group(1), t), {}).setdefault(float(p.group(2)), []).append(r.get("f1", r.get("accuracy")))
    if sw:
        params = ["K", "r", "alpha", "cpt_tokens"]; fig, axs = plt.subplots(1, 4, figsize=(10, 2.6))
        for ax, p in zip(axs, params):
            for j, t in enumerate(("headline", "qa")):
                if (p, t) in sw:
                    xs = sorted(sw[(p, t)]); ax.errorbar(xs, [np.mean(sw[(p, t)][x]) for x in xs], [np.std(sw[(p, t)][x]) for x in xs], color=S[j], label=t, marker="o", ms=3)
            ax.set_title(p, fontsize=8)
        axs[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/fig9_sensitivity.png", dpi=300); plt.close(fig)

def fig_embeddings(model_dir, tok_dir, n=300):
    """UMAP of new-token rows, their Devanagari-anchor means and random base rows (Figure 7)."""
    import torch, umap, numpy as np
    from transformers import AutoModelForCausalLM
    sys.path.insert(0, "src"); from maveric.tokenizer import MavericTokenizer; from maveric.gujarati import to_devanagari
    m = AutoModelForCausalLM.from_pretrained(model_dir); tok = MavericTokenizer.load(tok_dir); E = m.get_input_embeddings().weight.detach().float()
    new = E[tok.V:tok.V + n]; anc = torch.stack([E[tok.base_tokenization_of(to_devanagari(t))].mean(0) for t in tok.new_tokens[:n]])
    base = E[torch.randperm(tok.V)[:n]]; Z = umap.UMAP(random_state=0).fit_transform(torch.cat([new, anc, base]).numpy())
    fig, ax = plt.subplots(figsize=(5, 4))
    for j, (lab, sl) in enumerate((("new Gujarati tokens", slice(0, n)), ("Devanagari anchors", slice(n, 2 * n)), ("random base tokens", slice(2 * n, 3 * n)))):
        ax.scatter(Z[sl, 0], Z[sl, 1], s=4, color=S[j], label=lab)
    ax.legend(frameon=False, fontsize=7); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(f"{OUT}/fig10_embeddings.png", dpi=300); plt.close(fig)

if __name__ == "__main__":
    import re, sys
    for f in (fig1, fig2, fig11):
        try: f()
        except FileNotFoundError as e: print('skipped', f.__name__, e)
    from_runs()
    P = [("fig4_convergence", "MAIN-*-vx_{random,mean,focus}|maveric-*-s*  (train_log.jsonl, stage cpt)",
          "Stage-1 loss vs tokens for random, mean-subtoken, FOCUS-style and CSAI initialisation (mean ± SD, 5 seeds)"),
         ("fig5_heatmap", "MAIN-<model>-<method>-<task>", "Primary metric per model × method × task"),
         ("fig6_pareto", "MAIN-* efficiency.json", "Mean score vs trainable parameters (log scale), Pareto front highlighted"),
         ("fig7_cd_diagram", "results/tables/friedman.json", "Critical-difference diagram (Friedman + Nemenyi, α = 0.05)"),
         ("fig8_ablation", "ABL-<ablation>-<model>-<task>", "Change in primary metric when each component is removed"),
         ("fig9_sensitivity", "SWEEP-{K,r,alpha,cpt_tokens}*", "Sensitivity to K, LoRA rank r, α and stage-1 token budget"),
         ("fig10_embeddings", "MAIN-qwen1.5b-maveric-*-s13 (merged embeddings)", "UMAP of new Gujarati tokens, their Devanagari anchors and base tokens")]
    for name, eid, cap in P:
        if not os.path.exists(f"{OUT}/{name}.png") or os.path.getsize(f"{OUT}/{name}.png") < 60000:
            pending(name, eid, cap)
    print(sorted(os.listdir(OUT)))
