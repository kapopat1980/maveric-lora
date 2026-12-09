"""Kaggle experiment plan (reduced protocol for a 16 GB T4/P100 and ~30 GPU-hours/week).

Tiers (cumulative only if you list them; run them in order):
  T1  core: Qwen2.5-0.5B, Qwen2.5-1.5B x {zero_shot, lora, lora_cpt, vx_random, vx_mean, maveric}
      x 4 tasks x 3 seeds                       -> answers H1-H3 on two models
  T2  + Llama-3.2-1B (gated) same methods; on Qwen2.5-1.5B: few_shot, dora, qlora, adalora,
      vx_focus; encoders MuRIL / IndicBERT v2 / XLM-R (3 seeds)
  T3  ablations (noB, noC, alpha1, randinit, beta0, noCPT) and sweeps (K, alpha, r, CPT budget)
      on Qwen2.5-1.5B
  T4  + Llama-3.2-3B, SmolLM2-1.7B, Gemma-2-2B (fp32), same methods as T1
Job ids follow the manuscript grammar (Section 5.8). Stage-1 (CPT) runs are shared by
all four tasks: S1-<model>-<method>-s<seed>.
"""
import os, sys

MODELS = {   # key: (hf id, per-model overrides for a 16 GB GPU)
    "qwen0.5b": ("Qwen/Qwen2.5-0.5B", dict(bs=8, grad_accum=4, cpt_bs=4, cpt_accum=8)),
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B", dict(bs=4, grad_accum=8, cpt_bs=2, cpt_accum=16)),
    "llama1b":  ("meta-llama/Llama-3.2-1B", dict(bs=4, grad_accum=8, cpt_bs=2, cpt_accum=16)),
    "smol1.7b": ("HuggingFaceTB/SmolLM2-1.7B", dict(bs=4, grad_accum=8, cpt_bs=2, cpt_accum=16)),
    "llama3b":  ("meta-llama/Llama-3.2-3B", dict(bs=2, grad_accum=16, cpt_bs=1, cpt_accum=32)),
    "gemma2b":  ("google/gemma-2-2b", dict(bs=1, grad_accum=32, cpt_bs=1, cpt_accum=32, dtype="float32", attn="eager")),
}
TASKS = ["headline", "sentiment", "xnli", "qa"]
# Protocol v2 (2 Dec 2026): small tasks get effective batch = bs (no accumulation) and more
# epochs so that every method receives >= ~150 optimiser steps; XNLI training subsample 5,000.
TASK_ARGS = {"headline": dict(max_len=512),
             "sentiment": dict(max_len=512, epochs=10, grad_accum=1),
             "xnli": dict(max_len=512, max_train=5000),
             "qa": dict(max_len=2048, epochs=5, grad_accum=1)}
ENCODERS = {"muril": "google/muril-base-cased", "indicbert2": "ai4bharat/IndicBERTv2-MLM-only", "xlmr": "FacebookAI/xlm-roberta-large"}
MAV = dict(K=8000, alpha=0.5, beta=1e-3, gamma=0.5)


def _args(d):
    out = []
    for k, v in d.items():
        if v is True: out.append(f"--{k}")
        elif v is not False and v is not None: out += [f"--{k}", str(v)]
    return out


def jobs(tiers, seeds=(13, 21, 42), cpt_tokens=5_000_000, root="."):
    py = [sys.executable, "-m", "maveric.train"]
    J = []                                        # (phase, id, cmd)

    def vocab(m, K=8000, lam=0.5):
        return os.path.join(root, "vocab", m, f"tokens_K{K}" + ("" if lam == 0.5 else f"_lam{lam}") + ".json")

    def add_method(m, meth, seeds_, tasks=TASKS, prefix="MAIN", s1prefix="S1", extra=None, s1extra=None, tag=None):
        hf, ov = MODELS[m]
        name = tag or meth
        base = dict(model=hf, method=meth, grad_ckpt=True, **ov)
        if meth not in ("maveric",) and not (extra or {}).get("keep_reg"):
            base.update(beta=0, gamma=0)
        x = dict(extra or {}); x.pop("keep_reg", None); base.update(x)
        ext = meth in ("vx_random", "vx_mean", "vx_focus", "maveric")
        if ext:
            base.update(new_tokens=vocab(m, base.get("K", 8000), base.pop("lam", 0.5)), K=base.get("K", 8000))
            if meth == "maveric":
                for k, v in MAV.items(): base.setdefault(k, v)
            if meth == "vx_focus":
                base["focus_aux"] = os.path.join(root, "vocab", m, "focus_aux.kv")
        cpt = ext or meth == "lora_cpt"
        if (s1extra or {}).get("cpt_tokens") == 0:
            cpt = False
        match_from = base.pop("match_from", None)
        for s in seeds_:
            s1id = f"{s1prefix}-{m}-{name}-s{s}"
            if cpt:
                c = dict(base, exp_id=s1id, stage="1", seed=s, cpt_corpus=os.path.join(root, "data", "gu_cpt.txt"),
                         cpt_tokens="MATCH" if meth == "lora_cpt" else (s1extra or {}).get("cpt_tokens", cpt_tokens))
                if match_from:
                    c["match_from"] = match_from
                if meth == "lora_cpt" and (s1extra or {}).get("cpt_tokens") not in (None, "MATCH"):
                    c["cpt_tokens"] = s1extra["cpt_tokens"]          # fixed budget instead of text matching
                if c["cpt_tokens"] != "MATCH":   # token blocks depend only on the tokenizer and budget -> shared cache
                    tk = (os.path.basename(base["new_tokens"])[:-5] + ("-noB" if base.get("no_B") else "")) if ext else "base"
                    c["cpt_cache"] = os.path.join(root, "cache", f"{m}-{tk}-{c['cpt_tokens']}.pt")
                J.append(("S1b" if meth == "lora_cpt" else "S1a", s1id, py + _args(c)))
            for t in tasks:
                eid = f"{prefix}-{m}-{name}-{t}-s{s}"
                c = dict(base, exp_id=eid, stage="2", task=t, seed=s, **TASK_ARGS[t])
                if cpt: c["init_from"] = s1id
                J.append(("S2", eid, py + _args(c)))
            if meth in ("zero_shot",):                 # deterministic: one seed suffices
                break

    if "T1" in tiers:
        for m in ("qwen0.5b", "qwen1.5b"):
            for meth in ("zero_shot", "lora", "lora_cpt", "vx_random", "vx_mean", "maveric"):
                add_method(m, meth, seeds)
    if "T2" in tiers:
        for meth in ("zero_shot", "lora", "lora_cpt", "vx_random", "vx_mean", "maveric"):
            add_method("llama1b", meth, seeds)
        for meth in ("few_shot", "dora", "qlora", "adalora", "vx_focus"):
            add_method("qwen1.5b", meth, seeds if meth != "few_shot" else seeds[:1])
        for e, hf in ENCODERS.items():
            for t in TASKS:
                for s in seeds:
                    eid = f"ENC-{e}-{t}-s{s}"
                    J.append(("S2", eid, [sys.executable, os.path.join(root, "scripts", "encoder_baselines.py"), "--encoder", hf,
                                          "--task", t, "--seed", str(s), "--exp_id", eid, "--out", os.path.join(root, "runs"),
                                          "--max_train", str(TASK_ARGS[t].get("max_train", 0))]))
    if "D" in tiers:   # diagnostics on Qwen2.5-0.5B, seed 13 (added 4 Dec 2026 after seed-13 results)
        m = "qwen0.5b"
        # (1) does a 4x larger stage-1 budget close the gap to LoRA+CPT?
        for meth in ("maveric", "vx_mean"):
            add_method(m, meth, seeds[:1], prefix="SWEEP", s1prefix="S1-SWEEP",
                       s1extra=dict(cpt_tokens=20_000_000), tag=f"{meth}_cpt20000000")
        # (2) which MAVERIC-specific component helps or hurts? (each removes one part)
        for k, x in {"beta0": dict(beta=0.0), "gamma0": dict(gamma=0.0), "alpha1": dict(alpha=1.0)}.items():
            add_method(m, "maveric", seeds[:1], prefix="ABL", s1prefix="S1-ABL", extra=x, tag=f"maveric_{k}")
    if "M20" in tiers:  # main comparison at the 20M stage-1 budget (8 Dec 2026)
        for m, seeds_m in (("qwen0.5b", seeds), ("qwen1.5b", seeds[:1])):
            if m == "qwen0.5b":
                add_method(m, "lora", seeds_m)             # no stage 1; same runs as T1
            add_method(m, "lora_cpt", seeds_m, prefix="SWEEP", s1prefix="S1-SWEEP", tag="lora_cpt_cpt20000000",
                       s1extra=dict(cpt_tokens=20_000_000))
            for meth in ("maveric", "vx_mean"):
                add_method(m, meth, seeds_m, prefix="SWEEP", s1prefix="S1-SWEEP",
                           s1extra=dict(cpt_tokens=20_000_000), tag=f"{meth}_cpt20000000")
    if "D2" in tiers:  # fair comparison at the larger budget (Qwen2.5-0.5B), added 6 Dec 2026
        m = "qwen0.5b"
        # (a) equal text: LoRA+CPT reads exactly the 133,898 lines MAVERIC@20M read (~5.9 h stage 1)
        add_method(m, "lora_cpt", seeds[:1], prefix="SWEEP", s1prefix="S1-SWEEP", tag="lora_cpt_textmatch20M",
                   extra=dict(match_from=f"S1-SWEEP-{m}-maveric_cpt20000000-s{seeds[0]}"))
        # (b) equal tokens ~ equal GPU time: LoRA+CPT on 20M base-tokenizer tokens (~2.1 h)
        add_method(m, "lora_cpt", seeds[:1], prefix="SWEEP", s1prefix="S1-SWEEP", tag="lora_cpt_cpt20000000",
                   s1extra=dict(cpt_tokens=20_000_000))
        # (c) second seed at 20M for MAVERIC and mean initialisation
        for meth in ("maveric", "vx_mean"):
            add_method(m, meth, seeds[1:2], prefix="SWEEP", s1prefix="S1-SWEEP",
                       s1extra=dict(cpt_tokens=20_000_000), tag=f"{meth}_cpt20000000")
    if "T1b" in tiers:  # opt-in sensitivity: 4x larger stage-1 budget on the small model (seed 13)
        add_method("qwen0.5b", "maveric", seeds[:1], prefix="SWEEP", s1prefix="S1-SWEEP",
                   s1extra=dict(cpt_tokens=20_000_000), tag="maveric_cpt20000000")
    if "T3" in tiers:
        m = "qwen1.5b"
        abl = {"noB": dict(no_B=True), "noC": dict(lam=0.0), "alpha1": dict(alpha=1.0), "beta0": dict(beta=0.0)}
        for k, x in abl.items():
            add_method(m, "maveric", seeds, prefix="ABL", s1prefix="S1-ABL", extra=x, tag=f"maveric_{k}")
        add_method(m, "vx_random", seeds, prefix="ABL", s1prefix="S1-ABL", extra=dict(beta=1e-3, gamma=0.5, keep_reg=True), tag="maveric_randinit")
        add_method(m, "maveric", seeds, prefix="ABL", s1prefix="S1-ABL", s1extra=dict(cpt_tokens=0), tag="maveric_noCPT")
        for K in (2000, 4000, 16000):
            add_method(m, "maveric", seeds[:2], tasks=["headline", "qa"], prefix="SWEEP", s1prefix="S1-SWEEP", extra=dict(K=K), tag=f"maveric_K{K}")
        for al in (0.0, 0.25, 0.75):
            add_method(m, "maveric", seeds[:2], tasks=["headline", "qa"], prefix="SWEEP", s1prefix="S1-SWEEP", extra=dict(alpha=al), tag=f"maveric_alpha{al}")
        for r in (4, 8, 32):
            add_method(m, "maveric", seeds[:2], tasks=["headline", "qa"], prefix="SWEEP", s1prefix="S1-SWEEP", extra=dict(r=r), tag=f"maveric_r{r}")
        for ct in (2_500_000, 10_000_000):
            add_method(m, "maveric", seeds[:2], tasks=["headline", "qa"], prefix="SWEEP", s1prefix="S1-SWEEP", s1extra=dict(cpt_tokens=ct), tag=f"maveric_cpt{ct}")
    if "T4" in tiers:
        for m in ("smol1.7b", "llama3b", "gemma2b"):
            for meth in ("zero_shot", "lora", "lora_cpt", "vx_random", "vx_mean", "maveric"):
                add_method(m, meth, seeds)
    # de-duplicate, keep order
    seen, out = set(), []
    for ph, i, c in J:
        if i not in seen:
            seen.add(i); out.append((ph, i, c))
    return out


def vocab_models(tiers):
    ms = []
    if "T1" in tiers: ms += ["qwen0.5b", "qwen1.5b"]
    if "T2" in tiers: ms += ["llama1b", "qwen1.5b"]
    if "T3" in tiers: ms += ["qwen1.5b"]
    if "T4" in tiers: ms += ["smol1.7b", "llama3b", "gemma2b"]
    return list(dict.fromkeys(ms))
