"""Enumerate every experiment in configs/experiments.yaml, print or execute it.
python scripts/run_all.py --dry      # writes runs/commands.txt only
python scripts/run_all.py --only MAIN --run
Experiment-id grammar (used in manuscript placeholders):
  MAIN-<model>-<method>-<task>-s<seed>   ABL-<ablation>-<model>-<task>-s<seed>
  SWEEP-<param><value>-qwen1.5b-<task>-s<seed>   ENC-<encoder>-<task>-s<seed>   CEIL-qwen7b-lora-<task>-s<seed>"""
import argparse, os, subprocess, sys, yaml
C = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "experiments.yaml")))
CPT = 100_000_000

def cmd(eid, model, method, task, seed, **kw):
    c = [sys.executable, "-m", "maveric.train", "--exp_id", eid, "--model", C["models"].get(model, C["ceiling"].get(model, {})).get("hf", model),
         "--method", method, "--task", task, "--seed", str(seed)]
    K = kw.pop("K", 8000); lam = kw.pop("lam", 0.5)
    if method.startswith("vx_") or method == "maveric":
        c += ["--new_tokens", f"vocab/{model}/tokens_K{K}{'' if lam == 0.5 else f'_lam{lam}'}.json", "--K", str(K),
              "--cpt_corpus", "data/gu_cpt.txt"]
    if method == "lora_cpt":
        c += ["--cpt_corpus", "data/gu_cpt.txt"]; kw.setdefault("cpt_tokens", "MATCH")
    if method != "maveric":
        kw.setdefault("beta", 0); kw.setdefault("gamma", 0)
    for k, v in kw.items():
        if v is True: c.append(f"--{k}")
        elif v is not False: c += [f"--{k}", str(v)]
    return eid, c

def grid():
    S = C["seeds"]
    for m in C["models"]:
        for meth, cfg in C["methods"].items():
            if "models" in cfg and m not in cfg["models"]: continue
            kw = {k: v for k, v in cfg.items() if k not in ("models", "shots")}
            if kw.get("cpt_tokens") == "CPT_MATCHED": kw["cpt_tokens"] = "MATCH"
            for t in C["tasks"]:
                for s in S:
                    yield cmd(f"MAIN-{m}-{meth}-{t}-s{s}", m, meth, t, s, **dict(kw))
    for t in C["tasks"]:
        for s in S:
            yield cmd(f"CEIL-qwen7b-lora-{t}-s{s}", "qwen7b", "lora", t, s, r=16)
    for ab, kw in C["ablations"].items():
        for m in ("qwen1.5b", "llama1b"):
            for t in C["tasks"]:
                for s in S:
                    kw2 = dict(C["methods"]["maveric"]); kw2.update(kw); meth = kw2.pop("method", "maveric")
                    yield cmd(f"ABL-{ab}-{m}-{t}-s{s}", m, meth, t, s, **kw2)
    for p, vals in C["sweeps"].items():
        for v in vals:
            for t in ("headline", "qa"):
                for s in S[:3]:
                    kw2 = dict(C["methods"]["maveric"]); kw2[p] = v
                    yield cmd(f"SWEEP-{p}{v}-qwen1.5b-{t}-s{s}", "qwen1.5b", "maveric", t, s, **kw2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--run", action="store_true")
    ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    os.makedirs("runs", exist_ok=True); jobs = [(e, c) for e, c in grid() if e.startswith(a.only)]
    jobs.sort(key=lambda j: "-lora_cpt-" in j[0])  # lora_cpt reads the paired maveric run
    with open("runs/commands.txt", "w") as f:
        for e, c in jobs: f.write(" ".join(c) + "\n")
    print(f"{len(jobs)} experiments -> runs/commands.txt")
    if a.run:
        for e, c in jobs:
            if os.path.exists(f"runs/{e}/eval.json"): continue
            subprocess.run(c, check=False, env={**os.environ, "PYTHONPATH": "src"})
