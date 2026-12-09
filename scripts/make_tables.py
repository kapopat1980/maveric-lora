"""Aggregate runs/* into manuscript tables and significance tests.
Outputs results/tables/main.csv, significance.csv, friedman.json and
results/placeholder_values.json mapping every [[RESULT_PENDING: id]] used in the
manuscript to its computed value, so the .docx can be filled mechanically
(used for the original full grid)."""
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from maveric import stats

PRIMARY = {"headline": "accuracy", "sentiment": "accuracy", "xnli": "accuracy", "qa": "f1"}
runs = {}
for f in glob.glob("runs/*/eval.json"):
    eid = f.split(os.sep)[-2]; r = json.load(open(f))
    task = eid.split("-")[-2] if "-" in eid else ""
    if r.get("protocol") != {"qa": 3}.get(task, 2):
        continue                                   # superseded protocol-v1 results are kept on disk but not reported
    runs[eid] = r
    eff = f.replace("eval.json", "efficiency.json")
    if os.path.exists(eff): runs[eid]["_eff"] = json.load(open(eff))
pat = re.compile(r"(MAIN|CEIL|ABL-[^-]+|ENC)-(.+?)-(\w+)-(headline|sentiment|xnli|qa)-s(\d+)$")
rows, per_item = [], defaultdict(list)
for eid, r in runs.items():
    m = re.match(r"MAIN-([^-]+)-([^-]+)-([^-]+)-s(\d+)$", eid)
    if not m: continue
    model, meth, task, seed = m.groups(); met = PRIMARY[task]
    rows.append(dict(model=model, method=meth, task=task, seed=int(seed), score=r[met],
                     macro_f1=r.get("macro_f1"), em=r.get("em"), **{k: v for k, v in r.get("_eff", {}).items() if not isinstance(v, (list, dict))}))
    items = r.get("per_item_f1") or [int(p == g) for p, g in zip(r.get("preds", []), r.get("golds", []))]
    per_item[(model, meth, task)].append(items)
os.makedirs("results/tables", exist_ok=True); os.makedirs("results/figures", exist_ok=True)
if not rows:
    print("no runs found"); sys.exit(0)
df = pd.DataFrame(rows); df.to_csv("results/tables/all_runs.csv", index=False)
agg = df.groupby(["model", "method", "task"])["score"].agg(["mean", "std", "count"]).reset_index()
agg.to_csv("results/tables/main.csv", index=False)
sig = []
for (model, task), g in df.groupby(["model", "task"]):
    if "maveric" not in set(g.method): continue
    a_items = np.concatenate(per_item[(model, "maveric", task)])
    for b in sorted(set(g.method) - {"maveric"}):
        b_items = np.concatenate(per_item[(model, b, task)]) if per_item[(model, b, task)] else None
        if b_items is None or len(b_items) != len(a_items): continue
        d, lo, hi, _ = stats.paired_bootstrap_ci(a_items, b_items)
        sa = g[g.method == "maveric"].sort_values("seed").score.values; sb = g[g.method == b].sort_values("seed").score.values
        _, p = stats.wilcoxon(a_items, b_items)
        sig.append(dict(model=model, task=task, baseline=b, delta=d, ci_lo=lo, ci_hi=hi, p_wilcoxon=p,
                        cohens_dz=stats.cohens_dz(sa, sb) if len(sa) == len(sb) > 1 else np.nan))
sg = pd.DataFrame(sig)
if len(sg):
    sg["p_holm"] = stats.holm(sg.p_wilcoxon.values); sg.to_csv("results/tables/significance.csv", index=False)
piv = agg.pivot_table(index=["model", "task"], columns="method", values="mean").dropna(axis=1)
if piv.shape[0] >= 2 and piv.shape[1] >= 3:
    chi2, p, ranks, cd = stats.friedman_nemenyi(piv.values)
    json.dump(dict(methods=list(piv.columns), chi2=chi2, p=p, ranks=ranks.tolist(), cd=cd, N=piv.shape[0]),
              open("results/tables/friedman.json", "w"), indent=1)
    stats.cd_diagram(list(piv.columns), ranks, cd, "results/figures/fig7_cd_diagram.png")
vals = {f"MAIN-{r.model}-{r.method}-{r.task}": f"{100*r['mean']:.2f} ± {100*(r['std'] if r['std']==r['std'] else 0):.2f}" for _, r in agg.iterrows()}
json.dump(vals, open("results/placeholder_values.json", "w"), indent=1)
print(agg.to_string())
