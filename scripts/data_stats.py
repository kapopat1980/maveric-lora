"""Dataset statistics for Table 5 (DATA-stats-*): examples per split, label distribution,
mean words per example. Tries every task and reports all failures at once."""
import json, os, sys, traceback
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from maveric.data import load_task
res, errors = {}, {}
for t in ("headline", "sentiment", "xnli", "qa"):
    try:
        data, verbs = load_task(t)
        res[t] = {s: dict(n=len(v), mean_words=sum(len((e.prompt + e.target).split()) for e in v) / max(1, len(v)),
                          labels=dict(Counter(verbs[e.label_id] for e in v)) if verbs else None) for s, v in data.items()}
        print(f"[ok] {t}: " + ", ".join(f"{s}={v['n']}" for s, v in res[t].items()), file=sys.stderr)
    except Exception as e:
        errors[t] = f"{type(e).__name__}: {e}"
        print(f"[FAILED] {t}: {errors[t]}\n{traceback.format_exc()[-1500:]}", file=sys.stderr)
if os.path.exists("data/split_report.json"):
    res["corpora"] = json.load(open("data/split_report.json"))
os.makedirs("results", exist_ok=True)
json.dump(dict(res, errors=errors), open("results/data_stats.json", "w"), indent=1, ensure_ascii=False)
sys.exit(1 if errors else 0)
