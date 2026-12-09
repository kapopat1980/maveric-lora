"""Error analysis by category and by input length; selects qualitative QA examples
deterministically (Table 13). Categories: agglutinative, code-mixed, numerals, named entities."""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from maveric.data import load_task
from maveric.gujarati import SUFFIXES
from maveric.tokenizer import akshara_cuts
LAT, NUM = re.compile(r"[A-Za-z]{2,}"), re.compile(r"[0-9૦-૯]")
def cats(text, ner=None):
    c = set()
    for w in text.split():
        if any(w.endswith(s) and len(akshara_cuts(w[:-len(s)])) > 2 for s in SUFFIXES if " " not in s): c.add("agglutinative"); break
    if LAT.search(text): c.add("code-mixed")
    if NUM.search(text): c.add("numerals")
    if ner and ner(text): c.add("named-entity")
    return c
def run(model="qwen1.5b", task="qa", seed=13, ner=None):
    data, _ = load_task(task, seed); test = data["test"]
    A = json.load(open(f"runs/MAIN-{model}-lora-{task}-s{seed}/eval.json")); B = json.load(open(f"runs/MAIN-{model}-maveric-{task}-s{seed}/eval.json"))
    key = "per_item_f1" if task == "qa" else None
    sa = A[key] if key else [int(p == g) for p, g in zip(A["preds"], A["golds"])]
    sb = B[key] if key else [int(p == g) for p, g in zip(B["preds"], B["golds"])]
    out, qual = {}, {}
    for i, ex in enumerate(test):
        for c in cats(ex.prompt, ner) or {"other"}:
            out.setdefault(c, [[], []]); out[c][0].append(sa[i]); out[c][1].append(sb[i])
            if task == "qa" and c not in qual and abs(sa[i] - sb[i]) > 0.5:
                qual[c] = dict(q=ex.prompt.split("\n")[1], gold=ex.meta["answers"][0], lora=A["preds"][i], mav=B["preds"][i], cat=c)
    res = {c: dict(n=len(v[0]), lora=float(np.mean(v[0])), maveric=float(np.mean(v[1]))) for c, v in out.items()}
    json.dump(dict(categories=res, qualitative=qual), open(f"results/ERR-{model}-{task}.json", "w"), indent=1, ensure_ascii=False)
    return res
if __name__ == "__main__":
    print(run(*sys.argv[1:3]) if len(sys.argv) > 2 else run())
