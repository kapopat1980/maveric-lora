"""Download and prepare Gujarati corpora (IndicCorp v2 gu, Sangraha gu) and split them into
D_cand / D_stat / D_CPT / D_held with document-level disjointness and 13-gram
decontamination against all task test sets (Section 5.1).
python scripts/prepare_data.py --out data
Requires Hugging Face Hub access; accept the dataset terms on the Hub first."""
import argparse, hashlib, json, os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datasets import load_dataset
from maveric.data import load_task

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data"); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--indiccorp", default="ai4bharat/IndicCorpV2"); ap.add_argument("--indiccorp_config", default="guj_Gujr")
ap.add_argument("--sangraha", default="ai4bharat/sangraha"); ap.add_argument("--sangraha_dir", default="verified/guj")
ap.add_argument("--max_docs", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = random.Random(a.seed)
GU = re.compile(r"[઀-૿]"); LAT = re.compile(r"[A-Za-z]")
def ok(line):
    g, l = len(GU.findall(line)), len(LAT.findall(line))
    return g > 0 and l <= 0.2 * (g + l)
def ngrams(s, n=13):
    w = s.split(); return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
test_ng = set()
for t in ("headline", "sentiment", "xnli", "qa"):
    data, _ = load_task(t, a.seed)
    for ex in data["test"]: test_ng |= ngrams(ex.prompt)
seen, docs = set(), []
srcs = [(a.indiccorp, dict(name=a.indiccorp_config)), (a.sangraha, dict(data_dir=a.sangraha_dir))]
for repo, kw in srcs:
    ds = load_dataset(repo, split="train", streaming=True, **kw)
    for i, x in enumerate(ds):
        text = x.get("text", "")
        h = hashlib.sha1(text.encode()).hexdigest()
        if h in seen: continue
        seen.add(h)
        lines = [l.strip() for l in text.split("\n") if ok(l.strip())]
        lines = [l for l in lines if not (ngrams(l) & test_ng)]
        if lines: docs.append(lines)
        if a.max_docs and len(docs) >= a.max_docs: break
rng.shuffle(docs)
splits = {"gu_held.txt": 50_000, "gu_stats_sample.txt": 2_000_000}
out = {k: open(os.path.join(a.out, k), "w", encoding="utf-8") for k in ("gu_held.txt", "gu_stats_sample.txt", "gu_cand.txt", "gu_cpt.txt")}
cnt = {k: 0 for k in out}; di = 0
for doc in docs:
    tgt = "gu_held.txt" if cnt["gu_held.txt"] < 50_000 else "gu_stats_sample.txt" if cnt["gu_stats_sample.txt"] < 2_000_000 else ("gu_cand.txt" if di % 2 == 0 else "gu_cpt.txt")
    di += 1
    for l in doc: out[tgt].write(l + "\n"); cnt[tgt] += 1
json.dump(dict(lines=cnt, docs=len(docs), sources=[s[0] for s in srcs]), open(os.path.join(a.out, "split_report.json"), "w"), indent=1)
print(cnt)
