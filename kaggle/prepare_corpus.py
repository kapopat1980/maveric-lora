"""Kaggle-sized Gujarati corpus from Sangraha (ai4bharat/sangraha, verified/guj, CC BY 4.0).
Downloads --files parquet shards (~370 MB each), keeps lines with Gujarati text (<=20%
Latin letters), removes exact duplicate documents and any line sharing a 13-gram with a
task test item, and writes document-disjoint splits:
  data/gu_held.txt (audit), data/gu_stats_sample.txt (utility statistics),
  data/gu_cand.txt (unigram training), data/gu_cpt.txt (stage-1 text)."""
import argparse, hashlib, json, os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from maveric.data import load_task

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data"); ap.add_argument("--files", type=int, default=2); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--held", type=int, default=20000); ap.add_argument("--stats", type=int, default=300000)
ap.add_argument("--cand", type=int, default=1000000); ap.add_argument("--cpt", type=int, default=600000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = random.Random(a.seed)
GU, LAT = re.compile(r"[઀-૿]"), re.compile(r"[A-Za-z]")
def ok(l):
    g, t = len(GU.findall(l)), len(LAT.findall(l)); return len(l.split()) >= 3 and g > 0 and t <= 0.2 * (g + t)
def ngrams(s, n=13):
    w = s.split(); return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}
test_ng = set()
for t in ("headline", "sentiment", "xnli", "qa"):
    d, _ = load_task(t, a.seed)
    for ex in d["test"]: test_ng |= ngrams(ex.prompt)
print("test 13-grams:", len(test_ng))
docs, seen, removed = [], set(), 0
for i in range(a.files):
    path = hf_hub_download("ai4bharat/sangraha", f"verified/guj/data-{i}.parquet", repo_type="dataset")
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=2000):
        for text in batch.column("text").to_pylist():
            h = hashlib.sha1(text.encode()).hexdigest()
            if h in seen: continue
            seen.add(h); lines = []
            for l in text.split("\n"):
                l = " ".join(l.split())
                if not ok(l): continue
                if ngrams(l) & test_ng: removed += 1; continue
                lines.append(l)
            if lines: docs.append(lines)
    print(f"shard {i}: {len(docs)} docs")
rng.shuffle(docs)
targets = [("gu_held.txt", a.held), ("gu_stats_sample.txt", a.stats), ("gu_cpt.txt", a.cpt), ("gu_cand.txt", a.cand)]
fh = {n: open(os.path.join(a.out, n), "w", encoding="utf-8") for n, _ in targets}; cnt = {n: 0 for n, _ in targets}; ti = 0
for doc in docs:
    while ti < len(targets) and cnt[targets[ti][0]] >= targets[ti][1]: ti += 1
    if ti == len(targets): break
    n = targets[ti][0]
    for l in doc: fh[n].write(l + "\n"); cnt[n] += 1
for f in fh.values(): f.close()
rep = dict(source="ai4bharat/sangraha verified/guj", shards=a.files, docs=len(docs), lines=cnt, decontaminated_lines=removed)
json.dump(rep, open(os.path.join(a.out, "split_report.json"), "w"), indent=1); print(rep)
