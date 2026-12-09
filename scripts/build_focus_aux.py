"""Auxiliary static embeddings for the FOCUS-style baseline: word2vec over the Gujarati
sample segmented by the extended tokenizer (tokens keyed by id strings).
python scripts/build_focus_aux.py --model Qwen/Qwen2.5-1.5B --tokens vocab/qwen1.5b/tokens_K8000.json --corpus data/gu_stats_sample.txt --out vocab/qwen1.5b/focus_aux.kv"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from transformers import AutoTokenizer, AutoConfig
from gensim.models import Word2Vec
from maveric.tokenizer import MavericTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--corpus")
ap.add_argument("--out"); ap.add_argument("--max_lines", type=int, default=200000); ap.add_argument("--K", type=int, default=8000)
a = ap.parse_args()
mt = MavericTokenizer(AutoTokenizer.from_pretrained(a.model), json.load(open(a.tokens))["tokens"][: a.K],
                      V=AutoConfig.from_pretrained(a.model).vocab_size)   # same id offset as in training
sents = []
for i, l in enumerate(open(a.corpus, encoding="utf-8")):
    if i >= a.max_lines: break
    sents.append([str(t) for t in mt.encode(l.strip())])
m = Word2Vec(sents, vector_size=300, window=5, min_count=3, workers=os.cpu_count(), epochs=5, seed=13)
m.wv.save(a.out); print(len(m.wv.index_to_key), "vectors ->", a.out)
