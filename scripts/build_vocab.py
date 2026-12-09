"""Components A-C: audit -> grapheme-safe candidates -> morphology-aware selection.
python scripts/build_vocab.py --model Qwen/Qwen2.5-1.5B --corpus data/gu_train.txt \
       --sample data/gu_stats_sample.txt --K 2000 4000 8000 16000 --lam 0.5 --mu 1.0 --out vocab/qwen2.5-1.5b
Writes vocab/<model>/tokens_K{K}.json ({"tokens": [...], "trace": [...]}) and a
fertility report on the held-out audit corpus for every K."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from transformers import AutoTokenizer
from maveric.candidates import train_unigram, generate_candidates
from maveric.utility import corpus_stats, select
from maveric.tokenizer import MavericTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--corpus", required=True)
ap.add_argument("--sample", required=True); ap.add_argument("--heldout", default="data/gu_heldout.txt")
ap.add_argument("--K", type=int, nargs="+", default=[8000]); ap.add_argument("--lam", type=float, default=0.5)
ap.add_argument("--mu", type=float, default=1.0); ap.add_argument("--sp_vocab", type=int, default=32000)
ap.add_argument("--no_grapheme_filter", action="store_true"); ap.add_argument("--sp_model", default=None, help="reuse a trained Gujarati unigram model")
ap.add_argument("--input_sentence_size", type=int, default=2000000); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model)
sp_path = a.sp_model or os.path.join(a.out, "gu_unigram.model")
if not os.path.exists(sp_path):
    train_unigram(a.corpus, sp_path[:-6], a.sp_vocab, input_sentence_size=a.input_sentence_size)
base_single = {tok.convert_tokens_to_string([t]) for t in tok.get_vocab()}
cands = generate_candidates(sp_path, base_single, grapheme_filter=not a.no_grapheme_filter)
lines = open(a.sample, encoding="utf-8").read().splitlines()
st = corpus_stats(sp_path, lines, {c.text for c in cands})
blen = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])
held = open(a.heldout, encoding="utf-8").read().splitlines()
words = sum(len(l.split()) for l in held); base_n = sum(blen(l) for l in held)
report = dict(model=a.model, candidates=len(cands), base_fertility=base_n / words, by_K={})
for K in a.K:
    sel, trace = select(cands, st, blen, K, a.lam, a.mu)
    json.dump(dict(tokens=sel, trace=trace, lam=a.lam, mu=a.mu), open(os.path.join(a.out, f"tokens_K{K}" + ("" if a.lam == 0.5 else f"_lam{a.lam}") + ".json"), "w"), ensure_ascii=False)
    mt = MavericTokenizer(tok, sel, akshara_constrained=not a.no_grapheme_filter); n = sum(len(mt.encode(l)) for l in held)
    report["by_K"][K] = dict(selected=len(sel), fertility=n / words, reduction=1 - n / base_n)
json.dump(report, open(os.path.join(a.out, "fertility_report" + ("" if a.lam == 0.5 else f"_lam{a.lam}") + ".json"), "w"), indent=1)
print(json.dumps(report, indent=1))
