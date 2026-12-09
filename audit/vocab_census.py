"""Vocabulary census: how many base-vocabulary entries contain Gujarati / Devanagari
characters, and how many contain a letter immediately followed by a combining mark
(i.e. could ever represent an akshara with a matra/virama intact)."""
import base64, json, sys, regex
import sentencepiece as spm
LM = regex.compile(r"\p{L}\p{M}")
def census(pieces):
    out = {}
    for sc, lo, hi in [("gujarati", 0x0A80, 0x0AFF), ("devanagari", 0x0900, 0x097F)]:
        has = [p for p in pieces if any(lo <= ord(c) <= hi for c in p)]
        lm = [p for p in has if LM.search(p)]
        out[sc] = dict(tokens_with_script=len(has), with_letter_plus_mark=len(lm),
                       max_len_chars=max((len(p.strip()) for p in has), default=0))
    return out
def tik(path):
    ps = []
    for line in open(path, "rb"):
        if line.strip():
            b = base64.b64decode(line.split()[0])
            try: ps.append(b.decode("utf-8"))
            except UnicodeDecodeError: pass
    return ps
res = {}
res["llama3"] = census(tik(sys.argv[1])); res["qwen2"] = census(tik(sys.argv[2]))
sp = spm.SentencePieceProcessor(model_file=sys.argv[3])
res["gemma"] = census([sp.id_to_piece(i).replace("▁", "") for i in range(sp.get_piece_size())])
json.dump(res, open("results/vocab_census.json", "w"), indent=1); print(json.dumps(res, indent=1))
