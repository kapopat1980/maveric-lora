"""Component A: Tokenizer Fertility Audit.

Usage (full study, needs HF access):
  python audit/fertility_audit.py --corpus data/heldout_gu.txt --hf Qwen/Qwen2.5-0.5B meta-llama/Llama-3.2-1B ...
Usage (offline pilot, local tokenizer files):
  python audit/fertility_audit.py --corpus pilot.txt --tiktoken llama3=path/tokenizer.model:llama3 \
       --tiktoken qwen2=path/qwen.tiktoken:qwen2 --spm gemma=path/tokenizer.model --out results/audit.json

Metrics (per tokenizer, Section 3 / Eq. 1-4):
  fertility  F = #tokens / #whitespace words
  CPT        = #characters / #tokens
  BFR        = fraction of tokens that are byte-fallback or not a complete UTF-8 string
  GSR        = fraction of multi-codepoint aksharas crossed by >=1 token boundary
"""
from __future__ import annotations
import argparse, base64, json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from maveric.gujarati import akshara_spans, to_devanagari
import regex


def _span_view(text):
    """Map Devanagari to Gujarati code points (inverse of D, length-preserving) so that
    the same akshara grammar locates conjunct/matra clusters in both scripts."""
    return ''.join(chr(ord(c) + 0x180) if 0x0900 <= ord(c) <= 0x097F else c for c in text)

PATTERNS = {
    # pre-tokenisation regexes published with the respective tokenizers
    "llama3": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen2": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}
# Grapheme-safe pre-tokenisation repair (component B'): letters may be followed
# by combining marks (\p{M}: matras, virama, nukta, anusvara), so no regex chunk
# boundary can fall inside an akshara. Used for the extended tokenizer.
for _k in list(PATTERNS):
    PATTERNS[_k + "_markfix"] = PATTERNS[_k].replace(r"\p{L}+", r"[\p{L}\p{M}]+").replace(
        r"[^\r\n\p{L}\p{N}]?", r"[^\r\n\p{L}\p{M}\p{N}]?").replace(r"[^\s\p{L}\p{N}]+", r"[^\s\p{L}\p{M}\p{N}]+")


class Tok:
    """Uniform interface: encode(text) -> list of (piece_bytes, is_byte_fallback)."""
    name: str

    def pieces(self, text):
        raise NotImplementedError


class TiktokenTok(Tok):
    def __init__(self, name, path, pattern):
        import tiktoken
        ranks = {}
        with open(path, "rb") as f:
            for line in f:
                if line.strip():
                    b, r = line.split()
                    ranks[base64.b64decode(b)] = int(r)
        self.enc = tiktoken.Encoding(name=name, pat_str=PATTERNS[pattern], mergeable_ranks=ranks, special_tokens={})
        self.name, self.vocab, self.pattern = name, len(ranks), pattern

    def pieces(self, text):
        out = []
        for i in self.enc.encode_ordinary(text):
            b = self.enc.decode_single_token_bytes(i)
            try:
                b.decode("utf-8"); partial = False
            except UnicodeDecodeError:
                partial = True
            out.append((b, partial))
        return out


class SpmTok(Tok):
    def __init__(self, name, path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=path)
        self.name, self.vocab = name, self.sp.get_piece_size()

    def pieces(self, text):
        out = []
        for i in self.sp.encode(text):
            p = self.sp.id_to_piece(i)
            if self.sp.is_byte(i):
                out.append((bytes([int(p[3:5], 16)]), True))
            else:
                out.append((p.replace("▁", " ").encode("utf-8"), False))
        return out


class HFTok(Tok):
    """Hugging Face tokenizer; token -> exact bytes (byte-level BPE via the GPT-2 byte map,
    SentencePiece byte-fallback pieces <0xNN>, otherwise UTF-8 of the piece)."""
    def __init__(self, name):
        from transformers import AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(name)
        self.name, self.vocab = name, len(self.t)
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs, n = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        self.byte_dec = {chr(c): b for b, c in zip(bs, cs)}
        pre = str(self.t.backend_tokenizer.pre_tokenizer) + str(self.t.backend_tokenizer.decoder)
        self.bytelevel = "ByteLevel" in pre

    def _bytes(self, piece):
        if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
            return bytes([int(piece[3:5], 16)]), True
        if self.bytelevel and all(ch in self.byte_dec for ch in piece):
            b = bytes(self.byte_dec[ch] for ch in piece)
        else:
            b = piece.replace("\u2581", " ").encode("utf-8")
        try:
            b.decode("utf-8"); return b, False
        except UnicodeDecodeError:
            return b, True

    def pieces(self, text):
        ids = self.t(text, add_special_tokens=False)["input_ids"]
        out = [self._bytes(p) for p in self.t.convert_ids_to_tokens(ids)]
        if out and not text.startswith(" ") and out[0][0].startswith(b" "):   # SentencePiece dummy prefix
            out[0] = (out[0][0][1:], out[0][1])
            if not out[0][0]:
                out = out[1:]
        return out


def boundaries(text, pieces):
    """Character offsets at which token boundaries fall (byte pieces mapped to chars)."""
    data = text.encode("utf-8")
    # byte offset -> char offset
    b2c, c = {}, 0
    for i, ch in enumerate(text):
        b2c[c] = i
        c += len(ch.encode("utf-8"))
    b2c[c] = len(text)
    cuts, pos = set(), 0
    for b, _ in pieces:
        pos += len(b)
        if pos in b2c:
            cuts.add(b2c[pos])
        else:  # boundary falls inside a character
            cuts.add(-1)  # sentinel; character split counted via BFR
            # approximate char index for grapheme check
            k = max(x for x in b2c if x <= pos)
            cuts.add(b2c[k] + 0.5)
    return cuts, pos == len(data)


def audit(tok: Tok, lines):
    n_tok = n_words = n_chars = n_bfr = n_aks = n_aks_split = n_pre_split = 0
    pat = regex.compile(PATTERNS[tok.pattern]) if getattr(tok, "pattern", None) else None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        ps = tok.pieces(line)
        n_tok += len(ps); n_words += len(line.split()); n_chars += len(line)
        n_bfr += sum(1 for _, p in ps if p)
        cuts, _ = boundaries(line, ps)
        for s, e in akshara_spans(_span_view(line)):
            n_aks += 1
            if any(s < c < e for c in cuts if c != -1):
                n_aks_split += 1
            if pat is not None and any(s < m.start() < e for m in pat.finditer(line)):
                n_pre_split += 1
    return dict(tokenizer=tok.name, vocab=tok.vocab, tokens=n_tok, words=n_words, chars=n_chars,
                fertility=n_tok / n_words, chars_per_token=n_chars / n_tok,
                byte_fallback_rate=n_bfr / n_tok, akshara_split_rate=n_aks_split / max(n_aks, 1),
                pretok_akshara_split_rate=(n_pre_split / max(n_aks, 1)) if pat is not None else None,
                aksharas=n_aks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True, help="name=path pairs or plain paths")
    ap.add_argument("--hf", nargs="*", default=[])
    ap.add_argument("--tiktoken", nargs="*", default=[], help="name=path:pattern")
    ap.add_argument("--spm", nargs="*", default=[], help="name=path")
    ap.add_argument("--devanagari", action="store_true", help="also audit D(corpus)")
    ap.add_argument("--out", default="results/audit.json")
    a = ap.parse_args()
    toks = [HFTok(n) for n in a.hf]
    for spec in a.tiktoken:
        n, rest = spec.split("=", 1); p, pat = rest.rsplit(":", 1); toks.append(TiktokenTok(n, p, pat))
    for spec in a.spm:
        n, p = spec.split("=", 1); toks.append(SpmTok(n, p))
    corpora = {}
    for spec in a.corpus:
        n, p = spec.split("=", 1) if "=" in spec else (os.path.basename(spec), spec)
        corpora[n] = open(p, encoding="utf-8").read().splitlines()
        if a.devanagari and n.startswith("gu"):
            corpora[n + "->D(dev)"] = [to_devanagari(l) for l in corpora[n]]
    res = [dict(corpus=cn, **audit(t, lines)) for cn, lines in corpora.items() for t in toks]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    for r in res:
        print(f"{r['corpus']:<14}{r['tokenizer']:<10} F={r['fertility']:.2f} CPT={r['chars_per_token']:.2f} "
              f"BFR={r['byte_fallback_rate']:.3f} ASR={r['akshara_split_rate']:.3f} preASR={r['pretok_akshara_split_rate']} aks={r['aksharas']} (tok={r['tokens']}, words={r['words']})")


if __name__ == "__main__":
    main()
