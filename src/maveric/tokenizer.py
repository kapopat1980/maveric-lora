"""MAVERIC tokenizer: base tokenizer + K selected Gujarati tokens, applied by an
akshara-constrained Viterbi segmentation (components B' and C at inference time).

Text is split into Gujarati runs and other runs. Other runs go to the base tokenizer
unchanged. Each Gujarati word is segmented over cut points that lie only on akshara
boundaries, minimising the number of emitted tokens:
  cost(new token)            = 1
  cost(fallback span [i, j)) = |tok_orig(span)|  (contiguous fallback spans are merged)
so no new token can ever split an akshara, and the extension can only reduce length
relative to the base tokenizer on any word (the all-fallback path is always feasible).
New ids are V_orig .. V_orig+K-1.
"""
from __future__ import annotations
import json, os
from functools import lru_cache
import regex
from .gujarati import AKSHARA

GU_RUN = regex.compile(r"( ?[઀-૿‌‍]+)")


def akshara_cuts(word: str) -> list[int]:
    cuts, i = [0], 0
    while i < len(word):
        m = AKSHARA.match(word, i)
        i = m.end() if m and m.end() > i else i + 1
        cuts.append(i)
    return cuts


class MavericTokenizer:
    def __init__(self, base, new_tokens: list[str], max_piece_aksharas: int = 12, akshara_constrained: bool = True, V: int | None = None):
        self.base = base                     # a Hugging Face tokenizer
        # New ids start after the model's embedding rows, which can exceed len(tokenizer)
        # (e.g. Qwen2.5 pads 151,665 tokens to 151,936 rows).
        self.V = V if V is not None else len(base)
        assert self.V >= len(base), (self.V, len(base))
        self.new_tokens = list(new_tokens)
        self.new_id = {t: self.V + i for i, t in enumerate(self.new_tokens)}
        self.max_ak = max_piece_aksharas
        self.constrained = akshara_constrained  # False = ablation of component B
        self._base_len = lru_cache(maxsize=1 << 20)(self._base_len_uncached)

    # ---- helpers -------------------------------------------------------------------
    def __len__(self):
        return self.V + len(self.new_tokens)

    def _base_ids(self, text: str) -> list[int]:
        return self.base(text, add_special_tokens=False)["input_ids"]

    def _base_len_uncached(self, text: str) -> int:
        return len(self._base_ids(text))

    def _segment_word(self, word: str) -> list[int]:
        """word may start with a single space (word-initial marker)."""
        lead = " " if word.startswith(" ") else ""
        core = word[len(lead):]
        cuts = akshara_cuts(core) if self.constrained else list(range(len(core) + 1))
        n = len(cuts) - 1
        INF = float("inf")
        best = [INF] * (n + 1); back = [None] * (n + 1); best[0] = 0
        for j in range(1, n + 1):
            for i in range(max(0, j - self.max_ak), j):
                if best[i] == INF:
                    continue
                piece = core[cuts[i]:cuts[j]]
                pfx = lead if i == 0 else ""
                tok = pfx + piece
                if tok in self.new_id:
                    c, kind = 1, "new"
                else:
                    c, kind = self._base_len(tok), "fb"
                if best[i] + c < best[j]:
                    best[j], back[j] = best[i] + c, (i, kind)
        segs, j = [], n
        while j > 0:
            i, kind = back[j]
            segs.append((i, j, kind)); j = i
        segs.reverse()
        ids, fb_start = [], None
        for i, j, kind in segs + [(n, n, "end")]:
            if kind == "fb":
                fb_start = i if fb_start is None else fb_start
                continue
            if fb_start is not None:   # flush merged fallback span
                text = (lead if fb_start == 0 else "") + core[cuts[fb_start]:cuts[i]]
                ids += self._base_ids(text); fb_start = None
            if kind == "new":
                ids.append(self.new_id[(lead if i == 0 else "") + core[cuts[i]:cuts[j]]])
        return ids

    # ---- public API ------------------------------------------------------------------
    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids = [self.base.bos_token_id] if add_bos and self.base.bos_token_id is not None else []
        for part in GU_RUN.split(text):
            if not part:
                continue
            if GU_RUN.fullmatch(part):
                ids += self._segment_word(part)
            else:
                ids += self._base_ids(part)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out, buf = [], []
        for i in ids:
            if i >= self.V:
                if buf:
                    out.append(self.base.decode(buf, skip_special_tokens=skip_special_tokens)); buf = []
                out.append(self.new_tokens[i - self.V])
            else:
                buf.append(i)
        if buf:
            out.append(self.base.decode(buf, skip_special_tokens=skip_special_tokens))
        return "".join(out)

    def base_tokenization_of(self, token: str) -> list[int]:
        """tok_orig(t) used by CSAI."""
        return self._base_ids(token)

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.base.save_pretrained(os.path.join(path, "base"))
        json.dump(dict(new_tokens=self.new_tokens, V=self.V, max_ak=self.max_ak, constrained=self.constrained),
                  open(os.path.join(path, "maveric_tokens.json"), "w"), ensure_ascii=False, indent=0)

    @classmethod
    def load(cls, path: str):
        from transformers import AutoTokenizer
        meta = json.load(open(os.path.join(path, "maveric_tokens.json")))
        return cls(AutoTokenizer.from_pretrained(os.path.join(path, "base")), meta["new_tokens"], meta["max_ak"], meta.get("constrained", True), meta.get("V"))
