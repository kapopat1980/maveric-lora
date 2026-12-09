"""Component C: morphology-aware utility selection (Eq. 6-10 of the manuscript).

U(t) = f(t)*dF(t) + lam * MB(t) - mu * Red(t, V_sel)

  f(t)   relative frequency of t in the SentencePiece-segmented Gujarati corpus
  dF(t)  tokens saved per occurrence = |tok_orig(t)| - 1
  MB(t)  f(t) * a(t), a(t) = fraction of occurrences whose left and right edges both
         fall on a word edge or a stem|suffix boundary (suffix inventory SUFFIXES)
  Red    f(t) * dF(t) * rho(t, V_sel), rho = share of t already covered by selected
         tokens (prefix/suffix containment, or containment of t inside a selected token)
All three terms are expressed in "expected base tokens per corpus token", so lam and
mu are dimensionless. Redundancy only grows as V_sel grows, so U is non-increasing
and lazy greedy selection is exact for this objective.
"""
from __future__ import annotations
import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import sentencepiece as spm
from .gujarati import SUFFIXES
from .candidates import Candidate, akshara_len


@dataclass
class Stats:
    count: Counter = field(default_factory=Counter)
    aligned: Counter = field(default_factory=Counter)
    inside: dict = field(default_factory=lambda: defaultdict(Counter))  # t -> Counter(super-piece)
    total: int = 0


def morph_boundaries(word: str) -> set[int]:
    b = {0, len(word)}
    for s in SUFFIXES:
        if " " in s:
            continue
        if word.endswith(s) and len(word) > len(s) + 1:
            b.add(len(word) - len(s))
    return b


def corpus_stats(sp_model: str, lines, cand_texts: set[str]) -> Stats:
    sp = spm.SentencePieceProcessor(model_file=sp_model)
    st = Stats()
    for line in lines:
        for word in line.split():
            pieces = sp.encode(word, out_type=str)
            bnd = morph_boundaries(word)
            pos = 0
            for p in pieces:
                surf = p.replace("▁", "")
                start, end = pos, pos + len(surf)
                key = (" " + surf) if p.startswith("▁") else surf
                st.total += 1
                if key in cand_texts:
                    st.count[key] += 1
                    if start in bnd and end in bnd:
                        st.aligned[key] += 1
                pos = end
    return st


def select(cands: list[Candidate], st: Stats, base_len, K: int, lam: float = 0.5, mu: float = 1.0):
    """Lazy-greedy selection of K tokens. base_len(text) -> #base-tokenizer tokens."""
    info = {}
    for c in cands:
        n = st.count.get(c.text, 0)
        if n == 0:
            continue
        f = n / max(st.total, 1)
        dF = max(base_len(c.text) - 1, 0)
        if dF == 0:
            continue
        a = st.aligned.get(c.text, 0) / n
        info[c.text] = dict(f=f, dF=dF, a=a, ak=c.aksharas)
    sel: list[str] = []
    sel_set: set[str] = set()

    # index for O(L^2) redundancy look-ups instead of O(|V_sel|)
    core_of = {t: t.strip() for t in info}
    by_core = defaultdict(list)
    for t, c in core_of.items():
        by_core[c].append(t)
    supers = defaultdict(set)              # core substring -> candidates containing it
    for t, c in core_of.items():
        for i in range(len(c)):
            for j in range(i + 1, len(c) + 1):
                if (i, j) != (0, len(c)) and c[i:j] in by_core:
                    supers[c[i:j]].add(t)
    sel_core: set[str] = set()

    def rho(t):
        core, r = core_of[t], 0.0
        akt = info[t]["ak"]
        for k in range(1, len(core)):
            for sc in (core[:k], core[k:]):
                if sc in sel_core:
                    r = max(r, akshara_len(sc) / akt)
        for s in supers.get(core, ()):
            if s in sel_set:
                r = max(r, min(1.0, info[s]["f"] / info[t]["f"]))
        return r

    def U(t, with_red=True):
        d = info[t]
        u = d["f"] * d["dF"] + lam * d["f"] * d["a"]
        return u - (mu * d["f"] * d["dF"] * rho(t) if with_red else 0.0)

    heap = [(-U(t, False), t, 0) for t in info]
    heapq.heapify(heap)
    trace = []
    while heap and len(sel) < K:
        neg_u, t, stamp = heapq.heappop(heap)
        if stamp == len(sel):          # score is current -> select
            sel.append(t); sel_set.add(t); sel_core.add(core_of[t])
            trace.append(dict(token=t, U=-neg_u, **info[t]))
        else:                          # stale -> recompute and push back
            heapq.heappush(heap, (-U(t), t, len(sel)))
    return sel, trace
