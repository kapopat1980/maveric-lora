"""Evaluation: accuracy / macro-F1 (classification by verbaliser log-likelihood, batched),
EM / token-F1 (greedy generative QA), and efficiency measurements."""
from __future__ import annotations
import string, time, unicodedata
from collections import Counter
import torch
from sklearn.metrics import accuracy_score, f1_score

GU_PUNCT = set(string.punctuation) | {"।", "॥", "‘", "’", "“", "”", "–", "—"}


def normalize_answer(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(ch for ch in s if ch not in GU_PUNCT)
    return " ".join(s.split())


def em_f1(pred: str, golds: list[str]):
    p = normalize_answer(pred)
    em = max(float(p == normalize_answer(g)) for g in golds)
    f1 = 0.0
    for g in golds:
        pt, gt = p.split(), normalize_answer(g).split()
        common = Counter(pt) & Counter(gt); ns = sum(common.values())
        if ns:
            pr, rc = ns / len(pt), ns / len(gt); f1 = max(f1, 2 * pr * rc / (pr + rc))
    return em, f1


def left_pad(seqs, pad_id=0):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long); m = torch.zeros_like(x)
    for i, s in enumerate(seqs):
        x[i, L - len(s):] = torch.tensor(s); m[i, L - len(s):] = 1
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    return x, m, pos


def _forward_tail(model, x, m, pos, k):
    """Logits of the last k positions only (saves V x L memory)."""
    try:
        return model(input_ids=x, attention_mask=m, position_ids=pos, num_logits_to_keep=k).logits
    except TypeError:
        return model(input_ids=x, attention_mask=m, position_ids=pos).logits[:, -k:]


@torch.no_grad()
def score_verbalisers(model, prompts_ids, verb_ids, bs=16, max_len=2048):
    """Sum log-probability of each verbaliser after each prompt; returns N x C scores."""
    dev = next(model.parameters()).device
    C = len(verb_ids); vmax = max(len(v) for v in verb_ids)
    seqs, meta = [], []
    for i, p in enumerate(prompts_ids):
        for c, v in enumerate(verb_ids):
            s = (p + v)[-max_len:]; seqs.append(s); meta.append((i, c, len(v)))
    scores = torch.full((len(prompts_ids), C), float("-inf"))
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        x, m, pos = left_pad([seqs[j] for j in idx])
        lg = _forward_tail(model, x.to(dev), m.to(dev), pos.to(dev), vmax + 1).float()
        lp = torch.log_softmax(lg[:, :-1], -1)                   # predicts the last vmax tokens
        tgt = x[:, -vmax:].to(dev)
        tok_lp = lp.gather(-1, tgt[..., None])[..., 0]
        for r, j in enumerate(idx):
            i, c, n = meta[j]
            scores[i, c] = tok_lp[r, vmax - n:].sum().item()
    return scores


_NL_CACHE = {}


def newline_ids(base):
    """Ids of base-vocabulary tokens whose text contains a newline (new Gujarati tokens never do)."""
    key = id(base)
    if key not in _NL_CACHE:
        _NL_CACHE[key] = {i for i in range(len(base)) if "\n" in base.decode([i])}
    return _NL_CACHE[key]


@torch.no_grad()
def _generate(model, ids, eos, max_new=96, stop_ids=frozenset()):
    """Greedy decoding until EOS, a newline token, or max_new tokens (same cap for every method;
    96 tokens is ~11 Gujarati words even for the byte-level tokenizers)."""
    dev = next(model.parameters()).device
    inp = torch.tensor([ids], device=dev); out, past = [], None
    for _ in range(max_new):
        o = model(input_ids=inp, past_key_values=past, use_cache=True)
        past = o.past_key_values; nxt = int(o.logits[0, -1].argmax())
        if nxt == eos or nxt in stop_ids:
            break
        out.append(nxt); inp = torch.tensor([[nxt]], device=dev)
    return out


def evaluate_task(model, tok, enc, examples, verbs, task, shots=None, max_len=2048, bs=16):
    model.eval()
    base = tok.base if hasattr(tok, "base") else tok
    bos = [base.bos_token_id] if base.bos_token_id is not None else []
    prefix = "".join(s.prompt + s.target + "\n\n" for s in shots) if shots else ""
    if task != "qa":
        golds = [ex.label_id for ex in examples]
        S = score_verbalisers(model, [bos + enc(prefix + ex.prompt) for ex in examples], [enc(" " + v) for v in verbs], bs, max_len)
        preds = S.argmax(1).tolist()
        return dict(accuracy=accuracy_score(golds, preds), macro_f1=f1_score(golds, preds, average="macro"),
                    n=len(golds), preds=preds, golds=golds)
    ems, f1s, outs = [], [], []
    nl = newline_ids(base)
    for ex in examples:
        ids = (bos + enc(prefix + ex.prompt))[-max_len:]
        text = tok.decode(_generate(model, ids, base.eos_token_id, stop_ids=nl)).split("\n")[0].strip()
        em, f1 = em_f1(text, ex.meta["answers"]); ems.append(em); f1s.append(f1); outs.append(text)
    return dict(em=sum(ems) / len(ems), f1=sum(f1s) / len(f1s), n=len(ems), per_item_em=ems, per_item_f1=f1s, preds=outs)


@torch.no_grad()
def efficiency(model, enc, examples, gen_tokens=32, max_len=2048):
    """Mean input length (tokens), tokenisation time, prefill latency, decode throughput, peak VRAM."""
    dev = next(model.parameters()).device
    lens, tokt, pre, dec = [], [], [], []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    for ex in examples:
        t0 = time.perf_counter(); ids = enc(ex.prompt)[-max_len:]; tokt.append(time.perf_counter() - t0); lens.append(len(ids))
        x = torch.tensor([ids], device=dev)
        t0 = time.perf_counter(); o = model(input_ids=x, use_cache=True)
        if dev.type == "cuda": torch.cuda.synchronize()
        pre.append(time.perf_counter() - t0)
        past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        t0 = time.perf_counter()
        for _ in range(gen_tokens):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True); past = o.past_key_values
            nxt = o.logits[:, -1:].argmax(-1)
        if dev.type == "cuda": torch.cuda.synchronize()
        dec.append(gen_tokens / (time.perf_counter() - t0))
    r = dict(mean_input_tokens=sum(lens) / len(lens), tokenize_ms=1000 * sum(tokt) / len(tokt),
             prefill_latency_ms=1000 * sum(pre) / len(pre), decode_tokens_per_s=sum(dec) / len(dec))
    if dev.type == "cuda":
        r["peak_vram_gb_infer"] = torch.cuda.max_memory_allocated() / 2**30
    return r
