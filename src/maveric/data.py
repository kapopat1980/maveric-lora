"""Task loading and instruction formatting for the Gujarati benchmarks.

Sources (Hugging Face Hub, checked 29 Nov 2026):
  headline  ai4bharat/indic_glue, config inltkh.gu (parquet; 5,269 / 659 / 659)
  sentiment ai4bharat/IndicSentiment, data/validation/gu.json + data/test/gu.json
  xnli      Divyanshu/indicxnli, forward/{train,dev,test}/xnli_gu.json
  qa        ai4bharat/IndicQA, data/indicqa.gu.json (CC BY 4.0, not gated)
JSON files are read with a tolerant parser (JSON array, JSON lines, or SQuAD-style
{"data": [...]}) because the repositories do not publish a schema.
"""
from __future__ import annotations
import hashlib, json, random
from dataclasses import dataclass

PROMPTS = {
    "cls": "નીચેના લખાણનો વર્ગ જણાવો.\nલખાણ: {text}\nવર્ગ:",
    "nli": "આધાર: {premise}\nપરિકલ્પના: {hypothesis}\nસંબંધ (અનુસરણ/તટસ્થ/વિરોધાભાસ):",
    "qa": "સંદર્ભ: {context}\nપ્રશ્ન: {question}\nજવાબ:",
}
NLI_VERBALISERS = ["અનુસરણ", "તટસ્થ", "વિરોધાભાસ"]  # entailment, neutral, contradiction
NLI_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}


@dataclass
class Example:
    prompt: str
    target: str
    label_id: int | None = None
    meta: dict | None = None


def _hub_json(repo: str, path: str):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id=repo, filename=path, repo_type="dataset")
    raw = open(p, encoding="utf-8").read().strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:                      # JSON lines
        obj = [json.loads(l) for l in raw.splitlines() if l.strip()]
    return _rows_from_obj(obj)


def _unwrap(rows):
    """Rows like {"train": {...fields...}} (one key wrapping the record) -> the inner record."""
    if isinstance(rows, list) and rows and all(isinstance(r, dict) and len(r) == 1 and isinstance(next(iter(r.values())), dict) for r in rows[:50]):
        return [next(iter(r.values())) for r in rows]
    return rows


def _rows_from_obj(obj):
    return _unwrap(_rows_from_obj0(obj))


def _rows_from_obj0(obj):
    """Accept a list of rows, {"data": [...]}, or column-oriented JSON
    ({"col": {"0": v, ...}} or {"col": [v, ...]}, as written by pandas.to_json)."""
    if isinstance(obj, dict):
        for k in ("data", "rows", "examples"):
            if k in obj and isinstance(obj[k], list):
                return obj[k]
        vals = list(obj.values())
        if vals and all(isinstance(v, dict) for v in vals):
            keys = list(vals[0].keys())
            if len(keys) > 1 and all(set(v.keys()) == set(keys) for v in vals):
                return [{c: obj[c][k] for c in obj} for k in keys]
        if vals and all(isinstance(v, list) for v in vals) and len({len(v) for v in vals}) == 1:
            return [dict(zip(obj.keys(), r)) for r in zip(*vals)]
        return [obj]
    return obj


def _describe(rows, n=2):
    """Short structural description used in error messages."""
    if not isinstance(rows, list):
        return f"type={type(rows).__name__}"
    head = rows[:n]
    return f"{len(rows)} rows; first row keys/types: " + "; ".join(
        str({k: type(v).__name__ for k, v in r.items()}) if isinstance(r, dict) else type(r).__name__ for r in head)


def _parquet_rows(repo: str, config: str, split: str):
    """Rows from the Hub's automatic Parquet conversion (/api/datasets/<repo>/parquet/<config>/<split>/0.parquet)."""
    import io, os, requests, pyarrow.parquet as pq
    hdr = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    rows, i = [], 0
    while True:
        r = requests.get(f"https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}/{i}.parquet", headers=hdr, timeout=120)
        if r.status_code != 200:
            break
        rows += pq.read_table(io.BytesIO(r.content)).to_pylist(); i += 1
    if not rows:
        raise FileNotFoundError(f"no parquet conversion for {repo}/{config}/{split}")
    return rows


def _first(d: dict, *keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
        for kk in d:                                   # case-insensitive fallback
            if kk.lower() == k.lower() and d[kk] is not None:
                return d[kk]
    raise KeyError(f"none of {keys} in {list(d)[:10]}")


def _get(d: dict, *keys):
    """Like _first but returns None when no key has a usable (non-empty) value."""
    for k in keys:
        for kk in d:
            if kk.lower() == k.lower():
                v = d[kk]
                if v is not None and not (isinstance(v, float) and v != v) and str(v).strip() != "":
                    return v
    return None


def _qa_rows(items):
    rows = []
    for art in items:
        if not isinstance(art, dict):
            continue
        paras = art.get("paragraphs", [art]) or []
        for para in paras:
            ctx = _get(para, "context")
            if ctx is None:
                continue
            qas = para.get("qas", [para]) or []
            for qa in qas:
                q = _get(qa, "question")
                if q is None:
                    continue
                ans = qa.get("answers", []) or []
                if isinstance(ans, dict):              # {"text": [...], "answer_start": [...]}
                    texts = list(ans.get("text", []) or [])
                else:
                    texts = [a.get("text", "") if isinstance(a, dict) else str(a) for a in ans]
                texts = [t for t in texts if t and str(t).strip()]
                rows.append((ctx, q, texts))
    return rows


def load_task(name: str, seed: int = 13, max_train: int = 0):
    """Returns ({split: [Example]}, verbalisers or None).
    Created splits (Section 5.1): IndicSentiment-gu validation -> 80/20 train/dev;
    IndicQA-gu context-level 50/10/40 train/dev/test, answerable questions only.
    max_train > 0 subsamples the training split with the seed (used for IndicXNLI)."""
    rng = random.Random(seed)
    out, verbs = {}, None
    if name == "headline":
        from datasets import load_dataset
        ds = load_dataset("ai4bharat/indic_glue", "inltkh.gu")
        lab = ds["train"].features["label"]
        verbs = list(lab.names) if hasattr(lab, "names") else sorted({str(x["label"]) for x in ds["train"]})
        for split in ds:
            out[split] = [Example(PROMPTS["cls"].format(text=x["text"]), " " + verbs[x["label"]], x["label"])
                          for x in ds[split] if x.get("text") and x.get("label") is not None and x["label"] >= 0]
    elif name == "sentiment":
        raw = {s: _hub_json("ai4bharat/IndicSentiment", f"data/{s}/gu.json") for s in ("validation", "test")}
        def conv(items):
            exs = []
            for x in items:
                lab, text = _get(x, "LABEL", "label"), _get(x, "INDIC REVIEW", "indic_review", "text")
                if lab is None or text is None:
                    continue                           # some rows have no label or no Gujarati review
                lab = str(lab).strip().lower()
                if lab not in ("positive", "negative"):
                    continue
                exs.append(Example(PROMPTS["cls"].format(text=text), " " + ("હકારાત્મક" if lab == "positive" else "નકારાત્મક"), int(lab == "positive")))
            return exs
        verbs = ["નકારાત્મક", "હકારાત્મક"]               # negative, positive
        v = conv(raw["validation"]); rng.shuffle(v); cut = int(0.8 * len(v))
        if not v:
            raise ValueError(f"sentiment: 0 usable rows; structure: {_describe(raw['validation'])}")
        out = {"train": v[:cut], "validation": v[cut:], "test": conv(raw["test"])}
    elif name == "xnli":
        verbs = NLI_VERBALISERS
        for split, f in (("train", "train"), ("validation", "dev"), ("test", "test")):
            try:
                items = _parquet_rows("Divyanshu/indicxnli", "gu", split)
            except Exception as e:
                print(f"[xnli] parquet unavailable ({e}); falling back to forward/{f}/xnli_gu.json")
                items = _hub_json("Divyanshu/indicxnli", f"forward/{f}/xnli_gu.json")
            exs = []
            for x in items:
                if not isinstance(x, dict):
                    continue
                y, pr, hy = _get(x, "label", "gold_label"), _get(x, "premise", "sentence1"), _get(x, "hypothesis", "sentence2")
                if y is None or pr is None or hy is None:
                    continue
                y = str(y).strip().lower()
                y = NLI_MAP.get(y, int(y) if y.lstrip("-").isdigit() else -1)
                if y not in (0, 1, 2):
                    continue
                exs.append(Example(PROMPTS["nli"].format(premise=pr, hypothesis=hy), " " + verbs[y], y))
            if not exs:
                raise ValueError(f"xnli/{split}: 0 usable rows; structure: {_describe(items)}")
            out[split] = exs
    elif name == "qa":
        items = _hub_json("ai4bharat/IndicQA", "data/indicqa.gu.json")
        rows = [r for r in _qa_rows(items) if r[2]]
        if not rows:
            raise ValueError(f"qa: 0 answerable questions parsed; structure: {_describe(items)}")
        ctxs = sorted({r[0] for r in rows}, key=lambda c: hashlib.sha1(c.encode()).hexdigest()); rng.shuffle(ctxs)
        n = len(ctxs); tr, dv = set(ctxs[: n // 2]), set(ctxs[n // 2: n // 2 + n // 10])
        out = {"train": [], "validation": [], "test": []}
        for ctx, q, ans in rows:
            split = "train" if ctx in tr else "validation" if ctx in dv else "test"
            out[split].append(Example(PROMPTS["qa"].format(context=ctx, question=q), " " + ans[0] + "\n", None, {"answers": ans, "context": ctx, "question": q}))  # newline = learnable end of answer (protocol v3)
    else:
        raise ValueError(name)
    for split, v in out.items():
        if not v:
            raise ValueError(f"{name}/{split}: no usable examples after cleaning - dataset format may have changed")
    if max_train and len(out["train"]) > max_train:
        idx = list(range(len(out["train"]))); rng.shuffle(idx)
        out["train"] = [out["train"][i] for i in sorted(idx[:max_train])]
    return out, verbs


def load_cpt_text(path: str, token_budget: int, encode, seq_len: int = 1024, max_lines: int | None = None):
    """Pack Gujarati text into seq_len blocks until `token_budget` tokens or, if
    max_lines is given, until exactly that many lines are consumed (LoRA+CPT reads the
    same text as the paired MAVERIC run). Returns blocks, tokens used, lines consumed."""
    buf, blocks, used, n = [], [], 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if max_lines is not None and n >= max_lines:
                break
            n += 1
            buf += encode(line.strip() + "\n")
            while len(buf) >= seq_len:
                blocks.append(buf[:seq_len]); buf = buf[seq_len:]; used += seq_len
                if max_lines is None and used >= token_budget:
                    return blocks, used, n
    return blocks, used, n
