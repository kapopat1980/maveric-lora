"""Components D-F: Cross-Script Anchored Initialisation, coupled (gradient-masked)
embedding/LM-head extension, anchor regulariser, and merging for inference.

Design: rather than resizing and masking gradients of the full V x d matrix (which
would still let decoupled weight decay shrink frozen rows and allocate optimiser state
for V x d), the K new rows live in separate nn.Parameters. Forward passes are exactly
equivalent to a resized model whose first V rows are frozen; `merge_extension`
materialises that resized model for deployment.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .gujarati import to_devanagari


# --------------------------------------------------------------------------- init (D)
@torch.no_grad()
def init_new_rows(E: torch.Tensor, tok, new_tokens: list[str], method: str = "csai",
                  alpha: float = 0.5, aux=None, seed: int = 0) -> torch.Tensor:
    """Return a K x d tensor of initial vectors for new tokens.

    random : N(0, sigma^2) with sigma = std of existing rows (per-dimension mean added)
    mean   : FVT-style mean of the base sub-token embeddings of t
    csai   : alpha*mean(E[tok(t)]) + (1-alpha)*mean(E[tok(D(t))])
    focus  : FOCUS-style similarity-weighted mean over overlapping base tokens, weights
             from auxiliary static embeddings `aux` (dict token -> vector, e.g. fastText)
    """
    g = torch.Generator().manual_seed(seed)
    mu, sd = E.float().mean(0), E.float().std(0)
    out = torch.empty(len(new_tokens), E.shape[1], dtype=torch.float32)
    for k, t in enumerate(new_tokens):
        ids = tok.base_tokenization_of(t)
        m_orig = E[ids].float().mean(0) if ids else mu
        if method == "random":
            out[k] = mu + sd * torch.randn(E.shape[1], generator=g)
        elif method == "mean":
            out[k] = m_orig
        elif method == "csai":
            dids = tok.base_tokenization_of(to_devanagari(t))
            m_dev = E[dids].float().mean(0) if dids else m_orig
            out[k] = alpha * m_orig + (1 - alpha) * m_dev
        elif method == "focus":
            # FOCUS-style: aux = static vectors trained on the corpus segmented by the
            # extended tokenizer, keyed by token-id strings; weights = softmax(cos/0.1)
            # over the top-10 most similar *overlapping* (base) tokens.
            key = str(tok.new_id[t]) if hasattr(tok, "new_id") else t
            if aux is None or key not in aux:
                out[k] = m_orig; continue
            if not hasattr(init_new_rows, "_ov") or init_new_rows._ov[0] is not aux:
                ov = [w for w in aux.index_to_key if w.isdigit() and int(w) < E.shape[0]]
                M = torch.tensor(aux[ov]); M = M / M.norm(dim=1, keepdim=True).clamp(min=1e-8)
                init_new_rows._ov = (aux, torch.tensor([int(w) for w in ov]), M)
            _, ov_ids, M = init_new_rows._ov
            v = torch.tensor(aux[key]); v = v / v.norm().clamp(min=1e-8)
            sims = M @ v; top = sims.topk(min(10, len(sims)))
            w = torch.softmax(top.values / 0.1, 0)
            out[k] = (w[:, None] * E[ov_ids[top.indices]].float()).sum(0)
        else:
            raise ValueError(method)
    return out.to(E.dtype)


# ------------------------------------------------------------- extension modules (E)
class ExtendedEmbedding(nn.Module):
    def __init__(self, base: nn.Embedding, new_init: torch.Tensor):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.V = base.weight.shape[0]
        self.new = nn.Parameter(new_init.clone().to(base.weight.dtype))
        self.register_buffer("init", new_init.clone().to(base.weight.dtype), persistent=False)

    @property
    def weight(self):  # concatenated view (used by tied heads and merging)
        return torch.cat([self.base.weight, self.new], 0)

    def forward(self, ids):
        is_new = ids >= self.V
        out = self.base(ids.clamp(max=self.V - 1))
        if is_new.any():
            out = out.clone()
            out[is_new] = self.new[ids[is_new] - self.V].to(out.dtype)
        return out

    def anchor_penalty(self):
        return (self.new.float() - self.init.float()).pow(2).sum(-1).mean()


class ExtendedHead(nn.Module):
    """LM head over V+K classes. Tied: reuses the ExtendedEmbedding rows.
    Untied: frozen base head + separate trainable K x d rows (CSAI-initialised)."""

    def __init__(self, base_head: nn.Linear, emb: ExtendedEmbedding, tied: bool, new_init=None):
        super().__init__()
        self.base_head, self.emb, self.tied = base_head, emb, tied
        self.base_head.weight.requires_grad_(False)
        if not tied:
            self.new = nn.Parameter(new_init.clone().to(base_head.weight.dtype))
            self.register_buffer("init", new_init.clone().to(base_head.weight.dtype), persistent=False)

    def forward(self, h):
        new_w = self.emb.new if self.tied else self.new
        return torch.cat([self.base_head(h), F.linear(h, new_w.to(h.dtype))], -1)

    def anchor_penalty(self):
        return 0.0 if self.tied else (self.new.float() - self.init.float()).pow(2).sum(-1).mean()


def attach_extension(model, tok, new_tokens, method="csai", alpha=0.5, aux=None, seed=0):
    emb = model.get_input_embeddings()
    head = model.get_output_embeddings()
    tied = head.weight.data_ptr() == emb.weight.data_ptr()
    init_e = init_new_rows(emb.weight.data, tok, new_tokens, method, alpha, aux, seed)
    ext = ExtendedEmbedding(emb, init_e)
    model.set_input_embeddings(ext)
    init_h = None if tied else init_new_rows(head.weight.data, tok, new_tokens, method, alpha, aux, seed + 1)
    model.set_output_embeddings(ExtendedHead(head, ext, tied, init_h))
    model.config.vocab_size = ext.V + len(new_tokens)
    return model, tied


def anchor_penalty(model):
    return model.get_input_embeddings().anchor_penalty() + model.get_output_embeddings().anchor_penalty()


# ------------------------------------------------------------------- loss weighting
def frequency_weights(counts: torch.Tensor, V: int, gamma: float = 0.5, w_max: float = 4.0) -> torch.Tensor:
    """Per-class weights over V+K classes: 1 for base tokens; for new tokens
    w(t) = clip((mean_count_new / count(t))^gamma, 1/w_max, w_max)."""
    K = counts.numel()
    w = torch.ones(V + K)
    c = counts.float().clamp(min=1)
    w[V:] = (c.mean() / c).pow(gamma).clamp(1 / w_max, w_max)
    return w


def weighted_lm_loss(logits, labels, class_w=None, ignore_index=-100):
    logits = logits[:, :-1].contiguous(); labels = labels[:, 1:].contiguous()
    return F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1),
                           weight=None if class_w is None else class_w.to(logits.device),
                           ignore_index=ignore_index)


# ------------------------------------------------------------------ merging (F)
@torch.no_grad()
def merge_extension(model):
    """Merge LoRA (if a PEFT model) and fold the extension into ordinary resized
    nn.Embedding / nn.Linear modules. Returns a plain transformers model."""
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    ext = model.get_input_embeddings(); head = model.get_output_embeddings()
    W = ext.weight.detach().clone()
    new_emb = nn.Embedding(W.shape[0], W.shape[1], _weight=W)
    if head.tied:
        new_head = nn.Linear(W.shape[1], W.shape[0], bias=False); new_head.weight = new_emb.weight
    else:
        Wh = torch.cat([head.base_head.weight, head.new], 0).detach().clone()
        new_head = nn.Linear(Wh.shape[1], Wh.shape[0], bias=False); new_head.weight = nn.Parameter(Wh)
    model.set_input_embeddings(new_emb); model.set_output_embeddings(new_head)
    model.config.vocab_size = W.shape[0]
    return model


def count_parameters(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr


def parameter_formula(layers: int, d: int, d_kv: int, d_ff: int, r: int, K: int, tied: bool) -> int:
    """Trainable parameters (Eq. 15): LoRA on q,k,v,o,gate,up,down plus K new rows."""
    per_layer = r * ((d + d) + (d + d_kv) + (d + d_kv) + (d + d) + 3 * (d + d_ff))
    return layers * per_layer + K * d * (1 if tied else 2)
