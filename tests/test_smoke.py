"""CPU smoke test of components B-F on a tiny randomly initialised model.
Exercises code paths only; numbers produced here are NOT experimental results."""
import json, os, sys, tempfile, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from maveric.candidates import train_unigram, generate_candidates
from maveric.utility import corpus_stats, select
from maveric.tokenizer import MavericTokenizer, akshara_cuts
from maveric.model import attach_extension, anchor_penalty, frequency_weights, weighted_lm_loss, merge_extension, count_parameters
from maveric.gujarati import akshara_spans

SPM = os.environ.get("GEMMA_SPM", "gemma.model")
CORPUS = os.path.join(os.path.dirname(__file__), "..", "data", "pilot", "gu_ud.txt")

def base_tokenizer():
    from transformers import GemmaTokenizerFast
    return GemmaTokenizerFast(vocab_file=SPM)

def test_pipeline(tied=True):
    tok = base_tokenizer()
    lines = open(CORPUS, encoding="utf-8").read().splitlines()
    with tempfile.TemporaryDirectory() as d:
        model_path = train_unigram(CORPUS, os.path.join(d, "gu"), vocab_size=500)
        base_single = {t.replace("▁", " ") for t in tok.get_vocab()}
        cands = generate_candidates(model_path, base_single)
        st = corpus_stats(model_path, lines, {c.text for c in cands})
        sel, trace = select(cands, st, lambda t: len(tok(t, add_special_tokens=False)["input_ids"]), K=120)
    assert len(sel) > 0
    PAD = 64 if tied else 0   # model with more embedding rows than tokenizer entries (as Qwen2.5)
    mt = MavericTokenizer(tok, sel, V=len(tok) + PAD)
    # (1) round trip, (2) never longer than base, (3) no new token splits an akshara
    n_base = n_new = 0
    for s in lines:
        ids = mt.encode(s); assert mt.decode(ids) == s, (mt.decode(ids), s)
        b = tok(s, add_special_tokens=False)["input_ids"]
        n_base += len(b); n_new += len(ids)
    for t in sel:
        core = t.strip(); cuts = set(akshara_cuts(core))
        assert 0 in cuts and len(core) in cuts
    assert n_new <= n_base
    # model side
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=len(tok) + PAD, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    torch.manual_seed(0); model = LlamaForCausalLM(cfg)
    model, is_tied = attach_extension(model, mt, sel, "csai", 0.5)
    assert is_tied == tied
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    for n, p in model.named_parameters():
        if n.endswith(".new"): p.requires_grad_(True)
    tot, tr = count_parameters(model)
    base_rows_before = model.get_input_embeddings().base.weight.detach().clone()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.tensor([mt.encode(lines[0])[:32]]); w = frequency_weights(torch.ones(len(sel)), mt.V)
    assert w.numel() == model.get_output_embeddings().base_head.weight.shape[0] + len(sel) if hasattr(model, 'get_output_embeddings') else True
    for _ in range(3):
        logits = model(input_ids=x).logits
        assert logits.shape[-1] == len(mt)
        loss = weighted_lm_loss(logits, x, w) + 1e-3 * anchor_penalty(model)
        loss.backward(); opt.step(); opt.zero_grad()
    assert torch.equal(base_rows_before, model.get_input_embeddings().base.weight)  # base rows frozen
    assert anchor_penalty(model) > 0                                                # new rows moved
    merged = merge_extension(model)
    with torch.no_grad():
        assert merged(input_ids=x).logits.shape[-1] == len(mt)
    return dict(tied=tied, K=len(sel), base_tokens=n_base, ext_tokens=n_new, params_total=tot, params_trainable=tr,
                merged_params=count_parameters(merged)[0])

if __name__ == "__main__":
    print(json.dumps([test_pipeline(True), test_pipeline(False)], indent=1))
