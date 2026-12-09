"""Checks that batched, left-padded, tail-only computations equal naive full computations."""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from maveric.evaluate import score_verbalisers
from maveric.train import lm_loss, sft_batches
from maveric.data import Example
torch.manual_seed(0)
m = LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).eval()
prompts = [[random.randrange(3, 300) for _ in range(random.randrange(5, 20))] for _ in range(7)]
verbs = [[11], [12, 13], [14, 15, 16]]
S = score_verbalisers(m, prompts, verbs, bs=4)
for i, p in enumerate(prompts):
    for c, v in enumerate(verbs):
        x = torch.tensor([p + v]); lp = torch.log_softmax(m(input_ids=x).logits[0, :-1].float(), -1)
        ref = lp[-len(v):].gather(-1, x[0, -len(v):, None]).sum().item()
        assert abs(ref - S[i, c].item()) < 1e-3, (i, c, ref, S[i, c].item())
enc = lambda s: [ord(ch) % 290 + 5 for ch in s]
exs = [Example("abc" * random.randrange(1, 6), "xy" * random.randrange(1, 3)) for _ in range(5)]
for x, y, mm, k in sft_batches(exs, enc, 1, 0, 64, 5, random.Random(0)):
    tail = lm_loss(m, x, y, mm, k, None)
    full = lm_loss(m, x, y, mm, None, None)
    assert abs(tail.item() - full.item()) < 1e-4, (tail.item(), full.item())
print("tail/batched equivalence ok")

# chunked stage-1 loss == full loss (with and without class weights, with PEFT + extension)
from maveric.train import chunked_lm_loss
import torch.nn.functional as F
x = torch.randint(3, 300, (3, 40)); mm = torch.ones_like(x); w = torch.rand(300) + 0.5
for cw in (None, w):
    full = F.cross_entropy(m(input_ids=x).logits[:, :-1].reshape(-1, 300).float(), x[:, 1:].reshape(-1), weight=cw)
    ch = chunked_lm_loss(m, x, x.clone(), mm, cw, chunk=17)
    assert abs(full.item() - ch.item()) < 1e-4, (full.item(), ch.item())
from peft import LoraConfig, get_peft_model
pm = get_peft_model(m, LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
full = F.cross_entropy(pm(input_ids=x).logits[:, :-1].reshape(-1, 300).float(), x[:, 1:].reshape(-1))
ch = chunked_lm_loss(pm, x, x.clone(), mm, None, chunk=50); ch.backward()
assert abs(full.item() - ch.item()) < 1e-4 and any(p.grad is not None for n, p in pm.named_parameters() if "lora" in n)
print("chunked loss equivalence ok")
