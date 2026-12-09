"""Smoke test of the full training driver (stage 1 + stage 2 + merge + eval) on a tiny
random model with synthetic Gujarati examples. Exercises code paths only."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from maveric import data as D
from maveric.data import Example

def fake_task(name, seed=13, max_train=0):
    lines = open(os.path.join(os.path.dirname(__file__), "..", "data", "pilot", "gu_ud.txt"), encoding="utf-8").read().splitlines()
    if name == "qa":
        mk = lambda l: Example(D.PROMPTS["qa"].format(context=l, question="શું?"), " " + l.split()[0], None, {"answers": [l.split()[0]]})
        ex = [mk(l) for l in lines[:24]]; return {"train": ex[:16], "validation": ex[16:20], "test": ex[20:24]}, None
    verbs = ["અ", "બ"]; ex = [Example(D.PROMPTS["cls"].format(text=l), " " + verbs[i % 2], i % 2) for i, l in enumerate(lines[:24])]
    return {"train": ex[:16], "validation": ex[16:20], "test": ex[20:24]}, verbs

def main():
    from transformers import GemmaTokenizerFast, LlamaConfig, LlamaForCausalLM
    from maveric import train as TR
    D.load_task = fake_task
    d = tempfile.mkdtemp(); tok = GemmaTokenizerFast(vocab_file=os.environ.get("GEMMA_SPM", "gemma.model")); tok.save_pretrained(f"{d}/m")
    cfg = LlamaConfig(vocab_size=len(tok) + 64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, tie_word_embeddings=True, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    LlamaForCausalLM(cfg).save_pretrained(f"{d}/m")
    lines = open(os.path.join(os.path.dirname(__file__), "..", "data", "pilot", "gu_ud.txt") if False else "data/pilot/gu_ud.txt", encoding="utf-8").read().splitlines()
    words = sorted({w for l in lines for w in l.split() if len(w) > 2})[:50]
    json.dump({"tokens": [" " + w for w in words]}, open(f"{d}/tok.json", "w"), ensure_ascii=False)
    open(f"{d}/cpt.txt", "w").write("\n".join(lines * 3))
    out = []
    common = ["--model", f"{d}/m", "--dtype", "float32", "--attn", "eager", "--bs", "4", "--grad_accum", "2", "--cpt_bs", "4", "--cpt_accum", "2",
              "--epochs", "1", "--max_len", "64", "--cpt_len", "64", "--K", "50", "--new_tokens", f"{d}/tok.json", "--cpt_corpus", f"{d}/cpt.txt",
              "--out", f"{d}/runs", "--r", "4", "--grad_ckpt"]
    jobs = [["--exp_id", "S1-tiny-maveric-s13", "--method", "maveric", "--stage", "1", "--cpt_tokens", "2000"],
            ["--exp_id", "S1-tiny-lora_cpt-s13", "--method", "lora_cpt", "--stage", "1", "--cpt_tokens", "MATCH", "--beta", "0", "--gamma", "0"],
            ["--exp_id", "MAIN-tiny-maveric-headline-s13", "--method", "maveric", "--stage", "2", "--task", "headline", "--init_from", "S1-tiny-maveric-s13"],
            ["--exp_id", "MAIN-tiny-maveric-qa-s13", "--method", "maveric", "--stage", "2", "--task", "qa", "--init_from", "S1-tiny-maveric-s13"],
            ["--exp_id", "MAIN-tiny-lora_cpt-headline-s13", "--method", "lora_cpt", "--stage", "2", "--task", "headline", "--init_from", "S1-tiny-lora_cpt-s13", "--beta", "0", "--gamma", "0"],
            ["--exp_id", "MAIN-tiny-lora-headline-s13", "--method", "lora", "--stage", "2", "--task", "headline", "--beta", "0", "--gamma", "0"],
            ["--exp_id", "MAIN-tiny-zero_shot-headline-s13", "--method", "zero_shot", "--stage", "2", "--task", "headline"]]
    for j in jobs:
        TR.main(j + common)
    for j in jobs[2:]:
        eff = json.load(open(f"{d}/runs/{j[1]}/efficiency.json"))
        out.append((j[1], eff["params_trainable"], eff.get("cpt_tokens"), eff.get("cpt_lines"), round(eff["mean_input_tokens"], 1)))
    out.append(json.load(open(f"{d}/runs/S1/S1-tiny-lora_cpt-s13/meta.json"))["cpt_lines"])
    for o in out: print(o)

if __name__ == "__main__":
    main()
