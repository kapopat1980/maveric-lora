"""Training driver for MAVERIC-LoRA and all decoder baselines.

methods: zero_shot | few_shot | full | lora | lora_cpt | qlora | dora | adalora |
         vx_random | vx_mean | vx_focus | maveric
Stages:  --stage 1     light CPT only; saves trainable state to <out>/S1/<exp_id>/
         --stage 2     task fine-tuning (+ eval); --init_from <S1 exp_id> loads stage-1 state
         --stage both  (default) both in one process
Precision: bf16 autocast where supported (A100/L4/H100); otherwise fp16 autocast with a
GradScaler (T4/P100). Trainable parameters are always kept in fp32. --dtype float32
forces full precision (recommended for Gemma 2 on T4/P100, which overflows in fp16).
Every run writes config.json, train_log.jsonl, and (stage 2) eval.json, efficiency.json.
"""
from __future__ import annotations
import argparse, json, math, os, random, time
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
from .model import attach_extension, anchor_penalty, frequency_weights, merge_extension, count_parameters

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EXT_METHODS = ("vx_random", "vx_mean", "vx_focus", "maveric")
PROTOCOLS = {"qa": 3}   # v2 (2 Dec 2026): more steps on small tasks + 96-token cap; v3 for QA (3 Dec 2026): answers end with "\n"
def protocol_for(task): return PROTOCOLS.get(task, 2)


def gpu_energy_j():
    try:
        import pynvml
        pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0
    except Exception:
        return None


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def precision(args):
    if not torch.cuda.is_available() or args.dtype == "float32":
        return torch.float32, None
    # recent PyTorch reports bf16 as "supported" on T4 (emulated, slow): require compute capability >= 8.0
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    if native_bf16 and args.dtype in ("auto", "bfloat16"):
        return torch.bfloat16, torch.bfloat16
    return torch.float16, torch.float16


def build(args, load_dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok_base = AutoTokenizer.from_pretrained(args.model)
    if tok_base.pad_token_id is None:
        tok_base.pad_token = tok_base.eos_token
    kw = {}
    if args.method == "qlora":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=load_dtype if load_dtype != torch.float32 else torch.float16)
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype, attn_implementation=args.attn, **kw)
    tok = tok_base
    if args.method in EXT_METHODS:
        from .tokenizer import MavericTokenizer
        new_tokens = json.load(open(args.new_tokens))["tokens"][: args.K]
        tok = MavericTokenizer(tok_base, new_tokens, akshara_constrained=not args.no_B,
                               V=model.get_input_embeddings().weight.shape[0])
        init = {"vx_random": "random", "vx_mean": "mean", "vx_focus": "focus", "maveric": args.init}[args.method]
        aux = None
        if init == "focus":
            from gensim.models import KeyedVectors
            aux = KeyedVectors.load(args.focus_aux)
        model, _ = attach_extension(model, tok, new_tokens, init, args.alpha, aux, args.seed)
    if args.method == "full":
        for p in model.parameters():
            p.requires_grad_(True)
    elif args.method not in ("zero_shot", "few_shot"):
        from peft import LoraConfig, AdaLoraConfig, get_peft_model, prepare_model_for_kbit_training
        if args.method == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_ckpt)
        if args.method == "adalora":
            cfg = AdaLoraConfig(init_r=int(args.r * 1.5), target_r=args.r, lora_alpha=2 * args.r, target_modules=LORA_TARGETS,
                                lora_dropout=0.05, total_step=args.total_steps, task_type="CAUSAL_LM")
        else:
            cfg = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05, target_modules=LORA_TARGETS,
                             use_dora=(args.method == "dora"), task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        for n, p in model.named_parameters():
            if n.endswith(".new"):
                p.requires_grad_(True)               # K new rows (component E)
    for p in model.parameters():                     # trainable params in fp32 (needed by GradScaler)
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    if args.grad_ckpt and args.method not in ("zero_shot", "few_shot"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model, tok


def encode_fn(tok):
    if hasattr(tok, "new_tokens"):
        return lambda s: tok.encode(s)
    return lambda s: tok(s, add_special_tokens=False)["input_ids"]


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def sft_batches(examples, enc, bos, pad, max_len, bs, rng):
    """Left-padded batches; labels only on the response; returns tail length k."""
    idx = list(range(len(examples))); rng.shuffle(idx)
    for b in range(0, len(idx), bs):
        seqs, tl = [], 0
        for i in idx[b:b + bs]:
            p, t = enc(examples[i].prompt), enc(examples[i].target)
            ids = (([bos] if bos is not None else []) + p)[-(max_len - len(t)):] + t
            seqs.append(ids); tl = max(tl, len(t))
        L = max(len(s) for s in seqs)
        x = torch.full((len(seqs), L), pad, dtype=torch.long); m = torch.zeros_like(x)
        for j, s in enumerate(seqs):
            x[j, L - len(s):] = torch.tensor(s); m[j, L - len(s):] = 1
        y = torch.full_like(x, -100)
        for j, i in enumerate(idx[b:b + bs]):
            n = len(enc(examples[i].target)); y[j, L - n:] = x[j, L - n:]
        yield x, y, m, tl + 1


def cpt_batches(blocks, bs):
    for b in range(0, len(blocks), bs):
        x = torch.tensor(blocks[b:b + bs]); yield x, x.clone(), torch.ones_like(x), None


def _backbone_and_head(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m, m.model, m.get_output_embeddings(), getattr(m.config, "final_logit_softcapping", None)


def chunked_lm_loss(model, x, y, m, class_w, chunk=512):
    """Next-token loss without materialising the full B x L x V logit tensor: the backbone
    runs once, the LM head + cross-entropy run on `chunk` positions at a time under
    activation checkpointing, so only one chunk of logits is alive at any moment.
    Mathematically identical to the full computation (weighted mean over valid targets)."""
    from torch.utils.checkpoint import checkpoint
    _, backbone, head, cap = _backbone_and_head(model)
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    h = backbone(input_ids=x, attention_mask=m, position_ids=pos).last_hidden_state[:, :-1]
    lab = y[:, 1:]
    B, L, D = h.shape
    h, lab = h.reshape(-1, D), lab.reshape(-1)
    w = None if class_w is None else class_w.to(h.device)

    def piece(hc, lc):
        lg = head(hc).float()
        if cap:
            lg = torch.tanh(lg / cap) * cap
        return F.cross_entropy(lg, lc, weight=w, ignore_index=-100, reduction="sum")

    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        hc, lc = h[i:i + chunk], lab[i:i + chunk]
        if (lc != -100).any():
            total = total + checkpoint(piece, hc, lc, use_reentrant=False)
    valid = lab != -100
    denom = valid.sum() if w is None else w[lab[valid]].sum()
    return total / denom.clamp(min=1)


def lm_loss(model, x, y, m, k, class_w):
    if k is None:                                     # stage 1: all positions -> chunked
        return chunked_lm_loss(model, x, y, m, class_w)
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    try:
        logits = model(input_ids=x, attention_mask=m, position_ids=pos, num_logits_to_keep=k).logits
    except TypeError:
        logits = model(input_ids=x, attention_mask=m, position_ids=pos).logits[:, -k:]
    lg, lab = logits[:, :-1], y[:, -(k - 1):]
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), lab.reshape(-1),
                           weight=None if class_w is None else class_w.to(lg.device), ignore_index=-100)


def train_loop(model, batches, steps, args, log, stage, class_w, n_params, amp_dtype):
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith(".new")], "weight_decay": args.wd},
              {"params": [p for n, p in model.named_parameters() if p.requires_grad and n.endswith(".new")], "weight_decay": 0.0, "lr": args.lr_emb}]
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=args.lr)
    opt_steps = max(1, steps // args.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.03 * opt_steps))) *
                                              0.5 * (1 + math.cos(math.pi * min(s, opt_steps) / opt_steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    dev = next(p for p in model.parameters()).device
    model.train(); t0 = time.time(); tokens = 0; step = 0
    factor = 6 if args.method == "full" else 4
    for x, y, m, k in batches:
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            loss = lm_loss(model, x, y, m, k, class_w)
            if args.beta > 0 and hasattr(model.get_input_embeddings(), "anchor_penalty"):
                loss = loss + args.beta * anchor_penalty(model)
        scaler.scale(loss / args.grad_accum).backward()
        if (step + 1) % args.grad_accum == 0 or step + 1 == steps:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        tokens += int(m.sum()); step += 1
        if step % args.log_every == 0 or step == steps:
            log.write(json.dumps(dict(stage=stage, step=step, loss=loss.item(), tokens=tokens,
                                      train_flops=factor * n_params * tokens, wall=time.time() - t0)) + "\n"); log.flush()
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"non-finite loss at step {step} (try --dtype float32)")
        if step >= steps:
            break
    return tokens, time.time() - t0


def parse(argv=None):
    ap = argparse.ArgumentParser()
    a = ap.add_argument
    a("--exp_id", required=True); a("--model", required=True); a("--method", required=True); a("--task", default="none")
    a("--stage", default="both", choices=["1", "2", "both"]); a("--init_from", default=None)
    a("--seed", type=int, default=13); a("--r", type=int, default=16); a("--K", type=int, default=8000)
    a("--alpha", type=float, default=0.5); a("--beta", type=float, default=1e-3); a("--gamma", type=float, default=0.5)
    a("--init", default="csai"); a("--no_B", action="store_true")
    a("--new_tokens", default=None); a("--focus_aux", default=None)
    a("--cpt_corpus", default=None); a("--cpt_tokens", default="0"); a("--cpt_cache", default=None)
    a("--match_from", default=None, help="S1 id whose consumed text (lines) a MATCH run reproduces")
    a("--lr", type=float, default=2e-4); a("--lr_emb", type=float, default=1e-3); a("--wd", type=float, default=0.0)
    a("--bs", type=int, default=8); a("--grad_accum", type=int, default=4); a("--cpt_bs", type=int, default=4); a("--cpt_accum", type=int, default=8)
    a("--epochs", type=int, default=3); a("--max_len", type=int, default=1024); a("--cpt_len", type=int, default=1024)
    a("--max_train", type=int, default=0); a("--max_eval", type=int, default=0); a("--eval_bs", type=int, default=16)
    a("--dtype", default="auto"); a("--attn", default="sdpa"); a("--grad_ckpt", action="store_true")
    a("--log_every", type=int, default=10); a("--total_steps", type=int, default=1000); a("--out", default="runs")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv); set_seed(args.seed)
    out = os.path.join(args.out, "S1" if args.stage == "1" else "", args.exp_id); os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)
    load_dtype, amp = precision(args)
    model, tok = build(args, load_dtype)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.method != "qlora":
        model.to(dev)
    tot, trainable = count_parameters(model)
    log = open(os.path.join(out, "train_log.jsonl"), "a")
    enc = encode_fn(tok); base = tok.base if hasattr(tok, "base") else tok
    stats = dict(params_total=tot, params_trainable=trainable, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                 load_dtype=str(load_dtype), amp=str(amp))
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    e0, t_start = gpu_energy_j(), time.time()
    class_w = None
    # ---- stage 1: light continued pre-training --------------------------------------
    if args.stage in ("1", "both") and args.method not in ("zero_shot", "few_shot"):
        max_lines = None
        if args.cpt_tokens == "MATCH":                # same text as the paired maveric stage-1 run
            pair = os.path.join(args.out, "S1", args.match_from or args.exp_id.replace("-lora_cpt-", "-maveric-"), "meta.json")
            max_lines = json.load(open(pair))["cpt_lines"]; budget = 1
        else:
            budget = int(args.cpt_tokens)
        if budget > 0:
            from .data import load_cpt_text
            cache = args.cpt_cache and os.path.exists(args.cpt_cache)
            if cache:
                blocks, used, nlines = torch.load(args.cpt_cache)
            else:
                blocks, used, nlines = load_cpt_text(args.cpt_corpus, budget, enc, args.cpt_len, max_lines)
                if args.cpt_cache:
                    os.makedirs(os.path.dirname(args.cpt_cache), exist_ok=True); torch.save((blocks, used, nlines), args.cpt_cache)
            counts = None
            if hasattr(tok, "new_tokens") and args.gamma > 0:
                cnt = Counter(i for b in blocks for i in b if i >= tok.V)
                counts = torch.tensor([cnt.get(tok.V + k, 0) for k in range(len(tok.new_tokens))])
                class_w = frequency_weights(counts, tok.V, args.gamma)
            a2 = argparse.Namespace(**{**vars(args), "grad_accum": args.cpt_accum})
            steps1 = math.ceil(len(blocks) / args.cpt_bs)
            _, w1 = train_loop(model, cpt_batches(blocks, args.cpt_bs), steps1, a2, log, "cpt", class_w, tot, amp)
            stats.update(cpt_tokens=used, cpt_lines=nlines, cpt_wall_h=w1 / 3600)
            if args.stage == "1":
                torch.save(dict(state=trainable_state(model), class_w=class_w), os.path.join(out, "state.pt"))
                e1 = gpu_energy_j()
                stats.update(cpt_energy_kwh=(e1 - e0) / 3.6e6 if e0 is not None and e1 is not None else None,
                             peak_vram_gb_cpt=torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None)
                json.dump(stats, open(os.path.join(out, "meta.json"), "w"), indent=1)
                print(json.dumps(dict(exp=args.exp_id, stage=1, **{k: stats[k] for k in ("cpt_tokens", "cpt_lines", "cpt_wall_h")})))
                return
    if args.init_from:                                # stage 2 from a cached stage-1 state
        s1 = os.path.join(args.out, "S1", args.init_from)
        st = torch.load(os.path.join(s1, "state.pt"))
        missing = model.load_state_dict(st["state"], strict=False)
        assert not [k for k in st["state"] if k in missing.unexpected_keys], "stage-1 state does not match the model"
        class_w = st["class_w"]
        m1 = json.load(open(os.path.join(s1, "meta.json")))
        stats.update({k: v for k, v in m1.items() if k.startswith("cpt")}, stage1_from=args.init_from)
    # ---- stage 2: task fine-tuning ---------------------------------------------------
    from .data import load_task
    data, verbs = load_task(args.task, args.seed, args.max_train)
    rng = random.Random(args.seed)
    if args.method not in ("zero_shot", "few_shot"):
        def sft_iter():
            for _ in range(args.epochs):
                yield from sft_batches(data["train"], enc, base.bos_token_id, base.pad_token_id, args.max_len, args.bs, rng)
        steps2 = args.epochs * math.ceil(len(data["train"]) / args.bs)
        t2, w2 = train_loop(model, sft_iter(), steps2, args, log, "sft", class_w, tot, amp)
        stats.update(sft_tokens=t2, sft_wall_h=w2 / 3600)
    e1 = gpu_energy_j()
    stats.update(train_wall_h=(time.time() - t_start) / 3600 + stats.get("cpt_wall_h", 0.0) * bool(args.init_from),
                 train_energy_kwh=(e1 - e0) / 3.6e6 + (stats.get("cpt_energy_kwh") or 0.0) if e0 is not None and e1 is not None else None)
    if dev == "cuda":
        stats["peak_vram_gb_train"] = torch.cuda.max_memory_allocated() / 2**30
    if hasattr(model.get_input_embeddings(), "anchor_penalty"):
        model = merge_extension(model)
    elif hasattr(model, "merge_and_unload") and args.method != "qlora":
        model = model.merge_and_unload()
    stats["params_after_merge"] = count_parameters(model)[0]
    if load_dtype != torch.float32 and args.method != "qlora":
        model = model.to(load_dtype)
    from .evaluate import evaluate_task, efficiency
    test = data["test"][: args.max_eval] if args.max_eval else data["test"]
    shots = data["train"][:4] if args.method == "few_shot" else None
    res = evaluate_task(model, tok, enc, test, verbs, args.task, shots=shots, max_len=max(args.max_len, 2048), bs=args.eval_bs)
    stats.update(efficiency(model, enc, test[:64]))
    res["protocol"] = protocol_for(args.task); stats["protocol"] = protocol_for(args.task)
    json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(stats, open(os.path.join(out, "efficiency.json"), "w"), indent=1)
    print(json.dumps(dict(exp=args.exp_id, **{k: v for k, v in res.items() if not isinstance(v, list)})))


if __name__ == "__main__":
    main()
