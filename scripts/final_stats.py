import json,os,sys,glob,collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from maveric.stats import paired_bootstrap_ci, holm
R=sys.argv[1]; out=sys.argv[2]
TASKS=["headline","sentiment","xnli","qa"]
def ev(eid):
    p=f"{R}/runs/{eid}/eval.json"
    if not os.path.exists(p): return None
    e=json.load(open(p))
    if "per_item_f1" in e: items=np.array(e["per_item_f1"],float); score=e["f1"]
    else: items=(np.array(e["preds"])==np.array(e["golds"])).astype(float); score=e["accuracy"]
    eff={}
    q=f"{R}/runs/{eid}/efficiency.json"
    if os.path.exists(q): eff=json.load(open(q))
    return dict(score=100*score,items=items,eff=eff,n=e["n"],e=e)
M05={"LoRA":"MAIN-qwen0.5b-lora-{t}-s{s}","LoRA+CPT":"SWEEP-qwen0.5b-lora_cpt_cpt20000000-{t}-s{s}",
     "VX-mean":"SWEEP-qwen0.5b-vx_mean_cpt20000000-{t}-s{s}","MAVERIC":"SWEEP-qwen0.5b-maveric_cpt20000000-{t}-s{s}"}
M05_5={"zero-shot":"MAIN-qwen0.5b-zero_shot-{t}-s13","LoRA":"MAIN-qwen0.5b-lora-{t}-s13","LoRA+CPT":"MAIN-qwen0.5b-lora_cpt-{t}-s13",
       "VX-random":"MAIN-qwen0.5b-vx_random-{t}-s13","VX-mean":"MAIN-qwen0.5b-vx_mean-{t}-s13","MAVERIC":"MAIN-qwen0.5b-maveric-{t}-s13"}
M15={"zero-shot":"MAIN-qwen1.5b-zero_shot-{t}-s13","LoRA":"MAIN-qwen1.5b-lora-{t}-s13","LoRA+CPT (5M)":"MAIN-qwen1.5b-lora_cpt-{t}-s13",
     "LoRA+CPT (20M)":"SWEEP-qwen1.5b-lora_cpt_cpt20000000-{t}-s13","VX-random (5M)":"MAIN-qwen1.5b-vx_random-{t}-s13",
     "VX-mean (5M)":"MAIN-qwen1.5b-vx_mean-{t}-s13","MAVERIC (5M)":"MAIN-qwen1.5b-maveric-{t}-s13",
     "VX-mean (20M)":"SWEEP-qwen1.5b-vx_mean_cpt20000000-{t}-s13","MAVERIC (20M)":"SWEEP-qwen1.5b-maveric_cpt20000000-{t}-s13"}
ABL={"MAVERIC (full)":"MAIN-qwen0.5b-maveric-{t}-s13","no CSAI (alpha=1)":"ABL-qwen0.5b-maveric_alpha1-{t}-s13",
     "no anchor (beta=0)":"ABL-qwen0.5b-maveric_beta0-{t}-s13","no freq. weights (gamma=0)":"ABL-qwen0.5b-maveric_gamma0-{t}-s13",
     "VX-mean":"MAIN-qwen0.5b-vx_mean-{t}-s13"}
res={}
# main 0.5B, 3 seeds
main={}
for m,pat in M05.items():
    for t in TASKS:
        v=[ev(pat.format(t=t,s=s)) for s in (13,21,42)]
        sc=[x["score"] for x in v]
        main[(m,t)]=dict(mean=float(np.mean(sc)),sd=float(np.std(sc,ddof=1)),seeds=sc,v=v)
res["main05"]={f"{m}|{t}":{k:d[k] for k in("mean","sd","seeds")} for (m,t),d in main.items()}
# paired comparisons, item-level pooled over seeds (same split within a seed)
comps=[("MAVERIC","LoRA+CPT"),("VX-mean","LoRA+CPT"),("MAVERIC","VX-mean"),("MAVERIC","LoRA")]
C=[]
for a,b in comps:
    for t in TASKS:
        A=np.concatenate([x["items"] for x in main[(a,t)]["v"]]); B=np.concatenate([x["items"] for x in main[(b,t)]["v"]])
        assert len(A)==len(B)
        d,lo,hi,pl=paired_bootstrap_ci(A,B)
        C.append(dict(a=a,b=b,task=t,diff=100*d,lo=100*lo,hi=100*hi,p=min(1.0,2*min(pl,1-pl)),n=len(A)))
adj=holm([c["p"] for c in C])
for c,q in zip(C,adj): c["p_holm"]=float(q)
res["comparisons"]=C
def single(M,seed_tasks=TASKS):
    o={}
    for m,pat in M.items():
        for t in TASKS:
            x=ev(pat.format(t=t)); o[f"{m}|{t}"]=None if x is None else round(x["score"],1)
    return o
res["qwen05_5M_s13"]=single(M05_5); res["qwen15_s13"]=single(M15); res["ablation_5M_s13"]=single(ABL)
# efficiency (seed 13, QA and XNLI): mean input tokens, prefill ms, decode tok/s, train h, energy
E={}
for name,pat in [("LoRA","MAIN-qwen0.5b-lora-{t}-s13"),("LoRA+CPT 20M","SWEEP-qwen0.5b-lora_cpt_cpt20000000-{t}-s13"),
                 ("VX-mean 20M","SWEEP-qwen0.5b-vx_mean_cpt20000000-{t}-s13"),("MAVERIC 20M","SWEEP-qwen0.5b-maveric_cpt20000000-{t}-s13"),
                 ("1.5B LoRA","MAIN-qwen1.5b-lora-{t}-s13"),("1.5B LoRA+CPT 20M","SWEEP-qwen1.5b-lora_cpt_cpt20000000-{t}-s13"),
                 ("1.5B MAVERIC 20M","SWEEP-qwen1.5b-maveric_cpt20000000-{t}-s13")]:
    for t in TASKS:
        x=ev(pat.format(t=t))
        if x: E[f"{name}|{t}"]={k:x["eff"].get(k) for k in ("mean_input_tokens","prefill_latency_ms","decode_tokens_per_s","tokenize_ms","cpt_wall_h","sft_wall_h","train_wall_h","train_energy_kwh","peak_vram_gb_train","peak_vram_gb_infer","params_trainable","params_after_merge")}
res["efficiency"]=E
json.dump(res,open(out,"w"),indent=1)
# markdown summary
L=["## Qwen2.5-0.5B, 20M stage-1 tokens, 3 seeds (mean ± sd)","| Method | "+" | ".join(TASKS)+" |","|---|---|---|---|---|"]
for m in M05: L.append(f"| {m} | "+" | ".join(f"{main[(m,t)]['mean']:.1f} ± {main[(m,t)]['sd']:.1f}" for t in TASKS)+" |")
L+=["","## Paired bootstrap (items pooled over 3 seeds), Holm over 16 tests","| A − B | task | Δ | 95% CI | p_Holm |","|---|---|---|---|---|"]
for c in C: L.append(f"| {c['a']} − {c['b']} | {c['task']} | {c['diff']:+.1f} | [{c['lo']:+.1f}, {c['hi']:+.1f}] | {c['p_holm']:.3g} |")
for key in ("qwen15_s13","qwen05_5M_s13","ablation_5M_s13"):
    L+=["",f"## {key}","| Method | "+" | ".join(TASKS)+" |","|---|---|---|---|---|"]
    ms=dict.fromkeys(k.split("|")[0] for k in res[key])
    for m in ms: L.append(f"| {m} | "+" | ".join(str(res[key][f'{m}|{t}']) for t in TASKS)+" |")
L+=["","## Efficiency (seed 13)","| run|task | in-tok | prefill ms | dec tok/s | train h | kWh |","|---|---|---|---|---|---|"]
for k,v in E.items():
    if k.endswith(("qa","xnli")): L.append(f"| {k} | {v['mean_input_tokens']:.0f} | {v['prefill_latency_ms']:.0f} | {v['decode_tokens_per_s']:.1f} | {v['train_wall_h']:.2f} | {v['train_energy_kwh']:.3f} |")
open(out.replace('.json','.md'),'w').write("\n".join(L)); print("\n".join(L))


# ---- extras: QA EM (0.5B), 1.5B item-level bootstrap (seed 13), compute
X={}
for m,pat in M05.items():
    em=[100*ev(pat.format(t="qa",s=s))["e"]["em"] for s in (13,21,42)]
    X[f"em05|{m}"]=dict(mean=float(np.mean(em)),sd=float(np.std(em,ddof=1)))
for k,pat in M15.items():
    x=ev(pat.format(t="qa"))
    if x: X[f"em15|{k}"]=100*x["e"]["em"]
C15=[]
for a,b in [("MAVERIC (20M)","LoRA+CPT (20M)"),("VX-mean (20M)","LoRA+CPT (20M)"),("MAVERIC (20M)","VX-mean (20M)"),("MAVERIC (20M)","LoRA")]:
    for t in TASKS:
        A=ev(M15[a].format(t=t))["items"]; B=ev(M15[b].format(t=t))["items"]
        d,lo,hi,pl=paired_bootstrap_ci(A,B); C15.append(dict(a=a,b=b,task=t,diff=100*d,lo=100*lo,hi=100*hi,p=min(1.0,2*min(pl,1-pl))))
for c,q in zip(C15,holm([c["p"] for c in C15])): c["p_holm"]=float(q)
X["comparisons15"]=C15
# compute: stage-1 + stage-2 FLOPs and wall (seed 13)
def flops(eid, s1=None):
    f=0.0
    for p in ([f"{R}/runs/S1/{s1}/train_log.jsonl"] if s1 else [])+[f"{R}/runs/{eid}/train_log.jsonl"]:
        L=[json.loads(l) for l in open(p)]; f+=L[-1].get("train_flops",0)
    return f/1e15
CP={}
for name,pat,s1 in [("LoRA","MAIN-qwen0.5b-lora-{t}-s13",None),("LoRA+CPT","SWEEP-qwen0.5b-lora_cpt_cpt20000000-{t}-s13","S1-SWEEP-qwen0.5b-lora_cpt_cpt20000000-s13"),
                    ("VX-mean","SWEEP-qwen0.5b-vx_mean_cpt20000000-{t}-s13","S1-SWEEP-qwen0.5b-vx_mean_cpt20000000-s13"),
                    ("MAVERIC","SWEEP-qwen0.5b-maveric_cpt20000000-{t}-s13","S1-SWEEP-qwen0.5b-maveric_cpt20000000-s13")]:
    for t in TASKS:
        e=ev(pat.format(t=t)); CP[f"{name}|{t}"]=dict(pflop=flops(pat.format(t=t),s1),sft_tokens=e["eff"].get("sft_tokens"),
             sft_h=e["eff"].get("sft_wall_h"),cpt_h=e["eff"].get("cpt_wall_h"),train_h=e["eff"].get("train_wall_h"),kwh=e["eff"].get("train_energy_kwh"))
X["compute05"]=CP
json.dump(X,open(out.replace('.json','_extra.json'),'w'),indent=1)
for c in C15: print(f"{c['a']} - {c['b']} {c['task']} {c['diff']:+.1f} [{c['lo']:+.1f},{c['hi']:+.1f}] pH={c['p_holm']:.3g}")
for k,v in X.items():
    if k.startswith("em"): print(k,v)
for k,v in CP.items(): print(k,{a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()})
