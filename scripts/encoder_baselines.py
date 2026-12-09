"""Encoder baselines (MuRIL, IndicBERT v2, XLM-R): standard fine-tuning with a
classification head (headline, sentiment, xnli) or span-extraction head (qa).
python scripts/encoder_baselines.py --encoder google/muril-base-cased --task qa --seed 13 --exp_id ENC-muril-qa-s13"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, AutoModelForQuestionAnswering,
                          TrainingArguments, Trainer, DataCollatorWithPadding, default_data_collator, set_seed)
from datasets import Dataset
from maveric.data import load_task
from maveric.evaluate import em_f1
from sklearn.metrics import accuracy_score, f1_score

ap = argparse.ArgumentParser(); ap.add_argument("--encoder", required=True); ap.add_argument("--task", required=True)
ap.add_argument("--seed", type=int, default=13); ap.add_argument("--exp_id", required=True)
ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--out", default="runs"); ap.add_argument("--epochs", type=int, default=5)
a = ap.parse_args(); set_seed(a.seed); out = os.path.join(a.out, a.exp_id); os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.encoder); data, verbs = load_task(a.task, a.seed, a.max_train)
args = TrainingArguments(out, learning_rate=a.lr, num_train_epochs=a.epochs, per_device_train_batch_size=16,
                         seed=a.seed, save_strategy="no", report_to=[],
                         bf16=torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8,
                         fp16=torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8)
if a.task != "qa":
    def ds(split):
        d = Dataset.from_list([dict(text=e.prompt, label=e.label_id) for e in data[split]])
        return d.map(lambda b: tok(b["text"], truncation=True, max_length=512), batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(a.encoder, num_labels=len(verbs))
    tr = Trainer(model=model, args=args, train_dataset=ds("train"), data_collator=DataCollatorWithPadding(tok))
    tr.train(); pr = tr.predict(ds("test")); pred = pr.predictions.argmax(-1); gold = pr.label_ids
    res = dict(accuracy=accuracy_score(gold, pred), macro_f1=f1_score(gold, pred, average="macro"), n=len(gold),
               preds=pred.tolist(), golds=gold.tolist())
else:
    def feats(split):
        rows = []
        for e in data[split]:
            ctx = e.meta["context"]; q = e.meta["question"]
            ans = e.meta["answers"][0]; st = ctx.find(ans)
            enc = tok(q, ctx, truncation="only_second", max_length=512, return_offsets_mapping=True, padding="max_length")
            sp = ep = 0
            if st >= 0:
                for i, (s_, e_) in enumerate(enc["offset_mapping"]):
                    if enc.sequence_ids()[i] != 1: continue
                    if s_ <= st < e_: sp = i
                    if s_ < st + len(ans) <= e_: ep = i
            rows.append(dict(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], start_positions=sp,
                             end_positions=ep, offsets=enc["offset_mapping"], ctx=ctx, answers=e.meta["answers"]))
        return rows
    model = AutoModelForQuestionAnswering.from_pretrained(a.encoder)
    trn = feats("train"); keep = ["input_ids", "attention_mask", "start_positions", "end_positions"]
    tr = Trainer(model=model, args=args, train_dataset=Dataset.from_list([{k: r[k] for k in keep} for r in trn]),
                 data_collator=default_data_collator)
    tr.train(); tst = feats("test"); ems, f1s = [], []
    model.eval()
    for r in tst:
        with torch.no_grad():
            o = model(input_ids=torch.tensor([r["input_ids"]], device=model.device), attention_mask=torch.tensor([r["attention_mask"]], device=model.device))
        s_, e_ = int(o.start_logits.argmax()), int(o.end_logits.argmax())
        pred = r["ctx"][r["offsets"][s_][0]: r["offsets"][e_][1]] if e_ >= s_ else ""
        em, f1 = em_f1(pred, r["answers"]); ems.append(em); f1s.append(f1)
    res = dict(em=float(np.mean(ems)), f1=float(np.mean(f1s)), n=len(ems), per_item_em=ems, per_item_f1=f1s)
res["protocol"] = 3 if a.task == "qa" else 2
json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1)
print(a.exp_id, {k: v for k, v in res.items() if not isinstance(v, list)})
