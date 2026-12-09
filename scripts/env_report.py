"""Record hardware/software and pinned model revisions (ENV-report, ENV-models)."""
import json, platform, subprocess
import torch, transformers, peft
r = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
try:
    r["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except FileNotFoundError:
    r["nvidia_smi"] = None
try:
    from huggingface_hub import HfApi
    import yaml
    C = yaml.safe_load(open("configs/experiments.yaml")); api = HfApi(); r["models"] = {}
    for k, m in {**C["models"], **C["ceiling"]}.items():
        info = api.model_info(m["hf"]); cfg = {}
        r["models"][k] = dict(id=m["hf"], sha=info.sha, license=getattr(info, "card_data", {}) and info.card_data.get("license"))
except Exception as e:
    r["models_error"] = str(e)
json.dump(r, open("runs/env_report.json", "w"), indent=1); print(json.dumps(r, indent=1))
