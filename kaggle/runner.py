"""Parallel, resumable job runner for Kaggle.
- one worker per visible GPU (2 x T4 -> two jobs at a time), CUDA_VISIBLE_DEVICES per job
- phases run in order: S1a (stage-1 CPT) -> S1b (LoRA+CPT, needs the paired MAVERIC S1) -> S2
- a job is skipped if its output exists (runs/<id>/eval.json or runs/S1/<id>/meta.json)
- no new job starts after `budget_h` hours, so the session can save before Kaggle's 12 h limit
- per-job logs in runs/logs/<id>.log, timings in runs/timing.jsonl, failures in runs/failed.json
"""
import json, os, queue, subprocess, threading, time

def _priority(job):
    eid = job[1]; parts = eid.split("-")
    seed = int(parts[-1][1:]) if parts[-1].startswith("s") and parts[-1][1:].isdigit() else 0
    seed_rank = {13: 0, 21: 1, 42: 2}.get(seed, 3)
    kind = 0 if eid.startswith("MAIN") else 1
    return (seed_rank, kind, eid)


PROTOCOLS = {"qa": 3}


def expected_protocol(eid):
    parts = eid.split("-")
    task = parts[-2] if len(parts) >= 2 else ""
    return PROTOCOLS.get(task, 2)


def done(root, eid, phase):
    """Stage-1 outputs are reused across protocol versions (unchanged); stage-2 results count
    only if produced under the current evaluation protocol."""
    if phase.startswith("S1"):
        return os.path.exists(os.path.join(root, "runs", "S1", eid, "meta.json"))
    p = os.path.join(root, "runs", eid, "eval.json")
    if not os.path.exists(p):
        return False
    try:
        return json.load(open(p)).get("protocol") == expected_protocol(eid)
    except Exception:
        return False

def n_gpus():
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1

def _deps(eid, cmd):
    """Stage-1 ids a job needs: --init_from for stage 2; the paired run for MATCH."""
    d = []
    if "--init_from" in cmd:
        d.append(cmd[cmd.index("--init_from") + 1])
    if "--cpt_tokens" in cmd and cmd[cmd.index("--cpt_tokens") + 1] == "MATCH":
        d.append(cmd[cmd.index("--match_from") + 1] if "--match_from" in cmd else eid.replace("-lora_cpt-", "-maveric-"))
    return d


H_PER_MTOK = {"0.5B": 0.11, "1.5B": 0.26, "1B": 0.2, "1.7B": 0.3, "3B": 0.5, "2b": 0.45}   # stage-1 hours per 1M tokens (T4)


def _size(cmd):
    m = cmd[cmd.index("--model") + 1] if "--model" in cmd else ""
    for k in sorted(H_PER_MTOK, key=len, reverse=True):
        if k.lower() in m.lower(): return k
    return "1.5B"


def estimate_h(root, eid, ph, cmd):
    """Expected hours for a job: median of finished jobs of the same model/method/task, else a rule of thumb."""
    key = eid.split("-")[1:-1]
    hist = []
    tp = os.path.join(root, "runs", "timing.jsonl")
    if os.path.exists(tp):
        for l in open(tp):
            try: d = json.loads(l)
            except Exception: continue
            if d.get("rc") == 0 and d["id"].split("-")[1:-1] == key: hist.append(d["seconds"] / 3600)
    if hist:
        hist.sort(); return hist[len(hist) // 2]
    sz = _size(cmd)
    if ph != "S2":
        tok = cmd[cmd.index("--cpt_tokens") + 1] if "--cpt_tokens" in cmd else "5000000"
        mt = 3.0 * 5 if tok == "MATCH" else int(float(tok)) / 1e6
        return mt * H_PER_MTOK.get(sz, 0.3) * (1.1 if ph == "S1b" else 1.0)
    return {"0.5B": 1.0, "1.5B": 2.5}.get(sz, 2.0) / 4 * 1.2


def run(jobs, root=".", budget_h=11.0, gpus=None, verbose=True, deadline=None, min_left_min=20, poll_s=20):
    """Dependency-aware scheduler: every free GPU takes the highest-priority job whose stage-1
    inputs exist, so stage-2 jobs start as soon as their stage-1 run is done (no idle GPU while
    a long stage-1 job runs on the other one). Priority: stage-1 first, then seed 13 before
    21 before 42. deadline: absolute time by which every job must have ended; a job is started
    only if >= min_left_min minutes remain and is killed at the deadline (re-runs next session)."""
    t_start = time.time(); gpus = gpus or list(range(n_gpus()))
    deadline = deadline or (t_start + budget_h * 3600)
    os.makedirs(os.path.join(root, "runs", "logs"), exist_ok=True)
    failed_path = os.path.join(root, "runs", "failed.json")
    failed = json.load(open(failed_path)) if os.path.exists(failed_path) else {}
    env0 = dict(os.environ, PYTHONPATH=os.path.join(root, "src"), TOKENIZERS_PARALLELISM="false",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    lock = threading.Lock(); summary = dict(done=0, skipped=0, failed=0, not_started=0, timeout=0, blocked=0)
    rank = {"S1a": 0, "S1b": 1, "S2": 2}
    pending = []
    for ph, eid, cmd in jobs:
        if done(root, eid, ph): summary["skipped"] += 1
        else: pending.append((rank.get(ph, 3), _priority((ph, eid, cmd)), ph, eid, cmd))
    pending.sort(key=lambda x: (x[1][0], x[0], x[1]))   # seed first: finish seed 13 before starting 21
    pending = [(ph, eid, cmd) for _, _, ph, eid, cmd in pending]
    running, bad = set(), set()
    if verbose: print(f"[{time.strftime('%H:%M:%S')}] {len(pending)} jobs to run on GPUs {gpus} (skipped {summary['skipped']} finished)", flush=True)

    def s1_done(x):
        return os.path.exists(os.path.join(root, "runs", "S1", x, "meta.json"))

    def take():
        """Return a runnable job, 'wait', or None (nothing left that can ever run).
        A job is started only if its estimated duration fits before the deadline."""
        with lock:
            waiting = False
            left_h = (deadline - time.time()) / 3600
            for i, (ph, eid, cmd) in enumerate(pending):
                deps = _deps(eid, cmd)
                if any(d in bad for d in deps):
                    continue
                if estimate_h(root, eid, ph, cmd) * 1.1 > left_h:
                    continue
                if all(s1_done(d) for d in deps):
                    return pending.pop(i)
                if any(d in running or any(d == e for _, e, _ in pending) for d in deps):
                    waiting = True
            return "wait" if waiting else None

    def worker(g):
        while True:
            if deadline - time.time() < min_left_min * 60:
                return
            job = take()
            if job is None: return
            if job == "wait":
                time.sleep(poll_s); continue
            ph, eid, cmd = job
            with lock: running.add(eid)
            left = deadline - time.time(); t0 = time.time()
            with open(os.path.join(root, "runs", "logs", f"{eid}.log"), "w") as lf:
                try:
                    rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=root, timeout=left,
                                        env=dict(env0, CUDA_VISIBLE_DEVICES=str(g))).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            dt = time.time() - t0
            with lock:
                running.discard(eid)
                with open(os.path.join(root, "runs", "timing.jsonl"), "a") as tf:
                    tf.write(json.dumps(dict(id=eid, phase=ph, gpu=g, seconds=dt, rc=rc)) + "\n")
                if rc == "timeout":
                    summary["timeout"] += 1; bad.add(eid)
                    msg = "TIMEOUT (stopped at session deadline; re-runs next session)"
                elif rc == 0 and done(root, eid, ph):
                    summary["done"] += 1; failed.pop(eid, None); msg = "OK "
                else:
                    summary["failed"] += 1; bad.add(eid)
                    tail = open(os.path.join(root, "runs", "logs", f"{eid}.log")).read()[-1500:]
                    failed[eid] = dict(rc=rc, tail=tail); json.dump(failed, open(failed_path, "w"), indent=1); msg = "ERR"
                if verbose: print(f"[{time.strftime('%H:%M:%S')}] gpu{g} {msg} {eid} ({dt/60:.1f} min)", flush=True)

    th = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    [t.start() for t in th]; [t.join() for t in th]
    summary["not_started"] = len(pending)
    summary["blocked"] = sum(1 for _, e, c in pending if any(d in bad for d in _deps(e, c)))
    summary["hours"] = (time.time() - t_start) / 3600
    print(json.dumps(summary)); return summary


def estimate(jobs, root="."):
    """Remaining GPU-hours from measured timings (mean per phase and method family)."""
    tp = os.path.join(root, "runs", "timing.jsonl")
    if not os.path.exists(tp): print("no timings yet"); return
    T = [json.loads(l) for l in open(tp) if json.loads(l)["rc"] == 0]
    def fam(eid): p = eid.split("-"); return (p[0] if p[0] != "S1" else "S1", p[1] if p[0] in ("MAIN", "S1") else p[0])
    mean = {}
    for t in T: mean.setdefault(fam(t["id"]), []).append(t["seconds"])
    mean = {k: sum(v) / len(v) for k, v in mean.items()}
    rem = [(ph, e) for ph, e, _ in jobs if not done(root, e, ph)]
    known = sum(mean.get(fam(e), 0) for _, e in rem); unknown = sum(1 for _, e in rem if fam(e) not in mean)
    g = n_gpus()
    print(f"remaining jobs: {len(rem)}; with timing: {len(rem)-unknown} -> {known/3600:.1f} GPU-h ({known/3600/g:.1f} h wall on {g} GPU); "
          f"{unknown} jobs of families not yet timed")
