/**
 * Python scripts the crew runs inside the Colab kernel. Inputs arrive as NW_* environment variables.
 * Each script prints exactly one JSON result between @@NIGHTWATCH@@ markers.
 */

const PRELUDE = `
import json, os, shlex, signal, subprocess, sys, tarfile, time
MARK = "@@NIGHTWATCH@@"
RUN = "/content/run"
PIDF = RUN + "/train.pid"
ATTF = RUN + "/train.attempt"
os.makedirs(RUN, exist_ok=True)

def done(result):
    print(MARK + json.dumps(result, default=str) + MARK)

def trainer_pid():
    try:
        pid = int(open(PIDF).read().strip())
    except (OSError, ValueError):
        return None
    try:
        with open(f"/proc/{pid}/stat") as fh:
            state = fh.read().split()[2]
        if state == "Z":
            os.waitpid(pid, os.WNOHANG)
            return None
        return pid
    except (OSError, IndexError):
        return None

def extract(tar_path, dest):
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)
`;

export const PREFLIGHT = `${PRELUDE}
import shutil
result = {}
tarball = os.environ["NW_TARBALL"]
if os.path.isdir("/content/mission"):
    shutil.rmtree("/content/mission")
extract(tarball, "/content")
marker = RUN + "/.deps-ok"
if not os.path.exists(marker):
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "/content/mission/requirements-gpu.txt"], capture_output=True, text=True)
    result["pip_exit"] = pip.returncode
    result["pip_tail"] = pip.stderr[-1500:]
    if pip.returncode == 0:
        open(marker, "w").write("ok")
probe_code = (
    "import json, torch, transformers, peft, bitsandbytes\\n"
    "ok = torch.cuda.is_available()\\n"
    "print(json.dumps({'cuda': ok, 'gpu': torch.cuda.get_device_name(0) if ok else None,"
    " 'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if ok else 0,"
    " 'bf16': bool(ok and torch.cuda.is_bf16_supported()), 'torch': torch.__version__,"
    " 'transformers': transformers.__version__, 'peft': peft.__version__, 'bitsandbytes': bitsandbytes.__version__}))"
)
probe = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
result["probe_exit"] = probe.returncode
if probe.returncode == 0:
    result.update(json.loads(probe.stdout.strip().splitlines()[-1]))
else:
    result["probe_error"] = probe.stderr[-1500:]
disk = shutil.disk_usage("/content")
result["disk_free_gb"] = round(disk.free / 2**30, 1)
done(result)
`;

export const LAUNCH = `${PRELUDE}
attempt = os.environ["NW_ATTEMPT"]
out_dir = os.environ["NW_OUTPUT_DIR"]
resume = os.environ["NW_RESUME"]
restore = os.environ.get("NW_RESTORE_TAR", "")
pid = trainer_pid()
current = open(ATTF).read().strip() if os.path.exists(ATTF) else ""
if pid and current == attempt:
    done({"alreadyRunning": True, "pid": pid, "attempt": attempt})
else:
    if pid:
        os.killpg(pid, signal.SIGTERM)
        time.sleep(5)
    os.makedirs(out_dir, exist_ok=True)
    if restore and os.path.exists(restore):
        extract(restore, out_dir)
    cfg = f"{RUN}/config-{attempt}.json"
    with open(cfg, "w") as fh:
        fh.write(os.environ["NW_CONFIG_JSON"])
    for stale in (RUN + "/exit_code", RUN + "/heartbeat.json"):
        if os.path.exists(stale):
            os.remove(stale)
    log = f"{RUN}/train-{attempt}.log"
    cmd = (
        "cd /content/mission && python work/train.py"
        f" --config {shlex.quote(cfg)} --train data/clean/train.jsonl --eval data/eval.jsonl"
        f" --output-dir {shlex.quote(out_dir)} --resume-from {shlex.quote(resume)}"
        f" --heartbeat {RUN}/heartbeat.json > {shlex.quote(log)} 2>&1; echo $? > {RUN}/exit_code"
    )
    proc = subprocess.Popen(["bash", "-c", cmd], start_new_session=True)
    open(PIDF, "w").write(str(proc.pid))
    open(ATTF, "w").write(attempt)
    done({"launched": True, "pid": proc.pid, "attempt": attempt, "log": log})
`;

export const PROBE = `${PRELUDE}
import re
attempt = os.environ["NW_ATTEMPT"]
out_dir = os.environ["NW_OUTPUT_DIR"]
current = open(ATTF).read().strip() if os.path.exists(ATTF) else ""
result = {"attempt": current, "alive": bool(trainer_pid()) and current == attempt}
try:
    result["exit_code"] = int(open(RUN + "/exit_code").read().strip())
except (OSError, ValueError):
    result["exit_code"] = None
try:
    result["heartbeat"] = json.load(open(RUN + "/heartbeat.json"))
    result["heartbeat_age_sec"] = round(time.time() - os.path.getmtime(RUN + "/heartbeat.json"))
except (OSError, ValueError):
    result["heartbeat"] = None
log = f"{RUN}/train-{attempt}.log"
try:
    with open(log, errors="replace") as fh:
        lines = fh.read().splitlines()
    result["log_tail"] = "\\n".join(lines[-60:])[-6000:]
except OSError:
    result["log_tail"] = ""
ckpts = []
if os.path.isdir(out_dir):
    for name in os.listdir(out_dir):
        m = re.fullmatch(r"checkpoint-(\\d+)", name)
        if m and os.path.isdir(os.path.join(out_dir, name)):
            ckpts.append({"name": name, "step": int(m.group(1))})
ckpts.sort(key=lambda c: c["step"])
result["checkpoints"] = ckpts
evals = []
if ckpts:
    try:
        state = json.load(open(os.path.join(out_dir, ckpts[-1]["name"], "trainer_state.json")))
        evals = [{"step": e["step"], "eval_loss": e["eval_loss"]} for e in state.get("log_history", []) if "eval_loss" in e]
        result["best_model_checkpoint"] = state.get("best_model_checkpoint")
    except (OSError, ValueError, KeyError):
        pass
result["evals"] = evals[-20:]
smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
if smi.returncode == 0 and smi.stdout.strip():
    used, total, util = [x.strip() for x in smi.stdout.strip().splitlines()[0].split(",")]
    result["gpu"] = {"mem_used_mb": int(used), "mem_total_mb": int(total), "util_pct": int(util)}
done(result)
`;

export const PACK = `${PRELUDE}
src = os.environ["NW_CKPT_PATH"]
dest = os.environ["NW_PACK_PATH"]
os.makedirs(os.path.dirname(dest), exist_ok=True)
with tarfile.open(dest, "w") as tf:
    tf.add(src, arcname=os.path.basename(src))
done({"packed": dest, "bytes": os.path.getsize(dest)})
`;

export const EVALUATE = `${PRELUDE}
checkpoints = json.loads(os.environ["NW_CHECKPOINTS"])
config = os.environ["NW_CONFIG_PATH"]
if os.environ.get("NW_CONFIG_JSON"):
    with open(config, "w") as fh:
        fh.write(os.environ["NW_CONFIG_JSON"])
for tar_path in json.loads(os.environ.get("NW_RESTORE_TARS", "[]")):
    extract(tar_path, os.environ["NW_RESTORE_DIR"])
limit = int(os.environ.get("NW_EVAL_ROWS", "0") or 0)
os.makedirs(RUN + "/eval", exist_ok=True)
gold = "data/eval.jsonl"
if limit > 0:
    with open("/content/mission/data/eval.jsonl") as fh:
        rows = [line for line in fh if line.strip()][:limit]
    gold = RUN + "/eval/gold-subset.jsonl"
    with open(gold, "w") as fh:
        fh.writelines(rows)
scores = []
for ckpt in checkpoints:
    name = ckpt.rstrip("/").replace("/", "_")
    out = f"{RUN}/eval/{name}.jsonl"
    proc = subprocess.run(
        [sys.executable, "work/evaluate.py", "--checkpoint", ckpt, "--config", config, "--gold", gold, "--out", out],
        cwd="/content/mission", capture_output=True, text=True, timeout=3600,
    )
    entry = {"checkpoint": ckpt, "exit": proc.returncode}
    if proc.returncode == 0:
        try:
            entry.update(json.loads(proc.stdout.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            entry["error"] = "evaluate.py printed no JSON"
    else:
        entry["error"] = proc.stderr[-1500:]
    scores.append(entry)
done({"scores": scores})
`;

export const KILL_TRAINER = `${PRELUDE}
pid = trainer_pid()
if pid:
    os.killpg(pid, signal.SIGKILL)
done({"killed": pid})
`;
