"""qwen4-panel: a load-settings panel for a Qwen4 GGUF in the llama.cpp web UI (Windows, Vulkan).

Starts llama-server in router mode with a one-section preset file and nothing loaded, then serves a small
panel (http://127.0.0.1:8079) next to the llama.cpp chat UI (http://127.0.0.1:8080, shown inside the panel).
The panel sets context length, KV cache type, VRAM margin, n-gram table (engram), mmap, MTP and its draft
length, parallel slots and "experts in RAM", plans where the layers go, and loads or unloads the model.

Why a panel: in llama.cpp b12992 the router's POST /models/load takes only a model name, so load-time settings
must come from the preset file. Applying settings = unload, rewrite the preset, GET /models?reload=1, load.

Usage: py -3.13 -I -u qwen4_panel.py [--model-dir DIR] [--tag NAME] [--level IQ1_M] [--engram IQ4_NL]
       [--llama-dir DIR] [--router-port 8080] [--panel-port 8079] [--no-browser]
"""
import argparse, json, os, re, struct, subprocess, sys, threading, time, urllib.error, urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--llama-dir", default=r"C:\llama.cpp")
ap.add_argument("--model-dir", default=r"C:\models\Qwen4-29B-A3B-Pruned-GGUF")
ap.add_argument("--level", default="IQ1_M")
ap.add_argument("--tag", default="Qwen4-29B-A3B-Pruned", help="backbone file name without -<level>.gguf")
ap.add_argument("--engram", default="IQ4_NL", help="n-gram table type to start with, e.g. IQ4_NL")
ap.add_argument("--engram-prefix", default="Qwen4-35B-A3B-engram-",
                help="engram\\<prefix><type>.gguf_file is the n-gram table file name")
# KV cache types llama-server b12992 accepts (--cache-type-k/-v); there is no 2-bit type
KV_BITS = {"f16": 16, "bf16": 16, "f8_e4m3": 8, "q8_0": 8.5, "q5_1": 6, "q5_0": 5.5, "iq4_nl": 4.5, "q4_1": 5, "q4_0": 4.5}
KV_TYPES =["f16", "bf16", "f8_e4m3", "q8_0", "q5_1", "q5_0", "iq4_nl", "q4_1", "q4_0"]
ap.add_argument("--kv-type", default="q8_0", choices=KV_TYPES)
ap.add_argument("--router-port", type=int, default=8080)
ap.add_argument("--panel-port", type=int, default=8079)
ap.add_argument("--no-browser", action="store_true")
args = ap.parse_args()

TAG = args.tag
MODEL_ID = f"{TAG}-{args.level}"
EXE = os.path.join(args.llama_dir, "llama-server.exe")
# Expected layout: <model-dir>\<tag>-<level>.gguf and <model-dir>\engram\<engram-prefix><type>.gguf_file
BACKBONE = os.path.join(args.model_dir, f"{TAG}-{args.level}.gguf")
ENGRAM_DIR = os.path.join(args.model_dir, "engram")
ENGRAM_PREFIX, ENGRAM_SUFFIX = args.engram_prefix, ".gguf_file"
INI = os.path.join(args.model_dir, "qwen4-panel-preset.ini")
SETTINGS = os.path.join(args.model_dir, "qwen4-panel-settings.json")
ROUTER = f"http://127.0.0.1:{args.router_port}"
# ple_ram: True = --lazy-mode off (whole n-gram table read into RAM at load);
#          False = --lazy-mode auto (tables > 4 GiB are memory-mapped, rows read from disk on demand, with prefetch)
# fit_margin: MiB --fit leaves free on the GPU (--fit-target; llama.cpp default 1024). Lower = VRAM filled further.
# (There is deliberately no KV-in-RAM option, --no-kv-offload: attention on the CPU was far too slow.)
# experts_ram: every routed expert in system RAM (computed by the CPU); the GPU keeps the shared part of the
#   model and the context (KV), for long contexts.
DEFAULTS = {"ctx": 16384, "mmap": False, "mtp": False, "draft": 2, "engram": args.engram, "kv": args.kv_type,
            "ple_ram": False, "fit_margin": 1024, "experts_ram": False, "parallel": 1}
# parallel: server slots (-np). One user needs 1; the server default (4) holds per-slot state for nothing.
# The -ot rule for experts_ram, in the form llama-fit-params writes for one layer, without the layer number
EXPERT_RULE = r"ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"
LIMITS = {"ctx": (1024, 1048576), "draft": (1, 8), "fit_margin": (0, 4096), "parallel": (1, 4)}


def engram_path(kind):
    return os.path.join(ENGRAM_DIR, f"{ENGRAM_PREFIX}{kind}{ENGRAM_SUFFIX}")


def engrams():
    """Engram (n-gram table) types present on disk, e.g. ["IQ4_NL", "Q2_0"].
    There is no 'none': qwen4exp creates per_layer_token_embd as a required tensor (llama.cpp a274a3948,
    src/models/qwen4exp.cpp), so the model does not load without a table."""
    try:
        names = os.listdir(ENGRAM_DIR)
    except OSError:
        return []
    return sorted(n[len(ENGRAM_PREFIX):-len(ENGRAM_SUFFIX)] for n in names
                  if n.startswith(ENGRAM_PREFIX) and n.endswith(ENGRAM_SUFFIX))


for f in (EXE, BACKBONE):
    if not os.path.exists(f):
        sys.exit(f"Missing file: {f}")
if not engrams():
    sys.exit(f"No engram file in {ENGRAM_DIR}")

lock = threading.Lock()   # one apply/unload at a time
busy = {"what": ""}
LAST = {"error": ""}      # why the last apply did not load (shown in the panel)

# Environment for the router and so for every model instance it starts.
# GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM: with ReBAR (ggml_vulkan logs rebar: 1) ggml-vulkan allocates every
# device buffer as host-visible VRAM, and Windows places part of large host-visible allocations in system memory
# while VRAM is free (llama.cpp issue #33498). Observed on an RDNA2 card: the model stopped at ~6 GiB of VRAM
# with 2 GiB of the card free and the rest in "shared" memory. Device-local buffers stay in VRAM.
ROUTER_ENV = {"GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM": "1"}
ROUTER_MARK = os.path.join(args.model_dir, "qwen4-panel-router.json")   # pid + env of the router this panel started
ROUTER_RT = {"proc": None, "env_ok": False}
ROUTER_LOG = os.path.join(args.model_dir, "qwen4-panel-router.log")    # router + instance log (see start_router)


def load_settings():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            s = json.load(f)
        s = {k: s.get(k, v) for k, v in DEFAULTS.items()}
    except (OSError, ValueError):
        s = dict(DEFAULTS)
    if s["engram"] not in engrams():
        s["engram"] = engrams()[0]
    if s["kv"] not in KV_TYPES:
        s["kv"] = args.kv_type
    return s


def save_settings(s):
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)


def validate(body):
    s = load_settings()
    if "ctx" in body:
        s["ctx"] = int(body["ctx"])
    if "draft" in body:
        s["draft"] = int(body["draft"])
    if "fit_margin" in body:
        s["fit_margin"] = int(body["fit_margin"])
    if "parallel" in body:
        s["parallel"] = int(body["parallel"])
    for k in ("mmap", "mtp", "ple_ram", "experts_ram"):
        if k in body:
            s[k] = bool(body[k])
    # MTP slows decoding when the experts are in RAM: verifying 2 tokens makes the CPU read ~2x the experts
    if s["experts_ram"]:
        s["mtp"] = False
    if "kv" in body:
        if body["kv"] not in KV_TYPES:
            raise ValueError(f"kv must be one of {KV_TYPES}")
        s["kv"] = body["kv"]
    if "engram" in body:
        if body["engram"] not in engrams():
            raise ValueError(f"engram must be one of {engrams()} (the model does not load without one)")
        s["engram"] = body["engram"]
    for k, (lo, hi) in LIMITS.items():
        if not lo <= s[k] <= hi:
            raise ValueError(f"{k} must be between {lo} and {hi}")
    return s


def write_ini(s, plan=None):
    """plan: a fit_plan() result. With one, its -ngl/-ot go into the preset and --fit is off (the plan already
    fits the real free VRAM); without one the server's own --fit places the layers."""
    lines = [
        "version = 1",
        "; Written by qwen4_panel.py on every apply - set values in the panel, not here.",
        f"[{MODEL_ID}]",
        f"model = {BACKBONE}",
        f"ple = {engram_path(s['engram'])}",
        f"cache-type-k = {s['kv']}",
        f"cache-type-v = {s['kv']}",
        "flash-attn = on",
        f"fit-target = {s['fit_margin']}",   # unused while fit is off; the panel reads the margin back from it
        "jinja = true",
        "reasoning-effort = default",
        f"ctx-size = {plan['ctx'] if plan else s['ctx']}",
        f"parallel = {s['parallel']}",
        f"load-mode = {'mmap' if s['mmap'] else 'none'}",
        f"lazy-mode = {'off' if s['ple_ram'] else 'auto'}",
    ]
    if s["mtp"]:
        lines += ["spec-type = draft-mtp", f"spec-draft-n-max = {s['draft']}"]
    if plan and plan.get("ngl") is not None:
        lines += ["fit = off", f"n-gpu-layers = {plan['ngl']}"]
        if plan.get("ot"):
            lines.append(f"override-tensor = {plan['ot']}")
    else:
        lines.append("fit = on")
    with open(INI, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def router(method, path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(ROUTER + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def model_status():
    try:
        m = next((d for d in router("GET", "/models", timeout=5).get("data", []) if d.get("id") == MODEL_ID), None)
    except (OSError, ValueError):
        return {"value": "router-down", "args": []}
    if not m:
        return {"value": "missing", "args": []}
    st = m.get("status", {})
    return {"value": st.get("value", "?"), "args": st.get("args", []), "failed": st.get("failed")}


def wait_status(wanted, timeout):
    end = time.time() + timeout
    while time.time() < end:
        v = model_status()["value"]
        if v in wanted:
            return v
        time.sleep(1)
    return model_status()["value"]


def do_unload():
    if model_status()["value"] in ("loaded", "loading", "sleeping"):
        router("POST", "/models/unload", {"model": MODEL_ID})
        wait_status({"unloaded", "missing"}, 60)


# ---- memory: where the loaded model sits (VRAM vs RAM) ----
# Windows performance counters through PowerShell: GPU dedicated memory of the whole adapter and of the model
# instance (the llama-server child that is not the router), plus the instance's private RAM.
MEM_PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$r = @{}
$a = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum
$r.gpu_used = [double]$a.Maximum
$os = Get-CimInstance Win32_OperatingSystem
$r.sys_total = [double]$os.TotalVisibleMemorySize * 1024
$r.sys_free = [double]$os.FreePhysicalMemory * 1024
# only the instance running this backbone: other llama-servers (e.g. LM Studio's) must not be counted as the model
$p = Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object { $_.CommandLine -notmatch '--models-preset' -and $_.CommandLine -like '*__BACKBONE__*' } | Select-Object -First 1
if ($p) {
  $pr = Get-Process -Id $p.ProcessId
  $r.pid = $p.ProcessId
  $r.ram_private = [double]$pr.PrivateMemorySize64
  $r.ram_ws = [double]$pr.WorkingSet64
  $d = (Get-Counter ('\GPU Process Memory(pid_' + $p.ProcessId + '*)\Dedicated Usage')).CounterSamples | Measure-Object CookedValue -Sum
  $r.vram = [double]$d.Sum
  # GPU allocations that live in system RAM ("shared GPU memory"); the GPU reads them over PCIe
  $sh = (Get-Counter ('\GPU Process Memory(pid_' + $p.ProcessId + '*)\Shared Usage')).CounterSamples | Measure-Object CookedValue -Sum
  $r.vram_shared = [double]$sh.Sum
}
$r | ConvertTo-Json -Compress
"""
mem_lock = threading.Lock()
mem_cache = {"t": 0.0, "data": None}
VRAM_TOTAL = {"bytes": 0}


def read_vram_total():
    """Total VRAM of the Vulkan device, from llama-server --list-devices ('Vulkan0: ... (10224 MiB, 9426 MiB free)')."""
    try:
        r = subprocess.run([EXE, "--list-devices"], capture_output=True, text=True, timeout=60)
        m = re.search(r"Vulkan0:.*?\((\d+) MiB", r.stdout + r.stderr)
        VRAM_TOTAL["bytes"] = int(m.group(1)) * 1024 * 1024 if m else 0
    except (OSError, subprocess.SubprocessError):
        VRAM_TOTAL["bytes"] = 0


def others_mib(max_age=3):
    """MiB of VRAM held by every process except the Qwen4 instance (adapter dedicated usage minus the
    instance's), rounded to 128 MiB. With the model unloaded this is what the model can't have.
    Why it matters: --fit trusts the driver's free figure (see vk_free_mib), which can exceed the real free space;
    the model's buffers then over-commit VRAM and Windows moves whole buffers into shared system memory
    (3.3 GiB observed, with 2.5 GiB of VRAM free afterwards), which the GPU reads over PCIe."""
    d = memory(max_age)
    used = d.get("gpu_used") or 0
    own = (d.get("vram") or 0) if d.get("pid") else 0
    return int(round(max(0, used - own) / 2**20 / 128)) * 128


def memory(max_age=3):
    with mem_lock:
        if mem_cache["data"] is not None and time.time() - mem_cache["t"] < max_age:
            return mem_cache["data"]
        try:
            ps = MEM_PS.replace("__BACKBONE__", os.path.basename(BACKBONE))
            r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
                               capture_output=True, text=True, timeout=20)
            d = json.loads(r.stdout.strip() or "{}")
        except (OSError, subprocess.SubprocessError, ValueError):
            d = {}
        d["vram_total"] = VRAM_TOTAL["bytes"]
        d["backbone"] = os.path.getsize(BACKBONE)
        mem_cache.update(t=time.time(), data=d)
        return d


# ---- fit plan: llama-fit-params dry run (no allocation) for given settings ----
# Output used: the plan line '-c N -ngl X [-ot "blk\.K\.ffn_...=CPU,..."]' and, with --fit-print on,
# 'Vulkan0 <model> <ctx> <compute>' / 'Host <model> <ctx> <compute>' in MiB.
# llama-fit-params does not accept --spec-type, so the MTP layer and draft context are not in the estimate.
FIT_EXE = os.path.join(args.llama_dir, "llama-fit-params.exe")
plan_lock = threading.Lock()
plan_cache = {}   # key -> (time, plan)


def tensor_sizes(path):
    """Tensor name -> bytes, read from a GGUF header (size = gap to the next tensor's data offset)."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        rd("I")
        n_tensors, n_kv = rd("Q"), rd("Q")
        fixed = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        align = 32

        def skip(t):
            if t == 8:
                f.seek(rd("Q"), 1)
            elif t == 9:
                et, n = rd("I"), rd("Q")
                if et in fixed:
                    f.seek(n * struct.calcsize(fixed[et]), 1)
                else:
                    for _ in range(n):
                        skip(et)
            else:
                f.seek(struct.calcsize(fixed[t]), 1)
        for _ in range(n_kv):
            key = f.read(rd("Q"))
            t = rd("I")
            if key == b"general.alignment" and t == 4:
                align = rd("I")
            else:
                skip(t)
        info = []
        for _ in range(n_tensors):
            name = f.read(rd("Q")).decode()
            f.seek(8 * rd("I"), 1)
            rd("I")
            info.append((rd("Q"), name))
        data = -(-f.tell() // align) * align
        end = f.seek(0, 2) - data
    info.sort()
    return {n: (info[i + 1][0] if i + 1 < len(info) else end) - o for i, (o, n) in enumerate(info)}


# Backbone tensor sizes, for what the fit plan moves to the CPU and for the MTP layer that
# llama-fit-params leaves out (checked: its 'model' figure = file - token_embd - blk.40).
try:
    TENSORS = tensor_sizes(BACKBONE)
except (OSError, ValueError, struct.error):
    TENSORS = {}
MTP_BLOCKS = {n.split(".")[1] for n in TENSORS if ".nextn." in n}
MTP_MIB = sum(v for n, v in TENSORS.items() if n.split(".")[1:2] and n.split(".")[1] in MTP_BLOCKS
              and n.startswith("blk.")) // 2**20
N_BLOCKS = len({n.split(".")[1] for n in TENSORS if n.startswith("blk.")})


def plan_key(s):
    return json.dumps({k: s[k] for k in ("ctx", "kv", "fit_margin", "engram", "ple_ram", "mtp", "experts_ram",
                                         "parallel")}, sort_keys=True)


def vk_free_mib():
    """Free VRAM as the Vulkan driver reports it right now: the figure --fit and llama-fit-params trust.
    On the RDNA2 card this was written on it is not the real free space and it moves: with the same model loaded
    and ~7.5 GiB in use it said 9426 MiB, then 6946 MiB four minutes later."""
    try:
        r = subprocess.run([EXE, "--list-devices"], capture_output=True, text=True, timeout=60)
        m = re.search(r"Vulkan0:.*?\((\d+) MiB, (\d+) MiB free", r.stdout + r.stderr)
        return int(m.group(2)) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


# The plan the loaded instance was started with (persisted, so a panel restart still shows it)
APPLIED_FILE = os.path.join(args.model_dir, "qwen4-panel-applied.json")
try:
    with open(APPLIED_FILE, encoding="utf-8") as f:
        APPLIED = json.load(f)
except (OSError, ValueError):
    APPLIED = {}


def fit_plan(s, fresh=False):
    """Placement for settings s, sized to the REAL free VRAM.
    The real free space = total - what other programs hold (performance counters). llama-fit-params is given
    --fit-target = (Vulkan's free figure at that moment) - (real free - margin - MTP reserve), so its plan fits
    the real space whatever the driver reports. The plan (-ngl/-ot) is then written into the preset with
    fit off, so the server's own load-time reading of the driver figure no longer matters.
    With a model loaded the figures are polluted by that instance: only the plan it was loaded with is shown."""
    skey = plan_key(s)
    # experts_ram needs no driver figure (no search), and others_mib leaves the loaded instance out,
    # so that plan is valid with a model loaded too
    if not s["experts_ram"] and model_status()["value"] in ("loaded", "loading", "sleeping"):
        if APPLIED.get("key") == skey and APPLIED.get("plan"):
            return APPLIED["plan"]
        return {"ok": False, "stale": True}
    others = others_mib(0 if fresh else 3)
    vk = vk_free_mib()
    key = json.dumps([skey, others, (vk or 0) // 128])
    with plan_lock:
        hit = plan_cache.get(key)
        if hit and not fresh and time.time() - hit[0] < 600:
            return hit[1]
        total = VRAM_TOTAL["bytes"] // 2**20
        base = [FIT_EXE, "-m", BACKBONE, "--shard", engram_path(s["engram"]), "-c", str(s["ctx"]),
                "-ctk", s["kv"], "-ctv", s["kv"], "-fa", "on", "--lazy-mode", "off" if s["ple_ram"] else "auto",
                "-np", str(s["parallel"])]
        try:
            # sizes first (the all-on-GPU estimate does not depend on the target)
            r2 = subprocess.run(base + ["--fit-target", "0", "--fit-print", "on"], capture_output=True, text=True, timeout=180)
            mem = {}
            for l in (r2.stdout + r2.stderr).splitlines():
                p = l.split()
                if len(p) == 4 and p[0] in ("Vulkan0", "Host") and all(x.isdigit() for x in p[1:]):
                    mem[p[0]] = [int(x) for x in p[1:]]
            if "Vulkan0" not in mem:
                return {"ok": False, "error": (r2.stdout + r2.stderr).strip()[-300:]}
            # llama-fit-params rejects --spec-type and leaves the MTP layer out: reserve its weights and its
            # one attention layer of KV (about a tenth of the 10 attention layers' KV)
            # MTP (common/speculative.cpp, a274a3948): the draft is a second llama_context with n_ctx = the target's,
            # so besides the MTP weights and its layer's KV it has its own compute buffers (~ the target's).
            gw, gc, gx = mem["Vulkan0"]
            mtp_mib = (MTP_MIB + gc // 10 + gx) if s["mtp"] else 0
            # Quantized KV + flash attention on Vulkan (ggml-vulkan.cpp, use_dequant_kv): for prompt batches of 64+
            # tokens one attention layer's whole K and V are expanded to f16 in a scratch buffer, allocated on first
            # use and as long as the context: ~ KV-at-f16 / 10 attention layers. Not in the load-time figures.
            bits = KV_BITS.get(s["kv"], 16)
            scratch_mib = int(gc * 16 / bits / 10) if bits < 16 else 0
            want = total - others - s["fit_margin"] - mtp_mib - scratch_mib     # MiB the main model may use on the GPU
            target = max(0, vk - want) if vk and total else s["fit_margin"] + mtp_mib
            if s["experts_ram"]:
                # no search: every layer on the GPU except the routed experts, which all go to the CPU
                line, out1 = f'-c {s["ctx"]} -ngl {N_BLOCKS + 1} -ot "{EXPERT_RULE}"', ""
            else:
                r1 = subprocess.run(base + ["--fit-target", str(target)], capture_output=True, text=True, timeout=180)
                out1 = r1.stdout + r1.stderr
                line = next((l.strip() for l in out1.splitlines() if l.strip().startswith("-c ")), "")
        except (OSError, subprocess.SubprocessError) as e:
            return {"ok": False, "error": str(e)}
        if not line:
            return {"ok": False, "error": out1.strip()[-300:]}
        ngl = re.search(r"-ngl (-?\d+)", line)
        ot = re.search(r'-ot "([^"]*)"', line)
        full, partial = set(), set()
        for rule in (ot.group(1).split(",") if ot else []):
            m = re.search(r"blk\\\.(\d+)\\\.", rule)
            if m:
                (full if "exps" in rule else partial).add(int(m.group(1)))
        partial -= full
        # Bytes the plan moves off the GPU: tensors matched by '=CPU' overrides, plus whole blocks below the
        # GPU start when -ngl is short (all = blocks + 1, e.g. -ngl 42 for 41). MTP tensors count only with MTP on.
        loaded = {n: v for n, v in TENSORS.items()
                  if s["mtp"] or not (n.startswith("blk.") and n.split(".")[1] in MTP_BLOCKS)}
        rules = [r.rpartition("=")[0] for r in (ot.group(1).split(",") if ot else []) if r.rpartition("=")[2].upper().startswith("CPU")]
        n_gl = int(ngl.group(1)) if ngl else -1
        gpu_start = max(N_BLOCKS + 1 - n_gl, 0) if n_gl >= 0 else 0   # -ngl -1 = every layer on the GPU
        moved = 0
        for n, v in loaded.items():
            low = n.startswith("blk.") and n.split(".")[1].isdigit() and int(n.split(".")[1]) < gpu_start
            if low or any(re.search(p, n) for p in rules):
                moved += v
        if s["experts_ram"]:
            full, partial = set(range(N_BLOCKS)), set()   # the blanket rule names no layer
        if TENSORS:
            full = {b for b in full if s["mtp"] or str(b) not in MTP_BLOCKS}
            partial = {b for b in partial if s["mtp"] or str(b) not in MTP_BLOCKS}
        # what stays on the GPU against what fits there (main model + MTP reserve vs real free - margin)
        need = gw + gc + gx + mtp_mib + scratch_mib - moved // 2**20
        room = total - others - s["fit_margin"]
        plan = {"ok": True, "experts_ram": s["experts_ram"], "over_mib": max(0, need - room) if total else 0,
                "scratch_mib": scratch_mib, "kv_f16_mib": int(gc * 16 / bits), "ngl": int(ngl.group(1)) if ngl else None, "cpu_layers": sorted(full),
                "partial_layers": sorted(partial), "gpu": mem["Vulkan0"], "host": mem.get("Host", [0, 0, 0]),
                "engram_mib": os.path.getsize(engram_path(s["engram"])) // 2**20, "line": line[:400],
                "moved_mib": moved // 2**20, "mtp_mib": mtp_mib, "sizes_known": bool(TENSORS), "low_layers": gpu_start,
                "others_mib": others, "vk_free_mib": vk, "real_free_mib": total - others, "target": target,
                "ot": ot.group(1) if ot else "", "ctx": int(re.search(r"-c (\d+)", line).group(1))}
        plan_cache[key] = (time.time(), plan)
        return plan


def do_unload_locked():
    with lock:
        busy["what"] = "unloading"
        try:
            do_unload()
        finally:
            busy["what"] = ""


def do_apply(s, load):
    with lock:
        busy["what"] = "applying"
        LAST["error"] = ""
        try:
            if s["experts_ram"]:
                # Isolation: with the
                # experts in RAM, everything else must fit the real free VRAM, or Windows pushes part of the KV
                # into system RAM. Such a setting is refused before anything is unloaded.
                busy["what"] = "planning"
                p = fit_plan(s, fresh=True)
                if p.get("ok") and p.get("over_mib", 0) > 0:
                    LAST["error"] = (f"Not loaded: with these settings the context does not fit in VRAM "
                                     f"({p['over_mib'] / 1024:.1f} GB over), part of the KV would end up in RAM. "
                                     "Lower the context or the KV type, or the VRAM margin.")
                    return
                busy["what"] = "applying"
            do_unload()
            if not ROUTER_RT["env_ok"]:
                busy["what"] = "restarting"
                restart_router()
            busy["what"] = "planning"
            time.sleep(1.5)   # let the old instance give its VRAM back before measuring the other programs
            try:
                plan = fit_plan(s, fresh=True)   # placement for exactly what is about to load
            except Exception:  # noqa: BLE001 - without a plan the server's own --fit decides, as before
                plan = None
            plan = plan if plan and plan.get("ok") else None
            APPLIED.clear()
            APPLIED.update(key=plan_key(s), plan=plan)
            try:
                with open(APPLIED_FILE, "w", encoding="utf-8") as f:
                    json.dump(APPLIED, f)
            except OSError:
                pass
            busy["what"] = "applying"
            write_ini(s, plan)
            router("GET", "/models?reload=1")
            if load:
                busy["what"] = "loading"
                router("POST", "/models/load", {"model": MODEL_ID})
        finally:
            busy["what"] = ""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj=None, ctype="application/json", raw=None):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:   # the page was reloaded or closed mid-request
            pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "qwen4_panel.html"), "rb") as f:
                html = f.read().replace(b"__ROUTER_PORT__", str(args.router_port).encode())
            return self.send(200, ctype="text/html; charset=utf-8", raw=html)
        if self.path == "/api/memory":
            # Weights placed on the CPU sit in pinned (Vulkan host) memory, which Windows also counts as the
            # process's "shared GPU memory": token_embd always, plus the experts the applied plan moved.
            # Only shared memory beyond that is GPU buffers pushed out of VRAM.
            d = dict(memory())
            exp = TENSORS.get("token_embd.weight", 0)
            st = model_status()
            plan = APPLIED.get("plan") or {}
            if "--n-gpu-layers" in st.get("args", []) and plan:
                exp += (plan.get("moved_mib") or 0) * 2**20
            d["expected_shared"] = exp
            # The real allocations of this load, from the instance's own log lines (empty if the router is not
            # logging to the file yet). Isolation check: Vulkan0 buffers should all be dedicated VRAM.
            a = st.get("args", [])
            port = a[a.index("--port") + 1] if "--port" in a else None
            d["buffers"] = load_buffers(port) if st.get("value") in ("loaded", "sleeping") else {}
            d["last_req"] = last_request(port) if st.get("value") in ("loaded", "sleeping") else {}
            return self.send(200, d)
        if self.path == "/api/state":
            return self.send(200, {"settings": load_settings(), "status": model_status(), "busy": busy["what"],
                                   "router_env_ok": ROUTER_RT["env_ok"],
                                   "model": MODEL_ID, "limits": LIMITS, "engrams": engrams(), "kv_types": KV_TYPES,
                                   "engram_sizes": {k: os.path.getsize(engram_path(k)) for k in engrams()},
                                   "expert_rule": EXPERT_RULE, "last_error": LAST["error"]})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/apply":
                s = validate(body)
                # Save now, not after the unload: the panel polls settings and must not snap back meanwhile
                save_settings(s)
                threading.Thread(target=do_apply, args=(s, bool(body.get("load", True))), daemon=True).start()
                return self.send(202, {"ok": True, "settings": s})
            if self.path == "/api/plan":
                return self.send(200, fit_plan(validate(body)))
            if self.path == "/api/unload":
                threading.Thread(target=do_unload_locked, daemon=True).start()
                return self.send(202, {"ok": True})
            self.send(404, {"error": "not found"})
        except (ValueError, TypeError) as e:
            self.send(400, {"error": str(e)})
        except (OSError, urllib.error.URLError) as e:
            self.send(502, {"error": f"router: {e}"})


def start_router():
    """Start the router with ROUTER_ENV (its model instances inherit the router's environment; a preset cannot
    set environment variables per model) and record which environment it got."""
    cmd = [EXE, "--models-preset", INI, "--no-models-autoload", "--models-max", "1", "--port", str(args.router_port)]
    print("Router :", " ".join(f'"{c}"' if " " in c else c for c in cmd),
          " ".join(f"[{k}={v}]" for k, v in ROUTER_ENV.items()), flush=True)
    # The router (and the model instances it forwards) log straight into a file, independent of this helper's
    # life, so the panel can read the real buffer sizes of each load; tail_log() echoes it to this console.
    log = open(ROUTER_LOG, "wb")
    proc = subprocess.Popen(cmd, env={**os.environ, **ROUTER_ENV}, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    ROUTER_RT.update(proc=proc, env_ok=True)
    try:
        with open(ROUTER_MARK, "w", encoding="utf-8") as f:
            json.dump({"pid": proc.pid, "env": ROUTER_ENV, "log": ROUTER_LOG}, f)
    except OSError:
        pass
    for _ in range(60):
        if model_status()["value"] != "router-down":
            break
        time.sleep(1)


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def tail_log():
    """Echo the router log to this console (from its end at start-up), like the router's own output was before."""
    pos = os.path.getsize(ROUTER_LOG) if os.path.exists(ROUTER_LOG) else 0
    while True:
        try:
            size = os.path.getsize(ROUTER_LOG)
            if size < pos:
                pos = 0   # a new router truncated the file
            if size > pos:
                with open(ROUTER_LOG, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                pos += len(chunk)
                sys.stdout.write(chunk.decode("utf-8", "replace"))
                sys.stdout.flush()
        except OSError:
            pass
        time.sleep(0.5)


BUF_LINE = re.compile(r"\[\s*(\d+)\].*?\b(\w+)\s+(model|KV|compute|RS|rotation|output|ple)\s+buffer size\s*=\s*([\d.]+)\s*MiB")


def load_buffers(port):
    """Buffer sizes (MiB) the instance on `port` reported in its last load, from the router log:
    {"Vulkan0": {"model": .., "KV": .., "compute": ..}, "Vulkan_Host": {...}, "CPU": {...}}. Lines of an earlier
    load on the same port are dropped when a new 'loaded meta data' line for it appears."""
    out = {}
    try:
        with open(ROUTER_LOG, "rb") as f:
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return out
    for raw in text.splitlines():
        line = ANSI.sub("", raw)
        if not port or not re.search(rf"\[\s*{port}\]", line):
            continue
        if "loaded meta data" in line:
            out = {}
        m = BUF_LINE.search(line)
        if m:
            dev, kind, mib = m.group(2), m.group(3), float(m.group(4))
            out.setdefault(dev, {})
            out[dev][kind] = out[dev].get(kind, 0) + mib
    return out


REQ_PROMPT = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens .*?([\d.]+) tokens per second")
REQ_GEN = re.compile(r"\|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens .*?([\d.]+) tokens per second")
REQ_DRAFT = re.compile(r"draft acceptance =\s*([\d.]+) .*?mean len =\s*([\d.]+)")
REQ_STOP = re.compile(r"stop processing: n_tokens =\s*(\d+)")


def last_request(port):
    """The instance's last finished request, from its own timing lines in the router log:
    prompt tokens processed (and speed), tokens taken from the prompt cache, answer tokens (and speed), and the
    MTP draft acceptance. cached = total tokens at the end - generated - processed: when a follow-up re-uses the
    conversation already in the cache, most of its prompt is cached and not processed again."""
    if not port:
        return {}
    try:
        with open(ROUTER_LOG, "rb") as f:
            f.seek(max(0, os.path.getsize(ROUTER_LOG) - 400_000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return {}
    cur, last = {}, {}
    for raw in lines:
        line = ANSI.sub("", raw)
        if not re.search(rf"\[\s*{port}\]", line):
            continue
        if m := REQ_PROMPT.search(line):
            cur = {"prompt_n": int(m.group(2)), "prompt_tps": float(m.group(3))}
        elif (m := REQ_GEN.search(line)) and cur:
            cur.update(gen_n=int(m.group(2)), gen_tps=float(m.group(3)))
        elif (m := REQ_DRAFT.search(line)) and cur:
            cur.update(accept=float(m.group(1)), mean_len=float(m.group(2)))
        elif (m := REQ_STOP.search(line)) and cur:
            cur["cached_n"] = max(0, int(m.group(1)) - cur.get("gen_n", 0) - cur["prompt_n"] - 1)
            last, cur = cur, {}
    return last


def restart_router():
    """Stop the running router (and anything it started) and start it again with ROUTER_ENV."""
    pid = router_pid()
    if pid:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    for _ in range(30):
        if model_status()["value"] == "router-down":
            break
        time.sleep(0.5)
    start_router()


def main():
    s = load_settings()
    write_ini(s, APPLIED.get("plan") if APPLIED.get("key") == plan_key(s) else None)
    read_vram_total()
    if model_status()["value"] != "router-down":
        # A router from an earlier panel run is still up (maybe with the model loaded): attach, don't restart it
        print(f"Router : already running on port {args.router_port}, attaching (the loaded model stays)", flush=True)
        try:
            with open(ROUTER_MARK, encoding="utf-8") as f:
                mark = json.load(f)
        except (OSError, ValueError):
            mark = {}
        # "ok" = started by this panel with the ReBAR fix and logging into ROUTER_LOG
        ROUTER_RT["env_ok"] = (mark.get("pid") == router_pid() and mark.get("env") == ROUTER_ENV
                               and mark.get("log") == ROUTER_LOG)
        if not ROUTER_RT["env_ok"]:
            print("Router : started without the ReBAR fix or the log file; the next Apply restarts it", flush=True)
        # Reload the preset only when nothing is loaded: a reload unloads a running model whose preset changed,
        # which would cut off an answer mid-generation. With a model loaded, the next Apply reloads anyway.
        if model_status()["value"] in ("unloaded", "missing"):
            try:
                router("GET", "/models?reload=1")
            except (OSError, ValueError):
                pass
    else:
        start_router()
    threading.Thread(target=tail_log, daemon=True).start()
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", args.panel_port), Handler)
        url = f"http://localhost:{args.panel_port}"
        print(f"Panel  : {url}   (chat UI alone: http://localhost:{args.router_port})", flush=True)
        if ROUTER_RT["proc"]:
            print("Nothing is loaded. Set the options in the panel and press Load.", flush=True)
        print("Ctrl-C here (or closing this window) unloads the model and stops everything.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            do_unload()
        except Exception:  # noqa: BLE001
            pass
        # /T also ends model instances the router started, so nothing keeps holding VRAM
        pid = router_pid() or (ROUTER_RT["proc"].pid if ROUTER_RT["proc"] else 0)
        if pid:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
        print("Stopped.", flush=True)


def router_pid():
    """PID of the process listening on the router port (used when this run attached to an existing router)."""
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                            f"(Get-NetTCPConnection -LocalPort {args.router_port} -State Listen | "
                            "Select-Object -First 1).OwningProcess"], capture_output=True, text=True, timeout=20)
        return int(r.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


if __name__ == "__main__":
    main()
