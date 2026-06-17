"""Build a self-contained Kaggle notebook for Qwen2.5-1.5B reasoning+agentic LoRA on T4 x2.

All code is inlined in cells (per CLAUDE.md: no external .py imports on Kaggle).
Multi-GPU via `accelerate launch` of a script created with %%writefile (also per
CLAUDE.md: notebook_launcher causes CUDA fork errors).
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "qwen-reasoning-train.ipynb"

cells = []


def md(text: str):
    cells.append(
        {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
    )


def code(text: str):
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(keepends=True),
        }
    )


# -- 1. Title / recipe ----------------------------------------------------
md(
    """# Qwen2.5-1.5B Reasoning + Agentic LoRA — Kaggle T4x2

Runs a full reasoning + agentic LoRA fine-tune of `Qwen/Qwen2.5-1.5B-Instruct`
on Kaggle's free T4 x2, then evaluates on an MMLU subset and a SWE-bench Lite
patch-quality proxy. Activation hooks dump per-layer neuron-magnitude shifts
for later interpretability.

**Multi-GPU**: `accelerate launch` with DDP across both T4s (CLAUDE.md
explicitly forbids `notebook_launcher` on Kaggle — CUDA fork errors). The
training script is materialized via `%%writefile` so it lives next to the
notebook with no external imports.

**Settings**: fp16 (T4 is sm_75 / Turing, no native bf16), gradient
checkpointing, LoRA r=16 on all attention + MLP projections.
"""
)

# -- 2. Install -----------------------------------------------------------
# IMPORTANT: Kaggle's preinstalled torch 2.10 dropped Pascal (sm_60 / P100)
# support, but Kaggle still hands out P100 to many runs. We force-install
# torch 2.5.1+cu121 which supports sm_60 through sm_120 — works on P100, T4,
# T4x2, A100, etc. equally. This is a 2GB download but it makes the notebook
# robust to whatever GPU Kaggle assigns.
code(
    """!pip install -q --force-reinstall --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3
!pip install -q "transformers>=4.46,<4.50" "trl>=0.12" "peft>=0.13" "accelerate>=1.0" "datasets>=3.0"
import warnings; warnings.filterwarnings("ignore")
import torch, transformers
print("torch:", torch.__version__, "transformers:", transformers.__version__)
"""
)

# -- 3. Hardware ----------------------------------------------------------
code(
    """import torch, subprocess, sys
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("gpus:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  {i}: {p.name}  {p.total_memory/1e9:.1f} GB  sm_{p.major}{p.minor}")
# Hard fail early if torch can't talk to the assigned GPU (e.g. sm_60 / Pascal
# vs torch 2.10 which dropped Pascal). Better one clear error than 100 lines
# of torture later.
assert torch.cuda.is_available(), "no cuda"
x = torch.zeros(1, device="cuda"); _ = (x + 1).cpu()
print("cuda smoke test: OK")
print(subprocess.check_output(["nvidia-smi"]).decode().split("\\n")[7])
"""
)

# -- 4. Data gen (inline) -------------------------------------------------
code(
    """# Synthetic reasoning + agentic SFT data — saved to /kaggle/working/data
import json, random, re
from pathlib import Path
from datasets import load_dataset

random.seed(0)
DATA = Path("/kaggle/working/data")
DATA.mkdir(parents=True, exist_ok=True)

SYS_REASON = ("You are a careful reasoner. Think step by step inside <think>...</think>, "
              "then give the final answer after </think>. Keep the final answer crisp.")
SYS_AGENT = ("You are a coding agent. Read the issue, locate the relevant files, "
             "and produce a unified diff patch. Reason briefly inside <think>...</think>, "
             "then output the patch in a ```diff fenced block.")

def fmt(sys_, user, asst):
    return {"messages": [
        {"role": "system", "content": sys_},
        {"role": "user", "content": user},
        {"role": "assistant", "content": asst},
    ]}

# 1500 GSM8K
ds = load_dataset("openai/gsm8k", "main", split="train")
ix = random.sample(range(len(ds)), 1500)
gsm = []
for i in ix:
    ex = ds[i]; q = ex["question"].strip(); a = ex["answer"]
    if "####" in a:
        r, fin = a.rsplit("####", 1); r=r.strip(); fin=fin.strip()
    else:
        r, fin = a.strip(), ""
    gsm.append(fmt(SYS_REASON, q, f"<think>\\n{r}\\n</think>\\nFinal answer: {fin}"))

# 1500 MetaMathQA
ds = load_dataset("meta-math/MetaMathQA", split="train")
ix = random.sample(range(len(ds)), 1500)
mm = []
for i in ix:
    ex = ds[i]; q = ex["query"].strip(); a = ex["response"].strip()
    m = re.search(r"The answer is:\\s*(.+?)\\s*$", a)
    fin = m.group(1) if m else ""
    r = a if not m else a[:m.start()].strip()
    mm.append(fmt(SYS_REASON, q, f"<think>\\n{r}\\n</think>\\nFinal answer: {fin}"))

# 200 SWE-bench train (NOT Lite — that is held out for eval)
ds = load_dataset("princeton-nlp/SWE-bench", split="train")
ix = random.sample(range(len(ds)), 200)
swe = []
for i in ix:
    ex = ds[i]; problem = ex["problem_statement"].strip()[:3500]
    patch = ex["patch"].strip()[:3000]
    files = sorted(set(re.findall(r"^(?:---|\\+\\+\\+) [ab]/(.+)$", patch, re.MULTILINE)))[:8]
    reasoning = (f"Repo: {ex['repo']}\\nLikely files to edit: "
                 f"{', '.join(files) if files else 'unclear'}.\\nMinimal patch follows.")
    asst = f"<think>\\n{reasoning}\\n</think>\\n```diff\\n{patch}\\n```"
    swe.append(fmt(SYS_AGENT, f"Repo: {ex['repo']}\\n\\nIssue:\\n{problem}", asst))

parts = gsm + mm + swe
random.shuffle(parts)
train, val = parts[:int(0.97*len(parts))], parts[int(0.97*len(parts)):]
(DATA/"train.jsonl").write_text("\\n".join(json.dumps(x) for x in train))
(DATA/"val.jsonl").write_text("\\n".join(json.dumps(x) for x in val))
print(f"train={len(train)} val={len(val)}")
"""
)

# -- 5. Probe set ---------------------------------------------------------
code(
    '''PROBES = [
    "Solve step by step: A train leaves Boston at 9am at 60mph. Another leaves NY at 10am at 80mph. They are 200 miles apart. When do they meet?",
    "Step by step, compute (47 * 23) + 119 - 8 / 2.",
    "Outline a plan to fix a Python bug where requests.get() hangs intermittently.",
    "Write a unified diff that adds input validation to a function `def divide(a,b): return a/b`.",
    "What is the capital of France?",
    "Translate to French: The cat is on the mat.",
]
import json
from pathlib import Path
Path("/kaggle/working/probes.json").write_text(json.dumps(PROBES))
print("probes saved")
'''
)

# -- 6. Train script (writefile) -----------------------------------------
code(
    '''%%writefile /kaggle/working/train.py
"""Multi-GPU LoRA SFT for Qwen2.5-1.5B on Kaggle T4 x2 via accelerate launch."""
from __future__ import annotations
import json, os, time
from pathlib import Path
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
WORK = Path("/kaggle/working")
OUT_DIR = WORK / "checkpoints" / "qwen15b-reasoning-lora"
ACT = WORK / "activations"; ACT.mkdir(parents=True, exist_ok=True)
LOGS = WORK / "logs"; LOGS.mkdir(parents=True, exist_ok=True)

# --- Activation hook utilities --------------------------------------------
def select_layers(model, n=6):
    blocks = model.model.layers
    L = len(blocks)
    idxs = [int(round(i*(L-1)/(n-1))) for i in range(n)]
    return [(f"layer{i}.mlp.down_proj", blocks[i].mlp.down_proj) for i in idxs]

class ActivationProbe:
    def __init__(self, model):
        self.layers = select_layers(model)
        self.handles = []; self.buffers = {}
    def _hook(self, name):
        buf = self.buffers.setdefault(name, [])
        def fn(_m, _i, out):
            if isinstance(out, tuple): out = out[0]
            with torch.no_grad():
                buf.append(out[:, -1, :].detach().to("cpu", dtype=torch.float32))
        return fn
    def __enter__(self):
        for n, m in self.layers:
            self.handles.append(m.register_forward_hook(self._hook(n)))
        return self
    def __exit__(self, *a):
        for h in self.handles: h.remove()
    def summary(self):
        out = {}
        for n in self.buffers:
            s = torch.cat(self.buffers[n], dim=0)
            ma = s.abs().mean(dim=0)
            tv, ti = ma.topk(min(32, ma.numel()))
            out[n] = {
                "n_probes": int(s.shape[0]), "hidden": int(s.shape[1]),
                "mean_abs_overall": float(s.abs().mean()),
                "max_abs_overall": float(s.abs().max()),
                "top_neurons": [{"idx": int(i), "mean_abs": float(v)}
                                for v,i in zip(tv.tolist(), ti.tolist())],
                "per_neuron_mean_abs": ma.tolist(),
            }
        return out

# --- main -----------------------------------------------------------------
def main():
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    if is_main: print(f"[train] cuda={torch.cuda.is_available()} gpus={torch.cuda.device_count()}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    if is_main: print(f"[train] loading {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Probe BASE on rank 0 only
    if is_main:
        print("[train] capturing BASE activations")
        model.cuda()
        probes = json.loads((WORK/"probes.json").read_text())
        with ActivationProbe(model) as p:
            with torch.no_grad():
                for txt in probes:
                    ids = tok(txt, return_tensors="pt").to(model.device)
                    model(**ids)
        (ACT/"base_activations.json").write_text(json.dumps(p.summary()))
        model.cpu(); torch.cuda.empty_cache()

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    )
    model = get_peft_model(model, lora)
    if is_main: model.print_trainable_parameters()

    train_ds = load_dataset("json", data_files=str(WORK/"data"/"train.jsonl"), split="train")
    val_ds = load_dataset("json", data_files=str(WORK/"data"/"val.jsonl"), split="train")
    if is_main: print(f"[train] train={len(train_ds)} val={len(val_ds)}")

    max_steps = int(os.environ.get("MAX_STEPS", "0"))
    cfg = SFTConfig(
        output_dir=str(OUT_DIR),
        num_train_epochs=1 if max_steps == 0 else 999,
        max_steps=max_steps if max_steps > 0 else -1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
        weight_decay=0.0, max_grad_norm=1.0,
        logging_steps=10, save_steps=500, save_total_limit=1,
        eval_strategy="no", fp16=True, bf16=False, report_to="none", seed=0,
        max_length=1024, packing=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(model=model, args=cfg,
                         train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok)

    if is_main:
        log_f = open(LOGS/"train_log.jsonl", "w")
        class Jl(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                if logs is None: return
                logs = dict(logs); logs["step"] = state.global_step; logs["t"] = time.time()
                log_f.write(json.dumps(logs)+"\\n"); log_f.flush()
        trainer.add_callback(Jl())

    if is_main: print("[train] starting")
    t0 = time.time()
    trainer.train()
    if is_main: print(f"[train] done in {time.time()-t0:.1f}s")

    if is_main:
        trainer.save_model(str(OUT_DIR))
        tok.save_pretrained(str(OUT_DIR))

    # Probe TUNED on rank 0
    if is_main:
        print("[train] capturing TUNED activations")
        model.eval()
        probes = json.loads((WORK/"probes.json").read_text())
        with ActivationProbe(model) as p:
            with torch.no_grad():
                for txt in probes:
                    ids = tok(txt, return_tensors="pt").to(next(model.parameters()).device)
                    model(**ids)
        (ACT/"tuned_activations.json").write_text(json.dumps(p.summary()))
        print("[train] artifacts saved")

if __name__ == "__main__":
    main()
'''
)

# -- 7. Accelerate config + launch (auto-detect GPU count) ---------------
code(
    '''import subprocess, os, torch
from pathlib import Path

n_gpu = torch.cuda.device_count()
print(f"detected {n_gpu} GPUs")

dist_type = "MULTI_GPU" if n_gpu > 1 else "NO"
accel_yaml = f"""compute_environment: LOCAL_MACHINE
distributed_type: {dist_type}
mixed_precision: fp16
num_machines: 1
num_processes: {max(n_gpu, 1)}
use_cpu: false
machine_rank: 0
main_training_function: main
rdzv_backend: static
same_network: true
tpu_use_cluster: false
tpu_use_sudo: false
"""
Path("/kaggle/working/accel.yaml").write_text(accel_yaml)
print(accel_yaml)

# DDP via accelerate launch (NOT notebook_launcher per CLAUDE.md — CUDA fork errors).
env = {**os.environ}
# env["MAX_STEPS"] = "20"  # uncomment for smoke test
p = subprocess.run(
    ["accelerate", "launch",
     "--config_file", "/kaggle/working/accel.yaml",
     "/kaggle/working/train.py"],
    env=env,
)
print("rc:", p.returncode)
assert p.returncode == 0, "training failed"
'''
)

# -- 9. MMLU eval ---------------------------------------------------------
code(
    '''# MMLU subset eval — base vs tuned, log-prob scoring
import json, random, time
from collections import Counter, defaultdict
from pathlib import Path
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK = Path("/kaggle/working")
RESULTS = WORK / "results"; RESULTS.mkdir(exist_ok=True)
BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = WORK/"checkpoints"/"qwen15b-reasoning-lora"
DEVICE = "cuda:0"
LETTERS = ["A","B","C","D"]

SUBJECTS = [
    "high_school_mathematics","elementary_mathematics","high_school_physics",
    "high_school_chemistry","high_school_biology","high_school_computer_science",
    "computer_security","machine_learning","college_mathematics","abstract_algebra",
    "philosophy","logical_fallacies","professional_law","management","marketing",
    "global_facts","miscellaneous","high_school_world_history",
]

ds = load_dataset("cais/mmlu", "all", split="test")
rng = random.Random(0)
buckets = defaultdict(list)
for i, ex in enumerate(ds):
    if ex["subject"] in SUBJECTS: buckets[ex["subject"]].append(i)
examples = []
for s, ids in buckets.items():
    rng.shuffle(ids)
    for i in ids[:14]:
        ex = ds[i]
        examples.append({"subject": ex["subject"], "question": ex["question"],
                         "choices": list(ex["choices"]), "answer": int(ex["answer"])})
rng.shuffle(examples)
print(f"MMLU subset: {len(examples)} questions")

def fmt(ex):
    s = ["The following is a multiple-choice question. Respond with only the letter of the correct answer.","",
         f"Question: {ex['question']}"]
    for L,c in zip(LETTERS, ex["choices"]): s.append(f"{L}. {c}")
    s.append("Answer:"); return "\\n".join(s)

@torch.no_grad()
def score(model, tok, ex):
    ids = tok(fmt(ex), return_tensors="pt").to(DEVICE)
    out = model(**ids)
    lp = torch.log_softmax(out.logits[0,-1,:].float(), dim=-1)
    sc = []
    for L in LETTERS:
        a = tok(" "+L, add_special_tokens=False).input_ids
        b = tok(L, add_special_tokens=False).input_ids
        c = []
        if len(a)==1: c.append(lp[a[0]].item())
        if len(b)==1: c.append(lp[b[0]].item())
        sc.append(max(c) if c else lp[a[0]].item())
    return int(max(range(4), key=lambda i: sc[i]))

def evaluate(model, tok, tag):
    sc = Counter(); tot = Counter(); rows=[]
    t0 = time.time()
    for i, ex in enumerate(examples):
        pred = score(model, tok, ex); ok = pred == ex["answer"]
        sc[ex["subject"]] += int(ok); tot[ex["subject"]] += 1
        rows.append({"subject": ex["subject"], "answer": ex["answer"], "pred": pred, "correct": ok})
        if (i+1) % 50 == 0: print(f"  [{tag}] {i+1}/{len(examples)} t={time.time()-t0:.0f}s")
    return {"overall_acc": sum(sc.values())/sum(tot.values()),
            "by_subject_acc": {s: sc[s]/tot[s] for s in tot},
            "rows": rows, "wall_s": time.time()-t0}

print("=== BASE ===")
tok = AutoTokenizer.from_pretrained(BASE_ID)
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float16, device_map={"":DEVICE})
m.eval()
base = evaluate(m, tok, "base"); del m; torch.cuda.empty_cache()

print("=== TUNED ===")
tok2 = AutoTokenizer.from_pretrained(str(ADAPTER))
if tok2.pad_token is None: tok2.pad_token = tok2.eos_token
m = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float16, device_map={"":DEVICE})
m = PeftModel.from_pretrained(m, str(ADAPTER)); m.eval()
tuned = evaluate(m, tok2, "tuned"); del m; torch.cuda.empty_cache()

summary = {
    "base_overall": base["overall_acc"], "tuned_overall": tuned["overall_acc"],
    "delta": tuned["overall_acc"]-base["overall_acc"],
    "by_subject": {s: {"base": base["by_subject_acc"][s], "tuned": tuned["by_subject_acc"][s],
                       "delta": tuned["by_subject_acc"][s]-base["by_subject_acc"][s]}
                   for s in base["by_subject_acc"]},
}
(RESULTS/"mmlu_results.json").write_text(json.dumps({"summary":summary,"base":base,"tuned":tuned}, indent=2))
print(f"MMLU: base={summary['base_overall']:.3f} tuned={summary['tuned_overall']:.3f} d={summary['delta']:+.3f}")
'''
)

# -- 10. SWE-bench proxy --------------------------------------------------
code(
    '''# SWE-bench Lite proxy (no Docker) — diff format + file localization
import json, re, time
from pathlib import Path
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK = Path("/kaggle/working"); RESULTS = WORK/"results"
BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"; ADAPTER = WORK/"checkpoints"/"qwen15b-reasoning-lora"
DEVICE = "cuda:0"

def files_in(p): return set(re.findall(r"^(?:---|\\+\\+\\+) [ab]/(.+)$", p, re.MULTILINE))
def hunks(p):
    out = set(); cur=None
    for ln in p.splitlines():
        m = re.match(r"^\\+\\+\\+ [ab]/(.+)$", ln)
        if m: cur=m.group(1); continue
        if cur and (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++","---")):
            out.add(f"{cur}::{ln.strip()}")
    return out
def jacc(a,b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return len(a&b)/len(a|b)
def extract(t):
    m = re.search(r"```diff\\s*\\n(.*?)```", t, re.DOTALL)
    if m: return m.group(1)
    if "</think>" in t: t = t.split("</think>",1)[1]
    m = re.search(r"(diff --git.*)", t, re.DOTALL)
    return m.group(1) if m else t

ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
seen, examples = {}, []
for ex in ds:
    if seen.get(ex["repo"], 0) >= 3: continue
    examples.append(ex); seen[ex["repo"]] = seen.get(ex["repo"], 0)+1
    if len(examples) >= 30: break

SYS = ("You are a coding agent. Read the issue, locate the relevant files, "
       "and produce a unified diff patch. Reason briefly inside <think>...</think>, "
       "then output the patch in a ```diff fenced block.")

@torch.no_grad()
def gen(model, tok, ex):
    msgs = [{"role":"system","content":SYS},
            {"role":"user","content":f"Repo: {ex['repo']}\\n\\nIssue:\\n{ex['problem_statement'][:3500]}"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=4096).to(DEVICE)
    out = model.generate(**ids, max_new_tokens=384, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)

def score_one(pred, gold):
    d = extract(pred)
    has = bool(re.search(r"diff --git|^---\\s|^\\+\\+\\+\\s", d, re.MULTILINE))
    pf = files_in(d) if has else set(); gf = files_in(gold)
    return {"has_diff":has, "pred_files":sorted(pf), "gold_files":sorted(gf),
            "file_jaccard":jacc(pf,gf),
            "hunk_jaccard": jacc(hunks(d), hunks(gold)) if has else 0.0,
            "exact_file_match": pf==gf and bool(gf)}

def evaluate(model, tok, tag):
    rows=[]; t0=time.time()
    for i, ex in enumerate(examples):
        try: pred = gen(model, tok, ex)
        except Exception as e: pred = f"<<ERR: {e}>>"
        s = score_one(pred, ex["patch"]); s["instance_id"]=ex["instance_id"]; s["completion"]=pred[:1500]
        rows.append(s)
        if (i+1)%5==0: print(f"  [{tag}] {i+1}/{len(examples)} t={time.time()-t0:.0f}s")
    n=len(rows)
    return {"diff_format_rate": sum(r["has_diff"] for r in rows)/n,
            "file_jaccard_mean": sum(r["file_jaccard"] for r in rows)/n,
            "exact_file_match_rate": sum(r["exact_file_match"] for r in rows)/n,
            "hunk_jaccard_mean": sum(r["hunk_jaccard"] for r in rows)/n,
            "rows":rows, "wall_s":time.time()-t0, "n":n}

print(f"SWE-bench Lite proxy: {len(examples)} instances")
print("=== BASE ===")
tok = AutoTokenizer.from_pretrained(BASE_ID)
if tok.pad_token is None: tok.pad_token=tok.eos_token
m = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float16, device_map={"":DEVICE}); m.eval()
b = evaluate(m, tok, "base"); del m; torch.cuda.empty_cache()

print("=== TUNED ===")
tok2 = AutoTokenizer.from_pretrained(str(ADAPTER))
if tok2.pad_token is None: tok2.pad_token=tok2.eos_token
m = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float16, device_map={"":DEVICE})
m = PeftModel.from_pretrained(m, str(ADAPTER)); m.eval()
t = evaluate(m, tok2, "tuned"); del m; torch.cuda.empty_cache()

summary = {"n":len(examples),
           "base":{k:b[k] for k in ("diff_format_rate","file_jaccard_mean","exact_file_match_rate","hunk_jaccard_mean","wall_s")},
           "tuned":{k:t[k] for k in ("diff_format_rate","file_jaccard_mean","exact_file_match_rate","hunk_jaccard_mean","wall_s")}}
(RESULTS/"swebench_proxy_results.json").write_text(json.dumps({"summary":summary,"base":b,"tuned":t}, indent=2))
print(json.dumps(summary, indent=2))
'''
)

# -- 11. Interpretability diff -------------------------------------------
code(
    '''# Per-neuron magnitude shift base vs tuned
import json
from pathlib import Path
import torch

WORK = Path("/kaggle/working")
ACT = WORK/"activations"; RESULTS = WORK/"results"
base = json.loads((ACT/"base_activations.json").read_text())
tuned = json.loads((ACT/"tuned_activations.json").read_text())

report = {"layers": []}; md = ["# Interpretability snapshot",""]
md.append("Activations at post-MLP `down_proj` of 6 evenly-spaced blocks, 6-prompt probe set.")
md.append("")
for n in base:
    if n not in tuned: continue
    b = torch.tensor(base[n]["per_neuron_mean_abs"]); t = torch.tensor(tuned[n]["per_neuron_mean_abs"])
    d = t-b; rel = d/(b.abs()+1e-6)
    cos = float(torch.nn.functional.cosine_similarity(b.unsqueeze(0), t.unsqueeze(0))[0])
    n_changed = int((d.abs() > 0.05*b.abs().mean()).sum())
    tu_v, tu_i = d.topk(8); tw_v, tw_i = (-d).topk(8)
    rec = {"layer":n, "hidden":int(b.numel()), "l1_shift":float(d.abs().mean()),
           "cosine_base_tuned":cos, "n_neurons_meaningfully_changed":n_changed,
           "top_strengthened":[{"idx":int(i),"delta":float(v),"rel":float(rel[int(i)])} for v,i in zip(tu_v.tolist(),tu_i.tolist())],
           "top_weakened":[{"idx":int(i),"delta":-float(v),"rel":float(rel[int(i)])} for v,i in zip(tw_v.tolist(),tw_i.tolist())]}
    report["layers"].append(rec)
    md.append(f"## {n}")
    md.append(f"- hidden: {rec['hidden']}, mean |Δ|: {rec['l1_shift']:.4f}, cos(base,tuned): {cos:.4f}")
    md.append(f"- top strengthened: " + ", ".join(f"#{x['idx']} (+{x['delta']:.3f})" for x in rec["top_strengthened"][:5]))
    md.append(f"- top weakened: " + ", ".join(f"#{x['idx']} ({x['delta']:.3f})" for x in rec["top_weakened"][:5]))
    md.append("")
(RESULTS/"interp_summary.json").write_text(json.dumps(report, indent=2))
(RESULTS/"interp_summary.md").write_text("\\n".join(md))
print("interp written")
print((RESULTS/"interp_summary.md").read_text()[:2000])
'''
)

# -- 12. Final report -----------------------------------------------------
code(
    '''import json
from pathlib import Path
WORK = Path("/kaggle/working"); RESULTS = WORK/"results"; LOGS = WORK/"logs"

steps, losses = [], []
lp = LOGS/"train_log.jsonl"
if lp.exists():
    for line in lp.read_text().splitlines():
        try: r = json.loads(line)
        except: continue
        if "loss" in r: steps.append(r["step"]); losses.append(float(r["loss"]))

out = ["# Qwen2.5-1.5B Reasoning + Agentic LoRA — Kaggle T4x2 Final Report",""]
out.append("Hardware: Kaggle T4 x2, fp16, DDP via accelerate launch.")
out.append("")
m = json.loads((RESULTS/"mmlu_results.json").read_text())["summary"]
s = json.loads((RESULTS/"swebench_proxy_results.json").read_text())["summary"]
out.append("## TL;DR")
out.append(f"- MMLU (subset, {len(m['by_subject'])} subjects): base {m['base_overall']:.3f} -> tuned {m['tuned_overall']:.3f} (Δ {m['delta']:+.3f})")
out.append(f"- SWE-bench Lite proxy ({s['n']}): diff-format {s['base']['diff_format_rate']:.0%} -> {s['tuned']['diff_format_rate']:.0%}, file-Jacc {s['base']['file_jaccard_mean']:.3f} -> {s['tuned']['file_jaccard_mean']:.3f}")
out.append("")
if losses:
    out.append("## Training")
    out.append(f"- steps: {len(losses)} (last={steps[-1]}), loss {losses[0]:.3f} -> {losses[-1]:.3f} (min {min(losses):.3f})")
out.append("")
out.append("## MMLU per-subject delta")
out.append("| subject | base | tuned | Δ |")
out.append("|---|---|---|---|")
for s_, v in sorted(m["by_subject"].items(), key=lambda kv: -kv[1]["delta"]):
    out.append(f"| {s_} | {v['base']:.2f} | {v['tuned']:.2f} | {v['delta']:+.2f} |")
out.append("")
out.append("## SWE-bench Lite proxy")
out.append("| metric | base | tuned |")
out.append("|---|---|---|")
out.append(f"| diff-format rate | {s['base']['diff_format_rate']:.2f} | {s['tuned']['diff_format_rate']:.2f} |")
out.append(f"| file Jaccard | {s['base']['file_jaccard_mean']:.3f} | {s['tuned']['file_jaccard_mean']:.3f} |")
out.append(f"| exact file match | {s['base']['exact_file_match_rate']:.2f} | {s['tuned']['exact_file_match_rate']:.2f} |")
out.append(f"| hunk Jaccard | {s['base']['hunk_jaccard_mean']:.4f} | {s['tuned']['hunk_jaccard_mean']:.4f} |")
out.append("")
out.append("## Interpretability")
out.append((RESULTS/"interp_summary.md").read_text())

(WORK/"REPORT.md").write_text("\\n".join(out))
print("=== REPORT ===")
print((WORK/"REPORT.md").read_text())
'''
)

# Build final notebook
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
        "kaggle": {"accelerator": "GPU T4 x2", "dataSources": [], "isInternetEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1))
print(f"wrote {OUT}  cells={len(cells)}")
