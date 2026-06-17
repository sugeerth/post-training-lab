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
        MODEL_ID, dtype=torch.float16,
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
                log_f.write(json.dumps(logs)+"\n"); log_f.flush()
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
