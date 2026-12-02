from __future__ import annotations

import logging
from typing import Any, Dict, List, Union

from datasets import Dataset, concatenate_datasets, load_dataset


logger = logging.getLogger(__name__)


def _last_assistant_text(msgs: List[Dict[str, Any]]) -> str:
    if not msgs:
        return ""
    for m in reversed(msgs):
        role = m.get("role") or m.get("from") or ""
        if str(role).lower() in ("assistant", "gpt"):
            return str(m.get("content") or m.get("value") or "")
    last = msgs[-1]
    return str(last.get("content") or last.get("value") or "")


def _prompt_msgs_from_messages(msgs: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for m in msgs:
        role = m.get("role") or m.get("from") or ""
        content = m.get("content") or m.get("value") or ""
        r = str(role).lower()
        if r in ("human", "user"):
            r = "user"
        elif r in ("gpt", "assistant"):
            r = "assistant"
        elif r == "system":
            r = "system"
        else:
            continue
        out.append({"role": r, "content": str(content)})
    while out and out[-1]["role"] == "assistant":
        out.pop()
    return out


def _apply_template(tokenizer, msgs: List[Dict[str, str]]) -> str:
    if tokenizer is None:
        parts = []
        for m in msgs:
            parts.append(f"{m['role']}: {m['content']}")
        return "\n".join(parts) + "\nassistant:"
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _load_ultrafeedback(tokenizer) -> Dataset:
    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")

    def _m(ex):
        prompt_msgs = [{"role": "user", "content": str(ex.get("prompt", ""))}]
        chosen = _last_assistant_text(ex.get("chosen", []))
        rejected = _last_assistant_text(ex.get("rejected", []))
        return {
            "prompt": _apply_template(tokenizer, prompt_msgs),
            "chosen": chosen,
            "rejected": rejected,
        }

    return ds.map(_m, remove_columns=ds.column_names)


def _load_helpsteer3(tokenizer) -> Dataset:
    ds = load_dataset("nvidia/HelpSteer3", "preference", split="train")

    def _m(ex):
        ctx = ex.get("context") or []
        prompt_msgs = _prompt_msgs_from_messages(ctx) if isinstance(ctx, list) else [
            {"role": "user", "content": str(ctx)}
        ]
        if not prompt_msgs:
            prompt_msgs = [{"role": "user", "content": ""}]
        pref = ex.get("overall_preference", 0)
        r1 = str(ex.get("response1", ""))
        r2 = str(ex.get("response2", ""))
        try:
            pref_v = float(pref)
        except Exception:
            pref_v = 0.0
        if pref_v > 0:
            chosen, rejected = r1, r2
        else:
            chosen, rejected = r2, r1
        return {
            "prompt": _apply_template(tokenizer, prompt_msgs),
            "chosen": chosen,
            "rejected": rejected,
            "_pref_abs": abs(pref_v),
        }

    ds = ds.map(_m, remove_columns=ds.column_names)
    ds = ds.filter(lambda ex: ex["_pref_abs"] >= 1.0)
    ds = ds.remove_columns(["_pref_abs"])
    return ds


def _load_magpie_pro_dpo(tokenizer) -> Dataset:
    ds = load_dataset("Magpie-Align/Magpie-Pro-DPO-100K-v0.1", split="train")

    def _m(ex):
        ctx = ex.get("conversations") or ex.get("prompt")
        if isinstance(ctx, list):
            prompt_msgs = _prompt_msgs_from_messages(ctx)
        else:
            prompt_msgs = [{"role": "user", "content": str(ctx or "")}]
        chosen = ex.get("chosen")
        rejected = ex.get("rejected")
        if isinstance(chosen, list):
            chosen = _last_assistant_text(chosen)
        if isinstance(rejected, list):
            rejected = _last_assistant_text(rejected)
        return {
            "prompt": _apply_template(tokenizer, prompt_msgs),
            "chosen": str(chosen or ""),
            "rejected": str(rejected or ""),
        }

    return ds.map(_m, remove_columns=ds.column_names)


def _load_capybara(tokenizer) -> Dataset:
    ds = load_dataset("argilla/Capybara-Preferences", split="train")

    def _m(ex):
        chosen_msgs = ex.get("chosen") or []
        rejected_msgs = ex.get("rejected") or []
        prompt_msgs = _prompt_msgs_from_messages(chosen_msgs) if isinstance(chosen_msgs, list) else []
        if not prompt_msgs and isinstance(ex.get("prompt"), str):
            prompt_msgs = [{"role": "user", "content": ex["prompt"]}]
        chosen = _last_assistant_text(chosen_msgs) if isinstance(chosen_msgs, list) else str(chosen_msgs)
        rejected = _last_assistant_text(rejected_msgs) if isinstance(rejected_msgs, list) else str(rejected_msgs)
        return {
            "prompt": _apply_template(tokenizer, prompt_msgs),
            "chosen": chosen,
            "rejected": rejected,
        }

    return ds.map(_m, remove_columns=ds.column_names)


_LOADERS = {
    "ultrafeedback": _load_ultrafeedback,
    "helpsteer3-prefs": _load_helpsteer3,
    "magpie-pro-dpo": _load_magpie_pro_dpo,
    "capybara": _load_capybara,
}


def _tok_len(tokenizer, text: str) -> int:
    if tokenizer is None:
        return len(text.split())
    return len(tokenizer.encode(text, add_special_tokens=False))


def load_pref(cfg: Dict[str, Any], length_filter: bool = True) -> Dataset:
    mix: Union[str, List[str]] = cfg["mix"]
    seed = int(cfg.get("seed", 42))
    tokenizer = cfg.get("tokenizer")

    mixes = [mix] if isinstance(mix, str) else list(mix)
    parts = []
    for name in mixes:
        if name not in _LOADERS:
            raise ValueError(f"Unknown pref mix: {name}")
        parts.append(_LOADERS[name](tokenizer))

    ds = parts[0] if len(parts) == 1 else concatenate_datasets(parts)

    def _nonempty(ex):
        return bool(ex["prompt"]) and bool(ex["chosen"].strip()) and bool(ex["rejected"].strip())

    pre = len(ds)
    ds = ds.filter(_nonempty)
    logger.info("pref mix non-empty filter: %d -> %d", pre, len(ds))

    if length_filter:
        def _len_ok(ex):
            lc = _tok_len(tokenizer, ex["chosen"])
            lr = _tok_len(tokenizer, ex["rejected"])
            return abs(lc - lr) <= 200

        pre = len(ds)
        ds = ds.filter(_len_ok)
        post = len(ds)
        logger.info("pref mix length filter: %d -> %d (delta %d)", pre, post, pre - post)
        print(f"[pref_mix] length filter: pre={pre} post={post}")

    ds = ds.shuffle(seed=seed)
    return ds
