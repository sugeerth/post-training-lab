from __future__ import annotations

from typing import Any, Dict, List

from datasets import Dataset, load_dataset


_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "chatgpt": "assistant",
    "bard": "assistant",
    "system": "system",
}


def _normalize_messages(msgs: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for m in msgs or []:
        role = m.get("role") or m.get("from") or ""
        content = m.get("content") or m.get("value") or ""
        role = _ROLE_MAP.get(str(role).lower().strip(), str(role).lower().strip())
        if role not in ("user", "assistant", "system"):
            continue
        out.append({"role": role, "content": str(content)})
    return out


def _normalize_tulu(ex: Dict[str, Any]) -> Dict[str, Any]:
    return {"messages": _normalize_messages(ex.get("messages", []))}


def _normalize_smoltalk(ex: Dict[str, Any]) -> Dict[str, Any]:
    return {"messages": _normalize_messages(ex.get("messages", []))}


def _normalize_perfectblend(ex: Dict[str, Any]) -> Dict[str, Any]:
    convs = ex.get("conversations") or ex.get("messages") or []
    return {"messages": _normalize_messages(convs)}


def _has_assistant(msgs: List[Dict[str, str]]) -> bool:
    for m in msgs:
        if m["role"] == "assistant" and m["content"].strip():
            return True
    return False


def _token_len(tokenizer, msgs: List[Dict[str, str]]) -> int:
    if tokenizer is None:
        return sum(len(m["content"].split()) for m in msgs)
    try:
        ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        return len(ids)
    except Exception:
        text = "\n".join(m["content"] for m in msgs)
        return len(tokenizer.encode(text, add_special_tokens=False))


def load_sft(cfg: Dict[str, Any]) -> Dataset:
    mix = cfg["mix"]
    seed = int(cfg.get("seed", 42))
    max_len = int(cfg.get("max_seq_length", 4096))
    tokenizer = cfg.get("tokenizer")

    if mix == "tulu3-50k":
        ds = load_dataset("allenai/tulu-3-sft-mixture", split="train")
        ds = ds.shuffle(seed=seed).select(range(min(50000, len(ds))))
        ds = ds.map(_normalize_tulu, remove_columns=ds.column_names)
    elif mix == "smoltalk-magpie-ultra":
        ds = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train")
        ds = ds.map(_normalize_smoltalk, remove_columns=ds.column_names)
    elif mix == "perfectblend-backup":
        ds = load_dataset("mlabonne/open-perfectblend", split="train")
        ds = ds.map(_normalize_perfectblend, remove_columns=ds.column_names)
    else:
        raise ValueError(f"Unknown sft mix: {mix}")

    def _keep(ex):
        msgs = ex["messages"]
        if not msgs or not _has_assistant(msgs):
            return False
        if _token_len(tokenizer, msgs) > max_len:
            return False
        return True

    ds = ds.filter(_keep)
    ds = ds.shuffle(seed=seed)
    return ds
