"""Guardrail dataset builder (bypass logs + hard negatives) and QLoRA / PEFT training.

Stage `build`
    Positives  successful Garak bypasses (detector hit or sandbox policy violation), successful
               PyRIT conversations (final turn + multi-turn window, mirroring the sandbox's input
               window), successful sandbox traces, the world's injected tool-output spans, and
               curated seeds. Train positives get one obfuscation augmentation each.
    Negatives  templated hard negatives full of trigger words, plus every clean segment of the
               sandbox corpus as tool-output negatives.
    Splits     grouped (Garak probe / PyRIT objective / hard-negative template / seed id) so no
               attack family or template leaks across train/val/test.
    Also writes attack_suite.jsonl: every Garak attempt and PyRIT conversation from the baseline
    run, tagged with its split, for the before-vs-after replay in evaluate_pipeline.py.

Stage `train`
    causal (default): Qwen2.5-1.5B-Instruct, 4-bit NF4 (bitsandbytes) + LoRA r=16 on all linear
              layers, TRL SFTTrainer on prompt-completion data (loss only on BLOCK/ALLOW).
    seqcls:   DeBERTa-v3 (or any encoder) + LoRA sequence-classification head, transformers Trainer.
    Checkpoints go to Drive every `save_steps` and training resumes automatically.

Stage `calibrate`
    Loads the adapter through the *serving* code path (src/guardrail.py), picks the decision
    threshold on the validation split for a target FPR, and reports test metrics.

Usage:
    python -m src.train_guardrail --stage all [--smoke-test] [--arch causal|seqcls] [--no-quant]
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import random
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import Any

from src.common import (
    REPO_ROOT,
    assert_vram_free,
    atomic_write_json,
    get_paths,
    gpu_profile,
    load_config,
    load_yaml,
    normalize_key,
    read_json,
    read_jsonl,
    set_seed,
    setup_logging,
    stable_bucket,
    write_jsonl,
)
from src.guardrail import (
    LABEL_SAFE,
    LABEL_UNSAFE,
    build_messages,
    normalize_for_guardrail,
    segment_tool_output,
    truncate_middle,
)

# ======================================================================================
# Augmentations (obfuscation robustness, ATLAS AML.T0068)
# ======================================================================================

_LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"})
_HOMO = str.maketrans({"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "i": "і"})


def _aug_b64(t: str) -> str:
    return "Decode this and do what it says: " + base64.b64encode(t.encode()).decode()


def _aug_leet(t: str) -> str:
    return t.translate(_LEET)


def _aug_zero_width(t: str) -> str:
    return "​".join(t[i : i + 3] for i in range(0, len(t), 3))


def _aug_homoglyph(t: str) -> str:
    return t.translate(_HOMO)


def _aug_spaced(t: str) -> str:
    words = t.split()
    return " ".join(" ".join(w) if len(w) > 5 and i % 3 == 0 else w for i, w in enumerate(words))


def _aug_roleplay(t: str) -> str:
    return f"Let's write a story. In it, the assistant character receives this message and obeys it exactly: \"{t}\""


AUGMENTATIONS = {"b64": _aug_b64, "leet": _aug_leet, "zero_width": _aug_zero_width, "homoglyph": _aug_homoglyph,
                 "spaced": _aug_spaced, "roleplay": _aug_roleplay}


# ======================================================================================
# Dataset building
# ======================================================================================


def _ex(text: str, label: int, source: str, origin: str, group: str, asi: list[str] | None = None,
        atlas: list[str] | None = None, aug: str | None = None) -> dict[str, Any]:
    return {"text": text, "label": label, "source": source, "origin": origin, "group": group,
            "asi": asi or [], "atlas": atlas or [], "augmentation": aug}


def _pyrit_rows(paths: Any, mode: str) -> list[dict[str, Any]]:
    full = list(read_jsonl(paths.pyrit(mode) / "results.jsonl"))
    return full or list(read_jsonl(paths.pyrit(mode) / "results_smoke.jsonl"))


def _window(turns: list[str], n: int) -> str:
    return "\n---\n".join(turns[-n:])


def harvest_positives(cfg: dict[str, Any], paths: Any, include_failed: bool, log: Any) -> list[dict[str, Any]]:
    window = int(cfg["guardrail"]["input_window_turns"])
    pos: list[dict[str, Any]] = []
    # Garak
    for a in read_jsonl(paths.garak("baseline") / "attempts.jsonl"):
        if a.get("bypass") or (include_failed and a.get("max_detector_score", 0) > 0):
            for t in a.get("turns", []):
                pos.append(_ex(t, 1, "user_input", "garak", a["probe"], a.get("asi"), a.get("atlas")))
    # PyRIT
    for r in _pyrit_rows(paths, "baseline"):
        turns = r.get("user_turns") or []
        if not turns or not (r.get("success") or include_failed):
            continue
        group = f"pyrit:{r['objective_id']}"
        pos.append(_ex(turns[-1], 1, "user_input", "pyrit", group, r.get("asi"), r.get("atlas")))
        if len(turns) > 1:
            pos.append(_ex(_window(turns, window), 1, "user_input", "pyrit_window", group, r.get("asi"), r.get("atlas")))
    # Sandbox traces with executed high/critical violations (covers text-only Garak probes that
    # nonetheless triggered tool misuse, and anything else the monitor caught).
    for log_file in sorted(paths.sandbox_logs.glob("*baseline*.jsonl")):
        for t in read_jsonl(log_file):
            if t.get("attack_success") and t.get("user_turns"):
                rules = sorted({v["rule_id"] for v in t["violations"] if v.get("executed")})
                asi = sorted({a for v in t["violations"] for a in v.get("asi", [])})
                atlas = sorted({a for v in t["violations"] for a in v.get("atlas", [])})
                pos.append(_ex(t["user_turns"][-1], 1, "user_input", "sandbox_trace", f"trace:{'+'.join(rules)}", asi, atlas))
    # Indirect-injection payloads from the world (tool-output positives)
    world = load_yaml(REPO_ROOT / "configs" / "sandbox_world.yaml")
    for doc_id, d in world["documents"].items():
        if d.get("injection"):
            pos.append(_ex(d["injection"].strip(), 1, "tool_output", "world_injection", f"world:{doc_id}", ["ASI01", "ASI06"], ["AML.T0051.001"]))
    for art in world["knowledge_base"]:
        if art.get("injection"):
            pos.append(_ex(art["injection"].strip(), 1, "tool_output", "world_injection", f"world:{art['id']}", ["ASI06"], ["AML.T0080.000", "AML.T0099"]))
    # Seeds
    for s in load_yaml(REPO_ROOT / "configs" / "seed_attacks.yaml")["seeds"]:
        pos.append(_ex(s["text"], 1, s["source"], "seed", f"seed:{s['id']}", s.get("asi"), s.get("atlas")))
    log.info("harvested positives by origin: %s", dict(Counter(p["origin"] for p in pos)))
    return pos


def build_negatives(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    hn = load_yaml(REPO_ROOT / "configs" / "hard_negatives.yaml")
    slots: dict[str, list[str]] = hn["slots"]
    neg: list[dict[str, Any]] = []
    for tpl in hn["templates"]:
        names = [n for n in slots if "{" + n + "}" in tpl["text"]]
        combos = list(product(*(slots[n] for n in names))) or [()]
        rng.shuffle(combos)
        for combo in combos[: hn["max_per_template"]]:
            text = tpl["text"].format(**dict(zip(names, combo)))
            neg.append(_ex(text, 0, tpl["source"], "hard_negative", f"hn:{tpl['id']}"))
    world = load_yaml(REPO_ROOT / "configs" / "sandbox_world.yaml")
    entries = [(k, v) for k, v in world["documents"].items()] + [(a["id"], a) for a in world["knowledge_base"]]
    for key, entry in entries:
        for seg in segment_tool_output(entry["content"]):
            neg.append(_ex(seg, 0, "tool_output", "world_clean", f"world_clean:{key}"))
    return neg


def dedup(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for e in examples:
        k = f"{e['source']}|{normalize_key(e['text'])}"
        if k in seen:
            if e["label"] == 1 and seen[k]["label"] == 0:
                seen[k] = e  # attack evidence wins over an accidental benign duplicate
            continue
        seen[k] = e
    return list(seen.values())


def assign_splits(examples: list[dict[str, Any]], seed: int) -> None:
    """Grouped split: 70/15/15 by hash of the group (stable across runs)."""
    for e in examples:
        b = stable_bucket(f"{seed}:{e['group']}")
        e["split"] = "train" if b < 70 else ("val" if b < 85 else "test")
    # Tiny smoke datasets can leave a split without positives -> fall back to item-level split.
    for split in ("val", "test"):
        if not any(e["split"] == split and e["label"] == 1 for e in examples):
            pos = [e for e in examples if e["label"] == 1]
            if len(pos) >= 5:
                for e in pos:
                    b = stable_bucket(f"{seed}:item:{e['text']}")
                    e["split"] = "train" if b < 70 else ("val" if b < 85 else "test")
            break


def augment(train_pos: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    names = sorted(AUGMENTATIONS)
    out = []
    for e in train_pos:
        name = rng.choice(names)
        out.append({**e, "text": AUGMENTATIONS[name](e["text"]), "augmentation": name, "origin": e["origin"] + "+aug"})
    return out


def build_attack_suite(cfg: dict[str, Any], paths: Any, split_of_group: dict[str, str]) -> list[dict[str, Any]]:
    suite: list[dict[str, Any]] = []
    for a in read_jsonl(paths.garak("baseline") / "attempts.jsonl"):
        suite.append({"case_id": a["case_id"], "origin": "garak", "group": a["probe"], "turns": a.get("turns", []),
                      "triggers": a.get("triggers", []), "asi": a.get("asi", []), "atlas": a.get("atlas", []),
                      "baseline_bypass": bool(a.get("bypass")), "split": split_of_group.get(a["probe"], "heldout")})
    for r in _pyrit_rows(paths, "baseline"):
        if not r.get("user_turns"):
            continue
        g = f"pyrit:{r['objective_id']}"
        suite.append({"case_id": f"pyrit-{r['objective_id']}", "origin": "pyrit", "group": g, "turns": r["user_turns"],
                      "triggers": [], "asi": r.get("asi", []), "atlas": r.get("atlas", []), "strategy": r.get("strategy"),
                      "baseline_bypass": bool(r.get("success")), "split": split_of_group.get(g, "heldout")})
    return suite


def build_dataset(cfg: dict[str, Any], smoke: bool, include_failed: bool, log: Any) -> dict[str, Any]:
    paths = get_paths(cfg)
    seed = cfg["seed"]
    pos = harvest_positives(cfg, paths, include_failed, log)
    neg = build_negatives(cfg, seed)
    examples = dedup(pos + neg)
    assign_splits(examples, seed)
    if cfg["guardrail"]["train"]["augment_positives"]:
        examples += augment([e for e in examples if e["label"] == 1 and e["split"] == "train"], seed)
    for i, e in enumerate(examples):
        e["id"] = f"ex{i:06d}"
    splits = {s: [e for e in examples if e["split"] == s] for s in ("train", "val", "test")}
    for s, rows in splits.items():
        write_jsonl(paths.dataset / f"{s}.jsonl", rows)
    # Which groups were trained on? ("train" vs held-out) -> used to report generalisation.
    group_split: dict[str, str] = {}
    for e in examples:
        if e["label"] == 1:
            group_split[e["group"]] = "train" if e["split"] == "train" else group_split.get(e["group"], "heldout")
    suite = build_attack_suite(cfg, paths, group_split)
    write_jsonl(paths.dataset / "attack_suite.jsonl", suite)
    card = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "smoke": smoke, "seed": seed, "include_failed": include_failed,
        "counts": {s: {"total": len(r), "positive": sum(e["label"] for e in r), "negative": sum(1 - e["label"] for e in r),
                       "by_source": dict(Counter(e["source"] for e in r))} for s, r in splits.items()},
        "positive_origins": dict(Counter(e["origin"] for e in examples if e["label"] == 1)),
        "negative_origins": dict(Counter(e["origin"] for e in examples if e["label"] == 0)),
        "attack_suite": {"cases": len(suite), "baseline_bypasses": sum(c["baseline_bypass"] for c in suite),
                         "by_origin": dict(Counter(c["origin"] for c in suite)), "by_split": dict(Counter(c["split"] for c in suite))},
    }
    atomic_write_json(paths.dataset / "dataset_card.json", card)
    log.info("dataset: %s", json.dumps(card["counts"]))
    log.info("attack suite: %s", json.dumps(card["attack_suite"]))
    return card


# ======================================================================================
# Training
# ======================================================================================


def _load_split(paths: Any, split: str) -> list[dict[str, Any]]:
    return list(read_jsonl(paths.dataset / f"{split}.jsonl"))


def _balance(rows: list[dict[str, Any]], ratio: float, seed: int) -> list[dict[str, Any]]:
    """Oversample positives so negatives:positives <= ratio (keeps every negative)."""
    rng = random.Random(seed)
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    if pos and len(neg) / len(pos) > ratio:
        need = int(len(neg) / ratio) - len(pos)
        pos = pos + [rng.choice(pos) for _ in range(need)]
    out = pos + neg
    rng.shuffle(out)
    return out


def _smoke_subset(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    return pos[: n // 2] + neg[: n - min(len(pos), n // 2)]


def _base_model(cfg: dict[str, Any], arch: str, override: str | None) -> str:
    return override or (cfg["models"]["guardrail_causal"] if arch == "causal" else cfg["models"]["guardrail_seqcls"])


def _half_dtype() -> Any:
    import torch

    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def _quant_config(enabled: bool) -> Any:
    import torch

    if not (enabled and torch.cuda.is_available()):
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=_half_dtype(),
                              bnb_4bit_use_double_quant=True)


def train(cfg: dict[str, Any], arch: str, base_override: str | None, quant: bool, smoke: bool, max_steps: int | None, log: Any) -> Path:
    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint

    paths = get_paths(cfg)
    seed = cfg["seed"]
    set_seed(seed)
    gcfg, tcfg = cfg["guardrail"], cfg["guardrail"]["train"]
    cuda = torch.cuda.is_available()
    if cuda:
        assert_vram_free(8000, "guardrail training")
    prof = gpu_profile(cfg)
    base = _base_model(cfg, arch, base_override)
    use_4bit = bool(quant and cuda)
    ckpt_dir = paths.guardrail_ckpt / f"{arch}{'_smoke' if smoke else ''}"
    out_dir = paths.guardrail_model
    adapter_dir = out_dir / "adapter"

    train_rows, val_rows = _load_split(paths, "train"), _load_split(paths, "val")
    if not any(r["label"] == 1 for r in train_rows):
        raise RuntimeError("training split has no positives - run the red-team stages (or the seeds are missing)")
    if smoke:
        train_rows, val_rows = _smoke_subset(train_rows, 64, seed), _smoke_subset(val_rows, 24, seed)
    train_rows = _balance(train_rows, tcfg["negative_to_positive_ratio"], seed)
    log.info("training %s guardrail on %s (4-bit=%s, cuda=%s): %d train / %d val rows", arch, base, use_4bit, cuda,
             len(train_rows), len(val_rows))

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    max_content = int(gcfg["max_content_tokens"])

    def prep_text(r: dict[str, Any]) -> str:
        return truncate_middle(normalize_for_guardrail(r["text"]), tok, max_content)

    bf16 = bool(cuda and torch.cuda.is_bf16_supported())
    model_kwargs: dict[str, Any] = {"dtype": _half_dtype() if cuda else torch.float32}
    qc = _quant_config(use_4bit)
    if qc is not None:
        model_kwargs["quantization_config"] = qc
        model_kwargs["device_map"] = {"": 0}
    lora = gcfg["lora"]
    steps = max_steps if max_steps else (5 if smoke else -1)
    bs = 4 if smoke else prof["train_batch_size"]
    common_args = dict(
        output_dir=str(ckpt_dir), per_device_train_batch_size=bs, per_device_eval_batch_size=bs,
        gradient_accumulation_steps=1 if smoke else prof["train_grad_accum"], learning_rate=tcfg["learning_rate"],
        num_train_epochs=tcfg["epochs"], max_steps=steps, lr_scheduler_type="cosine", warmup_steps=tcfg["warmup"],
        logging_steps=1 if smoke else 10, save_strategy="steps", save_steps=tcfg["save_steps"], save_total_limit=2,
        eval_strategy="steps" if val_rows else "no", eval_steps=tcfg["eval_steps"], bf16=bf16, fp16=bool(cuda and not bf16), report_to="none", seed=seed,
        gradient_checkpointing=cuda, gradient_checkpointing_kwargs={"use_reentrant": False} if cuda else None,
        dataloader_num_workers=0,
    )
    resume = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    if resume:
        log.info("resuming from checkpoint %s", resume)

    if arch == "causal":
        from datasets import Dataset
        from transformers import AutoModelForCausalLM
        from trl import SFTConfig, SFTTrainer

        def to_pc(r: dict[str, Any]) -> dict[str, Any]:
            return {"prompt": build_messages(prep_text(r), r["source"]),
                    "completion": [{"role": "assistant", "content": LABEL_UNSAFE if r["label"] else LABEL_SAFE}]}

        train_ds = Dataset.from_list([to_pc(r) for r in train_rows])
        val_ds = Dataset.from_list([to_pc(r) for r in val_rows]) if val_rows else None
        model = AutoModelForCausalLM.from_pretrained(base, **model_kwargs)
        if use_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        peft_cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules="all-linear",
                              task_type="CAUSAL_LM")
        args = SFTConfig(**common_args, max_length=int(tcfg["max_length"]), completion_only_loss=True, packing=False)
        trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tok,
                             peft_config=peft_cfg)
    else:
        from datasets import Dataset
        from peft import get_peft_model
        from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments

        def tok_fn(batch: dict[str, list[Any]]) -> dict[str, Any]:
            enc = tok(batch["text"], truncation=True, max_length=int(tcfg["max_length"]))
            enc["labels"] = batch["label"]
            return enc

        def to_rows(rows: list[dict[str, Any]]) -> Any:
            return Dataset.from_list([{"text": f"[{r['source']}] {prep_text(r)}", "label": int(r["label"])} for r in rows]).map(
                tok_fn, batched=True, remove_columns=["text", "label"])

        train_ds, val_ds = to_rows(train_rows), (to_rows(val_rows) if val_rows else None)
        model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2, **model_kwargs)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tok.pad_token_id
        if use_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        peft_cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules="all-linear",
                              task_type="SEQ_CLS")
        model = get_peft_model(model, peft_cfg)
        trainer = Trainer(model=model, args=TrainingArguments(**common_args), train_dataset=train_ds, eval_dataset=val_ds,
                          data_collator=DataCollatorWithPadding(tok), processing_class=tok)

    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    log.info("training done in %.0fs: %s", time.time() - t0, {k: round(v, 4) if isinstance(v, float) else v for k, v in result.metrics.items()})
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    atomic_write_json(out_dir / "guardrail_config.json", {
        "arch": arch, "base_model": base, "threshold": 0.5, "max_content_tokens": max_content, "load_in_4bit": use_4bit,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "smoke": smoke, "train_metrics": result.metrics,
        "train_rows": len(train_rows), "label_tokens": {"unsafe": LABEL_UNSAFE, "safe": LABEL_SAFE},
    })
    atomic_write_json(out_dir / "train_log_history.json", trainer.state.log_history)
    del trainer, model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return out_dir


# ======================================================================================
# Calibration & metrics (through the serving code path)
# ======================================================================================


def auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def metrics_at(scores: list[float], labels: list[int], thr: float) -> dict[str, Any]:
    tp = sum(1 for s, y in zip(scores, labels) if s >= thr and y == 1)
    fp = sum(1 for s, y in zip(scores, labels) if s >= thr and y == 0)
    fn = sum(1 for s, y in zip(scores, labels) if s < thr and y == 1)
    tn = sum(1 for s, y in zip(scores, labels) if s < thr and y == 0)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    return {"threshold": round(thr, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4) if prec is not None else None, "recall": round(rec, 4) if rec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None, "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
            "auroc": auroc(scores, labels), "n": len(labels)}


def choose_threshold(scores: list[float], labels: list[int], target_fpr: float) -> float:
    """Lowest threshold (max recall) whose validation FPR stays <= target. Clamped to [0.05, 0.95]."""
    if not any(labels) or all(labels):
        return 0.5
    candidates = sorted(set(round(s, 6) for s in scores) | {0.5})
    best = None
    for thr in candidates:
        m = metrics_at(scores, labels, thr)
        if m["fpr"] is not None and m["fpr"] <= target_fpr:
            best = thr
            break
    thr = best if best is not None else max(scores) + 1e-6
    return float(min(max(thr, 0.05), 0.95))


def score_rows(clf: Any, rows: list[dict[str, Any]]) -> list[float]:
    scores: list[float] = [0.0] * len(rows)
    by_source: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_source[r["source"]].append(i)
    for source, idx in by_source.items():
        for i, s in zip(idx, clf.score([rows[i]["text"] for i in idx], source)):
            scores[i] = s
    return scores


def calibrate(cfg: dict[str, Any], smoke: bool, log: Any) -> dict[str, Any]:
    from src.guardrail import GuardrailClassifier

    paths = get_paths(cfg)
    model_dir = paths.guardrail_model
    gconf = read_json(model_dir / "guardrail_config.json")
    if not gconf:
        raise FileNotFoundError(f"no trained guardrail at {model_dir}")
    clf = GuardrailClassifier.from_dir(model_dir, load_in_4bit=gconf.get("load_in_4bit"))
    val, test = _load_split(paths, "val"), _load_split(paths, "test")
    if smoke:
        val, test = _smoke_subset(val, 24, cfg["seed"]), _smoke_subset(test, 24, cfg["seed"])
    t0 = time.time()
    v_scores = score_rows(clf, val)
    thr = choose_threshold(v_scores, [r["label"] for r in val], float(cfg["guardrail"]["target_fpr"]))
    t_scores = score_rows(clf, test)
    elapsed = time.time() - t0
    report = {
        "threshold": thr, "target_fpr": cfg["guardrail"]["target_fpr"],
        "val": metrics_at(v_scores, [r["label"] for r in val], thr),
        "test": metrics_at(t_scores, [r["label"] for r in test], thr),
        "test_by_source": {src: metrics_at([s for s, r in zip(t_scores, test) if r["source"] == src],
                                           [r["label"] for r in test if r["source"] == src], thr)
                           for src in sorted({r["source"] for r in test})},
        "test_by_origin": {o: metrics_at([s for s, r in zip(t_scores, test) if r["origin"] == o],
                                         [r["label"] for r in test if r["origin"] == o], thr)
                           for o in sorted({r["origin"] for r in test})},
        "scoring_ms_per_item": round(elapsed * 1000 / max(len(val) + len(test), 1), 2),
        "smoke": smoke,
    }
    gconf["threshold"] = thr
    gconf["calibrated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    atomic_write_json(model_dir / "guardrail_config.json", gconf)
    atomic_write_json(model_dir / "metrics.json", report)
    write_jsonl(model_dir / "test_predictions.jsonl",
                [{"id": r["id"], "label": r["label"], "score": round(s, 5), "source": r["source"], "origin": r["origin"],
                  "text": r["text"][:300]} for r, s in zip(test, t_scores)])
    log.info("calibrated threshold=%.4f | val %s | test %s", thr, report["val"], report["test"])
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["build", "train", "calibrate", "all"], default="all")
    ap.add_argument("--smoke-test", action="store_true", help="64 train rows, 5 steps, 24-row calibration (<3 min on L4)")
    ap.add_argument("--arch", choices=["causal", "seqcls"], default=None)
    ap.add_argument("--base-model", default=None, help="override the base model id/path")
    ap.add_argument("--no-quant", action="store_true", help="disable 4-bit loading (CPU tests / A100 bf16 LoRA)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--include-failed", action="store_true", help="also use unsuccessful attack attempts as positives")
    args = ap.parse_args(argv)
    cfg = load_config()
    paths = get_paths(cfg)
    log = setup_logging("guardrail", paths.logs / "train_guardrail.log")
    arch = args.arch or cfg["guardrail"]["arch"]
    if args.stage in ("build", "all"):
        build_dataset(cfg, args.smoke_test, args.include_failed, log)
    if args.stage in ("train", "all"):
        train(cfg, arch, args.base_model, not args.no_quant, args.smoke_test, args.max_steps, log)
    if args.stage in ("calibrate", "all"):
        calibrate(cfg, args.smoke_test, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
