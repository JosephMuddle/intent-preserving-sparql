"""Fine-tune T5 / Flan-T5 or switchable LoRA adapters.

Supports three directions:
  - forward:    NL question -> verbalized SPARQL
  - reverse:    verbalized SPARQL -> NL question
  - paraphrase: NL question -> NL paraphrase (graph-independent GLUE QQP)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from src.freebase_format import canonicalize_sexpr, verbalized_to_sexpr
from src.sparql_format import (
    STRUCTURAL_TOKENS,
    canonicalize_sparql,
    normalize_verbalized,
    verbalized_to_sparql,
)

PREFIXES = {
    "forward": "translate question to sparql: ",
    "reverse": "translate sparql to question: ",
    "forward_fb": "translate question to freebase: ",
    "reverse_fb": "translate freebase to question: ",
    "paraphrase": "Paraphrase this question: ",
}


def load_jsonl(path: Path) -> list[dict]:
    """Read newline-delimited JSON records."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qqp_paraphrases(max_train: int, max_eval: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Load symmetric bidirectional positive question paraphrases from GLUE QQP."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install datasets (`pip install datasets`) to train --direction paraphrase.") from exc

    try:
        ds = load_dataset("nyu-mll/glue", "qqp")
    except Exception:
        ds = load_dataset("glue", "qqp")

    rng = random.Random(seed)

    def collect(split_name: str, limit: int) -> list[dict]:
        pairs: list[dict] = []
        for row in ds[split_name]:
            if int(row.get("label", 0)) != 1:
                continue
            q1 = " ".join(str(row.get("question1", "")).split())
            q2 = " ".join(str(row.get("question2", "")).split())
            if not q1 or not q2:
                continue
            pairs.append({"source_question": q1, "target_question": q2})
            pairs.append({"source_question": q2, "target_question": q1})
        rng.shuffle(pairs)
        return pairs[:limit]

    return collect("train", max_train), collect("validation", max_eval)


def build_pair(row: dict, direction: str, task: str = "lcquad") -> tuple[str, str]:
    """Return (source_text, target_text) for the chosen task and training direction."""
    if direction == "paraphrase":
        return PREFIXES["paraphrase"] + row["source_question"], row["target_question"]
    if task == "grailqability":
        if direction == "forward":
            return PREFIXES["forward_fb"] + row["question"], row["verbalized"]
        if direction == "reverse":
            return PREFIXES["reverse_fb"] + row["verbalized"], row["question"]
    if direction == "forward":
        return PREFIXES["forward"] + row["question"], row["verbalized"]
    if direction == "reverse":
        return PREFIXES["reverse"] + row["verbalized"], row["question"]
    raise ValueError(f"Unsupported task/direction: {task}/{direction}")


class Seq2SeqTextDataset(Dataset):
    """Tokenized source/target pairs for Seq2SeqTrainer."""

    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        direction: str,
        max_source_len: int,
        max_target_len: int,
        task: str = "lcquad",
    ) -> None:
        self.rows = rows
        sources, targets = zip(*(build_pair(r, direction, task=task) for r in rows))
        model_inputs = tokenizer(
            list(sources),
            max_length=max_source_len,
            truncation=True,
        )
        labels = tokenizer(
            text_target=list(targets),
            max_length=max_target_len,
            truncation=True,
        )["input_ids"]
        self.input_ids = model_inputs["input_ids"]
        self.attention_mask = model_inputs["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def count_unks(dataset: Seq2SeqTextDataset, unk_token_id: int | None) -> tuple[int, int]:
    """Count <unk> tokens in tokenized source inputs and target labels."""
    if unk_token_id is None:
        return 0, 0
    src_unks = sum(t == unk_token_id for seq in dataset.input_ids for t in seq)
    tgt_unks = sum(t == unk_token_id for seq in dataset.labels for t in seq)
    return src_unks, tgt_unks


def safe_decode(preds: np.ndarray, tokenizer, direction: str = "forward") -> list[str]:
    """Replace -100 padding in predictions before decoding."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    cleaned = np.where(preds != -100, preds, pad_id)
    decoded = [s.strip() for s in tokenizer.batch_decode(cleaned, skip_special_tokens=True)]
    if direction == "forward":
        return [normalize_verbalized(s) for s in decoded]
    return decoded


def score_predictions(
    preds: list[str],
    rows: list[dict],
    direction: str,
    task: str = "lcquad",
    verbal_to_mid: dict[str, str] | None = None,
) -> tuple[dict, list[dict]]:
    """Compute evaluation metrics and build per-record prediction logs."""
    records: list[dict] = []
    if direction == "forward":
        v_match = 0
        s_match = 0
        parse_errors = 0
        for row, pred in zip(rows, preds):
            norm_pred = normalize_verbalized(pred)
            v_ok = norm_pred == row["verbalized"]
            v_match += int(v_ok)
            s_ok = False
            kind_val = row.get("kind", row.get("level", row.get("qType", "")))

            if task == "grailqability":
                pred_sexpr = None
                try:
                    pred_sexpr = verbalized_to_sexpr(norm_pred, verbal_to_mid)
                    s_ok = canonicalize_sexpr(pred_sexpr) == canonicalize_sexpr(row["s_expression"])
                except ValueError:
                    parse_errors += 1
                s_match += int(s_ok)
                records.append(
                    {
                        "id": row["id"],
                        "kind": kind_val,
                        "question": row["question"],
                        "gold_verbalized": row["verbalized"],
                        "pred_verbalized": norm_pred,
                        "gold_s_expression": row["s_expression"],
                        "pred_s_expression": pred_sexpr,
                        "verbalized_match": v_ok,
                        "sexpr_match": s_ok,
                    }
                )
            else:
                pred_sparql = None
                try:
                    pred_sparql = verbalized_to_sparql(norm_pred, strict=False)
                    s_ok = pred_sparql == canonicalize_sparql(row["sparql"])
                except ValueError:
                    parse_errors += 1
                s_match += int(s_ok)
                records.append(
                    {
                        "id": row["id"],
                        "kind": kind_val,
                        "question": row["question"],
                        "gold_verbalized": row["verbalized"],
                        "pred_verbalized": norm_pred,
                        "gold_sparql": row["sparql"],
                        "pred_sparql": pred_sparql,
                        "verbalized_match": v_ok,
                        "sparql_match": s_ok,
                    }
                )
        n = max(len(rows), 1)
        exact_key = "sexpr_exact_match" if task == "grailqability" else "sparql_exact_match"
        metrics = {
            "verbalized_exact_match": v_match / n,
            exact_key: s_match / n,
            "parse_error_rate": parse_errors / n,
        }
        return metrics, records

    exact = 0
    for row, pred in zip(rows, preds):
        ok = " ".join(pred.split()) == " ".join(row["question"].split())
        exact += int(ok)
        records.append(
            {
                "id": row["id"],
                "kind": row.get("kind", row.get("level", row.get("qType", ""))),
                "verbalized": row["verbalized"],
                "gold_question": row["question"],
                "pred_question": pred,
                "exact_match": ok,
            }
        )
    metrics = {"exact_match": exact / max(len(rows), 1)}
    return metrics, records


def _load_base_model(model_id: str, tokenizer):
    """Load T5/Flan-T5 base model with untied-lm_head safety guard before resizing."""
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    # Flan-T5 / T5-v1.1 checkpoints ship untied shared & lm_head weights even when
    # config.tie_word_embeddings defaults to True; update config before resizing so
    # transformers 5.x does not re-tie and overwrite lm_head.weight with shared.weight.
    if (
        hasattr(model, "shared")
        and hasattr(model, "lm_head")
        and model.shared.weight.data_ptr() != model.lm_head.weight.data_ptr()
    ):
        model.config.tie_word_embeddings = False
    model.resize_token_embeddings(len(tokenizer))
    return model


def _find_lora_targets(model: torch.nn.Module, requested: list[str]) -> list[str]:
    """Intersect requested target suffixes with leaf nn.Linear module names in `model`."""
    present = {
        name.rsplit(".", 1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    return [t for t in requested if t in present]


def _find_latest_checkpoint(ckpt_dir: Path) -> str | None:
    """Return the path to the highest-step `checkpoint-<N>` directory inside `ckpt_dir`, or None."""
    if not ckpt_dir.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for p in ckpt_dir.glob("checkpoint-*"):
        if p.is_dir():
            suffix = p.name.split("checkpoint-", 1)[1]
            if suffix.isdigit():
                candidates.append((int(suffix), p))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return str(candidates[-1][1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=str, default="t5-small", help="Base T5/Flan-T5 checkpoint ID.")
    ap.add_argument("--task", choices=("lcquad", "grailqability"), default="lcquad")
    ap.add_argument("--direction", choices=("forward", "reverse", "paraphrase"), default="forward")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-eval-samples", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-source-len", type=int, default=192)
    ap.add_argument("--max-target-len", type=int, default=192)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-lora", action="store_true", help="Train a switchable PEFT LoRA adapter instead of full weights.")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument(
        "--lora-targets",
        type=str,
        default="q,k,v,o,wi_0,wi_1,wo,wi",
        help="Comma-separated linear layer suffixes to adapt (auto-filtered to layers present in model).",
    )
    ap.add_argument(
        "--eval-test",
        action="store_true",
        help="Evaluate the best checkpoint on test.jsonl and save test_predictions.json.",
    )
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the checkpoint specified by --model on dev (and test if --eval-test).",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Auto-resume training from the latest checkpoint-* folder under <output-dir>/checkpoints if present.",
    )
    ap.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Explicit HuggingFace Trainer checkpoint path to resume training from.",
    )
    args = ap.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.data_dir is None:
        args.data_dir = Path("data/grailqability/processed") if args.task == "grailqability" else Path("data/processed")

    verbal_to_mid: dict[str, str] | None = None
    if args.task == "grailqability":
        for mv_cand in (args.data_dir.parent / "mid_vocab.json", Path("data/grailqability/mid_vocab.json")):
            if mv_cand.exists():
                m2v = json.loads(mv_cand.read_text(encoding="utf-8"))["mid_to_verbal"]
                verbal_to_mid = {v: k for k, v in m2v.items()}
                break

    is_paraphrase = args.direction == "paraphrase"
    if is_paraphrase:
        train_rows, dev_rows = load_qqp_paraphrases(
            args.max_train_samples or 20000,
            args.max_eval_samples or 1000,
            args.seed,
        )
    else:
        train_rows = load_jsonl(args.data_dir / "train.jsonl")
        dev_rows = load_jsonl(args.data_dir / "dev.jsonl")
        if args.task == "grailqability":
            train_rows = [r for r in train_rows if r.get("qType") == "A"]
            dev_rows = [r for r in dev_rows if r.get("qType") == "A"]
        if args.max_train_samples is not None:
            train_rows = train_rows[: args.max_train_samples]
        if args.max_eval_samples is not None:
            dev_rows = dev_rows[: args.max_eval_samples]

    adapter_cfg_path = Path(args.model) / "adapter_config.json"
    active_lora_targets: list[str] = []
    if args.eval_only and adapter_cfg_path.exists():
        try:
            from peft import PeftConfig, PeftModel
        except ImportError as exc:
            raise SystemExit("Install peft (`pip install peft`) to evaluate a LoRA adapter checkpoint.") from exc
        peft_cfg = PeftConfig.from_pretrained(args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        added = tokenizer.add_tokens(STRUCTURAL_TOKENS)
        base_model = _load_base_model(peft_cfg.base_model_name_or_path, tokenizer)
        model = PeftModel.from_pretrained(base_model, args.model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        added = tokenizer.add_tokens(STRUCTURAL_TOKENS)
        model = _load_base_model(args.model, tokenizer)
        if not args.eval_only and args.use_lora:
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except ImportError as exc:
                raise SystemExit("Install peft (`pip install peft`) to use --use-lora.") from exc
            requested = [s.strip() for s in args.lora_targets.split(",") if s.strip()]
            active_lora_targets = _find_lora_targets(model, requested)
            if not active_lora_targets:
                raise ValueError(f"None of requested --lora-targets {requested} matched Linear layers in {args.model}")
            modules_to_save = ["lm_head"] if args.direction == "forward" else None
            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=active_lora_targets,
                modules_to_save=modules_to_save,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()

    train_ds = Seq2SeqTextDataset(
        train_rows, tokenizer, args.direction, args.max_source_len, args.max_target_len, task=args.task
    )
    dev_ds = Seq2SeqTextDataset(
        dev_rows, tokenizer, args.direction, args.max_source_len, args.max_target_len, task=args.task
    )

    tr_src_unk, tr_tgt_unk = count_unks(train_ds, tokenizer.unk_token_id)
    dv_src_unk, dv_tgt_unk = count_unks(dev_ds, tokenizer.unk_token_id)
    print(
        f"Loaded {args.model} ({args.direction}); added {added} structural tokens "
        f"(vocab={len(tokenizer)})."
    )
    print(
        f"<unk> audit -- train: src={tr_src_unk}, tgt={tr_tgt_unk} | "
        f"dev: src={dv_src_unk}, tgt={dv_tgt_unk}"
    )

    # Never enable fp16 on T5 (causes NaN overflow); use bf16 when hardware supports it.
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"Precision: {'bf16' if use_bf16 else 'fp32'} (device={'cuda' if torch.cuda.is_available() else 'cpu'})")

    if args.direction == "forward":
        metric_for_best = "sexpr_exact_match" if args.task == "grailqability" else "sparql_exact_match"
        greater_is_better = True
    else:
        metric_for_best = "eval_loss"
        greater_is_better = False

    ta_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    training_kwargs = {
        "output_dir": str(args.output_dir / "checkpoints"),
        eval_key: "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "epoch",
        "learning_rate": args.lr,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "weight_decay": args.weight_decay,
        "warmup_steps": int(math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)) * args.epochs * args.warmup_ratio),
        "num_train_epochs": args.epochs,
        "predict_with_generate": not is_paraphrase,
        "generation_max_length": args.max_target_len,
        "generation_num_beams": args.num_beams,
        "bf16": use_bf16,
        "fp16": False,
        "load_best_model_at_end": not args.eval_only,
        "metric_for_best_model": metric_for_best,
        "greater_is_better": greater_is_better,
        "save_total_limit": 2,
        "seed": args.seed,
        "report_to": "none",
    }
    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    def compute_metrics(eval_pred) -> dict[str, float]:
        preds, _ = eval_pred
        decoded = safe_decode(preds, tokenizer, args.direction)
        metrics, _ = score_predictions(
            decoded, dev_rows, args.direction, task=args.task, verbal_to_mid=verbal_to_mid
        )
        return metrics

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    trainer_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    tok_kwarg = {"processing_class": tokenizer} if "processing_class" in trainer_params else {"tokenizer": tokenizer}

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=collator,
        compute_metrics=None if is_paraphrase else compute_metrics,
        **tok_kwarg,
    )

    if not args.eval_only:
        resume_ckpt = args.resume_from_checkpoint or (
            _find_latest_checkpoint(args.output_dir / "checkpoints") if args.resume else None
        )
        if resume_ckpt is not None:
            print(f"Resuming training from checkpoint: {resume_ckpt}")
        trainer.train(resume_from_checkpoint=resume_ckpt)
        best_dir = args.output_dir / "best_model"
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))

    if is_paraphrase:
        eval_res = trainer.evaluate()
        eval_loss = float(eval_res["eval_loss"])
        dev_metrics = {
            "loss": eval_loss,
            "perplexity": round(math.exp(eval_loss), 4),
        }
    else:
        dev_out = trainer.predict(dev_ds)
        dev_preds = safe_decode(dev_out.predictions, tokenizer, args.direction)
        dev_metrics, dev_records = score_predictions(
            dev_preds, dev_rows, args.direction, task=args.task, verbal_to_mid=verbal_to_mid
        )
        if "test_loss" in dev_out.metrics:
            dev_metrics["loss"] = float(dev_out.metrics["test_loss"])

        (args.output_dir / "dev_predictions.json").write_text(
            json.dumps(dev_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    run_config = {
        "task": args.task,
        "model": args.model,
        "direction": args.direction,
        "eval_only": args.eval_only,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_beams": args.num_beams,
        "seed": args.seed,
        "use_lora": bool(args.use_lora or (args.eval_only and adapter_cfg_path.exists())),
        "lora_r": args.lora_r if args.use_lora else None,
        "lora_alpha": args.lora_alpha if args.use_lora else None,
        "lora_dropout": args.lora_dropout if args.use_lora else None,
        "lora_targets": active_lora_targets if args.use_lora else None,
        "precision": "bf16" if use_bf16 else "fp32",
        "added_structural_tokens": STRUCTURAL_TOKENS,
        "vocab_size": len(tokenizer),
        "unk_audit": {
            "train_src": tr_src_unk,
            "train_tgt": tr_tgt_unk,
            "dev_src": dv_src_unk,
            "dev_tgt": dv_tgt_unk,
        },
        "dev_metrics": dev_metrics,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Dev metrics:", json.dumps(dev_metrics, indent=2))

    if args.eval_test and not is_paraphrase:
        test_rows = load_jsonl(args.data_dir / "test.jsonl")
        if args.task == "grailqability":
            test_rows = [r for r in test_rows if r.get("qType") == "A"]
        test_ds = Seq2SeqTextDataset(
            test_rows, tokenizer, args.direction, args.max_source_len, args.max_target_len, task=args.task
        )
        test_out = trainer.predict(test_ds)
        test_preds = safe_decode(test_out.predictions, tokenizer, args.direction)
        test_metrics, test_records = score_predictions(
            test_preds, test_rows, args.direction, task=args.task, verbal_to_mid=verbal_to_mid
        )
        if "test_loss" in test_out.metrics:
            test_metrics["loss"] = float(test_out.metrics["test_loss"])
        (args.output_dir / "test_predictions.json").write_text(
            json.dumps(test_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (args.output_dir / "test_metrics.json").write_text(
            json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("Test metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
