"""Fine-tune T5 / Flan-T5 on SPARKLE-style verbalized LC-QuAD 1.0 pairs.

Supports both directions:
  - forward: NL question -> verbalized SPARQL
  - reverse: verbalized SPARQL -> NL question (for query-level reverse surprisal)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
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

from src.sparql_format import (
    STRUCTURAL_TOKENS,
    canonicalize_sparql,
    normalize_verbalized,
    verbalized_to_sparql,
)

PREFIXES = {
    "forward": "translate question to sparql: ",
    "reverse": "translate sparql to question: ",
}


def load_jsonl(path: Path) -> list[dict]:
    """Read newline-delimited JSON records."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_pair(row: dict, direction: str) -> tuple[str, str]:
    """Return (source_text, target_text) for the chosen training direction."""
    if direction == "forward":
        return PREFIXES["forward"] + row["question"], row["verbalized"]
    if direction == "reverse":
        return PREFIXES["reverse"] + row["verbalized"], row["question"]
    raise ValueError(f"Unsupported direction: {direction}")


class Seq2SeqTextDataset(Dataset):
    """Tokenized source/target pairs for Seq2SeqTrainer."""

    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        direction: str,
        max_source_len: int,
        max_target_len: int,
    ) -> None:
        self.rows = rows
        sources, targets = zip(*(build_pair(r, direction) for r in rows))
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


def score_predictions(preds: list[str], rows: list[dict], direction: str) -> tuple[dict, list[dict]]:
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
            pred_sparql = None
            s_ok = False
            try:
                pred_sparql = verbalized_to_sparql(norm_pred, strict=False)
                s_ok = pred_sparql == canonicalize_sparql(row["sparql"])
            except ValueError:
                parse_errors += 1
            s_match += int(s_ok)
            records.append(
                {
                    "id": row["id"],
                    "kind": row["kind"],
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
        metrics = {
            "verbalized_exact_match": v_match / n,
            "sparql_exact_match": s_match / n,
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
                "kind": row["kind"],
                "verbalized": row["verbalized"],
                "gold_question": row["question"],
                "pred_question": pred,
                "exact_match": ok,
            }
        )
    metrics = {"exact_match": exact / max(len(rows), 1)}
    return metrics, records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=str, default="t5-small", help="Base T5/Flan-T5 checkpoint ID.")
    ap.add_argument("--direction", choices=("forward", "reverse"), default="forward")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--output-dir", type=Path, required=True)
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
    args = ap.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    dev_rows = load_jsonl(args.data_dir / "dev.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    added = tokenizer.add_tokens(STRUCTURAL_TOKENS)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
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

    train_ds = Seq2SeqTextDataset(
        train_rows, tokenizer, args.direction, args.max_source_len, args.max_target_len
    )
    dev_ds = Seq2SeqTextDataset(
        dev_rows, tokenizer, args.direction, args.max_source_len, args.max_target_len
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

    metric_for_best = "sparql_exact_match" if args.direction == "forward" else "eval_loss"
    greater_is_better = args.direction == "forward"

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
        "predict_with_generate": True,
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
        metrics, _ = score_predictions(decoded, dev_rows, args.direction)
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
        compute_metrics=compute_metrics,
        **tok_kwarg,
    )

    if not args.eval_only:
        trainer.train()
        best_dir = args.output_dir / "best_model"
        trainer.save_model(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))

    dev_out = trainer.predict(dev_ds)
    dev_preds = safe_decode(dev_out.predictions, tokenizer, args.direction)
    dev_metrics, dev_records = score_predictions(dev_preds, dev_rows, args.direction)
    if "test_loss" in dev_out.metrics:
        dev_metrics["loss"] = float(dev_out.metrics["test_loss"])

    (args.output_dir / "dev_predictions.json").write_text(
        json.dumps(dev_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    run_config = {
        "model": args.model,
        "direction": args.direction,
        "eval_only": args.eval_only,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "num_beams": args.num_beams,
        "seed": args.seed,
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

    if args.eval_test:
        test_rows = load_jsonl(args.data_dir / "test.jsonl")
        test_ds = Seq2SeqTextDataset(
            test_rows, tokenizer, args.direction, args.max_source_len, args.max_target_len
        )
        test_out = trainer.predict(test_ds)
        test_preds = safe_decode(test_out.predictions, tokenizer, args.direction)
        test_metrics, test_records = score_predictions(test_preds, test_rows, args.direction)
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
