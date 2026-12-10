"""Single-model round-trip back-translation and bidirectional conditional perplexity scorer.

Loads one shared T5 / Flan-T5 base model with optional switchable LoRA adapters:
  1. `sparql_to_nl` adapter ON -> translates candidate SPARQL back into English (x').
  2. `nl_to_nl` adapter ON (or `disable_adapter()` un-adapted) -> measures bidirectional
     conditional perplexity PPL(x'|x) and PPL(x|x'), plus token-level peak mismatch.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.reverse_surprisal import _peak_word, compute_auroc
from src.sparql_format import STRUCTURAL_TOKENS

REVERSE_PREFIX = "translate sparql to question: "
PARAPHRASE_PREFIX = "Paraphrase this question: "
BASELINE_PREFIX = "Write a question:"


def _is_adapter_dir(path: str | None) -> bool:
    return bool(path) and (Path(path) / "adapter_config.json").exists()


def load_roundtrip_model(
    base_model: str,
    rev_adapter: str | None,
    nl_adapter: str | None,
    device: torch.device,
    local_files_only: bool = False,
):
    """Load one shared Flan-T5 backbone and attach available PEFT adapters."""
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    load_kw = (
        {"dtype": dtype}
        if "dtype" in inspect.signature(AutoModelForSeq2SeqLM.from_pretrained).parameters
        else {"torch_dtype": dtype}
    )
    if local_files_only:
        load_kw["local_files_only"] = True

    tok_source = rev_adapter if (rev_adapter and (Path(rev_adapter) / "tokenizer_config.json").exists()) else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_source, use_fast=True, local_files_only=local_files_only)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)

    base = AutoModelForSeq2SeqLM.from_pretrained(base_model, **load_kw)
    if (
        hasattr(base, "shared")
        and hasattr(base, "lm_head")
        and base.shared.weight.data_ptr() != base.lm_head.weight.data_ptr()
    ):
        base.config.tie_word_embeddings = False
    base.resize_token_embeddings(len(tokenizer))

    has_rev = _is_adapter_dir(rev_adapter)
    has_nl = _is_adapter_dir(nl_adapter)
    if not has_rev and not has_nl:
        return base.to(device).eval(), tokenizer, False, False

    try:
        from peft import PeftModel
    except ImportError as exc:
        raise SystemExit("Install peft (`pip install peft`) to load LoRA adapters.") from exc

    if has_rev:
        model = PeftModel.from_pretrained(base, rev_adapter, adapter_name="sparql_to_nl")
        if has_nl:
            model.load_adapter(nl_adapter, adapter_name="nl_to_nl")
    else:
        model = PeftModel.from_pretrained(base, nl_adapter, adapter_name="nl_to_nl")

    return model.to(device).eval(), tokenizer, has_rev, has_nl


def generate_backtranslations(
    model,
    tokenizer,
    verbalized_queries: list[str],
    device: torch.device,
    batch_size: int = 32,
    num_beams: int = 4,
    max_new_tokens: int = 96,
    max_source_len: int = 192,
) -> list[str]:
    """Generate plain-English back-translations x' from verbalized SPARQL queries y."""
    outputs: list[str] = []
    for start in range(0, len(verbalized_queries), batch_size):
        prompts = [REVERSE_PREFIX + (y or "") for y in verbalized_queries[start : start + batch_size]]
        enc = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_source_len,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            gen_ids = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=num_beams)
        outputs.extend(s.strip() for s in tokenizer.batch_decode(gen_ids, skip_special_tokens=True))
    return outputs


def score_conditional_ppl(
    model,
    tokenizer,
    contexts: list[str],
    targets: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_len: int = 192,
) -> list[dict]:
    """Compute teacher-forced conditional perplexity and peak-surprise word for each (ctx, tgt)."""
    if len(contexts) != len(targets):
        raise ValueError("contexts and targets must have the same length")

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_id = int(tokenizer.eos_token_id)
    results: list[dict] = []

    for start in range(0, len(targets), batch_size):
        batch_ctx = contexts[start : start + batch_size]
        batch_tgt = targets[start : start + batch_size]

        enc = tokenizer(
            batch_ctx,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        tgt = tokenizer(
            text_target=batch_tgt,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)

        raw_labels = tgt["input_ids"]
        labels = raw_labels.masked_fill(raw_labels == pad_id, -100)
        safe_labels = labels.clamp(min=0)

        with torch.no_grad():
            logits = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                labels=labels,
            ).logits.float()
            nll = -F.log_softmax(logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)

        valid_mask = (labels != -100) & (labels != eos_id)
        nll_cpu = nll.cpu()
        labels_cpu = raw_labels.cpu()
        valid_cpu = valid_mask.cpu()

        for row_idx in range(len(batch_tgt)):
            keep = valid_cpu[row_idx]
            tok_ids = labels_cpu[row_idx][keep].tolist()
            vals = [round(float(v), 4) for v in nll_cpu[row_idx][keep].tolist()]
            pieces = tokenizer.convert_ids_to_tokens(tok_ids)
            if not vals:
                results.append(
                    {
                        "ppl": 1.0,
                        "mean_nll": 0.0,
                        "max_nll": 0.0,
                        "peak_word": "",
                        "token_nlls": [],
                    }
                )
                continue
            mean_nll = float(sum(vals) / len(vals))
            _, _, peak_word = _peak_word(pieces, vals)
            results.append(
                {
                    "ppl": round(math.exp(mean_nll), 4),
                    "mean_nll": round(mean_nll, 4),
                    "max_nll": round(float(max(vals)), 4),
                    "peak_word": peak_word,
                    "token_nlls": vals,
                }
            )
    return results


def _load_records(path: Path, limit: int | None) -> list[dict]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    return rows[:limit] if limit is not None else rows


def _beam_metric(record: dict, key: str) -> float | None:
    if key in record and record[key] is not None:
        return float(record[key])
    beams = record.get("beams")
    if beams:
        val = beams[0].get(key)
        if val is not None:
            return float(val)
    return None


def eval_separation(pos_path: Path, neg_path: Path, limit: int | None) -> None:
    """Compute tie-aware Mann-Whitney AUROC across round-trip and masking-tax signals."""
    pos_rows = _load_records(pos_path, limit)
    neg_rows = _load_records(neg_path, limit)
    metric_specs = [
        ("ppl_fwd", 1.0),
        ("ppl_bwd", 1.0),
        ("ppl_sym_max", 1.0),
        ("ppl_sym_mean", 1.0),
        ("max_nll_fwd", 1.0),
        ("max_nll_bwd", 1.0),
        ("max_nll_sym", 1.0),
        ("max_drop_bwd", 1.0),
        ("max_drop_fwd", 1.0),
        ("max_masking_tax", 1.0),
        ("max_pred_masking_tax", 1.0),
        ("sum_log_survival", -1.0),
    ]
    report: dict[str, dict] = {}
    for key, sign in metric_specs:
        pos_vals = [sign * v for r in pos_rows if (v := _beam_metric(r, key)) is not None]
        neg_vals = [sign * v for r in neg_rows if (v := _beam_metric(r, key)) is not None]
        if not pos_vals or not neg_vals:
            continue
        labels = [1] * len(pos_vals) + [0] * len(neg_vals)
        auroc = compute_auroc(labels, pos_vals + neg_vals)
        report[key] = {
            "auroc": round(float(auroc), 4),
            "n_pos": len(pos_vals),
            "n_neg": len(neg_vals),
            "pos_mean": round(float(np.mean(pos_vals) * sign), 4),
            "neg_mean": round(float(np.mean(neg_vals) * sign), 4),
        }
    print(json.dumps({"pos": str(pos_path), "neg": str(neg_path), "metrics": report}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=str, default="google/flan-t5-base")
    ap.add_argument("--rev-adapter", type=str, default=None, help="Path to sparql_to_nl PEFT LoRA adapter.")
    ap.add_argument(
        "--nl-adapter",
        type=str,
        default=None,
        help="Path to nl_to_nl PEFT LoRA adapter (if omitted, uses un-adapted base weights).",
    )
    ap.add_argument("--input", type=Path, default=None, help="Decoded JSON or JSONL file.")
    ap.add_argument("--output", type=Path, default=None, help="Output scored JSON file.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--top1-only", action="store_true", help="Score only top-1 candidate per record.")
    ap.add_argument(
        "--with-baseline",
        action="store_true",
        help="Also compute baseline-adjusted drops relative to `'Write a question:'`.",
    )
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval-sep", action="store_true", help="Evaluate AUROC separation between --pos and --neg.")
    ap.add_argument("--pos", type=Path, default=None, help="Scored unanswerable JSON (positive class).")
    ap.add_argument("--neg", type=Path, default=None, help="Scored answerable JSON (negative class).")
    args = ap.parse_args()

    if args.eval_sep:
        if args.pos is None or args.neg is None:
            ap.error("--eval-sep requires both --pos and --neg")
        eval_separation(args.pos, args.neg, args.limit)
        return

    if args.input is None or args.output is None:
        ap.error("Specify --input and --output (or --eval-sep --pos ... --neg ...)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, has_rev, has_nl = load_roundtrip_model(
        args.base_model,
        args.rev_adapter,
        args.nl_adapter,
        device=device,
        local_files_only=args.local_files_only,
    )
    rows = _load_records(args.input, args.limit)
    t0 = time.perf_counter()

    cand_refs: list[tuple[int, int | None]] = []
    cand_queries: list[str] = []
    cand_questions: list[str] = []
    for idx, r in enumerate(rows):
        beams = r.get("beams")
        if beams and not args.top1_only:
            for b_idx, b in enumerate(beams):
                cand_refs.append((idx, b_idx))
                cand_queries.append(b.get("verbalized") or "")
                cand_questions.append(r["question"])
        else:
            q_v = (
                (beams[0].get("verbalized") if beams else None)
                or r.get("pred_verbalized")
                or r.get("gold_verbalized")
                or r.get("verbalized")
                or ""
            )
            cand_refs.append((idx, 0 if beams else None))
            cand_queries.append(q_v)
            cand_questions.append(r["question"])

    # Step 1: Translate each candidate SPARQL query back into English (sparql_to_nl ON if attached).
    if has_rev:
        model.set_adapter("sparql_to_nl")
        rev_ctx = contextlib.nullcontext()
    elif has_nl:
        rev_ctx = model.disable_adapter()
    else:
        rev_ctx = contextlib.nullcontext()

    with rev_ctx:
        backtrans = generate_backtranslations(
            model,
            tokenizer,
            cand_queries,
            device=device,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
        )

    # Step 2: Score bidirectional conditional perplexity (nl_to_nl ON, else un-adapted base).
    if has_nl:
        model.set_adapter("nl_to_nl")
        ppl_ctx = contextlib.nullcontext()
    elif has_rev:
        ppl_ctx = model.disable_adapter()
    else:
        ppl_ctx = contextlib.nullcontext()

    with ppl_ctx:
        fwd_scores = score_conditional_ppl(
            model,
            tokenizer,
            [PARAPHRASE_PREFIX + x for x in cand_questions],
            backtrans,
            device=device,
            batch_size=args.batch_size,
        )
        bwd_scores = score_conditional_ppl(
            model,
            tokenizer,
            [PARAPHRASE_PREFIX + xp for xp in backtrans],
            cand_questions,
            device=device,
            batch_size=args.batch_size,
        )
        base_x = None
        base_xp = None
        if args.with_baseline:
            # Score unique user questions once for efficiency.
            uniq_q = list(dict.fromkeys(r["question"] for r in rows))
            uniq_scores = score_conditional_ppl(
                model,
                tokenizer,
                [BASELINE_PREFIX] * len(uniq_q),
                uniq_q,
                device=device,
                batch_size=args.batch_size,
            )
            q_to_base = dict(zip(uniq_q, uniq_scores))
            base_x = [q_to_base[q] for q in cand_questions]
            base_xp = score_conditional_ppl(
                model,
                tokenizer,
                [BASELINE_PREFIX] * len(backtrans),
                backtrans,
                device=device,
                batch_size=args.batch_size,
            )

    out_rows = [json.loads(json.dumps(r)) for r in rows]
    for i, ((row_idx, beam_idx), xp, fs, bs) in enumerate(zip(cand_refs, backtrans, fwd_scores, bwd_scores)):
        payload = {
            "backtranslation": xp,
            "ppl_fwd": fs["ppl"],
            "ppl_bwd": bs["ppl"],
            "ppl_sym_max": max(fs["ppl"], bs["ppl"]),
            "ppl_sym_mean": round(0.5 * (fs["ppl"] + bs["ppl"]), 4),
            "max_nll_fwd": fs["max_nll"],
            "max_nll_bwd": bs["max_nll"],
            "max_nll_sym": max(fs["max_nll"], bs["max_nll"]),
            "peak_word_fwd": fs["peak_word"],
            "peak_word_bwd": bs["peak_word"],
        }
        if args.with_baseline and base_x is not None and base_xp is not None:
            bx = base_x[i]["token_nlls"]
            bxp = base_xp[i]["token_nlls"]
            n_bwd = min(len(bs["token_nlls"]), len(bx))
            n_fwd = min(len(fs["token_nlls"]), len(bxp))
            payload["max_drop_bwd"] = (
                round(max(bs["token_nlls"][k] - bx[k] for k in range(n_bwd)), 4) if n_bwd else 0.0
            )
            payload["max_drop_fwd"] = (
                round(max(fs["token_nlls"][k] - bxp[k] for k in range(n_fwd)), 4) if n_fwd else 0.0
            )

        if beam_idx is not None and out_rows[row_idx].get("beams"):
            out_rows[row_idx]["beams"][beam_idx].update(payload)
            if beam_idx == 0:
                out_rows[row_idx].update(payload)
        else:
            out_rows[row_idx].update(payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Scored {len(cand_queries)} round-trips (rev_adapter={has_rev}, nl_adapter={has_nl}) "
        f"in {time.perf_counter() - t0:.2f}s -> {args.output}"
    )


if __name__ == "__main__":
    main()
