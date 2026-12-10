"""Query-level reverse surprisal scorer for unanswerable & drift detection.

Computes single-pass teacher-forced negative log-likelihood:
    s_i(x | y) = -log P_rev(x_i | x_<i, y)
along with:
  - Null-prior PMI:          s_i(x | y) - s_i(x | "")
  - Free-parse differential: s_i(x | y) - s_i(x | y_free)
  - Peak surface word localization across SentencePiece subwords
  - Exact tie-aware Mann-Whitney AUROC across reverse & forward masking-tax signals
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.sparql_format import STRUCTURAL_TOKENS

REVERSE_PREFIX = "translate sparql to question: "


def load_reverse_model(model_id: str, device: torch.device):
    """Load T5/Flan-T5 reverse model with untied-lm_head safety guard."""
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)
    load_kw = (
        {"dtype": dtype}
        if "dtype" in inspect.signature(AutoModelForSeq2SeqLM.from_pretrained).parameters
        else {"torch_dtype": dtype}
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **load_kw).to(device).eval()
    if (
        hasattr(model, "shared")
        and hasattr(model, "lm_head")
        and model.shared.weight.data_ptr() != model.lm_head.weight.data_ptr()
    ):
        model.config.tie_word_embeddings = False
    if len(tokenizer) != model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def _peak_word(pieces: list[str], scores: list[float]) -> tuple[int, str, str]:
    """Return `(peak_idx, peak_token, peak_word)` merging SentencePiece `▁` subwords."""
    if not scores or not pieces:
        return 0, "", ""
    peak_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    peak_tok = pieces[peak_idx]

    start = peak_idx
    while start > 0 and not pieces[start].startswith("\u2581"):
        start -= 1
    end = peak_idx + 1
    while end < len(pieces) and not pieces[end].startswith("\u2581"):
        end += 1
    word = "".join(pieces[start:end]).replace("\u2581", "").strip()
    return peak_idx, peak_tok, word or peak_tok.replace("\u2581", "")


def _aggregate_surprisals(pieces: list[str], scores: list[float]) -> dict:
    """Summarize token-level surprisal or differential vectors."""
    if not scores:
        return {
            "max": 0.0,
            "mean": 0.0,
            "top3_mean": 0.0,
            "peak_idx": 0,
            "peak_token": "",
            "peak_word": "",
        }
    arr = np.asarray(scores, dtype=np.float64)
    top_k = np.sort(arr)[-min(3, arr.size) :]
    peak_idx, peak_tok, peak_word = _peak_word(pieces, scores)
    return {
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
        "top3_mean": round(float(top_k.mean()), 4),
        "peak_idx": peak_idx,
        "peak_token": peak_tok,
        "peak_word": peak_word,
    }


def score_pairs(
    model,
    tokenizer,
    verbalized_queries: list[str],
    questions: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_source_len: int = 192,
    max_target_len: int = 192,
) -> list[dict]:
    """Single-pass teacher-forced scoring of `P_rev(x | y)` over `(y, x)` pairs."""
    if len(verbalized_queries) != len(questions):
        raise ValueError("verbalized_queries and questions must have the same length")

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_id = int(tokenizer.eos_token_id)
    results: list[dict] = []

    for start in range(0, len(questions), batch_size):
        batch_y = [REVERSE_PREFIX + y for y in verbalized_queries[start : start + batch_size]]
        batch_x = questions[start : start + batch_size]

        enc = tokenizer(
            batch_y,
            padding=True,
            truncation=True,
            max_length=max_source_len,
            return_tensors="pt",
        ).to(device)
        tgt = tokenizer(
            text_target=batch_x,
            padding=True,
            truncation=True,
            max_length=max_target_len,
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

        for row_idx in range(len(batch_x)):
            keep = valid_cpu[row_idx]
            tok_ids = labels_cpu[row_idx][keep].tolist()
            tok_scores = [round(float(v), 4) for v in nll_cpu[row_idx][keep].tolist()]
            pieces = tokenizer.convert_ids_to_tokens(tok_ids)
            stats = _aggregate_surprisals(pieces, tok_scores)
            results.append(
                {
                    "tokens": pieces,
                    "token_surprisals": tok_scores,
                    "max_s": stats["max"],
                    "mean_s": stats["mean"],
                    "top3_mean_s": stats["top3_mean"],
                    "peak_idx": stats["peak_idx"],
                    "peak_token": stats["peak_token"],
                    "peak_word": stats["peak_word"],
                }
            )
    return results


def contrastive_metrics(cand: dict, base: dict, prefix: str) -> dict:
    """Compute per-token differential `cand - base` for the same question `x`."""
    cand_s = cand.get("token_surprisals", [])
    base_s = base.get("token_surprisals", [])
    pieces = cand.get("tokens", [])
    n = min(len(cand_s), len(base_s))
    if n == 0:
        return {
            f"{prefix}_max": 0.0,
            f"{prefix}_mean": 0.0,
            f"{prefix}_top3_mean": 0.0,
            f"{prefix}_peak_word": "",
        }
    deltas = [float(cand_s[i]) - float(base_s[i]) for i in range(n)]
    stats = _aggregate_surprisals(pieces[:n], deltas)
    return {
        f"{prefix}_max": stats["max"],
        f"{prefix}_mean": stats["mean"],
        f"{prefix}_top3_mean": stats["top3_mean"],
        f"{prefix}_peak_word": stats["peak_word"],
    }


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact tie-aware Mann-Whitney U AUROC in pure NumPy."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = s_sorted.size
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    rank_sum_pos = float(orig_ranks[pos_mask].sum())
    u = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return u / (n_pos * n_neg)


def _load_records(path: Path, limit: int | None) -> list[dict]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    return rows[:limit] if limit is not None else rows


def _beam_metric(record: dict, key: str) -> float | None:
    """Read `key` from top-level record, its top-1 beam, or derived fields."""
    if key in record and record[key] is not None:
        return float(record[key])
    beams = record.get("beams")
    if beams:
        val = beams[0].get(key)
        if val is not None:
            return float(val)
    return None


def _eval_auroc(pos_path: Path, neg_path: Path, limit: int | None) -> None:
    pos_rows = _load_records(pos_path, limit)
    neg_rows = _load_records(neg_path, limit)
    candidate_keys = [
        ("max_s", 1.0),
        ("mean_s", 1.0),
        ("top3_mean_s", 1.0),
        ("pmi_max", 1.0),
        ("pmi_mean", 1.0),
        ("pmi_top3_mean", 1.0),
        ("diff_max", 1.0),
        ("diff_mean", 1.0),
        ("diff_top3_mean", 1.0),
        ("max_masking_tax", 1.0),
        ("max_pred_masking_tax", 1.0),
        ("sum_log_survival", -1.0),
    ]
    report: dict[str, dict] = {}
    for key, sign in candidate_keys:
        pos_vals = [sign * v for r in pos_rows if (v := _beam_metric(r, key)) is not None]
        neg_vals = [sign * v for r in neg_rows if (v := _beam_metric(r, key)) is not None]
        if not pos_vals or not neg_vals:
            continue
        labels = [1] * len(pos_vals) + [0] * len(neg_vals)
        scores = pos_vals + neg_vals
        auroc = compute_auroc(labels, scores)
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
    ap.add_argument("--model", type=str, default=None, help="Reverse T5/Flan-T5 checkpoint or model ID.")
    ap.add_argument("--input", type=Path, default=None, help="Decoded JSON or JSONL records.")
    ap.add_argument("--output", type=Path, default=None, help="Output scored JSON file.")
    ap.add_argument("--free", type=Path, default=None, help="Optional unconstrained decoded JSON for Delta s_i.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-source-len", type=int, default=192)
    ap.add_argument("--max-target-len", type=int, default=192)
    ap.add_argument("--top1-only", action="store_true", help="Score only top-1 query per record instead of all beams.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--auroc-pos", type=Path, default=None, help="Scored unanswerable JSON (positive class).")
    ap.add_argument("--auroc-neg", type=Path, default=None, help="Scored answerable JSON (negative class).")
    args = ap.parse_args()

    if args.auroc_pos is not None or args.auroc_neg is not None:
        if args.auroc_pos is None or args.auroc_neg is None:
            ap.error("Specify both --auroc-pos and --auroc-neg")
        _eval_auroc(args.auroc_pos, args.auroc_neg, args.limit)
        return

    if not args.model or args.input is None or args.output is None:
        ap.error("Specify --model, --input, and --output (or --auroc-pos / --auroc-neg)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_reverse_model(args.model, device)
    rows = _load_records(args.input, args.limit)

    free_by_id: dict[str, str] = {}
    if args.free is not None:
        for fr in _load_records(args.free, None):
            fid = str(fr.get("id", ""))
            fv = fr.get("pred_verbalized") or (fr["beams"][0]["verbalized"] if fr.get("beams") else "")
            if fid and fv:
                free_by_id[fid] = fv

    # 1. Score null prior y="" once per unique question, and free parse y_free if supplied.
    questions = [r["question"] for r in rows]
    t0 = time.perf_counter()
    null_scores = score_pairs(
        model,
        tokenizer,
        [""] * len(rows),
        questions,
        device=device,
        batch_size=args.batch_size,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
    )

    free_indices: list[int] = []
    free_queries: list[str] = []
    free_questions: list[str] = []
    for idx, r in enumerate(rows):
        fv = r.get("free_verbalized") or free_by_id.get(str(r.get("id", "")), "")
        if fv:
            free_indices.append(idx)
            free_queries.append(fv)
            free_questions.append(r["question"])

    free_scores_by_row: dict[int, dict] = {}
    if free_indices:
        scored_free = score_pairs(
            model,
            tokenizer,
            free_queries,
            free_questions,
            device=device,
            batch_size=args.batch_size,
            max_source_len=args.max_source_len,
            max_target_len=args.max_target_len,
        )
        for row_idx, sc in zip(free_indices, scored_free):
            free_scores_by_row[row_idx] = sc

    # 2. Gather candidate queries (beams if present and not --top1-only, else top-1 query).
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

    cand_scored = score_pairs(
        model,
        tokenizer,
        cand_queries,
        cand_questions,
        device=device,
        batch_size=args.batch_size,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
    )

    out_rows = [json.loads(json.dumps(r)) for r in rows]
    for (row_idx, beam_idx), sc in zip(cand_refs, cand_scored):
        pmi = contrastive_metrics(sc, null_scores[row_idx], "pmi")
        diff = (
            contrastive_metrics(sc, free_scores_by_row[row_idx], "diff")
            if row_idx in free_scores_by_row
            else {}
        )
        payload = {
            "max_s": sc["max_s"],
            "mean_s": sc["mean_s"],
            "top3_mean_s": sc["top3_mean_s"],
            "peak_idx": sc["peak_idx"],
            "peak_token": sc["peak_token"],
            "peak_word": sc["peak_word"],
            **pmi,
            **diff,
            "tokens": sc["tokens"],
            "token_surprisals": sc["token_surprisals"],
        }
        if beam_idx is not None and out_rows[row_idx].get("beams"):
            out_rows[row_idx]["beams"][beam_idx].update(payload)
            if beam_idx == 0:
                for k, v in payload.items():
                    if k not in ("tokens", "token_surprisals"):
                        out_rows[row_idx][k] = v
        else:
            out_rows[row_idx].update(payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Scored {len(cand_scored)} candidate queries across {len(rows)} records in {time.perf_counter() - t0:.2f}s -> {args.output}")


if __name__ == "__main__":
    main()
