"""Phase 2 Go/No-Go Smoke Test across all three switchable LoRA adapters on one Flan-T5-base model."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.abox_index import ABoxIndex
from src.constrained_decode import decode_records
from src.reverse_surprisal import compute_auroc
from src.roundtrip_perplexity import BASELINE_PREFIX, PARAPHRASE_PREFIX, generate_backtranslations, score_conditional_ppl
from src.sparql_format import STRUCTURAL_TOKENS

POST2016_SPECS: list[tuple[str, str, str]] = [
    ("ChatGPT", "SELECT", "Who is the developer of ChatGPT?"),
    ("COVID-19", "SELECT", "What is the cause of COVID-19?"),
    ("TikTok", "SELECT", "Which company owns TikTok?"),
    ("Anthropic", "SELECT", "Who is the CEO of Anthropic?"),
    ("Disney+", "SELECT", "Which company owns Disney+?"),
    ("Nintendo Switch", "SELECT", "Who is the manufacturer of Nintendo Switch?"),
    ("PlayStation 5", "SELECT", "Who is the developer of PlayStation 5?"),
    ("Valorant", "SELECT", "Which company developed Valorant?"),
    ("Elden Ring", "SELECT", "Who directed Elden Ring?"),
    ("Baldur's Gate 3", "SELECT", "Who is the developer of Baldur's Gate 3?"),
    ("Palworld", "SELECT", "Which studio developed Palworld?"),
    ("Fortnite Battle Royale", "SELECT", "Who developed Fortnite Battle Royale?"),
    ("Genshin Impact", "SELECT", "Which company published Genshin Impact?"),
    ("Squid Game", "SELECT", "Who created Squid Game?"),
    ("Ted Lasso", "SELECT", "Who is the creator of Ted Lasso?"),
    ("Stranger Things", "SELECT", "Who created Stranger Things?"),
    ("The Mandalorian", "SELECT", "Who is the creator of The Mandalorian?"),
    ("Everything Everywhere All at Once", "SELECT", "Who directed Everything Everywhere All at Once?"),
    ("Spider-Man: Into the Spider-Verse", "SELECT", "Who directed Spider-Man: Into the Spider-Verse?"),
    ("Billie Eilish", "SELECT", "Where was Billie Eilish born?"),
    ("Volodymyr Zelenskyy", "COUNT", "How many awards has Volodymyr Zelenskyy won?"),
    ("Olivia Rodrigo", "COUNT", "How many albums has Olivia Rodrigo released?"),
    ("The Eras Tour", "COUNT", "How many shows were in The Eras Tour?"),
    ("Greta Thunberg", "ASK", "Was Greta Thunberg born in Sweden?"),
    ("Midjourney", "ASK", "Is Midjourney headquartered in San Francisco?"),
]

_WORD_RE = re.compile(r"[a-z0-9]+")


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit is not None else rows


def _token_f1_distance(a: str, b: str) -> float:
    """Return 1 - bag-of-tokens F1 between two plain-English strings."""
    toks_a = _WORD_RE.findall((a or "").lower())
    toks_b = _WORD_RE.findall((b or "").lower())
    if not toks_a and not toks_b:
        return 0.0
    if not toks_a or not toks_b:
        return 1.0
    common = sum((Counter(toks_a) & Counter(toks_b)).values())
    if common == 0:
        return 1.0
    prec = common / len(toks_a)
    rec = common / len(toks_b)
    return round(1.0 - (2.0 * prec * rec / (prec + rec)), 4)


def build_smoke_oov_split(limit: int, abox_dir: Path, out_path: Path) -> list[dict]:
    """Build mixed unseen-LCQuAD + post-2016 OOV split and assert strict out-of-vocab guarantees."""
    train_text = Path("data/processed/train.jsonl").read_text(encoding="utf-8")
    train_lower = train_text.lower()
    entities_set = set((abox_dir / "entities.txt").read_text(encoding="utf-8").splitlines())

    oov_pool = _load_jsonl(Path("data/unanswerable/test_oov_vocab.jsonl"))
    half = limit // 2
    unseen_rows: list[dict] = []
    for r in oov_pool:
        masked_ents = r.get("masked_entities", [])
        if r.get("oov_target") == "entity" and masked_ents and all(e not in train_text for e in masked_ents):
            row = dict(r)
            row["oov_source"] = "unseen_lcquad_entity"
            unseen_rows.append(row)
            if len(unseen_rows) >= half:
                break
    if len(unseen_rows) < half:
        raise RuntimeError(f"Only found {len(unseen_rows)} strictly unseen LC-QuAD entity rows (needed {half}).")

    n_post = limit - len(unseen_rows)
    if n_post > len(POST2016_SPECS):
        raise ValueError(f"Requested {n_post} post-2016 rows, but only {len(POST2016_SPECS)} specs exist.")

    post_rows: list[dict] = []
    for idx, (entity, kind, question) in enumerate(POST2016_SPECS[:n_post]):
        assert f"[ {entity} : resource ]" not in entities_set, f"Entity leaked into DBpedia 2016-04: {entity}"
        assert entity.lower() not in train_lower, f"Entity leaked into LC-QuAD train: {entity}"
        post_rows.append(
            {
                "id": f"post2016_{idx:03d}",
                "source_id": f"post2016_{idx:03d}",
                "split": "smoke_oov",
                "category": "OOV_VOCAB",
                "oov_target": "post2016",
                "oov_source": "post2016",
                "kind": kind,
                "question": question,
                "gold_verbalized": "",
                "gold_sparql": "",
                "sparql": "",
                "verbalized": "",
                "masked_head_rel": [],
                "masked_rel_tail": [],
                "masked_predicates": [],
                "masked_entities": [],
            }
        )

    combined = unseen_rows + post_rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"Saved OOV smoke split ({len(unseen_rows)} unseen_lcquad_entity + {len(post_rows)} post2016) -> {out_path}",
        flush=True,
    )
    return combined


def load_shared_three_adapter_model(
    base_model: str,
    fwd_adapter: Path,
    rev_adapter: Path,
    nl_adapter: Path,
    device: torch.device,
    local_files_only: bool,
):
    """Load one shared Flan-T5-base model with nl_to_sparql, sparql_to_nl, and nl_to_nl adapters."""
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise SystemExit("Install peft (`pip install peft`) to run Phase 2 adapters.") from exc

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    load_kw = (
        {"dtype": dtype}
        if "dtype" in inspect.signature(AutoModelForSeq2SeqLM.from_pretrained).parameters
        else {"torch_dtype": dtype}
    )
    if local_files_only:
        load_kw["local_files_only"] = True

    tok_src = str(fwd_adapter) if (fwd_adapter / "tokenizer_config.json").exists() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=True, local_files_only=local_files_only)
    tokenizer.add_tokens(STRUCTURAL_TOKENS)

    base = AutoModelForSeq2SeqLM.from_pretrained(base_model, **load_kw)
    if (
        hasattr(base, "shared")
        and hasattr(base, "lm_head")
        and base.shared.weight.data_ptr() != base.lm_head.weight.data_ptr()
    ):
        base.config.tie_word_embeddings = False
    base.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(base, str(fwd_adapter), adapter_name="nl_to_sparql")
    model.load_adapter(str(rev_adapter), adapter_name="sparql_to_nl")
    model.load_adapter(str(nl_adapter), adapter_name="nl_to_nl")
    return model.to(device).eval(), tokenizer


def _score_direct_roundtrip(
    model,
    tokenizer,
    records: list[dict],
    backtrans: list[str],
    device: torch.device,
    batch_size: int,
    with_baseline: bool,
    prefix_key: str = "",
) -> list[dict]:
    """Score bidirectional conditional perplexity between record questions x and backtranslations x'."""
    questions = [r["question"] for r in records]
    fwd = score_conditional_ppl(
        model, tokenizer, [PARAPHRASE_PREFIX + x for x in questions], backtrans, device=device, batch_size=batch_size
    )
    bwd = score_conditional_ppl(
        model, tokenizer, [PARAPHRASE_PREFIX + xp for xp in backtrans], questions, device=device, batch_size=batch_size
    )
    base_x = base_xp = None
    if with_baseline:
        base_x = score_conditional_ppl(
            model, tokenizer, [BASELINE_PREFIX] * len(questions), questions, device=device, batch_size=batch_size
        )
        base_xp = score_conditional_ppl(
            model, tokenizer, [BASELINE_PREFIX] * len(backtrans), backtrans, device=device, batch_size=batch_size
        )

    out: list[dict] = []
    for i, (xp, f_s, b_s) in enumerate(zip(backtrans, fwd, bwd)):
        item: dict[str, object] = {
            f"{prefix_key}ppl_fwd": f_s["ppl"],
            f"{prefix_key}ppl_bwd": b_s["ppl"],
            f"{prefix_key}ppl_sym_max": max(f_s["ppl"], b_s["ppl"]),
            f"{prefix_key}ppl_sym_mean": round(0.5 * (f_s["ppl"] + b_s["ppl"]), 4),
            f"{prefix_key}max_nll_fwd": f_s["max_nll"],
            f"{prefix_key}max_nll_bwd": b_s["max_nll"],
            f"{prefix_key}max_nll_sym": max(f_s["max_nll"], b_s["max_nll"]),
        }
        if not prefix_key:
            item["backtranslation"] = xp
            item["peak_word_fwd"] = f_s["peak_word"]
            item["peak_word_bwd"] = b_s["peak_word"]
            item["token_f1_dist"] = _token_f1_distance(questions[i], xp)
        if with_baseline and base_x is not None and base_xp is not None:
            bx = base_x[i]["token_nlls"]
            bxp = base_xp[i]["token_nlls"]
            n_b = min(len(b_s["token_nlls"]), len(bx))
            n_f = min(len(f_s["token_nlls"]), len(bxp))
            drop_b = round(max(b_s["token_nlls"][k] - bx[k] for k in range(n_b)), 4) if n_b else 0.0
            drop_f = round(max(f_s["token_nlls"][k] - bxp[k] for k in range(n_f)), 4) if n_f else 0.0
            item["max_drop_fwd"] = drop_f
            item["max_drop_bwd"] = drop_b
            item["max_drop_sym"] = max(drop_f, drop_b)
        out.append(item)
    return out


def _score_pass_divergence(
    model,
    tokenizer,
    vocab_rows: list[dict],
    abox_rows: list[dict],
    device: torch.device,
    batch_size: int,
    prefix_key: str = "pass_",
) -> list[dict]:
    """Score Pass 1 <-> Pass 2 divergence between backtranslations x'_vocab and x'_abox."""
    xp_v = [r["backtranslation"] for r in vocab_rows]
    xp_a = [r["backtranslation"] for r in abox_rows]
    fwd = score_conditional_ppl(
        model, tokenizer, [PARAPHRASE_PREFIX + v for v in xp_v], xp_a, device=device, batch_size=batch_size
    )
    bwd = score_conditional_ppl(
        model, tokenizer, [PARAPHRASE_PREFIX + a for a in xp_a], xp_v, device=device, batch_size=batch_size
    )
    out: list[dict] = []
    for vr, ar, f_s, b_s in zip(vocab_rows, abox_rows, fwd, bwd):
        row: dict[str, object] = {
            f"{prefix_key}ppl_fwd": f_s["ppl"],
            f"{prefix_key}ppl_bwd": b_s["ppl"],
            f"{prefix_key}ppl_sym_max": max(f_s["ppl"], b_s["ppl"]),
            f"{prefix_key}max_nll_sym": max(f_s["max_nll"], b_s["max_nll"]),
        }
        if prefix_key == "pass_":
            row["pass_peak_word_fwd"] = f_s["peak_word"]
            row["pass_peak_word_bwd"] = b_s["peak_word"]
            row["pass_token_f1_dist"] = _token_f1_distance(vr["backtranslation"], ar["backtranslation"])
            row["sparql_changed"] = float((vr.get("pred_verbalized") or "") != (ar.get("pred_verbalized") or ""))
            row["vocab_backtranslation"] = vr["backtranslation"]
            row["vocab_pred_verbalized"] = vr.get("pred_verbalized") or ""
        out.append(row)
    return out


def _metric_val(r: dict, key: str) -> float | None:
    if key == "combined_oov":
        tax = r["beams"][0].get("max_masking_tax") if r.get("beams") else r.get("max_masking_tax")
        ppl = r.get("ppl_sym_max")
        return None if (tax is None or ppl is None) else float(tax) + math.log1p(float(ppl))
    if key == "combined_abox":
        tax = r["beams"][0].get("max_masking_tax") if r.get("beams") else r.get("max_masking_tax")
        ppl = r.get("pass_ppl_sym_max")
        return None if (tax is None or ppl is None) else float(tax) + math.log1p(float(ppl))
    if key in r and r[key] is not None:
        return float(r[key])
    beams = r.get("beams")
    if beams and key in beams[0] and beams[0][key] is not None:
        return float(beams[0][key])
    return None


def _compute_auroc_table(pos_rows: list[dict], neg_rows: list[dict], specs: list[tuple[str, float]]) -> dict:
    table: dict[str, dict] = {}
    for key, sign in specs:
        pvals = [sign * v for r in pos_rows if (v := _metric_val(r, key)) is not None]
        nvals = [sign * v for r in neg_rows if (v := _metric_val(r, key)) is not None]
        if not pvals or not nvals:
            continue
        labels = [1] * len(pvals) + [0] * len(nvals)
        auroc = compute_auroc(labels, pvals + nvals)
        table[key] = {
            "auroc": round(float(auroc), 4),
            "n_pos": len(pvals),
            "n_neg": len(nvals),
            "pos_mean": round(float(np.mean(pvals) * sign), 4),
            "neg_mean": round(float(np.mean(nvals) * sign), 4),
        }
    return table


def _print_table(title: str, table: dict) -> None:
    print(f"\n=== {title} ===", flush=True)
    for k, v in table.items():
        print(
            f"  {k:28s} | AUROC={v['auroc']:.4f} | pos={v['pos_mean']:8.4f} (n={v['n_pos']}) | neg={v['neg_mean']:8.4f} (n={v['n_neg']})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=str, default="google/flan-t5-base")
    ap.add_argument("--fwd-adapter", type=Path, default=Path("checkpoints/best_model_fwd"))
    ap.add_argument("--rev-adapter", type=Path, default=Path("checkpoints/best_model_rev"))
    ap.add_argument("--nl-adapter", type=Path, default=Path("checkpoints/best_model_nl"))
    ap.add_argument("--abox-dir", type=Path, default=Path("abox_index"))
    ap.add_argument("--model-slug", type=str, default="t5-small")
    ap.add_argument("--out-dir", type=Path, default=Path("results/phase2_smoke"))
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--decode-batch-size", type=int, default=8)
    ap.add_argument("--score-batch-size", type=int, default=16)
    ap.add_argument("--decode-beams", type=int, default=4)
    ap.add_argument("--rev-beams", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    oov_jsonl = Path("data/unanswerable") / f"smoke_oov{args.limit}.jsonl"
    oov_rows = build_smoke_oov_split(args.limit, args.abox_dir, oov_jsonl)
    ans_rows = _load_jsonl(Path("data/processed/test.jsonl"), args.limit)
    ed_rows = _load_jsonl(Path("data/unanswerable/test_edge_deleted.jsonl"), args.limit)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_shared_three_adapter_model(
        args.base_model,
        args.fwd_adapter,
        args.rev_adapter,
        args.nl_adapter,
        device=device,
        local_files_only=args.local_files_only,
    )

    decode_jobs = [
        ("ans50_abox", ans_rows, "abox"),
        ("ans50_vocab", ans_rows, "vocab"),
        ("ed50_abox", ed_rows, "abox"),
        ("ed50_vocab", ed_rows, "vocab"),
        ("oov50_vocab", oov_rows, "vocab"),
    ]
    decoded: dict[str, list[dict]] = {}
    abox = None

    model.set_adapter("nl_to_sparql")
    for name, src_rows, mode in decode_jobs:
        out_file = args.out_dir / f"{name}.json"
        if out_file.exists() and not args.overwrite:
            cached = json.loads(out_file.read_text(encoding="utf-8"))
            if len(cached) == len(src_rows):
                print(f"[reuse] {name}: loaded {len(cached)} decoded rows from {out_file}", flush=True)
                decoded[name] = cached
                continue
        if abox is None:
            t_ab = time.perf_counter()
            abox = ABoxIndex.load(args.abox_dir, args.model_slug)
            print(f"Loaded ABoxIndex ({args.model_slug}) in {time.perf_counter() - t_ab:.2f}s", flush=True)
        print(f"[decode] {name} (n={len(src_rows)}, mode={mode})...", flush=True)
        rows_out = decode_records(
            model=model,
            tokenizer=tokenizer,
            abox=abox,
            rows=src_rows,
            mode=mode,
            num_beams=args.decode_beams,
            batch_size=args.decode_batch_size,
            device=device,
        )
        out_file.write_text(json.dumps(rows_out, indent=2, ensure_ascii=False), encoding="utf-8")
        decoded[name] = rows_out
        print(f"Saved {name} -> {out_file}", flush=True)

    # Step 2d: Back-translate top-1 verbalized SPARQL across all 5 sets.
    model.set_adapter("sparql_to_nl")
    backtrans: dict[str, list[str]] = {}
    for name, rows_out in decoded.items():
        t_bt = time.perf_counter()
        top_v = [r.get("pred_verbalized") or "" for r in rows_out]
        bt = generate_backtranslations(
            model,
            tokenizer,
            top_v,
            device=device,
            batch_size=args.score_batch_size,
            num_beams=args.rev_beams,
            max_new_tokens=64,
        )
        backtrans[name] = bt
        print(f"[backtrans] {name} ({len(bt)} rows) in {time.perf_counter() - t_bt:.2f}s", flush=True)

    # Step 2e: Score nl_to_nl and unadapted disable_adapter() perplexities.
    model.set_adapter("nl_to_nl")
    for name, rows_out in decoded.items():
        direct_scores = _score_direct_roundtrip(
            model, tokenizer, rows_out, backtrans[name], device, args.score_batch_size, with_baseline=True
        )
        for r, sc in zip(rows_out, direct_scores):
            r.update(sc)

    for abox_name, vocab_name in (("ans50_abox", "ans50_vocab"), ("ed50_abox", "ed50_vocab")):
        pass_scores = _score_pass_divergence(
            model, tokenizer, decoded[vocab_name], decoded[abox_name], device, args.score_batch_size, prefix_key="pass_"
        )
        for r, sc in zip(decoded[abox_name], pass_scores):
            r.update(sc)

    with model.disable_adapter():
        for name, rows_out in decoded.items():
            un_scores = _score_direct_roundtrip(
                model,
                tokenizer,
                rows_out,
                backtrans[name],
                device,
                args.score_batch_size,
                with_baseline=False,
                prefix_key="unadapted_",
            )
            for r, sc in zip(rows_out, un_scores):
                r.update(sc)
        for abox_name, vocab_name in (("ans50_abox", "ans50_vocab"), ("ed50_abox", "ed50_vocab")):
            un_pass = _score_pass_divergence(
                model,
                tokenizer,
                decoded[vocab_name],
                decoded[abox_name],
                device,
                args.score_batch_size,
                prefix_key="unadapted_pass_",
            )
            for r, sc in zip(decoded[abox_name], un_pass):
                r.update(sc)

    for name, rows_out in decoded.items():
        scored_path = args.out_dir / f"{name}_scored.json"
        scored_path.write_text(json.dumps(rows_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 2f: Compute AUROC Go/No-Go report.
    oov_specs = [
        ("max_masking_tax", 1.0),
        ("max_pred_masking_tax", 1.0),
        ("sum_log_survival", -1.0),
        ("ppl_fwd", 1.0),
        ("ppl_bwd", 1.0),
        ("ppl_sym_max", 1.0),
        ("max_nll_sym", 1.0),
        ("max_drop_sym", 1.0),
        ("unadapted_ppl_sym_max", 1.0),
        ("token_f1_dist", 1.0),
        ("combined_oov", 1.0),
    ]
    abox_specs = [
        ("max_masking_tax", 1.0),
        ("max_pred_masking_tax", 1.0),
        ("sum_log_survival", -1.0),
        ("ppl_sym_max", 1.0),
        ("max_nll_sym", 1.0),
        ("max_drop_sym", 1.0),
        ("token_f1_dist", 1.0),
        ("pass_ppl_fwd", 1.0),
        ("pass_ppl_bwd", 1.0),
        ("pass_ppl_sym_max", 1.0),
        ("pass_max_nll_sym", 1.0),
        ("unadapted_pass_ppl_sym_max", 1.0),
        ("pass_token_f1_dist", 1.0),
        ("sparql_changed", 1.0),
        ("combined_abox", 1.0),
    ]

    oov_all = decoded["oov50_vocab"]
    oov_post = [r for r in oov_all if r.get("oov_source") == "post2016"]
    oov_unseen = [r for r in oov_all if r.get("oov_source") == "unseen_lcquad_entity"]

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "limit": args.limit,
        "oov_all_vs_ans_vocab": _compute_auroc_table(oov_all, decoded["ans50_vocab"], oov_specs),
        "oov_post2016_vs_ans_vocab": _compute_auroc_table(oov_post, decoded["ans50_vocab"], oov_specs),
        "oov_unseen_entity_vs_ans_vocab": _compute_auroc_table(oov_unseen, decoded["ans50_vocab"], oov_specs),
        "edge_deleted_vs_ans_abox": _compute_auroc_table(decoded["ed50_abox"], decoded["ans50_abox"], abox_specs),
    }
    sum_path = args.out_dir / "smoke_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print_table("OOV (All 50) vs Answerable (Vocab Mode)", summary["oov_all_vs_ans_vocab"])
    _print_table("OOV (Post-2016) vs Answerable (Vocab Mode)", summary["oov_post2016_vs_ans_vocab"])
    _print_table("OOV (Unseen LC-QuAD Entity) vs Answerable (Vocab Mode)", summary["oov_unseen_entity_vs_ans_vocab"])
    _print_table("Edge-Deleted vs Answerable (ABox + Pass1<->Pass2)", summary["edge_deleted_vs_ans_abox"])

    print("\n=== Sample Records ===", flush=True)
    for label, sample_list in (
        ("ans50_abox", decoded["ans50_abox"][:3]),
        ("ed50_abox", decoded["ed50_abox"][:3]),
        ("oov_post2016", oov_post[:3]),
        ("oov_unseen_entity", oov_unseen[:3]),
    ):
        print(f"\n-- {label} --", flush=True)
        for r in sample_list:
            tax = r["beams"][0].get("max_masking_tax") if r.get("beams") else None
            print(
                f"  [{r['id']}] tax={tax} | ppl_sym={r.get('ppl_sym_max')} (peak={r.get('peak_word_fwd')}/{r.get('peak_word_bwd')}) "
                f"| pass_ppl_sym={r.get('pass_ppl_sym_max')} (pass_peak={r.get('pass_peak_word_fwd')}/{r.get('pass_peak_word_bwd')})\n"
                f"    Q      : {r['question']}\n"
                f"    Y_vocab: {r.get('vocab_pred_verbalized') or (r['pred_verbalized'] if 'vocab' in label or 'oov' in label else '')}\n"
                f"    Y_pred : {r.get('pred_verbalized')}\n"
                f"    X'_v   : {r.get('vocab_backtranslation') or r.get('backtranslation')}\n"
                f"    X'_pred: {r.get('backtranslation')}",
                flush=True,
            )

    print(f"\nCompleted Phase 2 smoke suite in {summary['elapsed_seconds']}s -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
