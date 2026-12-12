"""Zero-shot cross-dataset evaluation on QALD-9 (Intact, Missing-Edge, Mixed + OOV).

Evaluates our LC-QuAD-trained shared `google/flan-t5-large` + 3 switchable LoRA
adapters directly on official QALD-9 (`n=150` test + `n=60` edge-deleted + cached
`n=216` Mintaka Post-2016 OOV) with zero QALD-9 retraining and frozen LC-QuAD dev cutoffs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import urllib.parse

import numpy as np
import torch

from src.abox_index import ABoxIndex
from src.analyze_pareto import _eval_2d_cell, _fit_zscore_oov
from src.constrained_decode import _atomic_write_json, decode_records
from src.eval_fuseki import execute_sparql, is_non_empty, load_twin_locals, neutralize_twins, ping_fuseki, qald_prf, start_fuseki
from src.reverse_surprisal import compute_auroc
from src.roundtrip_perplexity import generate_backtranslations
from src.run_phase2_smoke import _score_direct_roundtrip, _score_pass_divergence, load_shared_three_adapter_model
from src.sparql_format import canonicalize_sparql, query_kind


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _matching_prefix(existing: list[dict], src_rows: list[dict], req_beams: int) -> list[dict]:
    out: list[dict] = []
    for rec, src in zip(existing, src_rows):
        if str(rec.get("id", "")) != str(src.get("id", "")) or rec.get("question") != src.get("question"):
            break
        if len(rec.get("beams", [])) != req_beams:
            break
        out.append(rec)
    return out


def _eval_pred_vs_qald_gold(pred_sparql: str | None, pred_cache: dict[str, tuple[str, object]], gold_ans: object, gold_kind: str) -> tuple[float, bool]:
    if not pred_sparql:
        return 0.0, False
    st, ans = pred_cache.get(pred_sparql, ("error", ""))
    if st != "ok":
        return 0.0, False
    p_kind = query_kind(pred_sparql)
    if gold_kind == "ASK":
        if p_kind != "ASK":
            return 0.0, False
        ok = bool(ans) == bool(gold_ans)
        return (1.0 if ok else 0.0), ok
    if gold_kind == "COUNT":
        if p_kind == "COUNT":
            ok = ans == gold_ans
            return (1.0 if ok else 0.0), ok
        # Handle single numeric SELECT answer matching COUNT gold answer if applicable.
        if p_kind == "SELECT" and isinstance(ans, list) and len(ans) == 1:
            try:
                ok = int(float(ans[0])) == int(gold_ans)
                return (1.0 if ok else 0.0), ok
            except ValueError:
                return 0.0, False
        return 0.0, False
    if p_kind != "SELECT":
        return 0.0, False
    _, _, f1 = qald_prf(ans, gold_ans, "SELECT")
    em = isinstance(ans, list) and isinstance(gold_ans, list) and set(ans) == set(gold_ans)
    return float(f1), bool(em)


def _score_mode_on_fuseki(
    src_rows: list[dict],
    dec_rows: list[dict],
    pred_cache: dict[str, tuple[str, object]],
    first_non_empty: bool = False,
) -> list[dict]:
    out: list[dict] = []
    for src, dec in zip(src_rows, dec_rows):
        top1_q = dec.get("pred_sparql")
        chosen_q = top1_q
        if first_non_empty:
            for b in dec.get("beams", []):
                cand = b.get("sparql")
                if not cand:
                    continue
                st, ans = pred_cache.get(cand, ("error", ""))
                if st == "ok" and is_non_empty(ans, query_kind(cand)):
                    chosen_q = cand
                    break

        err = 1 if (not chosen_q or pred_cache.get(chosen_q, ("error", ""))[0] != "ok") else 0
        f1, em = _eval_pred_vs_qald_gold(chosen_q, pred_cache, src["gold_answers"], src["kind"])
        out.append({"sparql": chosen_q, "f1": round(f1, 4), "em": bool(em), "exec_err": err})
    return out


def _aggregate_subset(indices: list[int], scores: list[dict]) -> dict[str, float]:
    n = max(len(indices), 1)
    return {
        "n": len(indices),
        "qald_macro_f1": round(sum(scores[i]["f1"] for i in indices) / n, 4),
        "exact_answer_match": round(sum(1 for i in indices if scores[i]["em"]) / n, 4),
        "exec_or_parse_error_rate": round(sum(scores[i]["exec_err"] for i in indices) / n, 4),
    }


def _decode_or_resume(
    name: str,
    model,
    tokenizer,
    abox: ABoxIndex | None,
    src_rows: list[dict],
    mode: str,
    num_beams: int,
    out_file: Path,
    batch_size: int,
    device: torch.device,
    resume: bool,
    checkpoint_every: int,
) -> list[dict]:
    existing: list[dict] = []
    if resume and out_file.exists():
        raw = json.loads(out_file.read_text(encoding="utf-8"))
        existing = _matching_prefix(raw, src_rows, num_beams)
    if len(existing) >= len(src_rows):
        print(f"  [resume skip] {name} ({len(src_rows)}/{len(src_rows)})", flush=True)
        return existing[: len(src_rows)]
    print(f"  [decode] {name} ({len(existing)}/{len(src_rows)} done, beams={num_beams})...", flush=True)
    res = decode_records(
        model=model,
        tokenizer=tokenizer,
        abox=abox if mode in ("abox", "vocab") else None,
        rows=src_rows,
        mode=mode,
        num_beams=num_beams,
        batch_size=batch_size,
        device=device,
        existing_results=existing,
        checkpoint_path=out_file,
        checkpoint_every=checkpoint_every,
    )
    _atomic_write_json(out_file, res)
    return res


def _merge_roundtrip_records(
    src_rows: list[dict],
    gold_status: str,
    vocab_dec: list[dict],
    abox_dec: list[dict],
    bt_vocab: list[str],
    bt_abox: list[str],
    rt_v: list[dict],
    rt_a: list[dict],
    rt_v_unad: list[dict],
    pd_ad: list[dict],
    pd_unad: list[dict],
    twin_locals: set[str],
) -> list[dict]:
    out: list[dict] = []
    for i, src in enumerate(src_rows):
        vd, ad = vocab_dec[i], abox_dec[i]
        vb0 = (vd.get("beams") or [{}])[0]
        ab0 = (ad.get("beams") or [{}])[0]
        gold_sp = src.get("sparql") or src.get("gold_sparql") or ""
        v_sp = vd.get("pred_sparql") or ""
        a_sp = ad.get("pred_sparql") or ""
        can_gold = canonicalize_sparql(gold_sp) if gold_sp else ""
        can_v = canonicalize_sparql(v_sp) if v_sp else ""
        can_a = canonicalize_sparql(a_sp) if a_sp else ""

        v_ren = float(vb0.get("renorm_score", -10.0))
        a_ren = float(ab0.get("renorm_score", -10.0))
        v_raw = float(vb0.get("raw_logprob", -50.0))
        a_raw = float(ab0.get("raw_logprob", -50.0))

        item = {
            "id": str(src["id"]),
            "source_id": str(src.get("source_id", src["id"])),
            "gold_status": gold_status,
            "kind": src["kind"],
            "is_simple_triple": bool(src.get("is_simple_triple", True)),
            "is_abox_reachable": bool(src.get("is_abox_reachable", True)),
            "question": src["question"],
            "gold_sparql": gold_sp,
            "sparql_vocab": v_sp,
            "sparql_abox": a_sp,
            "backtranslation_vocab": bt_vocab[i],
            "backtranslation_abox": bt_abox[i],
            "vocab_exact_qm": bool(can_gold and can_v == can_gold),
            "abox_exact_qm": bool(can_gold and can_a == can_gold),
            "vocab_mod_twins_qm": bool(can_gold and can_v and neutralize_twins(can_v, twin_locals) == neutralize_twins(can_gold, twin_locals)),
            "abox_mod_twins_qm": bool(can_gold and can_a and neutralize_twins(can_a, twin_locals) == neutralize_twins(can_gold, twin_locals)),
            "vocab_max_masking_tax": float(vb0.get("max_masking_tax", 0.0)),
            "vocab_sum_log_survival": float(vb0.get("sum_log_survival", 0.0)),
            "abox_max_masking_tax": float(ab0.get("max_masking_tax", 0.0)),
            "abox_sum_log_survival": float(ab0.get("sum_log_survival", 0.0)),
            "neg_abox_renorm": round(-a_ren, 6),
            "neg_abox_raw_lp": round(-a_raw, 6),
            "neg_vocab_raw_lp": round(-v_raw, 6),
            "pass_raw_lp_diff": round((-a_raw) - (-v_raw), 6),
            **rt_v[i],
            **rt_a[i],
            **rt_v_unad[i],
            **pd_ad[i],
            **pd_unad[i],
        }
        item["pass_ppl_directional"] = round(
            float(item["pass_ppl_sym_max"]) + max(0.0, float(item["abox_ppl_fwd"]) - float(item["ppl_fwd"])),
            6,
        )
        out.append(item)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qald-test", type=Path, default=Path("data/qald9/qald9_test.jsonl"))
    ap.add_argument("--qald-ed", type=Path, default=Path("data/qald9/qald9_test_edge_deleted.jsonl"))
    ap.add_argument("--lcquad-test-feats", type=Path, default=Path("results/phase3_full/test_features.json"))
    ap.add_argument("--lcquad-dev-feats", type=Path, default=Path("results/phase3_full/dev_features.json"))
    ap.add_argument("--lcquad-dir", type=Path, default=Path("lcquad_data"))
    ap.add_argument("--abox-dir", type=Path, default=Path("abox_index"))
    ap.add_argument("--model-slug", type=str, default="t5-small")
    ap.add_argument("--base-model", type=str, default="google/flan-t5-large")
    ap.add_argument("--fwd-adapter", type=Path, default=Path("checkpoints/fwd_best_model"))
    ap.add_argument("--rev-adapter", type=Path, default=Path("checkpoints/rev_best_model"))
    ap.add_argument("--nl-adapter", type=Path, default=Path("checkpoints/nl_best_model"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/qald9"))
    ap.add_argument("--endpoint", type=str, default="http://localhost:3030/dbpedia/sparql")
    ap.add_argument("--dbpedia-dir", type=Path, default=Path("dbpedia_endpoint"))
    ap.add_argument("--start-fuseki", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    resume = not args.no_resume
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dec_dir = args.out_dir / "decoded"
    dec_dir.mkdir(parents=True, exist_ok=True)

    intact_src = _load_jsonl(args.qald_test)
    ed_src = _load_jsonl(args.qald_ed)
    twin_locals = load_twin_locals(args.lcquad_dir)

    feats_path = args.out_dir / "qald9_features.json"
    if feats_path.exists() and resume:
        all_qald_feats = json.loads(feats_path.read_text(encoding="utf-8"))
        intact_feats = [r for r in all_qald_feats if r["gold_status"] == "ANSWERABLE"]
        ed_feats = [r for r in all_qald_feats if r["gold_status"] == "KG_INCOMPLETE"]
        print(f"[resume skip] Loaded cached {len(all_qald_feats)} QALD-9 features from {feats_path}", flush=True)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer = load_shared_three_adapter_model(
            args.base_model,
            args.fwd_adapter,
            args.rev_adapter,
            args.nl_adapter,
            device=device,
            local_files_only=args.local_files_only,
        )
        abox = ABoxIndex.load(args.abox_dir, args.model_slug)

        print("=== Stage 1: Decoding QALD-9 Splits (Zero-Shot) ===", flush=True)
        model.set_adapter("nl_to_sparql")
        intact_uncon = _decode_or_resume(
            "qald9_intact/unconstrained", model, tokenizer, None, intact_src, "unconstrained", 4,
            dec_dir / "intact_unconstrained.json", args.batch_size, device, resume, args.checkpoint_every
        )
        intact_vocab = _decode_or_resume(
            "qald9_intact/vocab", model, tokenizer, abox, intact_src, "vocab", 4,
            dec_dir / "intact_vocab.json", args.batch_size, device, resume, args.checkpoint_every
        )
        intact_abox = _decode_or_resume(
            "qald9_intact/abox", model, tokenizer, abox, intact_src, "abox", 10,
            dec_dir / "intact_abox.json", args.batch_size, device, resume, args.checkpoint_every
        )
        ed_vocab = _decode_or_resume(
            "qald9_ed/vocab", model, tokenizer, abox, ed_src, "vocab", 4,
            dec_dir / "ed_vocab.json", args.batch_size, device, resume, args.checkpoint_every
        )
        ed_abox = _decode_or_resume(
            "qald9_ed/abox", model, tokenizer, abox, ed_src, "abox", 10,
            dec_dir / "ed_abox.json", args.batch_size, device, resume, args.checkpoint_every
        )

        print("=== Stage 2: Back-Translation & Conditional Perplexity ===", flush=True)
        bt_path = dec_dir / "qald9_backtrans.json"
        bt_cache = json.loads(bt_path.read_text(encoding="utf-8")) if (bt_path.exists() and resume) else {}
        model.set_adapter("sparql_to_nl")
        for key, dec_rows in (
            ("intact_vocab", intact_vocab),
            ("intact_abox", intact_abox),
            ("ed_vocab", ed_vocab),
            ("ed_abox", ed_abox),
        ):
            if key not in bt_cache or len(bt_cache[key]) != len(dec_rows):
                print(f"  [backtrans] {key} ({len(dec_rows)})...", flush=True)
                bt_cache[key] = generate_backtranslations(
                    model, tokenizer, [r.get("pred_verbalized") or "" for r in dec_rows], device=device, batch_size=16
                )
                _atomic_write_json(bt_path, bt_cache)

        print("=== Stage 3: Bidirectional Perplexity Scoring ===", flush=True)
        ppl_cache_path = dec_dir / "qald9_ppl_cache.json"
        if ppl_cache_path.exists() and resume:
            pc = json.loads(ppl_cache_path.read_text(encoding="utf-8"))
            rt_int_v = pc["rt_int_v"]
            rt_int_a = pc["rt_int_a"]
            pd_int = pc["pd_int"]
            rt_ed_v = pc["rt_ed_v"]
            rt_ed_a = pc["rt_ed_a"]
            pd_ed = pc["pd_ed"]
            rt_int_v_unad = pc["rt_int_v_unad"]
            pd_int_unad = pc["pd_int_unad"]
            rt_ed_v_unad = pc["rt_ed_v_unad"]
            pd_ed_unad = pc["pd_ed_unad"]
            print("  [resume skip] Loaded cached Stage 3 PPL scores.", flush=True)
        else:
            model.set_adapter("nl_to_nl")
            rt_int_v = _score_direct_roundtrip(
                model, tokenizer, intact_src, bt_cache["intact_vocab"], device, 16,
                with_baseline=False, prefix_key="",
            )
            rt_int_a = _score_direct_roundtrip(
                model, tokenizer, intact_src, bt_cache["intact_abox"], device, 16,
                with_baseline=False, prefix_key="abox_",
            )
            pd_int = _score_pass_divergence(
                model,
                tokenizer,
                [{"backtranslation": bt, **d} for bt, d in zip(bt_cache["intact_vocab"], intact_vocab)],
                [{"backtranslation": bt, **d} for bt, d in zip(bt_cache["intact_abox"], intact_abox)],
                device,
                16,
                prefix_key="pass_",
            )

            rt_ed_v = _score_direct_roundtrip(
                model, tokenizer, ed_src, bt_cache["ed_vocab"], device, 16,
                with_baseline=False, prefix_key="",
            )
            rt_ed_a = _score_direct_roundtrip(
                model, tokenizer, ed_src, bt_cache["ed_abox"], device, 16,
                with_baseline=False, prefix_key="abox_",
            )
            pd_ed = _score_pass_divergence(
                model,
                tokenizer,
                [{"backtranslation": bt, **d} for bt, d in zip(bt_cache["ed_vocab"], ed_vocab)],
                [{"backtranslation": bt, **d} for bt, d in zip(bt_cache["ed_abox"], ed_abox)],
                device,
                16,
                prefix_key="pass_",
            )

            with model.disable_adapter():
                rt_int_v_unad = _score_direct_roundtrip(
                    model, tokenizer, intact_src, bt_cache["intact_vocab"], device, 16,
                    with_baseline=False, prefix_key="unadapted_",
                )
                pd_int_unad = _score_pass_divergence(
                    model,
                    tokenizer,
                    [{"backtranslation": bt} for bt in bt_cache["intact_vocab"]],
                    [{"backtranslation": bt} for bt in bt_cache["intact_abox"]],
                    device,
                    16,
                    prefix_key="unadapted_pass_",
                )
                rt_ed_v_unad = _score_direct_roundtrip(
                    model, tokenizer, ed_src, bt_cache["ed_vocab"], device, 16,
                    with_baseline=False, prefix_key="unadapted_",
                )
                pd_ed_unad = _score_pass_divergence(
                    model,
                    tokenizer,
                    [{"backtranslation": bt} for bt in bt_cache["ed_vocab"]],
                    [{"backtranslation": bt} for bt in bt_cache["ed_abox"]],
                    device,
                    16,
                    prefix_key="unadapted_pass_",
                )

            _atomic_write_json(
                ppl_cache_path,
                {
                    "rt_int_v": rt_int_v,
                    "rt_int_a": rt_int_a,
                    "pd_int": pd_int,
                    "rt_ed_v": rt_ed_v,
                    "rt_ed_a": rt_ed_a,
                    "pd_ed": pd_ed,
                    "rt_int_v_unad": rt_int_v_unad,
                    "pd_int_unad": pd_int_unad,
                    "rt_ed_v_unad": rt_ed_v_unad,
                    "pd_ed_unad": pd_ed_unad,
                },
            )

        print("=== Stage 4: Local Fuseki Execution (Official QALD-9 Answers) ===", flush=True)
        proc = None
        if not ping_fuseki(args.endpoint):
            if not args.start_fuseki:
                raise SystemExit(f"Fuseki unreachable at {args.endpoint} (pass --start-fuseki).")
            port = int(urllib.parse.urlparse(args.endpoint).port or 3030)
            proc = start_fuseki(args.dbpedia_dir, port=port)
            print("Fuseki ready.", flush=True)

        try:
            to_exec: list[str] = []
            for rows in (intact_uncon, intact_vocab, intact_abox):
                for rec in rows:
                    if rec.get("pred_sparql"):
                        to_exec.append(rec["pred_sparql"])
                    for b in rec.get("beams", []):
                        if b.get("sparql"):
                            to_exec.append(b["sparql"])
            uniq_queries = list(dict.fromkeys(to_exec))
            with ThreadPoolExecutor(max_workers=4) as pool:
                res_list = list(pool.map(lambda q: execute_sparql(q, args.endpoint, 30.0), uniq_queries))
            pred_cache = dict(zip(uniq_queries, res_list))
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait(timeout=10)

        sc_uncon = _score_mode_on_fuseki(intact_src, intact_uncon, pred_cache, first_non_empty=False)
        sc_vocab = _score_mode_on_fuseki(intact_src, intact_vocab, pred_cache, first_non_empty=False)
        sc_abox_top1 = _score_mode_on_fuseki(intact_src, intact_abox, pred_cache, first_non_empty=False)
        sc_abox_fne = _score_mode_on_fuseki(intact_src, intact_abox, pred_cache, first_non_empty=True)

        intact_feats = _merge_roundtrip_records(
            intact_src, "ANSWERABLE", intact_vocab, intact_abox,
            bt_cache["intact_vocab"], bt_cache["intact_abox"],
            rt_int_v, rt_int_a, rt_int_v_unad, pd_int, pd_int_unad, twin_locals
        )
        for i, row in enumerate(intact_feats):
            row["uncon_f1"] = sc_uncon[i]["f1"]
            row["uncon_em"] = sc_uncon[i]["em"]
            row["uncon_err"] = sc_uncon[i]["exec_err"]
            row["vocab_f1"] = sc_vocab[i]["f1"]
            row["vocab_em"] = sc_vocab[i]["em"]
            row["vocab_err"] = sc_vocab[i]["exec_err"]
            row["fuseki_top1_f1"] = sc_abox_top1[i]["f1"]
            row["fuseki_top1_em"] = sc_abox_top1[i]["em"]
            row["fuseki_top1_err"] = sc_abox_top1[i]["exec_err"]
            row["fuseki_fne_f1"] = sc_abox_fne[i]["f1"]
            row["fuseki_fne_em"] = sc_abox_fne[i]["em"]
            row["fuseki_fne_err"] = sc_abox_fne[i]["exec_err"]
            row["fuseki_fne_sparql"] = sc_abox_fne[i]["sparql"]

        ed_feats = _merge_roundtrip_records(
            ed_src, "KG_INCOMPLETE", ed_vocab, ed_abox,
            bt_cache["ed_vocab"], bt_cache["ed_abox"],
            rt_ed_v, rt_ed_a, rt_ed_v_unad, pd_ed, pd_ed_unad, twin_locals
        )
        all_qald_feats = intact_feats + ed_feats
        _atomic_write_json(feats_path, all_qald_feats)

    # ---- Compute Summary Metrics & Tables ----
    n_int = len(intact_feats)
    idx_all = list(range(n_int))
    idx_simple = [i for i, r in enumerate(intact_feats) if r["is_simple_triple"]]
    idx_complex = [i for i, r in enumerate(intact_feats) if not r["is_simple_triple"]]

    exec_table = {}
    for label, f_k, e_k, err_k in (
        ("unconstrained_beam4", "uncon_f1", "uncon_em", "uncon_err"),
        ("vocab_top1_beam4", "vocab_f1", "vocab_em", "vocab_err"),
        ("abox_top1_beam10", "fuseki_top1_f1", "fuseki_top1_em", "fuseki_top1_err"),
        ("abox_fne_beam10", "fuseki_fne_f1", "fuseki_fne_em", "fuseki_fne_err"),
    ):
        scores_tmp = [{"f1": r[f_k], "em": r[e_k], "exec_err": r[err_k]} for r in intact_feats]
        exec_table[label] = {
            "all_150": _aggregate_subset(idx_all, scores_tmp),
            "simple_63": _aggregate_subset(idx_simple, scores_tmp),
            "complex_87": _aggregate_subset(idx_complex, scores_tmp),
        }

    # Frozen LC-QuAD Directional Drift cutoffs on Intact QALD-9 selective abstention (n=150).
    selective_intact = []
    for tag, t1, t2 in (("Low FP (P1=30, P2=8)", 30.0, 8.0), ("Balanced (P1=20, P2=3)", 20.0, 3.0)):
        kept = [r for r in intact_feats if float(r["ppl_fwd"]) <= t1 and float(r["pass_ppl_directional"]) <= t2]
        simp_abst = sum(1 for r in intact_feats if r["is_simple_triple"] and (float(r["ppl_fwd"]) > t1 or float(r["pass_ppl_directional"]) > t2))
        comp_abst = sum(1 for r in intact_feats if not r["is_simple_triple"] and (float(r["ppl_fwd"]) > t1 or float(r["pass_ppl_directional"]) > t2))
        selective_intact.append(
            {
                "setting": tag,
                "kept_n": len(kept),
                "coverage": round(len(kept) / n_int, 4),
                "simple_abstained": f"{simp_abst}/{len(idx_simple)}",
                "complex_abstained": f"{comp_abst}/{len(idx_complex)}",
                "f1_on_kept": round(sum(float(r["fuseki_fne_f1"]) for r in kept) / max(len(kept), 1), 4),
                "f1_overall_zero_on_abstain": round(sum(float(r["fuseki_fne_f1"]) for r in kept) / n_int, 4),
            }
        )

    # Zero-shot Missing-Edge AUROC on QALD-9 Edge-Deleted (n=60) vs Intact Simple (n=63) and Intact All (n=150).
    dev_all_lc = json.loads(args.lcquad_dev_feats.read_text(encoding="utf-8"))
    ed_dev_ids = {str(r["id"]).replace("_edge", "") for r in dev_all_lc if r["gold_status"] == "KG_INCOMPLETE"}
    dev_disjoint_lc = [r for r in dev_all_lc if not (r["gold_status"] == "ANSWERABLE" and str(r["id"]) in ed_dev_ids)]

    ed_source_ids = {str(r["source_id"]) for r in ed_feats}
    intact_non_overlap = [r for r in intact_feats if str(r["id"]) not in ed_source_ids]

    test_all_lc = json.loads(args.lcquad_test_feats.read_text(encoding="utf-8"))
    oov_post2016 = [r for r in test_all_lc if r["gold_status"] == "OOV_VOCAB"]
    for r in oov_post2016:
        r["pass_ppl_directional"] = round(
            float(r["pass_ppl_sym_max"]) + max(0.0, float(r["abox_ppl_fwd"]) - float(r["ppl_fwd"])),
            6,
        )

    qald_mixed = intact_non_overlap + ed_feats + oov_post2016

    # Fit LC-QuAD zscore parameters once on LC-QuAD dev disjoint (zero leakage).
    dev_z, qald_z = _fit_zscore_oov(dev_disjoint_lc, qald_mixed)

    def _auroc_ed(neg_rows: list[dict], score_fn) -> float:
        lbls = [0] * len(neg_rows) + [1] * len(ed_feats)
        scs = [score_fn(r) for r in neg_rows] + [score_fn(r) for r in ed_feats]
        return round(float(compute_auroc(lbls, scs)), 4)

    intact_simple_rows = [r for r in intact_feats if r["is_simple_triple"]]
    ed_auroc_table = []
    for name, fn in (
        ("Directional Drift PPL (Pass 2)", lambda r: float(r["pass_ppl_directional"])),
        ("Symmetric PPL (Pass 2)", lambda r: float(r["pass_ppl_sym_max"])),
        ("Vocab Constraint Penalty (Pass 1)", lambda r: float(r["vocab_max_masking_tax"])),
        ("ABox Constraint Penalty (Pass 2)", lambda r: float(r["abox_max_masking_tax"])),
        ("Neg ABox Renorm Score (EHRSQL)", lambda r: float(r["neg_abox_renorm"])),
        ("Two-Pass Forward Raw Log-Prob Diff", lambda r: float(r["pass_raw_lp_diff"])),
    ):
        ed_auroc_table.append(
            {
                "signal": name,
                "ed_vs_intact_simple_auroc": _auroc_ed(intact_simple_rows, fn),
                "ed_vs_intact_all_auroc": _auroc_ed(intact_feats, fn),
            }
        )

    # Evaluate frozen LC-QuAD cutoffs on non-overlapping QALD-9 Mixed (90 Intact + 60 ED + 216 OOV = 366).
    n_m_ans = len(intact_non_overlap)
    n_m_tot = len(qald_mixed)
    nogate_ans = sum(float(r["fuseki_fne_f1"]) for r in intact_non_overlap) / max(n_m_ans, 1)
    nogate_mixed = sum(float(r["fuseki_fne_f1"]) for r in intact_non_overlap) / max(n_m_tot, 1)

    qald_dir_s1 = [float(r["ppl_fwd"]) for r in qald_mixed]
    qald_dir_s2 = [float(r["pass_ppl_directional"]) for r in qald_mixed]

    mixed_ops = [
        {
            "label": "No-Gate Hard ABox",
            "tau1": "Off",
            "tau2": "Off",
            **_eval_2d_cell(qald_mixed, qald_dir_s1, qald_dir_s2, 1e12, 1e12),
        },
        {
            "label": "Frozen LC-QuAD Low FP (Dir. PPL: P1=30, P2=8)",
            "tau1": 30.0,
            "tau2": 8.0,
            **_eval_2d_cell(qald_mixed, qald_dir_s1, qald_dir_s2, 30.0, 8.0),
        },
        {
            "label": "Frozen LC-QuAD Balanced (Dir. PPL: P1=20, P2=3)",
            "tau1": 20.0,
            "tau2": 3.0,
            **_eval_2d_cell(qald_mixed, qald_dir_s1, qald_dir_s2, 20.0, 3.0),
        },
        {
            "label": "Frozen LC-QuAD Balanced (Penalty+PPL: Pen=3.5, P2=3)",
            "tau1": 3.5,
            "tau2": 3.0,
            **_eval_2d_cell(qald_mixed, qald_z, qald_dir_s2, 3.5, 3.0),
        },
    ]

    intent_pres = {
        "n_ed": len(ed_feats),
        "vocab_exact_qm": round(sum(1 for r in ed_feats if r["vocab_exact_qm"]) / max(len(ed_feats), 1), 4),
        "vocab_mod_twins_qm": round(sum(1 for r in ed_feats if r["vocab_mod_twins_qm"]) / max(len(ed_feats), 1), 4),
        "abox_exact_qm": round(sum(1 for r in ed_feats if r["abox_exact_qm"]) / max(len(ed_feats), 1), 4),
        "abox_mod_twins_qm": round(sum(1 for r in ed_feats if r["abox_mod_twins_qm"]) / max(len(ed_feats), 1), 4),
    }

    summary = {
        "counts": {
            "qald9_intact": n_int,
            "qald9_simple": len(idx_simple),
            "qald9_complex": len(idx_complex),
            "qald9_ed": len(ed_feats),
            "qald9_mixed_non_overlapping": {
                "total": n_m_tot,
                "intact": n_m_ans,
                "ed": len(ed_feats),
                "oov_post2016": len(oov_post2016),
            },
        },
        "answerable_execution": exec_table,
        "selective_abstention_intact": selective_intact,
        "missing_edge_auroc": ed_auroc_table,
        "mixed_non_overlapping_frozen_cutoffs": mixed_ops,
        "intent_preservation_qald9_ed": intent_pres,
    }
    _atomic_write_json(args.out_dir / "qald9_summary.json", summary)

    md_lines = [
        "# Zero-Shot QALD-9 Evaluation Report",
        "",
        "## 1. Zero-Shot Execution Accuracy on Official QALD-9 (`n = 150`)",
        "",
        "| Mode | All `150` F1 | Simple `63` F1 | Complex `87` F1 | All Exact Match | Error Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode_lbl, d in exec_table.items():
        md_lines.append(
            f"| `{mode_lbl}` | {d['all_150']['qald_macro_f1']:.4f} | {d['simple_63']['qald_macro_f1']:.4f} | "
            f"{d['complex_87']['qald_macro_f1']:.4f} | {d['all_150']['exact_answer_match']:.4f} | "
            f"{d['all_150']['exec_or_parse_error_rate']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Zero-Shot Selective Abstention on Intact QALD-9 (`n = 150`)",
            "",
            "| Frozen LC-QuAD Setting | Kept / 150 | Coverage | Simple Abstained (`63`) | Complex Abstained (`87`) | F1 on Kept |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in selective_intact:
        md_lines.append(
            f"| {row['setting']} | {row['kept_n']} | {row['coverage']:.4f} | "
            f"{row['simple_abstained']} | {row['complex_abstained']} | {row['f1_on_kept']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Zero-Shot Missing-Edge Separation (`n = 60` QALD-9 Edge-Deleted)",
            "",
            "| Signal | ED vs Intact Simple (`63`) AUROC | ED vs Intact All (`150`) AUROC |",
            "|---|---:|---:|",
        ]
    )
    for row in ed_auroc_table:
        md_lines.append(
            f"| {row['signal']} | {row['ed_vs_intact_simple_auroc']:.4f} | {row['ed_vs_intact_all_auroc']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            f"## 4. Non-Overlapping QALD-9 Mixed (`n = {n_m_tot}`: {n_m_ans} Intact + {len(ed_feats)} ED + {len(oov_post2016)} OOV)",
            "",
            "| Frozen LC-QuAD Cutoff | FP (`of 90`) | FN (`of 276`) | Ans QALD F1 | Mixed F1 | Unans F1 | 3-Way Macro F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in mixed_ops:
        md_lines.append(
            f"| {row['label']} | {row['fp']} | {row['fn']} | {row['ans_qald_f1_fne']:.4f} | "
            f"{row['full_test_f1']:.4f} | {row['unans_f1']:.4f} | {row['three_way_macro_f1']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 5. Missing-Edge Intent Preservation (`QALD-9 Edge-Deleted, n = 60`)",
            "",
            f"- **`y_vocab` (Pass 1 Returned):** Exact QM = `{intent_pres['vocab_exact_qm']:.4f}`, Mod-Twins QM = **`{intent_pres['vocab_mod_twins_qm']:.4f}`**",
            f"- **`y_abox` (Drifted Pass 2):** Exact QM = `{intent_pres['abox_exact_qm']:.4f}`, Mod-Twins QM = **`{intent_pres['abox_mod_twins_qm']:.4f}`**",
        ]
    )
    (args.out_dir / "qald9_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
