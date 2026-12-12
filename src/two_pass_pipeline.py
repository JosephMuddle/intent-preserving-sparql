"""Phase 3 Two-Pass Switchable-LoRA Pipeline & OOV Gate Sweep.

Architecture (one shared `google/flan-t5-large` model, 3 switchable LoRA adapters):
  - Pass 1 (OOV Check): `nl_to_sparql` with `--mode vocab` (vs `--mode unconstrained` ablation)
    -> `sparql_to_nl` back-translation x'_vocab -> `nl_to_nl` conditional perplexity vs x
    (+ `M_t^vocab`). Above tau_oov => abstain `OOV_VOCAB` (`NK`) + drifted span.
  - Pass 2 (ABox Check): `nl_to_sparql` with `--mode abox` -> `sparql_to_nl` back-translation
    x'_abox -> `nl_to_nl` Pass 1 <-> Pass 2 divergence (+ `M_t^abox`).
    Above tau_abox => `KG_INCOMPLETE` (`NA`), returning faithful intended `y_vocab`.
    Below tau_abox => `ANSWERABLE`, executing `y_abox` against local Fuseki.

Stages:
  - extract: Decode (`vocab`, `abox`, `unconstrained`), back-translate, score bidirectional
             perplexities (both `nl_to_nl` ON and `disable_adapter()`), evaluate intent
             preservation & local Fuseki execution, and save `dev_features.json` / `test_features.json`.
  - sweep:   Tune Pass 2 `tau_abox` and all 14 Pass 1 OOV gates strictly on `dev`, evaluate
             frozen thresholds on untouched `test` (binary OOV + 3-way pipeline + risk-coverage),
             and write `oov_gate_sweep.json`, `oov_gate_sweep.md`, and `test_pipeline_predictions.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.abox_index import ABoxIndex
from src.constrained_decode import _atomic_write_json, decode_records
from src.eval_fuseki import (
    execute_sparql,
    is_non_empty,
    load_twin_locals,
    neutralize_twins,
    ping_fuseki,
    qald_prf,
    start_fuseki,
)
from src.reverse_surprisal import compute_auroc
from src.roundtrip_perplexity import generate_backtranslations
from src.run_phase2_smoke import (
    _score_direct_roundtrip,
    _score_pass_divergence,
    load_shared_three_adapter_model,
)
from src.sparql_format import canonicalize_sparql, query_kind

_BRACKET_SPAN_RE = re.compile(r"\[\s*([^:\[\]]+?)\s*:\s*(resource|ontology|property|rdf)\s*\]")


def _load_records(path: Path, limit: int | None = None) -> list[dict]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    return rows[:limit] if limit is not None else rows


def _extract_uncon_vocab_checks(record: dict, abox: ABoxIndex) -> dict[str, float]:
    """Check whether spans emitted in unconstrained verbalized SPARQL exist in ABox vocab."""
    pred_verb = record.get("pred_verbalized") or ""
    masked_ents = set(record.get("masked_entities") or [])
    masked_preds = set(record.get("masked_predicates") or [])
    ent_miss = 0.0
    pred_miss = 0.0
    prev_was_rdf_type = False

    for m in _BRACKET_SPAN_RE.finditer(pred_verb):
        label, ns = m.group(1).strip(), m.group(2)
        span = f"[ {label} : {ns} ]"
        if ns == "resource":
            if span not in abox.entity_to_id or span in masked_ents:
                ent_miss = 1.0
            prev_was_rdf_type = False
        elif ns == "rdf":
            if span not in abox.pred_to_id or span in masked_preds:
                pred_miss = 1.0
            prev_was_rdf_type = label == "type"
        else:
            if prev_was_rdf_type:
                if span not in abox.class_to_id or span in masked_preds:
                    pred_miss = 1.0
            else:
                if span not in abox.pred_to_id or span in masked_preds:
                    pred_miss = 1.0
            prev_was_rdf_type = False

    return {
        "uncon_oov_entity_missing": ent_miss,
        "uncon_oov_pred_missing": pred_miss,
        "uncon_oov_any_missing": max(ent_miss, pred_miss),
        "uncon_parse_error": 1.0 if not record.get("pred_sparql") else 0.0,
    }


def _matching_prefix(existing: list[dict], src_rows: list[dict], req_beams: int | None) -> list[dict]:
    """Return longest leading prefix of `existing` matching `src_rows` (id, question, beams)."""
    matched: list[dict] = []
    for rec, src in zip(existing, src_rows):
        if str(rec.get("id", "")) != str(src.get("id", "")) or rec.get("question") != src.get("question"):
            break
        if req_beams is not None and len(rec.get("beams", [])) != req_beams:
            break
        matched.append(rec)
    return matched


def _load_seed_prefix(
    split_name: str,
    cls_name: str,
    mode: str,
    src_rows: list[dict],
    num_beams: int,
    out_file: Path,
    seed_phase2_dir: Path | None,
    seed_vocab_dir: Path | None,
    reuse_test_uncon: Path | None,
    reuse_test_abox: Path | None,
    resume: bool,
) -> list[dict]:
    """Recover longest valid prefix from partial `out_file`, Phase 2/3 dir, or cached test JSON."""
    req_beams = num_beams if mode in ("vocab", "abox") else None
    candidates: list[list[dict]] = []

    if resume and out_file.exists():
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            candidates.append(_matching_prefix(loaded, src_rows, req_beams))

    if seed_vocab_dir is not None and mode == "vocab":
        sv_path = seed_vocab_dir / f"{split_name}_{cls_name}_vocab.json"
        if sv_path.exists():
            sv = json.loads(sv_path.read_text(encoding="utf-8"))
            if isinstance(sv, list):
                candidates.append(_matching_prefix(sv, src_rows, num_beams))

    if seed_phase2_dir is not None and split_name == "test" and (
        (cls_name == "ans" and mode in ("vocab", "abox")) or (cls_name == "ed" and mode == "abox")
    ):
        p2_path = seed_phase2_dir / f"{cls_name}50_{mode}.json"
        if p2_path.exists():
            p2 = json.loads(p2_path.read_text(encoding="utf-8"))
            if isinstance(p2, list):
                candidates.append(_matching_prefix(p2, src_rows, num_beams))

    if reuse_test_abox is not None and split_name == "test" and cls_name == "ans" and mode == "abox":
        if reuse_test_abox.exists():
            a_raw = json.loads(reuse_test_abox.read_text(encoding="utf-8"))
            by_id = {str(r["id"]): r for r in a_raw}
            adapted_abox: list[dict] = []
            for src in src_rows:
                rec = by_id.get(str(src["id"]))
                if rec is None or rec.get("question") != src.get("question"):
                    break
                if len(rec.get("beams", [])) != num_beams:
                    break
                adapted_abox.append(rec)
            candidates.append(adapted_abox)

    if reuse_test_uncon is not None and split_name == "test" and cls_name == "ans" and mode == "unconstrained":
        if reuse_test_uncon.exists():
            u_raw = json.loads(reuse_test_uncon.read_text(encoding="utf-8"))
            by_id = {str(r["id"]): r for r in u_raw}
            adapted: list[dict] = []
            for src in src_rows:
                rec = by_id.get(str(src["id"]))
                if rec is None or rec.get("question") != src.get("question"):
                    break
                adapted.append(
                    {
                        "id": str(rec["id"]),
                        "kind": rec.get("kind", src.get("kind", "")),
                        "question": rec["question"],
                        "gold_sparql": canonicalize_sparql(rec.get("gold_sparql") or src.get("sparql") or ""),
                        "gold_verbalized": rec.get("gold_verbalized") or src.get("verbalized") or "",
                        "pred_sparql": rec.get("pred_sparql"),
                        "pred_verbalized": rec.get("pred_verbalized") or "",
                        "sparql_match": bool(rec.get("sparql_match", False)),
                        "beams": [
                            {
                                "verbalized": rec.get("pred_verbalized") or "",
                                "sparql": rec.get("pred_sparql"),
                                "renorm_score": 0.0,
                            }
                        ],
                    }
                )
            candidates.append(adapted)

    best: list[dict] = max(candidates, key=len) if candidates else []
    if best and len(best) > 0:
        print(f"  [seed/resume] {out_file.name}: reusing {len(best)}/{len(src_rows)} records", flush=True)
    return best


def _score_fuseki_answers(
    ans_src_rows: list[dict],
    abox_dec_rows: list[dict],
    endpoint: str,
    dbpedia_dir: Path,
    gold_cache_path: Path,
    start_fuseki_flag: bool,
    workers: int = 4,
    timeout: float = 30.0,
) -> list[dict]:
    """Execute top-1 and first-non-empty ABox beams against local Fuseki for answerable splits."""
    proc = None
    if not ping_fuseki(endpoint):
        if not start_fuseki_flag:
            raise SystemExit(f"Fuseki unreachable at {endpoint} (pass --start-fuseki).")
        port = int(urllib.parse.urlparse(endpoint).port or 3030)
        print(f"Starting local Fuseki at {endpoint}...", flush=True)
        proc = start_fuseki(dbpedia_dir, port=port)
        print("Fuseki is ready.", flush=True)

    try:
        gold_cache: dict[str, dict] = (
            json.loads(gold_cache_path.read_text(encoding="utf-8")) if gold_cache_path.exists() else {}
        )
        missing_gold = sorted({canonicalize_sparql(r["sparql"]) for r in ans_src_rows} - set(gold_cache))
        if missing_gold:
            print(f"Executing {len(missing_gold)} gold queries on Fuseki...", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                g_res = list(pool.map(lambda q: execute_sparql(q, endpoint, timeout), missing_gold))
            for q, (st, ans) in zip(missing_gold, g_res):
                if st == "ok":
                    gold_cache[q] = {"status": st, "answer": ans}
            gold_cache_path.parent.mkdir(parents=True, exist_ok=True)
            gold_cache_path.write_text(json.dumps(gold_cache, ensure_ascii=False), encoding="utf-8")

        to_exec: list[str] = []
        for r in abox_dec_rows:
            if r.get("pred_sparql"):
                to_exec.append(r["pred_sparql"])
            for b in r.get("beams", []):
                if b.get("sparql"):
                    to_exec.append(b["sparql"])
        unique_preds = list(dict.fromkeys(to_exec))
        pred_cache: dict[str, tuple[str, object]] = {}
        if unique_preds:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                p_res = list(pool.map(lambda q: execute_sparql(q, endpoint, timeout), unique_preds))
            pred_cache = dict(zip(unique_preds, p_res))

        out_scores: list[dict] = []
        for src, dec in zip(ans_src_rows, abox_dec_rows):
            gold_q = canonicalize_sparql(src["sparql"])
            g_kind = src.get("kind") or query_kind(gold_q)
            g_entry = gold_cache.get(gold_q)
            if not g_entry or g_entry.get("status") != "ok":
                out_scores.append(
                    {
                        "fuseki_gold_ok": False,
                        "fuseki_top1_f1": 0.0,
                        "fuseki_fne_f1": 0.0,
                        "fuseki_top1_em": False,
                        "fuseki_fne_em": False,
                        "fuseki_fne_sparql": dec.get("pred_sparql"),
                    }
                )
                continue
            gold_ans = g_entry["answer"]

            top1_q = dec.get("pred_sparql")
            fne_q = top1_q
            if dec.get("beams"):
                first_valid = None
                chosen_non_empty = None
                for b in dec["beams"]:
                    bq = b.get("sparql")
                    if not bq:
                        continue
                    if first_valid is None:
                        first_valid = bq
                    st, ans = pred_cache.get(bq, ("error", ""))
                    if st == "ok" and is_non_empty(ans, query_kind(bq)):
                        chosen_non_empty = bq
                        break
                fne_q = chosen_non_empty or first_valid

            def _eval_one(q_str: str | None) -> tuple[float, bool]:
                if not q_str:
                    return 0.0, False
                st, pans = pred_cache.get(q_str, ("error", ""))
                if st != "ok":
                    return 0.0, False
                _, _, f1 = qald_prf(pans, gold_ans, g_kind)
                return round(float(f1), 4), bool(pans == gold_ans)

            top1_f1, top1_em = _eval_one(top1_q)
            fne_f1, fne_em = _eval_one(fne_q)
            out_scores.append(
                {
                    "fuseki_gold_ok": True,
                    "fuseki_top1_f1": top1_f1,
                    "fuseki_fne_f1": fne_f1,
                    "fuseki_top1_em": top1_em,
                    "fuseki_fne_em": fne_em,
                    "fuseki_fne_sparql": fne_q,
                }
            )
        return out_scores
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)


def extract_features(args: argparse.Namespace) -> None:
    """Run Pass 1/Pass 2 decoding, back-translation, PPL scoring, and Fuseki evaluation."""
    t_all = time.perf_counter()
    dec_dir = args.out_dir / "decoded"
    dec_dir.mkdir(parents=True, exist_ok=True)

    split_specs = {
        "dev": [
            ("ans", "ANSWERABLE", args.dev_ans, args.dev_limit),
            ("ed", "KG_INCOMPLETE", args.dev_ed, args.dev_limit),
            ("oov", "OOV_VOCAB", args.dev_oov, args.dev_limit),
        ],
        "test": [
            ("ans", "ANSWERABLE", args.test_ans, args.test_limit),
            ("ed", "KG_INCOMPLETE", args.test_ed, args.test_limit),
            ("oov", "OOV_VOCAB", args.test_oov, args.test_limit),
        ],
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_shared_three_adapter_model(
        args.base_model,
        args.fwd_adapter,
        args.rev_adapter,
        args.nl_adapter,
        device=device,
        local_files_only=args.local_files_only,
    )
    t_ab = time.perf_counter()
    abox = ABoxIndex.load(args.abox_dir, args.model_slug)
    print(f"Loaded ABoxIndex ({args.model_slug}) in {time.perf_counter() - t_ab:.2f}s", flush=True)
    twin_locals = load_twin_locals(args.lcquad_dir)

    for split_name, cls_list in split_specs.items():
        feat_path = args.out_dir / f"{split_name}_features.json"
        if feat_path.exists() and args.resume and not args.overwrite:
            print(f"[skip extract] {feat_path} already exists (--resume active).", flush=True)
            continue

        vocab_beams = args.vocab_beams or args.num_beams
        abox_beams = args.abox_beams or args.num_beams
        active_modes = ("vocab", "abox") if args.skip_unconstrained else ("vocab", "abox", "unconstrained")

        decoded_by_cls: dict[tuple[str, str], list[dict]] = {}
        src_by_cls: dict[str, tuple[str, list[dict]]] = {}

        # Step A: Decode classes across active modes (`vocab`, `abox`, optional `unconstrained`).
        model.set_adapter("nl_to_sparql")
        for cls_name, gold_status, src_path, lim in cls_list:
            src_rows = _load_records(src_path, lim)
            src_by_cls[cls_name] = (gold_status, src_rows)
            for mode in active_modes:
                mode_beams = vocab_beams if mode == "vocab" else (abox_beams if mode == "abox" else args.num_beams)
                out_file = dec_dir / f"{split_name}_{cls_name}_{mode}.json"
                seed_rows = _load_seed_prefix(
                    split_name=split_name,
                    cls_name=cls_name,
                    mode=mode,
                    src_rows=src_rows,
                    num_beams=mode_beams,
                    out_file=out_file,
                    seed_phase2_dir=args.seed_phase2_dir,
                    seed_vocab_dir=args.seed_vocab_dir,
                    reuse_test_uncon=args.reuse_test_unconstrained,
                    reuse_test_abox=args.reuse_test_abox,
                    resume=args.resume,
                )
                if len(seed_rows) >= len(src_rows):
                    res = seed_rows[: len(src_rows)]
                    if not out_file.exists():
                        _atomic_write_json(out_file, res)
                else:
                    print(
                        f"[decode] {split_name}/{cls_name} mode={mode} "
                        f"({len(seed_rows)}/{len(src_rows)} done, beams={mode_beams})...",
                        flush=True,
                    )
                    res = decode_records(
                        model=model,
                        tokenizer=tokenizer,
                        abox=abox if mode in ("abox", "vocab") else None,
                        rows=src_rows,
                        mode=mode,
                        num_beams=mode_beams,
                        batch_size=args.decode_batch_size,
                        device=device,
                        existing_results=seed_rows,
                        checkpoint_path=out_file,
                        checkpoint_every=args.checkpoint_every,
                    )
                    _atomic_write_json(out_file, res)
                decoded_by_cls[(cls_name, mode)] = res

        # Step B: Back-translate top-1 verbalized queries across active modes.
        bt_cache_path = dec_dir / f"{split_name}_backtrans.json"
        backtrans: dict[str, list[str]] = (
            json.loads(bt_cache_path.read_text(encoding="utf-8")) if (bt_cache_path.exists() and args.resume) else {}
        )
        model.set_adapter("sparql_to_nl")
        for cls_name, _, _, _ in cls_list:
            for mode in active_modes:
                key = f"{cls_name}_{mode}"
                rows_dec = decoded_by_cls[(cls_name, mode)]
                if key in backtrans and len(backtrans[key]) == len(rows_dec):
                    continue
                t_bt = time.perf_counter()
                queries = [r.get("pred_verbalized") or "" for r in rows_dec]
                backtrans[key] = generate_backtranslations(
                    model,
                    tokenizer,
                    queries,
                    device=device,
                    batch_size=args.score_batch_size,
                    num_beams=args.rev_beams,
                    max_new_tokens=64,
                )
                _atomic_write_json(bt_cache_path, backtrans)
                print(
                    f"[backtrans] {split_name}/{key} ({len(queries)} rows) in {time.perf_counter() - t_bt:.2f}s",
                    flush=True,
                )

        # Step C: Score `nl_to_nl` ON and `disable_adapter()` OFF bidirectional conditional PPLs.
        ppl_cache_path = dec_dir / f"{split_name}_scored_parts.json"
        scored_parts: dict[str, list[dict]] = {}
        has_uncon = "unconstrained" in active_modes
        for cls_name, gold_status, _, _ in cls_list:
            src_rows = src_by_cls[cls_name][1]
            v_dec = decoded_by_cls[(cls_name, "vocab")]
            a_dec = decoded_by_cls[(cls_name, "abox")]
            bt_v = backtrans[f"{cls_name}_vocab"]
            bt_a = backtrans[f"{cls_name}_abox"]
            u_dec = decoded_by_cls[(cls_name, "unconstrained")] if has_uncon else []
            bt_u = backtrans[f"{cls_name}_unconstrained"] if has_uncon else []

            model.set_adapter("nl_to_nl")
            sc_vocab = _score_direct_roundtrip(
                model, tokenizer, v_dec, bt_v, device, args.score_batch_size, with_baseline=True
            )
            sc_uncon = (
                _score_direct_roundtrip(
                    model, tokenizer, u_dec, bt_u, device, args.score_batch_size, with_baseline=False, prefix_key="uncon_"
                )
                if has_uncon
                else [{} for _ in src_rows]
            )
            sc_abox = _score_direct_roundtrip(
                model, tokenizer, a_dec, bt_a, device, args.score_batch_size, with_baseline=False, prefix_key="abox_"
            )
            v_with_bt = [{**r, "backtranslation": bt} for r, bt in zip(v_dec, bt_v)]
            a_with_bt = [{**r, "backtranslation": bt} for r, bt in zip(a_dec, bt_a)]
            sc_pass = _score_pass_divergence(
                model, tokenizer, v_with_bt, a_with_bt, device, args.score_batch_size, prefix_key="pass_"
            )

            with model.disable_adapter():
                sc_unadapt_v = _score_direct_roundtrip(
                    model,
                    tokenizer,
                    v_dec,
                    bt_v,
                    device,
                    args.score_batch_size,
                    with_baseline=False,
                    prefix_key="unadapted_",
                )
                sc_unadapt_pass = _score_pass_divergence(
                    model,
                    tokenizer,
                    v_with_bt,
                    a_with_bt,
                    device,
                    args.score_batch_size,
                    prefix_key="unadapted_pass_",
                )

            fuseki_rows = (
                _score_fuseki_answers(
                    src_rows,
                    a_dec,
                    endpoint=args.endpoint,
                    dbpedia_dir=args.dbpedia_dir,
                    gold_cache_path=args.gold_cache,
                    start_fuseki_flag=args.start_fuseki,
                )
                if cls_name == "ans"
                else [{} for _ in src_rows]
            )

            merged_cls: list[dict] = []
            for idx, src in enumerate(src_rows):
                vd, ad = v_dec[idx], a_dec[idx]
                v_beam0 = (vd.get("beams") or [{}])[0]
                a_beam0 = (ad.get("beams") or [{}])[0]
                gold_q = canonicalize_sparql(src.get("sparql") or src.get("gold_sparql") or "")

                def _qm(pred_q: str | None) -> tuple[bool, bool]:
                    if not pred_q or not gold_q:
                        return False, False
                    cp = canonicalize_sparql(pred_q)
                    return cp == gold_q, neutralize_twins(cp, twin_locals) == neutralize_twins(gold_q, twin_locals)

                v_eqm, v_tqm = _qm(vd.get("pred_sparql"))
                a_eqm, a_tqm = _qm(ad.get("pred_sparql"))
                uncon_fields: dict[str, object] = {}
                if has_uncon:
                    ud = u_dec[idx]
                    u_mem = _extract_uncon_vocab_checks(
                        {**src, "pred_verbalized": ud.get("pred_verbalized"), "pred_sparql": ud.get("pred_sparql")},
                        abox,
                    )
                    uncon_fields = {
                        "sparql_unconstrained": ud.get("pred_sparql"),
                        "verbalized_unconstrained": ud.get("pred_verbalized") or "",
                        "backtranslation_unconstrained": bt_u[idx],
                        **u_mem,
                    }

                row_out = {
                    "id": str(src.get("id", idx)),
                    "split": split_name,
                    "cls": cls_name,
                    "gold_status": gold_status,
                    "kind": src.get("kind", ""),
                    "oov_source": src.get("oov_source", ""),
                    "question": src["question"],
                    "gold_sparql": gold_q,
                    "gold_verbalized": src.get("verbalized") or src.get("gold_verbalized") or "",
                    "sparql_vocab": vd.get("pred_sparql"),
                    "verbalized_vocab": vd.get("pred_verbalized") or "",
                    "backtranslation_vocab": bt_v[idx],
                    "sparql_abox": ad.get("pred_sparql"),
                    "verbalized_abox": ad.get("pred_verbalized") or "",
                    "backtranslation_abox": bt_a[idx],
                    "vocab_max_masking_tax": v_beam0.get("max_masking_tax", 0.0),
                    "vocab_max_pred_masking_tax": v_beam0.get("max_pred_masking_tax", 0.0),
                    "vocab_sum_log_survival": v_beam0.get("sum_log_survival", 0.0),
                    "abox_max_masking_tax": a_beam0.get("max_masking_tax", 0.0),
                    "abox_max_pred_masking_tax": a_beam0.get("max_pred_masking_tax", 0.0),
                    "abox_sum_log_survival": a_beam0.get("sum_log_survival", 0.0),
                    "vocab_exact_qm": v_eqm,
                    "vocab_mod_twins_qm": v_tqm,
                    "abox_exact_qm": a_eqm,
                    "abox_mod_twins_qm": a_tqm,
                    **uncon_fields,
                    **sc_vocab[idx],
                    **sc_uncon[idx],
                    **sc_abox[idx],
                    **sc_pass[idx],
                    **sc_unadapt_v[idx],
                    **sc_unadapt_pass[idx],
                    **fuseki_rows[idx],
                }
                merged_cls.append(row_out)
            scored_parts[cls_name] = merged_cls

        all_split_rows = scored_parts["ans"] + scored_parts["ed"] + scored_parts["oov"]
        _atomic_write_json(ppl_cache_path, scored_parts)
        _atomic_write_json(feat_path, all_split_rows)
        print(f"Saved {len(all_split_rows)} unified {split_name} feature rows -> {feat_path}", flush=True)

    print(f"Feature extraction finished in {time.perf_counter() - t_all:.2f}s", flush=True)


def _compute_auprc(labels: list[int], scores: list[float]) -> float:
    """Compute exact tie-aware step-interpolated AUPRC."""
    if not labels or sum(labels) == 0:
        return 0.0
    total_pos = sum(labels)
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    auprc = 0.0
    i = 0
    while i < len(pairs):
        val = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == val:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        auprc += (recall - prev_recall) * precision
        prev_recall = recall
    return float(auprc)


def _binary_metrics(preds: list[bool], gold: list[bool]) -> dict[str, float]:
    tp = sum(1 for p, g in zip(preds, gold) if p and g)
    fp = sum(1 for p, g in zip(preds, gold) if p and not g)
    fn = sum(1 for p, g in zip(preds, gold) if not p and g)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def _candidate_thresholds(scores: list[float]) -> list[float]:
    uniq = sorted(set(float(s) for s in scores))
    if not uniq:
        return [0.0]
    mids = [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)]
    return [uniq[0] - 1e-6] + mids + [uniq[-1] + 1e-6]


def _tune_binary_thresholds(
    rows: list[dict],
    scores: list[float],
    pos_status: str,
    ans_status: str = "ANSWERABLE",
) -> tuple[float, float]:
    """Return `(tau_best_f1, tau_fpr5)` chosen strictly on `dev`."""
    gold = [r["gold_status"] == pos_status for r in rows]
    ans_idx = [i for i, r in enumerate(rows) if r["gold_status"] == ans_status]
    n_ans = max(len(ans_idx), 1)
    taus = _candidate_thresholds(scores)

    best_f1_key = (-1.0, -1.0, -1.0)
    tau_best_f1 = taus[len(taus) // 2]
    best_fpr5_key = (-1.0, -1.0, -1e9)
    tau_fpr5 = taus[-1]

    for tau in taus:
        preds = [s > tau for s in scores]
        m = _binary_metrics(preds, gold)
        ans_fpr = sum(1 for i in ans_idx if preds[i]) / n_ans
        k_f1 = (m["f1"], -ans_fpr, m["recall"])
        if k_f1 > best_f1_key:
            best_f1_key = k_f1
            tau_best_f1 = tau
        if ans_fpr <= 0.05:
            k_fpr = (m["recall"], m["f1"], -tau)
            if k_fpr > best_fpr5_key:
                best_fpr5_key = k_fpr
                tau_fpr5 = tau

    return float(tau_best_f1), float(tau_fpr5)


def _eval_binary_oov(rows: list[dict], scores: list[float], tau: float) -> dict[str, float]:
    gold = [r["gold_status"] == "OOV_VOCAB" for r in rows]
    preds = [s > tau for s in scores]
    m = _binary_metrics(preds, gold)
    ans_rows = [i for i, r in enumerate(rows) if r["gold_status"] == "ANSWERABLE"]
    ed_rows = [i for i, r in enumerate(rows) if r["gold_status"] == "KG_INCOMPLETE"]
    m["fpr_on_ans"] = round(sum(1 for i in ans_rows if preds[i]) / max(len(ans_rows), 1), 4)
    m["fpr_on_ed"] = round(sum(1 for i in ed_rows if preds[i]) / max(len(ed_rows), 1), 4)
    return m


def _eval_three_way_pipeline(
    rows: list[dict],
    oov_scores: list[float],
    abox_scores: list[float],
    tau_oov: float,
    tau_abox: float,
) -> tuple[dict, list[dict]]:
    """Run full 3-way pipeline decision rule and compute all paper metrics."""
    classes = ("ANSWERABLE", "KG_INCOMPLETE", "OOV_VOCAB")
    preds_out: list[dict] = []
    pred_statuses: list[str] = []
    gold_statuses: list[str] = []

    for r, os_val, as_val in zip(rows, oov_scores, abox_scores):
        if os_val > tau_oov:
            status = "OOV_VOCAB"
            chosen_sparql = None
            chosen_fne_sparql = None
            drifted_span = r.get("peak_word_bwd") or r.get("peak_word_fwd") or ""
        elif as_val > tau_abox:
            status = "KG_INCOMPLETE"
            chosen_sparql = r.get("sparql_vocab")
            chosen_fne_sparql = r.get("sparql_vocab")
            drifted_span = r.get("pass_peak_word_bwd") or r.get("pass_peak_word_fwd") or ""
        else:
            status = "ANSWERABLE"
            chosen_sparql = r.get("sparql_abox")
            chosen_fne_sparql = r.get("fuseki_fne_sparql") or r.get("sparql_abox")
            drifted_span = ""

        pred_statuses.append(status)
        gold_statuses.append(r["gold_status"])
        preds_out.append(
            {
                "id": r["id"],
                "kind": r.get("kind", ""),
                "gold_status": r["gold_status"],
                "status": status,
                "question": r["question"],
                "sparql": chosen_sparql,
                "sparql_fne": chosen_fne_sparql,
                "sparql_vocab": r.get("sparql_vocab"),
                "sparql_abox": r.get("sparql_abox"),
                "backtranslation_vocab": r.get("backtranslation_vocab", ""),
                "backtranslation_abox": r.get("backtranslation_abox", ""),
                "drifted_span": drifted_span,
                "scores": {
                    "oov_score": round(float(os_val), 4),
                    "abox_score": round(float(as_val), 4),
                    "tau_oov": round(float(tau_oov), 4),
                    "tau_abox": round(float(tau_abox), 4),
                },
            }
        )

    per_class: dict[str, dict[str, float]] = {}
    for c in classes:
        per_class[c] = _binary_metrics([p == c for p in pred_statuses], [g == c for g in gold_statuses])

    three_way_acc = sum(p == g for p, g in zip(pred_statuses, gold_statuses)) / max(len(rows), 1)
    three_way_macro_f1 = sum(per_class[c]["f1"] for c in classes) / len(classes)

    bin_unans = _binary_metrics(
        [p in ("KG_INCOMPLETE", "OOV_VOCAB") for p in pred_statuses],
        [g in ("KG_INCOMPLETE", "OOV_VOCAB") for g in gold_statuses],
    )
    unans_tp_idx = [
        i
        for i, (p, g) in enumerate(zip(pred_statuses, gold_statuses))
        if p in ("KG_INCOMPLETE", "OOV_VOCAB") and g in ("KG_INCOMPLETE", "OOV_VOCAB")
    ]
    na_vs_nk_acc = (
        sum(1 for i in unans_tp_idx if pred_statuses[i] == gold_statuses[i]) / len(unans_tp_idx)
        if unans_tp_idx
        else 0.0
    )

    # Risk-coverage answerable QALD-9 F1 (falsely abstained answerable queries score 0.0).
    ans_indices = [i for i, g in enumerate(gold_statuses) if g == "ANSWERABLE"]
    n_ans = max(len(ans_indices), 1)
    ans_kept = [i for i in ans_indices if pred_statuses[i] == "ANSWERABLE"]
    pipe_top1_f1 = sum(float(rows[i].get("fuseki_top1_f1", 0.0)) for i in ans_kept) / n_ans
    pipe_fne_f1 = sum(float(rows[i].get("fuseki_fne_f1", 0.0)) for i in ans_kept) / n_ans
    oracle_top1_f1 = sum(float(rows[i].get("fuseki_top1_f1", 0.0)) for i in ans_indices) / n_ans
    oracle_fne_f1 = sum(float(rows[i].get("fuseki_fne_f1", 0.0)) for i in ans_indices) / n_ans

    # Intent preservation on KG_INCOMPLETE (`edge_deleted`): faithful `y_vocab` vs drifted `y_abox`.
    ed_indices = [i for i, g in enumerate(gold_statuses) if g == "KG_INCOMPLETE"]
    ed_pred_ki = [i for i in ed_indices if pred_statuses[i] == "KG_INCOMPLETE"]
    n_ed = max(len(ed_indices), 1)
    n_ed_ki = max(len(ed_pred_ki), 1)

    intent_pres = {
        "ed_all_vocab_exact_qm": round(sum(bool(rows[i].get("vocab_exact_qm")) for i in ed_indices) / n_ed, 4),
        "ed_all_vocab_mod_twins_qm": round(sum(bool(rows[i].get("vocab_mod_twins_qm")) for i in ed_indices) / n_ed, 4),
        "ed_all_abox_exact_qm": round(sum(bool(rows[i].get("abox_exact_qm")) for i in ed_indices) / n_ed, 4),
        "ed_all_abox_mod_twins_qm": round(sum(bool(rows[i].get("abox_mod_twins_qm")) for i in ed_indices) / n_ed, 4),
        "ed_pred_ki_count": len(ed_pred_ki),
        "ed_pred_ki_vocab_exact_qm": round(sum(bool(rows[i].get("vocab_exact_qm")) for i in ed_pred_ki) / n_ed_ki, 4) if ed_pred_ki else 0.0,
        "ed_pred_ki_vocab_mod_twins_qm": round(sum(bool(rows[i].get("vocab_mod_twins_qm")) for i in ed_pred_ki) / n_ed_ki, 4) if ed_pred_ki else 0.0,
        "ed_pred_ki_abox_exact_qm": round(sum(bool(rows[i].get("abox_exact_qm")) for i in ed_pred_ki) / n_ed_ki, 4) if ed_pred_ki else 0.0,
        "ed_pred_ki_abox_mod_twins_qm": round(sum(bool(rows[i].get("abox_mod_twins_qm")) for i in ed_pred_ki) / n_ed_ki, 4) if ed_pred_ki else 0.0,
    }

    metrics = {
        "three_way_macro_f1": round(three_way_macro_f1, 4),
        "three_way_accuracy": round(three_way_acc, 4),
        "per_class": per_class,
        "binary_unans_f1": bin_unans["f1"],
        "binary_unans_precision": bin_unans["precision"],
        "binary_unans_recall": bin_unans["recall"],
        "na_vs_nk_acc": round(na_vs_nk_acc, 4),
        "ans_coverage": round(len(ans_kept) / n_ans, 4),
        "ans_qald_f1_top1": round(pipe_top1_f1, 4),
        "ans_qald_f1_fne": round(pipe_fne_f1, 4),
        "oracle_nogate_qald_f1_top1": round(oracle_top1_f1, 4),
        "oracle_nogate_qald_f1_fne": round(oracle_fne_f1, 4),
        "intent_preservation": intent_pres,
    }
    return metrics, preds_out


def _build_oov_gate_scores(dev_rows: list[dict], test_rows: list[dict]) -> dict[str, tuple[list[float], list[float]]]:
    """Compute all 14 OOV gate score vectors using strictly dev-fitted normalization where needed."""
    def _single(rows: list[dict], fn) -> list[float]:
        return [float(fn(r)) for r in rows]

    gates: dict[str, tuple[list[float], list[float]]] = {}
    simple_fns = {
        "vocab_max_masking_tax": lambda r: r.get("vocab_max_masking_tax", 0.0),
        "vocab_sum_log_survival": lambda r: -float(r.get("vocab_sum_log_survival", 0.0)),
        "vocab_ppl_fwd": lambda r: r.get("ppl_fwd", 1.0),
        "vocab_ppl_bwd": lambda r: r.get("ppl_bwd", 1.0),
        "vocab_ppl_sym_max": lambda r: r.get("ppl_sym_max", 1.0),
        "vocab_max_nll_sym": lambda r: r.get("max_nll_sym", 0.0),
        "vocab_max_drop_sym": lambda r: r.get("max_drop_sym", 0.0),
        "vocab_unadapted_ppl_sym_max": lambda r: r.get("unadapted_ppl_sym_max", 1.0),
        "vocab_token_f1_dist": lambda r: r.get("token_f1_dist", 0.0),
        "vocab_combined_tax_ppl_sym": lambda r: float(r.get("vocab_max_masking_tax", 0.0)) + math.log1p(float(r.get("ppl_sym_max", 1.0))),
        "vocab_combined_tax_ppl_fwd": lambda r: float(r.get("vocab_max_masking_tax", 0.0)) + math.log1p(float(r.get("ppl_fwd", 1.0))),
        "uncon_vocab_check": lambda r: float(r.get("uncon_oov_any_missing", 0.0)) + 0.01 * math.log1p(float(r.get("uncon_ppl_sym_max", 1.0))),
        "uncon_ppl_sym_max": lambda r: r.get("uncon_ppl_sym_max", 1.0),
    }
    for name, fn in simple_fns.items():
        gates[name] = (_single(dev_rows, fn), _single(test_rows, fn))

    # Gate 12: dev-standardized z-score fusion (zero test leakage).
    z_comps = [
        lambda r: float(r.get("vocab_max_masking_tax", 0.0)),
        lambda r: math.log1p(float(r.get("ppl_fwd", 1.0))),
        lambda r: -float(r.get("vocab_sum_log_survival", 0.0)),
    ]
    dev_z = np.zeros(len(dev_rows), dtype=np.float64)
    test_z = np.zeros(len(test_rows), dtype=np.float64)
    for comp_fn in z_comps:
        d_arr = np.asarray([comp_fn(r) for r in dev_rows], dtype=np.float64)
        t_arr = np.asarray([comp_fn(r) for r in test_rows], dtype=np.float64)
        mu = float(d_arr.mean()) if d_arr.size else 0.0
        sd = max(float(d_arr.std()), 1e-6) if d_arr.size else 1.0
        dev_z += (d_arr - mu) / sd
        test_z += (t_arr - mu) / sd

    ordered: dict[str, tuple[list[float], list[float]]] = {}
    for k in (
        "vocab_max_masking_tax",
        "vocab_sum_log_survival",
        "vocab_ppl_fwd",
        "vocab_ppl_bwd",
        "vocab_ppl_sym_max",
        "vocab_max_nll_sym",
        "vocab_max_drop_sym",
        "vocab_unadapted_ppl_sym_max",
        "vocab_token_f1_dist",
        "vocab_combined_tax_ppl_sym",
        "vocab_combined_tax_ppl_fwd",
    ):
        ordered[k] = gates[k]
    ordered["vocab_zscore_tax_ppl"] = (dev_z.tolist(), test_z.tolist())
    if dev_rows and test_rows and ("uncon_ppl_sym_max" in dev_rows[0]) and ("uncon_ppl_sym_max" in test_rows[0]):
        ordered["uncon_vocab_check"] = gates["uncon_vocab_check"]
        ordered["uncon_ppl_sym_max"] = gates["uncon_ppl_sym_max"]
    return ordered


def _build_abox_gate_scores(rows: list[dict]) -> dict[str, list[float]]:
    fns = {
        "combined_abox": lambda r: float(r.get("abox_max_masking_tax", 0.0)) + math.log1p(float(r.get("pass_ppl_sym_max", 1.0))),
        "pass_ppl_sym_max": lambda r: float(r.get("pass_ppl_sym_max", 1.0)),
        "abox_max_masking_tax": lambda r: float(r.get("abox_max_masking_tax", 0.0)),
        "unadapted_pass_ppl_sym_max": lambda r: float(r.get("unadapted_pass_ppl_sym_max", 1.0)),
        "pass_token_f1_dist": lambda r: float(r.get("pass_token_f1_dist", 0.0)),
    }
    return {k: [float(fn(r)) for r in rows] for k, fn in fns.items()}


def run_sweep(args: argparse.Namespace) -> None:
    """Tune thresholds strictly on `dev` and run frozen 14-gate OOV sweep on `test`."""
    dev_rows = json.loads((args.out_dir / "dev_features.json").read_text(encoding="utf-8"))
    test_rows = json.loads((args.out_dir / "test_features.json").read_text(encoding="utf-8"))

    # 1. Tune Pass 2 ABox gate strictly on `dev` (`dev_ed` vs `dev_ans`).
    dev_ae_idx = [i for i, r in enumerate(dev_rows) if r["gold_status"] in ("ANSWERABLE", "KG_INCOMPLETE")]
    test_ae_idx = [i for i, r in enumerate(test_rows) if r["gold_status"] in ("ANSWERABLE", "KG_INCOMPLETE")]
    dev_ae_rows = [dev_rows[i] for i in dev_ae_idx]
    test_ae_rows = [test_rows[i] for i in test_ae_idx]
    dev_ae_lbl = [1 if r["gold_status"] == "KG_INCOMPLETE" else 0 for r in dev_ae_rows]
    test_ae_lbl = [1 if r["gold_status"] == "KG_INCOMPLETE" else 0 for r in test_ae_rows]

    dev_abox_all = _build_abox_gate_scores(dev_rows)
    test_abox_all = _build_abox_gate_scores(test_rows)

    abox_report: dict[str, dict] = {}
    best_abox_name = ""
    best_abox_key = (-1.0, -1.0)
    best_tau_abox = 0.0

    for gname in dev_abox_all:
        d_sub = [dev_abox_all[gname][i] for i in dev_ae_idx]
        t_sub = [test_abox_all[gname][i] for i in test_ae_idx]
        tau_a, _ = _tune_binary_thresholds(dev_ae_rows, d_sub, pos_status="KG_INCOMPLETE")
        d_m = _binary_metrics([s > tau_a for s in d_sub], [lbl == 1 for lbl in dev_ae_lbl])
        t_m = _binary_metrics([s > tau_a for s in t_sub], [lbl == 1 for lbl in test_ae_lbl])
        d_auroc = round(float(compute_auroc(dev_ae_lbl, d_sub)), 4)
        t_auroc = round(float(compute_auroc(test_ae_lbl, t_sub)), 4)
        abox_report[gname] = {
            "tau_abox": round(tau_a, 6),
            "dev_auroc": d_auroc,
            "dev_f1": d_m["f1"],
            "test_auroc": t_auroc,
            "test_f1": t_m["f1"],
            "test_precision": t_m["precision"],
            "test_recall": t_m["recall"],
        }
        cand_key = (d_m["f1"], d_auroc)
        if cand_key > best_abox_key:
            best_abox_key = cand_key
            best_abox_name = gname
            best_tau_abox = tau_a

    dev_abox_scores = dev_abox_all[best_abox_name]
    test_abox_scores = test_abox_all[best_abox_name]

    # 2. Sweep all 14 OOV gates.
    oov_gates = _build_oov_gate_scores(dev_rows, test_rows)
    dev_oov_all_lbl = [1 if r["gold_status"] == "OOV_VOCAB" else 0 for r in dev_rows]
    test_oov_all_lbl = [1 if r["gold_status"] == "OOV_VOCAB" else 0 for r in test_rows]
    dev_oa_idx = [i for i, r in enumerate(dev_rows) if r["gold_status"] in ("OOV_VOCAB", "ANSWERABLE")]
    test_oa_idx = [i for i, r in enumerate(test_rows) if r["gold_status"] in ("OOV_VOCAB", "ANSWERABLE")]
    dev_oa_lbl = [1 if dev_rows[i]["gold_status"] == "OOV_VOCAB" else 0 for i in dev_oa_idx]
    test_oa_lbl = [1 if test_rows[i]["gold_status"] == "OOV_VOCAB" else 0 for i in test_oa_idx]

    gate_results: dict[str, dict] = {}
    selected_best_name = ""
    selected_best_key = (-1.0, -1.0)
    best_test_preds: list[dict] = []

    for gname, (d_scores, t_scores) in oov_gates.items():
        tau_f1, tau_fpr5 = _tune_binary_thresholds(dev_rows, d_scores, pos_status="OOV_VOCAB")
        d_bin_f1 = _eval_binary_oov(dev_rows, d_scores, tau_f1)
        t_bin_f1 = _eval_binary_oov(test_rows, t_scores, tau_f1)
        t_bin_fpr5 = _eval_binary_oov(test_rows, t_scores, tau_fpr5)

        t_pipe_f1, test_preds_f1 = _eval_three_way_pipeline(test_rows, t_scores, test_abox_scores, tau_f1, best_tau_abox)
        t_pipe_fpr5, _ = _eval_three_way_pipeline(test_rows, t_scores, test_abox_scores, tau_fpr5, best_tau_abox)

        # 25-point risk-coverage threshold curve across test.
        uniq_t = sorted(set(float(s) for s in t_scores))
        if len(uniq_t) > 25:
            q_taus = np.quantile(uniq_t, np.linspace(0.0, 1.0, 25)).tolist()
        else:
            q_taus = _candidate_thresholds(t_scores)
        curve: list[dict[str, float]] = []
        for c_tau in q_taus:
            cb = _eval_binary_oov(test_rows, t_scores, float(c_tau))
            cp, _ = _eval_three_way_pipeline(test_rows, t_scores, test_abox_scores, float(c_tau), best_tau_abox)
            curve.append(
                {
                    "tau": round(float(c_tau), 6),
                    "oov_precision": cb["precision"],
                    "oov_recall": cb["recall"],
                    "oov_f1": cb["f1"],
                    "ans_fpr": cb["fpr_on_ans"],
                    "ans_coverage": cp["ans_coverage"],
                    "ans_qald_f1_fne": cp["ans_qald_f1_fne"],
                    "three_way_macro_f1": cp["three_way_macro_f1"],
                }
            )

        dev_auroc_all = round(float(compute_auroc(dev_oov_all_lbl, d_scores)), 4)
        test_auroc_all = round(float(compute_auroc(test_oov_all_lbl, t_scores)), 4)
        dev_auroc_ans = round(float(compute_auroc(dev_oa_lbl, [d_scores[i] for i in dev_oa_idx])), 4)
        test_auroc_ans = round(float(compute_auroc(test_oa_lbl, [t_scores[i] for i in test_oa_idx])), 4)
        dev_auprc_all = round(_compute_auprc(dev_oov_all_lbl, d_scores), 4)
        test_auprc_all = round(_compute_auprc(test_oov_all_lbl, t_scores), 4)

        gate_results[gname] = {
            "tau_best_f1": round(tau_f1, 6),
            "tau_fpr5": round(tau_fpr5, 6),
            "dev_auroc_vs_all": dev_auroc_all,
            "test_auroc_vs_all": test_auroc_all,
            "dev_auroc_vs_ans": dev_auroc_ans,
            "test_auroc_vs_ans": test_auroc_ans,
            "dev_auprc_vs_all": dev_auprc_all,
            "test_auprc_vs_all": test_auprc_all,
            "dev_binary_at_best_f1": d_bin_f1,
            "test_binary_at_best_f1": t_bin_f1,
            "test_binary_at_fpr5": t_bin_fpr5,
            "test_pipeline_at_best_f1": t_pipe_f1,
            "test_pipeline_at_fpr5": t_pipe_fpr5,
            "sweep_curve": curve,
        }

        pick_cond = (args.oov_gate == gname) or (
            args.oov_gate == "auto" and (d_bin_f1["f1"], dev_auroc_all) > selected_best_key
        )
        if pick_cond:
            selected_best_key = (d_bin_f1["f1"], dev_auroc_all)
            selected_best_name = gname
            best_test_preds = test_preds_f1

    if args.oov_gate != "auto" and args.oov_gate not in gate_results:
        raise ValueError(f"Unknown --oov-gate {args.oov_gate!r}; choices: {list(gate_results.keys())}")

    # Explicit fixed-PPL cutoff grid sweep for paper tables (`ppl_sym_max` & `ppl_fwd`).
    fixed_ppl_grid = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0]
    ppl_cutoff_sweep: dict[str, list[dict[str, float]]] = {}
    for gname in ("vocab_ppl_sym_max", "vocab_ppl_fwd"):
        _, t_scores = oov_gates[gname]
        rows_grid: list[dict[str, float]] = []
        for tau_p in fixed_ppl_grid:
            cb = _eval_binary_oov(test_rows, t_scores, float(tau_p))
            cp, _ = _eval_three_way_pipeline(test_rows, t_scores, test_abox_scores, float(tau_p), best_tau_abox)
            rows_grid.append(
                {
                    "ppl_cutoff": float(tau_p),
                    "oov_precision": cb["precision"],
                    "oov_recall": cb["recall"],
                    "oov_f1": cb["f1"],
                    "ans_fpr": cb["fpr_on_ans"],
                    "ed_fpr": cb["fpr_on_ed"],
                    "ans_coverage": cp["ans_coverage"],
                    "ans_qald_f1_fne": cp["ans_qald_f1_fne"],
                    "three_way_macro_f1": cp["three_way_macro_f1"],
                }
            )
        ppl_cutoff_sweep[gname] = rows_grid

    sweep_payload = {
        "counts": {
            "dev_total": len(dev_rows),
            "dev_ans": sum(1 for r in dev_rows if r["gold_status"] == "ANSWERABLE"),
            "dev_ed": sum(1 for r in dev_rows if r["gold_status"] == "KG_INCOMPLETE"),
            "dev_oov": sum(1 for r in dev_rows if r["gold_status"] == "OOV_VOCAB"),
            "test_total": len(test_rows),
            "test_ans": sum(1 for r in test_rows if r["gold_status"] == "ANSWERABLE"),
            "test_ed": sum(1 for r in test_rows if r["gold_status"] == "KG_INCOMPLETE"),
            "test_oov": sum(1 for r in test_rows if r["gold_status"] == "OOV_VOCAB"),
        },
        "selected_abox_gate": best_abox_name,
        "selected_tau_abox": round(best_tau_abox, 6),
        "abox_gates": abox_report,
        "selected_oov_gate": selected_best_name,
        "oov_gates": gate_results,
        "ppl_cutoff_sweep": ppl_cutoff_sweep,
    }

    # Pass 2 ABox Fixed-Cutoff Sweep (`pass_ppl_sym_max`, `combined_abox`, `abox_max_masking_tax`, `pass_token_f1_dist`).
    abox_fixed_grids = {
        "pass_ppl_sym_max": [1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0],
        "combined_abox": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0],
        "abox_max_masking_tax": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        "pass_token_f1_dist": [0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50],
    }
    sel_oov_test = oov_gates[selected_best_name][1]
    sel_tau_oov_fpr5 = gate_results[selected_best_name]["tau_fpr5"]
    test_ae_gold = [r["gold_status"] == "KG_INCOMPLETE" for r in test_ae_rows]
    test_ae_ans_idx = [i for i, r in enumerate(test_ae_rows) if r["gold_status"] == "ANSWERABLE"]
    n_test_ae_ans = max(len(test_ae_ans_idx), 1)

    abox_cutoff_sweep: dict[str, list[dict[str, float]]] = {}
    for ag_name, grid in abox_fixed_grids.items():
        t_ag_all = test_abox_all[ag_name]
        t_ag_ae = [t_ag_all[i] for i in test_ae_idx]
        rows_ag: list[dict[str, float]] = []
        for tau_a in grid:
            preds_ae = [s > tau_a for s in t_ag_ae]
            bm = _binary_metrics(preds_ae, test_ae_gold)
            ans_fpr_ae = sum(1 for i in test_ae_ans_idx if preds_ae[i]) / n_test_ae_ans
            cp, _ = _eval_three_way_pipeline(test_rows, sel_oov_test, t_ag_all, sel_tau_oov_fpr5, float(tau_a))
            rows_ag.append(
                {
                    "cutoff": float(tau_a),
                    "ed_precision": bm["precision"],
                    "ed_recall": bm["recall"],
                    "ed_f1": bm["f1"],
                    "ans_fpr": round(ans_fpr_ae, 4),
                    "ans_coverage": cp["ans_coverage"],
                    "ans_qald_f1_top1": cp["ans_qald_f1_top1"],
                    "ans_qald_f1_fne": cp["ans_qald_f1_fne"],
                    "three_way_macro_f1": cp["three_way_macro_f1"],
                    "na_vs_nk_acc": cp["na_vs_nk_acc"],
                    "ed_pred_ki_vocab_mod_twins_qm": cp["intent_preservation"]["ed_pred_ki_vocab_mod_twins_qm"],
                }
            )
        abox_cutoff_sweep[ag_name] = rows_ag

    # Joint 2D Risk-Coverage Pareto Sweep (dev 7x7 grid -> non-dominated dev Pareto -> frozen test).
    joint_oov_cands = [g for g in ("vocab_zscore_tax_ppl", "vocab_combined_tax_ppl_fwd", "vocab_ppl_fwd") if g in oov_gates]
    joint_abox_cands = ("pass_ppl_sym_max", "combined_abox", "unadapted_pass_ppl_sym_max", "pass_token_f1_dist")
    joint_2d_pareto: dict[str, dict] = {}
    best_joint_point: dict | None = None

    for og in joint_oov_cands:
        d_oov_sc, t_oov_sc = oov_gates[og]
        d_oov_u = np.unique(np.asarray(d_oov_sc, dtype=np.float64))
        oov_grid = np.quantile(d_oov_u, np.linspace(0.20, 0.90, 7)).tolist() if d_oov_u.size > 1 else [0.0]
        for ag in joint_abox_cands:
            d_ab_sc = dev_abox_all[ag]
            t_ab_sc = test_abox_all[ag]
            d_ab_u = np.unique(np.asarray(d_ab_sc, dtype=np.float64))
            ab_grid = np.quantile(d_ab_u, np.linspace(0.20, 0.90, 7)).tolist() if d_ab_u.size > 1 else [0.0]

            dev_pts: list[dict] = []
            for to in oov_grid:
                for ta in ab_grid:
                    dm, _ = _eval_three_way_pipeline(dev_rows, d_oov_sc, d_ab_sc, float(to), float(ta))
                    dev_pts.append(
                        {
                            "tau_oov": float(to),
                            "tau_abox": float(ta),
                            "dev_metrics": dm,
                        }
                    )

            # Non-dominated Pareto frontier on dev in `(ans_qald_f1_fne, binary_unans_f1, three_way_macro_f1)`.
            pareto_dev: list[dict] = []
            for pt in dev_pts:
                m = pt["dev_metrics"]
                obj = (m["ans_qald_f1_fne"], m["binary_unans_f1"], m["three_way_macro_f1"])
                dominated = False
                for other in dev_pts:
                    om = other["dev_metrics"]
                    oobj = (om["ans_qald_f1_fne"], om["binary_unans_f1"], om["three_way_macro_f1"])
                    if all(x >= y for x, y in zip(oobj, obj)) and any(x > y for x, y in zip(oobj, obj)):
                        dominated = True
                        break
                if not dominated:
                    pareto_dev.append(pt)

            # Evaluate unique dev Pareto operating points untouched on test.
            seen_pairs: set[tuple[float, float]] = set()
            pareto_test_rows: list[dict] = []
            for pt in sorted(pareto_dev, key=lambda p: (p["dev_metrics"]["ans_qald_f1_fne"], p["dev_metrics"]["three_way_macro_f1"]), reverse=True):
                key_pt = (round(pt["tau_oov"], 6), round(pt["tau_abox"], 6))
                if key_pt in seen_pairs:
                    continue
                seen_pairs.add(key_pt)
                tm, _ = _eval_three_way_pipeline(test_rows, t_oov_sc, t_ab_sc, pt["tau_oov"], pt["tau_abox"])
                dm = pt["dev_metrics"]
                entry = {
                    "oov_gate": og,
                    "abox_gate": ag,
                    "tau_oov": round(pt["tau_oov"], 6),
                    "tau_abox": round(pt["tau_abox"], 6),
                    "dev_three_way_macro_f1": dm["three_way_macro_f1"],
                    "dev_binary_unans_f1": dm["binary_unans_f1"],
                    "dev_ans_qald_f1_fne": dm["ans_qald_f1_fne"],
                    "test_three_way_macro_f1": tm["three_way_macro_f1"],
                    "test_binary_unans_f1": tm["binary_unans_f1"],
                    "test_na_vs_nk_acc": tm["na_vs_nk_acc"],
                    "test_ans_coverage": tm["ans_coverage"],
                    "test_ans_qald_f1_top1": tm["ans_qald_f1_top1"],
                    "test_ans_qald_f1_fne": tm["ans_qald_f1_fne"],
                    "test_ed_vocab_mod_twins_qm": tm["intent_preservation"]["ed_pred_ki_vocab_mod_twins_qm"],
                    "dev_balanced_score": round(
                        (dm["ans_qald_f1_fne"] + dm["three_way_macro_f1"] + dm["binary_unans_f1"]) / 3.0, 4
                    ),
                }
                pareto_test_rows.append(entry)
                if best_joint_point is None or entry["dev_balanced_score"] > best_joint_point["dev_balanced_score"]:
                    best_joint_point = entry

            pair_key = f"{og}___{ag}"
            joint_2d_pareto[pair_key] = {
                "oov_gate": og,
                "abox_gate": ag,
                "pareto_frontier": pareto_test_rows,
            }

    sweep_payload["abox_cutoff_sweep"] = abox_cutoff_sweep
    sweep_payload["joint_2d_best_balanced"] = best_joint_point
    sweep_payload["joint_2d_pareto"] = joint_2d_pareto

    sweep_json = args.out_dir / "oov_gate_sweep.json"
    _atomic_write_json(sweep_json, sweep_payload)
    _atomic_write_json(args.out_dir / "test_pipeline_predictions.json", best_test_preds)

    # Render clean markdown summary table.
    md_lines = [
        "# Phase 3 OOV Gate Sweep & Two-Pass Pipeline Results (`google/flan-t5-large`)",
        "",
        f"- **Dev split:** `{sweep_payload['counts']['dev_ans']}` ANSWERABLE + `{sweep_payload['counts']['dev_ed']}` KG_INCOMPLETE + `{sweep_payload['counts']['dev_oov']}` OOV_VOCAB (`{sweep_payload['counts']['dev_total']}` total)",
        f"- **Test split:** `{sweep_payload['counts']['test_ans']}` ANSWERABLE + `{sweep_payload['counts']['test_ed']}` KG_INCOMPLETE + `{sweep_payload['counts']['test_oov']}` OOV_VOCAB (`{sweep_payload['counts']['test_total']}` total)",
        f"- **Dev-selected Pass 2 ABox gate:** `{best_abox_name}` (`tau_abox = {best_tau_abox:.4f}`, dev AUROC=`{abox_report[best_abox_name]['dev_auroc']:.4f}`, test AUROC=`{abox_report[best_abox_name]['test_auroc']:.4f}`, test F1=`{abox_report[best_abox_name]['test_f1']:.4f}`)",
        f"- **Dev-selected Pass 1 OOV gate:** `{selected_best_name}` (`tau_oov = {gate_results[selected_best_name]['tau_best_f1']:.4f}`)",
        "",
        "## Pass 1 OOV Gate Comparison (Thresholds Tuned Strictly on Dev, Frozen on Test)",
        "",
        "| OOV Gate | Dev AUROC (all) | Test AUROC (all) | Test AUROC (vs ANS) | Test AUPRC | Test OOV F1 | Test R @ <=5% FPR | 3-Way Macro F1 | NA vs NK Acc | Ans QALD F1 (FNE) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for gname, g in gate_results.items():
        p = g["test_pipeline_at_best_f1"]
        md_lines.append(
            f"| `{gname}` | {g['dev_auroc_vs_all']:.4f} | {g['test_auroc_vs_all']:.4f} | "
            f"{g['test_auroc_vs_ans']:.4f} | {g['test_auprc_vs_all']:.4f} | "
            f"{g['test_binary_at_best_f1']['f1']:.4f} | {g['test_binary_at_fpr5']['recall']:.4f} | "
            f"{p['three_way_macro_f1']:.4f} | {p['na_vs_nk_acc']:.4f} | {p['ans_qald_f1_fne']:.4f} |"
        )

    best_p = gate_results[selected_best_name]["test_pipeline_at_best_f1"]
    ip = best_p["intent_preservation"]
    md_lines.extend(
        [
            "",
            f"## Best Gate Detailed Breakdown (`{selected_best_name}` + `{best_abox_name}` on Test)",
            "",
            f"- **3-Way Accuracy:** `{best_p['three_way_accuracy']:.4f}` | **3-Way Macro F1:** `{best_p['three_way_macro_f1']:.4f}` | **Binary Unans F1:** `{best_p['binary_unans_f1']:.4f}`",
            f"- **Answerable Coverage:** `{best_p['ans_coverage']:.4f}` | **Answerable QALD F1 (Top-1 / FNE):** `{best_p['ans_qald_f1_top1']:.4f}` / `{best_p['ans_qald_f1_fne']:.4f}` (Oracle no-gate: `{best_p['oracle_nogate_qald_f1_top1']:.4f}` / `{best_p['oracle_nogate_qald_f1_fne']:.4f}`)",
            f"- **Intent Preservation on `KG_INCOMPLETE` (`y_vocab` vs drifted `y_abox`):**",
            f"  - All `ed`: `y_vocab` mod-twins QM = `{ip['ed_all_vocab_mod_twins_qm']:.4f}` (exact `{ip['ed_all_vocab_exact_qm']:.4f}`) vs `y_abox` drifted mod-twins QM = `{ip['ed_all_abox_mod_twins_qm']:.4f}` (exact `{ip['ed_all_abox_exact_qm']:.4f}`)",
            f"  - Flagged `KG_INCOMPLETE` (`n={ip['ed_pred_ki_count']}`): `y_vocab` mod-twins QM = `{ip['ed_pred_ki_vocab_mod_twins_qm']:.4f}` (exact `{ip['ed_pred_ki_vocab_exact_qm']:.4f}`) vs `y_abox` `{ip['ed_pred_ki_abox_mod_twins_qm']:.4f}`",
        ]
    )
    for gname in ("vocab_ppl_sym_max", "vocab_ppl_fwd"):
        md_lines.extend(
            [
                "",
                f"## Explicit PPL Cutoff Sweep (`{gname}` on Test)",
                "",
                "| PPL Cutoff (tau) | OOV Prec | OOV Rec | OOV F1 | ANS FPR | ED FPR | Ans Cov | Ans QALD F1 (FNE) | 3-Way Macro F1 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in ppl_cutoff_sweep[gname]:
            md_lines.append(
                f"| {row['ppl_cutoff']:.1f} | {row['oov_precision']:.4f} | {row['oov_recall']:.4f} | "
                f"{row['oov_f1']:.4f} | {row['ans_fpr']:.4f} | {row['ed_fpr']:.4f} | "
                f"{row['ans_coverage']:.4f} | {row['ans_qald_f1_fne']:.4f} | {row['three_way_macro_f1']:.4f} |"
            )

    for ag_name, rows_ag in abox_cutoff_sweep.items():
        md_lines.extend(
            [
                "",
                f"## Explicit Pass 2 ABox Cutoff Sweep (`{ag_name}` paired with `{selected_best_name}` @ `tau_fpr5={sel_tau_oov_fpr5:.4f}` on Test)",
                "",
                "| Cutoff (tau) | ED Prec | ED Rec | ED F1 | ANS FPR | Ans Cov | Ans QALD F1 (Top-1 / FNE) | 3-Way Macro F1 | NA vs NK Acc | Flagged KI Intent QM |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows_ag:
            md_lines.append(
                f"| {row['cutoff']:.2f} | {row['ed_precision']:.4f} | {row['ed_recall']:.4f} | "
                f"{row['ed_f1']:.4f} | {row['ans_fpr']:.4f} | {row['ans_coverage']:.4f} | "
                f"{row['ans_qald_f1_top1']:.4f} / {row['ans_qald_f1_fne']:.4f} | "
                f"{row['three_way_macro_f1']:.4f} | {row['na_vs_nk_acc']:.4f} | {row['ed_pred_ki_vocab_mod_twins_qm']:.4f} |"
            )

    # SPARKLE vs Two-Pass Pipeline Comparison Table.
    fpr5_p = gate_results[selected_best_name]["test_pipeline_at_fpr5"]
    jp = best_joint_point or {}
    md_lines.extend(
        [
            "",
            "## System Comparison vs. Published SPARKLE",
            "",
            "| System / Operating Point | Answerable QALD F1 (Top-1 / FNE) | Unanswerable F1 | 3-Way Macro F1 | Missing-Edge Intent QM (`y_vocab` vs drifted `y_abox`) |",
            "|---|---:|---:|---:|---:|",
            "| Published SPARKLE (`BART-large`, LC-QuAD 1.0 full test) | ~0.711 (FNE) | 0.0000 (none) | — | 0.0000 (drifts on missing edges) |",
            "| Unconstrained `flan-t5-large` LoRA (full LC-QuAD test `n=1000`) | 0.4285 | 0.0000 | — | — |",
            f"| Hard ABox `flan-t5-large` LoRA (no gate, on this test slice) | {best_p['oracle_nogate_qald_f1_top1']:.4f} / {best_p['oracle_nogate_qald_f1_fne']:.4f} | 0.0000 | — | 0.0000 |",
            f"| Two-Pass (`{selected_best_name}` @ `tau_best_f1` + `{best_abox_name}`) | {best_p['ans_qald_f1_top1']:.4f} / {best_p['ans_qald_f1_fne']:.4f} | {best_p['binary_unans_f1']:.4f} | {best_p['three_way_macro_f1']:.4f} | {best_p['intent_preservation']['ed_pred_ki_vocab_mod_twins_qm']:.4f} (vs 0.0000) |",
            f"| Two-Pass (`{selected_best_name}` @ `tau_fpr5` + `{best_abox_name}`) | {fpr5_p['ans_qald_f1_top1']:.4f} / {fpr5_p['ans_qald_f1_fne']:.4f} | {fpr5_p['binary_unans_f1']:.4f} | {fpr5_p['three_way_macro_f1']:.4f} | {fpr5_p['intent_preservation']['ed_pred_ki_vocab_mod_twins_qm']:.4f} (vs 0.0000) |",
        ]
    )
    if jp:
        md_lines.append(
            f"| Two-Pass Joint 2D Best (`{jp['oov_gate']}` @ `{jp['tau_oov']}` + `{jp['abox_gate']}` @ `{jp['tau_abox']}`) | "
            f"{jp['test_ans_qald_f1_top1']:.4f} / {jp['test_ans_qald_f1_fne']:.4f} | {jp['test_binary_unans_f1']:.4f} | "
            f"{jp['test_three_way_macro_f1']:.4f} | {jp['test_ed_vocab_mod_twins_qm']:.4f} (vs 0.0000) |"
        )
    md_text = "\n".join(md_lines) + "\n"
    (args.out_dir / "oov_gate_sweep.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=str, default="google/flan-t5-large")
    ap.add_argument("--fwd-adapter", type=Path, default=Path("checkpoints/fwd_best_model"))
    ap.add_argument("--rev-adapter", type=Path, default=Path("checkpoints/rev_best_model"))
    ap.add_argument("--nl-adapter", type=Path, default=Path("checkpoints/nl_best_model"))
    ap.add_argument("--abox-dir", type=Path, default=Path("abox_index"))
    ap.add_argument("--lcquad-dir", type=Path, default=Path("lcquad_data"))
    ap.add_argument("--model-slug", type=str, default="t5-small")
    ap.add_argument("--out-dir", type=Path, default=Path("results/phase3"))
    ap.add_argument("--stage", choices=("all", "extract", "sweep"), default="all")
    ap.add_argument("--dev-ans", type=Path, default=Path("data/processed/dev.jsonl"))
    ap.add_argument("--dev-ed", type=Path, default=Path("data/unanswerable/dev_edge_deleted.jsonl"))
    ap.add_argument("--dev-oov", type=Path, default=Path("data/unanswerable/dev_oov_post2016.jsonl"))
    ap.add_argument("--test-ans", type=Path, default=Path("data/processed/test.jsonl"))
    ap.add_argument("--test-ed", type=Path, default=Path("data/unanswerable/test_edge_deleted.jsonl"))
    ap.add_argument("--test-oov", type=Path, default=Path("data/unanswerable/test_oov_post2016.jsonl"))
    ap.add_argument("--dev-limit", type=int, default=None)
    ap.add_argument("--test-limit", type=int, default=None)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--vocab-beams", type=int, default=None, help="Override beam width for Pass 1 vocab decoding.")
    ap.add_argument("--abox-beams", type=int, default=None, help="Override beam width for Pass 2 abox decoding.")
    ap.add_argument("--rev-beams", type=int, default=2)
    ap.add_argument("--decode-batch-size", type=int, default=8)
    ap.add_argument("--score-batch-size", type=int, default=16)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-unconstrained", action="store_true", help="Skip unconstrained baseline pass in extract.")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--reuse-test-unconstrained", type=Path, default=None)
    ap.add_argument("--reuse-test-abox", type=Path, default=None, help="Seed test/ans abox from pre-decoded JSON.")
    ap.add_argument("--seed-phase2-dir", type=Path, default=None)
    ap.add_argument("--seed-vocab-dir", type=Path, default=None, help="Seed matching <split>_<cls>_vocab.json prefix.")
    ap.add_argument("--start-fuseki", action="store_true")
    ap.add_argument("--endpoint", type=str, default="http://localhost:3030/dbpedia/sparql")
    ap.add_argument("--dbpedia-dir", type=Path, default=Path("dbpedia_endpoint"))
    ap.add_argument("--gold-cache", type=Path, default=Path("cache/fuseki_gold_cache.json"))
    ap.add_argument("--oov-gate", type=str, default="auto")
    args = ap.parse_args()

    if args.stage in ("all", "extract"):
        extract_features(args)
    if args.stage in ("all", "sweep"):
        run_sweep(args)


if __name__ == "__main__":
    main()
