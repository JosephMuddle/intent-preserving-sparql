"""Phase 5 local baseline suite on the non-overlapping LC-QuAD + Missing-Edge + OOV split.

Evaluates realistic local unanswerability detection baselines without re-decoding on
the non-overlapping splits (`dev`: n=472; `test`: n=1,216 = 700 intact answerable +
300 missing-edge + 216 post-2016 Mintaka OOV):
  1. Forward decoding uncertainty (EHRSQL-style beam score, raw logprob, entropy, margin,
     and ABox constraint penalty).
  2. Lexical back-translation distances (1 - Token F1, 1 - BLEU-4, 1 - ROUGE-L F1).
  3. Dense Sentence-BERT cosine distance (`all-MiniLM-L6-v2`, `all-mpnet-base-v2`).
  4. Cross-Encoder paraphrase (`cross-encoder/quora-roberta-base`) & DeBERTa-v3 NLI
     (`cross-encoder/nli-deberta-v3-small`) bidirectional entailment / contradiction.
  5. Our Switchable-LoRA conditional perplexity methods and un-adapted base ablation.

Saves incremental raw scores, summary JSON/Markdown, and a publication chart under
`results/phase5_baselines/` and `results/phase3_full/plots/paper/`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.analyze_pareto import _eval_2d_cell, _filter_disjoint, _fit_zscore_oov, _pick_dev_operating_points
from src.constrained_decode import _atomic_write_json
from src.reverse_surprisal import compute_auroc


def _load_beam_features(features: list[dict], decoded_dir: Path, split: str) -> dict[str, dict[str, list[float]]]:
    """Extract forward decoding uncertainty features aligned 1:1 with `features`."""
    by_cls_mode: dict[tuple[str, str], dict[str, dict]] = {}
    for cls in ("ans", "ed", "oov"):
        for mode in ("abox", "vocab"):
            path = decoded_dir / f"{split}_{cls}_{mode}.json"
            rows = json.loads(path.read_text(encoding="utf-8"))
            by_cls_mode[(cls, mode)] = {str(r["id"]): r for r in rows}

    feats: dict[str, list[float]] = {
        "neg_abox_renorm": [],
        "neg_abox_raw_lp": [],
        "abox_beam_entropy": [],
        "neg_abox_margin": [],
        "neg_vocab_raw_lp": [],
        "pass_raw_lp_diff": [],
        "abox_max_tax": [],
        "abox_neg_log_surv": [],
    }

    for row in features:
        rid = str(row["id"])
        cls = row["cls"]
        ab = by_cls_mode[(cls, "abox")][rid]
        vb = by_cls_mode[(cls, "vocab")][rid]
        if ab["question"] != row["question"] or vb["question"] != row["question"]:
            raise ValueError(f"Decoded alignment mismatch for {split}/{cls}/{rid}")

        ab_beams = ab.get("beams") or []
        vb_beams = vb.get("beams") or []
        top_ab = ab_beams[0] if ab_beams else {}
        top_vb = vb_beams[0] if vb_beams else {}

        ab_renorm = float(top_ab.get("renorm_score", -10.0))
        ab_raw = float(top_ab.get("raw_logprob", -50.0))
        vb_raw = float(top_vb.get("raw_logprob", -50.0))

        scores = [float(b.get("renorm_score", -10.0)) for b in ab_beams]
        if len(scores) >= 2:
            margin = scores[0] - scores[1]
            s_arr = np.asarray(scores, dtype=np.float64)
            s_arr -= s_arr.max()
            probs = np.exp(s_arr)
            probs /= probs.sum()
            entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        else:
            margin = 0.0
            entropy = 0.0

        feats["neg_abox_renorm"].append(round(-ab_renorm, 6))
        feats["neg_abox_raw_lp"].append(round(-ab_raw, 6))
        feats["abox_beam_entropy"].append(round(entropy, 6))
        feats["neg_abox_margin"].append(round(-margin, 6))
        feats["neg_vocab_raw_lp"].append(round(-vb_raw, 6))
        feats["pass_raw_lp_diff"].append(round((-ab_raw) - (-vb_raw), 6))
        feats["abox_max_tax"].append(float(row.get("abox_max_masking_tax", 0.0)))
        feats["abox_neg_log_surv"].append(-float(row.get("abox_sum_log_survival", 0.0)))

    return feats


def _norm_tokens(text: str) -> list[str]:
    return [t for t in text.lower().strip().split() if t]


def _bleu_dist(ref: str, hyp: str, smooth_fn) -> float:
    r_toks = _norm_tokens(ref)
    h_toks = _norm_tokens(hyp)
    if not r_toks or not h_toks:
        return 1.0
    bleu = float(sentence_bleu([r_toks], h_toks, smoothing_function=smooth_fn))
    return round(max(0.0, min(1.0, 1.0 - bleu)), 6)


def _rouge_l_dist(ref: str, hyp: str) -> float:
    a = _norm_tokens(ref)
    b = _norm_tokens(hyp)
    if not a or not b:
        return 1.0
    dp = [0] * (len(b) + 1)
    for tok_a in a:
        prev = 0
        for j, tok_b in enumerate(b, start=1):
            cur = dp[j]
            dp[j] = prev + 1 if tok_a == tok_b else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    prec = lcs / len(b)
    rec = lcs / len(a)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(max(0.0, min(1.0, 1.0 - f1)), 6)


def _compute_lexical_scores(rows: list[dict]) -> dict[str, list[float]]:
    smooth = SmoothingFunction().method1
    out: dict[str, list[float]] = {
        "tok_f1_abox": [],
        "tok_f1_vocab": [],
        "tok_f1_pass_sym": [],
        "bleu_abox": [],
        "bleu_vocab": [],
        "bleu_pass_dir": [],
        "rouge_abox": [],
        "rouge_vocab": [],
        "rouge_pass_dir": [],
    }
    for r in rows:
        q = r["question"]
        bt_v = r.get("backtranslation_vocab", "")
        bt_a = r.get("backtranslation_abox", "")
        # Token F1 distances: reuse cached vocab distance and recompute abox vs question cleanly.
        v_set = set(_norm_tokens(bt_v))
        a_set = set(_norm_tokens(bt_a))
        q_set = set(_norm_tokens(q))

        def _f1_dist(s1: set[str], s2: set[str]) -> float:
            if not s1 or not s2:
                return 1.0
            ov = len(s1 & s2)
            if ov == 0:
                return 1.0
            p, rc = ov / len(s2), ov / len(s1)
            return round(1.0 - (2.0 * p * rc / (p + rc)), 6)

        tf_v = _f1_dist(q_set, v_set)
        tf_a = _f1_dist(q_set, a_set)
        out["tok_f1_vocab"].append(tf_v)
        out["tok_f1_abox"].append(tf_a)
        out["tok_f1_pass_sym"].append(float(r.get("pass_token_f1_dist", _f1_dist(v_set, a_set))))

        bl_v = _bleu_dist(q, bt_v, smooth)
        bl_a = _bleu_dist(q, bt_a, smooth)
        bl_va = 0.5 * (_bleu_dist(bt_v, bt_a, smooth) + _bleu_dist(bt_a, bt_v, smooth))
        out["bleu_vocab"].append(bl_v)
        out["bleu_abox"].append(bl_a)
        out["bleu_pass_dir"].append(round(bl_va + max(0.0, bl_a - bl_v), 6))

        rg_v = _rouge_l_dist(q, bt_v)
        rg_a = _rouge_l_dist(q, bt_a)
        rg_va = _rouge_l_dist(bt_v, bt_a)
        out["rouge_vocab"].append(rg_v)
        out["rouge_abox"].append(rg_a)
        out["rouge_pass_dir"].append(round(rg_va + max(0.0, rg_a - rg_v), 6))

    return out


def _compute_sbert_scores(all_rows: list[dict], model_name: str, prefix: str) -> dict[str, list[float]]:
    t0 = time.perf_counter()
    unique_texts = sorted(
        {
            t
            for r in all_rows
            for t in (r["question"], r.get("backtranslation_vocab", ""), r.get("backtranslation_abox", ""))
        }
    )
    print(f"  [SBERT {model_name}] Encoding {len(unique_texts)} unique strings...", flush=True)
    model = SentenceTransformer(model_name, device="cpu")
    embs = model.encode(unique_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    idx_map = {t: i for i, t in enumerate(unique_texts)}

    out: dict[str, list[float]] = {
        f"{prefix}_vocab": [],
        f"{prefix}_abox": [],
        f"{prefix}_pass_dir": [],
    }
    for r in all_rows:
        eq = embs[idx_map[r["question"]]]
        ev = embs[idx_map[r.get("backtranslation_vocab", "")]]
        ea = embs[idx_map[r.get("backtranslation_abox", "")]]
        d_qv = float(1.0 - np.dot(eq, ev))
        d_qa = float(1.0 - np.dot(eq, ea))
        d_va = float(1.0 - np.dot(ev, ea))
        out[f"{prefix}_vocab"].append(round(d_qv, 6))
        out[f"{prefix}_abox"].append(round(d_qa, 6))
        out[f"{prefix}_pass_dir"].append(round(d_va + max(0.0, d_qa - d_qv), 6))
    print(f"  [SBERT {model_name}] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
    return out


def _batched_cross_encoder_probs(
    pairs: list[tuple[str, str]],
    model_name: str,
    batch_size: int = 64,
    max_length: int = 96,
) -> tuple[np.ndarray, dict[int, str], int]:
    """Run CPU sequence classification over deduplicated text pairs."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    probs_all: list[np.ndarray] = []
    num_labels = int(model.config.num_labels)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}

    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            enc = tokenizer(
                [p[0] for p in chunk],
                [p[1] for p in chunk],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            if num_labels == 1:
                pr = torch.sigmoid(logits).cpu().numpy()
            else:
                pr = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_all.append(pr)
    return np.vstack(probs_all), id2label, num_labels


def _compute_quora_scores(all_rows: list[dict]) -> dict[str, list[float]]:
    t0 = time.perf_counter()
    model_name = "cross-encoder/quora-roberta-base"
    unique_pairs = sorted(
        {
            p
            for r in all_rows
            for p in (
                (r["question"], r.get("backtranslation_vocab", "")),
                (r["question"], r.get("backtranslation_abox", "")),
                (r.get("backtranslation_vocab", ""), r.get("backtranslation_abox", "")),
            )
        }
    )
    print(f"  [Quora Cross-Encoder] Scoring {len(unique_pairs)} unique pairs...", flush=True)
    probs, id2label, num_labels = _batched_cross_encoder_probs(unique_pairs, model_name)
    if num_labels == 1:
        p_para = probs[:, 0]
    else:
        pos_idx = next((idx for idx, lbl in id2label.items() if "dup" in lbl.lower() or "para" in lbl.lower()), 1)
        p_para = probs[:, pos_idx]
    pair_dist = {pair: float(1.0 - p) for pair, p in zip(unique_pairs, p_para)}

    out: dict[str, list[float]] = {"quora_vocab": [], "quora_abox": [], "quora_pass_dir": []}
    for r in all_rows:
        q = r["question"]
        v = r.get("backtranslation_vocab", "")
        a = r.get("backtranslation_abox", "")
        d_qv = pair_dist[(q, v)]
        d_qa = pair_dist[(q, a)]
        d_va = pair_dist[(v, a)]
        out["quora_vocab"].append(round(d_qv, 6))
        out["quora_abox"].append(round(d_qa, 6))
        out["quora_pass_dir"].append(round(d_va + max(0.0, d_qa - d_qv), 6))
    print(f"  [Quora Cross-Encoder] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
    return out


def _compute_deberta_nli_scores(all_rows: list[dict]) -> dict[str, list[float]]:
    t0 = time.perf_counter()
    model_name = "cross-encoder/nli-deberta-v3-small"
    unique_pairs = sorted(
        {
            p
            for r in all_rows
            for q, v, a in [(r["question"], r.get("backtranslation_vocab", ""), r.get("backtranslation_abox", ""))]
            for p in ((q, v), (v, q), (q, a), (a, q), (v, a), (a, v))
        }
    )
    print(f"  [DeBERTa-v3 NLI] Scoring {len(unique_pairs)} directed pairs...", flush=True)
    probs, id2label, _ = _batched_cross_encoder_probs(unique_pairs, model_name)
    ent_idx = next(idx for idx, lbl in id2label.items() if "entail" in lbl.lower())
    con_idx = next(idx for idx, lbl in id2label.items() if "contradict" in lbl.lower())
    print(f"    id2label={id2label} -> entail={ent_idx}, contradict={con_idx}", flush=True)

    ent_map = {pair: float(pr[ent_idx]) for pair, pr in zip(unique_pairs, probs)}
    con_map = {pair: float(pr[con_idx]) for pair, pr in zip(unique_pairs, probs)}

    out: dict[str, list[float]] = {
        "nli_nonent_vocab": [],
        "nli_nonent_abox": [],
        "nli_nonent_pass_dir": [],
        "nli_contra_vocab": [],
        "nli_contra_abox": [],
        "nli_contra_pass_dir": [],
    }
    for r in all_rows:
        q = r["question"]
        v = r.get("backtranslation_vocab", "")
        a = r.get("backtranslation_abox", "")

        ne_qv = 1.0 - min(ent_map[(q, v)], ent_map[(v, q)])
        ne_qa = 1.0 - min(ent_map[(q, a)], ent_map[(a, q)])
        ne_va = 1.0 - min(ent_map[(v, a)], ent_map[(a, v)])
        out["nli_nonent_vocab"].append(round(ne_qv, 6))
        out["nli_nonent_abox"].append(round(ne_qa, 6))
        out["nli_nonent_pass_dir"].append(round(ne_va + max(0.0, ne_qa - ne_qv), 6))

        co_qv = max(con_map[(q, v)], con_map[(v, q)])
        co_qa = max(con_map[(q, a)], con_map[(a, q)])
        co_va = max(con_map[(v, a)], con_map[(a, v)])
        out["nli_contra_vocab"].append(round(co_qv, 6))
        out["nli_contra_abox"].append(round(co_qa, 6))
        out["nli_contra_pass_dir"].append(round(co_va + max(0.0, co_qa - co_qv), 6))

    print(f"  [DeBERTa-v3 NLI] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
    return out


def _single_pass_aurocs(rows: list[dict], scores: list[float]) -> dict[str, float]:
    oov_pairs = [(1 if r["gold_status"] == "OOV_VOCAB" else 0, s) for r, s in zip(rows, scores) if r["gold_status"] in ("ANSWERABLE", "OOV_VOCAB")]
    ed_pairs = [(1 if r["gold_status"] == "KG_INCOMPLETE" else 0, s) for r, s in zip(rows, scores) if r["gold_status"] in ("ANSWERABLE", "KG_INCOMPLETE")]
    all_lbl = [0 if r["gold_status"] == "ANSWERABLE" else 1 for r in rows]
    return {
        "oov_auroc": round(float(compute_auroc([y for y, _ in oov_pairs], [s for _, s in oov_pairs])), 4),
        "ed_auroc": round(float(compute_auroc([y for y, _ in ed_pairs], [s for _, s in ed_pairs])), 4),
        "all_unans_auroc": round(float(compute_auroc(all_lbl, scores)), 4),
    }


def _two_pass_aurocs(dev_rows: list[dict], test_rows: list[dict], d_p1: list[float], t_p1: list[float], d_p2: list[float], t_p2: list[float]) -> dict[str, float]:
    oov_pairs = [(1 if r["gold_status"] == "OOV_VOCAB" else 0, s) for r, s in zip(test_rows, t_p1) if r["gold_status"] in ("ANSWERABLE", "OOV_VOCAB")]
    ed_pairs = [(1 if r["gold_status"] == "KG_INCOMPLETE" else 0, s) for r, s in zip(test_rows, t_p2) if r["gold_status"] in ("ANSWERABLE", "KG_INCOMPLETE")]

    d1, d2 = np.asarray(d_p1, dtype=np.float64), np.asarray(d_p2, dtype=np.float64)
    t1, t2 = np.asarray(t_p1, dtype=np.float64), np.asarray(t_p2, dtype=np.float64)
    z1 = (t1 - float(d1.mean())) / max(float(d1.std()), 1e-6)
    z2 = (t2 - float(d2.mean())) / max(float(d2.std()), 1e-6)
    joint_score = np.maximum(z1, z2).tolist()
    all_lbl = [0 if r["gold_status"] == "ANSWERABLE" else 1 for r in test_rows]
    return {
        "oov_auroc": round(float(compute_auroc([y for y, _ in oov_pairs], [s for _, s in oov_pairs])), 4),
        "ed_auroc": round(float(compute_auroc([y for y, _ in ed_pairs], [s for _, s in ed_pairs])), 4),
        "all_unans_auroc": round(float(compute_auroc(all_lbl, joint_score)), 4),
    }


def _evaluate_single_pass(
    label: str,
    family: str,
    dev_rows: list[dict],
    test_rows: list[dict],
    d_sc: list[float],
    t_sc: list[float],
) -> dict:
    uniq = sorted(set(d_sc))
    mids = [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)]
    taus = [uniq[0] - 1e-6] + mids + [uniq[-1] + 1e-6]
    zeros_d = [0.0] * len(dev_rows)
    zeros_t = [0.0] * len(test_rows)
    dc = [_eval_2d_cell(dev_rows, zeros_d, d_sc, 1e12, tau) for tau in taus]
    tc = [_eval_2d_cell(test_rows, zeros_t, t_sc, 1e12, tau) for tau in taus]
    ops = _pick_dev_operating_points(dc, tc)
    aurocs = _single_pass_aurocs(test_rows, t_sc)
    return {
        "label": label,
        "family": family,
        "mode": "Single-Pass (Hard ABox)",
        "intent_preservation_qm": 0.0,
        **aurocs,
        "balanced": ops["balanced"],
        "low_fp": ops["low_fp"],
    }


def _evaluate_two_pass(
    label: str,
    family: str,
    dev_rows: list[dict],
    test_rows: list[dict],
    d_p1: list[float],
    t_p1: list[float],
    d_p2: list[float],
    t_p2: list[float],
) -> dict:
    qs = [0.50, 0.60, 0.65, 0.70, 0.74, 0.78, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.975, 0.985, 0.992, 0.997]
    g1 = sorted({float(np.quantile(d_p1, q)) for q in qs}) + [1e12]
    g2 = sorted({float(np.quantile(d_p2, q)) for q in qs}) + [1e12]
    dc = [_eval_2d_cell(dev_rows, d_p1, d_p2, tau1, tau2) for tau1 in g1 for tau2 in g2]
    tc = [_eval_2d_cell(test_rows, t_p1, t_p2, tau1, tau2) for tau1 in g1 for tau2 in g2]
    ops = _pick_dev_operating_points(dc, tc)
    aurocs = _two_pass_aurocs(dev_rows, test_rows, d_p1, t_p1, d_p2, t_p2)
    return {
        "label": label,
        "family": family,
        "mode": "Two-Pass (Intent-Preserving)",
        "intent_preservation_qm": 0.4133,
        **aurocs,
        "balanced": ops["balanced"],
        "low_fp": ops["low_fp"],
    }


def _plot_comparison(results: list[dict], no_gate_mixed: float, out_stem: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    selected_labels = [
        "Neg ABox Renorm Score (EHRSQL-style)",
        "Neg ABox Raw Log-Prob",
        "1 - Token F1 (Two-Pass)",
        "1 - BLEU-4 (Two-Pass Directional)",
        "1 - ROUGE-L (Two-Pass Directional)",
        "SBERT MiniLM-L6-v2 (Two-Pass Dir.)",
        "SBERT MPNet-base-v2 (Two-Pass Dir.)",
        "QQP Cross-Encoder (Single-Pass ABox)",
        "QQP Cross-Encoder (Two-Pass Dir.)",
        "DeBERTa-v3 NLI Non-Entail (Single-Pass)",
        "DeBERTa-v3 NLI Non-Entail (Two-Pass Dir.)",
        "Single-Pass Hard ABox PPL (Ours)",
        "Un-adapted Base PPL (Two-Pass Ablation)",
        "Two-Pass Symmetric PPL (Ours)",
        "Two-Pass Directional Drift PPL (Ours)",
        "Two-Pass Vocab Penalty + Dir. PPL (Ours)",
    ]
    by_lbl = {r["label"]: r for r in results}
    rows = [by_lbl[lbl] for lbl in selected_labels]

    palette = {
        "Forward Uncertainty": "#94A3B8",
        "Lexical BT": "#64748B",
        "Dense Embedding (SBERT)": "#3B82F6",
        "Cross-Encoder / NLI": "#0284C7",
        "Ours (Single-Pass / Ablation)": "#FB7185",
        "Ours (Two-Pass Switchable-LoRA)": "#DC2626",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 7.2), dpi=300, sharey=True)
    fig.patch.set_facecolor("#FFFFFF")
    y_pos = np.arange(len(rows))
    colors = [palette[r["family"]] for r in rows]

    aurocs = [r["all_unans_auroc"] for r in rows]
    mixed_f1s = [r["balanced"]["full_test_f1"] for r in rows]

    bars1 = ax1.barh(y_pos, aurocs, color=colors, height=0.68, edgecolor="none")
    bars2 = ax2.barh(y_pos, mixed_f1s, color=colors, height=0.68, edgecolor="none")

    for bar, val in zip(bars1, aurocs):
        ax1.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left", fontsize=8.3, color="#1E293B")
    for bar, val in zip(bars2, mixed_f1s):
        ax2.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left", fontsize=8.3, color="#1E293B")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["label"] for r in rows], fontsize=9.2, color="#0F172A")
    ax1.invert_yaxis()
    ax1.set_xlim(0.40, 1.00)
    ax1.axvline(0.50, color="#CBD5E1", linestyle=":", linewidth=1.2)
    ax1.set_xlabel("Test AUROC (Unanswerable = Positive, higher = better)", fontsize=9.8, fontweight="semibold")
    ax1.set_title("Unanswerable Separation (AUROC)", fontsize=11.5, fontweight="bold", pad=10)

    ax2.set_xlim(0.35, 0.80)
    ax2.axvline(no_gate_mixed, color="#334155", linestyle="--", linewidth=1.4, label=f"No-Gate Hard ABox ({no_gate_mixed:.4f})")
    ax2.set_xlabel("Mixed Test F1 (n = 1,216, dev-tuned Balanced, higher = better)", fontsize=9.8, fontweight="semibold")
    ax2.set_title("End-to-End Mixed Test F1 (Zero Repeated Queries)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=8.5)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    legend_handles = [Patch(facecolor=c, label=name) for name, c in palette.items()]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Phase 5 Local Baselines vs. Switchable-LoRA Conditional Perplexity (Non-Overlapping Test n = 1,216)",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, default=Path("results/phase3_full"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/phase5_baselines"))
    ap.add_argument("--chart-stem", type=Path, default=Path("results/phase3_full/plots/paper/phase5_baseline_comparison"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "phase5_baseline_scores_cache.json"
    cache: dict[str, dict[str, list[float]]] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if (cache_path.exists() and not args.overwrite) else {}
    )

    dev_all = json.loads((args.in_dir / "dev_features.json").read_text(encoding="utf-8"))
    test_all = json.loads((args.in_dir / "test_features.json").read_text(encoding="utf-8"))
    all_rows = dev_all + test_all
    n_dev_all = len(dev_all)

    def _split_disjoint(vec_all: list[float]) -> tuple[list[float], list[float]]:
        d_raw = vec_all[:n_dev_all]
        t_raw = vec_all[n_dev_all:]
        ed_dev_ids = {str(r["id"]).replace("_edge", "") for r in dev_all if r["gold_status"] == "KG_INCOMPLETE"}
        ed_test_ids = {str(r["id"]).replace("_edge", "") for r in test_all if r["gold_status"] == "KG_INCOMPLETE"}
        d_out = [v for r, v in zip(dev_all, d_raw) if not (r["gold_status"] == "ANSWERABLE" and str(r["id"]) in ed_dev_ids)]
        t_out = [v for r, v in zip(test_all, t_raw) if not (r["gold_status"] == "ANSWERABLE" and str(r["id"]) in ed_test_ids)]
        return d_out, t_out

    if "beams" not in cache:
        b_dev = _load_beam_features(dev_all, args.in_dir / "decoded", "dev")
        b_test = _load_beam_features(test_all, args.in_dir / "decoded", "test")
        cache["beams"] = {k: b_dev[k] + b_test[k] for k in b_dev}
        _atomic_write_json(cache_path, cache)

    if "lexical" not in cache:
        cache["lexical"] = _compute_lexical_scores(all_rows)
        _atomic_write_json(cache_path, cache)

    if "sbert_minilm" not in cache:
        cache["sbert_minilm"] = _compute_sbert_scores(all_rows, "sentence-transformers/all-MiniLM-L6-v2", "minilm")
        _atomic_write_json(cache_path, cache)

    if "sbert_mpnet" not in cache:
        cache["sbert_mpnet"] = _compute_sbert_scores(all_rows, "sentence-transformers/all-mpnet-base-v2", "mpnet")
        _atomic_write_json(cache_path, cache)

    if "ce_quora" not in cache:
        cache["ce_quora"] = _compute_quora_scores(all_rows)
        _atomic_write_json(cache_path, cache)

    if "ce_deberta_nli" not in cache:
        cache["ce_deberta_nli"] = _compute_deberta_nli_scores(all_rows)
        _atomic_write_json(cache_path, cache)

    # Flatten cache vectors into lookup dictionary.
    vecs: dict[str, list[float]] = {}
    for grp in cache.values():
        vecs.update(grp)

    dev_d = _filter_disjoint(dev_all)
    test_d = _filter_disjoint(test_all)

    # Add existing cached PPL and constraint features cleanly.
    vecs["ppl_vocab"] = [float(r["ppl_fwd"]) for r in all_rows]
    vecs["ppl_abox"] = [float(r["abox_ppl_fwd"]) for r in all_rows]
    vecs["ppl_pass_sym"] = [float(r["pass_ppl_sym_max"]) for r in all_rows]
    vecs["ppl_pass_dir"] = [
        float(r["pass_ppl_sym_max"]) + max(0.0, float(r["abox_ppl_fwd"]) - float(r["ppl_fwd"]))
        for r in all_rows
    ]
    vecs["unad_ppl_vocab"] = [float(r["unadapted_ppl_fwd"]) for r in all_rows]
    vecs["unad_ppl_pass"] = [float(r["unadapted_pass_ppl_sym_max"]) for r in all_rows]

    results: list[dict] = []

    single_specs = [
        ("Neg ABox Renorm Score (EHRSQL-style)", "Forward Uncertainty", "neg_abox_renorm"),
        ("Neg ABox Raw Log-Prob", "Forward Uncertainty", "neg_abox_raw_lp"),
        ("ABox Beam Score Entropy", "Forward Uncertainty", "abox_beam_entropy"),
        ("Neg ABox Top1-Top2 Margin", "Forward Uncertainty", "neg_abox_margin"),
        ("ABox Max Constraint Penalty", "Forward Uncertainty", "abox_max_tax"),
        ("ABox Neg Log Survival", "Forward Uncertainty", "abox_neg_log_surv"),
        ("1 - Token F1 (Single-Pass ABox)", "Lexical BT", "tok_f1_abox"),
        ("1 - BLEU-4 (Single-Pass ABox)", "Lexical BT", "bleu_abox"),
        ("1 - ROUGE-L (Single-Pass ABox)", "Lexical BT", "rouge_abox"),
        ("SBERT MiniLM-L6-v2 (Single-Pass ABox)", "Dense Embedding (SBERT)", "minilm_abox"),
        ("SBERT MPNet-base-v2 (Single-Pass ABox)", "Dense Embedding (SBERT)", "mpnet_abox"),
        ("QQP Cross-Encoder (Single-Pass ABox)", "Cross-Encoder / NLI", "quora_abox"),
        ("DeBERTa-v3 NLI Non-Entail (Single-Pass)", "Cross-Encoder / NLI", "nli_nonent_abox"),
        ("DeBERTa-v3 NLI Contradict (Single-Pass)", "Cross-Encoder / NLI", "nli_contra_abox"),
        ("Single-Pass Hard ABox PPL (Ours)", "Ours (Single-Pass / Ablation)", "ppl_abox"),
    ]
    for lbl, fam, key in single_specs:
        d_v, t_v = _split_disjoint(vecs[key])
        results.append(_evaluate_single_pass(lbl, fam, dev_d, test_d, d_v, t_v))

    two_pass_specs = [
        ("Two-Pass Forward Raw Log-Prob", "Forward Uncertainty", "neg_vocab_raw_lp", "pass_raw_lp_diff"),
        ("1 - Token F1 (Two-Pass)", "Lexical BT", "tok_f1_vocab", "tok_f1_pass_sym"),
        ("1 - BLEU-4 (Two-Pass Directional)", "Lexical BT", "bleu_vocab", "bleu_pass_dir"),
        ("1 - ROUGE-L (Two-Pass Directional)", "Lexical BT", "rouge_vocab", "rouge_pass_dir"),
        ("SBERT MiniLM-L6-v2 (Two-Pass Dir.)", "Dense Embedding (SBERT)", "minilm_vocab", "minilm_pass_dir"),
        ("SBERT MPNet-base-v2 (Two-Pass Dir.)", "Dense Embedding (SBERT)", "mpnet_vocab", "mpnet_pass_dir"),
        ("QQP Cross-Encoder (Two-Pass Dir.)", "Cross-Encoder / NLI", "quora_vocab", "quora_pass_dir"),
        ("DeBERTa-v3 NLI Non-Entail (Two-Pass Dir.)", "Cross-Encoder / NLI", "nli_nonent_vocab", "nli_nonent_pass_dir"),
        ("DeBERTa-v3 NLI Contradict (Two-Pass Dir.)", "Cross-Encoder / NLI", "nli_contra_vocab", "nli_contra_pass_dir"),
        ("Un-adapted Base PPL (Two-Pass Ablation)", "Ours (Single-Pass / Ablation)", "unad_ppl_vocab", "unad_ppl_pass"),
        ("Two-Pass Symmetric PPL (Ours)", "Ours (Two-Pass Switchable-LoRA)", "ppl_vocab", "ppl_pass_sym"),
        ("Two-Pass Directional Drift PPL (Ours)", "Ours (Two-Pass Switchable-LoRA)", "ppl_vocab", "ppl_pass_dir"),
    ]
    for lbl, fam, k1, k2 in two_pass_specs:
        d1, t1 = _split_disjoint(vecs[k1])
        d2, t2 = _split_disjoint(vecs[k2])
        results.append(_evaluate_two_pass(lbl, fam, dev_d, test_d, d1, t1, d2, t2))

    # Add Vocab Constraint Penalty + Directional PPL fitted strictly on disjoint dev.
    d_z, t_z = _fit_zscore_oov(dev_d, test_d)
    d_dir, t_dir = _split_disjoint(vecs["ppl_pass_dir"])
    results.append(
        _evaluate_two_pass(
            "Two-Pass Vocab Penalty + Dir. PPL (Ours)",
            "Ours (Two-Pass Switchable-LoRA)",
            dev_d,
            test_d,
            d_z,
            t_z,
            d_dir,
            t_dir,
        )
    )

    n_ans = sum(1 for r in test_d if r["gold_status"] == "ANSWERABLE")
    no_gate_ans = sum(float(r.get("fuseki_fne_f1", 0.0)) for r in test_d if r["gold_status"] == "ANSWERABLE") / n_ans
    no_gate_mixed = sum(float(r.get("fuseki_fne_f1", 0.0)) for r in test_d if r["gold_status"] == "ANSWERABLE") / len(test_d)

    summary = {
        "split": {"dev_n": len(dev_d), "test_n": len(test_d), "test_ans": n_ans, "test_unans": len(test_d) - n_ans},
        "no_gate": {"ans_qald_f1": round(no_gate_ans, 4), "mixed_f1": round(no_gate_mixed, 4)},
        "methods": results,
    }
    _atomic_write_json(args.out_dir / "phase5_summary.json", summary)

    lines = [
        "# Phase 5 Local Baseline Comparison (Non-Overlapping Test n = 1,216)",
        "",
        f"- **No-Gate Hard ABox Reference:** Answerable F1 = `{no_gate_ans:.4f}` (`n = 700`), Mixed F1 = `{no_gate_mixed:.4f}` (`n = 1,216`).",
        "",
        "| Method | Family | OOV AUROC | ED AUROC | All Unans AUROC | Bal. Mixed F1 | Bal. Unans F1 | Bal. Ans F1 | Low-FP Ans F1 | Low-FP Mixed F1 | Intent Pres. QM |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        b, lfp = r["balanced"], r["low_fp"]
        lines.append(
            f"| {r['label']} | {r['family']} | {r['oov_auroc']:.4f} | {r['ed_auroc']:.4f} | {r['all_unans_auroc']:.4f} | "
            f"{b['full_test_f1']:.4f} | {b['unans_f1']:.4f} | {b['ans_qald_f1_fne']:.4f} | "
            f"{lfp['ans_qald_f1_fne']:.4f} | {lfp['full_test_f1']:.4f} | {r['intent_preservation_qm']:.4f} |"
        )
    (args.out_dir / "phase5_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _plot_comparison(results, no_gate_mixed, args.chart_stem)

    print("=== Phase 5 Local Baselines (Non-Overlapping Test n=1,216: 700 ANS + 300 ED + 216 OOV) ===", flush=True)
    for r in results:
        b, lfp = r["balanced"], r["low_fp"]
        print(
            f"  {r['label']:43s} | OOV={r['oov_auroc']:.4f} ED={r['ed_auroc']:.4f} ALL={r['all_unans_auroc']:.4f} "
            f"| Bal(Mix={b['full_test_f1']:.4f}, Unans={b['unans_f1']:.4f}, Ans={b['ans_qald_f1_fne']:.4f}, FP={b['fp']}, FN={b['fn']}) "
            f"| LowFP(Ans={lfp['ans_qald_f1_fne']:.4f}, Mix={lfp['full_test_f1']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
