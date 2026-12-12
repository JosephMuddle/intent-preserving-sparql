"""Pass 2 directional drift refinement, 2D perplexity FP/FN grid, Pareto frontiers, and plots.

Reads cached `results/phase3_full/dev_features.json` (`572` rows) and
`results/phase3_full/test_features.json` (`1,516` rows) without re-decoding or stripping
parentheses, computes exact False Positive / False Negative counts and Pareto frontiers,
and renders publication-ready PNG heatmaps and Pareto plots under `results/phase3_full/plots/`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.constrained_decode import _atomic_write_json
from src.reverse_surprisal import compute_auroc
from src.two_pass_pipeline import _binary_metrics, _compute_auprc


def _fit_zscore_oov(dev_rows: list[dict], test_rows: list[dict]) -> tuple[list[float], list[float]]:
    """Compute strictly dev-standardized `vocab_zscore_tax_ppl` vectors."""
    comps = [
        lambda r: float(r.get("vocab_max_masking_tax", 0.0)),
        lambda r: math.log1p(float(r.get("ppl_fwd", 1.0))),
        lambda r: -float(r.get("vocab_sum_log_survival", 0.0)),
    ]
    dev_z = np.zeros(len(dev_rows), dtype=np.float64)
    test_z = np.zeros(len(test_rows), dtype=np.float64)
    for fn in comps:
        d = np.asarray([fn(r) for r in dev_rows], dtype=np.float64)
        t = np.asarray([fn(r) for r in test_rows], dtype=np.float64)
        mu = float(d.mean())
        sd = max(float(d.std()), 1e-6)
        dev_z += (d - mu) / sd
        test_z += (t - mu) / sd
    return dev_z.tolist(), test_z.tolist()


def _pass2_formulas() -> dict[str, callable]:
    return {
        "pass_ppl_sym_max": lambda r: float(r["pass_ppl_sym_max"]),
        "pass_ppl_directional": lambda r: float(r["pass_ppl_sym_max"]) + max(0.0, float(r["abox_ppl_fwd"]) - float(r["ppl_fwd"])),
        "pass_ppl_directional_sym": lambda r: float(r["pass_ppl_sym_max"]) + max(0.0, float(r["abox_ppl_sym_max"]) - float(r["ppl_sym_max"])),
        "pass_ppl_gated_worse": lambda r: float(r["pass_ppl_sym_max"]) * (1.0 if float(r["abox_ppl_fwd"]) > float(r["ppl_fwd"]) else 0.5),
        "combined_abox": lambda r: float(r["abox_max_masking_tax"]) + math.log1p(float(r["pass_ppl_sym_max"])),
        "pass_token_f1_dist": lambda r: float(r["pass_token_f1_dist"]),
    }


def _tune_dev_pass2_cutoffs(dev_ae: list[dict], d_scores: list[float]) -> dict[str, float]:
    """Select dev cutoffs for `best_f1`, `<=10% dev ANS FP`, and `<=5% dev ANS FP`."""
    uniq = sorted(set(d_scores))
    mids = [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)]
    taus = [uniq[0] - 1e-6] + mids + [uniq[-1] + 1e-6]
    gold = [r["gold_status"] == "KG_INCOMPLETE" for r in dev_ae]
    ans_idx = [i for i, r in enumerate(dev_ae) if r["gold_status"] == "ANSWERABLE"]
    n_ans = max(len(ans_idx), 1)

    best_f1_key = (-1.0, -1.0)
    tau_f1 = taus[len(taus) // 2]
    best_10_key = (-1.0, -1.0)
    tau_10 = taus[-1]
    best_05_key = (-1.0, -1.0)
    tau_05 = taus[-1]

    for tau in taus:
        preds = [s > tau for s in d_scores]
        bm = _binary_metrics(preds, gold)
        fp_rate = sum(1 for i in ans_idx if preds[i]) / n_ans
        if (bm["f1"], -fp_rate) > best_f1_key:
            best_f1_key = (bm["f1"], -fp_rate)
            tau_f1 = tau
        if fp_rate <= 0.10 and (bm["recall"], bm["f1"]) > best_10_key:
            best_10_key = (bm["recall"], bm["f1"])
            tau_10 = tau
        if fp_rate <= 0.05 and (bm["recall"], bm["f1"]) > best_05_key:
            best_05_key = (bm["recall"], bm["f1"])
            tau_05 = tau

    return {"best_f1": float(tau_f1), "fp10": float(tau_10), "fp5": float(tau_05)}


def _eval_pass2_candidates(dev_rows: list[dict], test_rows: list[dict]) -> dict[str, dict]:
    dev_ae = [r for r in dev_rows if r["gold_status"] in ("ANSWERABLE", "KG_INCOMPLETE")]
    test_ae = [r for r in test_rows if r["gold_status"] in ("ANSWERABLE", "KG_INCOMPLETE")]
    dev_lbl = [1 if r["gold_status"] == "KG_INCOMPLETE" else 0 for r in dev_ae]
    test_lbl = [1 if r["gold_status"] == "KG_INCOMPLETE" else 0 for r in test_ae]
    test_gold = [r["gold_status"] == "KG_INCOMPLETE" for r in test_ae]
    ans_idx = [i for i, r in enumerate(test_ae) if r["gold_status"] == "ANSWERABLE"]
    ed_idx = [i for i, r in enumerate(test_ae) if r["gold_status"] == "KG_INCOMPLETE"]
    n_ans = len(ans_idx)

    out: dict[str, dict] = {}
    for name, fn in _pass2_formulas().items():
        d_sc = [fn(r) for r in dev_ae]
        t_sc = [fn(r) for r in test_ae]
        taus = _tune_dev_pass2_cutoffs(dev_ae, d_sc)
        op_pts: dict[str, dict] = {}
        for op_name, tau in taus.items():
            preds = [s > tau for s in t_sc]
            bm = _binary_metrics(preds, test_gold)
            tn = sum(1 for i in ans_idx if not preds[i])
            fn_cnt = sum(1 for i in ed_idx if not preds[i])
            qald_fne = sum(float(test_ae[i].get("fuseki_fne_f1", 0.0)) for i in ans_idx if not preds[i]) / n_ans
            op_pts[op_name] = {
                "tau": round(tau, 4),
                "tp": bm["tp"],
                "fp": bm["fp"],
                "tn": tn,
                "fn": fn_cnt,
                "precision": bm["precision"],
                "recall": bm["recall"],
                "f1": bm["f1"],
                "ans_qald_f1_fne": round(qald_fne, 4),
            }
        out[name] = {
            "dev_auroc": round(float(compute_auroc(dev_lbl, d_sc)), 4),
            "test_auroc": round(float(compute_auroc(test_lbl, t_sc)), 4),
            "test_auprc": round(_compute_auprc(test_lbl, t_sc), 4),
            "operating_points": op_pts,
        }
    return out


def _single_pass_tables(test_rows: list[dict], pass2_fns: dict[str, callable]) -> dict:
    ans_rows = [r for r in test_rows if r["gold_status"] == "ANSWERABLE"]
    ed_rows = [r for r in test_rows if r["gold_status"] == "KG_INCOMPLETE"]
    oov_rows = [r for r in test_rows if r["gold_status"] == "OOV_VOCAB"]
    n_ans, n_ed, n_oov = len(ans_rows), len(ed_rows), len(oov_rows)

    p1_cutoffs = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30]
    p1_table: list[dict] = []
    for tau in p1_cutoffs:
        oov_tp = sum(1 for r in oov_rows if float(r["ppl_fwd"]) > tau)
        oov_fn = n_oov - oov_tp
        ans_fp = sum(1 for r in ans_rows if float(r["ppl_fwd"]) > tau)
        ans_tn = n_ans - ans_fp
        ed_fp = sum(1 for r in ed_rows if float(r["ppl_fwd"]) > tau)
        fp_tot = ans_fp + ed_fp
        prec = oov_tp / (oov_tp + fp_tot) if (oov_tp + fp_tot) > 0 else 0.0
        rec = oov_tp / n_oov
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        qald = sum(float(r.get("fuseki_fne_f1", 0.0)) for r in ans_rows if float(r["ppl_fwd"]) <= tau) / n_ans
        p1_table.append(
            {
                "cutoff": float(tau),
                "oov_tp": oov_tp,
                "oov_fn": oov_fn,
                "ans_fp": ans_fp,
                "ans_tn": ans_tn,
                "ed_fp": ed_fp,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "ans_qald_f1_fne": round(qald, 4),
            }
        )

    p2_cutoffs = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0]
    p2_tables: dict[str, list[dict]] = {}
    for p2_name in ("pass_ppl_sym_max", "pass_ppl_directional"):
        fn = pass2_fns[p2_name]
        rows_tbl: list[dict] = []
        for tau in p2_cutoffs:
            ed_tp = sum(1 for r in ed_rows if fn(r) > tau)
            ed_fn = n_ed - ed_tp
            ans_fp = sum(1 for r in ans_rows if fn(r) > tau)
            ans_tn = n_ans - ans_fp
            prec = ed_tp / (ed_tp + ans_fp) if (ed_tp + ans_fp) > 0 else 0.0
            rec = ed_tp / n_ed
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            qald = sum(float(r.get("fuseki_fne_f1", 0.0)) for r in ans_rows if fn(r) <= tau) / n_ans
            flagged = [r for r in ed_rows if fn(r) > tau]
            intent_qm = (sum(1 for r in flagged if r.get("vocab_mod_twins_qm")) / len(flagged)) if flagged else 0.0
            rows_tbl.append(
                {
                    "cutoff": float(tau),
                    "ed_tp": ed_tp,
                    "ed_fn": ed_fn,
                    "ans_fp": ans_fp,
                    "ans_tn": ans_tn,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "ans_qald_f1_fne": round(qald, 4),
                    "intent_qm": round(intent_qm, 4),
                }
            )
        p2_tables[p2_name] = rows_tbl

    return {"pass1_vocab_ppl_fwd": p1_table, **p2_tables}


def _eval_2d_cell(
    rows: list[dict],
    s1_vals: list[float],
    s2_vals: list[float],
    tau1: float,
    tau2: float,
) -> dict:
    """Evaluate exact FP/FN, QALD F1, Unanswerable F1, 3-Way Macro F1, and Intent QM for one cell."""
    fp = 0
    tn = 0
    fn = 0
    tp = 0
    fn_ed = 0
    fn_oov = 0
    qald_top1_sum = 0.0
    qald_fne_sum = 0.0
    n_ans = 0
    n_ed = 0
    n_oov = 0

    counts_3way = {c: {"tp": 0, "fp": 0, "fn": 0} for c in ("ANSWERABLE", "KG_INCOMPLETE", "OOV_VOCAB")}
    unans_tp_na_nk = [0, 0]  # [right_subclass, total_unans_tp]
    ed_ki_flagged = [0, 0]   # [vocab_mod_twins_qm, count]

    for r, s1, s2 in zip(rows, s1_vals, s2_vals):
        g = r["gold_status"]
        if s1 > tau1:
            pred = "OOV_VOCAB"
        elif s2 > tau2:
            pred = "KG_INCOMPLETE"
        else:
            pred = "ANSWERABLE"

        for c in counts_3way:
            if pred == c and g == c:
                counts_3way[c]["tp"] += 1
            elif pred == c and g != c:
                counts_3way[c]["fp"] += 1
            elif pred != c and g == c:
                counts_3way[c]["fn"] += 1

        if g == "ANSWERABLE":
            n_ans += 1
            if pred == "ANSWERABLE":
                tn += 1
                qald_top1_sum += float(r.get("fuseki_top1_f1", 0.0))
                qald_fne_sum += float(r.get("fuseki_fne_f1", 0.0))
            else:
                fp += 1
        else:
            if g == "KG_INCOMPLETE":
                n_ed += 1
            else:
                n_oov += 1
            if pred == "ANSWERABLE":
                fn += 1
                if g == "KG_INCOMPLETE":
                    fn_ed += 1
                else:
                    fn_oov += 1
            else:
                tp += 1
                unans_tp_na_nk[1] += 1
                if pred == g:
                    unans_tp_na_nk[0] += 1
                if g == "KG_INCOMPLETE" and pred == "KG_INCOMPLETE":
                    ed_ki_flagged[1] += 1
                    if r.get("vocab_mod_twins_qm"):
                        ed_ki_flagged[0] += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    unans_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    f1s_3 = []
    for c, d in counts_3way.items():
        p_c = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) > 0 else 0.0
        r_c = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) > 0 else 0.0
        f1s_3.append((2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0)

    ans_f1_raw = qald_fne_sum / max(n_ans, 1)
    full_f1_raw = (qald_fne_sum + tp) / max(n_ans + n_ed + n_oov, 1)
    avg_both_raw = 0.5 * (ans_f1_raw + full_f1_raw)

    return {
        "tau1": float(tau1),
        "tau2": float(tau2),
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tp": tp,
        "fn_ed": fn_ed,
        "fn_oov": fn_oov,
        "fp_rate": round(fp / max(n_ans, 1), 4),
        "fn_rate": round(fn / max(n_ed + n_oov, 1), 4),
        "ans_qald_f1_top1": round(qald_top1_sum / max(n_ans, 1), 4),
        "ans_qald_f1_fne": round(ans_f1_raw, 4),
        "full_test_f1": round(full_f1_raw, 4),
        "avg_both_f1": round(avg_both_raw, 4),
        "unans_precision": round(prec, 4),
        "unans_recall": round(rec, 4),
        "unans_f1": round(unans_f1, 4),
        "three_way_macro_f1": round(sum(f1s_3) / 3.0, 4),
        "na_vs_nk_acc": round(unans_tp_na_nk[0] / unans_tp_na_nk[1], 4) if unans_tp_na_nk[1] else 0.0,
        "ed_intent_qm": round(ed_ki_flagged[0] / ed_ki_flagged[1], 4) if ed_ki_flagged[1] else 0.0,
    }


def _pareto_min(cells: list[dict], x_key: str, y_key: str) -> list[dict]:
    """Return sorted non-dominated points minimizing both `x_key` and `y_key`."""
    front = []
    for c in cells:
        x, y = c[x_key], c[y_key]
        if not any(o[x_key] <= x and o[y_key] <= y and (o[x_key] < x or o[y_key] < y) for o in cells):
            front.append(c)
    seen = set()
    uniq = []
    for c in sorted(front, key=lambda r: (r[x_key], r[y_key])):
        k = (c[x_key], c[y_key])
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


def _pareto_max(cells: list[dict], x_key: str, y_key: str) -> list[dict]:
    """Return sorted non-dominated points maximizing both `x_key` and `y_key`."""
    front = []
    for c in cells:
        x, y = c[x_key], c[y_key]
        if not any(o[x_key] >= x and o[y_key] >= y and (o[x_key] > x or o[y_key] > y) for o in cells):
            front.append(c)
    seen = set()
    uniq = []
    for c in sorted(front, key=lambda r: (r[x_key], -r[y_key])):
        k = (c[x_key], c[y_key])
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


def _pick_dev_operating_points(dev_cells: list[dict], test_cells: list[dict]) -> dict[str, dict]:
    """Choose Low-FP, Balanced, and Low-FN cutoffs strictly on dev, return frozen test rows."""
    by_pair = {(c["tau1"], c["tau2"]): c for c in test_cells}
    # 1. Low False Positive (dev fp_rate <= 0.10, max unans_recall)
    low_fp_cands = [c for c in dev_cells if c["fp_rate"] <= 0.10]
    low_fp_dev = max(low_fp_cands or dev_cells, key=lambda c: (c["unans_recall"], c["ans_qald_f1_fne"], -c["fp"]))
    # 2. Balanced (max dev unans_f1, tie-break 3-way macro F1)
    bal_dev = max(dev_cells, key=lambda c: (c["unans_f1"], c["three_way_macro_f1"], c["ans_qald_f1_fne"]))
    # 3. Low False Negative (dev fn_rate <= 0.10 -> max ans_qald_f1_fne; else lowest fn_rate)
    low_fn_cands = [c for c in dev_cells if c["fn_rate"] <= 0.10]
    if low_fn_cands:
        low_fn_dev = max(low_fn_cands, key=lambda c: (c["ans_qald_f1_fne"], -c["fp"], c["unans_recall"]))
    else:
        low_fn_dev = min(dev_cells, key=lambda c: (c["fn_rate"], -c["ans_qald_f1_fne"], c["fp"]))

    return {
        "low_fp": {"dev": low_fp_dev, **by_pair[(low_fp_dev["tau1"], low_fp_dev["tau2"])]},
        "balanced": {"dev": bal_dev, **by_pair[(bal_dev["tau1"], bal_dev["tau2"])]},
        "low_fn": {"dev": low_fn_dev, **by_pair[(low_fn_dev["tau1"], low_fn_dev["tau2"])]},
    }


def _filter_disjoint(rows: list[dict]) -> list[dict]:
    """Keep a non-overlapping mixed split by dropping intact duplicates of edge-deleted queries."""
    ed_src = {str(r["id"]).replace("_edge", "") for r in rows if r["gold_status"] == "KG_INCOMPLETE"}
    return [r for r in rows if not (r["gold_status"] == "ANSWERABLE" and str(r["id"]) in ed_src)]


def _compute_grid_bundle(
    name: str,
    label: str,
    pass1_name: str,
    pass2_name: str,
    dev_rows: list[dict],
    test_rows: list[dict],
    d_s1: list[float],
    t_s1: list[float],
    d_s2: list[float],
    t_s2: list[float],
    tau1_grid: list[float],
    tau2_grid: list[float],
) -> dict:
    dev_cells: list[dict] = []
    test_cells: list[dict] = []
    matrix: list[list[dict]] = []

    for tau1 in tau1_grid:
        row_cells: list[dict] = []
        for tau2 in tau2_grid:
            dc = _eval_2d_cell(dev_rows, d_s1, d_s2, tau1, tau2)
            tc = _eval_2d_cell(test_rows, t_s1, t_s2, tau1, tau2)
            dev_cells.append(dc)
            test_cells.append(tc)
            row_cells.append(tc)
        matrix.append(row_cells)

    return {
        "name": name,
        "label": label,
        "pass1_signal": pass1_name,
        "pass2_signal": pass2_name,
        "tau1_grid": tau1_grid,
        "tau2_grid": tau2_grid,
        "cells": test_cells,
        "matrix": matrix,
        "pareto_fp_fn": _pareto_min(test_cells, "fp", "fn"),
        "pareto_f1": _pareto_max(test_cells, "ans_qald_f1_fne", "unans_f1"),
        "operating_points": _pick_dev_operating_points(dev_cells, test_cells),
    }


def _plot_pareto(
    bundles: list[dict],
    out_path: Path,
    n_ans: int = 700,
    n_unans: int = 516,
    no_gate_ans_f1: float = 0.7356,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    styles = [
        ("#4C78A8", "o", "--"),
        ("#E45756", "s", "-"),
        ("#54A24B", "D", "-"),
    ]

    for b, (color, marker, ls) in zip(bundles, styles):
        cells = b["cells"]
        ax1.scatter([c["fp"] for c in cells], [c["fn"] for c in cells], color=color, alpha=0.18, s=16)
        pf1 = b["pareto_fp_fn"]
        ax1.plot(
            [c["fp"] for c in pf1],
            [c["fn"] for c in pf1],
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=5,
            linewidth=2.0,
            label=b["label"],
        )

        ax2.scatter([c["ans_qald_f1_fne"] for c in cells], [c["unans_f1"] for c in cells], color=color, alpha=0.18, s=16)
        pf2 = b["pareto_f1"]
        ax2.plot(
            [c["ans_qald_f1_fne"] for c in pf2],
            [c["unans_f1"] for c in pf2],
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=5,
            linewidth=2.0,
            label=b["label"],
        )

    ax1.scatter([], [], color="#64748B", alpha=0.45, s=22, label="Other tested grid cutoffs (110 pairs)")

    # Annotate dev-selected points of interest with exact Pass 1 / Pass 2 cutoffs.
    dir_b = bundles[1]
    pen_b = bundles[2]
    offsets_1 = {"low_fp": (18, 18), "balanced": (-35, -34), "low_fn": (4, 34)}
    offsets_2 = {"low_fp": (-128, -42), "balanced": (-88, 18), "low_fn": (-42, -46)}
    names = {"low_fp": "Low FP", "balanced": "Balanced", "low_fn": "Low FN"}
    lbl_bbox = {"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "alpha": 0.92, "edgecolor": "#CBD5E1", "lw": 0.6}

    for key, tag in names.items():
        pt = dir_b["operating_points"][key]
        cutoff_str = f"P1={pt['tau1']:g}, P2={pt['tau2']:g}"
        ax1.scatter([pt["fp"]], [pt["fn"]], color="#111111", s=68, zorder=6)
        dx1, dy1 = offsets_1[key]
        ax1.annotate(
            f"{tag} ({cutoff_str})\nFP={pt['fp']}, FN={pt['fn']}",
            xy=(pt["fp"], pt["fn"]),
            xytext=(dx1, dy1),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            bbox=lbl_bbox,
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
            zorder=7,
        )
        ax2.scatter([pt["ans_qald_f1_fne"]], [pt["unans_f1"]], color="#111111", s=68, zorder=6)
        dx2, dy2 = offsets_2[key]
        ax2.annotate(
            f"{tag} ({cutoff_str})\n({pt['ans_qald_f1_fne']:.3f}, {pt['unans_f1']:.3f})",
            xy=(pt["ans_qald_f1_fne"], pt["unans_f1"]),
            xytext=(dx2, dy2),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            bbox=lbl_bbox,
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
            zorder=7,
        )

    # Annotate Constraint-Penalty Low-FN point showing lower false positives at matched FN.
    pen_low = pen_b["operating_points"]["low_fn"]
    pen_str = f"Pen+PPL={pen_low['tau1']:g}, P2={pen_low['tau2']:g}"
    ax1.scatter([pen_low["fp"]], [pen_low["fn"]], color="#15803D", marker="D", s=68, zorder=6)
    ax1.annotate(
        f"Low FN + Constraint Penalty\n({pen_str}) FP={pen_low['fp']}, FN={pen_low['fn']}",
        xy=(pen_low["fp"], pen_low["fn"]),
        xytext=(-48, 86),
        textcoords="offset points",
        fontsize=8.0,
        fontweight="bold",
        color="#14532D",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F0FDF4", "alpha": 0.94, "edgecolor": "#86EFAC", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#15803D", "lw": 0.9},
        zorder=7,
    )
    ax2.scatter([pen_low["ans_qald_f1_fne"]], [pen_low["unans_f1"]], color="#15803D", marker="D", s=68, zorder=6)
    ax2.annotate(
        f"Low FN + Constraint Penalty\n({pen_str}) ({pen_low['ans_qald_f1_fne']:.3f}, {pen_low['unans_f1']:.3f})",
        xy=(pen_low["ans_qald_f1_fne"], pen_low["unans_f1"]),
        xytext=(-132, 22),
        textcoords="offset points",
        fontsize=8.0,
        fontweight="bold",
        color="#14532D",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F0FDF4", "alpha": 0.94, "edgecolor": "#86EFAC", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#15803D", "lw": 0.9},
        zorder=7,
    )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", alpha=0.45)

    ax1.set_title("False Positives vs. False Negatives (Positive = Unanswerable)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel(f"False Positives: Answerable Flagged Unanswerable (of {n_ans:,}, lower = better)", fontsize=9.5)
    ax1.set_ylabel(f"False Negatives: Unanswerable Missed as Answerable (of {n_unans:,}, lower = better)", fontsize=9.5)
    ax1.set_xlim(-15, 415)
    ax1.set_ylim(-32, 545)
    ax1.legend(loc="upper right", fontsize=8.3)

    ax2.axvline(0.711, color="#888888", linestyle="--", linewidth=1.3, label="Published SPARKLE (~0.711 F1)")
    ax2.axvline(no_gate_ans_f1, color="#222222", linestyle=":", linewidth=1.5, label=f"Our Hard ABox No-Gate ({no_gate_ans_f1:.4f})")
    ax2.set_title("Answerable QALD-9 F1 vs. Unanswerable Detection F1", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel(f"Answerable Test Set QALD-9 Macro F1 (n = {n_ans:,}, higher = better)", fontsize=9.5)
    ax2.set_ylabel("Unanswerable Detection F1 (Positive = Unanswerable, higher = better)", fontsize=9.5)
    ax2.set_xlim(0.25, 0.77)
    ax2.set_ylim(0.15, 0.88)
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.suptitle(
        f"Unanswerability Detection Tradeoffs on Non-Overlapping Test Set (n = {n_ans + n_unans:,}; Positive = Unanswerable)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")

    paper_stem = out_path.parent / "paper" / "pareto_unanswerability"
    paper_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paper_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(paper_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _build_three_bundles(
    dev_rows: list[dict],
    test_rows: list[dict],
    p2_fns: dict[str, callable],
    p1_ppl_grid: list[float],
    p1_z_grid: list[float],
    p2_sym_grid: list[float],
    p2_dir_grid: list[float],
) -> list[dict]:
    d_z, t_z = _fit_zscore_oov(dev_rows, test_rows)
    d_p1_fwd = [float(r["ppl_fwd"]) for r in dev_rows]
    t_p1_fwd = [float(r["ppl_fwd"]) for r in test_rows]
    d_p2_sym = [p2_fns["pass_ppl_sym_max"](r) for r in dev_rows]
    t_p2_sym = [p2_fns["pass_ppl_sym_max"](r) for r in test_rows]
    d_p2_dir = [p2_fns["pass_ppl_directional"](r) for r in dev_rows]
    t_p2_dir = [p2_fns["pass_ppl_directional"](r) for r in test_rows]

    b_pure = _compute_grid_bundle(
        "pure_ppl",
        "Symmetric Perplexity (Pass 1 + Pass 2)",
        "vocab_ppl_fwd",
        "pass_ppl_sym_max",
        dev_rows,
        test_rows,
        d_p1_fwd,
        t_p1_fwd,
        d_p2_sym,
        t_p2_sym,
        p1_ppl_grid,
        p2_sym_grid,
    )
    b_dir = _compute_grid_bundle(
        "directional_ppl",
        "Directional Drift Perplexity (Pass 1 + Pass 2)",
        "vocab_ppl_fwd",
        "pass_ppl_directional",
        dev_rows,
        test_rows,
        d_p1_fwd,
        t_p1_fwd,
        d_p2_dir,
        t_p2_dir,
        p1_ppl_grid,
        p2_dir_grid,
    )
    b_zdir = _compute_grid_bundle(
        "zscore_directional",
        "Vocab Constraint Penalty + Directional Perplexity",
        "vocab_zscore_tax_ppl",
        "pass_ppl_directional",
        dev_rows,
        test_rows,
        d_z,
        t_z,
        d_p2_dir,
        t_p2_dir,
        p1_z_grid,
        p2_dir_grid,
    )
    return [b_pure, b_dir, b_zdir]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", type=Path, default=Path("results/phase3_full"))
    ap.add_argument("--out-json", type=Path, default=Path("results/phase3_full/pareto_analysis.json"))
    ap.add_argument("--plots-dir", type=Path, default=Path("results/phase3_full/plots"))
    args = ap.parse_args()

    dev_rows = json.loads((args.in_dir / "dev_features.json").read_text(encoding="utf-8"))
    test_rows = json.loads((args.in_dir / "test_features.json").read_text(encoding="utf-8"))
    dev_disjoint = _filter_disjoint(dev_rows)
    test_disjoint = _filter_disjoint(test_rows)

    p2_fns = _pass2_formulas()
    pass2_comparison = _eval_pass2_candidates(dev_rows, test_rows)
    single_pass = _single_pass_tables(test_rows, p2_fns)

    p1_ppl_grid = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 999.0]
    p1_z_grid = [0.5, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0, 999.0]
    p2_sym_grid = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 999.0]
    p2_dir_grid = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 999.0]

    bundles = _build_three_bundles(dev_rows, test_rows, p2_fns, p1_ppl_grid, p1_z_grid, p2_sym_grid, p2_dir_grid)
    disjoint_bundles = _build_three_bundles(
        dev_disjoint, test_disjoint, p2_fns, p1_ppl_grid, p1_z_grid, p2_sym_grid, p2_dir_grid
    )

    n_d_ans = sum(1 for r in test_disjoint if r["gold_status"] == "ANSWERABLE")
    n_d_unans = len(test_disjoint) - n_d_ans
    no_gate_d_ans = sum(float(r.get("fuseki_fne_f1", 0.0)) for r in test_disjoint if r["gold_status"] == "ANSWERABLE") / n_d_ans

    _plot_pareto(
        disjoint_bundles,
        args.plots_dir / "pareto_fp_vs_fn.png",
        n_ans=n_d_ans,
        n_unans=n_d_unans,
        no_gate_ans_f1=no_gate_d_ans,
    )

    payload = {
        "counts": {
            "dev_ans": sum(1 for r in dev_rows if r["gold_status"] == "ANSWERABLE"),
            "dev_ed": sum(1 for r in dev_rows if r["gold_status"] == "KG_INCOMPLETE"),
            "dev_oov": sum(1 for r in dev_rows if r["gold_status"] == "OOV_VOCAB"),
            "test_ans": sum(1 for r in test_rows if r["gold_status"] == "ANSWERABLE"),
            "test_ed": sum(1 for r in test_rows if r["gold_status"] == "KG_INCOMPLETE"),
            "test_oov": sum(1 for r in test_rows if r["gold_status"] == "OOV_VOCAB"),
        },
        "disjoint_counts": {
            "dev_ans": sum(1 for r in dev_disjoint if r["gold_status"] == "ANSWERABLE"),
            "dev_ed": sum(1 for r in dev_disjoint if r["gold_status"] == "KG_INCOMPLETE"),
            "dev_oov": sum(1 for r in dev_disjoint if r["gold_status"] == "OOV_VOCAB"),
            "test_ans": n_d_ans,
            "test_ed": sum(1 for r in test_disjoint if r["gold_status"] == "KG_INCOMPLETE"),
            "test_oov": sum(1 for r in test_disjoint if r["gold_status"] == "OOV_VOCAB"),
        },
        "pass2_comparison": pass2_comparison,
        "single_pass_tables": single_pass,
        "grids": bundles,
        "disjoint_grids": disjoint_bundles,
    }
    _atomic_write_json(args.out_json, payload)

    print("=== Pass 2 Directional Refinement Comparison (400/100 Dev -> 1,000/300 Test) ===", flush=True)
    for name, info in pass2_comparison.items():
        bf = info["operating_points"]["best_f1"]
        f10 = info["operating_points"]["fp10"]
        print(
            f"  {name:25s} | dev={info['dev_auroc']:.4f} test={info['test_auroc']:.4f} auprc={info['test_auprc']:.4f} "
            f"| bestF1(tau={bf['tau']}, FP={bf['fp']}, FN={bf['fn']}, F1={bf['f1']}, QALD={bf['ans_qald_f1_fne']}) "
            f"| FP<=10%(tau={f10['tau']}, FP={f10['fp']}, FN={f10['fn']}, QALD={f10['ans_qald_f1_fne']})",
            flush=True,
        )

    print("\n=== Dev-Selected Operating Points on Non-Overlapping Test Set (700 ANS + 516 Unans = 1,216) ===", flush=True)
    for b in disjoint_bundles:
        print(f"\n-- {b['label']} --", flush=True)
        for op_name, pt in b["operating_points"].items():
            print(
                f"  {op_name:9s} | tau1={pt['tau1']:6g} tau2={pt['tau2']:6g} | FP={pt['fp']:3d}/{n_d_ans} TN={pt['tn']:3d} "
                f"FN={pt['fn']:3d}/{n_d_unans} (ED={pt['fn_ed']}, OOV={pt['fn_oov']}) TP={pt['tp']:3d} "
                f"| QALD={pt['ans_qald_f1_fne']:.4f} MixedF1={pt['full_test_f1']:.4f} UnansF1={pt['unans_f1']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
