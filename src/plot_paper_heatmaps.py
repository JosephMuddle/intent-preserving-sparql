"""Render three separate publication-ready paper heatmaps over Pass 1 x Pass 2 cutoffs.

Generates 300-DPI PNG and vector PDF heatmaps under `results/phase3_full/plots/paper/`:
1. `heatmap_answerable_f1`: QALD-9 Macro F1 (FNE) over the answerable LC-QuAD test set (`n = 1,000`).
2. `heatmap_full_test_f1`: End-to-end Macro F1 over the entire test set (`n = 1,516`, including
   missing-edge and OOV queries).
3. `heatmap_average_f1`: Unweighted mean of Answerable Test F1 and Full Test F1, prominently
   highlighting the optimal `(Pass 1, Pass 2)` cutoff pair.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch, Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import seaborn as sns

P1_GRID = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 999.0]
P2_GRID = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 999.0]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def _filter_disjoint(rows: list[dict]) -> list[dict]:
    """Drop intact duplicates of edge-deleted LC-QuAD queries for a non-overlapping mixed split."""
    ed_src = {str(r["id"]).replace("_edge", "") for r in rows if r["gold_status"] == "KG_INCOMPLETE"}
    return [r for r in rows if not (r["gold_status"] == "ANSWERABLE" and str(r["id"]) in ed_src)]


def _compute_f1_matrices(test_rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact unrounded `(10, 11)` matrices for Answerable, Full Test, and Average F1."""
    n_tot = len(test_rows)
    n_ans = sum(1 for r in test_rows if r["gold_status"] == "ANSWERABLE")

    ans_mat = np.zeros((len(P1_GRID), len(P2_GRID)), dtype=np.float64)
    full_mat = np.zeros((len(P1_GRID), len(P2_GRID)), dtype=np.float64)

    s1_vals = [float(r["ppl_fwd"]) for r in test_rows]
    s2_vals = [
        float(r["pass_ppl_sym_max"]) + max(0.0, float(r["abox_ppl_fwd"]) - float(r["ppl_fwd"]))
        for r in test_rows
    ]
    is_ans = [r["gold_status"] == "ANSWERABLE" for r in test_rows]
    fne_vals = [float(r.get("fuseki_fne_f1", 0.0)) for r in test_rows]

    for r_i, tau1 in enumerate(P1_GRID):
        for c_i, tau2 in enumerate(P2_GRID):
            qald_sum = 0.0
            tp = 0
            for s1, s2, ans_flag, fne in zip(s1_vals, s2_vals, is_ans, fne_vals):
                pred_unans = (s1 > tau1) or (s2 > tau2)
                if ans_flag:
                    if not pred_unans:
                        qald_sum += fne
                elif pred_unans:
                    tp += 1
            ans_mat[r_i, c_i] = qald_sum / max(n_ans, 1)
            full_mat[r_i, c_i] = (qald_sum + tp) / max(n_tot, 1)

    avg_mat = 0.5 * (ans_mat + full_mat)
    return ans_mat, full_mat, avg_mat


def _tile_positions() -> tuple[list[float], list[float]]:
    xs = [float(i) for i in range(len(P2_GRID) - 1)] + [10.42]
    ys = [float(i) for i in range(len(P1_GRID) - 1)] + [9.42]
    return xs, ys


def _format_tick(val: float) -> str:
    return "Off" if val >= 900.0 else f"{val:g}"


def _render_single_heatmap(
    mat: np.ndarray,
    title: str,
    subtitle: str,
    peak_badge: str,
    cbar_label: str,
    out_stem: Path,
    peak_rc: tuple[int, int],
) -> None:
    """Render one rounded-tile heatmap with unmistakable peak demarcation and save PNG + PDF."""
    fig, ax = plt.subplots(figsize=(9.4, 7.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_aspect("equal")

    xs, ys = _tile_positions()
    cmap = sns.color_palette("crest", as_cmap=True)
    vmin = float(mat.min())
    vmax = float(mat.max())
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    tile_half = 0.43
    tile_size = 2.0 * tile_half
    peak_r, peak_c = peak_rc
    peak_x = xs[peak_c]
    peak_y = ys[peak_r]

    # Subtle translucent guide bands tracing from the axes to the winning tile through the gutters.
    ax.add_patch(
        Rectangle(
            (-0.58, peak_y - tile_half),
            peak_x + 0.58,
            tile_size,
            facecolor="#FDE68A",
            alpha=0.45,
            edgecolor="none",
            zorder=0.8,
        )
    )
    ax.add_patch(
        Rectangle(
            (peak_x - tile_half, -0.58),
            tile_size,
            peak_y + 0.58,
            facecolor="#FDE68A",
            alpha=0.45,
            edgecolor="none",
            zorder=0.8,
        )
    )

    # Subtle dividers separating numeric thresholds from turning each gate "Off".
    ax.axvline(9.71, color="#CBD5E1", linewidth=1.1, linestyle="--", zorder=1)
    ax.axhline(8.71, color="#CBD5E1", linewidth=1.1, linestyle="--", zorder=1)

    for r_i, yc in enumerate(ys):
        for c_i, xc in enumerate(xs):
            val = float(mat[r_i, c_i])
            rgba = cmap(norm(val))
            patch = FancyBboxPatch(
                (xc - tile_half, yc - tile_half),
                tile_size,
                tile_size,
                boxstyle="round,pad=0.0,rounding_size=0.14",
                facecolor=rgba,
                edgecolor="none",
                linewidth=0.0,
                zorder=2,
            )
            ax.add_patch(patch)

            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_color = "#FFFFFF" if lum < 0.54 else "#1E293B"
            is_peak = (r_i == peak_r) and (c_i == peak_c)

            if is_peak:
                halo = FancyBboxPatch(
                    (xc - tile_half, yc - tile_half),
                    tile_size,
                    tile_size,
                    boxstyle="round,pad=0.0,rounding_size=0.14",
                    facecolor="none",
                    edgecolor="#FFFFFF",
                    linewidth=5.0,
                    zorder=4,
                )
                accent = FancyBboxPatch(
                    (xc - tile_half, yc - tile_half),
                    tile_size,
                    tile_size,
                    boxstyle="round,pad=0.0,rounding_size=0.14",
                    facecolor="none",
                    edgecolor="#F59E0B",
                    linewidth=3.0,
                    zorder=5,
                )
                ax.add_patch(halo)
                ax.add_patch(accent)
                ax.scatter(
                    [xc],
                    [yc + 0.22],
                    marker="*",
                    s=78,
                    color="#FCD34D",
                    edgecolor="#92400E",
                    linewidth=0.7,
                    zorder=6,
                )
                ax.text(
                    xc,
                    yc - 0.13,
                    f"{val:.4f}",
                    ha="center",
                    va="center",
                    color="#FFFFFF" if lum < 0.62 else txt_color,
                    fontsize=7.6,
                    fontweight="bold",
                    zorder=6,
                )
            else:
                ax.text(
                    xc,
                    yc,
                    f"{val:.4f}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=7.2,
                    fontweight="normal",
                    zorder=6,
                )

    ax.set_xlim(-0.62, 11.02)
    ax.set_ylim(-0.62, 10.02)

    x_labels = [_format_tick(v) for v in P2_GRID]
    y_labels = [_format_tick(v) for v in P1_GRID]
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.tick_params(axis="both", which="both", length=0, pad=8)

    for c_i, lbl in enumerate(ax.get_xticklabels()):
        if x_labels[c_i] == "Off":
            lbl.set_style("italic")
            lbl.set_color("#64748B")
        else:
            lbl.set_color("#334155")
        if c_i == peak_c:
            lbl.set_fontweight("bold")
            lbl.set_color("#92400E")
            lbl.set_bbox(
                {
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#FEF3C7",
                    "edgecolor": "#F59E0B",
                    "linewidth": 1.4,
                }
            )

    for r_i, lbl in enumerate(ax.get_yticklabels()):
        if y_labels[r_i] == "Off":
            lbl.set_style("italic")
            lbl.set_color("#64748B")
        else:
            lbl.set_color("#334155")
        if r_i == peak_r:
            lbl.set_fontweight("bold")
            lbl.set_color("#92400E")
            lbl.set_bbox(
                {
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#FEF3C7",
                    "edgecolor": "#F59E0B",
                    "linewidth": 1.4,
                }
            )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlabel(
        "Pass 2 Missing-Edge Gate Cutoff (Directional Perplexity)",
        fontsize=10.5,
        fontweight="semibold",
        color="#1E293B",
        labelpad=11,
    )
    ax.set_ylabel(
        "Pass 1 Out-of-Vocabulary Gate Cutoff (Forward Perplexity)",
        fontsize=10.5,
        fontweight="semibold",
        color="#1E293B",
        labelpad=11,
    )

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3.0%", pad=0.22)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9.0, colors="#334155", length=3)
    cb.set_label(cbar_label, fontsize=10.0, fontweight="semibold", color="#1E293B", labelpad=10)

    # Editorial left-aligned title, subtitle, and Highest-F1 pill banner above the grid.
    ax.text(
        0.0,
        1.135,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.0,
        1.088,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.3,
        color="#475569",
    )
    ax.text(
        0.004,
        1.028,
        peak_badge,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.1,
        fontweight="bold",
        color="#92400E",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FFFBEB",
            "edgecolor": "#F59E0B",
            "linewidth": 1.3,
        },
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.20)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-json", type=Path, default=Path("results/phase3_full/test_features.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/phase3_full/plots/paper"))
    args = ap.parse_args()

    _configure_style()
    test_rows = json.loads(args.test_json.read_text(encoding="utf-8"))
    disjoint_rows = _filter_disjoint(test_rows)

    ans_mat, full_mat, avg_mat = _compute_f1_matrices(test_rows)
    _, disjoint_mixed_mat, _ = _compute_f1_matrices(disjoint_rows)

    peak_ans = tuple(int(i) for i in np.unravel_index(np.argmax(ans_mat), ans_mat.shape))
    peak_full = tuple(int(i) for i in np.unravel_index(np.argmax(full_mat), full_mat.shape))
    peak_avg = tuple(int(i) for i in np.unravel_index(np.argmax(avg_mat), avg_mat.shape))
    peak_disjoint = tuple(int(i) for i in np.unravel_index(np.argmax(disjoint_mixed_mat), disjoint_mixed_mat.shape))

    ans_val = float(ans_mat[peak_ans])
    full_val = float(full_mat[peak_full])
    avg_val = float(avg_mat[peak_avg])
    avg_ans = float(ans_mat[peak_avg])
    avg_full = float(full_mat[peak_avg])
    disjoint_val = float(disjoint_mixed_mat[peak_disjoint])
    disjoint_nogate = float(disjoint_mixed_mat[-1, -1])

    _render_single_heatmap(
        ans_mat,
        title="Answerable Test Set F1",
        subtitle="LC-QuAD test set (n = 1,000) | QALD-9 Macro F1 over answerable queries",
        peak_badge=(
            f"Highest Answerable F1: {ans_val:.4f}  |  Pass 1 = {_format_tick(P1_GRID[peak_ans[0]])}, "
            f"Pass 2 = {_format_tick(P2_GRID[peak_ans[1]])}  (vs. published SPARKLE ~0.711)"
        ),
        cbar_label="Answerable QALD-9 Macro F1",
        out_stem=args.out_dir / "heatmap_answerable_f1",
        peak_rc=peak_ans,
    )

    _render_single_heatmap(
        full_mat,
        title="Full Test Set F1 (Answerable + Missing-Edge + OOV)",
        subtitle="Entire test set (n = 1,516) | Answerable QALD F1 + abstaining on unanswerables",
        peak_badge=(
            f"Highest Full Test F1: {full_val:.4f}  |  Pass 1 = {_format_tick(P1_GRID[peak_full[0]])}, "
            f"Pass 2 = {_format_tick(P2_GRID[peak_full[1]])}  (vs. {float(full_mat[-1, -1]):.4f} no-gate)"
        ),
        cbar_label="Full Test End-to-End Macro F1",
        out_stem=args.out_dir / "heatmap_full_test_f1",
        peak_rc=peak_full,
    )

    _render_single_heatmap(
        avg_mat,
        title="Combined Average F1 Across Both Test Sets",
        subtitle="Unweighted mean of Answerable Test F1 (n = 1,000) and Full Test F1 (n = 1,516)",
        peak_badge=(
            f"Highest Combined Avg F1: {avg_val:.4f}  |  Pass 1 = {_format_tick(P1_GRID[peak_avg[0]])}, "
            f"Pass 2 = {_format_tick(P2_GRID[peak_avg[1]])}  "
            f"(Ans: {avg_ans:.4f}, Full: {avg_full:.4f}; no-gate avg: {float(avg_mat[-1, -1]):.4f})"
        ),
        cbar_label="Average F1 Across Both Test Sets",
        out_stem=args.out_dir / "heatmap_average_f1",
        peak_rc=peak_avg,
    )

    _render_single_heatmap(
        disjoint_mixed_mat,
        title="Non-Overlapping Mixed Test Set F1",
        subtitle="Unique test queries (n = 1,216: 700 intact answerable + 300 missing-edge + 216 OOV)",
        peak_badge=(
            f"Highest Mixed Test F1: {disjoint_val:.4f}  |  Pass 1 = {_format_tick(P1_GRID[peak_disjoint[0]])}, "
            f"Pass 2 = {_format_tick(P2_GRID[peak_disjoint[1]])}  "
            f"(vs. {disjoint_nogate:.4f} no-gate, +{disjoint_val - disjoint_nogate:.4f})"
        ),
        cbar_label="Non-Overlapping Mixed Test F1",
        out_stem=args.out_dir / "heatmap_disjoint_mixed_f1",
        peak_rc=peak_disjoint,
    )

    print(f"Saved paper heatmaps to {args.out_dir}")
    print(
        f"  Answerable F1 peak      : {ans_val:.4f} at Pass 1 = {_format_tick(P1_GRID[peak_ans[0]])}, "
        f"Pass 2 = {_format_tick(P2_GRID[peak_ans[1]])}"
    )
    print(
        f"  Full Test F1 peak       : {full_val:.4f} at Pass 1 = {_format_tick(P1_GRID[peak_full[0]])}, "
        f"Pass 2 = {_format_tick(P2_GRID[peak_full[1]])} (no-gate = {float(full_mat[-1, -1]):.4f})"
    )
    print(
        f"  Combined Avg peak       : {avg_val:.4f} at Pass 1 = {_format_tick(P1_GRID[peak_avg[0]])}, "
        f"Pass 2 = {_format_tick(P2_GRID[peak_avg[1]])} "
        f"(Ans = {avg_ans:.4f}, Full = {avg_full:.4f}, no-gate avg = {float(avg_mat[-1, -1]):.4f})"
    )
    print(
        f"  Disjoint Mixed (n=1,216): {disjoint_val:.4f} at Pass 1 = {_format_tick(P1_GRID[peak_disjoint[0]])}, "
        f"Pass 2 = {_format_tick(P2_GRID[peak_disjoint[1]])} (no-gate = {disjoint_nogate:.4f})"
    )


if __name__ == "__main__":
    main()
