#!/usr/bin/env python3
"""Eight-panel overview of a trained ABCD network, built only from saved analyses (2 x 4, journal style).

a  Local RSA: the original split-DSR anatomical gradient question (actual RSA quarter estimates, plus the
   descriptive horizon-resolved encoding centre of mass).
b  Future decoding: accuracy per horizon on new configurations, relative vs slot-locked format, baselines.
c  Jensen-style generalisation of one decoder across task positions (Fig. 4E-style heatmap), and code similarity
   vs horizon separation (cyclic vs linear).
d  Anatomy of the relative decoders in the Jensen-assay format: one dot per unit per horizon (size = decoder
   contribution) on the cortical surface-z axis, contribution-weighted centres of mass, Spearman + axis-permutation
   test and unit-mass overlap (same metric and statistics as scripts/jensen_conveyor_assay.py).
e  Recurrent connectivity: symmetrised |W| with units ordered ventral->dorsal.
f  Locality before vs after training: |W_eff| of every connection against geodesic distance for the initial and
   the trained network, with a fitted distance-decay (lambda) and the share of distance-independent weight.
g  Connectivity between future-coding subspaces: identity similarity of W projected between goal-slot
   subspaces and between horizon subspaces (Jensen Fig. S4C style), with the goal-slot block statistics and nulls.
h  Goal read-outs around reward: which goal each slot decoder reads before and after a reward; plus the state
   transition: inheritance of the next slot's content (errors included) and the change of linear format.

Inputs (pre-existing): jensen_conveyor_analogue/{results.*, recurrent_subspace_copy.*}, csubs/results.npz,
raw_activity/results.npz, local_rsa/results.npz, diagnostics/diagnostics.json, analysis manifest geometry,
the per-step block stores, and the frozen checkpoint (read-only, for W).  Nothing is refitted or modified.

Outputs: data/abcd_task_analyses/<run>/diagnostics.png (the 2 x 4 figure) and
data/abcd_task_analyses/<run>/diagnostics_new/{diagnostics_caption.md, diagnostics_numbers.json}

Supplementary figure (Jensen Fig. S2C, middle row, analogue): data/abcd_task_analyses/<run>/diagnostics_suppl.png.
For every horizon h, ONE decoder is trained at a single cycle position (default 0) to predict the location h steps
ahead, then applied unchanged at every other cycle position; each subpanel plots, per application position (lines),
the fraction of correctly predicted locations against the cycle position of the decoded location (x-axis), with the
training point marked by a green circle.  Decoders are the analogue's L2 logistic decoders fitted in held-out-base-
configuration folds (jensen_conveyor_analogue.standardize / fit); results are cached in
diagnostics_new/suppl_single_decoder.npz with diagnostics_new/suppl_caption.md and suppl_numbers.json.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from scripts.ABCD_task import abcd_recurrent_copy as rc
from scripts.ABCD_task import jensen_conveyor_analogue as jca
from scripts.ABCD_task.abcd_analysis_common import ANALYSIS_PARENT_DIRNAME, load_analysis_geometry, load_normalized_repeats

OUT_DIRNAME = "diagnostics_new"
DEFAULT_RUN = "1_abcd_mech_baseline_s1_c9f1c0d6ee"
PERIOD, N_LOC, N_GOALS = 12, 9, 4
BANDWIDTH_MM = 2.5
LEG = {0: "#4a4a4a", 1: "#1f77b4", 2: "#2ca02c", 3: "#ff7f0e"}   # current leg / goal, next, second, third
QUARTER_LABELS = ["q0 (h0–2)", "q1 (h3–5)", "q2 (h6–8)", "q3 (h9–11)"]
SUPPL_FIGURE = "diagnostics_suppl.png"
SUPPL_CACHE = "suppl_single_decoder.npz"
SUPPL_TRAIN_POSITION = 0

plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 9.5, "legend.fontsize": 8,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False})


def hcolour(h: int) -> str:
    return "#000000" if h == 0 else LEG[min(h // 3, 3)]


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def weighted_density(axis: np.ndarray, weights: np.ndarray, grid: np.ndarray) -> np.ndarray:
    kernel = np.exp(-0.5 * ((grid[:, None] - axis[None, :]) / BANDWIDTH_MM) ** 2)
    kernel /= np.trapz(kernel, grid, axis=0)
    w = np.maximum(np.nan_to_num(weights), 0)
    w = w / max(w.sum(), 1e-12)
    return kernel @ w


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def load_inputs(analysis_root: Path) -> dict[str, Any]:
    cached = jca.load_cached(analysis_root / jca.CACHE_DIRNAME)
    if cached is None:
        raise FileNotFoundError(f"{analysis_root.name}: run jensen_conveyor_analogue.py first.")
    analogue_record, analogue_arrays = cached
    copy_json = analysis_root / jca.CACHE_DIRNAME / "recurrent_subspace_copy.json"
    if not copy_json.is_file():
        raise FileNotFoundError(f"{analysis_root.name}: run abcd_recurrent_copy.py first.")
    copy_record = json.loads(copy_json.read_text())
    if copy_record.get("status") != "complete":
        raise ValueError(f"{analysis_root.name}: recurrent copy analysis is {copy_record.get('status')}.")
    with np.load(analysis_root / jca.CACHE_DIRNAME / "recurrent_subspace_copy.npz") as f:
        copy_arrays = {k: f[k] for k in f.files}
    with np.load(analysis_root / "csubs" / "results.npz") as f:
        csubs_map, csubs_acc = np.asarray(f["primary_filter_map"], float), np.asarray(f["oof_balanced_accuracy"], float)
    with np.load(analysis_root / "raw_activity" / "results.npz", allow_pickle=True) as f:
        raw_anchor_com = np.asarray(f["positive_mass_anchor_distance"], float)
    with np.load(analysis_root / "local_rsa" / "results.npz", allow_pickle=True) as f:
        rsa = {k: np.asarray(f[k]) for k in ("split_beta", "primary_com_anchor_distance", "primary_com_surface_z", "primary_p90_cutoff",
                                             "positive_evidence_valid", "primary_component_mass", "anchor_distance")}
    diag_path = analysis_root / "diagnostics" / "diagnostics.json"
    diagnostics = json.loads(diag_path.read_text()) if diag_path.is_file() else {}
    geometry = load_analysis_geometry(analysis_root)
    from scripts.ABCD_task.diagnose_abcd_models import MODELS_ROOT, effective_weight, load_models

    trained, initial, kwargs, _ = load_models(MODELS_ROOT / analysis_root.name.split("_", 1)[1])
    W = np.asarray(effective_weight(trained), float)
    W_initial = np.asarray(effective_weight(initial), float)
    active = np.asarray(copy_arrays["active_unit_mask"], bool)
    steps = rc.load_step_records(analysis_root, np.flatnonzero(active))
    return {"run": analysis_root.name, "analogue": analogue_record, "analogue_arrays": analogue_arrays, "copy": copy_record, "copy_arrays": copy_arrays,
            "csubs_map": csubs_map, "csubs_acc": csubs_acc, "raw_anchor_com": raw_anchor_com, "rsa": rsa, "diagnostics": diagnostics,
            "anchor_distance": np.asarray(geometry["anchor_distance"], float), "W": W, "W_initial": W_initial,
            "distance_matrix": np.asarray(geometry["geodesic_distance"], float), "active": active, "steps": steps, "kwargs": kwargs,
            "analysis_root": analysis_root}


# --------------------------------------------------------------------------- #
# panels
# --------------------------------------------------------------------------- #
def panel_rsa(fig, spec, inp, letter="a") -> dict[str, Any]:
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, width_ratios=[1.25, 1.0], wspace=0.42)
    ax1, ax2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    rsa, axis = inp["rsa"], inp["rsa"]["anchor_distance"]
    edges = np.quantile(axis, np.linspace(0, 1, 11))
    centres = 0.5 * (edges[:-1] + edges[1:])
    bins = np.clip(np.searchsorted(edges, axis, side="right") - 1, 0, 9)
    valid = rsa["positive_evidence_valid"]
    for q in range(N_GOALS):
        beta = rsa["split_beta"][q]
        mean = np.array([beta[bins == b].mean() for b in range(10)])
        se = np.array([beta[bins == b].std(ddof=1) / np.sqrt(max((bins == b).sum(), 2)) for b in range(10)])
        ax1.fill_between(centres, mean - se, mean + se, color=LEG[q], alpha=0.18, lw=0)
        ax1.plot(centres, mean, color=LEG[q], lw=2, ls="-" if valid[q] else "--", label=QUARTER_LABELS[q] + ("" if valid[q] else " (no positive evidence)"))
    ax1.axhline(0, color="k", lw=0.8)
    ax1.set_xlabel("distance from Area 25 (mm)")
    ax1.set_ylabel("local RSA beta (split-DSR model)")
    ax1.set_title(f"{letter}  Local RSA: split-DSR beta along mPFC", loc="left")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 0.22), fontsize=7, frameon=False)
    # right: the four RSA quarter estimates at their positions along the horizon axis
    h = np.arange(PERIOD)
    xs_q = [3 * q + 1 for q in range(N_GOALS)]
    ax2.plot(xs_q, [rsa["primary_com_anchor_distance"][q] for q in range(N_GOALS)], color="#d62728", lw=1.6, zorder=2)
    for q in range(N_GOALS):
        x = 3 * q + 1
        y = rsa["primary_com_anchor_distance"][q]
        if valid[q]:
            ax2.plot([x], [y], marker="D", markersize=9, color=LEG[q], zorder=4)
        else:
            ax2.plot([x], [y], marker="D", markersize=9, color=LEG[q], markerfacecolor="white", markeredgewidth=1.5, zorder=4)
            ax2.plot([x], [y], marker="x", markersize=7, color="k", markeredgewidth=1.5, zorder=5)
            ax2.text(x + 0.5, y + 1.0, "invalid\n(no positive β)", ha="left", va="bottom", fontsize=6.5, color="k")
    ax2.set_xticks(h)
    ax2.set_xlabel("horizon (steps ahead); diamonds at quarter midpoints")
    ax2.set_ylabel("centre of mass: distance from Area 25 (mm)")
    ax2.set_title("RSA quarter COM (estimates) vs horizon", loc="left", fontsize=10)
    handles = [Line2D([], [], marker="D", color="0.3", ls="", markersize=8, label="RSA estimate (valid quarter)"),
               Line2D([], [], marker="D", color="0.3", ls="", markersize=8, markerfacecolor="white", label="RSA quarter failing positivity gate")]
    ax2.legend(handles=handles, loc="lower left", fontsize=6.8, frameon=False, handlelength=2.2)
    ax2.set_ylim(axis.min() - 2, axis.max() + 2)
    return {"rsa_quarter_com_anchor_mm": rsa["primary_com_anchor_distance"], "rsa_quarter_valid": valid,
            "rsa_quarter_mean_beta": rsa["split_beta"].mean(1), "encoding_com_anchor_mm_by_h": inp["raw_anchor_com"]}


def panel_decoding(fig, spec, inp, letter="b") -> dict[str, Any]:
    ax = fig.add_subplot(spec)
    A, arrays = inp["analogue"]["A_transfer"], inp["analogue_arrays"]
    rel = np.nanmean(arrays["relative_accuracy"], (0, 1))
    rel_sd = np.nanstd(np.nanmean(arrays["relative_accuracy"], 1), 0)
    ab = np.nanmean(arrays["absolute_accuracy"], (0, 1))
    base = np.asarray(arrays["current_location_baseline"], float)
    h = np.arange(1, PERIOD)
    for leg, (lo, hi) in enumerate(((0.5, 2.5), (2.5, 5.5), (5.5, 8.5), (8.5, 11.5))):
        ax.axvspan(lo, hi, color=LEG[leg], alpha=0.07, lw=0)
    ax.errorbar(h, rel, rel_sd, marker="o", lw=2, color="#1f77b4", capsize=2.5, label="relative decoder (h steps ahead)")
    ax.plot(h, ab, marker="s", lw=1.8, color="#d62728", label="slot-locked decoder (fixed goal slot)")
    ax.plot(h, base, ls="--", lw=1.4, color="0.45", label="current location alone")
    ax.scatter([0], [inp["csubs_acc"][0]], s=55, color="k", zorder=5, label="current location (h = 0)")
    ax.axhline(1 / N_LOC, color="k", ls=":", lw=0.9)
    for x, label, leg in ((1.5, "current leg", 0), (4, "next goal", 1), (7, "2nd goal", 2), (10, "3rd goal", 3)):
        ax.text(x, 0.985, label, ha="center", va="top", fontsize=8, color=LEG[leg])
    ax.set_xticks(range(PERIOD))
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("horizon (steps ahead along the goal cycle)")
    ax.set_ylabel("decoding accuracy, held-out configurations")
    ax.set_title(f"{letter}  Future location decoding", loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=7.5, frameon=False)
    return {"relative_accuracy_by_h": rel, "absolute_accuracy_by_h": ab, "baseline_by_h": base,
            "relative_minus_absolute": A["relative_minus_absolute_fold"]["mean"], "paired_p": A["paired_p"]}


def panel_anatomy(fig, spec, inp, letter="d") -> dict[str, Any]:
    """Jensen-assay anatomy panel adapted to the ABCD horizons: one dot per unit per horizon at its cortical coordinate,
    dot size = decoder contribution (class-centred, class-normalised coefficient norm of the pooled relative decoder, the
    same metric and the same contribution-weighted centre of mass, Spearman + axis-permutation test and unit-mass overlap
    as scripts/jensen_conveyor_assay.py), with the saved D_anatomy statistics of the conveyor analogue."""
    ax = fig.add_subplot(spec)
    score = np.maximum(np.nan_to_num(np.asarray(inp["analogue_arrays"]["unit_score"], float)), 0)       # (12, units)
    axes_available = {k[len("axis_"):]: np.asarray(v, float) for k, v in inp["analogue_arrays"].items() if k.startswith("axis_")}
    axis_name = "surface_z_mm" if "surface_z_mm" in axes_available else next(iter(axes_available))
    axis = axes_available[axis_name]
    weights = score / np.maximum(score.sum(1, keepdims=True), 1e-12)
    stats = inp["analogue"]["D_anatomy"][axis_name]
    com = np.asarray(stats["centre_of_mass"], float)
    rng = np.random.default_rng(0)
    wmax = weights.max()
    for h in range(PERIOD):
        ax.scatter(h + rng.uniform(-0.3, 0.3, len(axis)), axis, s=3 + 40 * weights[h] / wmax, color=hcolour(h), alpha=0.35, linewidths=0, rasterized=True)
    ax.plot(range(PERIOD), com, "D-", color="k", markerfacecolor="white", markersize=6, lw=1.8, zorder=5, label="contribution-weighted COM")
    ax.set_xticks(range(PERIOD))
    ax.set_xlabel("horizon h (0 = current location, 1–11 = steps ahead); dot size = decoder contribution")
    ax.set_ylabel("surface z (mm)" if axis_name == "surface_z_mm" else axis_name.replace("_", " "))
    ax.set_title(f"{letter}  Anatomy of the relative decoders (Jensen-assay format)\n"
                 f"COM moves {np.ptp(com):.2f} mm across h; ρ(h≥1) = {stats['spearman_h_vs_com_future']:+.2f}, perm p = {stats['permutation_p_two_sided']:.3f}; "
                 f"unit-mass overlap {stats['median_pairwise_unit_mass_overlap']:.2f}", loc="left", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    out = {"axis": axis_name, "com_by_h": com, "spearman_h_vs_com_future": stats["spearman_h_vs_com_future"],
           "permutation_p_two_sided": stats["permutation_p_two_sided"], "null_sd": stats.get("null_sd"),
           "com_slope_mm_per_h": stats["com_slope_per_horizon"], "com_slope_permutation_p": stats["com_slope_permutation_p"],
           "median_pairwise_unit_mass_overlap": stats["median_pairwise_unit_mass_overlap"],
           "spread_sd_mm_by_h": np.sqrt(np.maximum(weights @ axis ** 2 - com ** 2, 0))}
    anchor = axes_available.get("anchor_distance_mm")
    if anchor is not None:
        com_anchor = weights @ anchor
        out["com_anchor_mm_by_h"] = com_anchor
        out["com_anchor_mm_by_quarter"] = weights.reshape(N_GOALS, 3, -1).mean(1) @ anchor
        a2 = inp["analogue"]["D_anatomy"].get("anchor_distance_mm", {})
        out["anchor_spearman_h_vs_com_future"] = a2.get("spearman_h_vs_com_future")
        out["anchor_permutation_p_two_sided"] = a2.get("permutation_p_two_sided")
        out["anchor_com_slope_mm_per_h"] = a2.get("com_slope_per_horizon")
        out["anchor_com_slope_permutation_p"] = a2.get("com_slope_permutation_p")
    return out


def panel_connectivity(fig, spec, inp, letter="d") -> dict[str, Any]:
    ax = fig.add_subplot(spec)
    W = inp["W"]
    affinity = (np.abs(W) + np.abs(W.T)) / 2
    np.fill_diagonal(affinity, 0)
    order = np.argsort(inp["anchor_distance"], kind="stable")
    A = affinity[np.ix_(order, order)]
    im = ax.imshow(A, cmap="viridis", vmin=0, vmax=float(np.quantile(A, 0.99)), interpolation="nearest")
    n = len(order)
    ticks = np.linspace(0, n - 1, 6).astype(int)
    labels = [f"{inp['anchor_distance'][order][t]:.0f}" for t in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlabel("unit, by distance from Area 25 (mm)")
    ax.set_ylabel("unit, by distance from Area 25 (mm)")
    ax.set_title(f"{letter}  Recurrent connectivity |W| (ventral → dorsal order)", loc="left")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("mean |W| (symmetrised)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    tr = inp["diagnostics"].get("recurrent_trained", {})
    return {"spearman_abs_weight_vs_distance": tr.get("spearman_abs_weight_vs_distance"),
            "communities_beyond_distance_p": inp["diagnostics"].get("weight_communities", {}).get("distance_null_p_uncorrected")}


def subspace_similarity_matrix(C: np.ndarray, W: np.ndarray) -> np.ndarray:
    n = len(C)
    return np.array([[rc.identity_similarity(rc.project(C[o], C[i], W)) for i in range(n)] for o in range(n)])


def panel_subspace_connectivity(fig, spec, inp, letter="g") -> dict[str, Any]:
    rows = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=[1.3, 1.0], hspace=0.55)
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=rows[0], width_ratios=[1.0, 1.0], wspace=0.45)
    ax1, ax2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    idx = np.flatnonzero(inp["active"])
    W = inp["W"][np.ix_(idx, idx)]
    S_slots = subspace_similarity_matrix(np.asarray(inp["copy_arrays"]["slot_directions"]), W)
    S_h = np.mean([subspace_similarity_matrix(np.asarray(inp["copy_arrays"][f"horizon_directions_phase{p}"]), W) for p in range(3)], axis=0)
    vlim = 0.8
    im = ax1.imshow(S_slots, cmap="RdBu_r", vmin=-vlim, vmax=vlim, interpolation="nearest")
    ax1.set_xticks(range(N_GOALS))
    ax1.set_xticklabels(["current", "next", "2nd", "3rd"], fontsize=8)
    ax1.set_yticks(range(N_GOALS))
    ax1.set_yticklabels(["current", "next", "2nd", "3rd"], fontsize=8)
    ax1.set_xlabel("input subspace (goal slot)")
    ax1.set_ylabel("output subspace (goal slot)")
    ax1.set_title(f"{letter}  W between goal-slot subspaces", loc="left")
    for i in range(N_GOALS):
        for j in range(N_GOALS):
            ax1.text(j, i, f"{S_slots[i, j]:+.2f}", ha="center", va="center", fontsize=7.5, color="w" if abs(S_slots[i, j]) > 0.45 else "k")
    im2 = ax2.imshow(S_h, cmap="RdBu_r", vmin=-vlim, vmax=vlim, interpolation="nearest")
    ax2.set_xticks(range(PERIOD))
    ax2.set_yticks(range(PERIOD))
    ax2.set_xlabel("input subspace (horizon)")
    ax2.set_ylabel("output subspace (horizon)")
    ax2.set_title("W between horizon subspaces", loc="left", fontsize=10)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(True)
        ax2.spines[side].set_visible(True)
    cbar = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("identity similarity of W[out ← in]", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7)
    ax3 = fig.add_subplot(rows[1])
    copy_numbers = draw_copy_bars(ax3, inp)
    ax3.set_title("goal-slot blocks against nulls", loc="left", fontsize=10)
    return {"copy": copy_numbers, "goal_slot_similarity_matrix": S_slots, "horizon_similarity_matrix": S_h,
            "goal_slot_persistence_mean": float(np.mean(np.diag(S_slots))), "goal_slot_copy_mean": float(np.mean([S_slots[k, k + 1] for k in range(N_GOALS - 1)])),
            "goal_slot_reverse_mean": float(np.mean([S_slots[k + 1, k] for k in range(N_GOALS - 1)]))}


def fit_distance_decay(W: np.ndarray, D: np.ndarray, bin_mm: float = 1.0) -> dict[str, Any]:
    """Fit mean |W| per distance bin (pair-count weighted) with y = c + A exp(-d / lambda) by a grid search over lambda
    with non-negative least squares for (c, A).  Reuses diagnose_abcd_models.distance_profile for the binning.

    The decay is reported as meaningful only if it beats the constant model clearly (weighted R^2 gain >= 0.5) and the
    decaying component carries at least 10 % of the total |W| mass; otherwise the profile is called flat and lambda is
    not interpreted."""
    from scipy.optimize import nnls
    from scripts.ABCD_task.diagnose_abcd_models import distance_profile
    edges = np.arange(0.0, float(D.max()) + bin_mm, bin_mm)
    prof = distance_profile(W, D, edges)
    x, y, n = prof["bin_centre_mm"], prof["mean_abs_weight"], prof["pair_count"].astype(float)
    ok = n > 0
    x, y, n = x[ok], y[ok], n[ok]
    w = np.sqrt(n)
    best = None
    for lam in np.exp(np.linspace(np.log(0.25), np.log(500.0), 600)):
        X = np.column_stack([np.ones_like(x), np.exp(-x / lam)])
        coef, _ = nnls(X * w[:, None], y * w)
        sse = float(np.sum(n * (y - X @ coef) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(lam), float(coef[0]), float(coef[1]))
    sse, lam, c, A = best
    ybar = float(np.average(y, weights=n))
    sst = float(np.sum(n * (y - ybar) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    total_mass = float(np.sum(y * n))
    decay_mass_share = min(1.0, float(np.sum(A * np.exp(-x / lam) * n) / total_mass)) if total_mass > 0 else float("nan")
    background_mass_share = float(c * n.sum() / total_mass) if total_mass > 0 else float("nan")
    meaningful = bool(np.isfinite(r2) and r2 >= 0.5 and decay_mass_share >= 0.10)
    return {"lambda_mm": lam, "background": c, "amplitude": A, "r2_vs_constant": r2, "decay_mass_share": decay_mass_share,
            "background_mass_share": background_mass_share, "decay_meaningful": meaningful, "bin_mm": bin_mm,
            "curve": lambda d: c + A * np.exp(-np.asarray(d, float) / lam)}


def panel_locality(fig, spec, inp, letter="f") -> dict[str, Any]:
    """Initial vs trained |W_eff| against geodesic distance: did training keep the imposed locality?"""
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, wspace=0.08)
    D = inp["distance_matrix"]
    off = ~np.eye(len(D), dtype=bool)
    dist = D[off]
    mats = [("initial", inp["W_initial"], "#1f77b4"), ("trained", inp["W"], "#d62728")]
    rng = np.random.default_rng(0)
    show = rng.choice(len(dist), size=min(40000, len(dist)), replace=False)
    ymax = float(np.quantile(np.abs(inp["W"][off]), 0.995))
    xx = np.linspace(0, float(D.max()), 300)
    scal = {"initial": inp["diagnostics"].get("recurrent_initial", {}), "trained": inp["diagnostics"].get("recurrent_trained", {})}
    out: dict[str, Any] = {"mean_pair_distance_mm": float(dist.mean()), "y_axis_clip": ymax, "n_pairs": int(len(dist)),
                           "imposed_lambda_mm": float(inp["kwargs"].get("line_decay", np.nan)) * float(dist.mean())}
    axes = []
    for k, (name, Wm, colour) in enumerate(mats):
        ax = fig.add_subplot(sub[k])
        axes.append(ax)
        mag = np.abs(Wm[off])
        ax.scatter(dist[show], np.minimum(mag[show], ymax * 1.04), s=2, alpha=0.08, color=colour, lw=0, rasterized=True)
        fit = fit_distance_decay(Wm, D)
        ax.plot(xx, fit["curve"](xx), color="k", lw=1.8)
        within10 = scal[name].get("mass_fraction_within_10mm")
        share = f"{100 * within10:.0f}% of weight within 10 mm" if within10 is not None else ""
        if fit["decay_meaningful"]:
            note = f"λ = {fit['lambda_mm']:.1f} mm\n{share}"
        else:
            note = "No identifiable distance decay"
        ax.text(0.97, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
        ax.set_title((f"{letter}  " if k == 0 else "") + f"{name} weights", loc="left", fontsize=11 if k == 0 else 10)
        ax.set_xlim(0, float(D.max()) * 1.02)
        ax.set_ylim(0, ymax * 1.08)
        ax.set_xlabel("geodesic distance between units (mm)")
        out[name] = {k_: v for k_, v in fit.items() if k_ != "curve"}
        out[name].update({k_: scal[name].get(k_) for k_ in ("mass_fraction_within_10mm", "mass_fraction_within_20mm", "near_over_far_abs_weight",
                                                           "spearman_abs_weight_vs_distance", "mean_abs_weight")})
        out[name]["mean_abs_weight_beyond_20mm"] = float(mag[dist > 20].mean())
        out[name]["mean_abs_weight_within_5mm"] = float(mag[dist <= 5].mean())
    axes[1].set_yticklabels([])
    axes[0].set_ylabel("|W_eff| per connection")
    out["pair_fraction_within_10mm"] = scal["trained"].get("pair_fraction_within_10mm")
    out["long_range_mean_ratio_trained_over_initial"] = out["trained"]["mean_abs_weight_beyond_20mm"] / out["initial"]["mean_abs_weight_beyond_20mm"]
    return out


def draw_copy_bars(ax, inp) -> dict[str, Any]:
    gs = inp["copy"]["goal_slots"]["adjacent"]
    names = ["next → current", "same slot", "current → next", "decoder overlap (no W)"]
    vals = [gs["identity_similarity_forward"], gs["identity_similarity_persistence"], gs["identity_similarity_reverse"], gs["identity_similarity_overlap"]]
    colours = ["#d62728", "#4a4a4a", "#1f77b4", "#2ca02c"]
    ax.bar(range(4), vals, color=colours, width=0.62)
    ax.axhspan(-gs["null_unit_shuffle_p95"], gs["null_unit_shuffle_p95"], color="0.88", zorder=0, label="unit-shuffled W (95% band)")
    ax.axhline(gs["null_class_permutation_p95"], color="k", ls=":", lw=1, label="class-permutation null (95%)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("identity similarity\nof projected W block", fontsize=8.5)
    ax.set_ylim(min(-0.45, min(vals) - 0.1), max(1.0, max(vals) + 0.1))
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    return {k: gs[k] for k in ("identity_similarity_forward", "identity_similarity_persistence", "identity_similarity_reverse",
                               "identity_similarity_overlap", "null_unit_shuffle_p95", "null_class_permutation_p95", "null_unit_shuffle_p")}


def readout_matrix(inp) -> tuple[np.ndarray, np.ndarray, int]:
    """P(slot k decodes goal j | offset) for k = 0..2 and j = 0..3 (goal indices of the pre-reward sequence)."""
    steps = inp["steps"]
    filters, biases = np.asarray(inp["copy_arrays"]["slot_filters_raw"]), np.asarray(inp["copy_arrays"]["slot_biases"])
    logits = np.einsum("kcu,nu->knc", filters, steps["r"]) + biases[:, None, :]
    decoded = logits.argmax(2)
    offsets = np.arange(-3, 4)
    hits = np.zeros((3, N_GOALS, len(offsets)))
    counts = np.zeros(len(offsets))
    n_events = 0
    for t in np.flatnonzero(steps["reward_event"]):
        if steps["next_target"][t] != steps["goal_slots"][t, 1]:
            continue
        n_events += 1
        for j, o in enumerate(offsets):
            u = t + o
            if u < 0 or u >= len(decoded[0]) or steps["block"][u] != steps["block"][t] or steps["phase"][u] == 0:
                continue
            counts[j] += 1
            for k in range(3):
                for g in range(N_GOALS):
                    hits[k, g, j] += decoded[k, u] == steps["goal_slots"][t, g]
    with np.errstate(invalid="ignore", divide="ignore"):
        prob = hits / counts[None, None, :]
    return prob, offsets, n_events


TRANSITION_OFFSETS = np.arange(-3, 4)
TRANSITION_CACHE = "reward_transition_decoding.npz"


def transition_event_rows(steps, offsets=TRANSITION_OFFSETS) -> tuple[np.ndarray, np.ndarray]:
    """rows[event, offset] = step index of the event's step at that offset (-1 where unavailable: other block or
    instruction step); new_goal[event] = location of the goal that becomes current after the reward."""
    reward, block, phase = steps["reward_event"], steps["block"], steps["phase"]
    events = [t for t in np.flatnonzero(reward) if steps["next_target"][t] == steps["goal_slots"][t, 1]]
    rows = np.full((len(events), len(offsets)), -1, int)
    for i, t in enumerate(events):
        for j, o in enumerate(offsets):
            u = t + o
            if 0 <= u < len(reward) and block[u] == block[t] and phase[u] != 0:
                rows[i, j] = u
    return rows, steps["goal_slots"][np.asarray(events, int), 1]


def transition_decoding(steps, offsets=TRANSITION_OFFSETS) -> np.ndarray:
    """acc[fold, train offset, test offset]: a decoder of the NEW goal's location (the goal reached at the reward
    step + 1) fitted on the rates at one step relative to reward, applied to every other step relative to reward.
    Folds hold out one base configuration (the conveyor analogue's standardise/fit: L2 logistic, C = 1)."""
    rows, new_goal = transition_event_rows(steps, offsets)
    r, base = steps["r"], steps["base"]
    event_base = base[np.flatnonzero(steps["reward_event"])[:0].tolist() or [0]]  # placeholder for shape only
    event_base = base[rows[:, len(offsets) // 2]]                                # base configuration of each event
    bases = np.unique(event_base)
    acc = np.full((len(bases), len(offsets), len(offsets)), np.nan)
    for ib, b in enumerate(bases):
        train_ev, test_ev = event_base != b, event_base == b
        for j in range(len(offsets)):
            tr = rows[train_ev, j]
            keep = tr >= 0
            Xtr, _, active = jca.standardize(r[tr[keep]], r[tr[keep]])
            mean, sd = r[tr[keep]].mean(0)[active], r[tr[keep]].std(0)[active]
            clf = jca.fit(Xtr, new_goal[train_ev][keep])
            for j2 in range(len(offsets)):
                te = rows[test_ev, j2]
                keep2 = te >= 0
                if keep2.sum() == 0:
                    continue
                pred = clf.predict((r[te[keep2]][:, active] - mean) / sd)
                acc[ib, j, j2] = float(np.mean(pred == new_goal[test_ev][keep2]))
    return acc


def load_transition_decoding(inp) -> np.ndarray:
    cache = inp["analysis_root"] / OUT_DIRNAME / TRANSITION_CACHE
    if cache.is_file():
        with np.load(cache) as f:
            if np.array_equal(f["offsets"], TRANSITION_OFFSETS):
                return f["accuracy"]
    acc = transition_decoding(inp["steps"])
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, accuracy=acc, offsets=TRANSITION_OFFSETS)
    return acc


def error_propagation(steps, filters, biases, offsets=TRANSITION_OFFSETS) -> dict[str, Any]:
    """Does the current-goal slot after reward inherit what the next-goal slot held before reward, right or wrong?

    Events: reward steps t with navigation steps at t-1 and t+1 in the same block.  Split by whether the next-goal slot
    decoder read the true new goal at t-1.  Curves over offsets: P(current-goal slot reads the true new goal) for both
    groups, and P(current-goal slot reads the location the next-goal slot had read at t-1) for the wrong group.  Also the
    fraction of optimal actions in the following leg for each group (are decoder 'errors' the network's own?)."""
    logits = np.einsum("kcu,nu->knc", filters, steps["r"]) + biases[:, None, :]
    dec = logits.argmax(2)
    rew, blk, ph, slots = steps["reward_event"], steps["block"], steps["phase"], steps["goal_slots"]
    n = len(rew)
    events = np.array([t for t in np.flatnonzero(rew) if steps["next_target"][t] == slots[t, 1] and 0 < t < n - 1
                       and blk[t - 1] == blk[t] == blk[t + 1] and ph[t - 1] == 1 and ph[t + 1] == 1], int)
    pre_read, truth = dec[1, events - 1], slots[events, 1]
    wrong = pre_read != truth
    curves = {"true_goal_given_pre_correct": [], "true_goal_given_pre_wrong": [], "pre_read_given_pre_wrong": []}
    for o in offsets:
        u = events + o
        ok = (u >= 0) & (u < n)
        uc = np.clip(u, 0, n - 1)
        ok &= (blk[uc] == blk[events]) & (ph[uc] != 0)
        r0 = dec[0, uc]
        curves["true_goal_given_pre_correct"].append(float(np.mean((r0 == truth)[ok & ~wrong])))
        curves["true_goal_given_pre_wrong"].append(float(np.mean((r0 == truth)[ok & wrong])))
        curves["pre_read_given_pre_wrong"].append(float(np.mean((r0 == pre_read)[ok & wrong])))
    def leg_performance(t):
        u, vals = t + 1, []
        while u < n and blk[u] == blk[t] and not rew[u]:
            if ph[u] == 1:
                vals.append(float(steps["action_optimal"][u]))
            u += 1
        return np.mean(vals) if vals else np.nan
    perf = np.array([leg_performance(t) for t in events])
    post_read = dec[0, events + 1]
    seq = slots[events]
    wrong_is_other_goal = np.array([pre_read[i] in seq[i] for i in range(len(events))]) & wrong
    return {"offsets": np.asarray(offsets), **{k: np.asarray(v) for k, v in curves.items()},
            "n_pre_correct": int((~wrong).sum()), "n_pre_wrong": int(wrong.sum()),
            "next_leg_optimal_fraction_pre_correct": float(np.nanmean(perf[~wrong])),
            "next_leg_optimal_fraction_pre_wrong": float(np.nanmean(perf[wrong])),
            "next_leg_optimal_fraction_wrong_inherited": float(np.nanmean(perf[wrong & (post_read == pre_read)])),
            "next_leg_optimal_fraction_wrong_corrected": float(np.nanmean(perf[wrong & (post_read == truth)])),
            "n_wrong_inherited": int(np.sum(wrong & (post_read == pre_read))), "n_wrong_corrected": int(np.sum(wrong & (post_read == truth))),
            "wrong_read_is_another_goal_of_sequence": float(wrong_is_other_goal.sum() / max(wrong.sum(), 1)),
            "chance_same_read": 1 / (N_LOC - 1)}


def panel_readouts(fig, spec, inp, letter="f") -> dict[str, Any]:
    sub = GridSpecFromSubplotSpec(4, 1, subplot_spec=spec, hspace=0.2, height_ratios=[1, 1, 1, 1.5])
    prob, offsets, n_events = readout_matrix(inp)
    names = ["current-goal slot", "next-goal slot", "2nd-goal slot"]
    goal_labels = ["goal 0 (current before reward)", "goal 1 (next)", "goal 2", "goal 3"]
    axes = []
    for k in range(3):
        ax = fig.add_subplot(sub[k])
        axes.append(ax)
        ax.axvspan(-0.5, 0.5, color="gold", alpha=0.25, lw=0)
        for g in range(N_GOALS):
            ax.plot(offsets, prob[k, g], marker="o", markersize=3.2, lw=1.6, color=LEG[g], label=goal_labels[g])
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticks(offsets)
        ax.set_xticklabels([])
        ax.text(0.01, 0.9, names[k], transform=ax.transAxes, fontsize=8.5, va="top")
    axes[0].set_title(f"{letter}  Goal read-outs and the state transition around reward (n = {n_events} events)", loc="left")
    axes[0].legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2)
    axes[1].set_ylabel("fraction of events\ndecoded as that goal")
    # ---- row 4: how the state changes across the reward
    row = GridSpecFromSubplotSpec(1, 2, subplot_spec=sub[3], wspace=0.3, width_ratios=[1.15, 1])
    filters, biases = np.asarray(inp["copy_arrays"]["slot_filters_raw"]), np.asarray(inp["copy_arrays"]["slot_biases"])
    ep = error_propagation(inp["steps"], filters, biases)
    axl = fig.add_subplot(row[0])
    axl.axvspan(-0.5, 0.5, color="gold", alpha=0.25, lw=0)
    axl.plot(ep["offsets"], ep["true_goal_given_pre_correct"], marker="o", markersize=3.2, lw=1.8, color=LEG[1],
             label=f"reads new goal | next slot was right before (n = {ep['n_pre_correct']})")
    axl.plot(ep["offsets"], ep["true_goal_given_pre_wrong"], marker="o", markersize=3.2, lw=1.8, color="#d62728",
             label=f"reads new goal | next slot was wrong before (n = {ep['n_pre_wrong']})")
    axl.plot(ep["offsets"], ep["pre_read_given_pre_wrong"], marker="s", markersize=3.2, lw=1.6, ls="--", color="#d62728",
             label="reads the next slot's (wrong) pre-reward location")
    axl.axhline(ep["chance_same_read"], color="0.5", lw=0.8, ls=":")
    axl.set_ylim(0, 1.05)
    axl.set_yticks([0, 0.5, 1])
    axl.set_xticks(ep["offsets"])
    axl.set_ylabel("fraction of events", labelpad=2)
    axl.set_xlabel("steps relative to the reward step (new target from +1)", labelpad=1)
    axl.set_title("current-goal slot: inherits the next slot's content?", loc="left", fontsize=8.5, pad=3)
    axl.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.8)
    # right: linear format of the new goal's location across the transition (held-out configurations)
    acc = load_transition_decoding(inp)                       # [fold, train offset, test offset]
    mean, sem = np.nanmean(acc, 0), np.nanstd(acc, 0, ddof=1) / np.sqrt(acc.shape[0])
    show = np.flatnonzero(np.abs(TRANSITION_OFFSETS) <= 2)
    xo = TRANSITION_OFFSETS[show]
    i_pre, i_post = int(np.flatnonzero(TRANSITION_OFFSETS == -1)[0]), int(np.flatnonzero(TRANSITION_OFFSETS == 1)[0])
    own = np.array([mean[j, j] for j in range(len(TRANSITION_OFFSETS))])
    own_e = np.array([sem[j, j] for j in range(len(TRANSITION_OFFSETS))])
    axr = fig.add_subplot(row[1])
    axr.axvspan(-0.5, 0.5, color="gold", alpha=0.25, lw=0)
    axr.errorbar(xo, own[show], own_e[show], color="k", marker="o", markersize=3.2, lw=1.8, capsize=2, label="decoder fitted at that step")
    axr.errorbar(xo, mean[i_pre][show], sem[i_pre][show], color=LEG[1], marker="s", markersize=3.2, lw=1.6, ls="--", capsize=2,
                 label="decoder fitted at −1 (pre-reward format)")
    axr.axhline(1 / N_LOC, color="0.5", lw=0.8, ls=":")
    axr.set_ylim(0, 1.05)
    axr.set_yticks([0, 0.5, 1])
    axr.set_xticks(xo)
    axr.set_ylabel("decoding accuracy", labelpad=2)
    axr.set_xlabel("steps relative to reward", labelpad=1)
    axr.set_title("new goal's location (held-out configs)", loc="left", fontsize=8.5, pad=3)
    axr.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.8)
    return {"readout_probability_slot_goal_offset": prob, "offsets": offsets, "n_events": n_events, "error_propagation": ep,
            "transition_offsets": TRANSITION_OFFSETS, "transition_accuracy_train_by_test": mean, "transition_accuracy_sem": sem,
            "transition_n_folds": int(acc.shape[0]), "own_step_accuracy": own, "own_step_sem": own_e,
            "pre_format_accuracy_by_offset": mean[i_pre], "pre_format_sem_by_offset": sem[i_pre],
            "post_format_accuracy_by_offset": mean[i_post], "post_format_sem_by_offset": sem[i_post]}


def cross_position_heatmap(shift_acc: np.ndarray) -> np.ndarray:
    """Accuracy of a decoder trained for horizon h, applied `shift` positions later and tested on horizon h + d (mod 12),
    averaged over the trained horizons.  Rows d = -6..5, columns shift = 0..11.  A relative code gives a horizontal ridge at
    d = 0; a slot-locked code gives a ridge at d = -shift."""
    acc = np.asarray(shift_acc, float)        # (trained h = 1..11, shift, tested h')
    deltas = np.arange(-6, 6)
    out = np.full((len(deltas), PERIOD), np.nan)
    for j, d in enumerate(deltas):
        vals = []
        for ih in range(acc.shape[0]):
            h = ih + 1
            vals.append(acc[ih, :, (h + d) % PERIOD])
        out[j] = np.nanmean(vals, axis=0)
    return out


def panel_generalisation(fig, spec, inp, letter="g") -> dict[str, Any]:
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, width_ratios=[1.5, 1.0], wspace=0.55)
    ax1, ax2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    B, C = inp["analogue"]["B_generalisation"], inp["analogue"]["C_geometry"]
    heat = cross_position_heatmap(inp["analogue_arrays"]["shift_accuracy"])
    deltas = np.arange(-6, 6)
    shifts = np.arange(PERIOD)
    im = ax1.imshow(heat, cmap="magma", vmin=1 / N_LOC, vmax=max(float(np.nanmax(heat)), 0.3), origin="lower", aspect="auto",
                    extent=(-0.5, PERIOD - 0.5, deltas[0] - 0.5, deltas[-1] + 0.5), interpolation="nearest")
    ax1.axhline(0, color="#1f77b4", lw=1.6, ls="--", label="relative code: d = 0")
    slot_locked = ((-shifts + 6) % PERIOD) - 6
    ax1.plot(shifts, slot_locked, ls=":", color="#d62728", lw=1.6, marker="x", markersize=5, label="slot-locked code: d = −shift")
    ax1.set_xticks(shifts)
    ax1.set_yticks(deltas)
    ax1.set_xlabel("decoder applied this many positions later")
    ax1.set_ylabel("tested − trained horizon, d (mod 12; pooled over trained h)")
    ax1.set_title(f"{letter}  Cross-position decoding", loc="left")
    ax1.legend(loc="upper left", fontsize=7, frameon=False, labelcolor="w")
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.02)
    cbar.set_ticks([1 / N_LOC, 0.2, 0.3])
    cbar.set_ticklabels(["chance", "0.2", "0.3"])
    cbar.ax.set_title("accuracy", fontsize=7.5, loc="left", pad=4)
    cbar.ax.tick_params(labelsize=7)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(True)
    by_lin = np.asarray(C["mean_similarity_by_linear_distance"], float)
    by_circ = np.asarray(C["mean_similarity_by_circular_distance"], float)
    sep = np.arange(1, PERIOD)
    ax2.axvspan(9.5, 11.5, color="0.9", lw=0)
    ax2.plot(sep, by_circ[np.minimum(sep, PERIOD - sep) - 1], ls="--", color="0.5", lw=1.3, label="cyclic (mirror of 1–6)")
    ax2.plot(sep, by_lin, marker="o", color="#9467bd", lw=2, label="observed")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xticks(sep)
    ax2.set_xlabel("horizon separation (steps)")
    ax2.set_ylabel("decoder similarity (cosine)")
    ax2.set_title("similarity vs separation", loc="left", fontsize=10)
    ax2.text(10.5, ax2.get_ylim()[1] * 0.98 if ax2.get_ylim()[1] > 0 else 0.05, "wrap", ha="center", va="top", fontsize=8, color="0.4")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.92), fontsize=6.8, frameon=False, handlelength=1.6)
    ridge_relative = float(np.nanmean(heat[deltas == 0][0, 1:]))
    ridge_slot = float(np.nanmean([heat[np.flatnonzero(deltas == slot_locked[s_])[0], s_] for s_ in shifts[1:]]))
    return {"cross_position_heatmap": heat, "heatmap_deltas": deltas, "mean_accuracy_relative_ridge": ridge_relative,
            "mean_accuracy_slot_locked_ridge": ridge_slot, "relative_consistent_fraction": B["relative_consistent_fraction"],
            "absolute_consistent_fraction": B["absolute_consistent_fraction"], "similarity_by_separation": by_lin,
            "rho_linear": C["spearman_similarity_vs_linear_distance"], "rho_circular": C["spearman_similarity_vs_circular_distance"],
            "geometry": inp["analogue"]["verdict"]["geometry"]}


PANELS = (("rsa", panel_rsa, "a"), ("decoding", panel_decoding, "b"), ("generalisation", panel_generalisation, "c"), ("anatomy", panel_anatomy, "d"),
          ("connectivity", panel_connectivity, "e"), ("locality", panel_locality, "f"), ("subspace_connectivity", panel_subspace_connectivity, "g"),
          ("readouts", panel_readouts, "h"))


# --------------------------------------------------------------------------- #
# caption
# --------------------------------------------------------------------------- #
def caption(inp, numbers: dict[str, Any]) -> str:
    r, d, a, c, e, f, g, loc = (numbers[k] for k in ("rsa", "decoding", "anatomy", "connectivity", "subspace_connectivity", "readouts", "generalisation", "locality"))
    h = e["copy"]
    valid = np.asarray(r["rsa_quarter_valid"], bool)
    com = np.asarray(r["rsa_quarter_com_anchor_mm"], float)
    S = np.asarray(e["goal_slot_similarity_matrix"], float)
    prob = np.asarray(f["readout_probability_slot_goal_offset"], float)
    off = np.asarray(f["offsets"])
    before, after = off < 0, off > 0
    toff = np.asarray(f['transition_offsets'])
    ep = f['error_propagation']
    own = np.asarray(f['own_step_accuracy'])
    pre = np.asarray(f['pre_format_accuracy_by_offset'])
    post = np.asarray(f['post_format_accuracy_by_offset'])
    dyn = inp['copy']['observed_dynamics']['copy_pathway_prediction']
    mv = inp['copy']['observed_dynamics']['moved_vs_recomputed']
    return f"""# Overview figure caption — {inp['run']}

Mechanism setting: {inp['diagnostics'].get('mechanism', inp['kwargs'].get('recurrent_mode', 'legacy'))}. Single trained network, two frozen collection repeats.

**a  Local RSA (the original split-DSR gradient question).** Left: the frozen local-RSA beta for each split-DSR quarter (q0 = horizons 0–2, …, q3 = 9–11) as a function of distance from Area 25 (binned means ± s.e.m.; dashed = quarter without positive evidence). Right: centre of mass of each quarter's p90 strongest component (diamonds; hollow = no positive evidence) at the quarter's position along the horizon axis. Only quarters passing the positivity gate are RSA evidence: {', '.join(f'q{q} {com[q]:.1f} mm' for q in range(4) if valid[q])}; quarters failing the gate (all betas negative): {', '.join(f'q{q}' for q in range(4) if not valid[q]) or 'none'}; their COMs are shown hollow and crossed out and are not evidence of a representation at those horizons. The human prediction is a monotonic ventral→dorsal increase across valid quarters; it is not reproduced.

**b  Future-location decoding.** Held-out accuracy (new configurations and positions) of a decoder for the location h steps ahead (relative), of a decoder for a fixed goal slot (slot-locked), and of the current location alone; chance 1/9. Relative − slot-locked = {d['relative_minus_absolute']:+.2f} (paired p = {d['paired_p']:.0e}). Shading marks goal legs.

**c  Jensen-style cross-position decoding (Fig. 4E analogue).** Left: decoders trained for each horizon h are applied `shift` positions further along the cycle and tested on horizon h + d; accuracy is pooled over all trained horizons. A relative code produces a horizontal ridge at d = 0 (dashed), a slot-locked code a ridge along d = −shift (dotted); the ridge is a few rows thick because adjacent horizons within a leg share the target label. Mean accuracy on the relative ridge {g['mean_accuracy_relative_ridge']:.2f} vs {g['mean_accuracy_slot_locked_ridge']:.2f} on the slot-locked ridge (chance 0.11); per case, {100 * g['relative_consistent_fraction']:.0f}% of confident best-read horizons follow the relative prediction and {100 * g['absolute_consistent_fraction']:.0f}% the slot-locked one. Right: similarity between pooled horizon decoders as a function of horizon separation; a rise at separations 10–11 (grey) means the code wraps around the 12-step cycle (observed ρ with circular distance {g['rho_circular']:+.2f} vs linear {g['rho_linear']:+.2f}; geometry: {g['geometry']}). Part of the wrap is task aliasing: 11 steps ahead is the previous position in a repeating loop.

**d  Anatomy of the relative decoders (Jensen-assay panel adapted to h = 0–11).** One dot per unit and horizon at the unit's cortical surface-z coordinate, with dot size proportional to its decoder contribution (class-centred, class-normalised coefficient norm of the pooled relative decoder of the conveyor analogue, averaged over held-out-configuration folds; the same metric as the maze assay). Diamonds: contribution-weighted centre of mass per horizon. The centre of mass moves {np.ptp(np.asarray(a['com_by_h'])):.2f} mm across h = 0–11 on an axis spanning {float(np.ptp(np.asarray(inp['analogue_arrays']['axis_surface_z_mm']))):.0f} mm, with per-horizon spread (s.d.) of {float(np.mean(a['spread_sd_mm_by_h'])):.1f} mm; Spearman(h ≥ 1, COM) = {a['spearman_h_vs_com_future']:+.2f} (axis-permutation p = {a['permutation_p_two_sided']:.3f}); slope {a['com_slope_mm_per_h']:+.3f} mm per horizon (p = {a['com_slope_permutation_p']:.3f}); median pairwise unit-mass overlap {a['median_pairwise_unit_mass_overlap']:.2f} (1 = identical populations). On the distance-from-Area-25 axis the centre of mass spans {np.ptp(np.asarray(a['com_anchor_mm_by_h'])[1:]):.2f} mm across h = 1–11 (slope {a['anchor_com_slope_mm_per_h']:+.3f} mm/h, p = {a['anchor_com_slope_permutation_p']:.3f}). The horizons are carried by one largely shared population; any ordering is small relative to the spread.

**e  Recurrent connectivity.** Symmetrised |W| with units ordered by distance from Area 25 (same colour map as the community diagnostic). Spearman(|W|, distance) = {c['spearman_abs_weight_vs_distance']:+.2f}; communities beyond distance: p = {c['communities_beyond_distance_p']:.2f}. Panel f gives the before/after comparison.

**f  Locality before vs after training.** Every off-diagonal connection's |W_eff| against the geodesic distance between its two units (40 000 of {loc['n_pairs']:,} pairs drawn for display; y-axis clipped at the trained 99.5th percentile, {loc['y_axis_clip']:.3f}), for the run's initial weights (left) and the trained weights (right) on identical axes. Black: pair-count-weighted fit of mean |W| per 1 mm bin with c + A·exp(−d/λ) (non-negative least squares; the decay is only interpreted when it clearly beats a constant and carries ≥ 10 % of the weight). Initialisation imposes exp(−d/λ) with λ = {loc['imposed_lambda_mm']:.1f} mm (line_decay {inp['kwargs'].get('line_decay')} in mean-distance units); the fit recovers λ = {loc['initial']['lambda_mm']:.1f} mm (R² {loc['initial']['r2_vs_constant']:.2f}), {100 * loc['initial']['mass_fraction_within_10mm']:.0f}% of the weight within 10 mm and a near/far ratio of {loc['initial']['near_over_far_abs_weight']:.0f}. After training the profile is flat: {100 * loc['trained']['background_mass_share']:.0f}% of the weight is distance-independent, only {100 * loc['trained']['mass_fraction_within_10mm']:.0f}% lies within 10 mm (a distance-blind matrix would give {100 * loc['pair_fraction_within_10mm']:.0f}%), the near/far ratio is {loc['trained']['near_over_far_abs_weight']:.2f} and Spearman(|W|, distance) = {loc['trained']['spearman_abs_weight_vs_distance']:+.2f}; mean |W| beyond 20 mm rose from {loc['initial']['mean_abs_weight_beyond_20mm']:.1e} to {loc['trained']['mean_abs_weight_beyond_20mm']:.1e}. A small residual local excess survives (λ ≈ {loc['trained']['lambda_mm']:.1f} mm, {100 * loc['trained']['decay_mass_share']:.0f}% of the weight). In this legacy mode W is learned directly with only a weak distance penalty (dist_reg {inp['kwargs'].get('dist_reg')}), so training did not preserve the imposed locality: it replaced it with dense long-range connectivity.

**g  Connectivity between future-coding subspaces, with block statistics.** Each cell is the identity similarity (Jensen's point-biserial correlation with the identity) of the 9 × 9 block C_out W C_inᵀ, i.e. whether a rate pattern for location b in the input subspace drives the read-out of location b in the output subspace (W acts as rec_inp = W·r; subspaces are class-centred unit-norm joint decoders on raw rates). Left: goal-slot subspaces (per-pair similarities; same-slot diagonal mean {np.mean(np.diag(S)):+.2f}; next→current mean {np.mean([S[k, k + 1] for k in range(3)]):+.2f}; current→next mean {np.mean([S[k + 1, k] for k in range(3)]):+.2f}). Right: the twelve phase-resolved horizon subspaces averaged over source phase; the band next to the diagonal is dominated by within-leg phase pairs that share labels. These are static projections of the weights, not demonstrations of what the dynamics use.

Bottom: identity similarity of the projected W block for next→current, same slot, current→next and the W-free decoder overlap, against the unit-shuffled-W band and the class-permutation null. next→current {h['identity_similarity_forward']:+.2f} (unit-shuffle p = {h['null_unit_shuffle_p']:.2f}); same slot {h['identity_similarity_persistence']:+.2f}. The same-slot diagonal is compatible with recurrent self-maintenance of each slot, but this static projection does not establish that the dynamics rely on it.

**h  Goal read-outs and the state transition around reward.** Rows 1–3: for each goal-slot decoder, the fraction of reward events at which it reads each goal of the pre-reward sequence, from three steps before to three steps after the reward step. Before reward each slot reads its own goal (current {np.nanmean(prob[0, 0, before]):.2f}, next {np.nanmean(prob[1, 1, before]):.2f}); at the reward step the hand-over is under way (the current slot already reads the new goal in {prob[0, 1, off == 0][0]:.2f} of events and the old goal in {prob[0, 0, off == 0][0]:.2f}); from +1 each slot reads the following goal (current slot → goal 1: {np.nanmean(prob[0, 1, after]):.2f}; next slot → goal 2: {np.nanmean(prob[1, 2, after]):.2f}).

Row 4 asks what the transition does to the state. Left (does content carry over?): events are split by whether the next-goal slot read the true new goal one step before reward. When it did (n = {ep['n_pre_correct']}), the current-goal slot reads the new goal after reward in {ep['true_goal_given_pre_correct'][toff == 1][0]:.2f} of events; when it did not (n = {ep['n_pre_wrong']}), it reads the new goal in only {ep['true_goal_given_pre_wrong'][toff == 1][0]:.2f} and instead reads the very location the next-goal slot had held in {ep['pre_read_given_pre_wrong'][toff == 1][0]:.2f} (dashed; chance ≈ {ep['chance_same_read']:.2f}), half of this already at the reward step ({ep['pre_read_given_pre_wrong'][toff == 0][0]:.2f}). These decoder "errors" are the network's own: in the following leg it chooses the optimal action in {ep['next_leg_optimal_fraction_pre_wrong']:.2f} of steps after a wrong pre-reward read versus {ep['next_leg_optimal_fraction_pre_correct']:.2f} after a correct one, {ep['next_leg_optimal_fraction_wrong_inherited']:.2f} when the wrong location was inherited and {ep['next_leg_optimal_fraction_wrong_corrected']:.2f} when it was corrected; {100 * ep['wrong_read_is_another_goal_of_sequence']:.0f}% of the wrong reads are another goal of the same sequence (mostly the third), i.e. slot misassignments. Right (does the linear format change?): a decoder of the new goal's location is fitted on the rates at one step relative to reward and applied at the others (held-out base configurations, {f['transition_n_folds']} folds, mean ± s.e.m.; chance 1/9). Fitted at the tested step (black) it reads the location at every step, including the reward step ({own[toff == -1][0]:.2f} at −1, {own[toff == 0][0]:.2f} at 0, {own[toff == 1][0]:.2f} at +1); fitted one step before reward (blue) it still reads it at the reward step ({pre[toff == 0][0]:.2f}) but not afterwards ({pre[toff == 1][0]:.2f} at +1, {pre[toff == 2][0]:.2f} at +2). Accuracies are modest and vary across folds because the five configurations share locations only within two parity groups; a decoder fitted at +1 reads the location at the reward step ({post[toff == 0][0]:.2f}) but is step-specific ({post[toff == 2][0]:.2f} at +2) and is reported in the numbers file only.

Interpretation. The network's inputs after the instruction phase carry only the current location, the phase and a reward flag, so the new goal cannot be recomputed from the inputs; the reward can only trigger a re-expression of content held in the recurrent state. The post-reward current-goal content is inherited from the pre-reward next-goal content, errors included, which argues against re-derivation from an independent store and for a transfer of content between the relative slots; the content changes linear format across the reward, and no slot-locked (goal-indexed) code generalises across positions (b), which argues against a fixed goal-indexed store read through a moving task-state pointer, although the format test has limited power. The saved recurrent-copy dynamics add the weight-based view: the recurrent drive from the reward-step state, W·r(0), votes for the new goal in the current-goal subspace in {dyn['full_drive']:.2f} of events (chance 0.11), the drive from the pre-reward state in {dyn['full_drive_pre_reward']:.2f}, and the next→current subspace block alone in {dyn['forward_pathway']:.2f}, so the hand-over is produced by the recurrent dynamics acting on the reward-step state but is not a linear subspace-to-subspace copy. Uncertain: the route through the reward-step state (which units and inputs reshape it), whether the shared errors could instead reflect one corrupted upstream sequence representation read by both slots, and whether the reward-step state is a transient or a stable intermediate.

**Reading.** The network carries a relative, cyclic code of upcoming goal locations in an anatomically distributed population (b, c, d) and the decoded goals advance by one slot at each reward (h). Training discarded the imposed anatomical locality of the recurrent weights in favour of dense long-range connectivity (e, f). The recurrent weights show strong same-slot structure and no next→current copying (g), so a wired Jensen-style copy is not supported. Across the reward the current-goal slot inherits the next-goal slot's content, errors included, while the content changes linear format (h, row 4); with inputs that carry no goal information this favours a recurrent transfer of content between relative slots, re-expressed by the dynamics acting on the reward-step state rather than by a linear subspace copy, over recomputation from inputs or a moving pointer over fixed content. The route is not identified. Whether maintenance within a leg is self-sustained recurrence remains open. Uncertain: one seed; the RSA quarter COMs rest on small p90 components and q0 fails the positivity gate; held-out slot accuracies are modest.
"""


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def make_overview(analysis_root: Path) -> dict[str, Any]:
    inp = load_inputs(analysis_root)
    out_dir = analysis_root / OUT_DIRNAME
    out_dir.mkdir(exist_ok=True)
    numbers: dict[str, Any] = {}
    fig = plt.figure(figsize=(28, 13.5))
    grid = GridSpec(2, 4, figure=fig, left=0.035, right=0.975, top=0.95, bottom=0.07, wspace=0.3, hspace=0.32)
    for i, (name, fn, letter) in enumerate(PANELS):
        numbers[name] = fn(fig, grid[i // 4, i % 4], inp, letter)
    fig.savefig(analysis_root / "diagnostics.png", dpi=130)
    plt.close(fig)
    text = caption(inp, numbers)
    (out_dir / "diagnostics_caption.md").write_text(text)
    with open(out_dir / "diagnostics_numbers.json", "w") as handle:
        json.dump(json_ready({"run": inp["run"], **numbers}), handle, indent=2)
    return numbers




# --------------------------------------------------------------------------- #
# Supplementary: Jensen Fig. S2C (middle) analogue — one decoder per horizon, trained at one position, applied everywhere
# --------------------------------------------------------------------------- #
def single_decoder_generalisation(rs, future, position, base, train_position: int, horizons=jca.HORIZONS) -> np.ndarray:
    """acc[fold, h, p, s]: a decoder trained at cycle position `train_position` (rows of the training bases only) to
    predict the location `h` steps ahead, applied unchanged to held-out-base rows at cycle position p, scored against
    the location occupying absolute cycle slot s as seen from p, i.e. future[:, (s - p) mod 12]."""
    rs, future = np.asarray(rs, float), np.asarray(future, int)
    position, base = np.asarray(position, int), np.asarray(base, int)
    bases = np.unique(base)
    acc = np.full((len(bases), len(horizons), PERIOD, PERIOD), np.nan)
    for ib, b in enumerate(bases):
        train = (base != b) & (position == train_position)
        Xtr, _, active = jca.standardize(rs[train], rs[train])
        mean, sd = rs[train].mean(0)[active], rs[train].std(0)[active]
        tests = [(p, np.flatnonzero((base == b) & (position == p))) for p in range(PERIOD)]
        for ih, h in enumerate(horizons):
            clf = jca.fit(Xtr, future[train, h])
            for p, rows in tests:
                if not len(rows):
                    continue
                pred = clf.predict((rs[rows][:, active] - mean) / sd)
                for s_ in range(PERIOD):
                    acc[ib, ih, p, s_] = float(np.mean(pred == future[rows, (s_ - p) % PERIOD]))
    return acc


def pattern_overlap(acc: np.ndarray, train_position: int, horizons=jca.HORIZONS) -> np.ndarray:
    """Jensen's model-support statistic (pysta.utils.compute_model_support) adapted to one training position.

    For each fold and horizon, the mean accuracy over (application position p, decoded slot s) cells that the model
    predicts to be decoded correctly minus the mean over the remaining cells, excluding the training position itself.
    Relative model: (s - p) mod 12 == h.  Absolute (slot-locked) model: s == (train_position + h) mod 12.
    Returns overlap[fold, h, model] with model 0 = relative, 1 = absolute."""
    n_folds = acc.shape[0]
    out = np.full((n_folds, len(horizons), 2), np.nan)
    p_idx, s_idx = np.meshgrid(np.arange(PERIOD), np.arange(PERIOD), indexing="ij")
    keep = p_idx != train_position
    for ih, h in enumerate(horizons):
        rel = ((s_idx - p_idx) % PERIOD) == h
        ab = s_idx == (train_position + h) % PERIOD
        for im, cond in enumerate((rel, ab)):
            for f in range(n_folds):
                a = acc[f, ih]
                out[f, ih, im] = np.nanmean(a[keep & cond]) - np.nanmean(a[keep & ~cond])
    return out


def single_decoder_summary(acc: np.ndarray, train_position: int, horizons=jca.HORIZONS) -> dict[str, Any]:
    """Per horizon: where the best-decoded slot falls (relative prediction p + h versus slot-locked prediction
    train_position + h; the training position itself is excluded because both coincide) and Jensen-style pattern overlap."""
    mean = np.nanmean(acc, 0)                                   # [h, p, s]
    overlap = pattern_overlap(acc, train_position, horizons)    # [fold, h, model]
    out = {"train_position": int(train_position), "n_folds": int(acc.shape[0]), "per_horizon": {}}
    rel_total = abs_total = n_total = 0
    for ih, h in enumerate(horizons):
        rel = abs_ = n = 0
        for p in range(PERIOD):
            if p == train_position:
                continue
            best = int(np.nanargmax(mean[ih, p]))
            n += 1
            rel += best == (p + h) % PERIOD
            abs_ += best == (train_position + h) % PERIOD
        rel_total, abs_total, n_total = rel_total + rel, abs_total + abs_, n_total + n
        out["per_horizon"][int(h)] = {
            "relative_peaks": rel, "slot_locked_peaks": abs_, "n_positions": n,
            "accuracy_at_training_point": float(mean[ih, train_position, (train_position + h) % PERIOD]),
            "mean_accuracy_relative_slot": float(np.mean([mean[ih, p, (p + h) % PERIOD] for p in range(PERIOD) if p != train_position])),
            "mean_accuracy_slot_locked_slot": float(np.mean([mean[ih, p, (train_position + h) % PERIOD] for p in range(PERIOD) if p != train_position])),
            "pattern_overlap_relative": float(np.nanmean(overlap[:, ih, 0])), "pattern_overlap_relative_sem": float(stats_sem(overlap[:, ih, 0])),
            "pattern_overlap_absolute": float(np.nanmean(overlap[:, ih, 1])), "pattern_overlap_absolute_sem": float(stats_sem(overlap[:, ih, 1]))}
    fold_rel, fold_abs = np.nanmean(overlap[:, :, 0], 1), np.nanmean(overlap[:, :, 1], 1)
    out["relative_peak_fraction"] = float(rel_total / max(n_total, 1))
    out["slot_locked_peak_fraction"] = float(abs_total / max(n_total, 1))
    out["n_cases"] = int(n_total)
    out["pattern_overlap_relative_mean"] = float(fold_rel.mean())
    out["pattern_overlap_relative_sem"] = float(stats_sem(fold_rel))
    out["pattern_overlap_absolute_mean"] = float(fold_abs.mean())
    out["pattern_overlap_absolute_sem"] = float(stats_sem(fold_abs))
    out["pattern_overlap_fold_values"] = {"relative": fold_rel, "absolute": fold_abs}
    out["pattern_overlap_definition"] = ("Jensen compute_model_support adapted: mean accuracy over cells consistent with the model minus mean over "
                                         "inconsistent cells, per fold and horizon, training position excluded; folds share training rows.")
    return out


def stats_sem(values) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")


def suppl_caption(run: str, summary: dict[str, Any], n_train_rows: int, pooled: bool = False) -> str:
    p0 = summary["train_position"]
    rows = "\n".join(f"| {h} | {v['accuracy_at_training_point']:.2f} | {v['mean_accuracy_relative_slot']:.2f} | "
                     f"{v['mean_accuracy_slot_locked_slot']:.2f} | {v['relative_peaks']}/{v['n_positions']} | {v['slot_locked_peaks']}/{v['n_positions']} | "
                     f"{v['pattern_overlap_relative']:+.2f} | {v['pattern_overlap_absolute']:+.2f} |"
                     for h, v in summary["per_horizon"].items())
    pooled_note = ("" if not pooled else
                   "\n\n**Pooled variant.** This version averages the same single-position analysis over all 12 choices of the training "
                   "position (the saved `shift_accuracy` of the conveyor analogue); positions and slots are expressed relative to the "
                   "training position.  Each decoder is still trained at one position and applied unchanged at the others.")
    return f"""# Supplementary figure — single-decoder generalisation across cycle positions (Jensen Fig. S2C analogue), {run}

**Method (analogue of Jensen et al. 2025, Fig. S2C middle row).** Jensen trained a single decoder to predict location at
time 3 from activity at time 1 and applied it at every other time t, plotting the fraction of correctly predicted
locations against the decoded time; a relative ('conveyor') code makes every line peak at t + 2, an absolute code at
time 3 only.  Here the 12-step ABCD goal cycle (4 goals × 3 normalised phases) plays the role of time.  For each
horizon h (one subpanel) a single L2 logistic decoder (C = 1, balanced classes, standardised rates; the conveyor
analogue's `fit`) is trained at cycle position {p0} to predict the location h steps ahead, using only rows from the
training base configurations, and is then applied unchanged to activity at every cycle position p of the held-out
configuration.  Each line (colour = application position p) shows the fraction of correctly predicted locations when
the prediction is scored against the location occupying absolute cycle slot s (x-axis), as seen from p.  Accuracies
are averaged over {summary['n_folds']} held-out-base folds; chance is 1/9 (dotted).  The green circle marks the training point
(position {p0}, slot {p0} + h).  The x-axis wraps: slot 12 ≡ slot 0, so lines for positions with p + h ≥ 12 peak left of
the circle.  The last panel is the Jensen Fig. S2D quantification: pattern overlap = mean accuracy over cells each
model predicts to be decoded correctly minus the mean over the remaining cells (training position excluded), for the
relative model ((s − p) mod 12 = h) and the absolute/slot-locked model (s = {p0} + h); bars are fold means ± s.e.m.{pooled_note}

**Predictions.** Relative code: line p peaks at slot (p + h) mod 12, so peaks march rightwards with the colour
gradient (as in Jensen's RNN).  Slot-locked / absolute code: all lines peak at the training slot (circle), as in
Jensen's value-based agent.  Unlike Jensen, the current location is not held out (configurations are), so a decoder
can also profit from current-location information; this is why some accuracy appears at slot s = p.

**Result.** Pattern overlap, mean over horizons: relative {summary['pattern_overlap_relative_mean']:+.3f} ± {summary['pattern_overlap_relative_sem']:.3f},
absolute {summary['pattern_overlap_absolute_mean']:+.3f} ± {summary['pattern_overlap_absolute_sem']:.3f} (fold s.e.m.).  Over all horizons and application
positions ({summary['n_cases']} cases), the best-decoded slot is the relative prediction in {100 * summary['relative_peak_fraction']:.0f}% of cases and the
slot-locked prediction in {100 * summary['slot_locked_peak_fraction']:.0f}%.

| h | accuracy at training point | mean accuracy at relative slot (p + h) | mean accuracy at slot-locked slot ({p0} + h) | positions peaking at relative slot | positions peaking at slot-locked slot | overlap relative | overlap absolute |
|---|---|---|---|---|---|---|---|
{rows}

Caveats: one seed; decoders trained at a single position have only {n_train_rows} training rows per fold and each
point is scored on 32 held-out rows per fold, so the curves are far noisier than Jensen's (thousands of trials, five
RNNs) and than the position-pooled decoders of the main figure; folds share training rows; label aliasing across loops
means slot s and the same slot one loop later carry the same location in most blocks.
"""


def draw_single_decoder_figure(path: Path, title: str, subtitle: str, acc: np.ndarray, summary: dict[str, Any], train_position: int,
                               horizons=jca.HORIZONS, position_label: str = "decoder applied at cycle position p",
                               slot_label: str = "cycle position of decoded location (slot)") -> None:
    mean = np.nanmean(acc, 0)
    slots = np.arange(PERIOD)
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.6), sharex=False, sharey=False)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.08, wspace=0.26, hspace=0.45)
    for ih, h in enumerate(horizons):
        ax = axes.flat[ih]
        for p in range(PERIOD):
            ax.plot(slots, mean[ih, p], color=cmap(p / (PERIOD - 1)), lw=1.3, alpha=0.95, zorder=2 + (p == train_position))
        s0 = (train_position + h) % PERIOD
        ax.plot([s0], [mean[ih, train_position, s0]], marker="o", markersize=13, markerfacecolor="none",
                markeredgecolor="#3cb371", markeredgewidth=2.2, zorder=10, clip_on=False)
        ax.axhline(1 / N_LOC, color="0.6", lw=0.9, ls=":", zorder=1)
        v = summary["per_horizon"][int(h)]
        ax.set_title(f"h = {h}   (lines peaking at slot p + h: {v['relative_peaks']}/{v['n_positions']})", fontsize=9.5)
        ax.set_xticks(slots)
        ax.set_xlim(-0.4, PERIOD - 0.6)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        if ih // 4 == 2 or ih >= len(horizons) - 4:
            ax.set_xlabel(slot_label)
        if ih % 4 == 0:
            ax.set_ylabel("fraction correctly\npredicted location")
    # quantification panel (Jensen Fig. S2D style) in the free slot
    qax = axes.flat[len(horizons)]
    hs = np.asarray(horizons, int)
    rel = np.array([summary["per_horizon"][int(h)]["pattern_overlap_relative"] for h in hs])
    rel_e = np.array([summary["per_horizon"][int(h)]["pattern_overlap_relative_sem"] for h in hs])
    ab = np.array([summary["per_horizon"][int(h)]["pattern_overlap_absolute"] for h in hs])
    ab_e = np.array([summary["per_horizon"][int(h)]["pattern_overlap_absolute_sem"] for h in hs])
    width = 0.4
    qax.bar(hs - width / 2, rel, width, yerr=np.nan_to_num(rel_e), color="#1f77b4", error_kw={"lw": 0.8},
            label=f"relative, (s − p) mod 12 = h   (mean {summary['pattern_overlap_relative_mean']:+.2f})")
    qax.bar(hs + width / 2, ab, width, yerr=np.nan_to_num(ab_e), color="0.55", error_kw={"lw": 0.8},
            label=f"absolute, s = {train_position} + h   (mean {summary['pattern_overlap_absolute_mean']:+.2f})")
    qax.axhline(0, color="k", lw=0.8)
    qax.set_xticks(hs)
    qax.set_xlabel("horizon h")
    qax.set_ylabel("pattern overlap\n(consistent − inconsistent)")
    qax.set_title("quantification (Fig. S2D style)", fontsize=9.5)
    qax.legend(loc="upper right", fontsize=7.5, frameon=False)
    # colour key for the application position (horizontal colourbar, top right)
    cax = fig.add_axes([0.72, 0.915, 0.25, 0.013])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-0.5, PERIOD - 0.5))
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=slots)
    cbar.ax.tick_params(labelsize=7.5, length=2)
    cbar.ax.set_title(position_label, fontsize=8.5, pad=3)
    fig.text(0.06, 0.975, title, ha="left", va="center", fontsize=12.5)
    fig.text(0.06, 0.935, subtitle, ha="left", va="center", fontsize=9.3, color="0.3", linespacing=1.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_supplementary(analysis_root: Path, train_position: int = SUPPL_TRAIN_POSITION, recompute: bool = False) -> dict[str, Any]:
    out_dir = analysis_root / OUT_DIRNAME
    out_dir.mkdir(exist_ok=True)
    cache = out_dir / SUPPL_CACHE
    horizons = np.asarray(jca.HORIZONS, int)
    acc = None
    if cache.is_file() and not recompute:
        with np.load(cache) as f:
            if int(f["train_position"]) == int(train_position):
                acc, n_train = f["accuracy"], int(f["n_train_rows"])
    if acc is None:
        data = load_normalized_repeats(analysis_root)
        position, base = np.asarray(data["normalized_position"], int), np.asarray(data["base_configuration_index"], int)
        n_train = int(np.sum((position == train_position) & (base != np.unique(base)[0])))
        acc = single_decoder_generalisation(data["rs"], data["future_locations"], position, base, train_position, horizons)
        np.savez_compressed(cache, accuracy=acc, horizons=horizons, train_position=int(train_position), n_train_rows=n_train)
    summary = single_decoder_summary(acc, train_position, horizons)
    draw_single_decoder_figure(
        analysis_root / SUPPL_FIGURE,
        f"Single decoder per horizon (trained at cycle position {train_position} on \u25cb) applied at all cycle positions  \u2014  {analysis_root.name}",
        "Jensen et al. 2025 Fig. S2C analogue: a relative (conveyor-type) code moves each line's peak to slot p + h;\n"
        "a slot-locked code keeps every peak at the green circle; dotted = chance (1/9)",
        acc, summary, train_position, horizons)
    (out_dir / "suppl_caption.md").write_text(suppl_caption(analysis_root.name, summary, n_train))
    with open(out_dir / "suppl_numbers.json", "w") as handle:
        json.dump(json_ready({"run": analysis_root.name, **summary}), handle, indent=2)
    return summary


def make_supplementary_pooled(analysis_root: Path) -> dict[str, Any]:
    """Same figure from the saved conveyor-analogue `shift_accuracy` (decoders trained at every position, averaged over
    the training position; axes relative to the training position).  Written to diagnostics_new/ as a robustness check."""
    cached = jca.load_cached(analysis_root / jca.CACHE_DIRNAME)
    if cached is None:
        raise FileNotFoundError(f"{analysis_root.name}: run jensen_conveyor_analogue.py first.")
    shift_acc = np.asarray(cached[1]["shift_accuracy"], float)          # [h-1, shift, h']
    horizons = np.asarray(jca.HORIZONS, int)
    acc = np.full((1, len(horizons), PERIOD, PERIOD), np.nan)           # [fold=1, h, relative position, relative slot]
    for ih in range(len(horizons)):
        for shift in range(PERIOD):
            for h2 in range(PERIOD):
                acc[0, ih, shift, (shift + h2) % PERIOD] = shift_acc[ih, shift, h2]
    summary = single_decoder_summary(acc, 0, horizons)
    out_dir = analysis_root / OUT_DIRNAME
    draw_single_decoder_figure(
        out_dir / "suppl_single_decoder_pooled.png",
        f"Pooled variant: single-position decoders averaged over the 12 training positions  \u2014  {analysis_root.name}",
        "Same logic as diagnostics_suppl.png, from the saved conveyor-analogue shift_accuracy;\n"
        "positions and slots relative to the training position (no fold error bars)",
        acc, summary, 0, horizons, position_label="decoder applied Δp positions after the training position",
        slot_label="decoded slot relative to the training position")
    (out_dir / "suppl_caption_pooled.md").write_text(suppl_caption(analysis_root.name, summary, 128, pooled=True))
    with open(out_dir / "suppl_numbers_pooled.json", "w") as handle:
        json.dump(json_ready({"run": analysis_root.name, "variant": "pooled over training positions", **summary}), handle, indent=2)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", default=[DEFAULT_RUN], help="analysis-root basenames (default: the baseline run only)")
    parser.add_argument("--suppl-only", action="store_true", help="only (re)draw the supplementary single-decoder figure")
    parser.add_argument("--no-suppl", action="store_true", help="skip the supplementary figure")
    parser.add_argument("--train-position", type=int, default=SUPPL_TRAIN_POSITION, help="cycle position the single decoders are trained at")
    parser.add_argument("--recompute", action="store_true", help="ignore the cached supplementary decoding results")
    args = parser.parse_args(argv)
    root = REPO_ROOT / "data" / ANALYSIS_PARENT_DIRNAME
    for name in args.runs:
        print("==", name, flush=True)
        if not args.suppl_only:
            make_overview(root / name)
            print("   wrote", root / name / "diagnostics.png", "and", root / name / OUT_DIRNAME, flush=True)
        if not args.no_suppl:
            summary = make_supplementary(root / name, args.train_position, args.recompute)
            print(f"   wrote {root / name / SUPPL_FIGURE}: pattern overlap relative {summary['pattern_overlap_relative_mean']:+.3f} "
                  f"vs absolute {summary['pattern_overlap_absolute_mean']:+.3f}; relative peaks {100 * summary['relative_peak_fraction']:.0f}% "
                  f"vs slot-locked {100 * summary['slot_locked_peak_fraction']:.0f}% of {summary['n_cases']} cases", flush=True)
            pooled = make_supplementary_pooled(root / name)
            print(f"   pooled variant ({OUT_DIRNAME}/suppl_single_decoder_pooled.png): overlap relative {pooled['pattern_overlap_relative_mean']:+.3f} "
                  f"vs absolute {pooled['pattern_overlap_absolute_mean']:+.3f}; relative peaks {100 * pooled['relative_peak_fraction']:.0f}%", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
