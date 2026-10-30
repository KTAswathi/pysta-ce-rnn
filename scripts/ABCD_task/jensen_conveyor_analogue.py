#!/usr/bin/env python3
"""ABCD analogue of Jensen's representational conveyor-belt assay.

THIS IS AN ANALOGUE, NOT JENSEN'S EXACT ASSAY.  The ABCD task has no
planning/execution split, no free trajectories and no absolute trial clock.
The variables are mapped as follows (see the paper's Fig. 4E and
``pysta.utils.compute_model_support``):

    Jensen                                  ABCD analogue (frozen collection)
    ----------------------------------      ---------------------------------------------
    neural time t_N                         normalized cycle position p (0..11; 4 goals x 3 phases)
    location time t_L                       cycle position of the target, s = p + h
    future-to-go delta = t_L - t_N          normalized horizon h (future_locations[:, h])
    relative model: same delta              same h at a different position p'
    absolute model: same t_L                same target slot s = (p' + h') mod 12
    held-out current location               held-out base configuration (new set of goal
                                            locations); plus held-out position for transfer.
                                            A current-location-only baseline decoder quantifies
                                            what the current location alone affords.

Four read-outs are produced from the two frozen normalized repeats only (no
collection is rerun, no frozen stage is modified):

A. Relative-vs-absolute transfer (primary; analogue of Fig. 4E model support).
   For every (held-out base b, held-out position p*, horizon h) a 'relative'
   decoder is trained on rows at other positions to predict the location h
   steps ahead, and an 'absolute' decoder is trained on rows at other positions
   to predict the location at the same target slot s = p* + h.  Both are tested
   on the identical rows (position p*, base b) with identical labels.
B. Fig. 4E-style generalisation matrix.  Decoders trained at a single
   position p and horizon h are applied to every other position p' and horizon
   h'; aggregated by shift (p' - p) mod 12, the best-predicted horizon follows
   h (conveyor) or (h - shift) mod 12 (absolute, position-locked goal slot).
C. Geometry of pooled per-horizon decoders: similarity versus linear or
   circular horizon distance (does the slot structure wrap around the loop?).
D. Anatomy: per-horizon class-centred coefficient norm per unit, centre of
   mass along surface z / anchor distance, compared to the frozen Csubs maps.

The module exposes ``compute_run`` / ``save_run`` / ``load_cached`` /
``render_diagnostic_figure`` so that ``diagnose_abcd_models.py`` can reuse a
cached result and draw the standard diagnostic figure into ``diagnostics/``.

Outputs (CLI): data/abcd_task_analyses/<run>/jensen_conveyor_analogue/
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression

from scripts.ABCD_task.abcd_analysis_common import (
    ANALYSIS_PARENT_DIRNAME,
    load_analysis_geometry,
    load_normalized_repeats,
)

PERIOD = 12
N_LOC = 9
HORIZONS = np.arange(1, PERIOD)  # future horizons; h=0 is the current location
LOGISTIC_C = 1.0
CONFIDENCE_THRESHOLD = 2 / 9  # same as Jensen's figure code
CACHE_DIRNAME = "jensen_conveyor_analogue"
DIAGNOSTIC_FIGURE = "jensen_conveyor_analogue.png"
RESULT_ARRAYS = ("relative_accuracy", "absolute_accuracy", "shift_accuracy", "decoder_similarity",
                 "pooled_coefficients", "pooled_accuracy", "current_location_baseline")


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
    if isinstance(value, Path):
        return str(value)
    return value


def safe_spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or np.ptp(x[good]) == 0 or np.ptp(y[good]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[good], y[good]).statistic)


def fold_summary(values, chance=None):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    out = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"), "n_folds": int(len(values))}
    if chance is not None and len(values) > 1:
        t = stats.ttest_1samp(values, chance)
        out.update({"chance": float(chance), "t_vs_chance": float(t.statistic), "p_vs_chance": float(t.pvalue)})
    return out


def standardize(X_train, X_test):
    mean = X_train.mean(0)
    sd = X_train.std(0)
    active = sd > 1e-12
    Xtr = (X_train[:, active] - mean[active]) / sd[active]
    Xte = (X_test[:, active] - mean[active]) / sd[active]
    return Xtr, Xte, active


def fit(X, y):
    return LogisticRegression(C=LOGISTIC_C, max_iter=200, class_weight="balanced", tol=1e-3).fit(X, y)


def accuracy(clf, X, y):
    return float(np.mean(clf.predict(X) == y)) if len(y) else float("nan")


# --------------------------------------------------------------------------- #
# A. relative vs absolute transfer (+ current-location baseline)
# --------------------------------------------------------------------------- #
def transfer_test(rs, future, position, base):
    bases = np.unique(base)
    rel = np.full((len(bases), PERIOD, len(HORIZONS)), np.nan)
    ab = np.full_like(rel, np.nan)
    for ib, b in enumerate(bases):
        for p_star in range(PERIOD):
            test = (position == p_star) & (base == b)
            for ih, h in enumerate(HORIZONS):
                y_test = future[test, h]
                train = (position != p_star) & (base != b)
                Xtr, Xte, _ = standardize(rs[train], rs[test])
                rel[ib, p_star, ih] = accuracy(fit(Xtr, future[train, h]), Xte, y_test)
                s = (p_star + h) % PERIOD
                h_prime = (s - position) % PERIOD
                train_abs = (position != p_star) & (base != b) & (h_prime >= 1)
                y_abs = future[np.flatnonzero(train_abs), h_prime[train_abs]]
                Xtr, Xte, _ = standardize(rs[train_abs], rs[test])
                ab[ib, p_star, ih] = accuracy(fit(Xtr, y_abs), Xte, y_test)
    return rel, ab


def current_location_baseline(future, position, base, current_location):
    """Accuracy a decoder of the one-hot current location alone reaches in the design-A folds (per horizon).

    Jensen holds out the current location to exclude this confound; the ABCD analogue holds out configurations,
    so the baseline is reported alongside the relative decoder instead."""
    onehot = np.eye(N_LOC)[np.asarray(current_location, int)]
    acc = np.full((len(np.unique(base)), PERIOD, len(HORIZONS)), np.nan)
    for ib, b in enumerate(np.unique(base)):
        for p_star in range(PERIOD):
            train = (position != p_star) & (base != b)
            test = (position == p_star) & (base == b)
            for ih, h in enumerate(HORIZONS):
                clf = LogisticRegression(C=LOGISTIC_C, max_iter=200, class_weight="balanced").fit(onehot[train], future[train, h])
                acc[ib, p_star, ih] = np.mean(clf.predict(onehot[test]) == future[test, h])
    return np.nanmean(acc, (0, 1))


# --------------------------------------------------------------------------- #
# B. Fig. 4E-style generalisation by position shift
# --------------------------------------------------------------------------- #
def generalisation_matrix(rs, future, position, base):
    bases = np.unique(base)
    acc = np.full((len(bases), PERIOD, len(HORIZONS), PERIOD, PERIOD), np.nan)  # [b, p, h, p', h']
    for ib, b in enumerate(bases):
        train_base, test_base = base != b, base == b
        for p in range(PERIOD):
            train = train_base & (position == p)
            tests = [(p2, test_base & (position == p2)) for p2 in range(PERIOD)]
            for ih, h in enumerate(HORIZONS):
                Xtr, _, active = standardize(rs[train], rs[train])
                clf = fit(Xtr, future[train, h])
                mean, sd = rs[train].mean(0)[active], rs[train].std(0)[active]
                for p2, test in tests:
                    pred = clf.predict((rs[test][:, active] - mean) / sd)
                    for h2 in range(PERIOD):
                        acc[ib, p, ih, p2, h2] = float(np.mean(pred == future[test, h2]))
    shift_acc = np.full((len(HORIZONS), PERIOD, PERIOD), np.nan)  # [h, shift, h']
    for ih in range(len(HORIZONS)):
        for shift in range(PERIOD):
            vals = [acc[:, p, ih, (p + shift) % PERIOD, :] for p in range(PERIOD)]
            shift_acc[ih, shift] = np.nanmean(np.concatenate(vals, 0), 0)
    return shift_acc


def generalisation_summary(shift_acc):
    rel_hits = abs_hits = total = 0
    per_h = {}
    for ih, h in enumerate(HORIZONS):
        preds = []
        for shift in range(1, PERIOD):
            row = shift_acc[ih, shift]
            best = int(np.nanargmax(row))
            preds.append(best)
            rel_target, abs_target = int(h), int((h - shift) % PERIOD)
            if rel_target == abs_target or np.nanmax(row) < CONFIDENCE_THRESHOLD:
                continue
            total += 1
            rel_hits += best == rel_target
            abs_hits += best == abs_target
        per_h[int(h)] = preds
    return {"predicted_horizon_by_shift": per_h,
            "relative_consistent_fraction": float(rel_hits / max(total, 1)),
            "absolute_consistent_fraction": float(abs_hits / max(total, 1)), "n_confident_cases": int(total)}


# --------------------------------------------------------------------------- #
# C/D. pooled per-horizon decoders: geometry and anatomy
# --------------------------------------------------------------------------- #
def pooled_horizon_decoders(rs, future, base):
    bases = np.unique(base)
    n_units = rs.shape[1]
    coefs = np.zeros((len(bases), PERIOD, N_LOC, n_units))
    acc = np.full((len(bases), PERIOD), np.nan)
    for ib, b in enumerate(bases):
        train, test = base != b, base == b
        Xtr, Xte, active = standardize(rs[train], rs[test])
        for h in range(PERIOD):
            clf = fit(Xtr, future[train, h])
            acc[ib, h] = accuracy(clf, Xte, future[test, h])
            full = np.zeros((N_LOC, n_units))
            full[np.asarray(clf.classes_, int)[:, None], np.flatnonzero(active)[None, :]] = clf.coef_
            coefs[ib, h] = full
    return coefs, acc


def decoder_similarity(coefs):
    centred = coefs - coefs.mean(2, keepdims=True)  # class gauge
    flat = centred.reshape(centred.shape[0], PERIOD, -1)
    flat = flat / np.maximum(np.linalg.norm(flat, axis=2, keepdims=True), 1e-12)
    return np.mean([f @ f.T for f in flat], 0)  # matched-class cosine between horizons, fold-averaged


def geometry_summary(sim):
    i, j = np.triu_indices(PERIOD, 1)
    lin = np.abs(i - j)
    circ = np.minimum(lin, PERIOD - lin)
    pair_sim = sim[i, j]
    wrap = (lin >= PERIOD - 2) & (circ <= 2)
    far = circ >= 5
    near = lin <= 2
    by_linear = np.array([pair_sim[lin == d].mean() for d in range(1, PERIOD)])
    by_circular = np.array([pair_sim[circ == d].mean() for d in range(1, PERIOD // 2 + 1)])
    return {"spearman_similarity_vs_linear_distance": safe_spearman(lin, pair_sim),
            "spearman_similarity_vs_circular_distance": safe_spearman(circ, pair_sim),
            "mean_similarity_linear_adjacent": float(pair_sim[near].mean()),
            "mean_similarity_wraparound_adjacent": float(pair_sim[wrap].mean()),
            "mean_similarity_far_pairs": float(pair_sim[far].mean()),
            "mean_similarity_by_linear_distance": by_linear.tolist(),
            "mean_similarity_by_circular_distance": by_circular.tolist(),
            "sim_h0_h11": float(sim[0, 11]), "sim_h0_h1": float(sim[0, 1]), "sim_h0_h6": float(sim[0, 6])}


def unit_scores(coefs):
    """Class-centred, class-normalised coefficient norm per unit and horizon (same definition as the frozen
    Csubs ``class_center_filter_map``), averaged over folds.  Shape (12, units)."""
    centred = coefs - coefs.mean(2, keepdims=True)
    norms = np.linalg.norm(centred, axis=3, keepdims=True)
    normalized = centred / np.maximum(norms, 1e-12)
    return np.linalg.norm(normalized, axis=2).mean(0)


def anatomy(score, axis, rng, n_perm=2000):
    weights = score / score.sum(1, keepdims=True)
    com = weights @ axis
    hs = np.arange(PERIOD)
    future = hs >= 1
    rho = safe_spearman(hs[future], com[future])
    null = np.array([safe_spearman(hs[future], weights[future] @ axis[rng.permutation(len(axis))]) for _ in range(n_perm)])
    p = float((1 + np.sum(np.abs(null) >= abs(rho))) / (1 + n_perm)) if np.isfinite(rho) else float("nan")
    quarter_com = weights.reshape(4, 3, -1).mean(1) @ axis
    i, j = np.triu_indices(PERIOD, 1)
    overlap = np.minimum(weights[:, None], weights[None, :]).sum(-1)
    x = hs[future] - hs[future].mean()
    slope = float((x * com[future]).sum() / (x * x).sum())
    null_slope = np.array([float((x * (weights[future] @ axis[rng.permutation(len(axis))])).sum() / (x * x).sum()) for _ in range(n_perm)])
    return {"centre_of_mass": com, "quarter_centre_of_mass": quarter_com,
            "spearman_h_vs_com_future": rho, "permutation_p_two_sided": p, "null_sd": float(null.std()),
            "com_slope_per_horizon": slope,
            "com_slope_permutation_p": float((1 + np.sum(np.abs(null_slope) >= abs(slope))) / (1 + n_perm)),
            "quarter_strictly_increasing": bool(np.all(np.diff(quarter_com) > 0)),
            "median_pairwise_unit_mass_overlap": float(np.median(overlap[i, j]))}


# --------------------------------------------------------------------------- #
# verdicts
# --------------------------------------------------------------------------- #
def conveyor_verdict(record: dict[str, Any]) -> dict[str, Any]:
    """Three plain-language calls for the diagnostic figure: relative coding, geometry, strength."""
    A, B, C = record["A_transfer"], record["B_generalisation"], record["C_geometry"]
    rel, ab = A["relative_fold"]["mean"], A["absolute_fold"]["mean"]
    gap = A["relative_minus_absolute_fold"]["mean"]
    above_baseline = A.get("relative_minus_baseline_mean_by_h")
    above_baseline = float(np.mean(above_baseline)) if above_baseline is not None else float("nan")
    relative_coding = bool(gap > 0.05 and A["paired_p"] < 0.01 and (not np.isfinite(above_baseline) or above_baseline > 0)
                           and B["relative_consistent_fraction"] > B["absolute_consistent_fraction"])
    rho_lin, rho_circ = C["spearman_similarity_vs_linear_distance"], C["spearman_similarity_vs_circular_distance"]
    wrap_gap = C["mean_similarity_wraparound_adjacent"] - C["mean_similarity_far_pairs"]
    if rho_circ < rho_lin - 0.05 and wrap_gap > 0:
        geometry = "cyclic"
    elif rho_lin < -0.3 and rho_lin <= rho_circ + 0.05:
        geometry = "linear"
    else:
        geometry = "neither"
    strength = "none"
    if relative_coding:
        strength = "strong" if gap >= 0.25 else ("moderate" if gap >= 0.12 else "weak")
    return {"relative_coding": relative_coding, "geometry": geometry, "strength": strength,
            "relative_minus_absolute": gap, "relative_minus_current_location_baseline": above_baseline,
            "relative_accuracy": rel, "absolute_accuracy": ab, "paired_p": A["paired_p"],
            "fig4e_relative_consistent_fraction": B["relative_consistent_fraction"],
            "fig4e_absolute_consistent_fraction": B["absolute_consistent_fraction"],
            "rho_linear": rho_lin, "rho_circular": rho_circ, "wraparound_minus_far_similarity": wrap_gap,
            "definition": "relative_coding: rel-abs>0.05, paired p<0.01, above current-location baseline, Fig4E relative>absolute. "
                          "geometry: cyclic if rho_circular < rho_linear-0.05 and wrap-adjacent pairs more similar than far pairs; "
                          "linear if rho_linear<-0.3 and not beaten by circular; else neither. strength by rel-abs: >=0.25 strong, >=0.12 moderate, else weak."}


# --------------------------------------------------------------------------- #
# compute / save / load / plot
# --------------------------------------------------------------------------- #
def compute_run(analysis_root: Path, seed: int = 0, verbose: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    run_name = analysis_root.name
    rng = np.random.default_rng(seed)
    data = load_normalized_repeats(analysis_root)
    rs = np.asarray(data["rs"], float)
    future = np.asarray(data["future_locations"], int)
    position = np.asarray(data["normalized_position"], int)
    base = np.asarray(data["base_configuration_index"], int)
    geometry = load_analysis_geometry(analysis_root)
    axes = {"surface_z_mm": np.asarray(geometry["unit_surface_xyz"])[:, 2], "anchor_distance_mm": np.asarray(geometry["anchor_distance"])}
    frozen = None
    csubs_path = analysis_root / "csubs" / "results.npz"
    if csubs_path.is_file():
        with np.load(csubs_path) as f:
            frozen = {k: np.asarray(f[k]) for k in ["oof_balanced_accuracy", "permutation_p_value", "future_horizon_mean_accuracy",
                                                    "future_horizon_mean_permutation_p", "primary_surface_z", "activation_pattern_surface_z",
                                                    "primary_anchor_distance", "primary_filter_map", "activation_pattern_map"]}
    record: dict[str, Any] = {"run": run_name, "n_rows": int(len(rs)), "n_units": int(rs.shape[1]), "seed": int(seed),
                              "analogue_note": __doc__.split("\n\n")[1]}

    t = time.time()
    rel, ab = transfer_test(rs, future, position, base)
    baseline = current_location_baseline(future, position, base, data["current_location"])
    fold_rel, fold_ab = np.nanmean(rel, 2).ravel(), np.nanmean(ab, 2).ravel()
    paired = stats.ttest_rel(fold_rel, fold_ab)
    rel_h = np.nanmean(rel, (0, 1))
    record["A_transfer"] = {
        "relative_accuracy_by_h": rel_h, "absolute_accuracy_by_h": np.nanmean(ab, (0, 1)),
        "current_location_baseline_by_h": baseline, "relative_minus_baseline_mean_by_h": rel_h - baseline,
        "relative_fold": fold_summary(fold_rel, 1 / N_LOC), "absolute_fold": fold_summary(fold_ab, 1 / N_LOC),
        "relative_minus_absolute_fold": fold_summary(fold_rel - fold_ab, 0.0),
        "paired_t": float(paired.statistic), "paired_p": float(paired.pvalue),
        "wilcoxon_p": float(stats.wilcoxon(fold_rel - fold_ab).pvalue) if np.any(fold_rel != fold_ab) else float("nan"),
        "n_folds": int(len(fold_rel)), "fold_definition": "(held-out base, held-out position) pairs; folds share training rows and are not independent."}
    if verbose:
        print(f"  A done {time.time() - t:.0f}s: rel {fold_rel.mean():.3f} abs {fold_ab.mean():.3f} baseline {baseline.mean():.3f} p={paired.pvalue:.2g}", flush=True)

    t = time.time()
    shift_acc = generalisation_matrix(rs, future, position, base)
    record["B_generalisation"] = generalisation_summary(shift_acc)
    if verbose:
        print(f"  B done {time.time() - t:.0f}s: rel-consistent {record['B_generalisation']['relative_consistent_fraction']:.2f} "
              f"abs-consistent {record['B_generalisation']['absolute_consistent_fraction']:.2f}", flush=True)

    t = time.time()
    coefs, pooled_acc = pooled_horizon_decoders(rs, future, base)
    sim = decoder_similarity(coefs)
    record["C_geometry"] = geometry_summary(sim)
    record["C_geometry"]["pooled_relative_accuracy_by_h"] = np.nanmean(pooled_acc, 0)
    score = unit_scores(coefs)
    record["D_anatomy"] = {name: anatomy(score, axis, rng) for name, axis in axes.items()}
    if frozen is not None:
        hs = np.arange(1, PERIOD)
        record["frozen_csubs"] = {
            "oof_balanced_accuracy": frozen["oof_balanced_accuracy"], "permutation_p_value": frozen["permutation_p_value"],
            "future_horizon_mean_accuracy": float(frozen["future_horizon_mean_accuracy"]),
            "future_horizon_mean_permutation_p": float(frozen["future_horizon_mean_permutation_p"]),
            "primary_surface_z": frozen["primary_surface_z"], "activation_pattern_surface_z": frozen["activation_pattern_surface_z"],
            "spearman_h_vs_primary_surface_z_future": safe_spearman(hs, frozen["primary_surface_z"][1:]),
            "spearman_h_vs_activation_pattern_surface_z_future": safe_spearman(hs, frozen["activation_pattern_surface_z"][1:]),
            "corr_this_unit_score_vs_frozen_primary_map": float(np.corrcoef(score.ravel(), frozen["primary_filter_map"].ravel())[0, 1]),
            "corr_this_com_z_vs_frozen_primary_surface_z": float(np.corrcoef(record["D_anatomy"]["surface_z_mm"]["centre_of_mass"], frozen["primary_surface_z"])[0, 1]),
        }
    if verbose:
        print(f"  C/D done {time.time() - t:.0f}s: ρlin {record['C_geometry']['spearman_similarity_vs_linear_distance']:.2f} "
              f"ρcirc {record['C_geometry']['spearman_similarity_vs_circular_distance']:.2f}; z-COM slope "
              f"{record['D_anatomy']['surface_z_mm']['com_slope_per_horizon']:+.3f} mm/h p {record['D_anatomy']['surface_z_mm']['com_slope_permutation_p']:.3f}", flush=True)
    record["verdict"] = conveyor_verdict(record)
    record["conveyor_analogue_present"] = record["verdict"]["relative_coding"]
    arrays = {"relative_accuracy": rel, "absolute_accuracy": ab, "shift_accuracy": shift_acc, "decoder_similarity": sim,
              "pooled_coefficients": coefs, "pooled_accuracy": pooled_acc, "current_location_baseline": baseline,
              "unit_score": score, **{f"axis_{k}": v for k, v in axes.items()}}
    return record, arrays


def save_run(out_dir: Path, record: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "results.npz", **arrays)
    with open(out_dir / "results.json", "w") as handle:
        json.dump(json_ready(record), handle, indent=2)


def load_cached(cache_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Return a saved (record, arrays) pair, upgrading older caches that lack the baseline or the verdict."""
    cache_dir = Path(cache_dir)
    if not (cache_dir / "results.json").is_file() or not (cache_dir / "results.npz").is_file():
        return None
    record = json.loads((cache_dir / "results.json").read_text())
    with np.load(cache_dir / "results.npz") as source:
        arrays = {key: source[key] for key in source.files}
    if "unit_score" not in arrays:
        key = next((k for k in arrays if k.startswith("unit_score_")), None)
        if key is None:
            return None
        arrays["unit_score"] = arrays[key]
    if "current_location_baseline" not in arrays:
        legacy = cache_dir / "current_location_baseline.npy"
        if not legacy.is_file():
            return None
        arrays["current_location_baseline"] = np.load(legacy)
    A = record["A_transfer"]
    if "current_location_baseline_by_h" not in A:
        rel_h = np.asarray(A["relative_accuracy_by_h"], float)
        A["current_location_baseline_by_h"] = arrays["current_location_baseline"].tolist()
        A["relative_minus_baseline_mean_by_h"] = (rel_h - arrays["current_location_baseline"]).tolist()
    if "mean_similarity_by_linear_distance" not in record["C_geometry"]:
        pooled_acc = record["C_geometry"].get("pooled_relative_accuracy_by_h")
        record["C_geometry"].update(geometry_summary(arrays["decoder_similarity"]))
        if pooled_acc is not None:
            record["C_geometry"]["pooled_relative_accuracy_by_h"] = pooled_acc
    if any("com_slope_per_horizon" not in entry for entry in record.get("D_anatomy", {}).values()) or not record.get("D_anatomy"):
        rng = np.random.default_rng(int(record.get("seed", 0)))
        record["D_anatomy"] = {name[len("axis_"):]: anatomy(arrays["unit_score"], np.asarray(axis, float), rng)
                               for name, axis in arrays.items() if name.startswith("axis_")}
    if "verdict" not in record:
        record["verdict"] = conveyor_verdict(record)
        record["conveyor_analogue_present"] = record["verdict"]["relative_coding"]
    return record, arrays


def render_diagnostic_figure(path: Path, run_name: str, record: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """One figure that answers: relative/conveyor coding? cyclic or linear? how strong?"""
    A, B, C, V = record["A_transfer"], record["B_generalisation"], record["C_geometry"], record["verdict"]
    rel, ab = arrays["relative_accuracy"], arrays["absolute_accuracy"]
    rel_h, ab_h = np.nanmean(rel, (0, 1)), np.nanmean(ab, (0, 1))
    rel_sd, ab_sd = np.nanstd(np.nanmean(rel, 1), 0), np.nanstd(np.nanmean(ab, 1), 0)
    baseline = np.asarray(arrays["current_location_baseline"], float)
    fig, axs = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)

    ax = axs[0, 0]
    ax.fill_between(HORIZONS, ab_h, rel_h, where=rel_h >= ab_h, color="C0", alpha=0.12, label="relative − absolute gap")
    ax.errorbar(HORIZONS, rel_h, rel_sd, marker="o", color="C0", lw=2, capsize=3, label="RELATIVE decoder (same horizon, other positions)")
    ax.errorbar(HORIZONS, ab_h, ab_sd, marker="s", color="C1", lw=2, capsize=3, label="ABSOLUTE decoder (same target slot, other positions)")
    ax.plot(HORIZONS, baseline, "^:", color="0.35", lw=1.5, label="current-location-only baseline")
    ax.axhline(1 / N_LOC, color="k", ls="--", lw=1, label="chance 1/9")
    ax.set(xlabel="normalized future horizon h (3 = same phase, next goal)", ylabel="held-out accuracy (new configuration, new position)", ylim=(0, 1),
           xticks=HORIZONS, title=("RELATIVE (CONVEYOR-TYPE) CODING: " + ("YES" if V["relative_coding"] else "NO")
                                   + f"\nrelative {V['relative_accuracy']:.2f} vs absolute {V['absolute_accuracy']:.2f}; gap {V['relative_minus_absolute']:+.2f} "
                                   f"(paired p = {V['paired_p']:.1e}, {A['n_folds']} folds); above current-location baseline by {V['relative_minus_current_location_baseline']:+.2f}"))
    ax.legend(fontsize=8, loc="upper right")

    ax = axs[0, 1]
    shift_acc = arrays["shift_accuracy"]
    shifts = np.arange(1, PERIOD)
    for h, color in ((1, "C0"), (3, "C2"), (6, "C3")):
        preds = B["predicted_horizon_by_shift"][str(h)] if str(h) in B["predicted_horizon_by_shift"] else B["predicted_horizon_by_shift"][h]
        ax.plot(shifts, preds, "o-", color=color, lw=2, label=f"decoder trained at h={h}: best-predicted horizon")
        ax.axhline(h, color=color, ls="-", lw=0.8, alpha=0.5)
        ax.plot(shifts, [(h - s) % PERIOD for s in shifts], ":", color=color, lw=1, alpha=0.8)
    ax.plot([], [], "-", color="0.4", lw=0.8, label="conveyor prediction (flat: same horizon)")
    ax.plot([], [], ":", color="0.4", lw=1, label="absolute-slot prediction (descending, wraps)")
    ax.set(xlabel="position shift between training and test position, (p' − p) mod 12", ylabel="horizon h' predicted best at the new position",
           xticks=shifts, yticks=range(PERIOD),
           title=f"Fig. 4E analogue: what does a single decoder read out at other positions?\n"
                 f"conveyor-consistent {100 * B['relative_consistent_fraction']:.0f}% vs slot-consistent {100 * B['absolute_consistent_fraction']:.0f}% of {B['n_confident_cases']} confident cases")
    ax.legend(fontsize=8, loc="upper right")

    ax = axs[1, 0]
    by_lin = np.asarray(C["mean_similarity_by_linear_distance"], float)
    by_circ = np.asarray(C["mean_similarity_by_circular_distance"], float)
    lin_d = np.arange(1, PERIOD)
    ax.plot(lin_d, by_lin, "o-", color="C4", lw=2.5, label="observed: mean decoder similarity at this LINEAR horizon distance")
    circ_of_lin = np.minimum(lin_d, PERIOD - lin_d)
    ax.plot(lin_d, by_circ[circ_of_lin - 1], "s--", color="C7", lw=1.5, label="what a purely CYCLIC code would give (mirror of distances ≤ 6)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(6, color="0.7", lw=0.8, ls=":")
    ax.set(xlabel="horizon distance |h − h'| (wrap-around pairs sit at 10–11)", ylabel="matched-class cosine between pooled decoders", xticks=lin_d,
           title=f"GEOMETRY: {V['geometry'].upper()}\nρ(similarity, linear distance) = {V['rho_linear']:+.2f};  ρ(similarity, circular distance) = {V['rho_circular']:+.2f}; "
                 f"wrap-adjacent − far similarity = {V['wraparound_minus_far_similarity']:+.3f}")
    ax.legend(fontsize=8, loc="upper right")
    inset = ax.inset_axes([0.62, 0.42, 0.36, 0.5])
    im = inset.imshow(arrays["decoder_similarity"], cmap="coolwarm", vmin=-1, vmax=1, origin="lower")
    inset.set(xticks=[0, 6, 11], yticks=[0, 6, 11], xlabel="h", ylabel="h'", title="similarity matrix", xticklabels=[0, 6, 11], yticklabels=[0, 6, 11])
    inset.tick_params(labelsize=7)

    ax = axs[1, 1]
    fold_gap = np.nanmean(rel - ab, 2).ravel()
    fold_gap_base = (np.nanmean(rel, 2) - baseline.mean()).ravel()
    ax.hist(fold_gap, bins=np.linspace(-0.3, 0.7, 26), color="C0", alpha=0.75, label="relative − absolute, per (base, position) fold")
    ax.hist(fold_gap_base, bins=np.linspace(-0.3, 0.7, 26), color="0.5", alpha=0.45, label="relative − current-location baseline, per fold")
    ax.axvline(0, color="k", lw=1.2)
    ax.axvline(fold_gap.mean(), color="C0", lw=2, ls="--")
    ax.set(xlabel="accuracy difference", ylabel="number of folds",
           title=f"STRENGTH: {V['strength'].upper()}\nmean gap {fold_gap.mean():+.2f} ± {fold_gap.std(ddof=1):.2f} SD across {len(fold_gap)} folds; "
                 f"{100 * np.mean(fold_gap > 0):.0f}% of folds positive; pooled relative decodability h≥1 = {np.mean(C['pooled_relative_accuracy_by_h'][1:]):.2f} (chance 0.11)")
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Does the ABCD network carry Jensen-style relative (conveyor) future coding?  {run_name}\n"
                 "ANALOGUE of Jensen et al. 2025 Fig. 4E / model support: cycle position ↔ neural time, normalized horizon ↔ future-to-go, "
                 "target slot ↔ absolute time; held-out configuration + position", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(out_dir, run_name, record, arrays):
    """Original four-panel overview (kept for the CLI output folder)."""
    A, B, C = record["A_transfer"], record["B_generalisation"], record["C_geometry"]
    rel, ab, shift_acc, sim = arrays["relative_accuracy"], arrays["absolute_accuracy"], arrays["shift_accuracy"], arrays["decoder_similarity"]
    frozen = record.get("frozen_csubs")
    fig, axs = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    ax = axs[0, 0]
    ax.plot(HORIZONS, np.nanmean(rel, (0, 1)), "o-", label="relative decoder (same h, other positions)")
    ax.plot(HORIZONS, np.nanmean(ab, (0, 1)), "s--", label="absolute decoder (same target slot, other positions)")
    ax.plot(HORIZONS, arrays["current_location_baseline"], "^:", color="0.35", label="current-location-only baseline")
    if frozen is not None:
        ax.plot(np.arange(PERIOD), frozen["oof_balanced_accuracy"], "x:", color="0.6", label="frozen Csubs (pooled relative, balanced acc.)")
    ax.axhline(1 / N_LOC, color="k", ls=":", lw=1)
    ax.set(xlabel="normalized horizon h", ylabel="held-out accuracy (position p*, base b)", ylim=(0, 1), title="A. relative vs absolute transfer")
    ax.legend(fontsize=8)
    ax = axs[0, 1]
    diff = np.nanmean(rel - ab, 2).ravel()
    ax.hist(diff, bins=20, color="C0", alpha=.8)
    ax.axvline(0, color="k")
    ax.set(xlabel="relative − absolute accuracy (per (base, position) fold, mean over h)", ylabel="folds", title="A. fold-level difference")
    ax = axs[0, 2]
    for h in [1, 3, 6]:
        preds = B["predicted_horizon_by_shift"][h] if h in B["predicted_horizon_by_shift"] else B["predicted_horizon_by_shift"][str(h)]
        ax.plot(range(1, PERIOD), preds, "o-", label=f"trained h={h}")
        ax.plot(range(1, PERIOD), [(h - s) % PERIOD for s in range(1, PERIOD)], ":", color="0.6")
    ax.set(xlabel="position shift (p' − p) mod 12", ylabel="best-predicted horizon h'", title="B. Fig. 4E analogue\n(flat = conveyor/relative; dotted = absolute slot)")
    ax.legend(fontsize=8)
    ax = axs[1, 0]
    im = ax.imshow(sim, cmap="coolwarm", vmin=-1, vmax=1, origin="lower")
    ax.set(xlabel="horizon", ylabel="horizon", title=f"C. decoder similarity\nρ linear {C['spearman_similarity_vs_linear_distance']:.2f}, ρ circular {C['spearman_similarity_vs_circular_distance']:.2f}")
    fig.colorbar(im, ax=ax, fraction=.046)
    ax = axs[1, 1]
    im = ax.imshow(shift_acc[2].T, cmap="viridis", vmin=0, vmax=1, origin="lower")
    ax.set(xlabel="position shift", ylabel="tested horizon h'", title="B. decoder trained at h=3: accuracy by shift and h'")
    fig.colorbar(im, ax=ax, fraction=.046)
    ax = axs[1, 2]
    for name, a in record["D_anatomy"].items():
        ax.plot(range(PERIOD), a["centre_of_mass"], "D-", label=f"{name}: slope {a['com_slope_per_horizon']:+.3f} mm/h, p={a['com_slope_permutation_p']:.3f}")
    if frozen is not None:
        ax.plot(range(PERIOD), frozen["primary_surface_z"], "x:", color="0.4", label="frozen Csubs primary surface z")
    ax.set(xlabel="horizon h", ylabel="contribution-weighted centre of mass (mm)", title="D. anatomical COM per horizon")
    ax.legend(fontsize=8)
    fig.suptitle(f"Jensen conveyor analogue (ABCD) — {run_name}", fontsize=12)
    fig.savefig(out_dir / "summary.png", dpi=130)
    plt.close(fig)


def analyse_run(analysis_root: Path, seed: int = 0, out_dir: Path | None = None, verbose: bool = True) -> dict[str, Any]:
    analysis_root = Path(analysis_root)
    out_dir = Path(out_dir) if out_dir is not None else analysis_root / CACHE_DIRNAME
    record, arrays = compute_run(analysis_root, seed, verbose=verbose)
    save_run(out_dir, record, arrays)
    plot_summary(out_dir, analysis_root.name, record, arrays)
    render_diagnostic_figure(out_dir / DIAGNOSTIC_FIGURE, analysis_root.name, record, arrays)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="analysis roots (default: every run with two repeats and frozen csubs)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replot", action="store_true", help="redraw figures from cached results without refitting")
    args = parser.parse_args(argv)
    root = REPO_ROOT / "data" / ANALYSIS_PARENT_DIRNAME
    if args.runs:
        roots = [Path(r).resolve() if Path(r).is_absolute() else (root / r).resolve() for r in args.runs]
    else:
        roots = sorted(p for p in root.iterdir() if (p / "trial_collection" / "repeat_02" / "normalized_navigation.npz").is_file()
                       and (p / "csubs" / "results.npz").is_file())
    for analysis_root in roots:
        print("==", analysis_root.name, flush=True)
        try:
            if args.replot:
                cached = load_cached(analysis_root / CACHE_DIRNAME)
                if cached is None:
                    print("  no cache; skipping", flush=True)
                    continue
                record, arrays = cached
                save_run(analysis_root / CACHE_DIRNAME, record, arrays)
                plot_summary(analysis_root / CACHE_DIRNAME, analysis_root.name, record, arrays)
                render_diagnostic_figure(analysis_root / CACHE_DIRNAME / DIAGNOSTIC_FIGURE, analysis_root.name, record, arrays)
            else:
                analyse_run(analysis_root, args.seed)
        except Exception as error:  # keep going across runs
            print("  FAILED:", repr(error), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
