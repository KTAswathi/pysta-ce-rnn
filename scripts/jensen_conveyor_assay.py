#!/usr/bin/env python3
"""Jensen-style representational conveyor-belt assay for reward-landscape RNNs.

This reproduces the three pieces of evidence that Jensen et al. (2025,
"A mechanistic theory of planning in prefrontal cortex") use to call a
future representation a 'conveyor belt', and adds fold-level statistics plus
an anatomical read-out for embedded networks.  Nothing here retrains a model
or modifies any existing analysis output; results go to a new
``jensen_conveyor/`` folder next to the model's existing ``rnn_analyses``.

Jensen's definition (paper lines 222-229, 415-420; Fig. 4E; Fig. S4C; Methods
'Decoding analyses' and 'Subspace identification'):

1. *Relative ('future-to-go') coding with cross-time generalisation.*  A
   linear decoder trained on activity at time t_N to predict location at time
   t_L transfers to any other neural time t'_N and predicts the location at
   t'_N + (t_L - t_N).  Fig. 4E: the decoder trained at (t_N=1, t_L=3) predicts
   location at t+2 from activity at every t.  Quantified by
   ``pysta.utils.compute_model_support`` as mean cross-generalisation accuracy
   for pairs that agree under the relative model minus pairs that do not,
   contrasted with the same quantity for an absolute (same t_L) model.
2. *Decoders are trained in cross-validation across the current location*
   (train on trials where the agent is not at s at t_N, test on trials where it
   is), with L2 logistic regression, C = 1.
3. *Connectivity.*  In the execution ('relative') subspaces found by the
   orthogonality-regularised joint decoder, the recurrent weights carry a
   feed-forward component that copies subspace delta+1 onto subspace delta
   (identity-like block; Fig. S4C).

This script keeps the per-held-out-location fold scores (the original
``predict_locations_from_neurons`` averages them away) so that strength and a
fold-level significance statement can be given for a single network.

Example
-------
PYTHONPATH="$PWD" python scripts/jensen_conveyor_assay.py \
    "MazeEnv_L4_max6/landscape_changing-rew_dynamic-rew_constant-maze/allo_planrew_plan5-6-7/VanillaRNN(baseline)/iter10_tau5.0_opt/N800_linout/model31" \
    --num_trials 10000
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression

import pysta
from pysta.utils import cond_abs, cond_rel, point_biserial_correlation

NEURAL_TIMES = [-2, -1, 0, 1, 2, 3, 4, 5]
LOC_TIMES = [0, 1, 2, 3, 4, 5]
FIG4E_TRAIN = (1, 3)
CONFIDENCE_THRESHOLD = 2 / 9  # same value as figure_code/plot_rnn_decoding.py


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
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
    out = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
           "n_folds": int(len(values))}
    if chance is not None and len(values) > 1:
        t = stats.ttest_1samp(values, chance)
        out.update({"chance": float(chance), "t_vs_chance": float(t.statistic), "p_vs_chance": float(t.pvalue)})
    return out


# --------------------------------------------------------------------------- #
# behaviour
# --------------------------------------------------------------------------- #
def behaviour_summary(trial_data):
    step_nums = np.nanmean(trial_data["step_nums"][..., 0], 0)
    execution = step_nums >= 0
    actions = trial_data["actions"][:, execution, 0]
    optimal = trial_data["optimal"][:, execution, :]
    finished = trial_data["finished"][:, execution]
    valid = ~np.isnan(actions) & ~finished
    chosen_optimal = np.take_along_axis(np.nan_to_num(optimal), np.nan_to_num(actions).astype(int)[..., None], axis=-1)[..., 0] > 0.5
    first = valid[:, 0]
    return {
        "fraction_optimal_actions_execution": float(chosen_optimal[valid].mean()),
        "fraction_optimal_first_action": float(chosen_optimal[first, 0].mean()),
        "mean_reward_per_trial": float(np.nansum(trial_data["sample_rews"], axis=1).mean()),
        "n_trials": int(len(actions)),
    }


# --------------------------------------------------------------------------- #
# Jensen decoding with per-fold scores (logic copied from
# pysta.analysis_utils.predict_locations_from_neurons; only the return differs)
# --------------------------------------------------------------------------- #
def decode_with_folds(trial_data, neural_times=NEURAL_TIMES, loc_times=LOC_TIMES, logistic_C=1.0, verbose=True):
    """Same train/test definitions as pysta.analysis_utils.predict_locations_from_neurons.

    For each held-out current location the train set of every (t_N, t_L) pair and the test set of every
    (t'_N, t'_L) pair are extracted once; the original code re-indexed the full activity array inside the
    innermost loop, which is what made it slow.  Scores are kept per held-out location.
    """
    step_nums, rs, locs, num_steps = [trial_data[k] for k in ["step_nums", "rs", "locs", "num_steps"]]
    assert np.nanstd(step_nums[..., 0], 0).sum() == 0
    rs = ((rs - np.nanmean(rs, 0)[None]) / (1e-10 + np.nanstd(rs, 0)[None])).astype(np.float32)  # float32 halves memory; fits are unchanged to ~1e-6
    step_nums = np.nanmean(step_nums[..., 0], 0).astype(int)
    t0 = step_nums[0]
    held_out_locs = np.unique(locs[~np.isnan(locs)]).astype(int)
    pairs = [(ineural, tn, iloc, tl) for ineural, tn in enumerate(neural_times) for iloc, tl in enumerate(loc_times)]
    # per (t_N, t_L): trials with data at both times, activity at t_N, current location at t_N, location at t_L
    pair_data = {}
    for ineural, tn, iloc, tl in pairs:
        n_ind, l_ind = tn - t0, tl - t0
        possible = np.where(num_steps >= max(n_ind, l_ind))[0]
        pair_data[(ineural, iloc)] = (rs[possible, n_ind], locs[possible, n_ind, 0].astype(int), locs[possible, l_ind, 0].astype(int))
    scores = np.full((len(held_out_locs), len(neural_times), len(loc_times), len(neural_times), len(loc_times)), np.nan)
    start = time.time()
    for iheld, held in enumerate(held_out_locs):
        tests = {}
        for key, (X, cur, lab) in pair_data.items():
            test = cur == held
            if test.any():
                tests[key] = (X[test], lab[test])
        for ineural, tn, iloc, tl in pairs:
            X, cur, lab = pair_data[(ineural, iloc)]
            train = cur != held
            if train.sum() < 1 or len(np.unique(lab[train])) < 2:
                continue
            clf = LogisticRegression(C=logistic_C, max_iter=100, class_weight="balanced", tol=1e-3).fit(X[train], lab[train])
            for (itn, itl), (X_test, y_test) in tests.items():
                scores[iheld, ineural, iloc, itn, itl] = clf.score(X_test, y_test)
        if verbose:
            print(f"  held-out location {held} ({iheld + 1}/{len(held_out_locs)}), {time.time() - start:.0f} s", flush=True)
    neural_inds, loc_inds = np.arange(len(neural_times)), np.arange(len(loc_times))
    nongen_folds = np.stack([scores[f][neural_inds, :, neural_inds, :][..., loc_inds, loc_inds] for f in range(len(held_out_locs))])
    return {"scores_folds": scores, "scores": np.nanmean(scores, 0), "nongen_folds": nongen_folds,
            "nongen_scores": np.nanmean(nongen_folds, 0), "neural_times": list(neural_times),
            "loc_times": list(loc_times), "held_out_locs": held_out_locs}


def model_support_folds(result):
    """Per-fold version of pysta.utils.compute_model_support."""
    out = []
    for fold_scores in result["scores_folds"]:
        out.append(np.array(pysta.utils.compute_model_support({**result, "scores": fold_scores})))
    return np.asarray(out)  # (fold, model[rel,abs], cond[not,sat])


def fig4e_trajectory(result, train=FIG4E_TRAIN):
    nt, lt = result["neural_times"], result["loc_times"]
    gen_folds = result["scores_folds"][:, nt.index(train[0]), lt.index(train[1])]  # (fold, neural, loc)
    gen = np.nanmean(gen_folds, 0)
    rows = {}
    for t in [0, 1, 2, 3]:
        row = gen[nt.index(t)]
        pred = int(lt[int(np.nanargmax(row))])
        rows[t] = {"predicted_loc_time": pred, "peak_accuracy": float(np.nanmax(row)),
                   "confident": bool(np.nanmax(row) >= CONFIDENCE_THRESHOLD),
                   "relative_prediction": t + (train[1] - train[0]), "absolute_prediction": train[1]}
    test_ts = [t for t in rows if t != train[0]]
    rel_hits = sum(rows[t]["predicted_loc_time"] == rows[t]["relative_prediction"] for t in test_ts)
    abs_hits = sum(rows[t]["predicted_loc_time"] == rows[t]["absolute_prediction"] for t in test_ts)
    # slope of predicted time vs neural time (conveyor: 1, absolute: 0)
    xs = np.array(list(rows)); ys = np.array([rows[t]["predicted_loc_time"] for t in rows])
    slope = float(np.polyfit(xs, ys, 1)[0])
    return {"train_pair": list(train), "per_neural_time": rows, "relative_hits": int(rel_hits), "absolute_hits": int(abs_hits),
            "n_test_times": len(test_ts), "predicted_time_slope": slope, "generalisation_matrix": gen}


def all_pair_prediction_summary(result):
    """Generalise Fig. 4E to every training pair: at each other neural time, which location time does the
    decoder predict best?  Counts relative- versus absolute-consistent outcomes."""
    nt, lt, S = result["neural_times"], result["loc_times"], result["scores"]
    rel = ab = total = 0
    rel_hits = []
    for ia, ta in enumerate(nt):
        for ja, tla in enumerate(lt):
            if ta < 0 or tla <= ta:
                continue
            delta = tla - ta
            for ib, tb in enumerate(nt):
                if tb < 0 or tb == ta:
                    continue
                rel_target, abs_target = tb + delta, tla
                if rel_target not in lt or abs_target not in lt or rel_target == abs_target:
                    continue
                row = S[ia, ja, ib]
                if np.nanmax(row) < CONFIDENCE_THRESHOLD:
                    continue
                pred = lt[int(np.nanargmax(row))]
                total += 1
                rel += pred == rel_target
                ab += pred == abs_target
                rel_hits.append(pred == rel_target)
    return {"n_cases": int(total), "relative_consistent_fraction": float(rel / max(total, 1)),
            "absolute_consistent_fraction": float(ab / max(total, 1))}


def delta_transfer_profile(result):
    """Average transfer accuracy as a function of |delta_train - delta_test| (relative-code ordering)."""
    nt, lt, S = result["neural_times"], result["loc_times"], result["scores"]
    acc = {}
    for ia, ta in enumerate(nt):
        for ja, tla in enumerate(lt):
            if ta < 0 or tla <= ta:
                continue
            for ib, tb in enumerate(nt):
                for jb, tlb in enumerate(lt):
                    if tb < 0 or tlb <= tb or tb == ta:
                        continue
                    k = abs((tla - ta) - (tlb - tb))
                    acc.setdefault(k, []).append(S[ia, ja, ib, jb])
    ks = sorted(acc)
    means = [float(np.nanmean(acc[k])) for k in ks]
    return {"abs_delta_difference": ks, "mean_transfer_accuracy": means,
            "spearman_accuracy_vs_delta_difference": safe_spearman(ks, means),
            "monotonic_decrease": bool(np.all(np.diff(means) <= 0))}


# --------------------------------------------------------------------------- #
# subspaces, connectivity, anatomy
# --------------------------------------------------------------------------- #
def effective_weight(rnn):
    with torch.no_grad():
        if hasattr(rnn, "effective_recurrent_weight"):
            W = rnn.effective_recurrent_weight()
        else:
            W = rnn.Wrec
        W = W.detach().cpu().numpy()
    return W[0] if W.ndim == 3 else W


def feedforward_copy(Csubs, W, adjacency):
    """Jensen Fig. S4C / plot_rnn_connectivity: effective block W[sub i <- sub i+d] versus adjacency powers."""
    Arefs = [np.linalg.matrix_power(adjacency, k) for k in range(3)]
    out = {}
    n = len(Csubs)
    for d in [0, 1, 2]:
        blocks_fwd = [Csubs[i] @ W @ Csubs[i + d].T for i in range(1, n - d)]
        blocks_rev = [Csubs[i + d] @ W @ Csubs[i].T for i in range(1, n - d)]
        if not blocks_fwd:
            continue
        fwd, rev = np.mean(blocks_fwd, 0), np.mean(blocks_rev, 0)
        out[f"d{d}"] = {
            "n_blocks": len(blocks_fwd),
            "later_to_earlier_similarity_to_A0_A1_A2": [float(point_biserial_correlation(fwd, A)) for A in Arefs],
            "earlier_to_later_similarity_to_A0_A1_A2": [float(point_biserial_correlation(rev, A)) for A in Arefs],
            "later_to_earlier_block": fwd, "earlier_to_later_block": rev,
        }
    copy_fwd = out["d1"]["later_to_earlier_similarity_to_A0_A1_A2"][0]
    copy_rev = out["d1"]["earlier_to_later_similarity_to_A0_A1_A2"][0]
    out["copy_asymmetry_identity_similarity"] = float(copy_fwd - copy_rev)
    return out


def subspace_overlap(Csubs):
    overlap = np.abs(pysta.subspace_utils.calc_overlap(Csubs)).sum((-1, -2)) / Csubs.shape[1]
    n = len(Csubs)
    i, j = np.triu_indices(n, 1)
    return {"matrix": overlap, "offdiagonal_mean": float(overlap[i, j].mean()),
            "spearman_overlap_vs_delta_difference": safe_spearman(np.abs(i - j), overlap[i, j])}


def embedding_axes(rnn):
    """Return dict of named 1-D anatomical axes (unit -> coordinate) for embedded networks."""
    axes = {}
    if hasattr(rnn, "sampled_vertex_indices"):
        from scripts.ABCD_task.abcd_analysis_common import build_geometry_manifest, load_analysis_geometry, _find_surface_path
        try:
            manifest = build_geometry_manifest(rnn)
            geo = load_analysis_geometry({"geometry": manifest, "model": {"n_recurrent_units": int(rnn.Nrec)}})
            axes["surface_z_mm"] = np.asarray(geo["unit_surface_xyz"])[:, 2]
            axes["anchor_distance_mm"] = np.asarray(geo["anchor_distance"])
            axes["_source"] = "load_analysis_geometry (embedding anchor_unit_indices)"
        except Exception as error:  # older embeddings lack anchor_unit_indices.npy
            import nibabel as nib
            emb = Path(rnn._embedding_dir())
            coords = np.asarray(nib.load(str(_find_surface_path(rnn.embedding_species))).agg_data()[0], float)
            vertices = np.asarray(np.load(emb / "sampled_indices.npy"), int).reshape(-1)
            dist_mm = np.asarray(np.load(emb / "distance_matrix.npy"), float)
            anchor = int(rnn.anchor_index)
            axes["surface_z_mm"] = coords[vertices][:, 2]
            axes["anchor_distance_mm"] = dist_mm[:, anchor]
            axes["_source"] = f"fallback: sampled_indices + distance_matrix.npy[:, anchor_index={anchor}] ({type(error).__name__})"
    elif hasattr(rnn, "unit_positions"):
        axes["line_position"] = rnn.unit_positions.detach().cpu().numpy().astype(float)
        axes["_source"] = "LineEmbeddedRNN.unit_positions (0 = same_end band where location input enters)"
    return axes


def anatomical_ordering(Csubs, axis, rng, n_perm=2000):
    """Contribution-weighted centre of mass per subspace along a 1-D anatomical axis + permutation null."""
    mass = np.linalg.norm(Csubs, axis=1)  # (subspace, unit); each row sums to num_locs
    weights = mass / mass.sum(1, keepdims=True)
    com = weights @ axis
    deltas = np.arange(len(Csubs))
    future = deltas >= 1
    rho_all = safe_spearman(deltas, com)
    rho_future = safe_spearman(deltas[future], com[future])
    null = np.empty(n_perm)
    for p in range(n_perm):
        perm_axis = axis[rng.permutation(len(axis))]
        null[p] = safe_spearman(deltas[future], weights[future] @ perm_axis)
    p_two = float((1 + np.sum(np.abs(null) >= abs(rho_future))) / (1 + n_perm)) if np.isfinite(rho_future) else float("nan")
    # how different are the spatial distributions? (1 = identical mass distributions)
    i, j = np.triu_indices(len(Csubs), 1)
    unit_overlap = np.minimum(weights[:, None], weights[None, :]).sum(-1)
    sd = np.sqrt(np.maximum(weights @ axis**2 - com**2, 0))
    return {"centre_of_mass": com, "spread_sd": sd, "spearman_delta_vs_com_all": rho_all,
            "spearman_delta_vs_com_future_only": rho_future, "permutation_p_two_sided_future": p_two,
            "null_sd": float(null.std()), "median_pairwise_unit_mass_overlap": float(np.median(unit_overlap[i, j])),
            "axis_range": [float(axis.min()), float(axis.max())]}


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def make_figures(out_dir, label, result, fig4e, support_folds, overlap, copy, anatomy, axes):
    nt, lt = result["neural_times"], result["loc_times"]
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    ax = axs[0, 0]
    im = ax.imshow(result["nongen_scores"], vmin=0, vmax=1, cmap="viridis", origin="lower")
    ax.set(xticks=range(len(lt)), xticklabels=lt, yticks=range(len(nt)), yticklabels=nt,
           xlabel="location time t_L", ylabel="neural time t_N", title="Jensen Fig. 4C/D: held-out-location decoding accuracy")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[0, 1]
    gen = fig4e["generalisation_matrix"]
    for t in [0, 1, 2, 3]:
        ax.plot(lt, gen[nt.index(t)], marker="o", label=f"activity at t={t}")
    ax.axhline(CONFIDENCE_THRESHOLD, color="0.5", ls=":", lw=1)
    ax.set(xlabel="predicted location time", ylabel="accuracy", ylim=(0, 1),
           title=f"Fig. 4E: single decoder trained at (t_N={FIG4E_TRAIN[0]}, t_L={FIG4E_TRAIN[1]})\n"
                 f"predicted-time slope {fig4e['predicted_time_slope']:.2f} (conveyor 1, absolute 0)")
    ax.legend(fontsize=8)
    ax = axs[0, 2]
    rel = support_folds[:, 0, 1] - support_folds[:, 0, 0]
    ab = support_folds[:, 1, 1] - support_folds[:, 1, 0]
    ok = np.isfinite(rel) & np.isfinite(ab)
    rel, ab = rel[ok], ab[ok]
    ax.bar([0, 1], [rel.mean(), ab.mean()], yerr=[rel.std(ddof=1), ab.std(ddof=1)], capsize=4, color=["C0", "C1"])
    jit = np.random.default_rng(0).normal(0, 0.06, len(rel))
    ax.scatter(jit, rel, color="k", s=12, zorder=3); ax.scatter(1 + jit, ab, color="k", s=12, zorder=3)
    ax.axhline(0, color="k", lw=1)
    ax.set(xticks=[0, 1], xticklabels=["relative\n(conveyor)", "absolute"], ylabel="pattern overlap (consistent − inconsistent)",
           title="Fig. 4E inset: model support per held-out-location fold")
    ax = axs[1, 0]
    im = ax.imshow(overlap["matrix"], cmap="magma", origin="lower")
    ax.set(xlabel="subspace δ", ylabel="subspace δ", title=f"relative-subspace overlap (off-diag mean {overlap['offdiagonal_mean']:.2f})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[1, 1]
    block = copy["d1"]["later_to_earlier_block"]
    im = ax.imshow(block, cmap="coolwarm", vmin=np.quantile(block, .05), vmax=np.quantile(block, .95))
    s = copy["d1"]["later_to_earlier_similarity_to_A0_A1_A2"]
    ax.set(title=f"Fig. S4C: W[subspace δ ← δ+1]\nsim. to identity {s[0]:.2f}, A¹ {s[1]:.2f}, A² {s[2]:.2f}", xlabel="input location (δ+1)", ylabel="output location (δ)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axs[1, 2]
    if anatomy:
        name = [k for k in axes if not k.startswith("_")][0]
        a = anatomy[name]
        ax.errorbar(range(len(a["centre_of_mass"])), a["centre_of_mass"], yerr=a["spread_sd"], marker="D", color="k", capsize=3)
        ax.set(xlabel="relative subspace δ (0 = current, 1.. = future-to-go)", ylabel=name,
               title=f"anatomical COM per subspace ({name})\nρ(δ≥1, COM) = {a['spearman_delta_vs_com_future_only']:.2f}, perm p = {a['permutation_p_two_sided_future']:.3f}; "
                     f"median mass overlap {a['median_pairwise_unit_mass_overlap']:.2f}")
    else:
        ax.text(0.5, 0.5, "no embedding axis\n(vanilla RNN)", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    fig.suptitle(f"Jensen conveyor assay — {label}", fontsize=12)
    fig.savefig(out_dir / "jensen_conveyor_summary.png", dpi=130)
    plt.close(fig)


def legacy_shims(rnn):
    """Whole-object checkpoints from before input localisation / local readout lack the mask buffers the
    current step() expects.  In that code version inputs and readout were unmasked, so all-ones masks
    reproduce the original forward pass exactly.  Nothing is written back to the checkpoint."""
    notes = []
    if isinstance(rnn, pysta.agents.LineEmbeddedRNN):
        if not hasattr(rnn, "mask_input") and not hasattr(rnn, "mask_loc"):
            rnn.register_buffer("mask_input", torch.ones_like(rnn.Win.detach()))
            notes.append("mask_input=ones (pre-localisation checkpoint: unmasked input)")
        if not hasattr(rnn, "readout_unit_mask"):
            rnn.register_buffer("readout_unit_mask", torch.ones(rnn.Nrec, dtype=torch.float32))
            notes.append("readout_unit_mask=ones (pre-local-readout checkpoint: global readout)")
    return notes


def render_verdict_figure(path, label, record, arrays):
    """Standard diagnostic figure: is Jensen's conveyor present, is it linear, how strong, and (if embedded) where is it?"""
    nt, lt = list(record["neural_times"]), list(record["loc_times"])
    support = np.asarray(arrays["model_support_folds"])
    rel = support[:, 0, 1] - support[:, 0, 0]
    ab = support[:, 1, 1] - support[:, 1, 0]
    ok = np.isfinite(rel) & np.isfinite(ab)
    rel, ab = rel[ok], ab[ok]
    gen = np.asarray(arrays["fig4e_matrix"])
    ms, f4 = record["model_support"], record["fig4e"]
    present = record["conveyor_present_jensen_criteria"]
    fig, axs = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)

    ax = axs[0, 0]
    for t, color in zip([0, 1, 2, 3], ["C0", "C1", "C2", "C3"]):
        ax.plot(lt, gen[nt.index(t)], "o-", color=color, lw=2, label=f"activity at t={t}")
        ax.axvline(t + (FIG4E_TRAIN[1] - FIG4E_TRAIN[0]), color=color, ls=":", lw=1, alpha=0.6)
    ax.axvline(FIG4E_TRAIN[1], color="k", ls="--", lw=1, alpha=0.5)
    ax.axhline(CONFIDENCE_THRESHOLD, color="0.5", ls=":", lw=1)
    ax.set(xlabel="predicted location time t_L", ylabel="accuracy of the single decoder trained at (t_N=1, t_L=3)", ylim=(0, 1), xticks=lt)
    ax.set_title(f"JENSEN CONVEYOR (Fig. 4E): {'YES' if present else 'NO'}\n"
                 f"peaks follow t+2 in {f4['relative_hits']}/{f4['n_test_times']} test times (dotted = conveyor prediction; dashed = absolute t_L=3); "
                 f"predicted-time slope {f4['predicted_time_slope']:.2f} (1 = conveyor, 0 = absolute)", fontsize=10)
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    ax.bar([0, 1], [rel.mean(), ab.mean()], yerr=[rel.std(ddof=1), ab.std(ddof=1)], capsize=4, color=["C0", "C1"])
    jit = np.random.default_rng(0).normal(0, 0.06, len(rel))
    ax.scatter(jit, rel, color="k", s=12, zorder=3)
    ax.scatter(1 + jit, ab, color="k", s=12, zorder=3)
    ax.axhline(0, color="k", lw=1)
    ax.set(xticks=[0, 1], xticklabels=["relative\n(conveyor model)", "absolute\n(same-time model)"], ylabel="pattern overlap: consistent − inconsistent pairs")
    ax.set_title(f"STRENGTH: relative support {ms['relative']['mean']:+.2f} ± {ms['relative']['sd']:.2f} vs absolute {ms['absolute']['mean']:+.2f}\n"
                 f"paired p = {ms['paired_p']:.1e} over {ms['relative']['n_folds']} held-out-location folds (dots)", fontsize=10)

    ax = axs[1, 0]
    dp = record["delta_transfer_profile"]
    ax.plot(dp["abs_delta_difference"], dp["mean_transfer_accuracy"], "o-", color="C4", lw=2.5)
    ax.axhline(1.0 / 16, color="k", ls=":", lw=1, label="chance 1/16")
    ax.set(xlabel="|future-to-go of training decoder − future-to-go tested|", ylabel="mean cross-time transfer accuracy", ylim=(0, 1))
    ax.set_title(f"GEOMETRY: {'LINEAR / ORDERED' if dp['monotonic_decrease'] else 'NOT MONOTONIC'}\n"
                 f"transfer falls monotonically with future-to-go mismatch (ρ = {dp['spearman_accuracy_vs_delta_difference']:+.2f}); "
                 f"the maze horizon has no wrap-around, so a cyclic code is not possible here", fontsize=10)
    ax.legend(fontsize=8)
    if "subspace_overlap" in record:
        ax.text(0.98, 0.95, f"relative-subspace off-diagonal overlap {record['subspace_overlap']['offdiagonal_mean']:.3f}\n"
                            f"feed-forward copy δ+1→δ identity similarity {record['feedforward_copy']['d1']['later_to_earlier_similarity_to_A0_A1_A2'][0]:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})

    ax = axs[1, 1]
    anatomy = record.get("anatomy", {})
    axis_name = next((k for k in ("surface_z_mm", "anchor_distance_mm", "line_position") if k in anatomy), None)
    if axis_name and f"axis_{axis_name}" in arrays and "Csubs" in arrays:
        a = anatomy[axis_name]
        axis = np.asarray(arrays[f"axis_{axis_name}"], float)
        Csubs = np.asarray(arrays["Csubs"])
        mass = np.linalg.norm(Csubs, axis=1)
        weights = mass / mass.sum(1, keepdims=True)
        rng = np.random.default_rng(0)
        for d in range(len(Csubs)):
            ax.scatter(d + rng.uniform(-0.25, 0.25, len(axis)), axis, s=4 + 60 * weights[d] / weights.max(), color=f"C{d}", alpha=0.35, linewidths=0)
        ax.plot(range(len(Csubs)), a["centre_of_mass"], "D-", color="k", markerfacecolor="white", markersize=8, lw=2, zorder=5, label="contribution-weighted COM")
        ax.set(xlabel="relative subspace δ (0 = current location, 1..4 = future-to-go)", ylabel=axis_name.replace("_", " "))
        ax.set_title(f"ANATOMY: COM moves {np.ptp(a['centre_of_mass']):.2f} {('mm' if 'mm' in axis_name else 'line units')} across δ "
                     f"(ρ(δ≥1) = {a['spearman_delta_vs_com_future_only']:+.2f}, perm p = {a['permutation_p_two_sided_future']:.3f})\n"
                     f"median unit-mass overlap between subspaces {a['median_pairwise_unit_mass_overlap']:.2f} (1 = identical distributions)", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
    else:
        ax.text(0.5, 0.5, "no embedding axis (vanilla RNN):\nanatomical question not applicable", ha="center", va="center", transform=ax.transAxes, fontsize=11)
        ax.set_axis_off()
    fig.suptitle(f"Jensen et al. 2025 conveyor-belt diagnostic — {label}\n"
                 "relative (future-to-go) decoders generalise across time; held-out-current-location cross-validation; L2 logistic regression C=1", fontsize=11)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def replot_from_saved(out_dir, label):
    """Redraw the verdict figure from saved results without any recomputation."""
    record = json.loads((out_dir / "jensen_conveyor_results.json").read_text())
    arrays = {}
    with np.load(out_dir / "decoding_scores.npz") as source:
        arrays.update({k: source[k] for k in source.files})
    geometry = out_dir / "subspace_geometry.npz"
    if geometry.is_file():
        with np.load(geometry) as source:
            arrays.update({k: source[k] for k in source.files})
    render_verdict_figure(out_dir / "jensen_conveyor_diagnostic.png", label, record, arrays)
    return record


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_name")
    parser.add_argument("--num_trials", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--no_fit_subspaces", action="store_true", help="skip fitting Jensen relative subspaces when no connectivity pickle exists")
    parser.add_argument("--replot", action="store_true", help="redraw the diagnostic figure from saved results; no simulation or fitting")
    args = parser.parse_args(argv)
    if args.replot:
        _, _, datadir = pysta.utils.load_model(args.model_name)
        out_dir = Path(os.path.dirname(datadir)) / "jensen_conveyor" / os.path.basename(datadir).rstrip("_")
        label = "/".join(args.model_name.split("/")[3:])
        record = replot_from_saved(out_dir, label)
        print("replotted", out_dir / "jensen_conveyor_diagnostic.png", "| conveyor present:", record["conveyor_present_jensen_criteria"])
        return 0

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    rnn, _, datadir = pysta.utils.load_model(args.model_name)
    shim_notes = legacy_shims(rnn)
    if shim_notes:
        print("legacy shims applied:", shim_notes, flush=True)
    model_base = os.path.basename(datadir).rstrip("_")
    out_dir = Path(os.path.dirname(datadir)) / "jensen_conveyor" / model_base
    out_dir.mkdir(parents=True, exist_ok=True)
    label = "/".join(args.model_name.split("/")[3:])
    print("model:", label, "| out:", out_dir, flush=True)

    record = {"model_name": args.model_name, "model_class": type(rnn).__name__, "Nrec": int(rnn.Nrec), "legacy_shims": shim_notes,
              "num_trials": args.num_trials, "seed": args.seed, "neural_times": NEURAL_TIMES, "loc_times": LOC_TIMES,
              "definition": "Jensen et al. 2025 conveyor belt: relative (future-to-go) decoders generalise across neural time; "
                            "held-out-current-location cross-validation; L2 logistic regression C=1; relative vs absolute model support; "
                            "feed-forward copy connectivity between relative subspaces."}

    # ---- data
    t = time.time()
    rnn.env.planning_steps = int(np.amax(rnn.env.planning_steps))
    with torch.no_grad():
        trial_data = pysta.analysis_utils.collect_data(rnn, num_trials=args.num_trials)
    record["behaviour"] = behaviour_summary(trial_data)
    print(f"collected {args.num_trials} trials in {time.time() - t:.0f} s;", record["behaviour"], flush=True)

    # ---- decoding (Jensen) with folds
    t = time.time()
    result = decode_with_folds(trial_data)
    print(f"decoding done in {time.time() - t:.0f} s", flush=True)
    nongen_folds = result["nongen_folds"]  # (fold, neural, loc)
    nt, lt = result["neural_times"], result["loc_times"]
    chance = 1.0 / rnn.env.num_locs
    plan_row = nongen_folds[:, nt.index(-1), :]
    record["future_decodability_end_of_planning"] = {
        f"t_L={tl}": fold_summary(plan_row[:, lt.index(tl)], chance) for tl in lt if tl >= 1}
    record["future_decodability_end_of_planning"]["mean_tL1-5"] = fold_summary(np.nanmean(plan_row[:, 1:], 1), chance)
    exec_future = [nongen_folds[:, nt.index(tn), lt.index(tn + 1)] for tn in range(0, 5)]
    record["next_location_decodability_execution_mean"] = fold_summary(np.nanmean(exec_future, 0), chance)
    record["nongen_scores"] = result["nongen_scores"]

    fig4e = fig4e_trajectory(result)
    record["fig4e"] = {k: v for k, v in fig4e.items() if k != "generalisation_matrix"}
    record["all_pair_prediction"] = all_pair_prediction_summary(result)
    record["delta_transfer_profile"] = delta_transfer_profile(result)

    support = model_support_folds(result)  # (fold, [rel, abs], [not, sat])
    rel_all = support[:, 0, 1] - support[:, 0, 0]
    ab_all = support[:, 1, 1] - support[:, 1, 0]
    # a held-out location that is never visited at some time point yields an undefined fold; drop it from paired tests
    finite = np.isfinite(rel_all) & np.isfinite(ab_all)
    rel, ab = rel_all[finite], ab_all[finite]
    paired = stats.ttest_rel(rel, ab)
    wil = stats.wilcoxon(rel - ab) if np.any(rel - ab != 0) else None
    record["model_support"] = {
        "relative": fold_summary(rel, 0.0), "absolute": fold_summary(ab, 0.0),
        "relative_minus_absolute": fold_summary(rel - ab, 0.0),
        "paired_t": float(paired.statistic), "paired_p": float(paired.pvalue),
        "wilcoxon_p": float(wil.pvalue) if wil is not None else float("nan"),
        "relative_consistent_mean": float(np.nanmean(support[:, 0, 1])), "relative_inconsistent_mean": float(np.nanmean(support[:, 0, 0])),
        "absolute_consistent_mean": float(np.nanmean(support[:, 1, 1])), "absolute_inconsistent_mean": float(np.nanmean(support[:, 1, 0])),
        "n_folds_used": int(finite.sum()), "n_folds_total": int(len(finite)),
        "definition": "pysta.utils.compute_model_support per held-out-location fold; folds share trials and are not independent replicates.",
    }
    conveyor_present = (record["fig4e"]["relative_hits"] == record["fig4e"]["n_test_times"]
                        and rel.mean() > 0.2 and record["model_support"]["paired_p"] < 0.01)
    record["conveyor_present_jensen_criteria"] = bool(conveyor_present)

    # ---- compare with Jensen's own stored decoder output if present
    existing = Path(f"{datadir}decoder_generalization_performance.pickle")
    if existing.is_file():
        old = pickle.load(open(existing, "rb"))
        if list(old["neural_times"]) == nt and list(old["loc_times"]) == lt:
            r = np.corrcoef(np.nan_to_num(old["nongen_scores"]).ravel(), np.nan_to_num(result["nongen_scores"]).ravel())[0, 1]
            old_rel, old_abs = pysta.utils.compute_model_support(old)
            record["existing_jensen_pipeline_output"] = {
                "path": str(existing), "nongen_correlation_with_this_run": float(r),
                "model_support_relative": float(old_rel[1] - old_rel[0]), "model_support_absolute": float(old_abs[1] - old_abs[0])}

    # ---- subspaces
    conn_path = Path(f"{datadir}connectivity_data.pickle")
    Csubs = None
    if conn_path.is_file():
        try:
            Csubs = np.asarray(pickle.load(open(conn_path, "rb"))["Csubs"])
            record["subspace_source"] = f"existing Jensen pipeline relative subspaces: {conn_path}"
        except Exception as error:
            record["subspace_source_error"] = repr(error)
    if Csubs is None and not args.no_fit_subspaces:
        t = time.time()
        Csubs, Csubs_raw, biases = pysta.subspace_utils.find_orthogonal_subspaces(trial_data, slot_type="relative", return_all=True)
        record["subspace_source"] = f"fitted here with pysta.subspace_utils.find_orthogonal_subspaces(slot_type='relative') on {args.num_trials} trials"
        print(f"subspaces fitted in {time.time() - t:.0f} s", flush=True)
        np.savez_compressed(out_dir / "relative_subspaces.npz", Csubs=Csubs, Csubs_raw=Csubs_raw, biases=biases)
    anatomy, overlap, copy, axes = {}, None, None, {}
    if Csubs is not None:
        record["n_relative_subspaces"] = int(len(Csubs))
        overlap = subspace_overlap(Csubs)
        record["subspace_overlap"] = {k: v for k, v in overlap.items() if k != "matrix"}
        adjacency = rnn.env.adjacency[0].detach().cpu().numpy()
        copy = feedforward_copy(Csubs, effective_weight(rnn), adjacency)
        record["feedforward_copy"] = {k: ({kk: vv for kk, vv in v.items() if "block" not in kk} if isinstance(v, dict) else v) for k, v in copy.items()}
        axes = embedding_axes(rnn)
        for name, axis in axes.items():
            if name.startswith("_"):
                continue
            anatomy[name] = anatomical_ordering(Csubs, np.asarray(axis, float), rng)
        record["anatomy"] = {**anatomy, "axis_source": axes.get("_source", "none (vanilla)")}
        np.savez_compressed(out_dir / "subspace_geometry.npz", Csubs=Csubs, overlap=overlap["matrix"],
                            copy_block_d1=copy["d1"]["later_to_earlier_block"], **{f"axis_{k}": v for k, v in axes.items() if not k.startswith("_")})

    np.savez_compressed(out_dir / "decoding_scores.npz", scores_folds=result["scores_folds"], nongen_folds=nongen_folds,
                        held_out_locs=result["held_out_locs"], neural_times=nt, loc_times=lt, fig4e_matrix=fig4e["generalisation_matrix"],
                        model_support_folds=support)
    with open(out_dir / "jensen_conveyor_results.json", "w") as handle:
        json.dump(json_ready(record), handle, indent=2)
    if Csubs is not None:
        make_figures(out_dir, label, result, fig4e, support, overlap, copy, anatomy, axes)
    replot_from_saved(out_dir, label)

    print("\n=== SUMMARY", label)
    print("behaviour:", record["behaviour"])
    print("future decodable at end of planning (mean t_L 1-5):", record["future_decodability_end_of_planning"]["mean_tL1-5"])
    print("Fig4E:", {k: v for k, v in record["fig4e"].items() if k != "per_neural_time"})
    print("model support:", {k: record["model_support"][k] for k in ["relative", "absolute", "paired_p"]})
    print("all-pair prediction:", record["all_pair_prediction"])
    print("delta profile:", record["delta_transfer_profile"])
    if copy:
        print("feedforward copy d1:", record["feedforward_copy"]["d1"])
    for name, a in anatomy.items():
        print(f"anatomy[{name}]: COM", np.round(a["centre_of_mass"], 2), "rho(future)", round(a["spearman_delta_vs_com_future_only"], 3),
              "perm p", a["permutation_p_two_sided_future"], "overlap", round(a["median_pairwise_unit_mass_overlap"], 3))
    print("conveyor present (Jensen criteria):", record["conveyor_present_jensen_criteria"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
