#!/usr/bin/env python3
"""ABCD analogue of Jensen's recurrent subspace-copying analysis (Fig. S4C).

Jensen et al. 2025 project the recurrent weights into the orthonormal coordinate system
of their execution subspaces, ``Csubs[d] @ Wrec @ Csubs[d+1].T``, and report that the
block mapping subspace delta+1 onto subspace delta resembles the identity: the same
location identity is copied from a farther-future subspace to a nearer one.

Orientation (verified against ``pysta.agents``): the network computes ``rec_inp = W @ r``
with ``W[i, j]`` the weight from source unit j to destination unit i, acting on the
firing rates ``r`` (not on z).  For unit-norm decoder directions ``c_out,a`` (location a
in the output subspace) and ``c_in,b`` (location b in the input subspace), the entry
``M[a, b] = c_out,a^T W c_in,b`` is the drive onto the output read-out direction of
location a produced by a unit rate pattern along the input direction of location b.
Rows are therefore output locations (nearer future), columns input locations (farther
future), exactly as in Jensen's ``Csubs[i] @ Wrec @ Csubs[i+1].T``.

Why the existing ABCD decoders are not reused: the pooled per-horizon decoders of the
Jensen analogue are fitted on *standardised* features (so their coefficient vectors
live in z-scored unit space, not the rate space W acts on), are not orthogonality
regularised, and pool all cycle positions so that one "horizon" mixes within-leg and
goal-transition relationships.  Here the frozen repository's joint multinomial decoder
(``abcd_csubs_decoder.fit_original_joint_csubs``, L2/L1 + overlap penalty, as in
Jensen) is refitted on raw rates of active units, class-centred per subspace and unit
normalised, for three bases:

* goal-slot basis (4 slots: current goal location and the next three goal locations;
  labels are mutually exclusive within a row, so no phase repetition can fake a copy);
* phase-resolved horizon bases (one fit per source phase, 12 normalized horizons), in
  which every adjacent pair (h <- h+1) is deterministically a goal transition
  (phase 2 -> 0), a clean within-leg step (0 -> 1) or a label-repetition-confounded
  within-leg step (1 -> 2: the two midpoint samples share one location in ~70% of rows
  because legs are short); (h <- h+3) pairs compare the same phase of consecutive legs;
* a pooled (phase-mixed) horizon basis, i.e. what a naive transfer of Jensen's analysis
  would use, reported for comparison only.

Controls: reverse-direction blocks, same-subspace blocks (persistence), the W-free
subspace overlap ``C_out C_in^T`` (a diagonal there means the decoders themselves
overlap and any self-coupling would look like copying), copying beyond that overlap
(residual after regressing M on the overlap), a unit-shuffled-W null (destroys the
alignment between weights and decoder directions while keeping W's spectrum) and a
class-permutation null for the identity statistic.  Wrap-around pairs (slot 3 <- 0,
horizon 11 <- 0) are reported separately because the collected sequence shows that the
path repeats across loops in ~88% of rows (horizon 11 aliases the previous position).

Observed-dynamics tests (clearly separate from connectivity) use the per-step block
stores of the frozen collection and the goal-slot decoders: reward-aligned hand-off
curves (does the next-goal content appear in the current-goal slot after reward?),
copy-pathway prediction (does ``M`` applied to the observed slot-1 content at the
reward predict the new target?), and an event-wise residual correlation between
pre-reward slot-1 and post-reward slot-0 strength (moved signal vs recomputed).

Outputs: ``<run>/jensen_conveyor_analogue/recurrent_subspace_copy.{png,json,npz}``.
Nothing frozen is rerun or modified.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.ABCD_task.abcd_analysis_common import ANALYSIS_PARENT_DIRNAME, load_normalized_repeats

N_LOC = 9
PERIOD = 12
N_GOALS = 4
PHASES = 3
CACHE_DIRNAME = "jensen_conveyor_analogue"
OUTPUT_STEM = "recurrent_subspace_copy"
FIT_SETTINGS = dict(L2_alpha=1e-3, overlap_alpha=2e-3, L1_alpha=1e-4, warmup=500, max_iters=2000, atol=1e-3, rtol=2e-4, lrate=5e-3,
                    overlap_mode="raw_dot", device_name="cpu")
IDENTITY_SIMILARITY_GATE = 0.2
EVENT_WINDOW = 3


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


# --------------------------------------------------------------------------- #
# statistics on 9x9 blocks
# --------------------------------------------------------------------------- #
def identity_similarity(block: np.ndarray) -> float:
    """Jensen's point-biserial correlation of the block with the identity (NaN for a constant block)."""
    block = np.asarray(block, float)
    if block.ndim != 2 or block.shape[0] != block.shape[1]:
        raise ValueError("identity_similarity expects a square block.")
    if not np.all(np.isfinite(block)) or block.std() == 0:
        return float("nan")
    eye = np.eye(len(block), dtype=bool)
    n_pos, n_neg = eye.sum(), (~eye).sum()
    return float((block[eye].mean() - block[~eye].mean()) / block.std() * np.sqrt(n_pos * n_neg / block.size ** 2))


def diagonal_z(block: np.ndarray) -> float:
    block = np.asarray(block, float)
    eye = np.eye(len(block), dtype=bool)
    off = block[~eye]
    if not np.all(np.isfinite(block)) or off.std() == 0:
        return float("nan")
    return float((block[eye].mean() - off.mean()) / off.std())


def permutation_p(observed: float, null: np.ndarray) -> float:
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or len(null) == 0:
        return float("nan")
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


# --------------------------------------------------------------------------- #
# bases
# --------------------------------------------------------------------------- #
def fit_joint_basis(X: np.ndarray, labels: np.ndarray, seed: int) -> dict[str, Any]:
    """Jensen-style joint multinomial decoders (frozen repository implementation) on raw rates."""
    from scripts.ABCD_task.abcd_csubs_decoder import fit_original_joint_csubs

    labels = np.asarray(labels, int)
    with contextlib.redirect_stdout(io.StringIO()):
        fit = fit_original_joint_csubs(rs=np.asarray(X, np.float32), future_locations=labels, future_valid=np.ones_like(labels, bool),
                                       future_lags=np.arange(labels.shape[1]), fit_seed=seed, **FIT_SETTINGS)
    return {"filters_raw": np.asarray(fit["Csubs_raw"], float), "biases": np.asarray(fit["biases"], float)[:, :, 0],
            "training_accuracy": np.asarray(fit["training_accuracy"], float), "iterations": int(fit["iterations_run"])}


def prepare_directions(filters_raw: np.ndarray, centre: bool = True) -> np.ndarray:
    """Class-centre each subspace's filters (multinomial gauge) and unit-normalise every (subspace, location) vector.

    Zero-norm vectors are left at zero (reported upstream) instead of producing NaNs."""
    filters = np.asarray(filters_raw, float)
    if filters.ndim != 3 or filters.shape[1] != N_LOC:
        raise ValueError(f"filters must have shape (subspaces, {N_LOC}, units).")
    if centre:
        filters = filters - filters.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(filters, axis=2, keepdims=True)
    return np.divide(filters, norms, out=np.zeros_like(filters), where=norms > 1e-12)


def held_out_accuracy(X: np.ndarray, labels: np.ndarray, base: np.ndarray, seed: int) -> np.ndarray:
    """Leave-base-out accuracy of the joint basis (so the basis is known to generalise before it is projected)."""
    accs = []
    for b in np.unique(base):
        train, test = base != b, base == b
        fit = fit_joint_basis(X[train], labels[train], seed)
        logits = np.einsum("lcu,nu->lnc", fit["filters_raw"], X[test]) + fit["biases"][:, None, :]
        accs.append([float(np.mean(logits[k].argmax(1) == labels[test, k])) for k in range(labels.shape[1])])
    return np.mean(accs, axis=0)


# --------------------------------------------------------------------------- #
# projections
# --------------------------------------------------------------------------- #
def project(C_out: np.ndarray, C_in: np.ndarray, W: np.ndarray) -> np.ndarray:
    """M[a, b] = c_out,a^T W c_in,b : rows = output (nearer-future) locations, columns = input (farther-future) locations."""
    C_out, C_in, W = np.asarray(C_out, float), np.asarray(C_in, float), np.asarray(W, float)
    if C_out.shape != (N_LOC, W.shape[0]) or C_in.shape != (N_LOC, W.shape[1]) or W.shape[0] != W.shape[1]:
        raise ValueError("Direction matrices must be (9, units) and W (units, units).")
    return C_out @ W @ C_in.T


def block_statistics(C: np.ndarray, W: np.ndarray, pairs: list[tuple[int, int]], rng: np.random.Generator,
                     n_unit_perm: int = 200, n_class_perm: int = 2000) -> dict[str, Any]:
    """Average projected block over (out, in) pairs with reverse, persistence, overlap and null controls."""
    forward = np.mean([project(C[o], C[i], W) for o, i in pairs], axis=0)
    reverse = np.mean([project(C[i], C[o], W) for o, i in pairs], axis=0)
    persist = np.mean([project(C[o], C[o], W) for o, _ in pairs], axis=0)
    overlap = np.mean([C[o] @ C[i].T for o, i in pairs], axis=0)
    eye = np.eye(N_LOC, dtype=bool)
    # copying beyond decoder overlap: regress M on the overlap block entrywise
    design = np.column_stack([np.ones(N_LOC * N_LOC), overlap.ravel()])
    coefficients, _, _, _ = np.linalg.lstsq(design, forward.ravel(), rcond=None)
    residual = (forward.ravel() - design @ coefficients).reshape(N_LOC, N_LOC)
    # unit-shuffled W null: destroys weight/direction alignment, preserves W's entries
    null_unit = np.empty(n_unit_perm)
    for k in range(n_unit_perm):
        perm = rng.permutation(W.shape[0])
        W_perm = W[perm][:, perm]
        null_unit[k] = identity_similarity(np.mean([project(C[o], C[i], W_perm) for o, i in pairs], axis=0))
    # class-permutation null: random relabelling of the input subspace's classes
    null_class = np.empty(n_class_perm)
    for k in range(n_class_perm):
        null_class[k] = identity_similarity(forward[:, rng.permutation(N_LOC)])
    fwd_sim = identity_similarity(forward)
    return {
        "pairs": [[int(o), int(i)] for o, i in pairs], "n_pairs": len(pairs),
        "forward": forward, "reverse": reverse, "persistence": persist, "overlap": overlap, "residual_beyond_overlap": residual,
        "identity_similarity_forward": fwd_sim, "identity_similarity_reverse": identity_similarity(reverse),
        "identity_similarity_persistence": identity_similarity(persist), "identity_similarity_overlap": identity_similarity(overlap),
        "identity_similarity_beyond_overlap": identity_similarity(residual),
        "diagonal_z_forward": diagonal_z(forward), "diagonal_z_reverse": diagonal_z(reverse),
        "forward_minus_reverse": fwd_sim - identity_similarity(reverse),
        "mean_diagonal_forward": float(forward[eye].mean()), "mean_offdiagonal_forward": float(forward[~eye].mean()),
        "null_unit_shuffle": null_unit, "null_unit_shuffle_mean": float(np.nanmean(null_unit)), "null_unit_shuffle_sd": float(np.nanstd(null_unit)),
        "null_unit_shuffle_p": permutation_p(fwd_sim, null_unit), "null_unit_shuffle_p95": float(np.nanpercentile(null_unit, 95)),
        "null_class_permutation": null_class, "null_class_permutation_p": permutation_p(fwd_sim, null_class),
        "null_class_permutation_p95": float(np.nanpercentile(null_class, 95)),
        "reverse_p_unit_shuffle": permutation_p(identity_similarity(reverse), null_unit),
    }


def summarise_block(stats: Mapping[str, Any]) -> dict[str, Any]:
    keep = [k for k in stats if not isinstance(stats[k], np.ndarray)]
    out = {k: stats[k] for k in keep}
    fwd = stats["identity_similarity_forward"]
    out["identity_like_copy"] = bool(np.isfinite(fwd) and fwd >= IDENTITY_SIMILARITY_GATE and stats["null_unit_shuffle_p"] < 0.05
                                     and stats["null_class_permutation_p"] < 0.05)
    out["stronger_than_reverse"] = bool(np.isfinite(fwd) and fwd > 0 and stats["forward_minus_reverse"] > 0.1)
    out["copy_beyond_overlap"] = bool(np.isfinite(stats["identity_similarity_beyond_overlap"]) and stats["identity_similarity_beyond_overlap"] >= IDENTITY_SIMILARITY_GATE)
    out["confounded_by_decoder_overlap"] = bool(np.isfinite(stats["identity_similarity_overlap"]) and stats["identity_similarity_overlap"] >= 0.3)
    return out


# --------------------------------------------------------------------------- #
# horizon pair bookkeeping (phase-resolved)
# --------------------------------------------------------------------------- #
def horizon_pair_categories(source_phase: int) -> dict[str, list[tuple[int, int]]]:
    """Adjacent (h <- h+1) pairs classified by the absolute phase of position p+h for rows at ``source_phase``.

    phase 2 -> next leg's phase 0 is a goal transition; 0 -> 1 is a clean within-leg step; 1 -> 2 is the within-leg
    step whose two midpoint samples usually share one location (label-repetition confound).  ``same_phase_next_leg``
    lists (h <- h+3).  No pair crosses the collected 12-horizon range; wrap-around is excluded here."""
    goal_transition, within_clean, within_confounded = [], [], []
    for h in range(PERIOD - 1):
        phase_h = (source_phase + h) % PHASES
        if phase_h == 2:
            goal_transition.append((h, h + 1))
        elif phase_h == 0:
            within_clean.append((h, h + 1))
        else:
            within_confounded.append((h, h + 1))
    return {"goal_transition": goal_transition, "within_leg_clean": within_clean, "within_leg_confounded": within_confounded,
            "same_phase_next_leg": [(h, h + 3) for h in range(PERIOD - 3)]}


def label_repetition_rate(future: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    future = np.asarray(future, int)
    return float(np.mean([np.mean(future[:, o] == future[:, i]) for o, i in pairs])) if pairs else float("nan")


def goal_slot_labels(data: Mapping[str, np.ndarray]) -> np.ndarray:
    """Physical location of the current goal and of the next three goals, per row (mutually exclusive within a row)."""
    cfg = np.asarray(data["configuration"], int)
    fag = np.asarray(data["future_abstract_goal"], int)
    phase = np.asarray(data["phase"], int)
    h = 3 * np.arange(N_GOALS)[None, :] + 2 - phase[:, None]          # last sample of leg k ahead, always within 0..11
    slots = np.take_along_axis(cfg, np.take_along_axis(fag, h, axis=1), axis=1)
    if not np.array_equal(slots[:, 0], np.asarray(data["target_physical_location"], int)):
        raise ValueError("Goal-slot 0 does not match the recorded current target.")
    if np.any([len(set(row)) != N_GOALS for row in slots]):
        raise ValueError("Goal-slot labels are not mutually exclusive within a row.")
    return slots


# --------------------------------------------------------------------------- #
# observed dynamics from the per-step block stores
# --------------------------------------------------------------------------- #
def load_step_records(analysis_root: Path, active_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Concatenate NAVIGATION/REWARD steps of every saved block (both repeats)."""
    rows = {k: [] for k in ("r", "phase", "reward_event", "target", "next_target", "goal_slots", "block", "repeat", "step", "loop", "base", "action_optimal")}
    block_counter = 0
    for repeat in (1, 2):
        for path in sorted((analysis_root / "trial_collection" / f"repeat_{repeat:02d}" / "blocks").glob("block_*.npz")):
            with np.load(path, allow_pickle=False) as z:
                valid = np.asarray(z["valid_timestep"][:, 0], bool) & (np.asarray(z["phase"][:, 0]) > 0)
                r = np.asarray(z["rs"][:, 0, :, 0], float)[valid][:, active_idx]
                exec_phys = np.asarray(z["effective_execution_physical_sequence"][:, 0, :], int)[valid]
                exec_abs = np.asarray(z["effective_execution_abstract_sequence"][:, 0, :], int)[valid]
                current_abs = np.asarray(z["current_required_abstract_goal_index"][:, 0], int)[valid]
                ordinal = np.argmax(exec_abs == current_abs[:, None], axis=1)
                slots = np.stack([exec_phys[np.arange(len(ordinal)), (ordinal + k) % N_GOALS] for k in range(N_GOALS)], axis=1)
                rows["r"].append(r)
                rows["phase"].append(np.asarray(z["phase"][:, 0], int)[valid])
                rows["reward_event"].append(np.asarray(z["reward_event"][:, 0], bool)[valid])
                rows["target"].append(np.asarray(z["current_required_physical_location"][:, 0], int)[valid])
                rows["next_target"].append(np.asarray(z["next_required_physical_location"][:, 0], int)[valid])
                rows["goal_slots"].append(slots)
                rows["block"].append(np.full(valid.sum(), block_counter))
                rows["repeat"].append(np.full(valid.sum(), repeat))
                rows["step"].append(np.flatnonzero(valid))
                rows["loop"].append(np.asarray(z["loop_index"][:, 0], int)[valid])
                rows["base"].append(np.asarray(z["base_configuration_index"][:, 0], int)[valid])
                act = np.asarray(z["action"][:, 0], int)
                rows["action_optimal"].append((np.asarray(z["optimal_actions"][:, 0, :], float)[np.arange(len(act)), act] > 0)[valid])
            block_counter += 1
    out = {k: np.concatenate(v, axis=0) for k, v in rows.items()}
    if not np.array_equal(out["goal_slots"][:, 0], out["target"]):
        raise ValueError("Step-level goal slot 0 does not match the recorded current target.")
    return out


def reward_aligned_dynamics(steps: Mapping[str, np.ndarray], filters_raw: np.ndarray, biases: np.ndarray, C: np.ndarray,
                            W: np.ndarray, M_forward: np.ndarray, M_reverse: np.ndarray, rng: np.random.Generator,
                            n_unit_perm: int = 200) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Hand-off curves, copy-pathway prediction and moved-vs-recomputed residual correlation around reward events."""
    r, phase, reward, block = steps["r"], steps["phase"], steps["reward_event"], steps["block"]
    slots = steps["goal_slots"]
    logits = np.einsum("kcu,nu->knc", filters_raw, r) + biases[:, None, :]          # (slot, step, class)
    decoded = logits.argmax(2)                                                        # (slot, step)
    coords = np.einsum("kcu,nu->knc", C, r)                                           # unit-norm centred directions
    events = np.flatnonzero(reward)
    offsets = np.arange(-EVENT_WINDOW, EVENT_WINDOW + 1)
    curve_names = ["slot0=old goal", "slot0=new goal", "slot1=new goal", "slot1=goal after", "slot2=goal after", "slot2=2 goals after"]
    curves = np.full((len(curve_names), len(offsets)), np.nan)
    counts = np.zeros(len(offsets))
    hits = np.zeros((len(curve_names), len(offsets)))
    pathway_hits = {"forward_pathway": [], "reverse_pathway_predicts_old_goal": [], "full_drive": [], "slot1_decoded_at_reward": [],
                    "forward_pathway_pre_reward": [], "full_drive_pre_reward": [], "slot1_decoded_pre_reward": []}
    pre_events = []
    pre_margin, post_margin, event_identity, event_block, pre_confidence = [], [], [], [], []
    for t in events:
        g_old, g_new, g_after, g_after2 = slots[t, 0], slots[t, 1], slots[t, 2], slots[t, 3]
        if steps["next_target"][t] != g_new:
            continue
        for j, o in enumerate(offsets):
            u = t + o
            if u < 0 or u >= len(r) or block[u] != block[t] or phase[u] == 0:
                continue
            counts[j] += 1
            hits[0, j] += decoded[0, u] == g_old
            hits[1, j] += decoded[0, u] == g_new
            hits[2, j] += decoded[1, u] == g_new
            hits[3, j] += decoded[1, u] == g_after
            hits[4, j] += decoded[2, u] == g_after
            hits[5, j] += decoded[2, u] == g_after2
        # copy-pathway prediction at the reward step: slot-1 content -> slot-0 drive via the identified block
        x1 = coords[1, t]
        pathway_hits["forward_pathway"].append(int(np.argmax(M_forward @ x1) == g_new))
        pathway_hits["reverse_pathway_predicts_old_goal"].append(int(np.argmax(M_reverse @ coords[0, t]) == g_old))
        pathway_hits["full_drive"].append(int(np.argmax(C[0] @ (W @ r[t])) == g_new))
        pathway_hits["slot1_decoded_at_reward"].append(int(decoded[1, t] == g_new))
        if t - 1 >= 0 and block[t - 1] == block[t] and phase[t - 1] == 1:
            # same pathway applied to the last navigation step before the reward, where slot 1 still reads the upcoming goal
            pathway_hits["forward_pathway_pre_reward"].append(int(np.argmax(M_forward @ coords[1, t - 1]) == g_new))
            pathway_hits["full_drive_pre_reward"].append(int(np.argmax(C[0] @ (W @ r[t - 1])) == g_new))
            pathway_hits["slot1_decoded_pre_reward"].append(int(decoded[1, t - 1] == g_new))
            pre_events.append(t - 1)
        # moved vs recomputed: pre-reward slot-1 margin for the new goal vs post-reward slot-0 margin for it
        if t - 1 >= 0 and t + 1 < len(r) and block[t - 1] == block[t] == block[t + 1] and phase[t - 1] == 1 and phase[t + 1] == 1:
            l1, l0 = logits[1, t - 1], logits[0, t + 1]
            pre_margin.append(l1[g_new] - np.delete(l1, g_new).mean())
            post_margin.append(l0[g_new] - np.delete(l0, g_new).mean())
            event_identity.append(g_new)
            event_block.append(block[t])
            l0_pre = logits[0, t - 1]
            pre_confidence.append(l0_pre[g_old] - np.delete(l0_pre, g_old).mean())   # old goal's strength in slot 0 before reward
    with np.errstate(invalid="ignore", divide="ignore"):
        curves = hits / counts[None, :]
    pathway = {k: float(np.mean(v)) if v else float("nan") for k, v in pathway_hits.items()}
    pathway["n_events"] = int(len(pathway_hits["forward_pathway"]))
    # null for the forward pathway: unit-shuffled W applied to the same observed contents
    null = []
    xs1 = coords[1, events]
    targets = slots[events, 1]
    for k in range(n_unit_perm):
        perm = rng.permutation(W.shape[0])
        M_perm = project(C[0], C[1], W[perm][:, perm])
        null.append(float(np.mean(np.argmax(xs1 @ M_perm.T, axis=1) == targets)))
    pathway["forward_pathway_null_unit_shuffle_mean"] = float(np.mean(null))
    pathway["forward_pathway_null_unit_shuffle_p95"] = float(np.percentile(null, 95))
    pathway["forward_pathway_p_unit_shuffle"] = permutation_p(pathway["forward_pathway"], np.asarray(null))
    if pre_events:
        pre_events = np.asarray(pre_events)
        xs_pre = coords[1, pre_events]
        targets_pre = slots[pre_events + 1, 1]
        null_pre = []
        for k in range(n_unit_perm):
            perm = rng.permutation(W.shape[0])
            M_perm = project(C[0], C[1], W[perm][:, perm])
            null_pre.append(float(np.mean(np.argmax(xs_pre @ M_perm.T, axis=1) == targets_pre)))
        pathway["forward_pathway_pre_reward_null_p95"] = float(np.percentile(null_pre, 95))
        pathway["forward_pathway_pre_reward_p_unit_shuffle"] = permutation_p(pathway["forward_pathway_pre_reward"], np.asarray(null_pre))
        pathway["n_pre_reward_events"] = int(len(pre_events))
    pathway["chance"] = 1.0 / N_LOC
    # residual correlation after removing new-goal identity and block means
    moved = {"n_events": int(len(pre_margin))}
    if len(pre_margin) >= 12:
        pre, post = np.asarray(pre_margin), np.asarray(post_margin)
        ident = np.asarray(event_identity)
        design = np.column_stack([np.eye(N_LOC)[ident]])
        beta_pre = np.linalg.lstsq(design, pre, rcond=None)[0]
        beta_post = np.linalg.lstsq(design, post, rcond=None)[0]
        res_pre, res_post = pre - design @ beta_pre, post - design @ beta_post
        rho = float(np.corrcoef(res_pre, res_post)[0, 1]) if res_pre.std() > 0 and res_post.std() > 0 else float("nan")
        null_rho = []
        for _ in range(2000):
            shuffled = res_post.copy()
            for g in np.unique(ident):
                sel = np.flatnonzero(ident == g)
                shuffled[sel] = shuffled[rng.permutation(sel)]
            null_rho.append(float(np.corrcoef(res_pre, shuffled)[0, 1]))
        # control for a global confidence factor: the old goal's strength in slot 0 before reward, plus block means
        conf = np.asarray(pre_confidence)
        blocks = np.asarray(event_block)
        block_design = np.eye(int(blocks.max()) + 1)[blocks]
        design_c = np.column_stack([design, conf, block_design])
        res_pre_c = pre - design_c @ np.linalg.lstsq(design_c, pre, rcond=None)[0]
        res_post_c = post - design_c @ np.linalg.lstsq(design_c, post, rcond=None)[0]
        rho_c = float(np.corrcoef(res_pre_c, res_post_c)[0, 1]) if res_pre_c.std() > 0 and res_post_c.std() > 0 else float("nan")
        moved.update({"partial_correlation_pre_slot1_vs_post_slot0": rho,
                      "permutation_p_two_sided": float((1 + np.sum(np.abs(null_rho) >= abs(rho))) / (1 + len(null_rho))) if np.isfinite(rho) else float("nan"),
                      "partial_correlation_controlling_confidence_and_block": rho_c,
                      "confidence_control": "additionally regresses out the pre-reward slot-0 margin of the old goal (global decoder confidence) and block means",
                      "mean_pre_margin": float(pre.mean()), "mean_post_margin": float(post.mean()),
                      "interpretation": "Residual trial-to-trial covariation of the upcoming goal's strength in slot 1 before reward and in "
                                        "slot 0 after reward, identity removed. Positive = the same graded signal appears to be carried over; "
                                        "~0 = slot 0 is re-established independently. Shared slow state can also produce covariation."})
    record = {"offsets_steps_relative_to_reward_step": offsets.tolist(), "curve_names": curve_names, "n_events_per_offset": counts.tolist(),
              "hand_off_curves": curves, "copy_pathway_prediction": pathway, "moved_vs_recomputed": moved,
              "decoder_training_accuracy_on_steps": [float(np.mean(decoded[k, phase == 1] == slots[phase == 1, k])) for k in range(N_GOALS)],
              "definition": "Goal-slot decoders (fitted on normalized rows, raw rates) applied to every saved navigation/reward step. "
                            "Offset 0 = reward dwell step (target still the reached goal; it switches at offset +1)."}
    arrays = {"hand_off_curves": curves, "hand_off_counts": counts, "pathway_null": np.asarray(null)}
    return record, arrays


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def analyse_run(analysis_root: Path, W_full: np.ndarray, seed: int = 0, verbose: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    data = load_normalized_repeats(analysis_root)
    rs = np.asarray(data["rs"], float)
    active = rs.std(0) > 1e-12
    idx = np.flatnonzero(active)
    X = rs[:, idx]
    W = np.asarray(W_full, float)[np.ix_(idx, idx)]
    future = np.asarray(data["future_locations"], int)
    phase = np.asarray(data["phase"], int)
    base = np.asarray(data["base_configuration_index"], int)
    record: dict[str, Any] = {"run": analysis_root.name, "n_rows": int(len(X)), "n_units": int(len(active)), "n_active_units": int(active.sum()),
                              "orientation": "M[a,b] = c_out,a^T W c_in,b with rec_inp = W @ r; rows = nearer-future (output) location, "
                                             "columns = farther-future (input) location; filters class-centred and unit-normalised in raw rate space of active units.",
                              "fit_settings": FIT_SETTINGS, "identity_similarity_gate": IDENTITY_SIMILARITY_GATE}
    arrays: dict[str, np.ndarray] = {"active_unit_mask": active}

    # ---- goal-slot basis
    t = time.time()
    slots = goal_slot_labels(data)
    slot_fit = fit_joint_basis(X, slots, seed)
    C_slots = prepare_directions(slot_fit["filters_raw"])
    slot_pairs = [(k, k + 1) for k in range(N_GOALS - 1)]
    slot_stats = block_statistics(C_slots, W, slot_pairs, rng)
    wrap_stats = block_statistics(C_slots, W, [(N_GOALS - 1, 0)], rng, n_unit_perm=100)
    per_pair = {f"{o}<-{i}": {"identity_similarity_forward": identity_similarity(project(C_slots[o], C_slots[i], W)),
                               "identity_similarity_reverse": identity_similarity(project(C_slots[i], C_slots[o], W))} for o, i in slot_pairs}
    record["goal_slots"] = {
        "definition": "4 subspaces: location of the current goal (slot 0) and of the next three goals; labels mutually exclusive within a row; "
                      "copy direction k <- k+1 is the reward-transition advance.",
        "training_accuracy": slot_fit["training_accuracy"], "held_out_accuracy_leave_base_out": held_out_accuracy(X, slots, base, seed),
        "iterations": slot_fit["iterations"], "adjacent": summarise_block(slot_stats), "per_pair": per_pair,
        "wrap_3_from_0": summarise_block(wrap_stats),
        "wrap_note": "slot 3 <- slot 0 would be the current goal re-entering as the three-ahead goal after reward; reported separately, not pooled.",
        "subspace_overlap_matrix_abs_mean": np.abs(np.einsum("kcu,ldu->klcd", C_slots, C_slots)).mean((2, 3)),
    }
    arrays.update({"slot_filters_raw": slot_fit["filters_raw"], "slot_biases": slot_fit["biases"], "slot_directions": C_slots,
                   "slot_forward": slot_stats["forward"], "slot_reverse": slot_stats["reverse"], "slot_persistence": slot_stats["persistence"],
                   "slot_overlap": slot_stats["overlap"], "slot_residual_beyond_overlap": slot_stats["residual_beyond_overlap"],
                   "slot_null_unit_shuffle": slot_stats["null_unit_shuffle"], "slot_null_class_permutation": slot_stats["null_class_permutation"],
                   "slot_wrap_forward": wrap_stats["forward"]})
    if verbose:
        s = record["goal_slots"]["adjacent"]
        print(f"  goal slots ({time.time() - t:.0f}s): fwd {s['identity_similarity_forward']:+.2f} rev {s['identity_similarity_reverse']:+.2f} "
              f"persist {s['identity_similarity_persistence']:+.2f} overlap {s['identity_similarity_overlap']:+.2f} beyond-overlap {s['identity_similarity_beyond_overlap']:+.2f} "
              f"| null95 unit {s['null_unit_shuffle_p95']:+.2f} class {s['null_class_permutation_p95']:+.2f}", flush=True)

    # ---- phase-resolved horizon bases
    t = time.time()
    record["horizons_phase_resolved"] = {"definition": "One joint 12-horizon basis per source phase (rows at that phase only); adjacent pairs are then "
                                                       "unambiguously goal transitions (phase 2->0), clean within-leg steps (0->1) or label-repetition-confounded "
                                                       "within-leg steps (1->2); (h <- h+3) compares the same phase of consecutive legs.",
                                         "per_phase": {}, "pooled_over_phases": {}}
    category_blocks: dict[str, list[np.ndarray]] = {}
    category_rev: dict[str, list[np.ndarray]] = {}
    category_overlap: dict[str, list[np.ndarray]] = {}
    category_rep: dict[str, list[float]] = {}
    for source_phase in range(PHASES):
        sel = phase == source_phase
        fit = fit_joint_basis(X[sel], future[sel], seed + source_phase)
        C = prepare_directions(fit["filters_raw"])
        categories = horizon_pair_categories(source_phase)
        entry = {"n_rows": int(sel.sum()), "training_accuracy": fit["training_accuracy"], "iterations": fit["iterations"], "categories": {}}
        for name, pairs in categories.items():
            stats = block_statistics(C, W, pairs, rng, n_unit_perm=60, n_class_perm=500)
            stats["label_repetition_rate"] = label_repetition_rate(future[sel], pairs)
            entry["categories"][name] = summarise_block(stats)
            category_blocks.setdefault(name, []).append(stats["forward"])
            category_rev.setdefault(name, []).append(stats["reverse"])
            category_overlap.setdefault(name, []).append(stats["overlap"])
            category_rep.setdefault(name, []).append(stats["label_repetition_rate"])
        record["horizons_phase_resolved"]["per_phase"][str(source_phase)] = entry
        arrays[f"horizon_directions_phase{source_phase}"] = C
    for name in category_blocks:
        fwd = np.mean(category_blocks[name], axis=0)
        rev = np.mean(category_rev[name], axis=0)
        ovl = np.mean(category_overlap[name], axis=0)
        design = np.column_stack([np.ones(N_LOC * N_LOC), ovl.ravel()])
        residual = (fwd.ravel() - design @ np.linalg.lstsq(design, fwd.ravel(), rcond=None)[0]).reshape(N_LOC, N_LOC)
        null_class = np.array([identity_similarity(fwd[:, rng.permutation(N_LOC)]) for _ in range(2000)])
        record["horizons_phase_resolved"]["pooled_over_phases"][name] = {
            "identity_similarity_forward": identity_similarity(fwd), "identity_similarity_reverse": identity_similarity(rev),
            "identity_similarity_overlap": identity_similarity(ovl), "identity_similarity_beyond_overlap": identity_similarity(residual),
            "diagonal_z_forward": diagonal_z(fwd), "label_repetition_rate": float(np.mean(category_rep[name])),
            "null_class_permutation_p": permutation_p(identity_similarity(fwd), null_class),
            "n_pairs_total": int(sum(len(horizon_pair_categories(p)[name]) for p in range(PHASES)))}
        arrays[f"horizon_{name}_forward"] = fwd
        arrays[f"horizon_{name}_reverse"] = rev
        arrays[f"horizon_{name}_overlap"] = ovl
    if verbose:
        pooled = record["horizons_phase_resolved"]["pooled_over_phases"]
        print(f"  horizons ({time.time() - t:.0f}s): " + "; ".join(f"{k}: fwd {v['identity_similarity_forward']:+.2f} rev {v['identity_similarity_reverse']:+.2f} "
              f"ovl {v['identity_similarity_overlap']:+.2f} rep {v['label_repetition_rate']:.2f}" for k, v in pooled.items()), flush=True)

    # ---- naive pooled (phase-mixed) horizon basis, for comparison with a direct transfer of Jensen's recipe
    t = time.time()
    pooled_fit = fit_joint_basis(X, future, seed + 7)
    C_pooled = prepare_directions(pooled_fit["filters_raw"])
    adjacent = [(h, h + 1) for h in range(PERIOD - 1)]
    pooled_stats = block_statistics(C_pooled, W, adjacent, rng, n_unit_perm=100)
    wrap_h = block_statistics(C_pooled, W, [(PERIOD - 1, 0)], rng, n_unit_perm=50, n_class_perm=500)
    record["horizons_pooled_phase_mixed"] = {"definition": "One joint basis over all rows (positions pooled), adjacent pairs h <- h+1 averaged over "
                                                            "h = 0..10 as a direct transfer of Jensen's recipe; mixes goal transitions with within-leg steps "
                                                            "and inherits the phase-1->2 label repetition.",
                                             "training_accuracy": pooled_fit["training_accuracy"], "adjacent": summarise_block(pooled_stats),
                                             "adjacent_label_repetition_rate": label_repetition_rate(future, adjacent),
                                             "wrap_11_from_0": summarise_block(wrap_h),
                                             "wrap_note": "Horizon 11 aliases the previous position in the collected sequence (path repeats across loops), "
                                                          "so 11 <- 0 is largely a self/previous-position relation, not a conveyor wrap."}
    arrays.update({"pooled_forward": pooled_stats["forward"], "pooled_reverse": pooled_stats["reverse"], "pooled_overlap": pooled_stats["overlap"],
                   "pooled_directions": C_pooled})
    if verbose:
        s = record["horizons_pooled_phase_mixed"]["adjacent"]
        print(f"  pooled horizons ({time.time() - t:.0f}s): fwd {s['identity_similarity_forward']:+.2f} rev {s['identity_similarity_reverse']:+.2f} overlap {s['identity_similarity_overlap']:+.2f}", flush=True)

    # ---- observed dynamics
    t = time.time()
    steps = load_step_records(analysis_root, idx)
    dyn, dyn_arrays = reward_aligned_dynamics(steps, slot_fit["filters_raw"], slot_fit["biases"], C_slots, W,
                                              slot_stats["forward"], slot_stats["reverse"], rng)
    record["observed_dynamics"] = dyn
    arrays.update({f"dynamics_{k}": v for k, v in dyn_arrays.items()})
    if verbose:
        pw = dyn["copy_pathway_prediction"]
        print(f"  dynamics ({time.time() - t:.0f}s): events {pw['n_events']}, forward-pathway predicts new goal {pw['forward_pathway']:.2f} "
              f"(null95 {pw['forward_pathway_null_unit_shuffle_p95']:.2f}), full drive {pw['full_drive']:.2f}, slot1 decoded {pw['slot1_decoded_at_reward']:.2f}; "
              f"moved-vs-recomputed rho {dyn['moved_vs_recomputed'].get('partial_correlation_pre_slot1_vs_post_slot0', float('nan')):+.2f}", flush=True)
    record["verdict"] = verdict(record)
    return record, arrays


def verdict(record: Mapping[str, Any]) -> dict[str, Any]:
    slots = record["goal_slots"]["adjacent"]
    hz = record["horizons_phase_resolved"]["pooled_over_phases"]
    dyn = record["observed_dynamics"]
    pw = dyn["copy_pathway_prediction"]
    curves = np.asarray(dyn["hand_off_curves"], float)
    offsets = np.asarray(dyn["offsets_steps_relative_to_reward_step"])
    before, after = offsets < 0, offsets > 0
    hand_off = {"slot0_new_goal_before": float(np.nanmean(curves[1, before])), "slot0_new_goal_after": float(np.nanmean(curves[1, after])),
                "slot1_new_goal_before": float(np.nanmean(curves[2, before])), "slot1_new_goal_after": float(np.nanmean(curves[2, after])),
                "slot1_goal_after_after": float(np.nanmean(curves[3, after]))}
    return {
        "goal_slot_copy_identity_like": slots["identity_like_copy"],
        "goal_slot_forward_stronger_than_reverse": slots["stronger_than_reverse"],
        "goal_slot_forward_minus_reverse": slots["forward_minus_reverse"],
        "goal_slot_persistence_similarity": slots["identity_similarity_persistence"],
        "goal_slot_copy_beyond_overlap": slots["copy_beyond_overlap"],
        "goal_transition_horizon_copy_identity_like": bool(hz["goal_transition"]["identity_similarity_forward"] >= IDENTITY_SIMILARITY_GATE
                                                           and hz["goal_transition"]["null_class_permutation_p"] < 0.05),
        "within_leg_confounded_pair_similarity": hz["within_leg_confounded"]["identity_similarity_forward"],
        "within_leg_clean_pair_similarity": hz["within_leg_clean"]["identity_similarity_forward"],
        "goal_transition_pair_similarity": hz["goal_transition"]["identity_similarity_forward"],
        "same_phase_next_leg_similarity": hz["same_phase_next_leg"]["identity_similarity_forward"],
        "pathway_predicts_new_goal_above_null": bool(pw["forward_pathway_p_unit_shuffle"] < 0.05 and pw["forward_pathway"] > pw["chance"]),
        "pathway_pre_reward_predicts_new_goal_above_null": bool(pw.get("forward_pathway_pre_reward_p_unit_shuffle", 1.0) < 0.05
                                                              and pw.get("forward_pathway_pre_reward", 0.0) > pw["chance"]),
        "pathway_pre_reward_accuracy": pw.get("forward_pathway_pre_reward"), "slot1_decoded_pre_reward": pw.get("slot1_decoded_pre_reward"),
        "hand_off": hand_off,
        "moved_vs_recomputed_rho": dyn["moved_vs_recomputed"].get("partial_correlation_pre_slot1_vs_post_slot0"),
        "moved_vs_recomputed_p": dyn["moved_vs_recomputed"].get("permutation_p_two_sided"),
        "rule": f"identity-like = Jensen point-biserial similarity to the identity >= {IDENTITY_SIMILARITY_GATE}, above the 95th percentile of both the "
                "unit-shuffled-W and the class-permutation nulls; stronger than reverse = forward minus reverse > 0.1; beyond overlap = residual "
                f"similarity after regressing out the W-free decoder overlap >= {IDENTITY_SIMILARITY_GATE}.",
    }


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def _heat(ax, fig, block, title, vlim=None):
    block = np.asarray(block, float)
    vlim = vlim or max(float(np.nanmax(np.abs(block))), 1e-12)
    im = ax.imshow(block, cmap="RdBu_r", vmin=-vlim, vmax=vlim, interpolation="nearest")
    ax.set_xticks(range(N_LOC))
    ax.set_yticks(range(N_LOC))
    ax.set_xlabel("input location (farther future)", fontsize=8)
    ax.set_ylabel("output location (nearer future)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


def _bars(ax, stats: Mapping[str, Any], title: str):
    names = ["forward\n(copy)", "reverse", "same\nsubspace", "overlap\n(no W)", "beyond\noverlap"]
    vals = [stats["identity_similarity_forward"], stats["identity_similarity_reverse"], stats["identity_similarity_persistence"],
            stats["identity_similarity_overlap"], stats["identity_similarity_beyond_overlap"]]
    colors = ["C3", "C0", "0.5", "C2", "C1"]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhspan(-stats["null_unit_shuffle_p95"], stats["null_unit_shuffle_p95"], color="0.85", zorder=0, label="unit-shuffled W null (±95th pct)")
    ax.axhline(stats["null_class_permutation_p95"], color="k", ls=":", lw=1, label="class-permutation null 95th pct")
    ax.axhline(IDENTITY_SIMILARITY_GATE, color="C3", ls="--", lw=0.8, label=f"gate {IDENTITY_SIMILARITY_GATE}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel("identity similarity (point-biserial)", fontsize=8)
    finite = [v for v in vals if np.isfinite(v)]
    ax.set_ylim(min(-0.4, min(finite) - 0.1), max(1.0, max(finite) + 0.1))
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=6.5, loc="upper right")


def _text_panel(ax, lines, width=92, fontsize=8):
    import textwrap
    ax.set_axis_off()
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, width, subsequent_indent="    ") or [""])
    ax.text(0.0, 1.0, "\n".join(wrapped), va="top", ha="left", fontsize=fontsize, family="monospace", transform=ax.transAxes)


def render_figure(path: Path, run_name: str, record: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    gs = record["goal_slots"]["adjacent"]
    hz = record["horizons_phase_resolved"]["pooled_over_phases"]
    pooled = record["horizons_pooled_phase_mixed"]["adjacent"]
    dyn = record["observed_dynamics"]
    V = record["verdict"]
    fig, axs = plt.subplots(3, 4, figsize=(26, 18.5))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.9, bottom=0.07, hspace=0.62, wspace=0.32)

    # row 1: goal slots (connectivity)
    _heat(axs[0, 0], fig, arrays["slot_forward"], f"CONNECTIVITY, goal slots: M = C_k W C_(k+1)^T, mean over k=0,1,2\n"
                                                   f"(next goal -> current-goal slot); identity sim {gs['identity_similarity_forward']:+.2f}, diag z {gs['diagonal_z_forward']:+.1f}")
    _heat(axs[0, 1], fig, arrays["slot_reverse"], f"reverse C_(k+1) W C_k^T\nidentity sim {gs['identity_similarity_reverse']:+.2f}")
    _heat(axs[0, 2], fig, arrays["slot_overlap"], f"W-free decoder overlap C_k C_(k+1)^T\nidentity sim {gs['identity_similarity_overlap']:+.2f}", vlim=1.0)
    _bars(axs[0, 3], gs, f"goal-slot copy vs controls\nunit-shuffle p={gs['null_unit_shuffle_p']:.3f}, class-perm p={gs['null_class_permutation_p']:.3f}; "
                         f"held-out slot acc {np.round(record['goal_slots']['held_out_accuracy_leave_base_out'], 2).tolist()}")

    # row 2: horizons
    _heat(axs[1, 0], fig, arrays["horizon_goal_transition_forward"], f"horizon pairs h <- h+1 at GOAL TRANSITIONS (phase 2 -> next leg)\nidentity sim {hz['goal_transition']['identity_similarity_forward']:+.2f} "
                                                                     f"(reverse {hz['goal_transition']['identity_similarity_reverse']:+.2f}); label repetition {hz['goal_transition']['label_repetition_rate']:.2f}")
    _heat(axs[1, 1], fig, arrays["horizon_within_leg_clean_forward"], f"within-leg pairs, phase 0 -> 1 (distinct labels)\nidentity sim {hz['within_leg_clean']['identity_similarity_forward']:+.2f} "
                                                                      f"(reverse {hz['within_leg_clean']['identity_similarity_reverse']:+.2f}); label repetition {hz['within_leg_clean']['label_repetition_rate']:.2f}")
    _heat(axs[1, 2], fig, arrays["horizon_within_leg_confounded_forward"], f"within-leg pairs, phase 1 -> 2: CONFOUNDED (same location in {100 * hz['within_leg_confounded']['label_repetition_rate']:.0f}% of rows)\n"
                                                                           f"identity sim {hz['within_leg_confounded']['identity_similarity_forward']:+.2f}; W-free overlap {hz['within_leg_confounded']['identity_similarity_overlap']:+.2f}")
    ax = axs[1, 3]
    cats = ["goal_transition", "within_leg_clean", "within_leg_confounded", "same_phase_next_leg"]
    labels = ["goal\ntransition", "within leg\n0->1", "within leg\n1->2 (conf.)", "same phase\nnext leg (h+3)"]
    x = np.arange(len(cats))
    ax.bar(x - 0.3, [hz[c]["identity_similarity_forward"] for c in cats], 0.2, color="C3", label="forward")
    ax.bar(x - 0.1, [hz[c]["identity_similarity_reverse"] for c in cats], 0.2, color="C0", label="reverse")
    ax.bar(x + 0.1, [hz[c]["identity_similarity_overlap"] for c in cats], 0.2, color="C2", label="overlap (no W)")
    ax.bar(x + 0.3, [hz[c]["identity_similarity_beyond_overlap"] for c in cats], 0.2, color="C1", label="beyond overlap")
    ax.axhline(pooled["identity_similarity_forward"], color="k", ls="-.", lw=1, label=f"naive pooled basis, all h<-h+1: {pooled['identity_similarity_forward']:+.2f}")
    ax.axhline(IDENTITY_SIMILARITY_GATE, color="C3", ls="--", lw=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("identity similarity", fontsize=8)
    ax.set_title("horizon-pair copy by relationship type (phase-resolved bases)\nlabel repetition: " + ", ".join(f"{c.replace('_', ' ')} {hz[c]['label_repetition_rate']:.2f}" for c in cats), fontsize=8)
    ax.legend(fontsize=6.5)

    # row 3: dynamics
    ax = axs[2, 0]
    curves = np.asarray(dyn["hand_off_curves"], float)
    offsets = np.asarray(dyn["offsets_steps_relative_to_reward_step"])
    styles = [("C0", "--"), ("C0", "-"), ("C1", "-"), ("C1", "--"), ("C2", "-"), ("C2", "--")]
    for name, curve, (color, ls) in zip(dyn["curve_names"], curves, styles):
        ax.plot(offsets, curve, marker="o", color=color, ls=ls, label=name)
    ax.axvline(0, color="k", lw=1)
    ax.axhline(1 / N_LOC, color="k", ls=":", lw=0.8)
    ax.set_xlabel("steps relative to the reward dwell step (target switches at +1)", fontsize=8)
    ax.set_ylabel("fraction of events decoded as that goal", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"OBSERVED DYNAMICS: goal-slot read-outs around {int(np.nanmax(dyn['n_events_per_offset']))} reward events\n"
                 "hand-off = slot 0: old->new goal, slot 1: new->following goal at +1", fontsize=8)
    ax.legend(fontsize=6.5, ncol=2)
    ax = axs[2, 1]
    pw = dyn["copy_pathway_prediction"]
    names = ["M(0<-1) on slot-1\ncontent, pre-reward", "M(0<-1) on slot-1\ncontent, reward step", "reverse M(1<-0)\npredicts old goal", "full drive C_0 W r\npre-reward", "slot-1 decoder\npre-reward", "slot-1 decoder\nreward step"]
    vals = [pw.get("forward_pathway_pre_reward", np.nan), pw["forward_pathway"], pw["reverse_pathway_predicts_old_goal"], pw.get("full_drive_pre_reward", np.nan),
            pw.get("slot1_decoded_pre_reward", np.nan), pw["slot1_decoded_at_reward"]]
    ax.bar(range(len(vals)), vals, color=["C3", "C3", "C0", "0.5", "C1", "C1"], alpha=0.9)
    ax.axhspan(0, max(pw["forward_pathway_null_unit_shuffle_p95"], pw.get("forward_pathway_pre_reward_null_p95", 0)), color="0.85", zorder=0, label="unit-shuffled W null (95th pct)")
    ax.axhline(pw["chance"], color="k", ls=":", lw=0.8, label="chance 1/9")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, fontsize=6.5)
    ax.set_ylabel("fraction of reward events with argmax = new goal", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"CONNECTIVITY APPLIED TO OBSERVED STATES\nforward pathway: pre-reward {pw.get('forward_pathway_pre_reward', float('nan')):.2f} "
                 f"(p={pw.get('forward_pathway_pre_reward_p_unit_shuffle', float('nan')):.3f}), reward step {pw['forward_pathway']:.2f} (p={pw['forward_pathway_p_unit_shuffle']:.3f})", fontsize=8)
    ax.legend(fontsize=6.5)
    mv = dyn["moved_vs_recomputed"]
    rho = mv.get("partial_correlation_pre_slot1_vs_post_slot0")
    rho_c = mv.get("partial_correlation_controlling_confidence_and_block")
    _text_panel(axs[2, 2], [
        "MOVED OR RECOMPUTED? (observed, event-wise)",
        f"events with pre/post navigation steps: {mv.get('n_events')}",
        f"residual correlation of the upcoming goal's strength, slot 1 before reward vs slot 0 after reward (identity removed): rho = {'n/a' if rho is None else round(rho, 3)}, permutation p = {mv.get('permutation_p_two_sided')}",
        f"after also removing global decoder confidence and block means: rho = {'n/a' if rho_c is None else round(rho_c, 3)}",
        "", "Positive = the graded strength of the upcoming goal appears to be carried over into the current-goal slot; ~0 = slot 0 is re-established independently. Shared slow state can also produce covariation, so this is suggestive, not mechanistic.",
        "", f"Decoder accuracy on all navigation steps per slot: {np.round(dyn['decoder_training_accuracy_on_steps'], 2).tolist()}",
    ], width=70)
    _text_panel(axs[2, 3], [
        "VERDICT (connectivity and dynamics kept separate)", "",
        f"goal-slot copy k<-k+1 identity-like: {V['goal_slot_copy_identity_like']} (sim {gs['identity_similarity_forward']:+.2f}; unit-shuffle null 95% {gs['null_unit_shuffle_p95']:+.2f}; class-perm 95% {gs['null_class_permutation_p95']:+.2f})",
        f"  stronger than reverse: {V['goal_slot_forward_stronger_than_reverse']} (reverse {gs['identity_similarity_reverse']:+.2f}); beyond W-free overlap: {V['goal_slot_copy_beyond_overlap']} (overlap {gs['identity_similarity_overlap']:+.2f})",
        f"  same-slot persistence block: {gs['identity_similarity_persistence']:+.2f}",
        f"horizon pairs: goal transition {V['goal_transition_pair_similarity']:+.2f}; within-leg clean {V['within_leg_clean_pair_similarity']:+.2f}; within-leg confounded {V['within_leg_confounded_pair_similarity']:+.2f}; h+3 {V['same_phase_next_leg_similarity']:+.2f}",
        f"  naive pooled Jensen recipe: {pooled['identity_similarity_forward']:+.2f} with W-free overlap {pooled['identity_similarity_overlap']:+.2f} (label repetition {record['horizons_pooled_phase_mixed']['adjacent_label_repetition_rate']:.2f}) -> confounded: {pooled['confounded_by_decoder_overlap']}",
        f"  wrap 11<-0 (aliases previous position): {record['horizons_pooled_phase_mixed']['wrap_11_from_0']['identity_similarity_forward']:+.2f}; slot wrap 3<-0: {record['goal_slots']['wrap_3_from_0']['identity_similarity_forward']:+.2f}",
        f"pathway applied to observed states predicts new goal above null: pre-reward {V['pathway_pre_reward_predicts_new_goal_above_null']} ({V['pathway_pre_reward_accuracy'] if V['pathway_pre_reward_accuracy'] is None else round(V['pathway_pre_reward_accuracy'], 2)}), reward step {V['pathway_predicts_new_goal_above_null']}",
        f"hand-off: slot0=new goal before {V['hand_off']['slot0_new_goal_before']:.2f} -> after {V['hand_off']['slot0_new_goal_after']:.2f}; slot1=new goal before {V['hand_off']['slot1_new_goal_before']:.2f} -> after {V['hand_off']['slot1_new_goal_after']:.2f}",
        "", "A strong diagonal is necessary, not sufficient: it must beat the reverse direction, the W-free overlap and both nulls, and the observed dynamics must show content advancing. Single seed; exploratory.",
    ], width=80)
    fig.suptitle(f"Does the recurrent connectivity copy location identity from farther-future to nearer-future subspaces?  {run_name}\n"
                 "ABCD analogue of Jensen et al. 2025 Fig. S4C: M[a,b] = c_out,a^T W c_in,b (rows nearer future, columns farther future); class-centred unit-norm joint decoders on raw rates of active units",
                 fontsize=11)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_outputs(out_dir: Path, run_name: str, record: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{OUTPUT_STEM}.npz", **arrays)
    with open(out_dir / f"{OUTPUT_STEM}.json", "w") as handle:
        json.dump(json_ready(record), handle, indent=2)
    render_figure(out_dir / f"{OUTPUT_STEM}.png", run_name, record, arrays)


def load_effective_weight(analysis_root: Path) -> np.ndarray:
    """W_eff of the frozen best checkpoint through the diagnostic's own reconstruction path (read-only)."""
    from scripts.ABCD_task.diagnose_abcd_models import MODELS_ROOT, effective_weight, load_models

    run_dir = MODELS_ROOT / analysis_root.name.split("_", 1)[1]
    if not (run_dir / "checkpoints" / "best.pt").is_file():
        raise FileNotFoundError(run_dir / "checkpoints" / "best.pt")
    trained, _, _, _ = load_models(run_dir)
    return effective_weight(trained)


def eligible_roots(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "trial_collection" / "repeat_02" / "normalized_navigation.npz").is_file()
                  and (p / "csubs" / "results.npz").is_file())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="analysis roots (default: every run with two repeats and frozen csubs)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    root = REPO_ROOT / "data" / ANALYSIS_PARENT_DIRNAME
    roots = [Path(r).resolve() if Path(r).is_absolute() else (root / r).resolve() for r in args.runs] if args.runs else eligible_roots(root)
    for analysis_root in roots:
        print("==", analysis_root.name, flush=True)
        out_dir = analysis_root / CACHE_DIRNAME
        try:
            complete = all((analysis_root / "trial_collection" / f"repeat_{i:02d}" / "normalized_navigation.npz").is_file() for i in (1, 2))
            if not complete:
                out_dir.mkdir(parents=True, exist_ok=True)
                with open(out_dir / f"{OUTPUT_STEM}.json", "w") as handle:
                    json.dump({"run": analysis_root.name, "status": "unavailable", "reason": "two complete saved repeats required; no collection rerun"}, handle, indent=2)
                print("  unavailable (incomplete collection)", flush=True)
                continue
            W = load_effective_weight(analysis_root)
            record, arrays = analyse_run(analysis_root, W, args.seed)
            record["status"] = "complete"
            save_outputs(out_dir, analysis_root.name, record, arrays)
        except Exception as error:  # keep going across runs
            print("  FAILED:", repr(error), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
