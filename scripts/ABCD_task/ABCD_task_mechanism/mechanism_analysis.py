#!/usr/bin/env python3
"""How do the trained ABCD networks maintain and update their task representation without a Jensen-style conveyor?

Three simple analyses, each designed to separate (i) stable goal storage with a compact task-state pointer,
(ii) representational shifting of goal content between relative slots, (iii) input-driven recomputation, and
(iv) configuration-specific state sequences that carry the goals implicitly.

1. Task-cycle geometry.  Block-averaged population states for the 12 cycle positions, centred within block.  If a
   configuration-general pointer exists, the position-dependent part of the state is shared across blocks with different
   goal locations (high cosine at the same position).  If only the within-leg phase is shared (input-driven), similarity
   repeats every 3 positions.  If the cycle is configuration-specific, nothing aligns across configurations.
2. The reward-step update.  The state change across the reward, delta = r(+1) - r(-1), is decomposed into the part shared
   by every reward (a fixed task-state update), the part explained by the goal index (pointer), by the input locations,
   by the future-goal content (shifting), and by block identity (configuration-specific), with held-out-configuration or
   held-out-repeat cross-validation.
3. Reward-signal manipulation in replay.  The trained network is stepped forward from recorded states on recorded inputs
   with the recurrent noise off (validated against the saved activity).  Removing the reward signal at a true reward, or
   injecting it at a mid-leg step, shows whether the goal update is triggered by the input and whether the recurrent
   state alone advances the sequence; read-outs are the frozen goal-slot decoders and the network's own policy.

Nothing is modified: existing loaders, decoders and models are imported read-only.  Outputs go to
data/comparisons/ABCD-mechanisms/.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D

from pysta.abcd_env import NAVIGATION, NUM_LOCATIONS, OBSERVATION_SLICES, REWARD, manhattan_distance, move_location
from scripts.ABCD_task import abcd_recurrent_copy as rc
from scripts.ABCD_task import jensen_conveyor_analogue as jca
from scripts.ABCD_task.abcd_analysis_common import ANALYSIS_PARENT_DIRNAME, load_normalized_repeats
from scripts.ABCD_task.diagnose_abcd_models import MODELS_ROOT, load_models

ANALYSIS_ROOT = REPO_ROOT / "data" / ANALYSIS_PARENT_DIRNAME
OUT_ROOT = REPO_ROOT / "data" / "comparisons" / "ABCD-mechanisms"
DEFAULT_RUNS = ("1_abcd_mech_baseline_s1_c9f1c0d6ee", "16_abcd_persistent_twobranch_norm_tau_rev_s1_57c6a672e9",
                "21_abcd_twoport_sym_rsr1_cv029_s1_39d1fa052a")
PERIOD, N_GOALS, N_LOC = 12, 4, NUM_LOCATIONS
PHASE_START = OBSERVATION_SLICES["phase"].start
REWARD_CHANNEL = OBSERVATION_SLICES["reward_event"].start
LEG = {0: "#4a4a4a", 1: "#1f77b4", 2: "#2ca02c", 3: "#ff7f0e"}
PHASE_COL = {0: "#9467bd", 1: "#17becf", 2: "#bcbd22"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False})


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def short(run: str) -> str:
    return {"1": "run 1 (baseline, legacy)", "16": "run 16 (two-branch, tau reversed)", "21": "run 21 (reward reset, engineered)"}.get(
        run.split("_")[0], run.split("_")[0])


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_blocks(analysis_root: Path) -> list[dict[str, np.ndarray]]:
    """Every saved block of both repeats, all steps (instruction included), with the fields this analysis needs."""
    blocks = []
    for repeat in (1, 2):
        for path in sorted((analysis_root / "trial_collection" / f"repeat_{repeat:02d}" / "blocks").glob("block_*.npz")):
            with np.load(path, allow_pickle=False) as z:
                blocks.append({
                    "repeat": repeat, "name": path.stem,
                    "r": np.asarray(z["rs"][:, 0, :, 0], float), "z": np.asarray(z["zs"][:, 0, :, 0], float),
                    "x": np.asarray(z["xs"][:, 0, :], float), "pi": np.asarray(z["pi"][:, 0, :], float),
                    "phase": np.asarray(z["phase"][:, 0], int), "reward": np.asarray(z["reward_event"][:, 0], bool),
                    "loc": np.asarray(z["current_location"][:, 0], int),
                    "target": np.asarray(z["current_required_physical_location"][:, 0], int),
                    "next_target": np.asarray(z["next_required_physical_location"][:, 0], int),
                    "goal_index": np.asarray(z["current_required_abstract_goal_index"][:, 0], int),
                    "exec_phys": np.asarray(z["effective_execution_physical_sequence"][:, 0, :], int),
                    "exec_abs": np.asarray(z["effective_execution_abstract_sequence"][:, 0, :], int),
                    "base": int(z["base_configuration_index"][0, 0]), "factorial": int(z["factorial_index"][0, 0]),
                    "execution_relation": int(z["execution_relation"][0, 0]), "instruction_direction": int(z["instruction_direction"][0, 0]),
                    "valid": np.asarray(z["valid_timestep"][:, 0], bool), "loop": np.asarray(z["loop_index"][:, 0], int),
                })
    return blocks


def goal_slots_for_block(block: dict[str, np.ndarray]) -> np.ndarray:
    """(steps, 4): physical location of the current, next, 2nd and 3rd goal at every step."""
    ordinal = np.argmax(block["exec_abs"] == block["goal_index"][:, None], axis=1)
    n = len(ordinal)
    return np.stack([block["exec_phys"][np.arange(n), (ordinal + k) % N_GOALS] for k in range(N_GOALS)], axis=1)


def load_slot_decoders(analysis_root: Path) -> dict[str, np.ndarray]:
    with np.load(analysis_root / jca.CACHE_DIRNAME / "recurrent_subspace_copy.npz") as f:
        return {"filters": np.asarray(f["slot_filters_raw"], float), "biases": np.asarray(f["slot_biases"], float),
                "active": np.asarray(f["active_unit_mask"], bool)}


def slot_reads(dec: dict[str, np.ndarray], r_active: np.ndarray) -> np.ndarray:
    """(4, n): decoded location of each goal slot from active-unit rates (n, n_active)."""
    logits = np.einsum("kcu,nu->knc", dec["filters"], r_active) + dec["biases"][:, None, :]
    return logits.argmax(2)


# --------------------------------------------------------------------------- #
# 1. task-cycle geometry across configurations
# --------------------------------------------------------------------------- #
def task_cycle_geometry(analysis_root: Path, residualise_location: bool = True) -> dict[str, Any]:
    """Block-averaged, within-block-centred states per cycle position.  By default the current-location input is
    removed first (the per-location mean over all rows is subtracted), so that similarity across configurations is not
    driven by the agent standing at the same or different places."""
    data = load_normalized_repeats(analysis_root)
    rs = np.asarray(data["rs"], float)
    if residualise_location:
        cur = np.asarray(data["current_location"], int)
        rs = rs - np.stack([rs[cur == l].mean(0) for l in range(N_LOC)])[cur]
    pos = np.asarray(data["normalized_position"], int)
    block_id = np.asarray(data["block_id"], int)
    base = np.asarray(data["base_configuration_index"], int)
    phase = np.asarray(data["phase"], int)
    seq = np.asarray(data["execution_abstract_sequence"], int) if "execution_abstract_sequence" in data else None
    blocks = np.unique(block_id)
    X = np.stack([[rs[(block_id == b) & (pos == p)].mean(0) for p in range(PERIOD)] for b in blocks])      # (B, 12, U)
    block_base = np.array([base[block_id == b][0] for b in blocks])
    # the physical execution sequence identifies "same content" blocks (same goals in the same order)
    cfg = np.asarray(data["configuration"], int)
    block_cfg = np.array([tuple(cfg[block_id == b][0]) for b in blocks])
    exec_seq = None
    if "execution_abstract_sequence" in data:
        exec_seq = np.array([tuple(np.asarray(data["execution_abstract_sequence"], int)[block_id == b][0]) for b in blocks])
    phys_seq = np.array([tuple(np.asarray(data["target_physical_location"], int)[(block_id == b) & (phase == 2)][:4]) for b in blocks])
    block_mean = X.mean(1, keepdims=True)
    T = X - block_mean                                                                                      # position-dependent part
    # variance decomposition over (block, position) cells
    grand = X.reshape(-1, X.shape[-1]).mean(0)
    total = np.sum((X - grand) ** 2)
    between_block = PERIOD * np.sum((block_mean[:, 0] - grand) ** 2)
    within = np.sum(T ** 2)
    phase_mean = np.stack([T[:, p::3].mean(1) for p in range(3)], 1)          # (B, 3, U): mean over the four legs per phase
    phase_part = float(np.sum(np.stack([phase_mean[:, p % 3] for p in range(PERIOD)], 1) ** 2))
    leg_part = within - phase_part
    decomposition = {"between_block_configuration": between_block / total, "within_block_phase_period3": phase_part / total,
                     "within_block_leg_specific": leg_part / total}
    # cosine similarity between position-dependent states of block pairs
    Tn = T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-12)
    B = len(blocks)
    cats = {"same block (replicate split)": [], "same base, same sequence": [], "same base, different sequence": [], "different base": []}
    mats = {k: [] for k in cats}
    # replicate split: odd vs even loops/repeats inside each block
    rep_idx = np.asarray(data["repeat_index"], int)
    for bi, b in enumerate(blocks):
        a = np.stack([rs[(block_id == b) & (pos == p) & (rep_idx == rep_idx.min())].mean(0) for p in range(PERIOD)])
        c = np.stack([rs[(block_id == b) & (pos == p) & (rep_idx != rep_idx.min())].mean(0) for p in range(PERIOD)])
        a -= a.mean(0); c -= c.mean(0)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12); c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
        mats["same block (replicate split)"].append(a @ c.T)
    for i in range(B):
        for j in range(i + 1, B):
            M = Tn[i] @ Tn[j].T
            if block_base[i] == block_base[j]:
                key = "same base, same sequence" if np.array_equal(phys_seq[i], phys_seq[j]) else "same base, different sequence"
            else:
                key = "different base"
            mats[key].append(M)
    summary = {}
    offs = (np.arange(PERIOD)[:, None] - np.arange(PERIOD)[None, :]) % PERIOD
    for key, lst in mats.items():
        if not lst:
            continue
        M = np.mean(lst, 0)
        same_pos = float(np.mean(np.diag(M)))
        same_phase_other_leg = float(np.mean(M[(offs % 3 == 0) & (offs != 0)]))
        other = float(np.mean(M[offs % 3 != 0]))
        summary[key] = {"n_pairs": len(lst), "cosine_same_position": same_pos, "cosine_same_phase_other_leg": same_phase_other_leg,
                        "cosine_other_positions": other, "matrix": M}
    # content matching across configurations: cells (block, position) from different bases, binned by whether the current
    # target and the next target coincide; a relative-slot content code predicts rising cosine with matched targets
    tgt = np.asarray(data["target_physical_location"], int)
    fut = np.asarray(data["future_locations"], int)
    cell_target = np.array([[np.bincount(tgt[(block_id == b) & (pos == p)], minlength=N_LOC).argmax() for p in range(PERIOD)] for b in blocks])
    cell_next = np.array([[np.bincount(fut[(block_id == b) & (pos == p), 3], minlength=N_LOC).argmax() for p in range(PERIOD)] for b in blocks])
    content = {"neither target matches": [], "current target matches": [], "current and next target match": [], "same position (any content)": []}
    for i in range(B):
        for j in range(B):
            if block_base[i] == block_base[j]:
                continue
            M = Tn[i] @ Tn[j].T
            for p in range(PERIOD):
                content["same position (any content)"].append(M[p, p])
                for q in range(PERIOD):
                    cur_match = cell_target[i, p] == cell_target[j, q]
                    nxt_match = cell_next[i, p] == cell_next[j, q]
                    if cur_match and nxt_match:
                        content["current and next target match"].append(M[p, q])
                    elif cur_match:
                        content["current target matches"].append(M[p, q])
                    elif not nxt_match:
                        content["neither target matches"].append(M[p, q])
    content_summary = {k: {"mean_cosine": float(np.mean(v)), "n": len(v)} for k, v in content.items() if v}
    # block means (the position-independent part): similar for blocks with the same four goals regardless of order?
    bm = block_mean[:, 0] - block_mean[:, 0].mean(0)
    bm = bm / np.maximum(np.linalg.norm(bm, axis=1, keepdims=True), 1e-12)
    block_mean_sim = {"same base, same sequence": [], "same base, different sequence": [], "different base": []}
    for i in range(B):
        for j in range(i + 1, B):
            if block_base[i] == block_base[j]:
                key = "same base, same sequence" if np.array_equal(phys_seq[i], phys_seq[j]) else "same base, different sequence"
            else:
                key = "different base"
            block_mean_sim[key].append(float(bm[i] @ bm[j]))
    block_mean_summary = {k: {"mean_cosine": float(np.mean(v)), "n": len(v)} for k, v in block_mean_sim.items() if v}
    # PCA of the position-dependent states for display
    flat = T.reshape(-1, T.shape[-1])
    U, S, Vt = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    pcs = (flat - flat.mean(0)) @ Vt[:2].T
    explained = (S[:2] ** 2 / np.sum(S ** 2)).tolist()
    return {"blocks": blocks, "block_base": block_base, "pcs": pcs.reshape(B, PERIOD, 2), "pc_explained": explained,
            "decomposition": decomposition, "pair_summary": summary, "content_matching_across_bases": content_summary,
            "block_mean_similarity": block_mean_summary,
            "n_units": int(rs.shape[1]), "location_residualised": residualise_location,
            "within_block_mean_matrix": np.mean([Tn[i] @ Tn[i].T for i in range(B)], 0)}


# --------------------------------------------------------------------------- #
# 2. the reward-step update
# --------------------------------------------------------------------------- #
def reward_events(blocks: list[dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    events = []
    for bi, blk in enumerate(blocks):
        slots = goal_slots_for_block(blk)
        n = len(blk["phase"])
        for t in np.flatnonzero(blk["reward"]):
            if t - 1 < 0 or t + 1 >= n or blk["phase"][t - 1] != NAVIGATION or blk["phase"][t + 1] != NAVIGATION:
                continue
            if blk["next_target"][t] != slots[t, 1]:
                continue
            events.append({"block": bi, "t": int(t), "base": blk["base"], "factorial": blk["factorial"], "repeat": blk["repeat"],
                           "goal_index_new": int(blk["goal_index"][t + 1]), "goal_index_old": int(blk["goal_index"][t]),
                           "old_target": int(slots[t, 0]), "new_target": int(slots[t, 1]), "goal_after": int(slots[t, 2]),
                           "loc_before": int(blk["loc"][t - 1]), "loc_after": int(blk["loc"][t + 1]), "loop": int(blk["loop"][t])})
    return events


def one_hot(values: np.ndarray, n: int) -> np.ndarray:
    return np.eye(n)[np.asarray(values, int)]


def cv_explained(delta: np.ndarray, design: np.ndarray, folds: np.ndarray) -> float:
    """Fraction of the summed squared update explained out of fold: 1 - sum|delta - prediction|^2 / sum|delta|^2."""
    sse = 0.0
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        if te.sum() == 0 or tr.sum() == 0:
            continue
        beta, *_ = np.linalg.lstsq(design[tr], delta[tr], rcond=None)
        sse += float(np.sum((delta[te] - design[te] @ beta) ** 2))
    return 1.0 - sse / float(np.sum(delta ** 2))


def decompose_step(delta: np.ndarray, events: list[dict[str, Any]], loc_start: np.ndarray, loc_end: np.ndarray, n_blocks: int) -> dict[str, float]:
    n = len(events)
    base = np.array([ev["base"] for ev in events]); rep_ = np.array([ev["repeat"] for ev in events])
    block = np.array([ev["block"] % n_blocks for ev in events])
    ones = np.ones((n, 1))
    g_new = one_hot([ev["goal_index_new"] for ev in events], N_GOALS)
    locs = np.hstack([one_hot(loc_start, N_LOC), one_hot(loc_end, N_LOC)]) if not np.array_equal(loc_start, loc_end) else one_hot(loc_end, N_LOC)
    new_t, after_t = one_hot([ev["new_target"] for ev in events], N_LOC), one_hot([ev["goal_after"] for ev in events], N_LOC)
    blk = one_hot(block, n_blocks)
    models = {
        "shared vector": (ones, base),
        "+ goal index (pointer)": (np.hstack([ones, g_new]), base),
        "+ location input": (np.hstack([ones, locs]), base),
        "+ location + future goals (content)": (np.hstack([ones, locs, new_t, after_t]), base),
        "+ block identity (configuration-specific)": (np.hstack([ones, blk]), rep_),
    }
    return {name: cv_explained(delta, X, folds) for name, (X, folds) in models.items()}


def alignment(delta: np.ndarray, events: list[dict[str, Any]], n_blocks: int) -> dict[str, float]:
    n = len(events)
    base = np.array([ev["base"] for ev in events]); block = np.array([ev["block"] % n_blocks for ev in events])
    D = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
    C = D @ D.T
    i, j = np.triu_indices(n, 1)
    same_block = block[i] == block[j]; same_base = base[i] == base[j]
    gi = np.array([ev["goal_index_new"] for ev in events]); tg = np.array([ev["new_target"] for ev in events])
    same_goal = gi[i] == gi[j]; same_targets = tg[i] == tg[j]
    group = (tg % 2)                                  # the five configurations use either the even or the odd locations
    same_group = group[i] == group[j]
    sel = lambda m: float(C[i, j][m].mean()) if np.any(m) else float("nan")
    return {"same block, same goal index (replicates)": sel(same_block & same_goal),
            "same block, different goal index": sel(same_block & ~same_goal),
            "different configuration, same goal index": sel(~same_base & same_goal),
            "different configuration, different goal index": sel(~same_base & ~same_goal),
            "different configuration, same new target": sel(~same_base & same_targets),
            "different configuration, same location group, different new target": sel(~same_base & same_group & ~same_targets)}


def reward_update_decomposition(blocks: list[dict[str, np.ndarray]], active: np.ndarray, events: list[dict[str, Any]]) -> dict[str, Any]:
    """One-step state changes around the reward: arrival (-1 -> 0: the agent reaches the goal and the reward input
    arrives) and switch (0 -> +1: location input unchanged, phase input returns to navigation, slot read-outs advance)."""
    n_blocks = len(blocks) // 2
    r_of = lambda ev, o: blocks[ev["block"]]["r"][ev["t"] + o][active]
    loc_of = lambda o: np.array([blocks[ev["block"]]["loc"][ev["t"] + o] for ev in events])
    steps = {"arrival (−1 → 0)": (np.stack([r_of(ev, 0) - r_of(ev, -1) for ev in events]), loc_of(-1), loc_of(0)),
             "switch (0 → +1)": (np.stack([r_of(ev, 1) - r_of(ev, 0) for ev in events]), loc_of(0), loc_of(1))}
    explained = {name: decompose_step(d, events, a, b, n_blocks) for name, (d, a, b) in steps.items()}
    align = {name: alignment(d, events, n_blocks) for name, (d, _, _) in steps.items()}
    offsets = np.arange(-3, 2)
    mags = {o: [] for o in offsets}
    for ev in events:
        blk_ = blocks[ev["block"]]
        for o in offsets:
            u = ev["t"] + o
            if 0 <= u and u + 1 < len(blk_["phase"]) and blk_["phase"][u] != 0 and blk_["phase"][u + 1] != 0 and not (o >= 1 and blk_["reward"][u + 1]):
                mags[o].append(float(np.linalg.norm(blk_["r"][u + 1][active] - blk_["r"][u][active])))
    step_norm = {int(o): float(np.mean(v)) for o, v in mags.items() if v}
    ref = float(np.mean([step_norm[o] for o in (-3, -2) if o in step_norm]))
    return {"n_events": len(events), "explained_fraction": explained, "alignment_cosine": align,
            "step_change_norm_by_offset": step_norm, "within_leg_reference_norm": ref,
            "step_change_relative": {o: v / ref for o, v in step_norm.items()}}


# --------------------------------------------------------------------------- #
# 3. reward-signal manipulation in replay
# --------------------------------------------------------------------------- #
class Replayer:
    """Steps a trained model forward on recorded observations with the recurrent noise off."""

    def __init__(self, model):
        self.model = model
        model.eval()
        model.rec_noise = 0.0
        self.delays = bool(getattr(model, "conduction_delays_enabled", False))
        self.adaptation = bool(getattr(model, "adaptation_enabled", False))

    def set_state(self, z: np.ndarray):
        m = self.model
        m.z = torch.tensor(z, dtype=torch.float32)[None, :, None]
        m.r = m.phi(m.z)
        if self.delays:
            m._r_history = [m.r.clone() for _ in range(int(m.conduction_delay_max_lag) + 1)]
        if self.adaptation:
            m.adaptation = torch.zeros_like(m.z)

    def step(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            self.model.step(torch.tensor(x, dtype=torch.float32)[None, :])
            return self.model.r[0, :, 0].numpy().copy(), self.model.pi.reshape(-1).numpy()[:4].copy()


def modify_phase(x: np.ndarray, phase: int, reward_flag: float) -> np.ndarray:
    y = x.copy()
    y[PHASE_START:PHASE_START + 3] = 0.0
    y[PHASE_START + phase] = 1.0
    y[REWARD_CHANNEL] = reward_flag
    return y


def policy_preference(pi: np.ndarray, loc: int, target_a: int, target_b: int) -> tuple[float, float]:
    """Probability mass on actions that reduce the distance to target A and to target B (from location loc)."""
    def mass(target):
        m = 0.0
        for action in range(4):
            nxt, valid = move_location(loc, action)
            if valid and manhattan_distance(nxt, target) < manhattan_distance(loc, target):
                m += float(pi[action])
        return m
    return mass(target_a), mass(target_b)


def reward_manipulation(analysis_root: Path, blocks: list[dict[str, np.ndarray]], dec: dict[str, np.ndarray],
                        events: list[dict[str, Any]], warmup: int = 4) -> dict[str, Any]:
    model, _, kwargs, _ = load_models(MODELS_ROOT / analysis_root.name.split("_", 1)[1])
    rp = Replayer(model)
    active = dec["active"]
    # ---- validation: anchored replay (state from saved z at t-warmup-1, recorded inputs) versus saved rates
    val_corr, val_err = [], []
    for ev in events[::10]:
        blk = blocks[ev["block"]]; t = ev["t"]
        t0 = t - warmup
        if t0 - 1 < 0:
            continue
        rp.set_state(blk["z"][t0 - 1])
        for u in range(t0, t + 2):
            r_hat, _ = rp.step(blk["x"][u])
        val_corr.append(float(np.corrcoef(r_hat, blk["r"][t + 1])[0, 1])); val_err.append(float(np.abs(r_hat - blk["r"][t + 1]).max()))
    validation = {"n_checked": len(val_corr), "median_corr_at_plus1": float(np.median(val_corr)), "min_corr_at_plus1": float(np.min(val_corr)),
                  "median_max_abs_err": float(np.median(val_err)), "saved_noise_level": float(kwargs.get("rec_noise", 1e-3) or 1e-3)}
    # ---- conditions at true reward events
    conds = {"recorded input": None, "reward signal removed": "remove"}
    out = {c: {"slot0_new": [[], []], "slot0_old": [[], []], "slot1_after": [[], []], "policy_new": [[], []], "policy_old": [[], []], "state_dist": [[], []]} for c in conds}
    for ev in events:
        blk = blocks[ev["block"]]; t = ev["t"]; t0 = t - warmup
        if t0 - 1 < 0 or t + 2 >= len(blk["phase"]) or blk["phase"][t + 2] == 0:
            continue
        slots = goal_slots_for_block(blk)
        A, B, C_ = slots[t, 0], slots[t, 1], slots[t, 2]
        traj = {}
        for cname, mode in conds.items():
            rp.set_state(blk["z"][t0 - 1])
            states, pis = [], []
            for u in range(t0, t + 3):
                x = blk["x"][u]
                if u == t and mode == "remove":
                    x = modify_phase(x, NAVIGATION, 0.0)
                r_hat, pi = rp.step(x)
                states.append(r_hat); pis.append(pi)
            traj[cname] = (states, pis)
        for cname in conds:
            states, pis = traj[cname]
            for k, u in enumerate((t + 1, t + 2)):
                r_hat = states[u - t0]; pi = pis[u - t0]
                reads = slot_reads(dec, r_hat[active][None])[:, 0]
                out[cname]["slot0_new"][k].append(reads[0] == B); out[cname]["slot0_old"][k].append(reads[0] == A); out[cname]["slot1_after"][k].append(reads[1] == C_)
                pa, pb = policy_preference(pi, int(blk["loc"][u]), A, B)
                out[cname]["policy_old"][k].append(pa); out[cname]["policy_new"][k].append(pb)
                out[cname]["state_dist"][k].append(float(np.linalg.norm(r_hat[active] - traj["recorded input"][0][u - t0][active])))
    summary = {c: {k: [float(np.mean(v[0])), float(np.mean(v[1]))] for k, v in d.items()} for c, d in out.items()}
    summary["n_events"] = len(out["recorded input"]["slot0_new"][0])
    # ---- fake reward injected at the first navigation step of a leg (agent not at the goal), legs with >= 3 navigation steps
    fake = {"recorded input": {"slot0_new": [[], []], "slot0_current": [[], []], "policy_current": [[], []], "policy_next": [[], []], "state_dist": [[], []]},
            "fake reward injected": {"slot0_new": [[], []], "slot0_current": [[], []], "policy_current": [[], []], "policy_next": [[], []], "state_dist": [[], []]}}
    n_fake = 0
    for ev in events:
        blk = blocks[ev["block"]]; t = ev["t"]
        # the leg after this reward: steps t+1 .. next reward
        nxt = t + 1
        while nxt < len(blk["phase"]) and not blk["reward"][nxt]:
            nxt += 1
        if nxt >= len(blk["phase"]) or nxt - (t + 1) < 3:
            continue
        u = t + 2                                   # one step into the new leg: the agent has left the old goal and is not at the new one
        t0 = u - warmup
        if t0 - 1 < 0:
            continue
        slots = goal_slots_for_block(blk)
        cur, nxt_goal = slots[u, 0], slots[u, 1]      # current goal of the new leg and the one after it
        if blk["loc"][u] == cur or blk["loc"][u] == slots[t, 0]:
            continue
        n_fake += 1
        traj = {}
        for cname in fake:
            rp.set_state(blk["z"][t0 - 1])
            states, pis = [], []
            for v in range(t0, u + 3):
                x = blk["x"][v]
                if v == u and cname == "fake reward injected":
                    x = modify_phase(x, REWARD, 1.0)
                r_hat, pi = rp.step(x)
                states.append(r_hat); pis.append(pi)
            traj[cname] = (states, pis)
        for cname in fake:
            states, pis = traj[cname]
            for k, v in enumerate((u + 1, u + 2)):
                r_hat = states[v - t0]; pi = pis[v - t0]
                reads = slot_reads(dec, r_hat[active][None])[:, 0]
                fake[cname]["slot0_current"][k].append(reads[0] == cur); fake[cname]["slot0_new"][k].append(reads[0] == nxt_goal)
                pc, pn = policy_preference(pi, int(blk["loc"][v]), cur, nxt_goal)
                fake[cname]["policy_current"][k].append(pc); fake[cname]["policy_next"][k].append(pn)
                fake[cname]["state_dist"][k].append(float(np.linalg.norm(r_hat[active] - traj["recorded input"][0][v - t0][active])))
    fake_summary = {c: {k: [float(np.mean(v[0])) if v[0] else float("nan"), float(np.mean(v[1])) if v[1] else float("nan")] for k, v in d.items()} for c, d in fake.items()}
    fake_summary["n_events"] = n_fake
    return {"validation": validation, "true_reward": summary, "fake_reward": fake_summary, "warmup_steps": warmup,
            "engineered_reward_gate": bool(getattr(model, "reward_state_reset_enabled", False))}


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig_geometry(results: dict[str, dict], path: Path) -> None:
    runs = list(results)
    fig, axes = plt.subplots(len(runs), 4, figsize=(16, 4.2 * len(runs)), gridspec_kw={"width_ratios": [1.1, 1, 1, 0.9]}, squeeze=False)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.93, bottom=0.07, wspace=0.35, hspace=0.45)
    for i, run in enumerate(runs):
        g = results[run]["geometry"]
        ax = axes[i, 0]
        pcs = g["pcs"]
        for b in range(pcs.shape[0]):
            loop = np.vstack([pcs[b], pcs[b][:1]])
            ax.plot(loop[:, 0], loop[:, 1], color="0.75", lw=0.7, zorder=1)
            for p in range(PERIOD):
                ax.scatter(pcs[b, p, 0], pcs[b, p, 1], s=16, color=PHASE_COL[p % 3], marker=["o", "s", "^", "D"][p // 3], zorder=3, lw=0)
        ax.set_xlabel(f"PC 1 ({100 * g['pc_explained'][0]:.0f}%)"); ax.set_ylabel(f"PC 2 ({100 * g['pc_explained'][1]:.0f}%)")
        ax.set_title(f"{short(run)}\nposition-dependent state per block (loop = one block)", loc="left", fontsize=9)
        if i == 0:
            handles = [Line2D([], [], ls="", marker="o", color=PHASE_COL[p], label=f"phase {p}") for p in range(3)]
            handles += [Line2D([], [], ls="", marker=m, color="0.3", label=f"leg {k}") for k, m in enumerate(["o", "s", "^", "D"])]
            ax.legend(handles=handles, ncol=2, frameon=False, fontsize=7, loc="best")
        # within-block similarity matrix and cross-base matrix
        for j, (key, title) in enumerate((("within", "within one block"), ("different base", "between different configurations (different goal locations)"))):
            ax = axes[i, 1 + j]
            M = g["within_block_mean_matrix"] if key == "within" else g["pair_summary"]["different base"]["matrix"]
            im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks(range(PERIOD)); ax.set_yticks(range(PERIOD))
            ax.set_xlabel("cycle position"); ax.set_ylabel("cycle position")
            ax.set_title(f"cosine of position-dependent states:\n{title}", loc="left", fontsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(True)
            if j == 1:
                cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
        # bars: across different configurations, does the state align by position (pointer) or by matched goal content (relative slots)?
        ax = axes[i, 3]
        cm = g["content_matching_across_bases"]
        keys = ["same position (any content)", "neither target matches", "current target matches", "current and next target match"]
        vals = [cm[k]["mean_cosine"] for k in keys]
        ax.bar(range(len(keys)), vals, color=["#9467bd", "0.6", "#1f77b4", "#d62728"], width=0.6)
        ax.axhline(0, color="k", lw=0.8)
        rep_ = g["pair_summary"]["same block (replicate split)"]["cosine_same_position"]
        ax.axhline(rep_, color="k", ls=":", lw=1)
        ax.text(len(keys) - 0.5, rep_, "replicate ceiling", ha="right", va="bottom", fontsize=6.5)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(["same cycle\nposition", "neither goal\nmatches", "current goal\nmatches", "current + next\ngoal match"], fontsize=7)
        ax.set_ylabel("mean cosine, cells from different configurations")
        ax.set_ylim(min(-0.1, min(vals) - 0.05), max(0.5, max(vals) + 0.1, rep_ + 0.1))
        d = g["decomposition"]
        ax.set_title(f"across configurations: by position vs by content\n(variance: config {100 * d['between_block_configuration']:.0f}% · "
                     f"phase {100 * d['within_block_phase_period3']:.0f}% · leg {100 * d['within_block_leg_specific']:.0f}%)", loc="left", fontsize=8)
    fig.suptitle("Task-cycle geometry (current-location input removed): is the position-dependent part of the population state shared across goal configurations?",
                 x=0.05, ha="left", fontsize=11)
    fig.savefig(path, dpi=150); plt.close(fig)


def fig_update(results: dict[str, dict], path: Path) -> None:
    runs = list(results)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), gridspec_kw={"width_ratios": [0.8, 1, 1, 1.25]})
    fig.subplots_adjust(left=0.045, right=0.99, top=0.84, bottom=0.27, wspace=0.3)
    cols = {run: c for run, c in zip(runs, ("#4a4a4a", "#1f77b4", "#d62728"))}
    ax = axes[0]
    for run in runs:
        u = results[run]["update"]
        offs = sorted(u["step_change_relative"]); ax.plot(offs, [u["step_change_relative"][o] for o in offs], marker="o", color=cols[run], label=short(run))
    ax.axvspan(-1, 1, color="gold", alpha=0.2, lw=0); ax.axhline(1, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel("step from this offset to the next\n(0 = reward dwell step)"); ax.set_ylabel("‖Δr‖ / mean within-leg step")
    ax.set_title("a  Size of the state change", loc="left")
    handles, labels_ = ax.get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper right", bbox_to_anchor=(0.99, 0.97), ncol=3, frameon=False, fontsize=8)
    width = 0.8 / len(runs)
    for j, step in enumerate(("arrival (−1 → 0)", "switch (0 → +1)")):
        ax = axes[1 + j]
        names = list(results[runs[0]]["update"]["explained_fraction"][step])
        for k, run in enumerate(runs):
            vals = [results[run]["update"]["explained_fraction"][step][n] for n in names]
            ax.bar(np.arange(len(names)) + (k - (len(runs) - 1) / 2) * width, vals, width, color=cols[run])
        ax.axhline(0, color="k", lw=0.8)
        labels = {"shared vector": "shared\nvector", "+ goal index (pointer)": "+ goal index\n(pointer)", "+ location input": "+ location",
                  "+ location + future goals (content)": "+ location\n+ future goals", "+ block identity (configuration-specific)": "+ block identity\n(config-specific)"}
        ax.set_xticks(range(len(names))); ax.set_xticklabels([labels.get(n, n) for n in names], fontsize=7)
        ax.set_ylabel("fraction of ‖Δr‖² explained out of fold")
        ax.set_title(f"{'b' if j == 0 else 'c'}  What explains the {step} update?", loc="left")
        ax.set_ylim(min(-0.3, ax.get_ylim()[0]), 1.0)
    ax = axes[3]
    keys = list(results[runs[0]]["update"]["alignment_cosine"]["switch (0 → +1)"])
    for k, run in enumerate(runs):
        vals = [results[run]["update"]["alignment_cosine"]["switch (0 → +1)"][n] for n in keys]
        ax.bar(np.arange(len(keys)) + (k - (len(runs) - 1) / 2) * width, vals, width, color=cols[run])
    ax.axhline(0, color="k", lw=0.8)
    labels = {"same block, same goal index (replicates)": "same block\nsame goal\n(replicates)", "same block, different goal index": "same block\ndiff. goal",
              "different configuration, same goal index": "diff. config\nsame goal\nindex", "different configuration, different goal index": "diff. config\ndiff. goal\nindex",
              "different configuration, same new target": "diff. config\nsame new\ntarget", "different configuration, same location group, different new target": "diff. config\nsame loc. group\ndiff. new target"}
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([labels.get(k, k) for k in keys], fontsize=6.5)
    ax.set_ylabel("mean cosine between switch-update vectors")
    ax.set_title("d  Are switch updates alike across events?", loc="left")
    fig.suptitle("The reward-step update: a fixed task-state shift, a goal-index pointer, an input effect, goal content, or configuration-specific?  "
                 "(held-out configurations; block identity: held-out repeat)", x=0.045, ha="left", fontsize=11)
    fig.savefig(path, dpi=150); plt.close(fig)


def fig_manipulation(results: dict[str, dict], path: Path) -> None:
    runs = list(results)
    fig, axes = plt.subplots(2, len(runs), figsize=(5.4 * len(runs), 8.6), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.14, wspace=0.3, hspace=0.75)
    for i, run in enumerate(runs):
        m = results[run]["manipulation"]
        ax = axes[0, i]
        tr = m["true_reward"]
        groups = [("slot0_new", "current-goal slot\nreads new goal"), ("slot0_old", "current-goal slot\nreads old goal"), ("slot1_after", "next-goal slot\nreads goal after"), ("policy_new", "policy mass\ntowards new goal")]
        width = 0.2
        for k, (cond, col) in enumerate((("recorded input", "0.35"), ("reward signal removed", "#d62728"))):
            for s, ls in enumerate(("+1", "+2")):
                vals = [tr[cond][g][s] for g, _ in groups]
                ax.bar(np.arange(len(groups)) + (2 * k + s - 1.5) * width, vals, width, color=col, alpha=1.0 if s == 0 else 0.45,
                       label=f"{cond}, step {ls}")
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for _, g in groups], fontsize=7)
        ax.set_ylim(0, 1.02); ax.set_ylabel("fraction / probability")
        ax.set_title(f"{short(run)}\ntrue reward (n = {tr['n_events']}): recorded vs reward signal removed", loc="left", fontsize=9)
        if i == 0:
            ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        ax = axes[1, i]
        fk = m["fake_reward"]
        groups2 = [("slot0_current", "current-goal slot\nreads current goal"), ("slot0_new", "current-goal slot\nreads next goal\n(premature)"), ("policy_current", "policy mass\ntowards current"), ("policy_next", "policy mass\ntowards next")]
        for k, (cond, col) in enumerate((("recorded input", "0.35"), ("fake reward injected", "#1f77b4"))):
            for s, ls in enumerate(("+1", "+2")):
                vals = [fk[cond][g][s] for g, _ in groups2]
                ax.bar(np.arange(len(groups2)) + (2 * k + s - 1.5) * width, vals, width, color=col, alpha=1.0 if s == 0 else 0.45, label=f"{cond}, step {ls}")
        ax.set_xticks(range(len(groups2))); ax.set_xticklabels([g for _, g in groups2], fontsize=7)
        ax.set_ylim(0, 1.02); ax.set_ylabel("fraction / probability")
        v = m["validation"]
        ax.set_title(f"fake reward one step into the leg, away from both goals (n = {fk['n_events']})\n"
                     f"replay check vs saved rates: median corr {v['median_corr_at_plus1']:.3f}, min {v['min_corr_at_plus1']:.3f}", loc="left", fontsize=8.5)
        if i == 0:
            ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.suptitle("Is the goal update triggered by the reward input?  Replay of the trained network on recorded inputs with the reward signal removed or injected",
                 x=0.07, ha="left", fontsize=11)
    fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def analyse_run(run: str, skip_replay: bool = False, warmup: int = 20) -> dict[str, Any]:
    analysis_root = ANALYSIS_ROOT / run
    out_dir = OUT_ROOT / run
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"== {run}", flush=True)
    dec = load_slot_decoders(analysis_root)
    blocks = load_blocks(analysis_root)
    events = reward_events(blocks)
    res: dict[str, Any] = {"run": run, "n_blocks": len(blocks), "n_reward_events": len(events)}
    res["geometry"] = task_cycle_geometry(analysis_root)
    g = res["geometry"]
    print("   geometry: content matching across bases", {k: round(v["mean_cosine"], 3) for k, v in g["content_matching_across_bases"].items()}, flush=True)
    print("   geometry: block-mean similarity", {k: round(v["mean_cosine"], 3) for k, v in g["block_mean_similarity"].items()}, flush=True)
    print("   geometry: variance split", {k: round(v, 3) for k, v in g["decomposition"].items()},
          "| different-base cosine same position %.2f, same phase other leg %.2f, other %.2f" % tuple(g["pair_summary"]["different base"][k] for k in ("cosine_same_position", "cosine_same_phase_other_leg", "cosine_other_positions")), flush=True)
    res["update"] = reward_update_decomposition(blocks, dec["active"], events)
    for step, vals in res["update"]["explained_fraction"].items():
        print(f"   update explained, {step}:", {k: round(v, 3) for k, v in vals.items()}, flush=True)
    if not skip_replay:
        res["manipulation"] = reward_manipulation(analysis_root, blocks, dec, events, warmup=warmup)
        m = res["manipulation"]
        print("   replay validation:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m["validation"].items()}, flush=True)
        print("   switch-update alignment:", {k: round(v, 2) for k, v in res["update"]["alignment_cosine"]["switch (0 → +1)"].items()}, flush=True)
        print("   true reward, slot0 reads new goal at +1/+2: recorded", [round(x, 2) for x in m["true_reward"]["recorded input"]["slot0_new"]],
              "| signal removed", [round(x, 2) for x in m["true_reward"]["reward signal removed"]["slot0_new"]],
              "| policy toward new goal: recorded", [round(x, 2) for x in m["true_reward"]["recorded input"]["policy_new"]], "removed", [round(x, 2) for x in m["true_reward"]["reward signal removed"]["policy_new"]], flush=True)
        print("   fake reward, slot0 reads NEXT goal at +1/+2: recorded", [round(x, 2) for x in m["fake_reward"]["recorded input"]["slot0_new"]],
              "| injected", [round(x, 2) for x in m["fake_reward"]["fake reward injected"]["slot0_new"]],
              "| policy toward next goal: recorded", [round(x, 2) for x in m["fake_reward"]["recorded input"]["policy_next"]], "injected", [round(x, 2) for x in m["fake_reward"]["fake reward injected"]["policy_next"]], flush=True)
    with open(out_dir / "mechanism_numbers.json", "w") as handle:
        json.dump(json_ready({k: v for k, v in res.items() if k != "geometry"} | {"geometry": {k: v for k, v in g.items() if k not in ("pcs", "within_block_mean_matrix")}}), handle, indent=2)
    np.savez_compressed(out_dir / "geometry_arrays.npz", pcs=g["pcs"], within_block_mean_matrix=g["within_block_mean_matrix"],
                        **{f"pair_matrix_{k.replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')}": v["matrix"] for k, v in g["pair_summary"].items()})
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", default=list(DEFAULT_RUNS))
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument("--warmup", type=int, default=20, help="recorded steps replayed before the manipulated step")
    args = parser.parse_args(argv)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = {run: analyse_run(run, args.skip_replay, args.warmup) for run in args.runs}
    fig_geometry(results, OUT_ROOT / "fig1_task_cycle_geometry.png")
    fig_update(results, OUT_ROOT / "fig2_reward_update_decomposition.png")
    if not args.skip_replay:
        fig_manipulation(results, OUT_ROOT / "fig3_reward_signal_manipulation.png")
    print("wrote figures to", OUT_ROOT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
