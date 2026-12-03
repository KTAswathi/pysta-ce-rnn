#!/usr/bin/env python3
"""Step-lag and goal-lag anatomical decoder gradients, with the controls they need.

Two families of "slots" are analysed on navigation-step activity of a frozen
checkpoint:

* **step lag** d = 0..max_step_lag: the location the agent occupies d moves
  later (d = 0 is the current location).  This is the horizon of the maze
  conveyor assay (``scripts/jensen_conveyor_assay.py``: relative subspaces
  delta = 0..4).
* **goal lag** h = 0..3: the physical location of the goal h goals ahead of the
  current target (h = 0 is the current target).

The procedure mirrors the maze assay and adds the controls without which an
anatomical slope cannot be interpreted:

1. **Collection.**  ``teacher_forced``: the environment follows an optimal
   move and the model's own action is only scored, as in training.  (The
   original maze conveyor assay collects autonomous greedy trials.)  Where two moves are optimal the training regime lets the
   model's policy choose, which would make the visited path, and with it the
   future-location labels, depend on the network.  The analysis therefore
   draws the forced move uniformly from the optimal moves with a dedicated
   seeded generator (``forced_choice = "uniform"``): every checkpoint then
   receives the identical sequence of inputs, visits identical locations and
   is decoded for identical labels on identical rows.  ``forced_choice =
   "policy"`` reproduces the training regime instead.  ``autonomous`` is the
   greedy, unforced policy and keeps completed blocks only; it is analysed
   separately and is never compared with an untrained control.
2. **Decodability.**  One navigation row per block and slot (independent
   rows).  A ridge classifier on z-scored rates is cross-validated with the
   current location held out (step lag d >= 1, as the maze assay does) or the
   configuration held out (d = 0 and all goal lags).  Chance is not 1/classes
   under these schemes, so significance comes from an exact permutation test:
   labels are permuted within strata of (current location x sequence
   position) and the identical cross-validation is repeated.  A logistic
   decoder with the maze assay's settings is reported alongside.
3. **Anatomy.**  The maze assay's estimator: ``pysta.subspace_utils.
   find_orthogonal_subspaces`` (jointly fitted relative subspaces, raw rates,
   steps after the first navigation step).  Unit mass is the norm over classes
   of the unit-normalised decoders; the centre of mass (COM) per slot is taken
   along geodesic distance from the Area-25 seed and along surface z; the
   statistic is the slope of COM over future slots, with a unit-coordinate
   permutation test, the mass fraction inside the location-input band and the
   slope recomputed outside that band.  Because the location d moves ahead is
   statistically predictable from the current location (less so as d grows),
   any network that encodes the current location at the input band yields
   decoders whose mass leaves the band with d, trained or not.  The band also
   keeps a decaying trace of the previous observation, and on shortest paths
   the previous location predicts the next move.  The same fit is therefore
   repeated on activity **residualised on the last two observations and the
   sequence position** (means of the strata current location x previous
   observation x sequence position removed).  What remains cannot be read off
   the recent inputs; in an untrained network it has no anatomical structure.
4. **Control.**  A slope is evidence only if (i) the slots it spans are
   decodable above the permutation null and (ii) it exceeds the slope of the
   untrained network analysed under matched sampling (same blocks, rows,
   seeds, estimator).  ``compare_with_control`` verifies the matching from
   recorded hashes before computing the paired statistics.

Usage (from the repository root)::

    python scripts/ABCD_task/abcd_decoder_gradient.py RUN/checkpoints/best.pt \\
        --control RUN/checkpoints/snapshots/update_0000000.pt

Outputs: ``<base>/data/abcd_task_analyses/<run>/decoder_gradient/<policy>/
<checkpoint>/decoder_gradient.{json,npz,png}``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
import time
import warnings
import zlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pysta  # noqa: E402
import pysta.subspace_utils as subspace_utils  # noqa: E402
import pysta.tasks  # noqa: E402
from pysta.abcd_env import NAVIGATION, NUM_LOCATIONS  # noqa: E402

SCHEMA = "decoder_gradient/v3"
POLICIES = ("teacher_forced", "autonomous")
MAX_GOAL_LAG = 3
# codes of the previous observation beside the nine grid locations
PREVIOUS_REWARD_DWELL = NUM_LOCATIONS
PREVIOUS_INSTRUCTION = NUM_LOCATIONS + 1
DEFAULT_SETTINGS = {
    "n_batches": 20,
    "batch_size": 200,
    "seed": 0,
    "max_step_lag": 4,
    "min_time": 1,
    "n_label_permutations": 1000,
    "n_axis_permutations": 5000,
    "max_rows_per_slot": 20000,
    "ridge_lambda": 10.0,
    "logistic_C": 1.0,
    "alpha": 0.05,
    "split_halves": False,
    "residualised": True,
    # how a forced move is chosen among equally optimal moves under teacher forcing
    "forced_choice": "uniform",
    # optimiser budget of the maze assay's subspace fitter; change only for smoke tests
    "subspace_warmup": 500,
    "subspace_max_iters": 2000,
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def hash_arrays(*arrays) -> str:
    """Stable digest of a sequence of arrays (dtype, shape and bytes)."""

    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def named_rng(seed: int, *names) -> np.random.Generator:
    """Independent generator for one purpose, reproducible across checkpoints."""

    keys = [int(seed)] + [zlib.crc32(str(name).encode()) for name in names]
    return np.random.default_rng(keys)


def json_ready(value):
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# data collection (ABCD family)
# ---------------------------------------------------------------------------


FORCED_CHOICES = ("uniform", "policy")


@contextlib.contextmanager
def _network_independent_forcing(model, generator):
    """Let a dedicated generator choose the forced move among the optimal moves.

    ``sample_action`` still draws the model's own action (which is what is
    scored) and consumes the global random stream exactly as before; only the
    action handed to the environment on policy-loss rows is replaced.  The
    choice no longer depends on the network, so the visited path is a function
    of the block conditions and the seed alone.
    """

    original = model.sample_action

    def sample_action():
        action = original()
        with torch.no_grad():
            active = model._policy_loss_mask(model.pi.device)
            if torch.any(active):
                optimal = torch.as_tensor(model.optimal_actions, dtype=torch.float32)[active.cpu()]
                chosen = torch.multinomial(optimal, 1, generator=generator)[..., 0]
                model.env_action[active] = chosen.to(model.env_action.device)
        return action

    model.sample_action = sample_action
    try:
        yield
    finally:
        del model.sample_action                    # the class method is visible again


def collect_abcd_rows(model, kwargs, *, policy, n_batches, batch_size, seed, max_step_lag, forced_choice="uniform"):
    """Run frozen blocks and return one record per navigation step.

    ``teacher_forced``: greedy=False, force_optimal=True; the forced move is
    drawn uniformly among the optimal moves by a seeded generator
    (``forced_choice="uniform"``, identical paths for every network) or from
    the model's policy restricted to the optimal moves (``"policy"``, the
    training regime).  ``autonomous``: greedy=True, force_optimal=False.  Only
    blocks that reached every goal contribute rows; behaviour is summarised
    over all blocks.
    """

    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if forced_choice not in FORCED_CHOICES:
        raise ValueError(f"forced_choice must be one of {FORCED_CHOICES}, got {forced_choice!r}")
    fixed_paths = policy == "teacher_forced" and forced_choice == "uniform"
    env_kwargs = dict(kwargs)
    env_kwargs["batch_size"] = int(batch_size)
    env_kwargs["eval_task_seed"] = int(seed)
    env = pysta.tasks.make_environment(env_kwargs, split="eval")
    total_goals = int(env.total_required_goals)

    saved = (model.env, model.greedy, model.force_optimal)
    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    rows = {key: [] for key in ("rates", "block", "time", "location", "goal_index", "previous_observation", "configuration")}
    step_labels, goal_labels = [], []
    block_meta = {key: [] for key in ("configuration", "direction", "relation", "start", "completed", "n_navigation")}
    behaviour = {"navigation_steps": 0, "greedy_optimal": 0.0, "policy_mass_on_optimal": 0.0}
    try:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        model.env = env
        model.greedy = policy == "autonomous"
        model.force_optimal = policy == "teacher_forced"
        forcing = contextlib.nullcontext()
        if fixed_paths:
            generator = torch.Generator().manual_seed(zlib.crc32(f"forced-moves-{int(seed)}".encode()))
            forcing = _network_independent_forcing(model, generator)
        with torch.no_grad(), forcing:
            for batch_index in range(int(n_batches)):
                model.forward(store=True)
                store = model.store
                completed = np.asarray(env.evaluation_metrics()["completed"], dtype=bool)
                phase = np.stack([np.asarray(s["phase"]) for s in store])
                valid = np.stack([np.asarray(s["valid_timestep"]) for s in store]).astype(bool)
                location = np.stack([np.asarray(s["current_location"]) for s in store])
                goal_count = np.stack([np.asarray(s["successful_goal_count"]) for s in store])
                rates = np.stack([np.asarray(s["rs"])[..., 0] for s in store]).astype(np.float32)
                policy_probabilities = np.stack([np.asarray(s["pi"]) for s in store])
                optimal = np.stack([np.asarray(s["optimal_actions"]) for s in store])
                execution = np.asarray(store[0]["effective_execution_physical_sequence"])
                configuration = np.asarray(store[0]["configuration_index"])
                direction = np.asarray(store[0]["instruction_direction"])
                relation = np.asarray(store[0]["execution_relation"])
                start = np.asarray(store[0]["start_location"])
                navigation = valid & (phase == NAVIGATION)

                greedy_action = policy_probabilities.argmax(-1)
                greedy_is_optimal = np.take_along_axis(optimal, greedy_action[..., None], axis=-1)[..., 0] > 0.5
                behaviour["navigation_steps"] += int(navigation.sum())
                behaviour["greedy_optimal"] += float(greedy_is_optimal[navigation].sum())
                behaviour["policy_mass_on_optimal"] += float((policy_probabilities * optimal).sum(-1)[navigation].sum())

                for b in range(env.batch):
                    times = np.flatnonzero(navigation[:, b])
                    block_meta["configuration"].append(int(configuration[b]))
                    block_meta["direction"].append(int(direction[b]))
                    block_meta["relation"].append(int(relation[b]))
                    block_meta["start"].append(int(start[b]))
                    block_meta["completed"].append(bool(completed[b]))
                    block_meta["n_navigation"].append(int(len(times)))
                    if not completed[b] or len(times) == 0:
                        continue
                    n = len(times)
                    # locations along the navigation moves, plus the final arrival
                    path = np.concatenate([location[times, b], [execution[b, (total_goals - 1) % 4]]])
                    goals = goal_count[times, b].astype(np.int64)
                    # what the network saw one step earlier: the previous location, a reward
                    # dwell (the goal count went up since the previous navigation step), or,
                    # for the first navigation step, the last instruction step
                    previous = np.full(n, PREVIOUS_INSTRUCTION, dtype=np.int64)
                    previous[1:] = np.where(goals[1:] != goals[:-1], PREVIOUS_REWARD_DWELL, path[: n - 1])
                    steps = np.full((n, max_step_lag + 1), -1, dtype=np.int64)
                    for d in range(max_step_lag + 1):
                        index = np.arange(n) + d
                        ok = index <= n
                        steps[ok, d] = path[index[ok]]
                    ahead = np.full((n, MAX_GOAL_LAG + 1), -1, dtype=np.int64)
                    for h in range(MAX_GOAL_LAG + 1):
                        ok = goals + h < total_goals
                        ahead[ok, h] = execution[b, (goals[ok] + h) % 4]
                    rows["rates"].append(rates[times, b])
                    rows["block"].append(np.full(n, batch_index * env.batch + b, dtype=np.int64))
                    rows["time"].append(np.arange(n, dtype=np.int64))
                    rows["location"].append(path[:n].astype(np.int64))
                    rows["goal_index"].append(goals)
                    rows["previous_observation"].append(previous)
                    rows["configuration"].append(np.full(n, int(configuration[b]), dtype=np.int64))
                    step_labels.append(steps)
                    goal_labels.append(ahead)
    finally:
        model.env, model.greedy, model.force_optimal = saved
        torch.random.set_rng_state(torch_state)
        np.random.set_state(numpy_state)

    n_blocks = len(block_meta["completed"])
    n_completed = int(np.sum(block_meta["completed"]))
    steps_total = max(behaviour["navigation_steps"], 1)
    collection = {
        "task": kwargs.get("task"),
        "policy": policy,
        "forced_choice": forced_choice if policy == "teacher_forced" else None,
        "policy_definition": (
            "greedy=True, force_optimal=False: the model's own greedy actions drive the environment"
            if policy == "autonomous" else
            "greedy=False, force_optimal=True: the environment follows an optimal move drawn uniformly from the optimal "
            "moves by a seeded generator that does not depend on the network; the model's own action is only scored"
            if fixed_paths else
            "greedy=False, force_optimal=True: the environment follows an optimal move sampled from the model's policy "
            "(the training regime); the model's own action is only scored"
        ),
        "n_blocks": n_blocks,
        "n_completed_blocks": n_completed,
        "completion_rate": n_completed / max(n_blocks, 1),
        "greedy_action_optimal_fraction": behaviour["greedy_optimal"] / steps_total,
        "policy_mass_on_optimal_actions": behaviour["policy_mass_on_optimal"] / steps_total,
        "navigation_steps_all_blocks": behaviour["navigation_steps"],
        "rows_from": "completed blocks only",
        # identical for every checkpoint analysed with the same seeds
        "block_conditions_sha256": hash_arrays(*(np.asarray(block_meta[key]) for key in ("configuration", "direction", "relation", "start"))),
    }
    if not rows["rates"]:
        return {"collection": collection, "rates": np.zeros((0, model.Nrec), np.float32)}

    data = {key: np.concatenate(value) for key, value in rows.items()}
    data["group_alt"] = data.pop("configuration")
    data["stratum"] = data["location"] * 4 + (data["goal_index"] % 4)
    data["stratum_position"] = data["goal_index"] % 4
    data["stratum_residual"] = data["stratum"] * (PREVIOUS_INSTRUCTION + 1) + data["previous_observation"]
    data["n_classes"] = NUM_LOCATIONS
    data["families"] = {
        "step_lag": {
            "labels": np.concatenate(step_labels),
            "slots": list(range(max_step_lag + 1)),
            "holdout_future": "location",
            "label": "location d moves ahead",
        },
        "goal_lag": {
            "labels": np.concatenate(goal_labels),
            "slots": list(range(MAX_GOAL_LAG + 1)),
            "holdout_future": "group_alt",
            "label": "goal location h goals ahead of the current target",
        },
    }
    data["group_names"] = {"location": "current location", "group_alt": "configuration"}
    data["stratum_definition"] = "current location x goal index (mod 4)"
    data["stratum_position_definition"] = "goal index (mod 4)"
    data["stratum_residual_definition"] = (
        "current location x previous observation (previous location, or reward dwell) x goal index (mod 4)")
    collection["n_navigation_rows"] = int(len(data["rates"]))
    collection["row_identity_sha256"] = hash_arrays(data["block"], data["time"], data["goal_index"])
    # identical for every checkpoint when the forced move does not depend on the network
    collection["paths_sha256"] = hash_arrays(data["location"])
    collection["labels_sha256"] = hash_arrays(*(spec["labels"] for spec in data["families"].values()))
    data["collection"] = collection
    return data


# ---------------------------------------------------------------------------
# decodability: ridge classifier with an exact permutation test
# ---------------------------------------------------------------------------


def one_row_per_block(block, valid, rng):
    """Pick one valid row per block uniformly at random (independent rows)."""

    rows = np.flatnonzero(valid)
    if rows.size == 0:
        return rows
    order = np.lexsort((rng.random(rows.size), block[rows]))
    ordered = rows[order]
    first = np.r_[True, np.diff(block[ordered]) != 0]
    return np.sort(ordered[first])


def standardise(features):
    features = np.asarray(features, dtype=np.float64)
    return (features - features.mean(0)) / (features.std(0) + 1e-10)


def permute_within_strata(labels, strata, rng):
    """Random permutation of ``labels`` among rows that share a stratum."""

    positions = np.argsort(strata, kind="stable")
    shuffled = np.lexsort((rng.random(len(labels)), strata))
    out = np.empty_like(labels)
    out[positions] = labels[shuffled]
    return out


def ridge_permutation_test(features, labels, groups, strata, *, n_permutations, ridge_lambda, rng, chunk=64):
    """Cross-validated ridge-classifier accuracy with an exact permutation null.

    The classifier is ridge regression onto one-hot targets (with intercept)
    and argmax decoding, evaluated leave-one-group-out.  Its fitted values are
    linear in the targets, so the hat matrix of every fold is computed once
    and applied to the observed labels (row 0) and to every permuted label
    vector alike: the observed statistic and the null are the same function
    of the data.  Returns fold-mean accuracy and balanced accuracy.
    """

    classes, label_index = np.unique(labels, return_inverse=True)
    n_classes, n_rows = len(classes), len(labels)
    n_total = int(n_permutations) + 1
    permuted = np.empty((n_total, n_rows), dtype=np.int16)
    permuted[0] = label_index
    for index in range(1, n_total):
        permuted[index] = permute_within_strata(label_index, strata, rng)

    features = np.asarray(features, dtype=np.float64)
    folds = [group for group in np.unique(groups)]
    accuracy = np.full((n_total, len(folds)), np.nan)
    balanced = np.full((n_total, len(folds)), np.nan)
    eye = np.eye(n_classes, dtype=np.float32)
    for fold, group in enumerate(folds):
        test = groups == group
        train = ~test
        if test.sum() == 0 or train.sum() < 2:
            continue
        mean = features[train].mean(0)
        centred = features[train] - mean
        gram = centred.T @ centred + float(ridge_lambda) * np.eye(features.shape[1])
        hat = ((features[test] - mean) @ np.linalg.solve(gram, centred.T)).astype(np.float32)
        for begin in range(0, n_total, chunk):
            block = permuted[begin:begin + chunk]
            targets = eye[block[:, train]]                               # (c, n_train, K)
            scores = np.matmul(hat[None], targets) + targets.mean(1)[:, None, :]
            predicted = scores.argmax(-1)
            truth = block[:, test]
            hits = predicted == truth
            accuracy[begin:begin + chunk, fold] = hits.mean(1)
            recalls = np.full((len(block), n_classes), np.nan)
            for k in range(n_classes):
                members = truth == k
                count = members.sum(1)
                ok = count > 0
                recalls[ok, k] = (hits & members).sum(1)[ok] / count[ok]
            balanced[begin:begin + chunk, fold] = np.nanmean(recalls, axis=1)
    acc = np.nanmean(accuracy, axis=1)
    bal = np.nanmean(balanced, axis=1)

    def summary(values):
        observed, null = float(values[0]), values[1:]
        if null.size == 0:
            return {"observed": observed, "p_value": None}
        return {
            "observed": observed,
            "null_mean": float(null.mean()),
            "null_q95": float(np.quantile(null, 0.95)),
            "null_max": float(null.max()),
            "p_value": float((1 + np.sum(null >= observed)) / (1 + null.size)),
        }

    return {"accuracy": summary(acc), "balanced_accuracy": summary(bal), "n_folds": int(np.isfinite(accuracy[0]).sum()),
            "n_classes": int(n_classes)}


def logistic_cv_accuracy(features, labels, groups, C=1.0):
    """Leave-one-group-out accuracy of the maze assay's decoder (descriptive)."""

    from sklearn.linear_model import LogisticRegression

    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for group in np.unique(groups):
            test = groups == group
            train = ~test
            if test.sum() == 0 or len(np.unique(labels[train])) < 2:
                continue
            decoder = LogisticRegression(C=C, max_iter=100, class_weight="balanced", tol=1e-3)
            decoder.fit(features[train], labels[train])
            scores.append(float(decoder.score(features[test], labels[test])))
    return float(np.mean(scores)) if scores else float("nan")


def decodability(data, family, *, min_time, n_permutations, ridge_lambda, logistic_C, seed, row_filter=None):
    """Per-slot decodability with one independent row per block."""

    spec = data["families"][family]
    labels = spec["labels"]
    entries = []
    for column, slot in enumerate(spec["slots"]):
        valid = (labels[:, column] >= 0) & (data["time"] >= int(min_time))
        if row_filter is not None:
            valid &= row_filter
        rows = one_row_per_block(data["block"], valid, named_rng(seed, family, slot, "rows"))
        holdout = "group_alt" if slot == 0 else spec["holdout_future"]
        entry = {
            "slot": int(slot),
            "n_rows": int(rows.size),
            "held_out": data["group_names"][holdout],
            "rows_sha256": hash_arrays(data["block"][rows], data["time"][rows]),
        }
        y = labels[rows, column]
        if rows.size < 60 or len(np.unique(y)) < 2 or len(np.unique(data[holdout][rows])) < 2:
            entry["skipped"] = "too few rows, classes or folds"
            entries.append(entry)
            continue
        X = standardise(data["rates"][rows])
        groups = data[holdout][rows]
        strata = data["stratum"][rows]
        strata_used = data.get("stratum_definition", "strata")
        if not labels_vary_within_strata(y, strata):
            # The label is a function of the stratum (the current location itself):
            # a permutation within those strata would leave every label where it is.
            # Permute within sequence position only.
            position = data.get("stratum_position")
            strata = position[rows] if position is not None else np.zeros(rows.size, dtype=np.int64)
            strata_used = data.get("stratum_position_definition", "none") if position is not None else "none"
        test = ridge_permutation_test(
            X, y, groups, strata, n_permutations=n_permutations,
            ridge_lambda=ridge_lambda, rng=named_rng(seed, family, slot, "labels"))
        entry.update({
            "labels_sha256": hash_arrays(y),
            "permuted_within": strata_used,
            "n_classes": test["n_classes"],
            "nominal_chance": 1.0 / test["n_classes"],
            "n_folds": test["n_folds"],
            "accuracy": test["accuracy"]["observed"],
            "accuracy_null_mean": test["accuracy"].get("null_mean"),
            "accuracy_null_q95": test["accuracy"].get("null_q95"),
            "p_value": test["accuracy"]["p_value"],
            "balanced_accuracy": test["balanced_accuracy"]["observed"],
            "balanced_accuracy_null_mean": test["balanced_accuracy"].get("null_mean"),
            "balanced_accuracy_p_value": test["balanced_accuracy"]["p_value"],
            "logistic_accuracy_maze_settings": logistic_cv_accuracy(X, y, groups, C=logistic_C),
        })
        entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# anatomy: the maze assay's relative-subspace estimator
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _prepared_subspace_data(prepared):
    """Feed already-assembled rows to ``find_orthogonal_subspaces`` unchanged.

    The fitter builds its rows from time-aligned maze trials; ABCD blocks have
    variable length, so the rows are assembled here and the fitter's
    data-preparation step is substituted for the duration of the call.  The
    loss, optimiser, schedule and stopping rule are the original code.
    """

    original = subspace_utils.process_subspace_trial_data
    subspace_utils.process_subspace_trial_data = lambda *args, **kwargs: prepared
    try:
        yield
    finally:
        subspace_utils.process_subspace_trial_data = original


def residualise_on_strata(rates, strata, use):
    """Subtract, from every row, the mean rate vector of its stratum.

    Strata are (current location x previous observation x sequence position);
    means are taken over the rows flagged by ``use``.  What remains cannot be
    predicted from the last two observations and from how far the sequence
    has progressed.
    """

    residual = np.array(rates, dtype=np.float32, copy=True)
    for stratum in np.unique(strata[use]):
        members = use & (strata == stratum)
        residual[strata == stratum] -= rates[members].mean(axis=0)
    return residual


def labels_vary_within_strata(labels, strata):
    """False when the label is a function of the stratum (nothing left to decode)."""

    order = np.lexsort((labels, strata))
    ordered_strata, ordered_labels = strata[order], labels[order]
    same_stratum = ordered_strata[1:] == ordered_strata[:-1]
    return bool(np.any(same_stratum & (ordered_labels[1:] != ordered_labels[:-1])))


def fit_relative_subspaces(data, family, *, min_time, max_rows_per_slot, seed, row_filter=None,
                           residualise=False, warmup=500, max_iters=2000):
    """Jointly fit one decoding subspace per slot (maze estimator).

    Returns unit-normalised decoders ``Csubs`` (slot, class, unit), the slots
    actually fitted, per-slot row counts/hashes and training accuracies.
    With ``residualise`` the means of the residualisation strata
    (``stratum_residual``; ``stratum`` if a dataset defines no finer one) are
    removed from the rates first and slots whose label is fixed by the stratum
    (the current location) are left out.
    """

    spec = data["families"][family]
    labels = spec["labels"]
    n_classes = int(data["n_classes"])
    usable = data["time"] >= int(min_time)
    if row_filter is not None:
        usable = usable & row_filter
    residual_strata = data.get("stratum_residual", data["stratum"])
    rates_source = residualise_on_strata(data["rates"], residual_strata, usable) if residualise else data["rates"]
    rates_list, target_list, slots, n_rows, row_hashes = [], [], [], [], []
    for column, slot in enumerate(spec["slots"]):
        valid = (labels[:, column] >= 0) & usable
        rows = np.flatnonzero(valid)
        if residualise and rows.size and not labels_vary_within_strata(labels[rows, column], residual_strata[rows]):
            continue
        if rows.size > int(max_rows_per_slot):
            rows = np.sort(named_rng(seed, family, slot, "subspace").choice(rows, int(max_rows_per_slot), replace=False))
        if rows.size < 60 or len(np.unique(labels[rows, column])) < 2:
            continue
        rates_list.append(torch.tensor(rates_source[rows].T, dtype=torch.float32))
        target_list.append(torch.nn.functional.one_hot(
            torch.tensor(labels[rows, column], dtype=torch.int64), num_classes=n_classes).T)
        slots.append(int(slot))
        n_rows.append(int(rows.size))
        row_hashes.append(hash_arrays(data["block"][rows], data["time"][rows]))
    if len(slots) < 2:
        return None
    pairs = [[(0, slot)] for slot in slots]
    prepared = (pairs, pairs, rates_list, target_list, n_classes)
    torch_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(int(seed))
        with _prepared_subspace_data(prepared), contextlib.redirect_stdout(io.StringIO()):
            normalised, raw, biases = subspace_utils.find_orthogonal_subspaces(
                None, slot_type="relative", return_all=True, warmup=int(warmup), max_iters=int(max_iters))
        training_accuracy = subspace_utils.calc_decoding_accs(
            rates_list, target_list, torch.tensor(raw), torch.tensor(biases))
    finally:
        torch.random.set_rng_state(torch_state)
    return {
        "Csubs": np.asarray(normalised, dtype=np.float64),
        "slots": slots,
        "n_rows": n_rows,
        "rows_sha256": row_hashes,
        "training_accuracy": [float(value) for value in training_accuracy],
    }


def unit_mass(Csubs):
    """Maze assay definition: norm over classes of the unit-normalised decoders."""

    mass = np.linalg.norm(Csubs, axis=1)
    return mass / mass.sum(axis=1, keepdims=True)


def unit_axes(model):
    """Anatomical axes (unit -> coordinate), named as in the maze assay."""

    axes: dict[str, np.ndarray] = {}
    embedding_dir = Path(model._embedding_dir()) if hasattr(model, "_embedding_dir") else None
    if embedding_dir is not None and (embedding_dir / "distance_matrix.npy").is_file():
        distance = np.asarray(np.load(embedding_dir / "distance_matrix.npy"), dtype=float)
        anchor_file = embedding_dir / "anchor_unit_indices.npy"
        if anchor_file.is_file():
            anchor = np.unique(np.load(anchor_file).astype(np.int64).reshape(-1))
            axes["anchor_distance_mm"] = distance[:, anchor].mean(axis=1)
        else:
            axes["anchor_distance_mm"] = distance[:, int(model.anchor_index)]
        surface = REPO_ROOT / "data/embedding/raw_surface_data/human/fs_lr32/surf/fs_lr32.l.midthickness.surf.gii"
        sampled = embedding_dir / "sampled_indices.npy"
        if surface.is_file() and sampled.is_file():
            import nibabel as nib

            positions = np.asarray(nib.load(str(surface)).agg_data()[0], dtype=float)
            axes["surface_z_mm"] = positions[np.load(sampled).astype(np.int64).reshape(-1), 2]
    else:  # synthetic embeddings used in tests have no files
        axes["anchor_distance_normalised"] = model._anchor_axis_distance().detach().cpu().numpy().astype(float)
    return axes


def com_slope(weights, axis, slots):
    """Least-squares slope of the mass-weighted centre of mass against slot."""

    x = np.asarray(slots, dtype=float)
    x = x - x.mean()
    return float((x * (weights @ axis)).sum() / (x * x).sum())


def slope_permutation_test(weights, axis, slots, rng, n_permutations):
    """Slope with a unit-coordinate permutation null (as the maze assessment)."""

    if len(slots) < 2:
        return None
    x = np.asarray(slots, dtype=float)
    x = x - x.mean()
    observed = com_slope(weights, axis, slots)
    permutations = np.argsort(rng.random((int(n_permutations), len(axis))), axis=1)
    null = (axis[permutations] @ weights.T) @ x / (x * x).sum()
    return {
        "slots": [int(s) for s in slots],
        "slope": observed,
        "p_two_sided": float((1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null))),
        "z": float((observed - null.mean()) / max(null.std(), 1e-12)),
        "null_sd": float(null.std()),
    }


def anatomy_summary(weights, slots, axes, band, decodable_future, rng_factory, n_permutations):
    """COM per slot, slopes over future slots, band fraction, outside-band slope."""

    slots = [int(s) for s in slots]
    future = [i for i, s in enumerate(slots) if s >= 1]
    gated = [i for i, s in enumerate(slots) if s in set(decodable_future)]
    pairs = [(a, b) for a in range(len(slots)) for b in range(a + 1, len(slots))]
    overlap = [float(np.minimum(weights[a], weights[b]).sum()) for a, b in pairs]
    out = {
        "slots": slots,
        "median_pairwise_mass_overlap": float(np.median(overlap)) if overlap else None,
        "band_mass_fraction": [float(v) for v in weights[:, band].sum(axis=1)],
        "band_size_fraction": float(band.mean()),
        "axes": {},
    }
    outside = ~band
    for name, axis in axes.items():
        com = weights @ axis
        spread = np.sqrt(np.maximum(weights @ axis**2 - com**2, 0.0))
        entry = {
            "centre_of_mass": [float(v) for v in com],
            "spread_sd": [float(v) for v in spread],
            "uniform_centre_of_mass": float(axis.mean()),
            "future_slots": slope_permutation_test(
                weights[future], axis, [slots[i] for i in future], rng_factory(name, "future"), n_permutations),
            "decodable_future_slots": slope_permutation_test(
                weights[gated], axis, [slots[i] for i in gated], rng_factory(name, "gated"), n_permutations),
        }
        if outside.sum() >= 2 and band.sum() >= 1:
            renormalised = weights[:, outside] / weights[:, outside].sum(axis=1, keepdims=True)
            entry["outside_band"] = {
                "centre_of_mass": [float(v) for v in renormalised @ axis[outside]],
                "future_slots": slope_permutation_test(
                    renormalised[future], axis[outside], [slots[i] for i in future],
                    rng_factory(name, "outside"), n_permutations),
            }
        out["axes"][name] = entry
    return out


# ---------------------------------------------------------------------------
# full analysis of one dataset
# ---------------------------------------------------------------------------


def settings_signature(settings):
    return hashlib.sha256(json.dumps(json_ready(settings), sort_keys=True).encode()).hexdigest()


def analyse_dataset(data, axes, band, settings, *, progress=None):
    """Decodability + anatomy for every family of an assembled dataset."""

    def say(message):
        if progress is not None:
            progress(message)

    seed = int(settings["seed"])
    results = {
        "schema": SCHEMA,
        "settings": dict(settings),
        "settings_sha256": settings_signature(settings),
        "collection": data["collection"],
        "stratum_definition": data.get("stratum_definition"),
        "residual_stratum_definition": data.get("stratum_residual_definition", data.get("stratum_definition")),
        "n_units": int(data["rates"].shape[1]),
        "axes": sorted(axes),
        "families": {},
    }
    arrays = {f"axis_{name}": np.asarray(axis, dtype=float) for name, axis in axes.items()}
    arrays["band"] = np.asarray(band, dtype=bool)
    for family, spec in data["families"].items():
        started = time.time()
        entries = decodability(
            data, family, min_time=settings["min_time"], n_permutations=settings["n_label_permutations"],
            ridge_lambda=settings["ridge_lambda"], logistic_C=settings["logistic_C"], seed=seed)
        say(f"{family}: decodability done in {time.time() - started:.0f} s")
        decodable_future = [
            entry["slot"] for entry in entries
            if entry["slot"] >= 1 and entry.get("p_value") is not None and entry["p_value"] < settings["alpha"]
        ]
        family_result = {
            "label": spec["label"],
            "slots": [int(s) for s in spec["slots"]],
            "decodability": entries,
            "decodable_future_slots": decodable_future,
        }
        started = time.time()
        fit_options = {
            "min_time": settings["min_time"], "max_rows_per_slot": settings["max_rows_per_slot"], "seed": seed,
            "warmup": settings.get("subspace_warmup", 500), "max_iters": settings.get("subspace_max_iters", 2000),
        }
        fit = fit_relative_subspaces(data, family, **fit_options)
        say(f"{family}: subspace fit done in {time.time() - started:.0f} s")
        if fit is not None:
            weights = unit_mass(fit["Csubs"])
            family_result["subspaces"] = {key: fit[key] for key in ("slots", "n_rows", "rows_sha256", "training_accuracy")}
            family_result["anatomy"] = anatomy_summary(
                weights, fit["slots"], axes, np.asarray(band, dtype=bool), decodable_future,
                lambda *names: named_rng(seed, family, "axis", *names), settings["n_axis_permutations"])
            arrays[f"{family}_weights"] = weights
            arrays[f"{family}_slots"] = np.asarray(fit["slots"])
            if settings.get("split_halves"):
                halves = {}
                for half in (0, 1):
                    half_fit = fit_relative_subspaces(
                        data, family, **fit_options, row_filter=(data["block"] % 2) == half)
                    if half_fit is not None and half_fit["slots"] == fit["slots"]:
                        arrays[f"{family}_weights_half{half}"] = unit_mass(half_fit["Csubs"])
                        halves[f"half{half}"] = {
                            name: com_slope(unit_mass(half_fit["Csubs"])[[i for i, s in enumerate(fit["slots"]) if s >= 1]],
                                            axis, [s for s in fit["slots"] if s >= 1])
                            for name, axis in axes.items()
                        }
                family_result["split_half_future_slopes"] = halves
                say(f"{family}: split halves done")
        else:
            family_result["subspaces"] = None
        if settings.get("residualised", True):
            started = time.time()
            residual_fit = fit_relative_subspaces(data, family, **fit_options, residualise=True)
            say(f"{family}: residualised subspace fit done in {time.time() - started:.0f} s")
            if residual_fit is not None:
                residual_weights = unit_mass(residual_fit["Csubs"])
                family_result["subspaces_residualised"] = {
                    key: residual_fit[key] for key in ("slots", "n_rows", "rows_sha256", "training_accuracy")}
                family_result["anatomy_residualised"] = anatomy_summary(
                    residual_weights, residual_fit["slots"], axes, np.asarray(band, dtype=bool), decodable_future,
                    lambda *names: named_rng(seed, family, "axis-residualised", *names), settings["n_axis_permutations"])
                arrays[f"{family}_weights_residualised"] = residual_weights
                arrays[f"{family}_slots_residualised"] = np.asarray(residual_fit["slots"])
        results["families"][family] = family_result
    return results, arrays


# ---------------------------------------------------------------------------
# matched comparison with the untrained control
# ---------------------------------------------------------------------------


MATCHED_SETTINGS = ("n_batches", "batch_size", "seed", "max_step_lag", "min_time", "max_rows_per_slot",
                    "ridge_lambda", "logistic_C", "n_label_permutations", "n_axis_permutations", "alpha",
                    "residualised", "subspace_warmup", "subspace_max_iters", "forced_choice")


def matched_sampling_checks(result, control):
    """Verify from recorded hashes that two analyses used matched conditions."""

    checks = {
        "same_schema": result["schema"] == control["schema"],
        "same_policy": result["collection"]["policy"] == control["collection"]["policy"],
        "same_settings": all(result["settings"].get(k) == control["settings"].get(k) for k in MATCHED_SETTINGS),
        "same_block_conditions": result["collection"]["block_conditions_sha256"] == control["collection"]["block_conditions_sha256"],
        "same_blocks_kept": result["collection"]["n_completed_blocks"] == control["collection"]["n_completed_blocks"],
        "same_row_identities": result["collection"].get("row_identity_sha256") == control["collection"].get("row_identity_sha256"),
    }
    same_paths = result["collection"].get("paths_sha256") == control["collection"].get("paths_sha256")
    network_independent = all(c["collection"].get("forced_choice") == "uniform" for c in (result, control))
    if network_independent:
        # the forced moves do not depend on the network: visited locations and labels must be identical
        checks["same_paths"] = same_paths
        checks["same_labels"] = result["collection"].get("labels_sha256") == control["collection"].get("labels_sha256")
    for family, entry in result["families"].items():
        other = control["families"].get(family)
        if other is None:
            checks[f"{family}_present_in_control"] = False
            continue
        checks[f"{family}_same_decoding_rows"] = (
            [e.get("rows_sha256") for e in entry["decodability"]] == [e.get("rows_sha256") for e in other["decodability"]])
        if network_independent:
            checks[f"{family}_same_decoding_labels"] = (
                [e.get("labels_sha256") for e in entry["decodability"]] == [e.get("labels_sha256") for e in other["decodability"]])
        if entry.get("subspaces") and other.get("subspaces"):
            checks[f"{family}_same_subspace_rows"] = entry["subspaces"]["rows_sha256"] == other["subspaces"]["rows_sha256"]
            checks[f"{family}_same_subspace_slots"] = entry["subspaces"]["slots"] == other["subspaces"]["slots"]
        if entry.get("subspaces_residualised") and other.get("subspaces_residualised"):
            checks[f"{family}_same_residualised_rows"] = (
                entry["subspaces_residualised"]["rows_sha256"] == other["subspaces_residualised"]["rows_sha256"])
    checks["all_matched"] = all(bool(value) for value in checks.values())
    # Reported in every case.  Required above when the forced moves are network
    # independent; under policy-weighted forcing the visited locations can
    # differ where two moves were optimal, and this entry says whether they did.
    checks["identical_paths_informative"] = same_paths
    return checks


def paired_slope_difference(weights, control_weights, axis, slots, rng, n_permutations):
    """Slope(trained) - slope(control) with a paired unit-coordinate permutation null."""

    if len(slots) < 2:
        return None
    x = np.asarray(slots, dtype=float)
    x = x - x.mean()
    difference = weights - control_weights
    observed = float(((difference @ axis) * x).sum() / (x * x).sum())
    permutations = np.argsort(rng.random((int(n_permutations), len(axis))), axis=1)
    null = (axis[permutations] @ difference.T) @ x / (x * x).sum()
    return {
        "slots": [int(s) for s in slots],
        "slope": com_slope(weights, axis, slots),
        "control_slope": com_slope(control_weights, axis, slots),
        "difference": observed,
        "p_one_sided_greater": float((1 + np.sum(null >= observed)) / (1 + len(null))),
        "p_two_sided": float((1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null))),
        "z": float((observed - null.mean()) / max(null.std(), 1e-12)),
    }


def compare_with_control(result, arrays, control, control_arrays, *, require_matched=True):
    """Paired comparison of a checkpoint with the untrained control.

    The gradient of a family/axis is called supported only if all of these
    hold: at least two future slots are decodable above the permutation null
    in the checkpoint; the COM slope over those slots is positive with
    coordinate-permutation p < alpha; and it exceeds the control's slope over
    the same slots (paired one-sided p < alpha).  With split halves, the
    difference must also be positive in both independent halves.  The same
    three criteria are evaluated a second time on the residualised subspaces
    (``residualised``), which is the stricter statement: an anatomical
    ordering of future information beyond what the last two observations
    determine.
    """

    checks = matched_sampling_checks(result, control)
    if require_matched and not checks["all_matched"]:
        failed = [key for key, value in checks.items() if key not in ("all_matched", "identical_paths_informative") and not value]
        raise ValueError(f"checkpoint and control analyses are not matched: {failed}")
    alpha = float(result["settings"]["alpha"])
    seed = int(result["settings"]["seed"])
    n_permutations = int(result["settings"]["n_axis_permutations"])
    out = {"matched_sampling": checks, "control_checkpoint": control.get("checkpoint"), "families": {}}
    for family, entry in result["families"].items():
        if f"{family}_weights" not in arrays or f"{family}_weights" not in control_arrays:
            continue
        slots = [int(s) for s in arrays[f"{family}_slots"]]
        weights, control_weights = arrays[f"{family}_weights"], control_arrays[f"{family}_weights"]
        future = [i for i, s in enumerate(slots) if s >= 1]
        gated = [i for i, s in enumerate(slots) if s in set(entry["decodable_future_slots"])]
        control_decoding = {e["slot"]: e for e in control["families"][family]["decodability"]}
        family_out = {
            "decodable_future_slots": entry["decodable_future_slots"],
            "control_decodable_future_slots": control["families"][family]["decodable_future_slots"],
            "accuracy_minus_control": {
                str(e["slot"]): (e["accuracy"] - control_decoding[e["slot"]]["accuracy"])
                for e in entry["decodability"]
                if "accuracy" in e and "accuracy" in control_decoding.get(e["slot"], {})
            },
            "axes": {},
        }
        for name in result["axes"]:
            axis = arrays[f"axis_{name}"]
            comparison = {
                "future_slots": paired_slope_difference(
                    weights[future], control_weights[future], axis, [slots[i] for i in future],
                    named_rng(seed, family, name, "paired-future"), n_permutations),
                "decodable_future_slots": paired_slope_difference(
                    weights[gated], control_weights[gated], axis, [slots[i] for i in gated],
                    named_rng(seed, family, name, "paired-gated"), n_permutations),
            }
            own = entry["anatomy"]["axes"][name]["decodable_future_slots"]
            gated_comparison = comparison["decodable_future_slots"]
            halves = None
            if all(f"{family}_weights_half{h}" in store for h in (0, 1) for store in (arrays, control_arrays)) and len(gated) >= 2:
                halves = [
                    com_slope(arrays[f"{family}_weights_half{h}"][gated], axis, [slots[i] for i in gated])
                    - com_slope(control_arrays[f"{family}_weights_half{h}"][gated], axis, [slots[i] for i in gated])
                    for h in (0, 1)
                ]
                comparison["split_half_differences"] = [float(v) for v in halves]
            criteria = {
                "at_least_two_decodable_future_slots": len(gated) >= 2,
                "slope_positive_and_significant": bool(own and own["slope"] > 0 and own["p_two_sided"] < alpha),
                "exceeds_untrained_control": bool(
                    gated_comparison and gated_comparison["difference"] > 0 and gated_comparison["p_one_sided_greater"] < alpha),
            }
            if halves is not None:
                criteria["difference_positive_in_both_halves"] = bool(all(v > 0 for v in halves))
            comparison["criteria"] = criteria
            comparison["gradient_supported"] = bool(all(criteria.values()))
            # the same questions for activity with the recent observations removed
            key = f"{family}_weights_residualised"
            if key in arrays and key in control_arrays and list(arrays[f"{family}_slots_residualised"]) == list(control_arrays[f"{family}_slots_residualised"]):
                residual_slots = [int(s) for s in arrays[f"{family}_slots_residualised"]]
                residual_future = [i for i, s in enumerate(residual_slots) if s >= 1]
                residual_gated = [i for i, s in enumerate(residual_slots) if s in set(entry["decodable_future_slots"])]
                residual = {
                    "future_slots": paired_slope_difference(
                        arrays[key][residual_future], control_arrays[key][residual_future], axis,
                        [residual_slots[i] for i in residual_future], named_rng(seed, family, name, "paired-residual-future"), n_permutations),
                    "decodable_future_slots": paired_slope_difference(
                        arrays[key][residual_gated], control_arrays[key][residual_gated], axis,
                        [residual_slots[i] for i in residual_gated], named_rng(seed, family, name, "paired-residual-gated"), n_permutations),
                }
                own_residual = (entry.get("anatomy_residualised") or {}).get("axes", {}).get(name, {}).get("decodable_future_slots")
                gated_residual = residual["decodable_future_slots"]
                residual["criteria"] = {
                    "at_least_two_decodable_future_slots": len(residual_gated) >= 2,
                    "slope_positive_and_significant": bool(own_residual and own_residual["slope"] > 0 and own_residual["p_two_sided"] < alpha),
                    "exceeds_untrained_control": bool(
                        gated_residual and gated_residual["difference"] > 0 and gated_residual["p_one_sided_greater"] < alpha),
                }
                residual["gradient_supported"] = bool(all(residual["criteria"].values()))
                comparison["residualised"] = residual
            family_out["axes"][name] = comparison
        out["families"][family] = family_out
    return out


# ---------------------------------------------------------------------------
# checkpoint-level driver, caching and plotting
# ---------------------------------------------------------------------------


def run_base_and_name(checkpoint: Path) -> tuple[Path, str, Path]:
    """Return (base directory above models/, run folder name, run directory)."""

    from scripts.ABCD_task.abcd_analysis_common import _managed_run_directory

    run_dir = _managed_run_directory(checkpoint)
    if run_dir is None:
        raise FileNotFoundError(f"{checkpoint} is not inside a managed run directory")
    parts = run_dir.parts
    if "models" not in parts:
        raise ValueError(f"managed run is not under a models/ directory: {run_dir}")
    index = len(parts) - 1 - parts[::-1].index("models")
    return Path(*parts[:index]), run_dir.name, run_dir


def output_directory(checkpoint: Path, policy: str) -> Path:
    base, run_name, _ = run_base_and_name(checkpoint)
    return base / "data" / "abcd_task_analyses" / run_name / "decoder_gradient" / policy / checkpoint.stem


def checkpoint_update(checkpoint: Path) -> int | None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    value = payload.get("completed_updates") if isinstance(payload, Mapping) else None
    return None if value is None else int(value)


def load_saved(directory: Path):
    result = json.loads((directory / "decoder_gradient.json").read_text(encoding="utf8"))
    with np.load(directory / "decoder_gradient.npz") as handle:
        arrays = {key: handle[key] for key in handle.files}
    return result, arrays


def analyse_checkpoint(checkpoint, *, policy, settings, output_dir=None, force=False, min_completion=None, progress=print):
    """Analyse one checkpoint under one policy (cached by settings signature).

    ``min_completion`` (autonomous only) skips decoding when fewer blocks than
    this fraction were completed; the outcome is still recorded.
    """

    from scripts.ABCD_task.abcd_analysis_common import infer_portable_files, reconstruct_trained_model

    checkpoint = Path(checkpoint).expanduser().resolve()
    directory = Path(output_dir) if output_dir else output_directory(checkpoint, policy)
    settings = {**DEFAULT_SETTINGS, **settings}
    signature = settings_signature({**settings, "policy": policy, "min_completion": min_completion})
    saved = directory / "decoder_gradient.json"
    if saved.is_file() and not force:
        previous = json.loads(saved.read_text(encoding="utf8"))
        # best.pt and latest.pt are rewritten while a run trains: reuse a stored result
        # only if it describes the update the file holds now
        if previous.get("run_signature") == signature and previous.get("update") == checkpoint_update(checkpoint):
            arrays = {}
            if (directory / "decoder_gradient.npz").is_file():
                with np.load(directory / "decoder_gradient.npz") as handle:
                    arrays = {key: handle[key] for key in handle.files}
            return previous, arrays, directory

    state_path, config_path = infer_portable_files(checkpoint)
    with contextlib.redirect_stdout(io.StringIO()):
        model, kwargs = reconstruct_trained_model(state_path, config_path)
    started = time.time()
    data = collect_abcd_rows(
        model, kwargs, policy=policy, n_batches=settings["n_batches"], batch_size=settings["batch_size"],
        seed=settings["seed"], max_step_lag=settings["max_step_lag"], forced_choice=settings["forced_choice"])
    collection = data["collection"]
    progress(f"[{checkpoint.stem} {policy}] collected {collection['n_blocks']} blocks "
             f"(completed {collection['completion_rate']:.3f}, greedy optimal {collection['greedy_action_optimal_fraction']:.3f}) "
             f"in {time.time() - started:.0f} s")
    header = {
        "run": Path(config_path).parent.name,
        "checkpoint": str(checkpoint),
        "checkpoint_name": checkpoint.stem,
        "update": checkpoint_update(checkpoint),
        "run_signature": signature,
    }
    directory.mkdir(parents=True, exist_ok=True)
    too_few = min_completion is not None and collection["completion_rate"] < float(min_completion)
    if too_few or collection["n_completed_blocks"] == 0:
        reason = (f"completion rate {collection['completion_rate']:.3f} below the required {float(min_completion):.3f}"
                  if too_few else "no block was completed")
        result = {"schema": SCHEMA, **header, "settings": settings, "collection": collection, "eligible": False,
                  "reason": reason, "families": {}}
        saved.write_text(json.dumps(json_ready(result), indent=2), encoding="utf8")
        return result, {}, directory
    band = model.same_end_unit_mask.detach().cpu().numpy() > 0.5
    result, arrays = analyse_dataset(data, unit_axes(model), band, settings,
                                     progress=lambda message: progress(f"[{checkpoint.stem} {policy}] {message}"))
    result = {**header, **result, "eligible": True}
    saved.write_text(json.dumps(json_ready(result), indent=2), encoding="utf8")
    np.savez_compressed(directory / "decoder_gradient.npz", **arrays)
    return json_ready(result), arrays, directory


def plot_checkpoint(result, arrays, path, control=None, control_arrays=None, comparison=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = [name for name in result["families"] if f"{name}_weights" in arrays]
    axes_names = result["axes"]
    n_cols = 2 + len(axes_names)
    figure, grid = plt.subplots(max(len(families), 1), n_cols, figsize=(4.4 * n_cols, 3.7 * max(len(families), 1)), squeeze=False)
    titles = {"step_lag": "step lag d (moves ahead)", "goal_lag": "goal lag h (goals ahead)"}
    for row, family in enumerate(families):
        entry = result["families"][family]
        tested = [e for e in entry["decodability"] if "accuracy" in e]
        slots = [e["slot"] for e in tested]
        panel = grid[row, 0]
        panel.fill_between(slots, [e["accuracy_null_mean"] for e in tested], [e["accuracy_null_q95"] for e in tested],
                           color="0.85", label="permutation null (mean to 95th pct)")
        panel.plot(slots, [e["accuracy"] for e in tested], "-", color="k", lw=1)
        for e in tested:
            significant = e["p_value"] is not None and e["p_value"] < result["settings"]["alpha"]
            panel.plot(e["slot"], e["accuracy"], "o", color="k", mfc="k" if significant else "w", ms=7)
        if control is not None:
            other = [e for e in control["families"][family]["decodability"] if "accuracy" in e]
            panel.plot([e["slot"] for e in other], [e["accuracy"] for e in other], "s--", color="tab:orange", ms=4, label="untrained control")
        panel.set_ylim(0, 1.02)
        panel.set_xlabel(titles.get(family, family))
        panel.set_ylabel("held-out accuracy (ridge)")
        panel.set_title(f"{family.replace('_', ' ')}: decodability (filled = p < {result['settings']['alpha']})", fontsize=9)
        panel.legend(frameon=False, fontsize=7)
        anatomy = entry["anatomy"]
        fitted = anatomy["slots"]
        for column, name in enumerate(axes_names, start=1):
            panel = grid[row, column]
            summary = anatomy["axes"][name]
            panel.axhline(summary["uniform_centre_of_mass"], color="0.6", lw=0.8)
            panel.plot(fitted, summary["centre_of_mass"], "o-", color="tab:blue", label="checkpoint")
            residual_anatomy = entry.get("anatomy_residualised")
            if residual_anatomy:
                panel.plot(residual_anatomy["slots"], residual_anatomy["axes"][name]["centre_of_mass"], "D-.", color="tab:green", ms=4,
                           label="checkpoint, recent observations removed")
                if control_arrays is not None and f"{family}_weights_residualised" in control_arrays:
                    panel.plot([int(v) for v in control_arrays[f"{family}_slots_residualised"]],
                               control_arrays[f"{family}_weights_residualised"] @ arrays[f"axis_{name}"], "x:", color="tab:red", ms=4,
                               label="control, recent observations removed")
            if control_arrays is not None and f"{family}_weights" in control_arrays:
                panel.plot(fitted, control_arrays[f"{family}_weights"] @ arrays[f"axis_{name}"], "s--", color="tab:orange", ms=4, label="untrained control")
            text = ""
            future = summary["future_slots"]
            if future:
                text = f"slope d>=1 {future['slope']:+.2f}/slot, p={future['p_two_sided']:.4f}"
            if comparison is not None and family in comparison["families"]:
                paired = comparison["families"][family]["axes"][name]
                gated = paired["decodable_future_slots"]
                if gated:
                    text += f"\nvs control {gated['difference']:+.2f}, p={gated['p_one_sided_greater']:.4f}"
                text += f"\nsupported: {paired['gradient_supported']}"
                if "residualised" in paired:
                    text += f"; beyond recent observations: {paired['residualised']['gradient_supported']}"
            panel.set_title(text, fontsize=8)
            panel.set_xlabel(titles.get(family, family))
            panel.set_ylabel(f"decoder COM, {name.replace('_', ' ')}")
            panel.legend(frameon=False, fontsize=7)
        panel = grid[row, n_cols - 1]
        panel.plot(fitted, anatomy["band_mass_fraction"], "o-", color="tab:green", label="checkpoint")
        if control_arrays is not None and f"{family}_weights" in control_arrays:
            panel.plot(fitted, control_arrays[f"{family}_weights"][:, arrays["band"]].sum(1), "s--", color="tab:orange", ms=4, label="untrained control")
        panel.axhline(anatomy["band_size_fraction"], color="0.6", lw=0.8)
        panel.set_xlabel(titles.get(family, family))
        panel.set_ylabel("decoder mass inside the location-input band")
        panel.set_title("grey line = band's share of units", fontsize=8)
        panel.legend(frameon=False, fontsize=7)
    collection = result["collection"]
    figure.suptitle(
        f"{result.get('run', '')}  {result.get('checkpoint_name', '')} (update {result.get('update')})  policy={collection['policy']}  "
        f"blocks {collection['n_completed_blocks']}/{collection['n_blocks']}  greedy optimal {collection['greedy_action_optimal_fraction']:.3f}",
        fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def print_summary(result, comparison=None):
    for family, entry in result["families"].items():
        tested = [e for e in entry["decodability"] if "accuracy" in e]
        print(f"{family}: accuracy " + ", ".join(
            f"{e['slot']}:{e['accuracy']:.3f}(null95 {e['accuracy_null_q95']:.3f}, p={e['p_value']:.4f})" for e in tested))
        print(f"   decodable future slots: {entry['decodable_future_slots']}")
        if entry.get("anatomy"):
            for name, summary in entry["anatomy"]["axes"].items():
                future = summary["future_slots"]
                print(f"   {name}: COM {[round(v, 2) for v in summary['centre_of_mass']]}"
                      + (f"; slope(future) {future['slope']:+.3f}, p={future['p_two_sided']:.4f}" if future else ""))
            print(f"   band mass fraction {[round(v, 3) for v in entry['anatomy']['band_mass_fraction']]} "
                  f"(band is {entry['anatomy']['band_size_fraction']:.3f} of units)")
        if entry.get("anatomy_residualised"):
            for name, summary in entry["anatomy_residualised"]["axes"].items():
                future = summary["future_slots"]
                print(f"   {name}, recent observations removed: slots {entry['anatomy_residualised']['slots']} "
                      f"COM {[round(v, 2) for v in summary['centre_of_mass']]}"
                      + (f"; slope(future) {future['slope']:+.3f}, p={future['p_two_sided']:.4f}" if future else ""))
        if comparison is not None and family in comparison["families"]:
            for name, paired in comparison["families"][family]["axes"].items():
                print(f"   vs control [{name}]: criteria {paired['criteria']} -> supported {paired['gradient_supported']}")
                if "residualised" in paired:
                    print(f"   vs control [{name}], recent observations removed: criteria {paired['residualised']['criteria']} "
                          f"-> supported {paired['residualised']['gradient_supported']}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="managed checkpoint file (best.pt, latest.pt or a snapshot)")
    parser.add_argument("--policy", choices=POLICIES, default="teacher_forced")
    parser.add_argument("--control", default=None, help="untrained checkpoint (snapshot at update 0) analysed under matched sampling")
    parser.add_argument("--min-completion", type=float, default=0.9, help="autonomous only: required fraction of completed blocks")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--force", action="store_true", help="recompute even if a result with the same settings exists")
    parser.add_argument("--threads", type=int, default=2)
    add_settings_arguments(parser)
    return parser


def add_settings_arguments(parser):
    parser.add_argument("--n-batches", type=int, default=DEFAULT_SETTINGS["n_batches"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_SETTINGS["batch_size"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SETTINGS["seed"])
    parser.add_argument("--max-step-lag", type=int, default=DEFAULT_SETTINGS["max_step_lag"])
    parser.add_argument("--min-time", type=int, default=DEFAULT_SETTINGS["min_time"],
                        help="first navigation step used (1 skips the instruction/navigation boundary step, as the maze assay does)")
    parser.add_argument("--n-label-permutations", type=int, default=DEFAULT_SETTINGS["n_label_permutations"])
    parser.add_argument("--n-axis-permutations", type=int, default=DEFAULT_SETTINGS["n_axis_permutations"])
    parser.add_argument("--max-rows-per-slot", type=int, default=DEFAULT_SETTINGS["max_rows_per_slot"])
    parser.add_argument("--ridge-lambda", type=float, default=DEFAULT_SETTINGS["ridge_lambda"])
    parser.add_argument("--alpha", type=float, default=DEFAULT_SETTINGS["alpha"])
    parser.add_argument("--split-halves", action="store_true",
                        help="also fit the subspaces on two disjoint halves of the blocks (replication of slopes)")
    parser.add_argument("--no-residualised", action="store_true",
                        help="skip the second subspace fit on activity from which the last two observations are removed")
    parser.add_argument("--forced-choice", choices=FORCED_CHOICES, default=DEFAULT_SETTINGS["forced_choice"],
                        help="teacher forcing: 'uniform' draws the forced move among the optimal moves with a seeded generator "
                             "(identical paths and labels for every checkpoint); 'policy' lets the model's policy choose (training regime)")
    parser.add_argument("--subspace-warmup", type=int, default=DEFAULT_SETTINGS["subspace_warmup"],
                        help="optimiser warm-up of the subspace fitter (maze assay value 500; lower only for smoke tests)")
    parser.add_argument("--subspace-max-iters", type=int, default=DEFAULT_SETTINGS["subspace_max_iters"],
                        help="iteration cap of the subspace fitter (maze assay value 2000; lower only for smoke tests)")


def settings_from_arguments(args):
    return {
        "n_batches": args.n_batches, "batch_size": args.batch_size, "seed": args.seed,
        "max_step_lag": args.max_step_lag, "min_time": args.min_time,
        "n_label_permutations": args.n_label_permutations, "n_axis_permutations": args.n_axis_permutations,
        "max_rows_per_slot": args.max_rows_per_slot, "ridge_lambda": args.ridge_lambda,
        "logistic_C": DEFAULT_SETTINGS["logistic_C"], "alpha": args.alpha, "split_halves": bool(args.split_halves),
        "residualised": not args.no_residualised, "forced_choice": args.forced_choice,
        "subspace_warmup": args.subspace_warmup, "subspace_max_iters": args.subspace_max_iters,
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(int(args.threads))
    settings = settings_from_arguments(args)
    if args.control is not None and args.policy != "teacher_forced":
        raise SystemExit("an untrained control can only be compared under --policy teacher_forced "
                         "(an untrained network does not complete blocks autonomously)")
    result, arrays, directory = analyse_checkpoint(
        args.checkpoint, policy=args.policy, settings=settings, output_dir=args.output_dir, force=args.force,
        min_completion=args.min_completion if args.policy == "autonomous" else None)
    if not result.get("eligible", True):
        print(f"not analysed: {result['reason']}")
        return 0
    control = control_arrays = comparison = None
    if args.control is not None:
        control, control_arrays, _ = analyse_checkpoint(args.control, policy=args.policy, settings=settings, force=args.force)
        comparison = compare_with_control(result, arrays, control, control_arrays)
        result["control_comparison"] = comparison
        (directory / "decoder_gradient.json").write_text(json.dumps(json_ready(result), indent=2), encoding="utf8")
    plot_checkpoint(result, arrays, directory / "decoder_gradient.png", control, control_arrays, comparison)
    print_summary(result, comparison)
    print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
