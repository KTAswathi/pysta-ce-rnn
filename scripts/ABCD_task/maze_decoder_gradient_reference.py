#!/usr/bin/env python3
"""Maze reference for the decoder-gradient analysis: trained model versus untrained control.

The step-lag analysis of ``abcd_decoder_gradient.py`` is applied, unchanged,
to the trained maze reference model and to an untrained network with the same
architecture, input routing, maze and trials.  This does three things:

1. checks the anatomy code against the stored maze conveyor assay (the stored
   relative subspaces must reproduce the stored centres of mass and slope);
2. checks that refitting the subspaces on freshly collected trials gives the
   same profile (the estimator and the data path are the maze assay's);
3. measures how much of the maze gradient exceeds what the untrained network
   shows under matched sampling, which is the target a new task has to reach.

Collection is teacher-forced: the model's training flags (the environment
follows the optimal move, the model's sampled action is only scored) with the
planning period fixed to its maximum.  With equal seeds the two networks see
identical trials (the optimal path is unique for a continuous reward
landscape), so rows and labels are identical.  This differs from the original
maze conveyor assay (``scripts/jensen_conveyor_assay.py``), which collects
autonomous greedy trials through ``pysta.utils.load_model``; an untrained
network has no matched autonomous trials.  ``collect_maze_rows(...,
policy="autonomous")`` reproduces the assay's regime for the trained model.

Usage::

    python scripts/ABCD_task/maze_decoder_gradient_reference.py
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pysta  # noqa: E402
import pysta.agents  # noqa: E402
from scripts.ABCD_task import abcd_decoder_gradient as core  # noqa: E402

DEFAULT_MODEL = (
    "MazeEnv_L4_max6/landscape_changing-rew_dynamic-rew_constant-maze/allo_planrew_plan5-6-7/CorticallyEmbeddedRNN/"
    "iter10_tau5.0_opt/N480_linout_cortical_mpfc_projected_mask_linear0p1_eseed42_ld0.12_dr1e-07_"
    "lfrac0.16666666666666666_loc1_rew0_wall0_roglobal_anchorautoanchor/model0"
)


def collect_maze_rows(model, *, n_batches, seed, max_step_lag, label, policy="teacher_forced"):
    """Maze trials -> one record per execution step (times 0..max_steps-1).

    ``teacher_forced`` uses the model's training flags; ``autonomous`` lets the
    model's own greedy actions drive the environment, as the original maze
    conveyor assay does (``pysta.utils.load_model`` defaults).
    """

    if policy not in core.POLICIES:
        raise ValueError(f"policy must be one of {core.POLICIES}, got {policy!r}")
    env = model.env
    saved_planning = env.planning_steps
    saved_flags = (model.greedy, model.force_optimal)
    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    rates_all, block_all, time_all, location_all, previous_all, labels_all = [], [], [], [], [], []
    condition_parts, action_optimal, greedy_optimal, n_steps = [], 0.0, 0.0, 0
    try:
        env.planning_steps = int(np.amax(saved_planning))  # as scripts/jensen_conveyor_assay.py
        if policy == "autonomous":
            model.greedy, model.force_optimal = True, False
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        with torch.no_grad():
            for batch_index in range(int(n_batches)):
                model.forward(store=True)
                store = model.store
                step_num = np.array([int(s["step_num"]) for s in store])
                execution = np.flatnonzero(step_num >= 0)
                locations = np.stack([np.asarray(s["loc"]) for s in store])[execution]            # (T, B)
                rates = np.stack([np.asarray(s["rs"]).reshape(env.batch, -1) for s in store])[execution].astype(np.float32)
                probabilities = np.stack([np.asarray(s["pi"]) for s in store])[execution]
                optimal = np.stack([np.asarray(s["optimal_actions"]) for s in store])[execution]
                actions = np.stack([np.asarray(s["action"]) for s in store])[execution]
                n_times, batch = locations.shape
                action_optimal += float((np.take_along_axis(optimal, actions[..., None], -1)[..., 0] > 0.5).sum())
                greedy_optimal += float((np.take_along_axis(optimal, probabilities.argmax(-1)[..., None], -1)[..., 0] > 0.5).sum())
                n_steps += n_times * batch
                labels = np.full((n_times, batch, max_step_lag + 1), -1, dtype=np.int64)
                for d in range(max_step_lag + 1):
                    labels[: n_times - d, :, d] = locations[d:]
                # the location shown one step earlier (code num_locs for the first execution step,
                # whose predecessor is the last planning step)
                previous = np.full((n_times, batch), int(env.num_locs), dtype=np.int64)
                previous[1:] = locations[:-1]
                previous_all.append(previous.reshape(-1))
                time_index = np.repeat(np.arange(n_times), batch)
                block_index = np.tile(np.arange(batch), n_times) + batch_index * batch
                rates_all.append(rates.reshape(n_times * batch, -1))
                block_all.append(block_index)
                time_all.append(time_index)
                location_all.append(locations.reshape(-1))
                labels_all.append(labels.reshape(n_times * batch, -1))
                condition_parts.append(np.asarray(env.rews, dtype=np.float32))
                condition_parts.append(locations[0])
    finally:
        env.planning_steps = saved_planning
        model.greedy, model.force_optimal = saved_flags
        torch.random.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
    data = {
        "rates": np.concatenate(rates_all),
        "block": np.concatenate(block_all).astype(np.int64),
        "time": np.concatenate(time_all).astype(np.int64),
        "location": np.concatenate(location_all).astype(np.int64),
        "n_classes": int(env.num_locs),
    }
    data["group_alt"] = data["block"] % 10                        # trial folds, used only for d = 0
    data["stratum"] = data["location"] * 16 + data["time"]
    data["stratum_position"] = data["time"]
    data["stratum_position_definition"] = "execution time"
    data["previous_observation"] = np.concatenate(previous_all).astype(np.int64)
    data["stratum_residual"] = data["stratum"] * (int(env.num_locs) + 1) + data["previous_observation"]
    data["stratum_residual_definition"] = "current location x previous location x execution time"
    data["group_names"] = {"location": "current location", "group_alt": "trial fold (10 folds)"}
    data["stratum_definition"] = "current location x execution time"
    data["families"] = {"step_lag": {
        "labels": np.concatenate(labels_all), "slots": list(range(max_step_lag + 1)),
        "holdout_future": "location", "label": "location d moves ahead",
    }}
    n_trials = int(n_batches) * env.batch
    data["collection"] = {
        "task": "maze", "model": label, "policy": policy, "forced_choice": "policy" if policy == "teacher_forced" else None,
        "policy_definition": (
            "the model's training flags (greedy=False, force_optimal=True), planning period fixed to its maximum"
            if policy == "teacher_forced" else
            "greedy=True, force_optimal=False (the model's own greedy actions), planning period fixed to its maximum, as the maze conveyor assay"),
        "n_blocks": n_trials, "n_completed_blocks": n_trials, "completion_rate": 1.0,
        "sampled_action_optimal_fraction": action_optimal / max(n_steps, 1),
        "greedy_action_optimal_fraction": greedy_optimal / max(n_steps, 1),
        "rows_from": "all trials, execution steps",
        "block_conditions_sha256": core.hash_arrays(*condition_parts),
        "n_navigation_rows": int(len(data["rates"])),
        "row_identity_sha256": core.hash_arrays(data["block"], data["time"]),
        "paths_sha256": core.hash_arrays(data["location"]),
    }
    return data


def untrained_control(trained, kwargs, seed):
    """Fresh network: same class, arguments, routing and maze; random initial weights."""

    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    try:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        arguments = {key: value for key, value in kwargs.items() if key != "batch_size"}
        with contextlib.redirect_stdout(io.StringIO()):
            control = pysta.agents.CorticallyEmbeddedRNN(copy.deepcopy(trained.env), **arguments)
    finally:
        torch.random.set_rng_state(torch_state)
        np.random.set_state(numpy_state)
    assert torch.equal(control.same_end_unit_mask, trained.same_end_unit_mask)
    assert torch.equal(control.mask_loc, trained.mask_loc) and torch.equal(control.mask_rew, trained.mask_rew)
    assert torch.equal(control.env.walls, trained.env.walls)
    return control


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--control-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "data" / "comparisons" / "decoder_gradient_maze_reference"))
    parser.add_argument("--threads", type=int, default=2)
    core.add_settings_arguments(parser)
    args = parser.parse_args(argv)
    torch.set_num_threads(int(args.threads))
    settings = {**core.DEFAULT_SETTINGS, **core.settings_from_arguments(args)}
    # The maze collection always reproduces the maze assay (the model's training
    # flags).  Optimal moves are unique in the reward-landscape maze, so the
    # forced path does not depend on the network; the comparison reports this.
    settings["forced_choice"] = "policy"
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "settings": settings}

    with open(REPO_ROOT / "models" / f"{args.model}.p", "rb") as handle:
        saved = pickle.load(handle)
    trained, kwargs = saved["rnn"], saved["kwargs"]
    axes = core.unit_axes(trained)
    band = trained.same_end_unit_mask.detach().cpu().numpy() > 0.5

    # 1. the stored maze conveyor assay must be reproduced by this module's anatomy code
    stored_dir = (REPO_ROOT / "data" / "rnn_analyses" / Path(args.model).parent / "jensen_conveyor" / Path(args.model).name)
    stored_geometry = stored_dir / "subspace_geometry.npz"
    if stored_geometry.is_file():
        with np.load(stored_geometry) as handle:
            stored_Csubs = np.asarray(handle["Csubs"], dtype=float)
            stored_axes = {name[len("axis_"):]: np.asarray(handle[name], dtype=float) for name in handle.files if name.startswith("axis_")}
        weights = core.unit_mass(stored_Csubs)
        slots = list(range(len(stored_Csubs)))
        report["stored_assay"] = {
            "axes_identical_to_stored": {name: bool(np.allclose(axes[name], stored_axes[name], atol=1e-4)) for name in stored_axes if name in axes},
            "anatomy": core.anatomy_summary(weights, slots, axes, band, [],
                                            lambda *names: core.named_rng(0, "stored", *names), settings["n_axis_permutations"]),
        }
        np.savez_compressed(output / "stored_assay_weights.npz", weights=weights)
        for name, entry in report["stored_assay"]["anatomy"]["axes"].items():
            print(f"stored assay [{name}]: COM {[round(v, 2) for v in entry['centre_of_mass']]}; "
                  f"slope(future) {entry['future_slots']['slope']:+.3f} p={entry['future_slots']['p_two_sided']:.4f}", flush=True)

    # 2. trained model, freshly collected trials, same estimator
    def run(model, label, seed_note):
        started = time.time()
        data = collect_maze_rows(model, n_batches=settings["n_batches"], seed=settings["seed"],
                                 max_step_lag=settings["max_step_lag"], label=label)
        print(f"[{label}] collected {data['collection']['n_blocks']} trials in {time.time() - started:.0f} s; "
              f"sampled action optimal {data['collection']['sampled_action_optimal_fraction']:.3f}", flush=True)
        result, arrays = core.analyse_dataset(data, axes, band, settings, progress=lambda m: print(f"[{label}] {m}", flush=True))
        result.update({"run": "maze reference", "checkpoint": label, "checkpoint_name": label, "update": seed_note})
        core.print_summary(result)
        (output / f"{label}.json").write_text(json.dumps(core.json_ready(result), indent=2), encoding="utf8")
        np.savez_compressed(output / f"{label}.npz", **arrays)
        return core.json_ready(result), arrays

    trained_result, trained_arrays = run(trained, "trained", "trained (200000 updates)")
    report["trained"] = {"collection": trained_result["collection"]}

    # 3. untrained controls under matched sampling
    report["controls"] = {}
    for control_seed in args.control_seeds:
        label = f"untrained_seed{control_seed}"
        control = untrained_control(trained, kwargs, control_seed)
        control_result, control_arrays = run(control, label, "untrained")
        comparison = core.compare_with_control(trained_result, trained_arrays, control_result, control_arrays)
        report["controls"][label] = comparison
        core.plot_checkpoint(trained_result, trained_arrays, output / f"trained_vs_{label}.png", control_result, control_arrays, comparison)
        core.print_summary(trained_result, comparison)
        print(f"matched sampling vs {label}: {comparison['matched_sampling']}", flush=True)
    (output / "maze_reference_report.json").write_text(json.dumps(core.json_ready(report), indent=2), encoding="utf8")
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
