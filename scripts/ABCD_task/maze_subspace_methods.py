#!/usr/bin/env python3
"""Maze N480 model: is the decoder gradient robust to how the lag subspaces are identified?

The trained maze reference model (the one in which the decoder gradient was
first observed) and untrained networks of the same architecture are analysed
with three ways of identifying one subspace per future lag, on the same
trials, rows and lag definitions (``subspace_methods.py``):

A. jointly fitted decoders with the overlap penalty (the existing method);
B. independently fitted decoders without any overlap penalty;
C. lag-specific PCA of neural activity, (i) of the class means of each lag and
   (ii) of the activity uniquely explained by each lag once the other lags are
   partialled out.

For each method the script draws the unit contributions on the cortical
surface, quantifies the centre of mass along z against future lag (with the
untrained controls and the removal of recent observations of the existing
analysis), and reports the principal angles between the lag subspaces with
their floors and chance levels.

Trials are collected exactly as in ``maze_decoder_gradient_reference.py``
(teacher-forced, same seeds), so method A on raw activity is the existing
reference analysis; the script confirms this against the stored reference.
``--policy autonomous`` analyses the trained model on its own greedy trials
instead, the regime of the original maze conveyor assay; untrained networks
have no matched autonomous trials, so that mode has no control.

Usage::

    python scripts/ABCD_task/maze_subspace_methods.py --control-seeds 0 1 2

Outputs (default ``data/comparisons/subspace_methods_maze_reference/``):
``trained.{json,npz}``, ``untrained_seed<k>.{json,npz}``, ``comparison.json``,
``summary.csv``, ``maze_subspace_methods_raw.png`` and
``maze_subspace_methods_recent_observations_removed.png``.  With
``--policy autonomous``: ``trained_autonomous.{json,npz}``,
``summary_autonomous.csv`` and the two figures with ``_autonomous`` before the
estimate.
"""

from __future__ import annotations

import argparse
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

from scripts.ABCD_task import abcd_decoder_gradient as core  # noqa: E402
from scripts.ABCD_task import maze_decoder_gradient_reference as maze_reference  # noqa: E402
from scripts.ABCD_task import subspace_methods as methods  # noqa: E402

MAZE_DEFAULTS = {"n_batches": 20, "n_label_permutations": 200, "n_axis_permutations": 5000, "max_rows_per_slot": 8000}
FIGURE_NAMES = {"raw": "maze_subspace_methods_raw.png", "residualised": "maze_subspace_methods_recent_observations_removed.png"}


def add_method_arguments(parser):
    parser.add_argument("--subspace-energy", type=float, default=methods.DEFAULT_SETTINGS["subspace_energy"],
                        help="a subspace keeps the fewest components reaching this share of its energy")
    parser.add_argument("--fixed-dim", type=int, default=0, help="use this many components for every subspace instead (0 = energy rule)")
    parser.add_argument("--n-angle-null", type=int, default=methods.DEFAULT_SETTINGS["n_angle_null"],
                        help="random subspace pairs per pair of dimensions for the chance level of the principal angles")
    parser.add_argument("--n-pca-permutations", type=int, default=methods.DEFAULT_SETTINGS["n_pca_permutations"],
                        help="label permutations for the significance and dimension of the PCA subspaces")
    parser.add_argument("--no-split-halves", action="store_true",
                        help="skip the fits on two halves of the blocks (no same-lag floor in the angle matrices)")
    parser.add_argument("--methods", nargs="+", choices=methods.METHODS, default=list(methods.METHODS))


def method_settings_from_arguments(args):
    return {**core.settings_from_arguments(args), "subspace_energy": args.subspace_energy, "fixed_dim": args.fixed_dim,
            "n_angle_null": args.n_angle_null, "n_pca_permutations": args.n_pca_permutations,
            "angle_split_halves": not args.no_split_halves}


def load_arrays(path):
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def reproduces_reference(arrays, reference_path):
    """Largest difference between method A on raw activity and the stored reference analysis (same trials)."""

    if not Path(reference_path).is_file():
        return None
    with np.load(reference_path) as handle:
        if "step_lag_weights" not in handle.files:
            return None
        reference = handle["step_lag_weights"]
    own = arrays.get("step_lag__raw__joint__weights")
    if own is None or own.shape != reference.shape:
        return {"comparable": False}
    return {"comparable": True, "max_abs_difference_in_unit_mass": float(np.abs(own - reference).max()),
            "correlation": float(np.corrcoef(own.ravel(), reference.ravel())[0, 1])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=maze_reference.DEFAULT_MODEL)
    parser.add_argument("--control-seeds", type=int, nargs="*", default=[0])
    parser.add_argument("--policy", choices=core.POLICIES, default="teacher_forced",
                        help="teacher_forced (matched untrained controls) or autonomous (trained model only, the regime of the maze assay)")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "data" / "comparisons" / "subspace_methods_maze_reference"))
    parser.add_argument("--reference-dir", default=str(REPO_ROOT / "data" / "comparisons" / "decoder_gradient_maze_reference"),
                        help="outputs of maze_decoder_gradient_reference.py, to confirm that method A reproduces them")
    parser.add_argument("--full-controls", type=int, default=1,
                        help="number of control seeds that also get the split-half fits (the others only the full-data fits)")
    parser.add_argument("--force", action="store_true", help="recompute networks whose results are already stored")
    parser.add_argument("--threads", type=int, default=2)
    core.add_settings_arguments(parser)
    add_method_arguments(parser)
    parser.set_defaults(**MAZE_DEFAULTS)
    args = parser.parse_args(argv)
    torch.set_num_threads(int(args.threads))
    settings = {**methods.DEFAULT_SETTINGS, **method_settings_from_arguments(args)}
    settings["forced_choice"] = "policy"          # the maze collection reproduces the maze assay; optimal moves are unique
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    with open(REPO_ROOT / "models" / f"{args.model}.p", "rb") as handle:
        saved = pickle.load(handle)
    trained, kwargs = saved["rnn"], saved["kwargs"]
    axes = core.unit_axes(trained)
    band = trained.same_end_unit_mask.detach().cpu().numpy() > 0.5
    geometry = methods.load_sheet_geometry(trained)

    def run(model, label, note, network_settings):
        signature = core.settings_signature({**network_settings, "model": args.model, "label": label, "methods": args.methods,
                                             "policy": args.policy})
        stored = output / f"{label}.json"
        if stored.is_file() and (output / f"{label}.npz").is_file() and not args.force:
            previous = json.loads(stored.read_text(encoding="utf8"))
            if previous.get("run_signature") == signature:
                print(f"[{label}] using stored result", flush=True)
                return previous, load_arrays(output / f"{label}.npz")
        started = time.time()
        data = maze_reference.collect_maze_rows(model, n_batches=network_settings["n_batches"], seed=network_settings["seed"],
                                                max_step_lag=network_settings["max_step_lag"], label=label, policy=args.policy)
        print(f"[{label}] collected {data['collection']['n_blocks']} trials in {time.time() - started:.0f} s", flush=True)
        result, arrays = methods.analyse_methods(data, axes, band, network_settings, methods=tuple(args.methods),
                                                 progress=lambda message: print(f"[{label}] {message}", flush=True))
        result.update({"run": "maze reference", "checkpoint": label, "checkpoint_name": label, "update": note, "run_signature": signature})
        result = core.json_ready(result)
        stored.write_text(json.dumps(result, indent=2), encoding="utf8")
        np.savez_compressed(output / f"{label}.npz", **arrays)
        return result, arrays

    autonomous = args.policy == "autonomous"
    suffix = "_autonomous" if autonomous else ""
    trained_result, trained_arrays = run(trained, f"trained{suffix}", "trained (200000 updates)", settings)
    report = {"model": args.model, "settings": settings, "policy": args.policy, "controls": {}}
    if not autonomous:
        report["method_A_reproduces_reference"] = reproduces_reference(trained_arrays, Path(args.reference_dir) / "trained.npz")
        print("method A against the stored reference analysis:", report["method_A_reproduces_reference"], flush=True)
    elif args.control_seeds:
        print("autonomous trials: untrained networks have no matched trials, so no control is analysed", flush=True)

    controls, comparisons, labels = [], [], []
    for number, control_seed in enumerate([] if autonomous else args.control_seeds):
        label = f"untrained_seed{control_seed}"
        control_settings = dict(settings)
        if number >= int(args.full_controls):
            control_settings["angle_split_halves"] = False
        control = maze_reference.untrained_control(trained, kwargs, control_seed)
        control_result, control_arrays = run(control, label, "untrained", control_settings)
        comparison = core.json_ready(methods.compare_methods_with_control(trained_result, trained_arrays, control_result, control_arrays))
        report["controls"][label] = comparison
        controls.append((label, control_result, control_arrays))
        comparisons.append(comparison)
        labels.append(label)
        print(f"matched sampling vs {label}: {comparison['matched_sampling']}", flush=True)

    rows = methods.summary_rows(trained_result, comparisons, labels)
    for label, control_result, _ in controls:
        for row in methods.summary_rows(control_result):
            rows.append({"network": label, **row})
    rows = [{"network": row.get("network", "trained"), **row} for row in rows]
    methods.write_csv(output / f"summary{suffix}.csv", rows)
    (output / f"comparison{suffix}.json").write_text(json.dumps(core.json_ready(report), indent=2), encoding="utf8")
    for estimate, name in FIGURE_NAMES.items():
        name = name.replace("maze_subspace_methods", f"maze_subspace_methods{suffix}")
        made = methods.plot_method_comparison(
            output / name, trained_result, trained_arrays, "step_lag", estimate, geometry, controls=controls, comparisons=comparisons,
            methods=tuple(args.methods),
            title="Maze N480: lag subspaces identified three ways" + (" (autonomous greedy trials)." if autonomous else " (teacher-forced trials)."))
        if made:
            print(f"figure: {output / name}", flush=True)
    methods.print_summary(trained_result, comparisons, labels)
    for label, control_result, _ in controls:
        print(f"--- {label}")
        methods.print_summary(control_result)
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
