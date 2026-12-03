#!/usr/bin/env python3
"""Linear ABCD: lag subspaces identified three ways, with anatomy, gradient and mutual angles.

Extends the decoder-gradient analysis (``abcd_decoder_gradient.py``) for the
single-pass task ``abcd_linear`` only.  For both families of slots (step lag:
the location d moves ahead; goal lag: the goal h goals ahead) and both
estimates (raw activity; recent observations removed) one subspace per slot is
identified with (``subspace_methods.py``)

A. jointly fitted decoders with the overlap penalty (the existing method);
B. independently fitted decoders without any overlap penalty;
C. lag-specific PCA of activity: (i) class means of each slot's label,
   (ii) activity uniquely explained by each slot once the other slots of the
   family are partialled out.

Every method gets unit contribution maps on the cortical surface, the centre
of mass against lag with the slope tests of the existing analysis, and the
principal angles between slot subspaces with a same-slot floor (split halves)
and dimension-matched chance levels.  With ``--control`` (the run's
``update_0000000.pt``) the existing three criteria are evaluated per method
under matched sampling.

Checkpoints are only read.  Nothing is written inside the run directory, so
the script can be used on the snapshots of a run that is still training.

Usage (from the repository root)::

    RUN=models/experiments/abcd_linear/<run>
    python scripts/ABCD_task/abcd_linear_subspace_methods.py \\
        $RUN/checkpoints/snapshots/update_0010000.pt \\
        --control $RUN/checkpoints/snapshots/update_0000000.pt

Outputs: ``<base>/data/abcd_task_analyses/<run>/subspace_methods/<policy>/<checkpoint>/``
with ``subspace_methods.{json,npz}``, ``summary.csv``, ``control_comparison.json``
and one figure per family and estimate (``step_lag_raw.png``,
``step_lag_recent_observations_removed.png``, ``goal_lag_raw.png``,
``goal_lag_recent_observations_removed.png``).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ABCD_task import abcd_decoder_gradient as core  # noqa: E402
from scripts.ABCD_task import maze_subspace_methods as shared_cli  # noqa: E402
from scripts.ABCD_task import subspace_methods as methods  # noqa: E402

TASK = "abcd_linear"
ESTIMATE_FILE = {"raw": "raw", "residualised": "recent_observations_removed"}
# sizes of the across-checkpoint driver of the existing analysis, so results are comparable with it
LINEAR_DEFAULTS = {"n_batches": 10, "n_label_permutations": 200, "n_axis_permutations": 2000, "max_rows_per_slot": 8000}


def output_directory(checkpoint: Path, policy: str) -> Path:
    base, run_name, _ = core.run_base_and_name(checkpoint)
    return base / "data" / "abcd_task_analyses" / run_name / "subspace_methods" / policy / checkpoint.stem


def load_saved(directory: Path):
    result = json.loads((directory / "subspace_methods.json").read_text(encoding="utf8"))
    return result, shared_cli.load_arrays(directory / "subspace_methods.npz")


def analyse_checkpoint(checkpoint, *, policy, settings, method_names=methods.METHODS, output_dir=None, force=False,
                       min_completion=None, progress=print):
    """All methods on one linear-ABCD checkpoint under one policy (cached by settings)."""

    from scripts.ABCD_task.abcd_analysis_common import infer_portable_files, reconstruct_trained_model

    checkpoint = Path(checkpoint).expanduser().resolve()
    directory = Path(output_dir) if output_dir else output_directory(checkpoint, policy)
    settings = {**methods.DEFAULT_SETTINGS, **settings}
    signature = core.settings_signature({**settings, "policy": policy, "min_completion": min_completion, "methods": list(method_names)})
    saved = directory / "subspace_methods.json"
    if saved.is_file() and not force:
        previous = json.loads(saved.read_text(encoding="utf8"))
        # best.pt and latest.pt are rewritten while a run trains: reuse a stored result
        # only if it describes the update the file holds now
        if previous.get("run_signature") == signature and previous.get("update") == core.checkpoint_update(checkpoint):
            arrays = shared_cli.load_arrays(directory / "subspace_methods.npz") if (directory / "subspace_methods.npz").is_file() else {}
            return previous, arrays, directory

    state_path, config_path = infer_portable_files(checkpoint)
    with contextlib.redirect_stdout(io.StringIO()):
        model, kwargs = reconstruct_trained_model(state_path, config_path)
    if kwargs.get("task") != TASK:
        raise SystemExit(f"this analysis is defined for task {TASK!r} only; {checkpoint} was trained on {kwargs.get('task')!r}")
    started = time.time()
    data = core.collect_abcd_rows(
        model, kwargs, policy=policy, n_batches=settings["n_batches"], batch_size=settings["batch_size"],
        seed=settings["seed"], max_step_lag=settings["max_step_lag"], forced_choice=settings["forced_choice"])
    collection = data["collection"]
    progress(f"[{checkpoint.stem} {policy}] collected {collection['n_blocks']} blocks "
             f"(completed {collection['completion_rate']:.3f}, greedy optimal {collection['greedy_action_optimal_fraction']:.3f}) "
             f"in {time.time() - started:.0f} s")
    header = {
        "run": Path(config_path).parent.name, "checkpoint": str(checkpoint), "checkpoint_name": checkpoint.stem,
        "update": core.checkpoint_update(checkpoint), "run_signature": signature, "task": kwargs.get("task"),
        "embedding_dir": str(model._embedding_dir()) if hasattr(model, "_embedding_dir") else None,
    }
    directory.mkdir(parents=True, exist_ok=True)
    too_few = min_completion is not None and collection["completion_rate"] < float(min_completion)
    if too_few or collection["n_completed_blocks"] == 0:
        reason = (f"completion rate {collection['completion_rate']:.3f} below the required {float(min_completion):.3f}"
                  if too_few else "no block was completed")
        result = {"schema": methods.SCHEMA, **header, "settings": settings, "collection": collection, "eligible": False,
                  "reason": reason, "families": {}}
        saved.write_text(json.dumps(core.json_ready(result), indent=2), encoding="utf8")
        return result, {}, directory
    band = model.same_end_unit_mask.detach().cpu().numpy() > 0.5
    result, arrays = methods.analyse_methods(
        data, core.unit_axes(model), band, settings, methods=tuple(method_names),
        progress=lambda message: progress(f"[{checkpoint.stem} {policy}] {message}"))
    result = core.json_ready({**header, **result, "eligible": True})
    saved.write_text(json.dumps(result, indent=2), encoding="utf8")
    np.savez_compressed(directory / "subspace_methods.npz", **arrays)
    return result, arrays, directory


def write_outputs(result, arrays, directory, *, control=None, control_arrays=None, method_names=methods.METHODS):
    """Comparison with the control (if given), table and figures for one analysed checkpoint."""

    comparisons, controls, labels = [], [], []
    if control is not None:
        comparison = core.json_ready(methods.compare_methods_with_control(result, arrays, control, control_arrays))
        (directory / "control_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf8")
        comparisons, labels = [comparison], [control.get("checkpoint_name", "control")]
        controls = [(labels[0], control, control_arrays)]
    methods.write_csv(directory / "summary.csv", methods.summary_rows(result, comparisons, labels))
    geometry = methods.sheet_geometry_from_directory(result.get("embedding_dir"))
    collection = result["collection"]
    title = (f"{result.get('run', '')}  {result.get('checkpoint_name', '')} (update {result.get('update')})  "
             f"policy={collection['policy']}  greedy optimal {collection['greedy_action_optimal_fraction']:.3f}.")
    figures = []
    for family in result["families"]:
        for estimate, suffix in ESTIMATE_FILE.items():
            path = directory / f"{family}_{suffix}.png"
            if methods.plot_method_comparison(path, result, arrays, family, estimate, geometry, controls=controls,
                                              comparisons=comparisons, methods=tuple(method_names), title=title):
                figures.append(path)
    return comparisons, labels, figures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", nargs="+", help="managed linear-ABCD checkpoint file(s): a snapshot or best.pt")
    parser.add_argument("--policy", choices=core.POLICIES, default="teacher_forced")
    parser.add_argument("--control", default=None, help="untrained checkpoint (snapshot at update 0) analysed under matched sampling")
    parser.add_argument("--min-completion", type=float, default=0.9, help="autonomous only: required fraction of completed blocks")
    parser.add_argument("--output-dir", default=None, help="only with a single checkpoint")
    parser.add_argument("--force", action="store_true", help="recompute even if a result with the same settings exists")
    parser.add_argument("--threads", type=int, default=2)
    core.add_settings_arguments(parser)
    shared_cli.add_method_arguments(parser)
    parser.set_defaults(**LINEAR_DEFAULTS)
    args = parser.parse_args(argv)
    torch.set_num_threads(int(args.threads))
    settings = shared_cli.method_settings_from_arguments(args)
    if args.control is not None and args.policy != "teacher_forced":
        raise SystemExit("an untrained control can only be compared under --policy teacher_forced")
    if args.output_dir is not None and len(args.checkpoint) > 1:
        raise SystemExit("--output-dir can only be used with a single checkpoint")
    control = control_arrays = None
    if args.control is not None:
        control, control_arrays, control_directory = analyse_checkpoint(
            args.control, policy=args.policy, settings=settings, method_names=args.methods, force=args.force)
        write_outputs(control, control_arrays, control_directory, method_names=args.methods)
    for checkpoint in args.checkpoint:
        result, arrays, directory = analyse_checkpoint(
            checkpoint, policy=args.policy, settings=settings, method_names=args.methods, output_dir=args.output_dir,
            force=args.force, min_completion=args.min_completion if args.policy == "autonomous" else None)
        if not result.get("eligible", True):
            print(f"{checkpoint}: not analysed: {result['reason']}")
            continue
        same_as_control = control is not None and result.get("checkpoint") == control.get("checkpoint")
        comparisons, labels, figures = write_outputs(
            result, arrays, directory, control=None if same_as_control else control,
            control_arrays=None if same_as_control else control_arrays, method_names=args.methods)
        print(f"=== {result.get('checkpoint_name')} (update {result.get('update')})")
        methods.print_summary(result, comparisons, labels)
        print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
