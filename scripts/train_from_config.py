"""Train (or inspect) one experiment described by a YAML configuration.

Examples
--------
Print the equivalent ``python -m pysta.train_rnn`` command without running::

    python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml --print-command

Switch the same hypothesis configuration to the maze task::

    python scripts/train_from_config.py configs/experiments/two_port_symmetric.yaml --task maze --print-command

Construct the environment and model, print the managed-run identity and the
effective routing/mechanisms, and exit without training::

    python scripts/train_from_config.py configs/experiments/maze_baseline.yaml --dry-run

List every registered hypothesis with its switches and task applicability::

    python scripts/train_from_config.py --inventory
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

import pysta  # noqa: E402
import pysta.tasks  # noqa: E402
import pysta.train_rnn  # noqa: E402
from pysta import run_manager  # noqa: E402
from pysta.experiment_config import (  # noqa: E402
    describe,
    experiment_command,
    resolve_experiment,
)
from pysta.hypotheses import inventory_markdown  # noqa: E402


def _dry_run(resolved) -> None:
    kwargs = resolved.kwargs
    env = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(env, kwargs)
    eval_env = (
        pysta.tasks.make_environment(kwargs, split="eval")
        if resolved.task in pysta.tasks.ABCD_TASKS
        else None
    )
    schedule = (
        pysta.tasks.make_fmri_evaluation_schedule(kwargs)
        if kwargs.get("run_final_fmri_evaluation")
        else None
    )
    training_config = run_manager.build_training_config(
        kwargs, env, model, repo_root=REPO_ROOT, eval_env=eval_env, fmri_factorial_schedule=schedule
    )
    full_hash = run_manager.experiment_config_hash(training_config)
    print(f"environment: {type(env).__name__}  obs_dim={env.obs_dim}  output_dim={env.output_dim}  batch={env.batch}")
    print(f"model: {type(model).__name__}  Nrec={model.Nrec}  name={model.name}")
    print(f"identity hash: {full_hash[:run_manager.SHORT_HASH_LENGTH]} ({full_hash})")
    # The identity contains the hash of the distance matrix, whose float32
    # normalisation rounds differently with <= 3 and with >= 4 torch threads.
    print(f"torch threads: {torch.get_num_threads()} (the identity differs between <= 3 and >= 4 threads; "
          "launch and resume with the same kind of setting)")
    if kwargs.get("run_name"):
        root = run_manager.managed_run_root(resolved.task, kwargs.get("run_root"))
        print(f"managed run directory: models/{root}/{kwargs['run_name']}_{full_hash[:run_manager.SHORT_HASH_LENGTH]}")
    routing = training_config["derived"].get("input_routing", {})
    for group, record in routing.items():
        print(f"routing {group}: {record['count']} recipient units")
    modes = getattr(model, "input_routing_modes", None)
    if modes:
        print("routing modes: " + ", ".join(f"{g}={m}" for g, m in modes.items()))
    print(f"readout units: {int(model.readout_unit_mask.sum())}")
    mechanisms = training_config["arguments"]
    summary = run_manager.build_model_summary(mechanisms, training_config["derived"])
    print("cortical_mechanism summary:")
    for key, value in summary["cortical_mechanism"].items():
        print(f"  {key}: {value}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", help="experiment YAML/JSON file")
    parser.add_argument("--task", choices=["maze", "abcd_fmri", "abcd_linear"], help="override the file's task")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a configuration entry, e.g. training.seed=2 or hypotheses.conduction_delay.velocity=0.03")
    parser.add_argument("--run-name", help="managed run name (overrides run.name; may use {task}, {seed}, {tag})")
    parser.add_argument("--print-command", action="store_true", help="print the equivalent CLI command and exit")
    parser.add_argument("--describe", action="store_true", help="print the resolved assignments and exit")
    parser.add_argument("--dry-run", action="store_true", help="build env + model, print identity, do not train")
    parser.add_argument("--inventory", action="store_true", help="print the hypothesis inventory (Markdown) and exit")
    parser.add_argument("--basedir", help="write models/ under this directory instead of the repository (smoke tests)")
    args = parser.parse_args(argv)
    if args.basedir:
        pysta.utils.basedir = os.path.abspath(args.basedir)

    if args.inventory:
        print(inventory_markdown())
        return 0
    if not args.config:
        parser.error("a configuration file is required unless --inventory is given")

    resolved = resolve_experiment(args.config, task=args.task, overrides=args.overrides, run_name=args.run_name)
    if args.print_command:
        print(shlex.join(experiment_command(resolved)))
        return 0
    if args.describe:
        print(describe(resolved))
        return 0
    if args.dry_run:
        print(describe(resolved))
        _dry_run(resolved)
        return 0
    print(describe(resolved))
    pysta.train_rnn.main_train(resolved.kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
