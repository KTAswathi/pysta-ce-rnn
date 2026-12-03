#!/usr/bin/env python3
"""Task performance, decodability and anatomical gradient across training checkpoints.

For one managed run with snapshots (``checkpoints/snapshots/update_*.pt``,
written by ``--checkpoint_every``; update 0 is the untrained network):

1. **Teacher-forced analysis of every selected snapshot, including update 0,
   with identical settings.**  Under teacher forcing the block conditions,
   phase timing and analysed rows are the same for every checkpoint, so the
   checkpoints differ only in the network.
2. **Paired comparison of every snapshot with update 0** (matched sampling is
   verified from recorded hashes before any statistic is computed).
3. **Autonomous analysis, separately**, only for snapshots whose validation
   accuracy and completed-block fraction are high enough.  Autonomous results
   are never mixed with or compared against teacher-forced results.
4. **Summary table and two figures** showing, against the update number: task
   performance, decoding accuracy per slot with its permutation null, and the
   anatomical gradient strength with the untrained control.  A vertical line
   marks the first update at which the logged validation accuracy reaches the
   performance threshold, and the summary states at which snapshot each
   gradient criterion is first met, so the order of the two events can be read
   off directly.

Results are cached per checkpoint, so the script can be re-run while training
is in progress and only new snapshots are analysed.

Usage (from the repository root)::

    python scripts/ABCD_task/abcd_decoder_gradient_trajectory.py \\
        models/experiments/abcd_linear/<run>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ABCD_task import abcd_decoder_gradient as core  # noqa: E402

TRAJECTORY_DEFAULTS = {"n_batches": 10, "n_label_permutations": 200, "n_axis_permutations": 2000, "max_rows_per_slot": 8000}


def list_snapshots(run_dir: Path) -> list[tuple[int, Path]]:
    folder = Path(run_dir) / "checkpoints" / "snapshots"
    found = []
    for path in sorted(folder.glob("update_*.pt")):
        try:
            found.append((int(path.stem.split("_")[1]), path))
        except (IndexError, ValueError):
            continue
    return sorted(found)


def select_snapshots(snapshots, every=1, updates=None):
    """Keep update 0, the last snapshot and every ``every``-th one in between (or an explicit list)."""

    if updates:
        wanted = set(int(u) for u in updates) | {0}
        return [item for item in snapshots if item[0] in wanted]
    keep = [item for index, item in enumerate(snapshots) if index % max(int(every), 1) == 0]
    for item in (snapshots[0], snapshots[-1]):
        if item not in keep:
            keep.append(item)
    return sorted(keep)


def read_validation_curve(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "validation_curve.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            try:
                rows.append({"update": int(float(row["update"])), "accuracy": float(row["accuracy"]), "loss": float(row["loss"])})
            except (KeyError, ValueError):
                continue
    return rows


def validation_accuracy_at(curve, update):
    """Validation accuracy of the network after ``update`` updates (None if not evaluated)."""

    for row in curve:
        if row["update"] == int(update):
            return row["accuracy"]
    return None


def summary_rows(update, policy, result, comparison, validation_accuracy):
    """One table row per family and axis for one analysed checkpoint."""

    rows = []
    collection = result["collection"]
    for family, entry in result.get("families", {}).items():
        tested = {e["slot"]: e for e in entry["decodability"] if "accuracy" in e}
        anatomy = entry.get("anatomy")
        if not anatomy:
            continue
        for name, summary in anatomy["axes"].items():
            row = {
                "update": int(update),
                "policy": policy,
                "family": family,
                "axis": name,
                "validation_accuracy": validation_accuracy,
                "completion_rate": collection["completion_rate"],
                "greedy_action_optimal_fraction": collection["greedy_action_optimal_fraction"],
                "policy_mass_on_optimal_actions": collection.get("policy_mass_on_optimal_actions"),
                "n_blocks_used": collection["n_completed_blocks"],
                "decodable_future_slots": " ".join(str(s) for s in entry["decodable_future_slots"]),
            }
            for slot in entry["slots"]:
                e = tested.get(slot, {})
                row[f"accuracy_slot{slot}"] = e.get("accuracy")
                row[f"null_q95_slot{slot}"] = e.get("accuracy_null_q95")
                row[f"p_slot{slot}"] = e.get("p_value")
                row[f"logistic_accuracy_slot{slot}"] = e.get("logistic_accuracy_maze_settings")
            for index, slot in enumerate(anatomy["slots"]):
                row[f"com_slot{slot}"] = summary["centre_of_mass"][index]
                row[f"band_mass_slot{slot}"] = anatomy["band_mass_fraction"][index]
            future, gated = summary["future_slots"], summary["decodable_future_slots"]
            row["slope_future"] = future["slope"] if future else None
            row["slope_future_p"] = future["p_two_sided"] if future else None
            row["slope_future_null_sd"] = future["null_sd"] if future else None
            row["slope_decodable"] = gated["slope"] if gated else None
            row["slope_decodable_p"] = gated["p_two_sided"] if gated else None
            outside = summary.get("outside_band", {}).get("future_slots")
            row["slope_future_outside_band"] = outside["slope"] if outside else None
            row["slope_future_outside_band_p"] = outside["p_two_sided"] if outside else None
            row["mass_overlap"] = anatomy["median_pairwise_mass_overlap"]
            residual_anatomy = entry.get("anatomy_residualised") or {}
            residual = residual_anatomy.get("axes", {}).get(name)
            if residual:
                for index, slot in enumerate(residual_anatomy["slots"]):
                    row[f"com_residualised_slot{slot}"] = residual["centre_of_mass"][index]
                    row[f"band_mass_residualised_slot{slot}"] = residual_anatomy["band_mass_fraction"][index]
                outside_residual = residual.get("outside_band", {}).get("future_slots")
                row["slope_future_residualised_outside_band"] = outside_residual["slope"] if outside_residual else None
                row["slope_future_residualised_outside_band_p"] = outside_residual["p_two_sided"] if outside_residual else None
                row["slope_future_residualised"] = residual["future_slots"]["slope"] if residual["future_slots"] else None
                row["slope_future_residualised_p"] = residual["future_slots"]["p_two_sided"] if residual["future_slots"] else None
                gated_residual = residual["decodable_future_slots"]
                row["slope_decodable_residualised"] = gated_residual["slope"] if gated_residual else None
                row["slope_decodable_residualised_p"] = gated_residual["p_two_sided"] if gated_residual else None
            paired = comparison["families"][family]["axes"][name] if comparison and family in comparison["families"] else None
            if paired:
                for key, label in (("future_slots", "future"), ("decodable_future_slots", "decodable")):
                    item = paired[key]
                    row[f"control_slope_{label}"] = item["control_slope"] if item else None
                    row[f"difference_{label}"] = item["difference"] if item else None
                    row[f"difference_{label}_p"] = item["p_one_sided_greater"] if item else None
                row["gradient_supported"] = paired["gradient_supported"]
                if "residualised" in paired:
                    item = paired["residualised"]["decodable_future_slots"]
                    row["control_slope_decodable_residualised"] = item["control_slope"] if item else None
                    row["difference_decodable_residualised"] = item["difference"] if item else None
                    row["difference_decodable_residualised_p"] = item["p_one_sided_greater"] if item else None
                    row["gradient_supported_beyond_recent_observations"] = paired["residualised"]["gradient_supported"]
                row["matched_sampling"] = comparison["matched_sampling"]["all_matched"]
            rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with Path(path).open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def emergence_summary(rows, learned_update):
    """When is each gradient criterion first met, relative to learning the task?

    One entry per family and axis, from the teacher-forced rows: the first
    analysed snapshot at which the gradient is supported (maze-matched
    estimate, and with the last two observations removed), how many of the
    analysed snapshots meet it, and whether the first one comes after the
    update at which the task counts as learned.
    """

    out = []
    forced = [row for row in rows if row["policy"] == "teacher_forced" and row["update"] != 0]
    for family in sorted({row["family"] for row in forced}, key=lambda name: (name != "step_lag", name)):
        for axis in sorted({row["axis"] for row in forced if row["family"] == family}):
            selected = sorted([row for row in forced if row["family"] == family and row["axis"] == axis], key=lambda r: r["update"])
            entry = {"family": family, "axis": axis, "task_learned_at_update": learned_update,
                     "snapshots_compared_with_update_0": len(selected)}
            for key, label in (("gradient_supported", "maze_matched"),
                               ("gradient_supported_beyond_recent_observations", "recent_observations_removed")):
                met = [row["update"] for row in selected if row.get(key)]
                entry[f"{label}_first_supported_at_update"] = met[0] if met else None
                entry[f"{label}_snapshots_supported"] = len(met)
                entry[f"{label}_first_supported_after_learning"] = (
                    None if not met or learned_update is None else bool(met[0] >= learned_update))
            decodable = [row["update"] for row in selected if len(str(row.get("decodable_future_slots", "")).split()) >= 2]
            entry["two_future_slots_first_decodable_at_update"] = decodable[0] if decodable else None
            out.append(entry)
    return out


def plot_trajectory(path, rows, curve, policy, alpha, title, behaviour_markers=None, learned_update=None, learned_label=""):
    """Performance, decoding accuracy and gradient strength against the update number."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [row for row in rows if row["policy"] == policy]
    if not rows:
        return False
    families = sorted({row["family"] for row in rows}, key=lambda name: (name != "step_lag", name))
    axes_names = sorted({row["axis"] for row in rows})
    figure = plt.figure(figsize=(6.2 * len(families), 13.5))
    grid = figure.add_gridspec(4, len(families), height_ratios=[0.8, 1.1, 1.0, 1.0])

    panel = figure.add_subplot(grid[0, :])
    if curve:
        panel.plot([r["update"] for r in curve], [r["accuracy"] for r in curve], "-", color="0.35", lw=1,
                   label="validation accuracy (greedy, autonomous; training log)")
    seen = {}
    for row in rows:
        seen[row["update"]] = row
    updates = sorted(seen)
    if policy == "teacher_forced":
        panel.plot(updates, [seen[u]["greedy_action_optimal_fraction"] for u in updates], "o", color="tab:blue", ms=5,
                   label="analysed blocks: greedy action optimal (teacher-forced states)")
    else:
        panel.plot(updates, [seen[u]["completion_rate"] for u in updates], "s", color="tab:red", ms=5,
                   label="analysed blocks: completed fraction (autonomous)")
        panel.plot(updates, [seen[u]["greedy_action_optimal_fraction"] for u in updates], "o", color="tab:blue", ms=5,
                   label="analysed blocks: greedy action optimal")
    if behaviour_markers:
        panel.plot([m[0] for m in behaviour_markers], [m[1] for m in behaviour_markers], "x", color="tab:red", ms=6,
                   label="autonomous completed fraction (checkpoints tried)")
    if learned_update is not None:
        panel.axvline(learned_update, color="tab:red", lw=0.9, ls=":", label=learned_label or "task learned")
    panel.set_ylim(-0.02, 1.02)
    panel.set_ylabel("task performance")
    panel.set_xlabel("training updates")
    panel.legend(frameon=False, fontsize=8, loc="lower right")
    panel.set_title(title, fontsize=10)
    lower_panels = []

    colours = plt.cm.viridis(np.linspace(0.0, 0.9, 6))
    for column, family in enumerate(families):
        family_rows = sorted([row for row in rows if row["family"] == family and row["axis"] == axes_names[0]], key=lambda r: r["update"])
        slots = sorted(int(key[len("accuracy_slot"):]) for key in family_rows[0] if key.startswith("accuracy_slot"))
        panel = figure.add_subplot(grid[1, column])
        for slot in slots:
            xs = [r["update"] for r in family_rows if r.get(f"accuracy_slot{slot}") is not None]
            ys = [r[f"accuracy_slot{slot}"] for r in family_rows if r.get(f"accuracy_slot{slot}") is not None]
            null = [r[f"null_q95_slot{slot}"] for r in family_rows if r.get(f"accuracy_slot{slot}") is not None]
            ps = [r[f"p_slot{slot}"] for r in family_rows if r.get(f"accuracy_slot{slot}") is not None]
            colour = colours[min(slot, len(colours) - 1)]
            panel.plot(xs, ys, "-", color=colour, lw=1.2, label=f"slot {slot}")
            panel.plot(xs, null, ":", color=colour, lw=1)
            for x, y, p in zip(xs, ys, ps):
                panel.plot(x, y, "o", color=colour, mfc=colour if (p is not None and p < alpha) else "w", ms=6)
        lower_panels.append(panel)
        panel.set_ylim(-0.02, 1.02)
        panel.set_xlabel("training updates")
        panel.set_ylabel("held-out decoding accuracy")
        panel.set_title(f"{family.replace('_', ' ')}: decodability per slot\n(filled = above permutation null, p < {alpha}; dotted = null 95th percentile)", fontsize=9)
        panel.legend(frameon=False, fontsize=7, ncol=3)

        panel = figure.add_subplot(grid[2, column])
        lower_panels.append(panel)
        styles = {0: ("tab:blue", "-"), 1: ("tab:purple", "-")}
        for index, name in enumerate(axes_names):
            axis_rows = sorted([row for row in rows if row["family"] == family and row["axis"] == name], key=lambda r: r["update"])
            colour, line = styles.get(index, ("k", "-"))
            xs = [r["update"] for r in axis_rows]
            panel.plot(xs, [r["slope_future"] for r in axis_rows], line, color=colour, lw=1.2, label=f"{name.replace('_', ' ')}: slope over future slots")
            for r in axis_rows:
                supported = bool(r.get("gradient_supported")) if policy == "teacher_forced" else (
                    r.get("slope_decodable_p") is not None and r["slope_decodable_p"] < alpha and (r.get("slope_decodable") or 0) > 0)
                panel.plot(r["update"], r["slope_future"], "o", color=colour, mfc=colour if supported else "w", ms=6)
            residual = [r.get("slope_future_residualised") for r in axis_rows]
            if any(v is not None for v in residual):
                panel.plot(xs, residual, "--", color=colour, lw=1.2, label=f"{name.replace('_', ' ')}: recent observations removed")
                for r in axis_rows:
                    if r.get("slope_future_residualised") is None:
                        continue
                    strict = bool(r.get("gradient_supported_beyond_recent_observations")) if policy == "teacher_forced" else (
                        r.get("slope_decodable_residualised_p") is not None and r["slope_decodable_residualised_p"] < alpha
                        and (r.get("slope_decodable_residualised") or 0) > 0)
                    panel.plot(r["update"], r["slope_future_residualised"], "D", color=colour, mfc=colour if strict else "w", ms=5)
            if index == 0:
                sd = np.array([r.get("slope_future_null_sd") or np.nan for r in axis_rows], dtype=float)
                panel.fill_between(xs, -1.96 * sd, 1.96 * sd, color="0.9", label="coordinate-permutation null, 95%")
            control = [r for r in axis_rows if r["update"] == 0]
            if control and policy == "teacher_forced":
                panel.axhline(control[0]["slope_future"], color=colour, lw=0.8, ls=":")
        panel.axhline(0.0, color="0.5", lw=0.6)
        panel.set_xlabel("training updates")
        panel.set_ylabel("COM slope over future slots (per slot)")
        panel.set_title(f"{family.replace('_', ' ')}: anatomical gradient strength", fontsize=9)
        panel.legend(frameon=False, fontsize=7)

        panel = figure.add_subplot(grid[3, column])
        lower_panels.append(panel)
        if policy == "teacher_forced":
            for index, name in enumerate(axes_names):
                axis_rows = sorted([row for row in rows if row["family"] == family and row["axis"] == name and row["update"] != 0], key=lambda r: r["update"])
                colour, line = styles.get(index, ("k", "-"))
                xs = [r["update"] for r in axis_rows if r.get("difference_decodable") is not None]
                ys = [r["difference_decodable"] for r in axis_rows if r.get("difference_decodable") is not None]
                ps = [r["difference_decodable_p"] for r in axis_rows if r.get("difference_decodable") is not None]
                panel.plot(xs, ys, line, color=colour, lw=1.2, label=f"{name.replace('_', ' ')}")
                for x, y, p in zip(xs, ys, ps):
                    panel.plot(x, y, "o", color=colour, mfc=colour if (p is not None and p < alpha) else "w", ms=6)
                strict_rows = [r for r in axis_rows if r.get("difference_decodable_residualised") is not None]
                if strict_rows:
                    panel.plot([r["update"] for r in strict_rows], [r["difference_decodable_residualised"] for r in strict_rows],
                               "--", color=colour, lw=1.2, label=f"{name.replace('_', ' ')}: recent observations removed")
                    for r in strict_rows:
                        p = r.get("difference_decodable_residualised_p")
                        panel.plot(r["update"], r["difference_decodable_residualised"], "D", color=colour,
                                   mfc=colour if (p is not None and p < alpha) else "w", ms=5)
            panel.axhline(0.0, color="0.5", lw=0.6)
            panel.set_ylabel("slope minus update-0 slope\n(decodable future slots)")
            panel.set_title(f"{family.replace('_', ' ')}: excess over the untrained network (update 0)", fontsize=9)
            if not any(row.get("difference_decodable") is not None for row in rows if row["family"] == family):
                panel.text(0.5, 0.5, "no snapshot with two decodable future slots", transform=panel.transAxes,
                           ha="center", va="center", fontsize=8, color="0.4")
        else:
            for slot in slots:
                key = f"band_mass_slot{slot}"
                xs = [r["update"] for r in family_rows if r.get(key) is not None]
                panel.plot(xs, [r[key] for r in family_rows if r.get(key) is not None], "o-", color=colours[min(slot, len(colours) - 1)], ms=4, label=f"slot {slot}")
            panel.set_ylabel("decoder mass inside the location-input band")
            panel.set_title("band mass fraction per slot", fontsize=8)
        panel.set_xlabel("training updates")
        panel.legend(frameon=False, fontsize=7, ncol=3)
    if learned_update is not None:
        for panel in lower_panels:
            panel.axvline(learned_update, color="tab:red", lw=0.9, ls=":")
    # one common update axis, also for panels in which nothing could be drawn
    span = [min(updates), max(updates)] + ([row["update"] for row in curve] if curve else [])
    margin = 0.03 * max(max(span) - min(span), 1)
    for panel in figure.axes:
        panel.set_xlim(min(span) - margin, max(span) + margin)
    if policy == "teacher_forced":
        note = ("Gradient strength: circles = maze-matched estimate, diamonds = recent observations removed, thin dotted lines = update-0 values "
                "of the maze-matched estimate, grey band = coordinate-permutation null.\nFilled markers: the verdict is met (two decodable future slots, positive significant slope, "
                f"exceeds update 0).  Excess panels: filled = paired p < {alpha:g}.")
    else:
        note = ("Autonomous behaviour, completed blocks only.  Filled markers: positive slope over decodable slots with coordinate-permutation "
                f"p < {alpha:g}.\nNo untrained control exists for autonomous behaviour; these results are not compared with the teacher-forced ones.")
    figure.text(0.01, 0.004, note, fontsize=7.5, va="bottom")
    figure.tight_layout(rect=(0, 0.035, 1, 1))
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="managed run directory containing checkpoints/snapshots/")
    parser.add_argument("--every", type=int, default=1, help="analyse every k-th snapshot (update 0 and the last one are always kept)")
    parser.add_argument("--updates", type=int, nargs="*", default=None, help="explicit list of snapshot updates (update 0 is always added)")
    parser.add_argument("--skip-autonomous", action="store_true")
    parser.add_argument("--autonomous-min-validation-accuracy", type=float, default=0.9,
                        help="autonomous analysis is attempted only for snapshots whose logged validation accuracy reaches this")
    parser.add_argument("--autonomous-min-completion", type=float, default=0.9,
                        help="and is carried out only if this fraction of the collected blocks was completed")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    core.add_settings_arguments(parser)
    parser.set_defaults(**TRAJECTORY_DEFAULTS)
    args = parser.parse_args(argv)
    torch.set_num_threads(int(args.threads))
    settings = core.settings_from_arguments(args)

    run_dir = Path(args.run_dir).expanduser().resolve()
    snapshots = list_snapshots(run_dir)
    if not snapshots or snapshots[0][0] != 0:
        raise SystemExit(f"{run_dir} has no update-0 snapshot; train with --checkpoint_every so the untrained control is saved")
    selected = select_snapshots(snapshots, every=args.every, updates=args.updates)
    curve = read_validation_curve(run_dir)
    base, run_name, _ = core.run_base_and_name(snapshots[0][1])
    output = base / "data" / "abcd_task_analyses" / run_name / "decoder_gradient"
    output.mkdir(parents=True, exist_ok=True)
    print(f"run {run_name}: {len(snapshots)} snapshots, analysing updates {[u for u, _ in selected]}", flush=True)

    rows, comparisons, autonomous_attempts = [], {}, []
    # 1 + 2: teacher-forced for every selected snapshot, compared with update 0
    control_result, control_arrays, control_directory = core.analyse_checkpoint(
        selected[0][1], policy="teacher_forced", settings=settings, force=args.force)
    for update, path in selected:
        if update == 0:                                    # already analysed as the control
            result, arrays, directory = control_result, control_arrays, control_directory
        else:
            result, arrays, directory = core.analyse_checkpoint(path, policy="teacher_forced", settings=settings, force=args.force)
        comparison = None
        if update != 0:
            comparison = core.compare_with_control(result, arrays, control_result, control_arrays)
            comparisons[update] = comparison
            result["control_comparison"] = comparison
            (directory / "decoder_gradient.json").write_text(json.dumps(core.json_ready(result), indent=2), encoding="utf8")
        core.plot_checkpoint(result, arrays, directory / "decoder_gradient.png",
                             control_result if update != 0 else None, control_arrays if update != 0 else None, comparison)
        rows.extend(summary_rows(update, "teacher_forced", result, comparison, validation_accuracy_at(curve, update)))
        print(f"update {update}: teacher-forced done", flush=True)

    # 3: autonomous, separately, where performance is sufficient
    if not args.skip_autonomous:
        for update, path in selected:
            if update == 0:
                continue
            # The logged validation accuracy only saves the cost of collecting
            # blocks from checkpoints that clearly cannot perform the task; the
            # decision itself is the completed fraction of the collected blocks.
            # A snapshot without a validation row (the final update) is tried.
            logged = validation_accuracy_at(curve, update)
            if logged is not None and logged < args.autonomous_min_validation_accuracy:
                autonomous_attempts.append({"update": update, "analysed": False, "logged_validation_accuracy": logged,
                                            "reason": f"logged validation accuracy {logged:.3f} below {args.autonomous_min_validation_accuracy}"})
                continue
            result, arrays, directory = core.analyse_checkpoint(
                path, policy="autonomous", settings=settings, force=args.force, min_completion=args.autonomous_min_completion)
            attempt = {"update": update, "completion_rate": result["collection"]["completion_rate"], "analysed": bool(result.get("eligible", True))}
            if not attempt["analysed"]:
                attempt["reason"] = result.get("reason")
            else:
                core.plot_checkpoint(result, arrays, directory / "decoder_gradient.png")
                rows.extend(summary_rows(update, "autonomous", result, None, logged))
            autonomous_attempts.append(attempt)
            print(f"update {update}: autonomous {attempt}", flush=True)

    write_csv(output / "trajectory_summary.csv", rows)
    threshold = args.autonomous_min_validation_accuracy
    learned_update = next((row["update"] for row in curve if row["accuracy"] >= threshold), None)
    learned_label = f"first logged validation accuracy >= {threshold:g}"
    emergence = emergence_summary(rows, learned_update)
    summary = {
        "run": run_name,
        "settings": {**core.DEFAULT_SETTINGS, **settings},
        "updates": [u for u, _ in selected],
        "control_update": 0,
        "task_learned": {"definition": learned_label, "update": learned_update},
        "emergence": emergence,
        "matched_sampling_all": all(c["matched_sampling"]["all_matched"] for c in comparisons.values()) if comparisons else None,
        "autonomous": {"min_validation_accuracy": args.autonomous_min_validation_accuracy,
                       "min_completion": args.autonomous_min_completion, "attempts": autonomous_attempts},
        "rows": rows,
    }
    (output / "trajectory_summary.json").write_text(json.dumps(core.json_ready(summary), indent=2), encoding="utf8")
    alpha = float(settings["alpha"])
    plot_trajectory(output / "trajectory_teacher_forced.png", rows, curve, "teacher_forced", alpha,
                    f"{run_name}: teacher-forced analysis of every snapshot (matched sampling, control = update 0)",
                    learned_update=learned_update, learned_label=learned_label)
    made = plot_trajectory(output / "trajectory_autonomous.png", rows, curve, "autonomous", alpha,
                           f"{run_name}: autonomous analysis (snapshots that perform well enough; completed blocks only)",
                           behaviour_markers=[(a["update"], a["completion_rate"]) for a in autonomous_attempts if "completion_rate" in a],
                           learned_update=learned_update, learned_label=learned_label)
    print(f"teacher-forced: {sum(1 for r in rows if r['policy'] == 'teacher_forced')} table rows; "
          f"autonomous analysed at updates {[a['update'] for a in autonomous_attempts if a['analysed']]}"
          + ("" if made else " (no autonomous figure: no snapshot was eligible)"))
    for row in rows:
        if row["policy"] == "teacher_forced" and row["axis"] == sorted({r['axis'] for r in rows})[0]:
            residual = row.get("slope_future_residualised")
            print(f"  update {row['update']:>7} {row['family']:9s} decodable future slots [{row['decodable_future_slots']}] "
                  f"slope {row['slope_future']:+.3f} (p {row['slope_future_p']:.4f}) supported {row.get('gradient_supported')}"
                  + (f" | recent observations removed: slope {residual:+.3f}, supported {row.get('gradient_supported_beyond_recent_observations')}"
                     if residual is not None else ""))
    print(f"task learned ({learned_label}): " + ("not reached" if learned_update is None else f"update {learned_update}"))
    for entry in emergence:
        print(f"  {entry['family']:9s} [{entry['axis']}]: two future slots decodable from update {entry['two_future_slots_first_decodable_at_update']}; "
              f"gradient first supported at update {entry['maze_matched_first_supported_at_update']} "
              f"({entry['maze_matched_snapshots_supported']}/{entry['snapshots_compared_with_update_0']} snapshots); "
              f"beyond recent observations at update {entry['recent_observations_removed_first_supported_at_update']} "
              f"({entry['recent_observations_removed_snapshots_supported']}/{entry['snapshots_compared_with_update_0']})")
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
