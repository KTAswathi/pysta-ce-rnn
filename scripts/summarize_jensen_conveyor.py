#!/usr/bin/env python3
"""Cross-model summaries of the Jensen conveyor assay.

Maze (Jensen reward-landscape) models are positive-control / comparison diagnostics; their summary stays with the
Jensen-model analyses:
    data/rnn_analyses/MazeEnv_L4_max6/.../jensen_conveyor_summary/{maze_models.csv, maze_summary.png}
ABCD runs are summarised by scripts/ABCD_task/diagnose_abcd_models.py (diagnostics_summary/).  This script only adds a
cross-task comparison table/figure, kept outside both trees:
    data/comparisons/jensen_conveyor/{abcd_models.csv, cross_task_summary.png}
Reads saved results only; nothing is recomputed except cheap centre-of-mass slope permutation tests.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAZE_ROOT = REPO_ROOT / "data/rnn_analyses/MazeEnv_L4_max6/landscape_changing-rew_dynamic-rew_constant-maze/allo_planrew_plan5-6-7"
ABCD_ROOT = REPO_ROOT / "data/abcd_task_analyses"
OUT_MAZE = MAZE_ROOT / "jensen_conveyor_summary"
OUT_COMPARE = REPO_ROOT / "data/comparisons/jensen_conveyor"


def com_slope_test(mass, axis, deltas, rng, n_perm=5000):
    """Slope of contribution-weighted COM along `axis` versus subspace index, with a unit-position permutation null."""
    weights = mass / mass.sum(1, keepdims=True)
    x = np.asarray(deltas, float)
    x = x - x.mean()

    def slope(a):
        return float((x * (weights @ a)).sum() / (x * x).sum())

    observed = slope(axis)
    null = np.array([slope(axis[rng.permutation(len(axis))]) for _ in range(n_perm)])
    p = float((1 + np.sum(np.abs(null) >= abs(observed))) / (1 + n_perm))
    z = float((observed - null.mean()) / max(null.std(), 1e-12))
    return observed, p, z


def maze_slope(path: Path, axis_name: str):
    npz = path.parent / "subspace_geometry.npz"
    if not npz.is_file():
        return None
    with np.load(npz) as f:
        if f"axis_{axis_name}" not in f.files:
            return None
        Csubs, axis = np.asarray(f["Csubs"]), np.asarray(f[f"axis_{axis_name}"], float)
    mass = np.linalg.norm(Csubs, axis=1)
    future = np.arange(1, len(Csubs))
    return com_slope_test(mass[future], axis, future, np.random.default_rng(0))


def short_maze_label(path: Path) -> str:
    rel = path.relative_to(MAZE_ROOT).parts
    family = rel[0].replace("(baseline)", "")
    if family == "LineEmbeddedRNN":
        return f"LE {rel[1]}"
    if family == "CorticallyEmbeddedRNN":
        name = rel[2].split("_linout_cortical_")[0] + " " + rel[2].split("_linout_cortical_mpfc_")[1].split("_eseed")[0]
        return f"CE {name}"
    return "Vanilla"


def maze_rows():
    rows = []
    for path in sorted(MAZE_ROOT.glob("*/**/jensen_conveyor/*/jensen_conveyor_results.json")):
        r = json.loads(path.read_text())
        ms, f4 = r["model_support"], r["fig4e"]
        an = r.get("anatomy", {})
        axis = "surface_z_mm" if "surface_z_mm" in an else ("line_position" if "line_position" in an else None)
        a = an.get(axis) if axis else None
        row = {
            "model": short_maze_label(path.parent.parent.parent), "class": r["model_class"], "Nrec": r["Nrec"],
            "frac_optimal_actions": round(r["behaviour"]["fraction_optimal_actions_execution"], 3),
            "future_decodable_planning_mean_acc": round(r["future_decodability_end_of_planning"]["mean_tL1-5"]["mean"], 3),
            "future_decodable_sd_folds": round(r["future_decodability_end_of_planning"]["mean_tL1-5"]["sd"], 3),
            "fig4e_relative_hits": f"{f4['relative_hits']}/{f4['n_test_times']}", "fig4e_slope": round(f4["predicted_time_slope"], 2),
            "support_relative": round(ms["relative"]["mean"], 3), "support_relative_sd": round(ms["relative"]["sd"], 3),
            "support_absolute": round(ms["absolute"]["mean"], 3), "paired_p_rel_vs_abs": f"{ms['paired_p']:.1e}",
            "n_folds_used": ms.get("n_folds_used", ms["relative"]["n_folds"]),
            "allpair_relative_frac": round(r["all_pair_prediction"]["relative_consistent_fraction"], 2),
            "delta_profile_monotonic": r["delta_transfer_profile"]["monotonic_decrease"],
            "copy_identity_sim_later_to_earlier": round(r["feedforward_copy"]["d1"]["later_to_earlier_similarity_to_A0_A1_A2"][0], 2) if "feedforward_copy" in r else None,
            "copy_identity_sim_earlier_to_later": round(r["feedforward_copy"]["d1"]["earlier_to_later_similarity_to_A0_A1_A2"][0], 2) if "feedforward_copy" in r else None,
            "subspace_overlap_offdiag": round(r["subspace_overlap"]["offdiagonal_mean"], 3) if "subspace_overlap" in r else None,
            "anatomy_axis": axis, "anatomy_com_by_delta": [round(v, 2) for v in a["centre_of_mass"]] if a else None,
            "anatomy_axis_range": a["axis_range"] if a else None,
            "anatomy_rho_future": round(a["spearman_delta_vs_com_future_only"], 2) if a else None,
            "anatomy_perm_p": round(a["permutation_p_two_sided_future"], 3) if a else None,
            "anatomy_median_mass_overlap": round(a["median_pairwise_unit_mass_overlap"], 2) if a else None,
            "anatomy_slope_per_delta": None, "anatomy_slope_perm_p": None, "anatomy_slope_z": None,
            "anchor_slope_per_delta": None, "anchor_slope_perm_p": None,
            "conveyor_present": r["conveyor_present_jensen_criteria"], "subspace_source": r.get("subspace_source", ""),
            "legacy_shims": "; ".join(r.get("legacy_shims", [])),
            "existing_pipeline_nongen_corr": round(r["existing_jensen_pipeline_output"]["nongen_correlation_with_this_run"], 3) if "existing_jensen_pipeline_output" in r else None,
            "path": str(path.relative_to(REPO_ROOT)),
        }
        if axis:
            res = maze_slope(path, axis)
            if res:
                row["anatomy_slope_per_delta"], row["anatomy_slope_perm_p"], row["anatomy_slope_z"] = round(res[0], 3), round(res[1], 4), round(res[2], 2)
            if "anchor_distance_mm" in an:
                res = maze_slope(path, "anchor_distance_mm")
                if res:
                    row["anchor_slope_per_delta"], row["anchor_slope_perm_p"] = round(res[0], 3), round(res[1], 4)
        rows.append(row)
    return rows


def abcd_rows():
    """Read the standard diagnostics (diagnostics/jensen_conveyor_analogue.json + recurrent_module_roles.json)."""
    rows = []
    for path in sorted(ABCD_ROOT.glob("*/diagnostics/jensen_conveyor_analogue.json"), key=lambda p: int(p.parts[-3].split("_")[0]) if p.parts[-3].split("_")[0].isdigit() else 10**9):
        r = json.loads(path.read_text())
        if r.get("status") != "complete":
            continue
        v = r["verdict"]
        row = {"run": path.parts[-3], "relative_coding": v["relative_coding"], "geometry": v["geometry"], "strength": v["strength"],
               "relative_acc": round(v["relative_accuracy"], 3), "absolute_acc": round(v["absolute_accuracy"], 3),
               "rel_minus_abs": round(v["relative_minus_absolute"], 3), "rel_minus_curloc_baseline": round(v["relative_minus_current_location_baseline"], 3),
               "paired_p": f"{v['paired_p']:.1e}", "fig4e_relative_frac": round(v["fig4e_relative_consistent_fraction"], 2),
               "fig4e_absolute_frac": round(v["fig4e_absolute_consistent_fraction"], 2),
               "rho_linear": round(v["rho_linear"], 2), "rho_circular": round(v["rho_circular"], 2),
               "z_com_slope_mm_per_h": round(r["anatomy"]["surface_z_mm"]["com_slope_per_horizon"], 3),
               "z_com_slope_p": round(r["anatomy"]["surface_z_mm"]["com_slope_permutation_p"], 4),
               "z_quarter_com": [round(x, 1) for x in r["anatomy"]["surface_z_mm"]["quarter_centre_of_mass"]],
               "unit_mass_overlap": round(r["anatomy"]["surface_z_mm"]["median_pairwise_unit_mass_overlap"], 2),
               "frozen_csubs_future_mean_bal_acc": round(r["frozen_csubs"]["future_horizon_mean_accuracy"], 3) if r.get("frozen_csubs") else None}
        roles_path = path.parent / "recurrent_module_roles.json"
        if roles_path.is_file():
            m = json.loads(roles_path.read_text())
            pat = m.get("pattern", {})
            row.update({"module_pattern": pat.get("pattern"), "module_pattern_label": pat.get("label"),
                        "weight_modularity_beyond_distance": pat.get("weight_modularity_beyond_distance"),
                        "n_inactive_units": m["n_units"] - m["n_active_units"]})
            for name in ("conventional_module", "distance_excess_active_module"):
                e = m.get("modules", {}).get(name, {})
                hp, sp, an = e.get("horizon_preference_jensen_scores", {}), e.get("specialisation", {}), e.get("anatomy", {})
                ip = e.get("information_profiles", {}).get("unrestricted", {})
                row.update({f"{name}_sizes": e.get("module_sizes_active"),
                            f"{name}_horizon_peak_centred_log2": round(hp["peak_abs_centred_log2_enrichment_future"], 2) if hp else None,
                            f"{name}_horizon_p": hp.get("p_unrestricted_future"),
                            f"{name}_horizon_anatomy_norm_peak": round(hp["peak_abs_log2_enrichment_future_anatomy_normalized"], 2) if hp else None,
                            f"{name}_horizon_anatomy_norm_p": hp.get("p_anatomy_normalized_future"),
                            f"{name}_info_future_goal_p": ip.get("interaction_future_goal_p"),
                            f"{name}_info_max_centred_excess": round(ip["max_abs_centred_excess_future_goal"], 3) if ip else None,
                            f"{name}_knn_purity": round(an["knn_purity"], 2) if an else None,
                            f"{name}_specialised": sp.get("specialised"), f"{name}_segregated": sp.get("anatomically_segregated")})
            fc = m.get("functional_clusters", {})
            row.update({"functional_knn_purity": round(fc["anatomy"]["knn_purity"], 2) if fc else None,
                        "functional_excess_connectivity_z_strat": round(fc["excess_connectivity"]["z_stratified"], 2) if fc else None})
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_maze(path, maze):
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
    ax = axs[0]
    x = np.arange(len(maze))
    ax.bar(x - 0.2, [m["support_relative"] for m in maze], 0.4, yerr=[m["support_relative_sd"] for m in maze], label="relative (conveyor)", color="C0", capsize=2)
    ax.bar(x + 0.2, [m["support_absolute"] for m in maze], 0.4, label="absolute", color="C1")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x, [m["model"] for m in maze], rotation=60, ha="right", fontsize=7)
    ax.set(ylabel="Jensen model support (consistent − inconsistent)", title="Jensen conveyor support, maze task (fold SD); vanilla = positive control")
    ax.legend(fontsize=8)
    ax = axs[1]
    for m in maze:
        if m["anatomy_com_by_delta"] is None:
            continue
        com = np.asarray(m["anatomy_com_by_delta"], float)
        lo, hi = m["anatomy_axis_range"]
        ax.plot(range(len(com)), (com - lo) / max(hi - lo, 1e-9), "o-", label=f"{m['model']} (slope p={m['anatomy_slope_perm_p']})")
    ax.set(xlabel="relative subspace δ (0 = current)", ylabel="COM as fraction of the embedding axis span\n(LE: line position; CE: surface z)",
           title="Anatomical COM of relative subspaces (embedded maze models)")
    ax.legend(fontsize=6)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cross_task(path, maze, abcd):
    fig, axs = plt.subplots(1, 2, figsize=(17, 6.5), constrained_layout=True)
    ax = axs[0]
    x = np.arange(len(maze))
    ax.bar(x - 0.2, [m["support_relative"] for m in maze], 0.4, yerr=[m["support_relative_sd"] for m in maze], color="C0", capsize=2, label="relative support")
    ax.bar(x + 0.2, [m["support_absolute"] for m in maze], 0.4, color="C1", label="absolute support")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x, [m["model"] for m in maze], rotation=60, ha="right", fontsize=7)
    ax.set(ylabel="Jensen model support", title="Maze task (Jensen's exact assay)")
    ax.legend(fontsize=8)
    ax = axs[1]
    if abcd:
        x = np.arange(len(abcd))
        ax.bar(x - 0.2, [a["relative_acc"] for a in abcd], 0.4, color="C0", label="relative transfer")
        ax.bar(x + 0.2, [a["absolute_acc"] for a in abcd], 0.4, color="C1", label="absolute transfer")
        ax.axhline(1 / 9, color="k", ls=":", lw=1, label="chance 1/9")
        for i, a in enumerate(abcd):
            ax.text(i, 0.02, f"{a['geometry']}; pattern {a.get('module_pattern', '?')}", rotation=90, ha="center", va="bottom", fontsize=6, color="w")
        ax.set_xticks(x, [a["run"].split("_s1_")[0].replace("abcd_", "") for a in abcd], rotation=60, ha="right", fontsize=7)
        ax.set(ylabel="held-out accuracy", title="ABCD task (analogue: cycle position ↔ time, horizon ↔ future-to-go)")
        ax.legend(fontsize=8)
    fig.suptitle("Representational conveyor across tasks: Jensen's assay (maze) and its ABCD analogue", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    OUT_MAZE.mkdir(parents=True, exist_ok=True)
    OUT_COMPARE.mkdir(parents=True, exist_ok=True)
    maze, abcd = maze_rows(), abcd_rows()
    write_csv(OUT_MAZE / "maze_models.csv", maze)
    if maze:
        plot_maze(OUT_MAZE / "maze_summary.png", maze)
    write_csv(OUT_COMPARE / "abcd_models.csv", abcd)
    write_csv(OUT_COMPARE / "maze_models.csv", maze)
    if maze or abcd:
        plot_cross_task(OUT_COMPARE / "cross_task_summary.png", maze, abcd)
    print("MAZE MODELS")
    for m in maze:
        print({k: m[k] for k in ("model", "frac_optimal_actions", "future_decodable_planning_mean_acc", "fig4e_relative_hits", "support_relative", "support_absolute",
                                 "paired_p_rel_vs_abs", "copy_identity_sim_later_to_earlier", "anatomy_axis", "anatomy_com_by_delta", "anatomy_slope_per_delta",
                                 "anatomy_slope_perm_p", "anchor_slope_per_delta", "anchor_slope_perm_p", "anatomy_median_mass_overlap", "conveyor_present")})
    print("\nABCD RUNS")
    for a in abcd:
        print({k: a.get(k) for k in ("run", "relative_coding", "geometry", "strength", "relative_acc", "absolute_acc", "rel_minus_curloc_baseline", "rho_linear", "rho_circular",
                                     "z_com_slope_mm_per_h", "z_com_slope_p", "unit_mass_overlap", "module_pattern", "weight_modularity_beyond_distance",
                                     "conventional_module_horizon_peak_centred_log2", "conventional_module_info_max_centred_excess", "conventional_module_knn_purity",
                                     "distance_excess_active_module_sizes", "distance_excess_active_module_specialised", "n_inactive_units")})
    print(f"\nwrote {OUT_MAZE} and {OUT_COMPARE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
