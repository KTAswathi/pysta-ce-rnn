#!/usr/bin/env python3
"""Cross-model audit table and verification controls for the frozen ABCD diagnostics (diagnostics.png / diagnostics_suppl.png).

Reads only saved outputs (diagnostics_new/*.json, diagnostics/diagnostics.json, jensen_conveyor_analogue/*.json) and the
saved normalised collections.  The two verification controls are kept separate from the frozen diagnostics:

1. Task-structure control for the "cyclic geometry" claim: the label-overlap matrix L[h, h'] = P(location h steps ahead ==
   location h' steps ahead) is itself periodic in the looping ABCD task.  We ask how much of the pooled horizon-decoder
   similarity S is explained by L and whether any circular-distance dependence survives (partial Spearman given L).
2. Design asymmetry of the relative vs slot-locked comparison: number of distinct training labels and the label ceiling
   (fraction of test labels that occur among the training labels) for each decoder type.

Outputs: reports/ABCD_DIAGNOSTICS_CROSS_MODEL_AUDIT_table.csv, reports/ABCD_DIAGNOSTICS_CROSS_MODEL_AUDIT_controls.json
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ABCD_task import jensen_conveyor_analogue as jca
from scripts.ABCD_task.abcd_analysis_common import ANALYSIS_PARENT_DIRNAME, load_normalized_repeats

PERIOD = 12
ROOT = REPO_ROOT / "data" / ANALYSIS_PARENT_DIRNAME
OUT_DIR = REPO_ROOT / "reports"


def load_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    A = np.column_stack([np.ones(len(rz)), rz])
    resid = lambda a: a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    return float(stats.pearsonr(resid(rx), resid(ry))[0])


def geometry_controls(run_dir: Path) -> dict:
    """Label-overlap control for the decoder-similarity geometry (verification only; no frozen output is changed)."""
    cached = jca.load_cached(run_dir / jca.CACHE_DIRNAME)
    if cached is None:
        return {}
    S = np.asarray(cached[1]["decoder_similarity"], float)
    data = load_normalized_repeats(run_dir)
    fut = np.asarray(data["future_locations"], int)
    L = np.array([[np.mean(fut[:, h] == fut[:, k]) for k in range(PERIOD)] for h in range(PERIOD)])
    i, j = np.triu_indices(PERIOD, 1)
    lin = np.abs(i - j)
    circ = np.minimum(lin, PERIOD - lin)
    s, l = S[i, j], L[i, j]
    X = np.column_stack([np.ones(len(l)), l])
    res = s - X @ np.linalg.lstsq(X, s, rcond=None)[0]
    keep = (i > 0) & (lin <= 9)       # drop the current-location decoder and the wrap pairs
    return {
        "label_overlap_by_separation": [float(l[lin == d].mean()) for d in range(1, PERIOD)],
        "similarity_by_separation": [float(s[lin == d].mean()) for d in range(1, PERIOD)],
        "spearman_S_vs_circular": float(stats.spearmanr(s, circ)[0]),
        "spearman_S_vs_linear": float(stats.spearmanr(s, lin)[0]),
        "spearman_S_vs_label_overlap": float(stats.spearmanr(s, l)[0]),
        "spearman_L_vs_circular": float(stats.spearmanr(l, circ)[0]),
        "spearman_L_vs_linear": float(stats.spearmanr(l, lin)[0]),
        "r2_S_given_L": float(1 - res.var() / s.var()),
        "partial_spearman_S_circular_given_L": partial_spearman(s, circ, l),
        "partial_spearman_S_linear_given_L": partial_spearman(s, lin, l),
        "spearman_residual_vs_circular_p": float(stats.spearmanr(res, circ)[1]),
        "spearman_S_vs_circular_no_h0_no_wrap": float(stats.spearmanr(s[keep], circ[keep])[0]),
        "spearman_S_vs_linear_no_h0_no_wrap": float(stats.spearmanr(s[keep], lin[keep])[0]),
        "n_pairs": int(len(s)),
    }


def design_asymmetry(run_dir: Path) -> dict:
    """Distinct training labels and label ceiling for the relative and the slot-locked decoders of panel b."""
    data = load_normalized_repeats(run_dir)
    fut = np.asarray(data["future_locations"], int)
    pos = np.asarray(data["normalized_position"], int)
    base = np.asarray(data["base_configuration_index"], int)
    rel_classes, abs_classes, rel_ceiling, abs_ceiling = [], [], [], []
    for b in np.unique(base):
        for p_star in range(PERIOD):
            test = (pos == p_star) & (base == b)
            train = (pos != p_star) & (base != b)
            for h in range(1, PERIOD):
                y_te = fut[test, h]
                y_rel = fut[train, h]
                s = (p_star + h) % PERIOD
                hp = (s - pos) % PERIOD
                tr_abs = train & (hp >= 1)
                y_abs = fut[np.flatnonzero(tr_abs), hp[tr_abs]]
                rel_classes.append(len(np.unique(y_rel)))
                abs_classes.append(len(np.unique(y_abs)))
                rel_ceiling.append(np.mean(np.isin(y_te, np.unique(y_rel))))
                abs_ceiling.append(np.mean(np.isin(y_te, np.unique(y_abs))))
    return {"relative_distinct_training_labels": float(np.mean(rel_classes)), "relative_label_ceiling": float(np.mean(rel_ceiling)),
            "slot_locked_distinct_training_labels": float(np.mean(abs_classes)), "slot_locked_label_ceiling": float(np.mean(abs_ceiling))}


def short_mechanism(label: str) -> str:
    return label.replace("readout_mode=global", "").replace("instruction_routing=opposite", "instr-opp").strip()


def collect(run_dir: Path, with_controls: bool = True) -> dict:
    name = run_dir.name
    row = {"id": int(name.split("_")[0]), "run": name}
    diag = load_json(run_dir / "diagnostics" / "diagnostics.json") or {}
    row["mechanism"] = short_mechanism(diag.get("mechanism", ""))
    row["recurrent_mode"] = diag.get("recurrent_mode")
    row["collection_accuracy"] = diag.get("collection_mean_accuracy")
    nums = load_json(run_dir / "diagnostics_new" / "diagnostics_numbers.json")
    if nums is None:
        row["status"] = "unavailable: " + str((diag.get("jensen_conveyor") or {}).get("reason", "frozen analyses missing"))
        return row
    row["status"] = "complete"
    r, d, g, a, c, loc, e, f = (nums[k] for k in ("rsa", "decoding", "generalisation", "anatomy", "connectivity", "locality", "subspace_connectivity", "readouts"))
    valid = np.asarray(r["rsa_quarter_valid"], bool)
    com = np.asarray(r["rsa_quarter_com_anchor_mm"], float)
    row["rsa_valid_quarters"] = "".join(str(q) for q in range(4) if valid[q]) or "none"
    row["rsa_com_mm_q0..q3"] = " / ".join(f"{com[q]:.1f}" + ("" if valid[q] else "*") for q in range(4))
    vc = com[valid]
    row["rsa_valid_quarters_increasing"] = bool(len(vc) >= 2 and np.all(np.diff(vc) > 0))
    row["rsa_all_quarters_valid_and_increasing"] = bool(valid.all() and np.all(np.diff(com) > 0))
    row["rsa_mean_beta_q0..q3"] = " / ".join(f"{b:+.2f}" for b in r["rsa_quarter_mean_beta"])
    rel, ab, bl = (np.asarray(d[k], float) for k in ("relative_accuracy_by_h", "absolute_accuracy_by_h", "baseline_by_h"))
    row["decoding_relative_mean"] = float(rel.mean())
    row["decoding_slot_locked_mean"] = float(ab.mean())
    row["decoding_current_location_baseline_mean"] = float(bl.mean())
    row["decoding_relative_minus_slot_locked"] = float(d["relative_minus_absolute"])
    row["decoding_relative_minus_baseline"] = float((rel - bl).mean())
    row["decoding_paired_p"] = float(d["paired_p"])
    row["decoding_relative_h1"] = float(rel[0])
    row["decoding_relative_min_h"] = float(rel.min())
    row["conveyor_relative_ridge_shift1to11"] = float(g["mean_accuracy_relative_ridge"])
    row["conveyor_slot_locked_ridge"] = float(g["mean_accuracy_slot_locked_ridge"])
    row["conveyor_relative_consistent_fraction"] = float(g["relative_consistent_fraction"])
    row["conveyor_absolute_consistent_fraction"] = float(g["absolute_consistent_fraction"])
    row["geometry_verdict"] = g["geometry"]
    row["geometry_rho_circular"] = float(g["rho_circular"])
    row["geometry_rho_linear"] = float(g["rho_linear"])
    analogue = load_json(run_dir / jca.CACHE_DIRNAME / "results.json") or {}
    anat = (analogue.get("D_anatomy") or {}).get("anchor_distance_mm", {})
    row["anatomy_com_slope_mm_per_h"] = anat.get("com_slope_per_horizon")
    row["anatomy_com_slope_p"] = anat.get("com_slope_permutation_p")
    row["anatomy_unit_mass_overlap"] = anat.get("median_pairwise_unit_mass_overlap")
    com_h = np.asarray(a["com_anchor_mm_by_h"], float)
    row["anatomy_csubs_com_h0_mm"] = float(com_h[0])
    row["anatomy_csubs_com_future_range_mm"] = float(np.ptp(com_h[1:]))
    row["anatomy_csubs_com_quarters"] = " / ".join(f"{v:.1f}" for v in a["com_anchor_mm_by_quarter"])
    row["weights_spearman_absW_vs_distance"] = c["spearman_abs_weight_vs_distance"]
    row["weights_communities_beyond_distance_p"] = c["communities_beyond_distance_p"]
    row["locality_imposed_lambda_mm"] = loc["imposed_lambda_mm"]
    row["locality_initial_lambda_mm"] = loc["initial"]["lambda_mm"]
    row["locality_initial_decay_meaningful"] = loc["initial"]["decay_meaningful"]
    row["locality_trained_decay_meaningful"] = loc["trained"]["decay_meaningful"]
    row["locality_trained_lambda_mm"] = loc["trained"]["lambda_mm"]
    row["locality_trained_background_share"] = loc["trained"]["background_mass_share"]
    row["locality_trained_within10mm"] = loc["trained"]["mass_fraction_within_10mm"]
    row["locality_initial_within10mm"] = loc["initial"]["mass_fraction_within_10mm"]
    row["locality_pair_fraction_within10mm"] = loc["pair_fraction_within_10mm"]
    row["locality_trained_near_over_far"] = loc["trained"]["near_over_far_abs_weight"]
    row["locality_initial_near_over_far"] = loc["initial"]["near_over_far_abs_weight"]
    row["locality_long_range_ratio_trained_over_initial"] = loc["long_range_mean_ratio_trained_over_initial"]
    cp = e["copy"]
    row["subspace_same_slot_similarity"] = cp["identity_similarity_persistence"]
    row["subspace_next_to_current_similarity"] = cp["identity_similarity_forward"]
    row["subspace_current_to_next_similarity"] = cp["identity_similarity_reverse"]
    row["subspace_decoder_overlap"] = cp["identity_similarity_overlap"]
    row["subspace_unit_shuffle_p95"] = cp["null_unit_shuffle_p95"]
    copy = load_json(run_dir / jca.CACHE_DIRNAME / "recurrent_subspace_copy.json") or {}
    cv = copy.get("verdict", {})
    row["copy_identity_like"] = cv.get("goal_slot_copy_identity_like")
    row["copy_pathway_pre_reward_predicts_new_goal"] = cv.get("pathway_pre_reward_predicts_new_goal_above_null")
    row["copy_pathway_pre_reward_accuracy"] = cv.get("pathway_pre_reward_accuracy")
    dyn = (copy.get("observed_dynamics") or {})
    row["full_drive_reward_step_predicts_new_goal"] = (dyn.get("copy_pathway_prediction") or {}).get("full_drive")
    row["moved_vs_recomputed_partial_r_controlled"] = (dyn.get("moved_vs_recomputed") or {}).get("partial_correlation_controlling_confidence_and_block")
    ep = f["error_propagation"]
    row["handoff_n_events"] = f["n_events"]
    prob = np.asarray(f["readout_probability_slot_goal_offset"], float)
    off = np.asarray(f["offsets"])
    row["handoff_slot0_reads_new_goal_at_plus1"] = float(prob[0, 1, off == 1][0])
    row["handoff_slot0_reads_new_goal_at_0"] = float(prob[0, 1, off == 0][0])
    row["handoff_slot1_reads_next_goal_before"] = float(np.nanmean(prob[1, 1, off < 0]))
    toff = np.asarray(ep["offsets"])
    row["errorprop_post_ok_given_pre_ok"] = float(np.asarray(ep["true_goal_given_pre_correct"])[toff == 1][0])
    row["errorprop_post_ok_given_pre_wrong"] = float(np.asarray(ep["true_goal_given_pre_wrong"])[toff == 1][0])
    row["errorprop_post_same_wrong_given_pre_wrong"] = float(np.asarray(ep["pre_read_given_pre_wrong"])[toff == 1][0])
    row["errorprop_n_pre_wrong"] = ep["n_pre_wrong"]
    row["errorprop_behaviour_pre_wrong"] = ep["next_leg_optimal_fraction_pre_wrong"]
    row["errorprop_behaviour_pre_correct"] = ep["next_leg_optimal_fraction_pre_correct"]
    t_off = np.asarray(f["transition_offsets"])
    own = np.asarray(f["own_step_accuracy"], float)
    pre = np.asarray(f["pre_format_accuracy_by_offset"], float)
    row["transition_own_at_minus1_0_plus1"] = " / ".join(f"{own[t_off == o][0]:.2f}" for o in (-1, 0, 1))
    row["transition_pre_format_at_0_plus1_plus2"] = " / ".join(f"{pre[t_off == o][0]:.2f}" for o in (0, 1, 2))
    mr = (diag.get("module_roles") or {}).get("pattern") or {}
    row["module_pattern"] = mr.get("pattern")
    row["module_pattern_label"] = (mr.get("label") or "")[:80]
    sup = load_json(run_dir / "diagnostics_new" / "suppl_numbers.json") or {}
    row["suppl_overlap_relative"] = sup.get("pattern_overlap_relative_mean")
    row["suppl_overlap_absolute"] = sup.get("pattern_overlap_absolute_mean")
    row["suppl_relative_peak_fraction"] = sup.get("relative_peak_fraction")
    if with_controls:
        gc = geometry_controls(run_dir)
        for k in ("spearman_S_vs_label_overlap", "r2_S_given_L", "partial_spearman_S_circular_given_L", "partial_spearman_S_linear_given_L",
                  "spearman_residual_vs_circular_p", "spearman_S_vs_circular_no_h0_no_wrap", "spearman_S_vs_linear_no_h0_no_wrap"):
            row["ctrl_" + k] = gc.get(k)
        row["_geometry_controls"] = gc
        row["_design_asymmetry"] = design_asymmetry(run_dir)
        row.update({"ctrl_" + k: v for k, v in row["_design_asymmetry"].items()})
    return row


def main(argv=None):
    runs = sorted([p for p in ROOT.iterdir() if p.is_dir() and p.name[0].isdigit()], key=lambda p: int(p.name.split("_")[0]))
    rows = []
    for run_dir in runs:
        print("==", run_dir.name, flush=True)
        rows.append(collect(run_dir))
    OUT_DIR.mkdir(exist_ok=True)
    public_keys = [k for k in max(rows, key=len).keys() if not k.startswith("_")]
    with open(OUT_DIR / "ABCD_DIAGNOSTICS_CROSS_MODEL_AUDIT_table.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=public_keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in public_keys})
    controls = {row["run"]: {"geometry_controls": row.get("_geometry_controls"), "design_asymmetry": row.get("_design_asymmetry")}
                for row in rows if row.get("status") == "complete"}
    with open(OUT_DIR / "ABCD_DIAGNOSTICS_CROSS_MODEL_AUDIT_controls.json", "w") as handle:
        json.dump(controls, handle, indent=2)
    print("wrote", OUT_DIR / "ABCD_DIAGNOSTICS_CROSS_MODEL_AUDIT_table.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
