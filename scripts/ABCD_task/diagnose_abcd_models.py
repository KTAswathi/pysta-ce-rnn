"""Additional diagnostics for managed ABCD runs (checkpoints remain read-only).

For every run under ``models/abcd_fmri/`` this script

1. reconstructs the frozen ``best.pt`` model with the pipeline's own
   checkpoint/geometry code and re-instantiates the *initial* model from the
   run's seed through the same constructor path, then summarises trained and
   initial effective recurrent connection strength as a function of surface
   geodesic distance; and
2. if the frozen local-RSA stage has produced ``local_rsa/results.npz``,
   inspects the four split-DSR beta maps (q0-q3), re-derives the p90
   strongest-component selection with the RSA module's own
   ``summarize_beta_map`` and records the beta values that feed each
   centre-of-mass calculation.

Additional separate figures show Raw/Csubs population contribution profiles,
full contribution-weighted surface-z densities, signed location-content code
geometry from the saved neural repeats, and distance-controlled recurrent
communities. Ordered code axes are NOT proof of simultaneous independent slots
or reward-triggered content transport. H1 is excluded unless ``--include-h1``
is requested; H2 remains excluded. Selection uses the stored knobs.

Outputs go to ``data/abcd_task_analyses/<run>/diagnostics/`` plus cross-model
tables, figures and an image index in ``diagnostics_summary``. Nothing is
trained and no frozen analysis stage is rerun or modified. Incomplete
collections receive weight diagnostics. Saved partial RSA estimates can receive
separate, explicitly ineligible diagnostics; they never fill full-result fields.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

import pysta.agents
import pysta.tasks
import pysta.train_rnn
from scripts.ABCD_task.abcd_analysis_common import (
    ANALYSIS_PARENT_DIRNAME,
    build_cortical_mechanism_manifest,
    build_geometry_manifest,
    capture_global_rng_state,
    infer_portable_files,
    json_ready,
    load_analysis_geometry,
    load_training_config,
    reconstruct_trained_model,
    restore_global_rng_state,
    write_json,
)
from scripts.ABCD_task.abcd_reference_analysis_orchestrator import (
    FOLDER_NAME_PATTERN,
    PIPELINE_STATUS_NAME,
    STAGE_ORDER,
)
from scripts.ABCD_task.analyse_abcd_local_rsa import (
    SPLIT_LABELS,
    summarize_beta_map,
    vectorized_model_design,
)
from scripts.ABCD_task import abcd_module_roles as module_roles
from scripts.ABCD_task import jensen_conveyor_analogue as conveyor_analogue

MODELS_ROOT = REPO_ROOT / "models" / "abcd_fmri"
ANALYSES_ROOT = REPO_ROOT / "data" / ANALYSIS_PARENT_DIRNAME
DIAGNOSTICS_DIRNAME = "diagnostics"
SUMMARY_DIRNAME = "diagnostics_summary"
DISTANCE_BIN_MM = 2.5
QUARTER_NAMES = ("q0", "q1", "q2", "q3")
Z_BANDWIDTH_MM = 2.5
PARTIAL_RSA_LABEL = "PARTIAL / EXPLORATORY / BEHAVIOURALLY INELIGIBLE"
LAG_QUANTITIES = {
    "raw_positive_partial_r2": "Raw: positive held-out partial R²",
    "raw_negative_partial_r2": "Raw: negative held-out partial R² magnitude (prediction cost)",
    "csubs_primary_filter": "Csubs: primary decoder-filter norm",
    "csubs_sensitivity": "Csubs: scaled/corrected decoder-filter norm",
    "csubs_haufe": "Csubs: Haufe activation-pattern norm",
}
# Every file this script may write into <run>/diagnostics/.  Stale copies from
# an earlier invocation are removed before writing so the folder always
# reflects one run of the script.
DIAGNOSTIC_OUTPUTS = (
    "diagnostics.json",
    "recurrent_distance_profile.png",
    "recurrent_distance_profile.csv",
    "local_rsa_beta_summary.csv",
    "local_rsa_component_betas.npz",
    "local_rsa_beta_distributions.png",
    "local_rsa_status.json",
    "lag_profile_diagnostics.npz", "lag_profile_diagnostics.json", "lag_distributions.csv",
    "population_content_patterns.npz", "population_content_trajectory.png",
    "population_content_distance.png", "population_content_summary.json",
    "recurrent_weight_matrix.png", "recurrent_communities_conventional.png",
    "recurrent_communities_distance_excess.png", "recurrent_communities.npz", "recurrent_communities.json",
) + tuple(f"{name}_{suffix}.png" for name in LAG_QUANTITIES
          for suffix in ("population_profiles", "z_distributions", "z_distributions_4quarters")) + tuple(
              f"recurrent_module_lags_{name}.png" for name in LAG_QUANTITIES if "negative" not in name) + (
              conveyor_analogue.DIAGNOSTIC_FIGURE, "jensen_conveyor_analogue.json") + tuple(module_roles.OUTPUT_FILES)


# --------------------------------------------------------------------------- #
# Model reconstruction (reuses the frozen pipeline's code paths)
# --------------------------------------------------------------------------- #
def reconstruct_initial_model(kwargs: Mapping[str, Any]) -> torch.nn.Module:
    """Re-instantiate the run's initial model through the training constructor.

    Mirrors the seeding and construction order used by
    ``reconstruct_trained_model`` (and by training) without loading a state
    dictionary, so the returned weights are the run's initialization.  Global
    RNG streams are restored afterwards.
    """

    rng_state = capture_global_rng_state()
    try:
        seed = int(kwargs["seed"])
        np.random.seed(seed)
        torch.manual_seed(seed)
        environment = pysta.tasks.make_environment(kwargs, split="train")
        model = pysta.train_rnn._make_rnn(environment, kwargs)
    finally:
        restore_global_rng_state(rng_state)
    return model


def load_models(run_dir: Path) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any], dict[str, Any]]:
    """Return (trained, initial, kwargs, checkpoint_header) for one managed run."""

    checkpoint = run_dir / "checkpoints" / "best.pt"
    state_path, kwargs_path = infer_portable_files(checkpoint)
    with contextlib.redirect_stdout(io.StringIO()):
        trained, kwargs = reconstruct_trained_model(state_path, kwargs_path)
        initial = reconstruct_initial_model(kwargs)
    # reconstruct_trained_model returns only (model, kwargs); re-read the small
    # payload once for the two scalar header fields reported downstream.
    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    header = {
        key: json_ready(payload[key])
        for key in ("completed_updates", "best_validation_loss")
        if key in payload
    }
    return trained, initial, kwargs, header


def effective_weight(model: torch.nn.Module) -> np.ndarray:
    """The matrix used by every recurrent microstep (legacy or persistent modes)."""

    with torch.no_grad():
        return model.effective_recurrent_weight().detach().cpu().numpy().astype(float)


def branch_rms(model: torch.nn.Module) -> dict[str, float]:
    """Effective local/global branch RMS for the two-branch recurrent modes."""

    if getattr(model, "recurrent_mode", "legacy") not in pysta.agents.LOWRANK_GLOBAL_RECURRENT_MODES:
        return {}
    with torch.no_grad():
        local = model.local_recurrent_weight().detach().cpu().numpy()
        global_ = model.global_recurrent_weight().detach().cpu().numpy()
    rms = lambda m: float(np.sqrt(np.mean(np.square(m))))
    return {
        "local_branch_rms": rms(local),
        "global_branch_rms": rms(global_),
        "global_to_local_rms_ratio": rms(global_) / rms(local) if rms(local) > 0 else float("nan"),
    }


def mechanism_label(kwargs: Mapping[str, Any]) -> str:
    mode = str(kwargs.get("recurrent_mode", "legacy"))
    parts = [mode, f"ld{kwargs.get('line_decay')}", f"dr{kwargs.get('dist_reg')}"]
    if kwargs.get("local_fraction") is not None:
        parts.append(f"lf{float(kwargs['local_fraction']):.3g}")
    if mode == "persistent_geodesic_floored":
        parts.append(f"floor{kwargs.get('recurrent_kernel_floor')}")
    if "lowrank" in mode:
        parts.append(f"rank{kwargs.get('recurrent_global_rank')}")
    if "normalized" in mode:
        parts.append(f"ratio{kwargs.get('recurrent_global_local_rms_ratio')}")
    if str(kwargs.get("spatial_tau_mode", "uniform")) != "uniform":
        parts.append(f"tau_{kwargs['spatial_tau_mode']}")
    for key in ("readout_mode", "instruction_routing", "recurrent_direction_bias",
                "input_zone_noise_multiplier", "noise_multiplier_zone",
                "adaptation_strength", "adaptation_tau"):
        if key in kwargs:
            parts.append(f"{key}={kwargs[key]}")
    if float(kwargs.get("reward_state_reset_strength", 0)) > 0:
        parts.append(f"reward_state_reset_strength={kwargs['reward_state_reset_strength']}")
        parts.append(f"conduction_velocity={kwargs.get('conduction_velocity')}")
    return " ".join(parts)


def load_geometry_for_run(analysis_root: Path, trained: torch.nn.Module) -> tuple[dict[str, Any], str]:
    """Millimetre surface geometry via the pipeline's ``load_analysis_geometry``.

    Prefers the run's analysis manifest.  When no manifest exists (a run that
    never entered the analysis pipeline) the same manifest sections are built
    from the reconstructed model with the pipeline's own manifest builders, so
    the geometry is identical to what the frozen analyses would have used.
    """

    if (analysis_root / "analysis_manifest.json").is_file():
        return dict(load_analysis_geometry(analysis_root)), "analysis manifest geometry (surface geodesic mm)"
    manifest = {
        "geometry": build_geometry_manifest(trained),
        "cortical_mechanism": build_cortical_mechanism_manifest(trained),
        "model": {"n_recurrent_units": int(trained.Nrec)},
    }
    geometry = dict(load_analysis_geometry(manifest))
    # The model buffer is the same matrix divided by its mean; check they agree.
    normalized = trained.distance_matrix.detach().cpu().numpy().astype(float)
    mm = np.asarray(geometry["geodesic_distance"], dtype=float)
    if not np.allclose(mm / max(mm.mean(), 1e-12), normalized, atol=1e-4):
        raise ValueError("Embedding distance matrix does not match the model's distance buffer.")
    return geometry, "geometry rebuilt from the model's embedding (no analysis manifest; surface geodesic mm)"


# --------------------------------------------------------------------------- #
# Recurrent strength versus geodesic distance
# --------------------------------------------------------------------------- #
def distance_profile(weight: np.ndarray, distance_mm: np.ndarray, edges: np.ndarray) -> dict[str, np.ndarray]:
    """Binned statistics of |W_ij| over off-diagonal pairs by geodesic distance."""

    off = ~np.eye(weight.shape[0], dtype=bool)
    magnitude = np.abs(weight[off])
    dist = distance_mm[off]
    index = np.clip(np.digitize(dist, edges) - 1, 0, len(edges) - 2)
    n_bins = len(edges) - 1
    mean = np.full(n_bins, np.nan)
    median = np.full(n_bins, np.nan)
    q25 = np.full(n_bins, np.nan)
    q75 = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)
    mass = np.zeros(n_bins)
    for b in range(n_bins):
        sel = index == b
        count[b] = int(sel.sum())
        if count[b]:
            values = magnitude[sel]
            mean[b] = values.mean()
            median[b] = np.median(values)
            q25[b], q75[b] = np.percentile(values, [25, 75])
            mass[b] = values.sum()
    total = mass.sum()
    return {
        "bin_left_mm": edges[:-1],
        "bin_right_mm": edges[1:],
        "bin_centre_mm": 0.5 * (edges[:-1] + edges[1:]),
        "pair_count": count,
        "mean_abs_weight": mean,
        "median_abs_weight": median,
        "q25_abs_weight": q25,
        "q75_abs_weight": q75,
        "mass_fraction": mass / total if total > 0 else mass,
    }


def distance_scalars(weight: np.ndarray, distance_mm: np.ndarray, anchor_distance: np.ndarray) -> dict[str, float]:
    """Scalar locality/directionality summaries of one recurrent matrix.

    ``W[i, j]`` is the weight from unit ``j`` to unit ``i`` (the update uses
    ``W @ r``), so "seed_to_far" averages ``|W[far, near]|``.
    """

    off = ~np.eye(weight.shape[0], dtype=bool)
    magnitude = np.abs(weight[off])
    dist = distance_mm[off]
    rho, _ = spearmanr(magnitude, dist)
    near_q, far_q = np.quantile(dist, [0.2, 0.8])
    near_mean = float(magnitude[dist <= near_q].mean())
    far_mean = float(magnitude[dist >= far_q].mean())
    total_mass = float(magnitude.sum())
    near_units = anchor_distance <= np.quantile(anchor_distance, 0.25)
    far_units = anchor_distance >= np.quantile(anchor_distance, 0.75)
    outward = float(np.abs(weight[np.ix_(far_units, near_units)]).mean())
    inward = float(np.abs(weight[np.ix_(near_units, far_units)]).mean())
    eigenvalues = np.linalg.eigvals(weight)
    return {
        "mean_abs_weight": float(magnitude.mean()),
        "rms_weight": float(np.sqrt(np.mean(np.square(weight)))),
        "spearman_abs_weight_vs_distance": float(rho),
        "near_over_far_abs_weight": near_mean / far_mean if far_mean > 0 else float("nan"),
        "mass_fraction_within_5mm": float(magnitude[dist <= 5.0].sum() / total_mass) if total_mass else float("nan"),
        "mass_fraction_within_10mm": float(magnitude[dist <= 10.0].sum() / total_mass) if total_mass else float("nan"),
        "mass_fraction_within_20mm": float(magnitude[dist <= 20.0].sum() / total_mass) if total_mass else float("nan"),
        "pair_fraction_within_10mm": float((dist <= 10.0).mean()),
        "mean_abs_weight_seed_to_far": outward,
        "mean_abs_weight_far_to_seed": inward,
        "outward_over_inward": outward / inward if inward > 0 else float("nan"),
        # Spectral radius of W_eff itself, not of the leaky update map
        # (1 - 1/tau) I + W diag(phi') / tau.
        "spectral_radius_W_eff": float(np.max(np.abs(eigenvalues))),
    }


def plot_distance_profiles(
    path: Path,
    run_name: str,
    label: str,
    trained: dict[str, np.ndarray],
    initial: dict[str, np.ndarray],
    trained_scalars: Mapping[str, float],
    initial_scalars: Mapping[str, float],
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    x = trained["bin_centre_mm"]
    ax = axes[0]
    ax.plot(x, trained["mean_abs_weight"], "o-", color="C3", label=f"trained (rho={trained_scalars['spearman_abs_weight_vs_distance']:+.2f})")
    ax.fill_between(x, trained["q25_abs_weight"], trained["q75_abs_weight"], color="C3", alpha=0.2)
    ax.plot(x, initial["mean_abs_weight"], "s--", color="C0", label=f"initial (rho={initial_scalars['spearman_abs_weight_vs_distance']:+.2f})")
    ax.fill_between(x, initial["q25_abs_weight"], initial["q75_abs_weight"], color="C0", alpha=0.15)
    ax.set_yscale("log")
    ax.set_xlabel("surface geodesic distance (mm)")
    ax.set_ylabel("|W_eff| (mean, IQR band)")
    ax.set_title("effective recurrent strength vs distance")
    ax.legend(fontsize=8)

    ax = axes[1]
    scale = trained_scalars["mean_abs_weight"] / initial_scalars["mean_abs_weight"] if initial_scalars["mean_abs_weight"] > 0 else np.nan
    ax.plot(x, trained["mean_abs_weight"] / trained_scalars["mean_abs_weight"], "o-", color="C3", label="trained / its mean")
    ax.plot(x, initial["mean_abs_weight"] / initial_scalars["mean_abs_weight"], "s--", color="C0", label="initial / its mean")
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("surface geodesic distance (mm)")
    ax.set_ylabel("relative |W_eff|")
    ax.set_title(f"shape only (overall trained/initial scale x{scale:.1f})")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(x, np.cumsum(trained["mass_fraction"]), "-", color="C3", label="trained |W| mass")
    ax.plot(x, np.cumsum(initial["mass_fraction"]), "--", color="C0", label="initial |W| mass")
    pairs = trained["pair_count"] / trained["pair_count"].sum()
    ax.plot(x, np.cumsum(pairs), ":", color="0.3", label="pair count (no locality)")
    ax.set_xlabel("surface geodesic distance (mm)")
    ax.set_ylabel("cumulative fraction")
    ax.set_title("how much recurrent mass is local")
    ax.legend(fontsize=8)
    figure.suptitle(f"Does recurrent connection strength depend on cortical distance?\n{run_name}\n{label}", fontsize=10)
    figure.savefig(path, dpi=130)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Local-RSA beta distributions
# --------------------------------------------------------------------------- #
def local_rsa_status(analysis_root: Path) -> tuple[bool, str]:
    """(results.npz present, human-readable status incl. the orchestrator's record)."""

    results = analysis_root / "local_rsa" / "results.npz"
    stages: Mapping[str, Any] = {}
    status_path = analysis_root / PIPELINE_STATUS_NAME
    if status_path.is_file():
        try:
            with status_path.open() as handle:
                loaded = json.load(handle).get("stages", {})
            stages = loaded if isinstance(loaded, Mapping) else {}
        except (OSError, ValueError, AttributeError):
            stages = {}
    if results.is_file():
        record = stages.get("local_rsa")
        recorded = record.get("status") if isinstance(record, Mapping) else None
        note = "local_rsa/results.npz present"
        if recorded is not None and recorded != "complete":
            note += f"; orchestrator records local_rsa status={recorded!r}"
        return True, note
    if not analysis_root.is_dir():
        return False, "no analysis outputs for this run"
    for stage in STAGE_ORDER:
        record = stages.get(stage)
        if isinstance(record, Mapping) and record.get("status") != "complete":
            return False, f"stage '{stage}' status={record.get('status')!r}; local_rsa/results.npz absent"
    return False, "local_rsa/results.npz absent"


def to_adjacency_lists(adjacency_matrix: np.ndarray) -> tuple[np.ndarray, ...]:
    """Same conversion as analyse_abcd_local_rsa.run_analysis performs inline."""

    matrix = np.asarray(adjacency_matrix, dtype=bool)
    return tuple(np.flatnonzero(matrix[unit]) for unit in range(len(matrix)))


def inspect_local_rsa(
    analysis_root: Path,
    geometry: Mapping[str, Any] | None,
    *,
    results_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    """Per-quarter beta statistics plus the exact betas feeding the p90 COM."""

    path = results_path if results_path is not None else analysis_root / "local_rsa" / "results.npz"
    with np.load(path, allow_pickle=False) as archive:
        saved = {key: archive[key] for key in archive.files}
    betas = np.asarray(saved["split_beta"], dtype=float)
    coords = np.asarray(saved["unit_coordinates_fslr"], dtype=float)
    anchor = np.asarray(saved["anchor_distance"], dtype=float)
    names = [str(item) for item in saved["predictor_names"][:4]] if "predictor_names" in saved else []
    labels = names + list(SPLIT_LABELS)[len(names):]
    saved_cutoff = np.asarray(saved["primary_p90_cutoff"], dtype=float)
    saved_mass = np.asarray(saved["primary_component_mass"], dtype=float)
    saved_z = np.asarray(saved["primary_com_surface_z"], dtype=float)
    saved_valid = np.asarray(saved["positive_evidence_valid"], dtype=bool)

    adjacency = None
    if geometry is not None:
        unit_xyz = np.asarray(geometry["unit_surface_xyz"], dtype=float)
        if unit_xyz.shape == coords.shape and np.allclose(unit_xyz, coords, atol=1e-4):
            adjacency = to_adjacency_lists(geometry["unit_adjacency"])
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {"split_beta": betas, "anchor_distance": anchor, "unit_coordinates_fslr": coords}
    for split in range(4):
        beta = betas[split]
        finite = np.isfinite(beta)
        values = beta[finite]
        row: dict[str, Any] = {
            "quarter": QUARTER_NAMES[split],
            "label": labels[split],
            "n_units_finite": int(finite.sum()),
            "saved_p90_cutoff": float(saved_cutoff[split]),
            "saved_component_mass": float(saved_mass[split]),
            "saved_com_surface_z": float(saved_z[split]),
            "saved_positive_evidence_valid": bool(saved_valid[split]),
            "recomputation_matches_saved": None,
        }
        if values.size == 0:
            rows.append(row)
            continue
        enough = values.size > 2
        row.update(
            {
                "beta_mean": float(values.mean()),
                "beta_median": float(np.median(values)),
                "beta_std": float(values.std()),
                "beta_min": float(values.min()),
                "beta_max": float(values.max()),
                "fraction_positive": float((values > 0).mean()),
                "pearson_beta_vs_anchor_distance": float(pearsonr(values, anchor[finite])[0]) if enough else np.nan,
                "spearman_beta_vs_anchor_distance": float(spearmanr(values, anchor[finite])[0]) if enough else np.nan,
                "pearson_beta_vs_surface_z": float(pearsonr(values, coords[finite, 2])[0]) if enough else np.nan,
            }
        )
        if adjacency is not None:
            summary = summarize_beta_map(beta, coords, adjacency, anchor, percentile=90.0)
            units = np.asarray(summary["strongest_units"], dtype=int)
            component = beta[units]
            row.update(
                {
                    "recomputed_p90_cutoff": float(summary["cutoff"]),
                    "n_units_above_cutoff": int(summary["selected_mask"].sum()),
                    "n_components_above_cutoff": int(summary["n_components"]),
                    "strongest_component_size": int(len(units)),
                    "strongest_component_mass": float(summary["primary_mass"]),
                    "component_beta_min": float(component.min()) if len(units) else np.nan,
                    "component_beta_mean": float(component.mean()) if len(units) else np.nan,
                    "component_beta_max": float(component.max()) if len(units) else np.nan,
                    "n_negative_betas_in_component": int((component < 0).sum()),
                    "component_anchor_distance_min_mm": float(anchor[units].min()) if len(units) else np.nan,
                    "component_anchor_distance_max_mm": float(anchor[units].max()) if len(units) else np.nan,
                    "recomputed_com_surface_z": float(summary["primary_surface_z"]),
                    "recomputed_com_anchor_distance_mm": float(summary["primary_anchor_distance"]),
                    "recomputed_positive_evidence_valid": bool(summary["positive_evidence_valid"]),
                    "all_positive_com_surface_z": float(summary["all_positive_surface_z"]),
                    # Same function and inputs as the frozen stage: this checks
                    # adjacency/geometry reconstruction and npz self-consistency,
                    # not the estimator itself.
                    "recomputation_matches_saved": bool(
                        np.isclose(summary["cutoff"], saved_cutoff[split], atol=1e-9)
                        and np.isclose(summary["primary_mass"], saved_mass[split], atol=1e-9)
                        and (
                            np.isclose(summary["primary_surface_z"], saved_z[split], atol=1e-6)
                            or (np.isnan(summary["primary_surface_z"]) and np.isnan(saved_z[split]))
                        )
                    ),
                }
            )
            arrays[f"{QUARTER_NAMES[split]}_component_unit_indices"] = units
            arrays[f"{QUARTER_NAMES[split]}_component_betas"] = component
            arrays[f"{QUARTER_NAMES[split]}_above_cutoff_mask"] = np.asarray(summary["selected_mask"], dtype=bool)
        rows.append(row)
    meta = {
        "component_recomputed": adjacency is not None,
        "note": (
            "p90 cutoff, connected components and COM re-derived with "
            "analyse_abcd_local_rsa.summarize_beta_map on the saved beta maps; "
            "recomputation_matches_saved verifies adjacency reconstruction and "
            "npz self-consistency (same estimator, same inputs)"
            if adjacency is not None
            else "geometry unavailable or mismatched: only saved summary values are reported"
        ),
    }
    return rows, arrays, meta


def plot_beta_distributions(
    path: Path,
    run_name: str,
    rows: Sequence[Mapping[str, Any]],
    arrays: Mapping[str, np.ndarray],
    *,
    status_label: str | None = None,
) -> None:
    betas = arrays["split_beta"]
    anchor = arrays["anchor_distance"]
    figure, axes = plt.subplots(2, 4, figsize=(17, 7.2), constrained_layout=True)
    limit = float(np.nanmax(np.abs(betas))) * 1.05 if np.isfinite(betas).any() else 1.0
    for split in range(4):
        row = rows[split]
        beta = betas[split]
        finite = np.isfinite(beta)
        cutoff = row.get("recomputed_p90_cutoff", row["saved_p90_cutoff"])
        component = arrays.get(f"{QUARTER_NAMES[split]}_component_unit_indices")
        valid = row.get("recomputed_positive_evidence_valid", row["saved_positive_evidence_valid"])
        mass = row.get("strongest_component_mass", row["saved_component_mass"])
        ax = axes[0, split]
        if finite.any():
            ax.hist(beta[finite], bins=40, range=(-limit, limit), color="0.7", label="all units")
        if component is not None and len(component):
            ax.hist(beta[component], bins=40, range=(-limit, limit), color="C3", alpha=0.85, label=f"p90 strongest component (n={len(component)})")
        ax.axvline(0.0, color="k", lw=0.8)
        ax.axvline(cutoff, color="C1", ls="--", lw=1.2, label=f"p90 cutoff {cutoff:+.3f}")
        ax.set_title(f"{QUARTER_NAMES[split]} {row['label']}\nmass {mass:+.2f}, valid={valid}", fontsize=9)
        ax.set_xlabel("signed partial beta")
        if split == 0:
            ax.set_ylabel("units")
        ax.legend(fontsize=7)

        ax = axes[1, split]
        if finite.any():
            ax.scatter(anchor[finite], beta[finite], s=9, color="0.6", label="all units")
        if component is not None and len(component):
            ax.scatter(anchor[component], beta[component], s=16, color="C3", label="strongest component")
            com_d = row.get("recomputed_com_anchor_distance_mm")
            if com_d is not None and np.isfinite(com_d):
                ax.axvline(com_d, color="C3", ls=":", lw=1.0, label=f"component COM {com_d:.1f} mm")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.axhline(cutoff, color="C1", ls="--", lw=1.0)
        ax.set_title(
            f"beta vs Area-25 seed distance: r={row.get('pearson_beta_vs_anchor_distance', np.nan):+.2f}, "
            f"rho={row.get('spearman_beta_vs_anchor_distance', np.nan):+.2f}",
            fontsize=9,
        )
        ax.set_xlabel("mean geodesic distance to Area-25 seed (mm)")
        if split == 0:
            ax.set_ylabel("signed partial beta")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    prefix = f"{status_label}\n" if status_label else ""
    figure.suptitle(prefix + f"Which future quarters have positive RSA evidence, and where?\n{run_name}: signed beta distributions and p90 components", fontsize=10)
    figure.savefig(path, dpi=130)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Separate diagnostics of already-estimated partial RSA (never refit)
# --------------------------------------------------------------------------- #
def resolve_diagnostic_run_root(parent: Path, run_name: str) -> Path:
    """Recognize an exact run or its user-numbered directory, without renaming.

    Match the entire managed basename, including its hash; reject ambiguity.
    This is diagnostic path handling only, not a change to frozen provenance.
    """
    matches = []
    if parent.is_dir():
        for child in parent.iterdir():
            prefix, separator, suffix = child.name.partition("_")
            if child.is_dir() and (child.name == run_name or (separator and prefix.isdigit() and suffix == run_name)):
                matches.append(child)
    if len(matches) > 1:
        raise ValueError(f"Ambiguous diagnostic run directories for {run_name}: {matches}")
    return matches[0] if matches else parent / run_name


def inspect_partial_rsa(
    analysis_root: Path, partial_dir: Path, geometry: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Read saved surrogate estimates and retain the original eligibility status."""
    metadata = json.loads((partial_dir / "metadata.json").read_text())
    if metadata.get("reference_pipeline_eligible") is not False or metadata.get("status") != PARTIAL_RSA_LABEL:
        raise ValueError("Partial diagnostic input must explicitly remain behaviourally ineligible.")
    with np.load(partial_dir / "results.npz", allow_pickle=False) as source:
        x, rank, condition = vectorized_model_design(source["model_rdms"], source["rdm_entry_mask"])
        columns = x.shape[1] + 1
        if rank != metadata["design_rank"] or columns != metadata["design_columns"]:
            raise ValueError("Stored partial-RSA design rank disagrees with metadata.")
        has_maps = "split_beta" in source
        if "reference_pipeline_eligible" in source and bool(source["reference_pipeline_eligible"]):
            raise ValueError("Partial NPZ incorrectly claims reference eligibility.")
        if rank < columns and has_maps:
            raise ValueError("Rank-deficient partial input must not supply identified beta maps.")
        if rank == columns and (metadata.get("identifiable") is False or not has_maps):
            raise ValueError("Full-rank partial input has inconsistent map availability.")
        for field, expected in (("unit_coordinates_fslr", geometry["unit_surface_xyz"]),
                                ("anchor_distance", geometry["anchor_distance"])):
            if source[field].shape != np.asarray(expected).shape or not np.allclose(source[field], expected, atol=1e-5):
                raise ValueError(f"Partial RSA geometry mismatch: {field}")
    status = {
        "status": PARTIAL_RSA_LABEL, "reference_pipeline_eligible": False,
        "available": rank == columns, "design_rank": rank, "design_columns": columns,
        "design_condition_number": condition, "included_blocks": metadata["included_blocks"],
        "balanced_within_included_bases": metadata["balanced_within_included_bases"],
        "independently_noised_repeat_count": metadata["independently_noised_repeat_count"],
        "method": metadata["method"], "neural_loops_zero_based": metadata["neural_loops_zero_based"],
        "scope": "Diagnostics of saved partial RSA beta maps only. No RSA fitting, model run or collection. Not Raw/Csubs or independent-repeat population diagnostics.",
    }
    if rank != columns:
        status["reason"] = metadata.get("unestimable_reason", f"Joint RSA design is rank deficient ({rank}/{columns}); quarter maps and COMs are not estimable.")
        return status, [], {}
    rows, arrays, meta = inspect_local_rsa(analysis_root, geometry, results_path=partial_dir / "results.npz")
    if not all(row["recomputation_matches_saved"] for row in rows):
        raise ValueError("Partial p90/component/COM reconstruction disagrees with saved results.")
    status.update(meta)
    for row in rows:
        row.update(status=PARTIAL_RSA_LABEL, reference_pipeline_eligible=False)
    return status, rows, arrays


def diagnose_partial_rsa_outputs(run_dir: Path, analysis_root: Path, output_run_root: Path) -> list[dict[str, Any]]:
    """Keep outputs below each exploratory subset; do not fill full RSA fields."""
    partial_root = analysis_root / "exploratory_partial_rsa"
    if not partial_root.is_dir():
        return []
    subsets = [partial_root] + sorted(p for p in partial_root.glob("balanced_*") if (p / "metadata.json").is_file())
    geometry = load_analysis_geometry(analysis_root)
    protected = diagnostic_input_hashes(run_dir, analysis_root)
    # Hash existing analysis artifacts, not generated nested diagnostics.
    for subset in subsets:
        for path in subset.iterdir():
            if path.is_file():
                protected[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    main_meta = json.loads((partial_root / "metadata.json").read_text())
    historical = main_meta.get("source_sha256", {})
    if not historical and (partial_root / "integrity_check.json").is_file():
        integrity = json.loads((partial_root / "integrity_check.json").read_text())
        historical = integrity.get("source_sha256", integrity.get("checked_sha256", {}))
    if not historical:
        raise ValueError("Missing partial RSA source hashes; cannot establish provenance.")
    logical_prefix = f"data/{ANALYSIS_PARENT_DIRNAME}/{run_dir.name}/"
    for relative, expected in historical.items():
        # Historical code hashes document the old calculation, not current code.
        if relative.startswith(logical_prefix):
            path = analysis_root / relative[len(logical_prefix):]
        elif relative.startswith(f"models/abcd_fmri/{run_dir.name}/"):
            path = run_dir / relative.split(f"models/abcd_fmri/{run_dir.name}/", 1)[1]
        else:
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Partial RSA source hash mismatch: {path}")
        protected[str(path)] = actual
    records = []
    for subset in subsets:
        status, rows, arrays = inspect_partial_rsa(analysis_root, subset, geometry)
        out = output_run_root / subset.relative_to(analysis_root) / "diagnostics"
        out.mkdir(parents=True, exist_ok=True)
        status["subset"] = str(subset.relative_to(partial_root))
        status["run"] = run_dir.name
        status["outputs"] = ["local_rsa_status.json"]
        if status["available"]:
            plot_beta_distributions(out / "local_rsa_beta_distributions.png",
                                    f"{analysis_root.name} / {status['subset']}\nSingle-repeat split-loop surrogate",
                                    rows, arrays, status_label=PARTIAL_RSA_LABEL)
            write_csv(out / "local_rsa_beta_summary.csv", rows)
            np.savez_compressed(out / "local_rsa_component_betas.npz", **arrays,
                                status=np.asarray(PARTIAL_RSA_LABEL), reference_pipeline_eligible=np.asarray(False))
            status["outputs"] += ["local_rsa_beta_distributions.png", "local_rsa_beta_summary.csv", "local_rsa_component_betas.npz"]
        else:
            fig, ax = plt.subplots(figsize=(10, 3.5), constrained_layout=True)
            ax.axis("off")
            ax.set_title(PARTIAL_RSA_LABEL + "\nCan this partial design identify quarter-specific RSA maps?", fontsize=12)
            ax.text(.03, .65, f"No: design rank {status['design_rank']}/{status['design_columns']}.\n"
                    "Beta distributions, components, COMs and positivity are not estimable.\n"
                    "No zero maps, substitute coefficients or relaxed criteria are used.", transform=ax.transAxes, va="top")
            fig.savefig(out / "local_rsa_unavailable.png", dpi=140)
            plt.close(fig)
            status["outputs"].append("local_rsa_unavailable.png")
        write_json(out / "local_rsa_status.json", status)
        records.append(status)
    unchanged = all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected for path, expected in protected.items())
    if not unchanged:
        raise RuntimeError("An input changed while rendering partial RSA diagnostics.")
    for subset, status in zip(subsets, records):
        out = output_run_root / subset.relative_to(analysis_root) / "diagnostics"
        write_json(out / "integrity_check.json", {"status": PARTIAL_RSA_LABEL, "all_inputs_unchanged": True,
                                                  "checked_file_count": len(protected), "checked_sha256": protected})
        status["outputs"].append("integrity_check.json")
        write_json(out / "local_rsa_status.json", status)
    return records


# --------------------------------------------------------------------------- #
# Recurrent communities: exploratory, explicitly distance-controlled
# --------------------------------------------------------------------------- #
def recurrent_affinity(weight: np.ndarray) -> np.ndarray:
    """Undirected strength graph; sign/direction remain visible in the W plot."""
    matrix = np.asarray(weight, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix)):
        raise ValueError("Recurrent weights must be a finite square matrix.")
    affinity = (np.abs(matrix) + np.abs(matrix.T)) / 2.0
    np.fill_diagonal(affinity, 0.0)
    return affinity


def distance_conditioned_affinity(
    affinity: np.ndarray, distance_mm: np.ndarray, bin_width_mm: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Subtract empirical mean strength at each distance, excluding self-edges."""
    affinity = np.asarray(affinity, dtype=float)
    distance_mm = np.asarray(distance_mm, dtype=float)
    if affinity.shape != distance_mm.shape or bin_width_mm <= 0:
        raise ValueError("Distance and affinity shapes must agree; bins must be positive.")
    pair = np.triu_indices(len(affinity), k=1)
    bins = np.floor(distance_mm[pair] / bin_width_mm).astype(int)
    expected = np.zeros_like(affinity)
    for group in np.unique(bins):
        select = bins == group
        expected[pair[0][select], pair[1][select]] = np.mean(affinity[pair][select])
    expected += expected.T
    return affinity - expected, bins, pair


def spectral_community_partition(
    modularity_matrix: np.ndarray, normalizer: float, *, max_groups: int = 8,
) -> tuple[np.ndarray, float]:
    """Greedy recursive leading-eigenvector splits; number of groups is not four.

    Each split must increase the within-group modularity score. The same
    heuristic and maximum of eight groups are refitted for every null graph.
    This is a screening partition, not an assertion of a unique true community.
    """
    from scipy.linalg import eigh

    matrix = np.asarray(modularity_matrix, dtype=float)
    n = len(matrix)
    labels = np.zeros(n, dtype=int)
    if normalizer <= 0 or n < 4:
        return labels, 0.0
    groups = [np.arange(n)]
    min_size = max(2, n // 120)
    candidates: dict[tuple[int, ...], tuple[float, np.ndarray] | None] = {}
    while len(groups) < min(max_groups, n // min_size):
        best_gain, best_index, best_signs = 0.0, None, None
        for index, nodes in enumerate(groups):
            key = tuple(nodes)
            if key not in candidates:
                candidate = None
                if len(nodes) >= 2 * min_size:
                    sub = matrix[np.ix_(nodes, nodes)]
                    corrected = sub - np.diag(sub.sum(axis=1))
                    eigenvalue, vector = eigh(corrected, subset_by_index=[len(nodes) - 1, len(nodes) - 1])
                    signs = vector[:, 0] >= 0
                    if eigenvalue[0] > 0 and min(np.sum(signs), np.sum(~signs)) >= min_size:
                        # Splitting removes both orientations of the cross-group edges.
                        gain = -2.0 * float(sub[np.ix_(signs, ~signs)].sum()) / normalizer
                        if gain > 1e-12:
                            candidate = (gain, signs)
                candidates[key] = candidate
            candidate = candidates[key]
            if candidate is not None and candidate[0] > best_gain:
                best_gain, best_index, best_signs = candidate[0], index, candidate[1]
        if best_index is None:
            break
        nodes = groups.pop(best_index)
        groups.extend([nodes[best_signs], nodes[~best_signs]])
    for index, nodes in enumerate(groups):
        labels[nodes] = index
    same = labels[:, None] == labels[None, :]
    return labels, float(matrix[same].sum() / normalizer)


def recurrent_community_statistics(
    weight: np.ndarray, distance_mm: np.ndarray, *, n_null: int = 39, seed: int = 1701,
    bin_width_mm: float = 0.5,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Distance-bin conditional randomization with partition refitting.

    Nulls permute undirected pair strengths within 0.5-mm geodesic bins. They
    preserve the empirical distance/strength distribution but NOT each node's
    degree. Thus excess structure may include strength heterogeneity; neither a
    positive p-value nor a module assignment establishes a functional circuit.
    """
    if n_null < 1:
        raise ValueError("At least one null refit is required.")
    affinity = recurrent_affinity(weight)
    strength = affinity.sum(axis=1)
    normalizer = float(strength.sum())
    conventional = affinity - np.outer(strength, strength) / max(normalizer, 1e-300)
    ordinary_labels, ordinary_score = spectral_community_partition(conventional, normalizer)
    residual, bins, pair = distance_conditioned_affinity(affinity, distance_mm, bin_width_mm)
    labels, observed = spectral_community_partition(residual, normalizer)
    rng = np.random.default_rng(seed)
    null_scores = np.zeros(n_null, dtype=float)
    pair_residuals = residual[pair]
    indices_by_bin = [np.flatnonzero(bins == group) for group in np.unique(bins)]
    for repeat in range(n_null):
        shuffled = pair_residuals.copy()
        for indices in indices_by_bin:
            shuffled[indices] = rng.permutation(shuffled[indices])
        null_residual = np.zeros_like(residual)
        null_residual[pair] = shuffled
        null_residual += null_residual.T
        _, null_scores[repeat] = spectral_community_partition(null_residual, normalizer)
    # Conservative tolerance prevents declaring numerical residue a discovery.
    p_value = float((1 + np.sum(null_scores >= observed - 1e-12)) / (n_null + 1))
    record = {
        "affinity_definition": "(abs(W_eff) + abs(W_eff.T))/2; diagonal excluded; no sign/direction",
        "partition_method": "recursive leading-eigenvector positive-gain splits; maximum 8 groups, not fixed 4",
        "conventional_modularity": ordinary_score,
        "conventional_module_count": int(len(np.unique(ordinary_labels))),
        "distance_excess_score": observed,
        "distance_excess_module_count": int(len(np.unique(labels))),
        "distance_bin_mm": float(bin_width_mm),
        "distance_null_refits": int(n_null),
        "distance_null_seed": int(seed),
        "distance_null_mean": float(np.mean(null_scores)),
        "distance_null_sd": float(np.std(null_scores)),
        "distance_null_p_uncorrected": p_value,
        "distance_null_p_resolution": 1.0 / (n_null + 1),
        "caveat": "Exploratory, not multiple-model corrected. Distance control is approximate within 0.5-mm bins. Null preserves bin-wise strength distributions, not node degrees; excess can include degree heterogeneity or within-bin distance effects. Modules are undirected strength groups, not demonstrated causal or lag-sequence circuits.",
    }
    arrays = {
        "conventional_module": ordinary_labels,
        "distance_excess_module": labels,
        "distance_residual_affinity": residual,
        "distance_null_scores": null_scores,
    }
    return record, arrays


def module_lag_enrichment(lag_map: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fraction of nonnegative map mass / fraction of units, separately per lag."""
    values = np.asarray(lag_map, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if values.ndim != 2 or values.shape[1] != len(labels):
        raise ValueError("Lag maps must have shape (horizons, recurrent units).")
    values = np.where(np.isfinite(values), np.maximum(values, 0.0), 0.0)
    total = values.sum(axis=1)
    result = np.full((len(np.unique(labels)), len(values)), np.nan)
    for row, label in enumerate(np.unique(labels)):
        nodes = labels == label
        np.divide(values[:, nodes].sum(axis=1), total * nodes.mean(), out=result[row], where=total > 0)
    return result


def diagnose_weight_communities(
    out_dir: Path, run_name: str, weight: np.ndarray, distance_mm: np.ndarray,
    surface_z: np.ndarray, lag_maps: Mapping[str, np.ndarray] | None = None,
    *, n_null: int = 39, seed: int = 1701,
    cached: tuple[dict, dict] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Plot W first, then exploratory modules and separate per-quantity lag maps."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    surface_z = np.asarray(surface_z, dtype=float)
    order_z = np.argsort(surface_z, kind="stable")
    limit = max(float(np.quantile(np.abs(weight), 0.995)), np.finfo(float).eps)
    fig, ax = plt.subplots(figsize=(8.4, 7.1), constrained_layout=True)
    im = ax.imshow(weight[np.ix_(order_z, order_z)], cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set(xlabel="Source unit (ascending surface z: ventral → dorsal)", ylabel="Destination unit (ascending surface z: ventral → dorsal)", title=f"Does recurrent connectivity show spatial or block structure?\n{run_name}\nSigned effective recurrent matrix (colour clipped at |W| p99.5)")
    fig.colorbar(im, ax=ax, label="Signed W_eff[destination, source]", extend="both")
    fig.savefig(out_dir / "recurrent_weight_matrix.png", dpi=160)
    plt.close(fig)
    written.append("recurrent_weight_matrix.png")

    record, arrays = recurrent_community_statistics(weight, distance_mm, n_null=n_null, seed=seed) if cached is None else cached
    for name in ("conventional_module", "distance_excess_module"):
        old_labels = arrays[name]
        by_z = sorted(np.unique(old_labels), key=lambda label: float(np.mean(surface_z[old_labels == label])))
        arrays[name] = np.asarray([by_z.index(label) for label in old_labels], dtype=int)
    labels = arrays["distance_excess_module"]
    record["distance_excess_module_sizes"] = np.bincount(labels).tolist()
    record["distance_excess_module_mean_z"] = [float(np.mean(surface_z[labels == label])) for label in np.unique(labels)]
    record["distance_excess_module_sd_z"] = [float(np.std(surface_z[labels == label])) for label in np.unique(labels)]
    record["module_lag_preferences"] = {}
    for name, graph in (("conventional", recurrent_affinity(weight)), ("distance_excess", arrays["distance_residual_affinity"])):
        module_labels = arrays[f"{name}_module"]
        order = np.lexsort((surface_z, module_labels))
        fig, ax = plt.subplots(figsize=(8.4, 7.1), constrained_layout=True)
        if name == "conventional":
            im = ax.imshow(graph[np.ix_(order, order)], cmap="viridis", interpolation="nearest")
            colour_label = "Symmetric mean |W_eff| (self-edges excluded)"
        else:
            bound = max(float(np.quantile(np.abs(graph), 0.995)), np.finfo(float).eps)
            im = ax.imshow(graph[np.ix_(order, order)], cmap="RdBu_r", vmin=-bound, vmax=bound, interpolation="nearest")
            colour_label = "Affinity minus mean at matched distance (p99.5 colour clipping)"
        for boundary in np.cumsum(np.bincount(module_labels))[:-1]:
            ax.axhline(boundary - 0.5, color="k", lw=0.7)
            ax.axvline(boundary - 0.5, color="k", lw=0.7)
        question = "Is community structure more than anatomical proximity?" if name == "distance_excess" else "Does recurrent connectivity contain strength communities?"
        ax.set(xlabel="Unit sorted by discovered module, then surface z", ylabel="Unit sorted by discovered module, then surface z", title=f"{question}\n{run_name}\n{name.replace('_', ' ').title()} communities; exploratory")
        fig.colorbar(im, ax=ax, label=colour_label)
        filename = f"recurrent_communities_{name}.png"
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        written.append(filename)

    for quantity, lag_map in (lag_maps or {}).items():
        # Negative held-out Raw effects indicate degradation, not lag encoding.
        if "negative" in quantity:
            continue
        enrichment = module_lag_enrichment(lag_map, labels)
        arrays[f"{quantity}_module_enrichment"] = enrichment
        preferred = [int(np.nanargmax(row)) if np.any(np.isfinite(row)) else None for row in enrichment]
        record["module_lag_preferences"][quantity] = {
            "preferred_horizon": preferred,
            "enrichment": enrichment.tolist(),
            "interpretation": "Descriptive concentration of nonnegative map mass, relative to module size. Not unique information, causal contribution, or proof of sequential transport.",
        }
        fig, ax = plt.subplots(figsize=(9.3, max(3.7, 2.2 + 0.47 * len(enrichment))), constrained_layout=True)
        log_enrichment = np.log2(np.maximum(enrichment, 1e-4))
        im = ax.imshow(log_enrichment, cmap="RdBu_r", vmin=-2.0, vmax=2.0, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(enrichment.shape[1]), [f"h{h}" for h in range(enrichment.shape[1])])
        ax.set_yticks(np.arange(len(enrichment)), [f"M{i}: n={np.sum(labels == i)}, z̄={np.mean(surface_z[labels == i]):.1f}" for i in range(len(enrichment))])
        ax.set(xlabel="Normalized future horizon (not physical movement lag)", ylabel="Distance-excess strength module (sorted by mean z)", title=f"Do recurrent modules preferentially encode different lags?\n{run_name}\n{quantity.replace('_', ' ')}: descriptive module allocation\nNaN/blank = no positive map mass; preference is not a transport test")
        fig.colorbar(im, ax=ax, label="log₂(map-mass fraction / unit fraction); 0 = uniform", extend="both")
        filename = f"recurrent_module_lags_{quantity}.png"
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        written.append(filename)
    np.savez_compressed(out_dir / "recurrent_communities.npz", **arrays)
    write_json(out_dir / "recurrent_communities.json", record)
    written += ["recurrent_communities.npz", "recurrent_communities.json"]
    return record, written


# --------------------------------------------------------------------------- #
# Saved population content (new diagnostics, never a frozen-analysis replacement)
# --------------------------------------------------------------------------- #
def _population_residual_patterns(data: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Partial future-location/activity cross-covariance, retaining class identity.

    Both sides are projected off the *existing* Raw nuisance column space.
    This is a descriptive within-repeat encoding diagnostic, not a new decoder,
    held-out prediction score, or estimate of unique information.  Per-unit
    standardization and equal block weights stop firing scale/block length from
    setting the population geometry.  The frozen Raw estimator is not rerun.
    """
    from scripts.ABCD_task.analyse_abcd_normalized_raw import (
        fit_nuisance_encoder, transform_nuisance_design, weighted_lstsq,
    )

    activity = np.asarray(data["rs"], dtype=np.float64)
    future = np.asarray(data["future_locations"], dtype=np.int64)
    weights = np.asarray(data["sample_weight"], dtype=np.float64)
    weights = weights / weights.sum()
    center = weights @ activity
    scale = np.sqrt(weights @ ((activity - center) ** 2))
    standardized = np.divide(activity - center, scale, out=np.zeros_like(activity), where=scale > 1e-10)
    encoder = fit_nuisance_encoder(data, n_locations=9, n_positions=12)
    design, _ = transform_nuisance_design(data, encoder)
    labels = (future[:, :, None] == np.arange(9)[None, None, :]).astype(float)
    targets = np.concatenate((standardized, labels.reshape(len(labels), -1)), axis=1)
    coefficients, _, _ = weighted_lstsq(design, targets, weights)
    residual = targets - design @ coefficients
    firing_residual = residual[:, :activity.shape[1]]
    label_residual = residual[:, activity.shape[1]:].reshape(labels.shape)
    # h0 is an exact duplicate of the current-location nuisance.  Numerical
    # roundoff must not turn its zero pattern into a normalized direction.
    if np.max(np.abs(label_residual[:, 0])) > 1e-8:
        raise ValueError("Population content h0 was not removed by current-location control.")
    label_residual[:, 0] = 0.0
    patterns = np.einsum("nhc,nu,n->hcu", label_residual, firing_residual, weights, optimize=True)
    # Class centering preserves physical-location identity but removes the
    # softmax/common-class gauge; no absolute values/class norms are taken.
    patterns -= patterns.mean(axis=1, keepdims=True)
    task_features = (label_residual * np.sqrt(weights)[:, None, None]).transpose(1, 0, 2)
    return patterns, task_features.reshape(12, -1)


def _population_unit_patterns(patterns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(patterns, dtype=float).reshape(len(patterns), -1)
    norms = np.linalg.norm(values, axis=1)
    values = np.divide(values, norms[:, None], out=np.zeros_like(values), where=norms[:, None] > 1e-10)
    return values, norms


def _population_cross_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Cross-repeat dot-product distance; negative estimates are retained."""
    delta_first = first[:, None] - first[None, :]
    delta_second = second[:, None] - second[None, :]
    return np.einsum("ijk,ijk->ij", delta_first, delta_second)


def _population_rank_correlation(first: np.ndarray, second: np.ndarray, controls: Sequence[np.ndarray] = ()) -> float:
    from scipy.stats import rankdata

    first, second = np.asarray(first), np.asarray(second)
    finite = np.isfinite(first) & np.isfinite(second)
    for value in controls:
        finite &= np.isfinite(value)
    if finite.sum() < len(controls) + 3:
        return float("nan")
    left, right = rankdata(first[finite]), rankdata(second[finite])
    if controls:
        design = np.column_stack([np.ones(finite.sum())] + [rankdata(np.asarray(value)[finite]) for value in controls])
        left = left - design @ np.linalg.lstsq(design, left, rcond=None)[0]
        right = right - design @ np.linalg.lstsq(design, right, rcond=None)[0]
    if np.std(left) < 1e-10 or np.std(right) < 1e-10:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _population_order_metrics(distance: np.ndarray, task_distance: np.ndarray, positions: np.ndarray, period: int) -> dict[str, float]:
    triangle = np.triu_indices(len(positions), 1)
    linear = np.abs(positions[:, None] - positions[None, :])[triangle]
    circular = np.minimum(linear, period - linear)
    observed, task = distance[triangle], task_distance[triangle]
    return {
        "linear_order_rho": _population_rank_correlation(observed, linear),
        "circular_order_rho": _population_rank_correlation(observed, circular),
        "task_label_geometry_rho": _population_rank_correlation(observed, task),
        "circular_partial_rho_controlling_task_labels": _population_rank_correlation(observed, circular, [task]),
        "linear_partial_rho_controlling_task_labels": _population_rank_correlation(observed, linear, [task]),
        "linear_partial_rho_controlling_task_labels_and_circularity": _population_rank_correlation(observed, linear, [task, circular]),
    }


def diagnose_population_content(analysis_root: Path, out_dir: Path, run_name: str) -> tuple[dict[str, Any], list[str]]:
    """Read saved trials only; distinguish signed content codes from norm maps.

    A reproducible ordered trajectory of content-code axes is compatible with
    distributed future representations.  It does NOT demonstrate simultaneous
    independent future slots or content shifting inward after reward: task
    cyclicity and mixed-selective current-state codes can also generate it.
    """
    from scipy.spatial.distance import pdist, squareform
    from scripts.ABCD_task.abcd_analysis_common import load_normalized_navigation

    paths = [analysis_root / "trial_collection" / f"repeat_{repeat:02d}" / "normalized_navigation.npz" for repeat in (1, 2)]
    if not all(path.is_file() for path in paths):
        return {"status": "unavailable", "reason": "Two complete saved normalized repeats are required; no collection is rerun or gate relaxed."}, []
    pairs = [_population_residual_patterns(load_normalized_navigation(path)) for path in paths]
    raw_patterns = np.stack([pair[0] for pair in pairs])
    task_features = [pair[1] for pair in pairs]
    patterns, amplitudes = zip(*[_population_unit_patterns(value) for value in raw_patterns])
    patterns = np.asarray(patterns)
    reliability = np.sum(patterns[0] * patterns[1], axis=1)
    reliability[0] = np.nan
    distance = _population_cross_distance(*patterns)
    task_distance = np.mean([squareform(pdist(value, metric="sqeuclidean")) for value in task_features], axis=0)
    quarter_raw = raw_patterns.reshape(2, 4, 3, 9, -1).mean(axis=2)
    quarter_patterns = np.stack([_population_unit_patterns(value)[0] for value in quarter_raw])
    quarter_distance = _population_cross_distance(*quarter_patterns)
    quarter_task_distance = np.mean([
        squareform(pdist(value.reshape(4, 3, -1).mean(axis=1), metric="sqeuclidean"))
        for value in task_features
    ], axis=0)
    metrics = _population_order_metrics(distance[1:, 1:], task_distance[1:, 1:], np.arange(1, 12), 12)
    quarter_metrics = _population_order_metrics(quarter_distance, quarter_task_distance, np.arange(4), 4)
    record = {
        "status": "complete", "horizons_used_for_ordering": list(range(1, 12)),
        "h0_note": "Exactly zero after current-location nuisance control; excluded from 12-horizon ordering statistics, retained in the defined q0 average.",
        "definition": "Class-centred nine-location partial cross-covariance patterns of standardized firing after projection of firing AND future labels off the frozen Raw nuisance column space; each horizon pattern L2-normalized; cross-repeat dot-product distances.",
        "nuisances": "current location, current/next action, normalized position, loop, repeat, instruction direction, execution relation, configuration assignments (unchanged Raw design)",
        "repeat_pattern_cosine": reliability.tolist(),
        "mean_future_repeat_pattern_cosine": float(np.nanmean(reliability[1:])),
        "quarter_repeat_pattern_cosine": np.sum(quarter_patterns[0] * quarter_patterns[1], axis=1).tolist(),
        "horizon_order": metrics, "quarter_order": quarter_metrics,
        "quarter_inference_note": "Four quarters provide only six non-independent pairwise distances. Adjusted quarter correlations are descriptive and can be extreme after fitting controls; they must not be treated as evidence stronger than the unadjusted geometry or as a significance test.",
        "inference_limit": "Exploratory geometry, not a held-out decoder score or statistical proof of a conveyor. Repeat agreement is neural-noise repeatability, not independent model replication. Task-label and circularity controls are descriptive, do not remove every possible task confound. No direct reward-triggered content transfer, independent simultaneous slots, or causal transport is tested.",
        "conveyor_proven": False,
        "source_paths": [str(path) for path in paths],
    }
    files = ["population_content_patterns.npz", "population_content_trajectory.png", "population_content_distance.png", "population_content_summary.json"]
    np.savez_compressed(out_dir / files[0], partial_content_patterns=raw_patterns,
                        unit_length_patterns=patterns, pattern_amplitudes=np.asarray(amplitudes),
                        cross_repeat_distance=distance, task_label_distance=task_distance,
                        quarter_cross_repeat_distance=quarter_distance,
                        quarter_task_label_distance=quarter_task_distance,
                        repeat_pattern_cosine=reliability)
    plot_population_content(out_dir, run_name, record, patterns, quarter_patterns, distance)
    write_json(out_dir / files[3], record)
    return record, files


def plot_population_content(out_dir: Path, run_name: str, record: dict,
                            patterns: np.ndarray, quarter_patterns: np.ndarray,
                            distance: np.ndarray) -> None:
    """Render existing content-code results, without re-estimating patterns."""
    metrics, quarter_metrics = record["horizon_order"], record["quarter_order"]
    # Fit the visualization on non-null future horizons only.  Axes are neural
    # pattern PCs, not cortical coordinates, and no axis sign is chosen by lag.
    mean_patterns = patterns.mean(axis=0)
    center = mean_patterns[1:].mean(axis=0)
    _, singular, basis = np.linalg.svd(mean_patterns[1:] - center, full_matrices=False)
    coordinates = (mean_patterns - center) @ basis[:2].T
    quarter_coordinates = (quarter_patterns.mean(axis=0) - center) @ basis[:2].T
    variance = singular[:2] ** 2 / max(float(np.sum(singular ** 2)), 1e-30)
    figure, ax = plt.subplots(figsize=(9.2, 7.0), constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0, 1, 12))
    ax.plot(coordinates[1:, 0], coordinates[1:, 1], color="0.65", linewidth=1, zorder=1)
    ax.scatter(coordinates[1:, 0], coordinates[1:, 1], c=colors[1:], s=65, zorder=3)
    for horizon in range(1, 12):
        ax.annotate(f"h{horizon}", coordinates[horizon], xytext=(4, 4 + 3 * (horizon % 2)), textcoords="offset points", fontsize=9)
    ax.plot(quarter_coordinates[:, 0], quarter_coordinates[:, 1], "s--", color="darkorange", markersize=7, label="q0–q3 pooled content codes")
    for quarter in range(4):
        ax.annotate(f"q{quarter}", quarter_coordinates[quarter], xytext=(5, -14), textcoords="offset points", color="darkorange", weight="bold")
    ax.set(xlabel=f"Population content-pattern PC1 ({100 * variance[0]:.1f}% variance)",
           ylabel=f"Population content-pattern PC2 ({100 * variance[1]:.1f}% variance)",
           title=f"Do future-content codes form an ordered population trajectory?\n{run_name}\nSigned future-location codes — not anatomical space\nQuarter order ρ={quarter_metrics['linear_order_rho']:+.2f}; future repeat cosine={record['mean_future_repeat_pattern_cosine']:.2f}")
    ax.legend(fontsize=9)
    ax.margins(y=.18)
    ax.text(0.02, 0.02, "Lines connect prescribed lags; they do not prove transport.\nh0 is the exact current-location nuisance null, omitted from PCA fit.", transform=ax.transAxes, fontsize=8, va="bottom", bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
    figure.savefig(out_dir / "population_content_trajectory.png", dpi=140)
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(7.6, 6.6), constrained_layout=True)
    limit = max(float(np.max(np.abs(distance[1:, 1:]))), 1e-8)
    image = ax.imshow(distance[1:, 1:], cmap="coolwarm", vmin=-limit, vmax=limit, origin="lower")
    ax.set(xticks=np.arange(11), yticks=np.arange(11), xticklabels=[f"h{i}" for i in range(1, 12)], yticklabels=[f"h{i}" for i in range(1, 12)],
           xlabel="Normalized future horizon — signed content-code axis", ylabel="Normalized future horizon — signed content-code axis",
           title=f"Are nearby future lags represented by similar content codes?\n{run_name}\nCross-repeat population content-pattern distances\nLinear ρ={metrics['linear_order_rho']:+.2f}; circular ρ={metrics['circular_order_rho']:+.2f}")
    figure.colorbar(image, ax=ax, label="Cross-repeat dot-product distance (negative estimates retained)")
    figure.savefig(out_dir / "population_content_distance.png", dpi=140)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Lag contribution profiles and full anatomical distributions
# --------------------------------------------------------------------------- #
def _safe_rho(x: np.ndarray, y: np.ndarray) -> float:
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or np.ptp(x[good]) < 1e-14 or np.ptp(y[good]) < 1e-14:
        return float("nan")
    return float(spearmanr(x[good], y[good]).statistic)


def lag_profile_geometry(maps: np.ndarray, *, seed: int = 1931) -> tuple[dict, dict]:
    """Ordering of unit contribution profiles, NOT a test of transported content.

    L2-normalize each lag so global decoding/encoding strength cannot alone
    make a trajectory. PCA is descriptive; ordering is scored in the original
    unit space. A lag-label null is only a conditional exploratory screen:
    correlated task labels and repeated midpoint samples are NOT removed.
    """
    maps = np.nan_to_num(np.asarray(maps, dtype=float))
    norm = np.linalg.norm(maps, axis=1)
    valid = norm > 1e-14
    normalized = maps / np.maximum(norm[:, None], 1e-14)
    centered = normalized[valid] - normalized[valid].mean(axis=0) if valid.any() else maps[:0]
    coords = np.full((len(maps), 2), np.nan)
    variance = np.zeros(2)
    if len(centered) >= 2 and np.linalg.norm(centered) > 1e-14:
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        dims = min(2, len(s))
        coords[valid, :dims] = u[:, :dims] * s[:dims]
        variance[:dims] = s[:dims] ** 2 / (s ** 2).sum()
    elif valid.any():
        coords[valid] = 0
    distance = np.linalg.norm(normalized[:, None] - normalized[None, :], axis=2)
    horizons = np.flatnonzero(valid)
    i, j = np.triu_indices(len(horizons), 1)
    observed = distance[np.ix_(horizons, horizons)][i, j]
    separation = np.abs(horizons[i] - horizons[j])
    circular = np.minimum(separation, 12 - separation)
    linear_rho = _safe_rho(observed, separation)
    circular_rho = _safe_rho(observed, circular)
    null = []
    if np.isfinite(linear_rho):
        rng = np.random.default_rng(seed)
        for _ in range(999):
            shuffled = rng.permutation(horizons)
            null.append(_safe_rho(observed, np.abs(shuffled[i] - shuffled[j])))
    p = (1 + np.sum(np.asarray(null) >= linear_rho)) / (1 + len(null)) if null else np.nan
    quarters = maps.reshape(4, 3, -1).mean(axis=1)
    qnorm = np.linalg.norm(quarters, axis=1)
    qvalid = qnorm > 1e-14
    quarters = quarters / np.maximum(qnorm[:, None], 1e-14)
    qdistance = np.linalg.norm(quarters[:, None] - quarters[None, :], axis=2)
    qdistance[~qvalid, :] = np.nan
    qdistance[:, ~qvalid] = np.nan
    qi, qj = np.triu_indices(4, 1)
    delta = quarters[3] - quarters[0]
    denom = float(delta @ delta)
    projection = ((quarters - quarters[0]) @ delta / denom) if denom > 1e-14 and qvalid.all() else np.full(4, np.nan)
    record = {
        "interpretation": "Unit-contribution profile geometry, not class-specific content geometry or proof of a dynamic conveyor.",
        "valid_horizons": horizons.tolist(), "linear_lag_distance_rho": linear_rho,
        "circular_lag_distance_rho": circular_rho,
        "lag_label_permutation_p_exploratory": float(p),
        "null_limitation": "Lag-label exchangeability is not guaranteed by this cyclic task; no task-correlation correction. Not confirmatory evidence.",
        "quarter_valid": qvalid.tolist(),
        "quarter_distance_rho": _safe_rho(qdistance[qi, qj], np.abs(qi-qj)) if qvalid.all() else np.nan,
        "quarter_endpoint_projection": projection.tolist(),
        "quarter_projection_ordered": bool(np.all(np.isfinite(projection)) and np.all(np.diff(projection) > 0)),
        "pca_explained_fraction": variance.tolist(),
    }
    return record, {"pca": coords, "distance": distance, "quarter_distance": qdistance, "normalized_maps": normalized}


def spatial_distributions(maps: np.ndarray, z: np.ndarray, anchor: np.ndarray) -> tuple[dict, dict]:
    """Nonnegative mass distributions; never turn an empty map into a density."""
    maps = np.maximum(np.nan_to_num(np.asarray(maps, float)), 0)
    if len(maps) not in (4, 12):
        raise ValueError("Expected four quarters or twelve normalized horizons.")
    mass = maps.sum(axis=1)
    valid = mass > 1e-14
    weights = maps / np.maximum(mass[:, None], 1e-14)
    grid = np.linspace(z.min() - 4 * Z_BANDWIDTH_MM, z.max() + 4 * Z_BANDWIDTH_MM, 401)
    kernel = np.exp(-0.5 * ((grid[:, None] - z[None]) / Z_BANDWIDTH_MM) ** 2)
    kernel /= np.trapz(kernel, grid, axis=0)
    densities = weights @ kernel.T
    mean = weights @ z
    sd = np.sqrt(np.maximum(weights @ (z*z) - mean*mean, 0))
    anchor_com = weights @ anchor
    for values in (mean, sd, anchor_com):
        values[~valid] = np.nan
    order = np.argsort(z)
    quantiles = np.full((len(maps), 2), np.nan)
    for h in np.flatnonzero(valid):
        cumulative = np.cumsum(weights[h, order])
        quantiles[h] = [z[order[min(np.searchsorted(cumulative, q), len(z)-1)]] for q in (.1, .9)]
    overlap = np.trapz(np.minimum(densities[:, None, :], densities[None, :, :]), grid, axis=2)
    unit_overlap = np.minimum(weights[:, None], weights[None, :]).sum(axis=2)
    overlap[~valid, :] = np.nan
    overlap[:, ~valid] = np.nan
    unit_overlap[~valid, :] = np.nan
    unit_overlap[:, ~valid] = np.nan
    qmaps = maps.reshape(4, 3, -1).mean(axis=1) if len(maps) == 12 else maps
    qmass = qmaps.sum(axis=1)
    qweights = qmaps / np.maximum(qmass[:, None], 1e-14)
    qz, qa = qweights @ z, qweights @ anchor
    qz[qmass <= 1e-14] = np.nan
    qa[qmass <= 1e-14] = np.nan
    upper = np.triu_indices(len(maps), 1)
    record = {
        "density_definition": "Nonnegative contribution mass over unit surface-z; fixed Gaussian bandwidth 2.5 mm. Not a distribution of raw firing or an uncertainty interval.",
        "mass": mass.tolist(), "surface_z_com_mm": mean.tolist(),
        "surface_z_sd_mm": sd.tolist(), "surface_z_q10_q90_mm": quantiles.tolist(),
        "anchor_distance_com_mm": anchor_com.tolist(),
        "quarter_surface_z_com_mm": qz.tolist(), "quarter_anchor_distance_com_mm": qa.tolist(),
        "quarter_z_strictly_increasing": bool(np.all(np.diff(qz) > 0)),
        "quarter_anchor_strictly_increasing": bool(np.all(np.diff(qa) > 0)),
        "median_z_overlap": float(np.nanmedian(overlap[upper])) if valid.sum() >= 2 else np.nan,
        "median_unit_overlap": float(np.nanmedian(unit_overlap[upper])) if valid.sum() >= 2 else np.nan,
        "median_z_sd_mm": float(np.nanmedian(sd)) if valid.any() else np.nan,
        "z_bandwidth_mm": Z_BANDWIDTH_MM,
    }
    return record, {"z_grid": grid, "density": densities, "z_overlap": overlap,
                    "unit_overlap": unit_overlap, "unit_mass": weights}


def plot_lag_profile(path: Path, run_name: str, label: str, stats: dict, arrays: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    xy = arrays["pca"]
    good = np.isfinite(xy).all(axis=1)
    ax.plot(xy[good, 0], xy[good, 1], color="0.65", lw=1, zorder=1)
    for h in np.flatnonzero(good):
        ax.scatter(*xy[h], color=f"C{h//3}", s=65)
        ax.annotate(f"h{h}", xy[h], xytext=(5, 5), textcoords="offset points", fontsize=9)
    var = stats["pca_explained_fraction"]
    ax.set_xlabel(f"Population contribution-profile PC1 ({100*var[0]:.1f}% of lag variation; arbitrary sign)")
    ax.set_ylabel(f"Population contribution-profile PC2 ({100*var[1]:.1f}%; arbitrary sign)")
    ax.set_title(f"Do lags form an ordered trajectory in contribution-profile space?\n{short_run_label(run_name)}\n{label}", fontsize=10)
    ax.text(.01, .01, f"Original-space distance vs lag: linear ρ={stats['linear_lag_distance_rho']:.2f}; "
            f"circular ρ={stats['circular_lag_distance_rho']:.2f}\n"
            "Colours: q0 blue, q1 orange, q2 green, q3 red. Lines connect lag labels only.\n"
            "Not anatomical axes; not a neural time trajectory or proof of transported content.",
            transform=ax.transAxes, fontsize=8, va="bottom", bbox={"facecolor":"white", "alpha":.85})
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_z_ridges(path: Path, run_name: str, label: str, stats: dict, arrays: dict,
                  z: np.ndarray) -> None:
    """Keep the original callable, now render vertical weighted violins + dots.

    Every dot is a unit at its actual surface-z. Area scales with its map mass;
    zero contributors are faint grey. Fixed, deterministic horizontal jitter is
    visual only. Violin and COM use exactly the same nonnegative unit weights.
    """
    fig, ax = plt.subplots(figsize=(11, 7.5), constrained_layout=True)
    grid, densities = arrays["z_grid"], arrays["density"]
    n_lags = len(densities)
    quarters = n_lags == 4
    jitter = np.random.default_rng(1931).uniform(-.24, .24, len(z))
    height = max(float(densities.max()), 1e-14)
    unit_weights = arrays["unit_mass"]
    max_weight = max(float(unit_weights.max()), 1e-14)
    com = np.asarray(stats["surface_z_com_mm"], dtype=float)
    for h, density in enumerate(densities):
        color = f"C{h if quarters else h//3}"
        width = .4 * density / height
        ax.fill_betweenx(grid, h-width, h+width, facecolor=color, edgecolor=color, alpha=.3, linewidth=1)
        positive = unit_weights[h] > 0
        ax.scatter(h+jitter[~positive], z[~positive], s=2, color="0.65", alpha=.15, linewidths=0, zorder=2)
        ax.scatter(h+jitter[positive], z[positive], s=3+35*unit_weights[h, positive]/max_weight,
                   color=color, alpha=.5, linewidths=0, zorder=3)
        if not np.isfinite(com[h]):
            ax.text(h, grid.min()+2, "no mass", rotation=90, ha="center", fontsize=7)
    ax.plot(np.arange(n_lags), com, "D-", color="black", markerfacecolor="white", markeredgewidth=1.8,
            markersize=7, linewidth=2, label="Contribution-weighted COM", zorder=5)
    labels = [f"q{q}\nh{3*q}–{3*q+2}" for q in range(4)] if quarters else [f"h{h}" for h in range(12)]
    ax.set_xticks(np.arange(n_lags), labels)
    ax.set_xlim(-.6, n_lags-.4)
    ax.set_ylabel("Anatomical cortical surface z (mm)\nventral ↓  |  ↑ dorsal  (not human MNI-z)")
    ax.set_xlabel("Four split-DSR quarters (unit maps averaged within each quarter)" if quarters
                  else "Normalized future horizon (12 lags; not physical movement count)")
    ax.set_title(f"Are future lags anatomically ordered along mPFC?\n{short_run_label(run_name)} — {label}\n"
                 f"Dots: units (size ∝ contribution); violin: weighted z-density; black diamonds: COM.\n"
                 f"Median lag-pair z-overlap={stats['median_z_overlap']:.2f}; "
                 f"median spread SD={stats['median_z_sd_mm']:.1f} mm", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", color=".9", linewidth=.5)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def diagnose_lag_maps(analysis_root: Path, out_dir: Path, run_name: str, geometry: dict) -> tuple[dict, list, dict]:
    raw_path, csubs_path = analysis_root / "raw_activity/results.npz", analysis_root / "csubs/results.npz"
    if not raw_path.is_file() or not csubs_path.is_file():
        return {"available": False, "reason": "Full frozen Raw/Csubs outputs unavailable; no partial-block substitution."}, [], {}
    with np.load(raw_path) as data:
        raw = np.asarray(data["partial_r2"], float)
        estimable = np.asarray(data["unit_valid_fold_count"]) > 0
        raw[:, ~estimable] = 0
        maps = {"raw_positive_partial_r2": np.maximum(raw, 0), "raw_negative_partial_r2": np.maximum(-raw, 0)}
        folds = {"raw_positive_partial_r2": np.maximum(data["fold_partial_r2"], 0),
                 "raw_negative_partial_r2": np.maximum(-data["fold_partial_r2"], 0)}
        raw_mean = np.nanmean(raw[:, estimable], axis=1).tolist()
    with np.load(csubs_path) as data:
        for name, field, fold_field in (
            ("csubs_primary_filter", "primary_filter_map", "primary_fold_maps"),
            ("csubs_sensitivity", "estimator_sensitivity_map", "estimator_sensitivity_fold_maps"),
            ("csubs_haufe", "activation_pattern_map", "activation_pattern_fold_maps"),
        ):
            maps[name] = np.asarray(data[field], float)
            folds[name] = np.asarray(data[fold_field], float)
        decoding = {"future_mean_balanced_accuracy": float(data["future_horizon_mean_accuracy"]),
                    "future_mean_null_p": float(data["future_horizon_mean_permutation_p"]),
                    "horizon_balanced_accuracy": data["oof_balanced_accuracy"].tolist()}
    z = np.asarray(geometry["unit_surface_xyz"])[:, 2]
    anchor = np.asarray(geometry["anchor_distance"])
    record = {"available": True, "quantities": {}, "raw_signed_mean_partial_r2": raw_mean, "decoding": decoding}
    written, csv_rows, stored = [], [], {}
    for name, values in maps.items():
        representation, rep_arrays = lag_profile_geometry(values)
        spatial, spatial_arrays = spatial_distributions(values, z, anchor)
        # Shared training bases mean folds are NOT independent inferential replicates.
        profiles = np.nan_to_num(folds[name]).reshape(len(folds[name]), -1)
        fi, fj = np.triu_indices(len(profiles), 1)
        representation["mean_fold_profile_correlation_descriptive"] = float(np.mean([
            _safe_rho(profiles[i], profiles[j]) for i, j in zip(fi, fj)]))
        record["quantities"][name] = {"representation": representation, "anatomy": spatial}
        for h in range(12):
            csv_rows.append({"quantity": name, "horizon": h, "quarter": h//3,
                             "mass": spatial["mass"][h], "surface_z_com_mm": spatial["surface_z_com_mm"][h],
                             "surface_z_sd_mm": spatial["surface_z_sd_mm"][h],
                             "surface_z_q10_mm": spatial["surface_z_q10_q90_mm"][h][0],
                             "surface_z_q90_mm": spatial["surface_z_q10_q90_mm"][h][1],
                             "anchor_distance_com_mm": spatial["anchor_distance_com_mm"][h]})
        plot_lag_profile(out_dir / f"{name}_population_profiles.png", run_name, LAG_QUANTITIES[name], representation, rep_arrays)
        plot_z_ridges(out_dir / f"{name}_z_distributions.png", run_name, LAG_QUANTITIES[name], spatial, spatial_arrays, z)
        quarter_spatial, quarter_arrays = spatial_distributions(values.reshape(4, 3, -1).mean(axis=1), z, anchor)
        record["quantities"][name]["anatomy_4quarters"] = quarter_spatial
        plot_z_ridges(out_dir / f"{name}_z_distributions_4quarters.png", run_name, LAG_QUANTITIES[name], quarter_spatial, quarter_arrays, z)
        written += [f"{name}_population_profiles.png", f"{name}_z_distributions.png", f"{name}_z_distributions_4quarters.png"]
        stored.update({f"{name}_{key}": val for key, val in {**rep_arrays, **spatial_arrays}.items()})
        stored.update({f"{name}_4quarters_{key}": val for key, val in quarter_arrays.items()})
    np.savez_compressed(out_dir / "lag_profile_diagnostics.npz", **stored)
    write_csv(out_dir / "lag_distributions.csv", csv_rows)
    write_json(out_dir / "lag_profile_diagnostics.json", record)
    written += ["lag_profile_diagnostics.npz", "lag_distributions.csv", "lag_profile_diagnostics.json"]
    return record, written, maps


# --------------------------------------------------------------------------- #
# Jensen conveyor analogue (standard figure) and recurrent module roles
# --------------------------------------------------------------------------- #
def diagnose_jensen_conveyor(analysis_root: Path, out_dir: Path, run_name: str) -> tuple[dict[str, Any], list[str], dict[str, np.ndarray] | None]:
    """Draw the standard relative-coding / geometry / strength figure from the Jensen analogue.

    Reuses ``<run>/jensen_conveyor_analogue/`` when present (the cache is the analogue's own output folder);
    otherwise computes it once with ``jensen_conveyor_analogue.compute_run``.  No frozen stage is touched.
    """
    repeats = [analysis_root / "trial_collection" / f"repeat_{i:02d}" / "normalized_navigation.npz" for i in (1, 2)]
    if not all(path.is_file() for path in repeats):
        record = {"status": "unavailable", "reason": "Two complete saved normalized repeats are required; no collection is rerun."}
        write_json(out_dir / "jensen_conveyor_analogue.json", record)
        return record, ["jensen_conveyor_analogue.json"], None
    cache_dir = analysis_root / conveyor_analogue.CACHE_DIRNAME
    cached = conveyor_analogue.load_cached(cache_dir)
    if cached is None:
        full, arrays = conveyor_analogue.compute_run(analysis_root, verbose=False)
        conveyor_analogue.save_run(cache_dir, full, arrays)
        conveyor_analogue.plot_summary(cache_dir, run_name, full, arrays)
        source = "computed by this diagnostic run"
    else:
        full, arrays = cached
        source = "cached analogue output reused"
    conveyor_analogue.render_diagnostic_figure(out_dir / conveyor_analogue.DIAGNOSTIC_FIGURE, run_name, full, arrays)
    A, C = full["A_transfer"], full["C_geometry"]
    record = {
        "status": "complete", "source": source, "cache_dir": str(cache_dir), "verdict": full["verdict"],
        "analogue_note": full.get("analogue_note", ""),
        "relative_accuracy_by_h": A["relative_accuracy_by_h"], "absolute_accuracy_by_h": A["absolute_accuracy_by_h"],
        "current_location_baseline_by_h": A["current_location_baseline_by_h"],
        "relative_fold": A["relative_fold"], "absolute_fold": A["absolute_fold"], "paired_p": A["paired_p"], "n_folds": A["n_folds"],
        "fig4e": full["B_generalisation"], "geometry": {k: v for k, v in C.items() if not k.startswith("mean_similarity_by")},
        "anatomy": full["D_anatomy"], "frozen_csubs": full.get("frozen_csubs"),
    }
    write_json(out_dir / "jensen_conveyor_analogue.json", record)
    return record, [conveyor_analogue.DIAGNOSTIC_FIGURE, "jensen_conveyor_analogue.json"], arrays


def diagnose_module_roles_for_run(
    out_dir: Path, run_name: str, analysis_root: Path, weight: np.ndarray, geometry: Mapping[str, Any],
    communities: Mapping[str, Any], conveyor: Mapping[str, Any], conveyor_arrays: Mapping[str, np.ndarray] | None,
    contribution_maps: Mapping[str, np.ndarray] | None,
) -> tuple[dict[str, Any], list[str]]:
    """Ask what the saved weight modules do; see ``abcd_module_roles`` for the tests and the pattern rule."""
    if conveyor.get("status") != "complete" or conveyor_arrays is None:
        return {"status": "unavailable", "reason": "Requires the Jensen analogue (complete collection)."}, []
    from scripts.ABCD_task.abcd_analysis_common import load_normalized_repeats

    with np.load(out_dir / "recurrent_communities.npz") as source:
        labels = {"conventional_module": source["conventional_module"], "distance_excess_module": source["distance_excess_module"]}
        residual = source["distance_residual_affinity"]
    frozen_map = None if not contribution_maps else contribution_maps.get("csubs_primary_filter")
    record, files = module_roles.diagnose_module_roles(
        out_dir, run_name, weight=weight, distance_mm=np.asarray(geometry["geodesic_distance"]),
        surface_z=np.asarray(geometry["unit_surface_xyz"])[:, 2], anchor_distance_mm=np.asarray(geometry["anchor_distance"]),
        data=load_normalized_repeats(analysis_root), module_labels=labels, unit_score=conveyor_arrays["unit_score"],
        frozen_csubs_map=frozen_map, residual_affinity=residual, conveyor_present=conveyor["verdict"]["relative_coding"],
        distance_excess_p=communities["distance_null_p_uncorrected"], distance_excess_sizes=communities["distance_excess_module_sizes"],
        community_statistics=recurrent_community_statistics)
    record["status"] = "complete"
    return record, files


# --------------------------------------------------------------------------- #
# Per-run driver
# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows whose key sets may differ (runs without RSA lack q*_ columns).

    Kept local on purpose: the frozen stage scripts' private writers assume a
    common header, and adding a helper to abcd_analysis_common.py would change
    a hashed pipeline source file and invalidate certified stages.
    """

    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_ready(row.get(key)) for key in fields})


def collection_accuracy(analysis_root: Path) -> float | None:
    qc = analysis_root / "trial_collection" / "collection_qc.json"
    if not qc.is_file():
        return None
    try:
        with qc.open() as handle:
            repeats = json.load(handle).get("repeats", [])
        values = [float(item["mean_accuracy"]) for item in repeats if isinstance(item, Mapping) and item.get("mean_accuracy") is not None]
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    return float(np.mean(values)) if values else None


def diagnostic_input_hashes(run_dir: Path, analysis_root: Path) -> dict[str, str]:
    """Verify actual checkpoint/config attribution and saved stage artifacts.

    Historical pipeline code hashes need not equal today's source: no frozen
    stage is rerun. The original artifact hashes, however, must still match.
    """
    files = [run_dir / "config.yaml", run_dir / "checkpoints/best.pt"]
    expected = {}
    status_path = analysis_root / PIPELINE_STATUS_NAME
    if status_path.is_file():
        status = json.loads(status_path.read_text())
        files.append(status_path)
        source = status.get("source", {})
        for path, key in ((files[0], "config_sha256"), (files[1], "checkpoint_sha256")):
            if source.get(key):
                expected[path] = source[key]
        for stage in status.get("stages", {}).values():
            if stage.get("status") == "complete":
                for relative, digest in stage.get("outputs", {}).items():
                    path = analysis_root / relative
                    if not path.is_file():
                        raise FileNotFoundError(f"Certified analysis artifact missing: {path}")
                    files.append(path)
                    expected[path] = digest
    result = {}
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path in expected and digest != expected[path]:
            raise ValueError(f"Stored analysis/checkpoint attribution mismatch: {path}")
        result[str(path)] = digest
    return result


def diagnose_run(run_dir: Path, analyses_root: Path, output_root: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Diagnose one managed run; returns (record, distance profiles for the summary)."""

    run_name = run_dir.name
    analysis_root = resolve_diagnostic_run_root(analyses_root, run_name)
    input_hashes = diagnostic_input_hashes(run_dir, analysis_root)
    out_dir = resolve_diagnostic_run_root(output_root, run_name) / DIAGNOSTICS_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in DIAGNOSTIC_OUTPUTS:
        (out_dir / name).unlink(missing_ok=True)
    written: list[str] = []

    trained, initial, kwargs, header = load_models(run_dir)
    if not callable(getattr(trained, "effective_recurrent_weight", None)):
        raise TypeError(f"{run_name}: model_type={kwargs.get('model_type')!r} has no effective recurrent matrix; skipped.")
    label = mechanism_label(kwargs)
    weight_trained = effective_weight(trained)
    weight_initial = effective_weight(initial)

    geometry, geometry_note = load_geometry_for_run(analysis_root, trained)
    lag_maps, lag_files, contribution_maps = diagnose_lag_maps(analysis_root, out_dir, run_name, geometry)
    written += lag_files
    population, population_files = diagnose_population_content(analysis_root, out_dir, run_name)
    written += population_files
    communities, community_files = diagnose_weight_communities(
        out_dir, run_name, weight_trained, np.asarray(geometry["geodesic_distance"]),
        np.asarray(geometry["unit_surface_xyz"])[:, 2], contribution_maps)
    written += community_files
    conveyor, conveyor_files, conveyor_arrays = diagnose_jensen_conveyor(analysis_root, out_dir, run_name)
    written += conveyor_files
    roles, roles_files = diagnose_module_roles_for_run(out_dir, run_name, analysis_root, weight_trained, geometry,
                                                        communities, conveyor, conveyor_arrays, contribution_maps)
    written += roles_files
    distance_mm = np.asarray(geometry["geodesic_distance"], dtype=float)
    anchor_distance = np.asarray(geometry["anchor_distance"], dtype=float)
    edges = np.arange(0.0, float(np.max(distance_mm)) + DISTANCE_BIN_MM, DISTANCE_BIN_MM)
    profile_trained = distance_profile(weight_trained, distance_mm, edges)
    profile_initial = distance_profile(weight_initial, distance_mm, edges)
    scalars_trained = distance_scalars(weight_trained, distance_mm, anchor_distance)
    scalars_initial = distance_scalars(weight_initial, distance_mm, anchor_distance)

    plot_distance_profiles(
        out_dir / "recurrent_distance_profile.png", run_name, label,
        profile_trained, profile_initial, scalars_trained, scalars_initial,
    )
    written.append("recurrent_distance_profile.png")
    profile_rows = [
        {
            "bin_left_mm": profile_trained["bin_left_mm"][b],
            "bin_right_mm": profile_trained["bin_right_mm"][b],
            "pair_count": profile_trained["pair_count"][b],
            "trained_mean_abs_weight": profile_trained["mean_abs_weight"][b],
            "trained_median_abs_weight": profile_trained["median_abs_weight"][b],
            "trained_mass_fraction": profile_trained["mass_fraction"][b],
            "initial_mean_abs_weight": profile_initial["mean_abs_weight"][b],
            "initial_median_abs_weight": profile_initial["median_abs_weight"][b],
            "initial_mass_fraction": profile_initial["mass_fraction"][b],
        }
        for b in range(len(edges) - 1)
    ]
    write_csv(out_dir / "recurrent_distance_profile.csv", profile_rows)
    written.append("recurrent_distance_profile.csv")

    rsa_available, rsa_note = local_rsa_status(analysis_root)
    rsa_rows: list[dict[str, Any]] = []
    rsa_meta: dict[str, Any] = {"available": rsa_available, "status": rsa_note}
    if rsa_available:
        rsa_rows, rsa_arrays, meta = inspect_local_rsa(analysis_root, geometry)
        rsa_meta.update(meta)
        write_csv(out_dir / "local_rsa_beta_summary.csv", rsa_rows)
        np.savez_compressed(out_dir / "local_rsa_component_betas.npz", **rsa_arrays)
        plot_beta_distributions(out_dir / "local_rsa_beta_distributions.png", run_name, rsa_rows, rsa_arrays)
        written += ["local_rsa_beta_summary.csv", "local_rsa_component_betas.npz", "local_rsa_beta_distributions.png"]
    else:
        write_json(out_dir / "local_rsa_status.json", {"available": False, "reason": rsa_note})
        written.append("local_rsa_status.json")

    partial_records = diagnose_partial_rsa_outputs(run_dir, analysis_root, out_dir.parent)

    record = {
        "run": run_name,
        "mechanism": label,
        "recurrent_mode": str(kwargs.get("recurrent_mode", "legacy")),
        "spatial_tau_mode": str(kwargs.get("spatial_tau_mode", "uniform")),
        "reward_state_reset_strength": float(kwargs.get("reward_state_reset_strength", 0)),
        "conduction_velocity": kwargs.get("conduction_velocity"),
        "line_decay": kwargs.get("line_decay"),
        "dist_reg": kwargs.get("dist_reg"),
        "local_fraction": kwargs.get("local_fraction"),
        "seed": kwargs.get("seed"),
        "best_checkpoint_update": header.get("completed_updates"),
        "best_validation_loss": header.get("best_validation_loss"),
        "collection_mean_accuracy": collection_accuracy(analysis_root),
        "distance_note": geometry_note,
        "recurrent_trained": scalars_trained,
        "recurrent_initial": scalars_initial,
        "branches_trained": branch_rms(trained),
        "branches_initial": branch_rms(initial),
        "local_rsa": rsa_meta,
        "local_rsa_quarters": rsa_rows,
        "exploratory_partial_rsa": partial_records,
        "lag_profiles": lag_maps,
        "population_content": population,
        "weight_communities": communities,
        "jensen_conveyor": conveyor,
        "module_roles": roles,
        "provenance": {"checkpoint_sha256": input_hashes[str(run_dir / "checkpoints/best.pt")],
                       "config_sha256": input_hashes[str(run_dir / "config.yaml")],
                       "verified_frozen_artifact_count": len(input_hashes),
                       "all_inputs_unchanged_after_diagnostics": input_hashes == diagnostic_input_hashes(run_dir, analysis_root)},
        "scope": "Exploratory diagnostics only. No frozen estimators, behavioural gates or gradient definitions changed. "
                 + ("H1 included by explicit request; H2 excluded." if float(kwargs.get("reward_state_reset_strength", 0)) > 0
                    else "No active H1/H2 knobs in this run."),
        "outputs": sorted(written + ["diagnostics.json"]),
    }
    write_json(out_dir / "diagnostics.json", record)
    profiles = {
        "bin_centre_mm": profile_trained["bin_centre_mm"],
        "trained_relative": profile_trained["mean_abs_weight"] / scalars_trained["mean_abs_weight"],
        "initial_relative": profile_initial["mean_abs_weight"] / scalars_initial["mean_abs_weight"],
    }
    return record, profiles


def refresh_diagnostic_plots(run_dir: Path, analyses_root: Path, output_root: Path) -> tuple[dict, dict]:
    """Resume from saved diagnostic arrays: redraw, do not refit or recollect.

    The checkpoint is opened only to recover W_eff for matrix/distance plots.
    Community partitions/nulls, content patterns and all frozen estimators are
    reused unchanged. Newly requested quarter distributions pool saved maps.
    """
    root = resolve_diagnostic_run_root(analyses_root, run_dir.name)
    out = resolve_diagnostic_run_root(output_root, run_dir.name) / DIAGNOSTICS_DIRNAME
    record = json.loads((out / "diagnostics.json").read_text())
    hashes = diagnostic_input_hashes(run_dir, root)
    for filename, key in (("checkpoints/best.pt", "checkpoint_sha256"), ("config.yaml", "config_sha256")):
        if record["provenance"][key] != hashes[str(run_dir / filename)]:
            raise ValueError("Cached diagnostics no longer match this checkpoint/config; cannot refresh plots.")
    trained, initial, _, _ = load_models(run_dir)
    geometry, _ = load_geometry_for_run(root, trained)
    distance, z, anchor = (np.asarray(geometry["geodesic_distance"]),
                           np.asarray(geometry["unit_surface_xyz"])[:, 2], np.asarray(geometry["anchor_distance"]))
    maps = {}
    outputs = set(record["outputs"])
    if record["lag_profiles"]["available"]:
        with np.load(out / "lag_profile_diagnostics.npz") as source:
            arrays = {key: source[key] for key in source.files}
        for name, quantity in record["lag_profiles"]["quantities"].items():
            prefix = name + "_"
            sub = {key[len(prefix):]: value for key, value in arrays.items() if key.startswith(prefix)}
            maps[name] = sub["unit_mass"] * np.asarray(quantity["anatomy"]["mass"])[:, None]
            plot_lag_profile(out / f"{name}_population_profiles.png", run_dir.name, LAG_QUANTITIES[name], quantity["representation"], sub)
            plot_z_ridges(out / f"{name}_z_distributions.png", run_dir.name, LAG_QUANTITIES[name], quantity["anatomy"], sub, z)
            qstats, qarrays = spatial_distributions(maps[name].reshape(4, 3, -1).mean(axis=1), z, anchor)
            quantity["anatomy_4quarters"] = qstats
            plot_z_ridges(out / f"{name}_z_distributions_4quarters.png", run_dir.name, LAG_QUANTITIES[name], qstats, qarrays, z)
            outputs.add(f"{name}_z_distributions_4quarters.png")
            arrays.update({f"{name}_4quarters_{key}": value for key, value in qarrays.items()})
        np.savez_compressed(out / "lag_profile_diagnostics.npz", **arrays)
        write_json(out / "lag_profile_diagnostics.json", record["lag_profiles"])
    if record["population_content"]["status"] == "complete":
        with np.load(out / "population_content_patterns.npz") as source:
            quarter = source["partial_content_patterns"].reshape(2, 4, 3, 9, -1).mean(axis=2)
            qpatterns = np.stack([_population_unit_patterns(value)[0] for value in quarter])
            plot_population_content(out, run_dir.name, record["population_content"], source["unit_length_patterns"],
                                    qpatterns, source["cross_repeat_distance"])
    with np.load(out / "recurrent_communities.npz") as source:
        cached = {key: source[key] for key in source.files}
    w, wi = effective_weight(trained), effective_weight(initial)
    _, community_files = diagnose_weight_communities(out, run_dir.name, w, distance, z, maps,
                                                     cached=(record["weight_communities"], cached))
    outputs.update(community_files)
    conveyor, conveyor_files, conveyor_arrays = diagnose_jensen_conveyor(root, out, run_dir.name)
    record["jensen_conveyor"] = conveyor
    outputs.update(conveyor_files)
    roles, roles_files = diagnose_module_roles_for_run(out, run_dir.name, root, w, geometry, record["weight_communities"],
                                                        conveyor, conveyor_arrays, maps or None)
    record["module_roles"] = roles
    outputs.update(roles_files)
    edges = np.arange(0.0, float(distance.max()) + DISTANCE_BIN_MM, DISTANCE_BIN_MM)
    profile, profile_initial = distance_profile(w, distance, edges), distance_profile(wi, distance, edges)
    plot_distance_profiles(out / "recurrent_distance_profile.png", run_dir.name, record["mechanism"],
                           profile, profile_initial, record["recurrent_trained"], record["recurrent_initial"])
    if record["local_rsa"]["available"]:
        with np.load(out / "local_rsa_component_betas.npz") as source:
            plot_beta_distributions(out / "local_rsa_beta_distributions.png", run_dir.name,
                                    record["local_rsa_quarters"], {key: source[key] for key in source.files})
    record["outputs"] = sorted(outputs)
    record["exploratory_partial_rsa"] = diagnose_partial_rsa_outputs(run_dir, root, out.parent)
    record["plot_refresh"] = ("Saved diagnostic arrays reused; vertical weighted violins, unit dots and COMs at 12 horizons and four quarters; "
                              "questions inside every figure. Community nulls and content patterns are not refitted and no collection is rerun. "
                              "The Jensen conveyor analogue is read from its cache (computed once if absent) and the module-role tests are recomputed.")
    record["provenance"]["all_inputs_unchanged_after_diagnostics"] = hashes == diagnostic_input_hashes(run_dir, root)
    write_json(out / "diagnostics.json", record)
    return record, {"bin_centre_mm": profile["bin_centre_mm"],
                    "trained_relative": profile["mean_abs_weight"] / record["recurrent_trained"]["mean_abs_weight"],
                    "initial_relative": profile_initial["mean_abs_weight"] / record["recurrent_initial"]["mean_abs_weight"]}


# --------------------------------------------------------------------------- #
# Cross-model summary
# --------------------------------------------------------------------------- #
def summary_row(record: Mapping[str, Any]) -> dict[str, Any]:
    trained = record["recurrent_trained"]
    initial = record["recurrent_initial"]
    row: dict[str, Any] = {
        "run": record["run"],
        "mechanism": record["mechanism"],
        "best_checkpoint_update": record["best_checkpoint_update"],
        "collection_mean_accuracy": record["collection_mean_accuracy"],
        "trained_spearman_absW_vs_distance": trained["spearman_abs_weight_vs_distance"],
        "initial_spearman_absW_vs_distance": initial["spearman_abs_weight_vs_distance"],
        "trained_near_over_far": trained["near_over_far_abs_weight"],
        "initial_near_over_far": initial["near_over_far_abs_weight"],
        "trained_mass_within_10mm": trained["mass_fraction_within_10mm"],
        "initial_mass_within_10mm": initial["mass_fraction_within_10mm"],
        "pair_fraction_within_10mm": trained["pair_fraction_within_10mm"],
        "trained_outward_over_inward": trained["outward_over_inward"],
        "trained_spectral_radius_W_eff": trained["spectral_radius_W_eff"],
        "initial_spectral_radius_W_eff": initial["spectral_radius_W_eff"],
        "trained_global_over_local_rms": record["branches_trained"].get("global_to_local_rms_ratio"),
        "local_rsa_available": record["local_rsa"]["available"],
        "local_rsa_status": record["local_rsa"]["status"],
    }
    population = record["population_content"]
    row["population_status"] = population["status"]
    if population["status"] == "complete":
        row["population_repeat_cosine"] = population["mean_future_repeat_pattern_cosine"]
        for axis in ("horizon_order", "quarter_order"):
            row.update({f"population_{axis}_{key}": val for key, val in population[axis].items()})
    communities = record["weight_communities"]
    for key in ("conventional_modularity", "conventional_module_count", "distance_excess_score",
                "distance_excess_module_count", "distance_null_mean", "distance_null_p_uncorrected"):
        row[key] = communities[key]
    conveyor = record.get("jensen_conveyor", {})
    row["conveyor_status"] = conveyor.get("status", "not run")
    if conveyor.get("status") == "complete":
        verdict = conveyor["verdict"]
        for key in ("relative_coding", "geometry", "strength", "relative_accuracy", "absolute_accuracy", "relative_minus_absolute",
                    "relative_minus_current_location_baseline", "paired_p", "fig4e_relative_consistent_fraction",
                    "fig4e_absolute_consistent_fraction", "rho_linear", "rho_circular"):
            row[f"conveyor_{key}"] = verdict[key]
        for axis in ("surface_z_mm", "anchor_distance_mm"):
            row[f"conveyor_{axis}_com_slope_per_h"] = conveyor["anatomy"][axis]["com_slope_per_horizon"]
            row[f"conveyor_{axis}_com_slope_p"] = conveyor["anatomy"][axis]["com_slope_permutation_p"]
    roles = record.get("module_roles", {})
    row["module_roles_status"] = roles.get("status", "not run")
    if roles.get("status") == "complete":
        pattern = roles["pattern"]
        row["module_pattern"] = pattern["pattern"]
        row["module_pattern_label"] = pattern["label"]
        for key in ("weight_modularity_beyond_distance", "functional_clusters_anatomically_segregated", "functional_clusters_wired_beyond_distance"):
            row[f"module_{key}"] = pattern[key]
        for name, spec in pattern.get("partitions", {}).items():
            short = "conv" if name == "conventional_module" else ("dexc" if name == "distance_excess_active_module" else name)
            for key in ("specialised", "specialised_beyond_anatomy", "anatomically_segregated", "horizon_specialised", "information_specialised_future_locations"):
                row[f"module_{short}_{key}"] = spec.get(key)
            entry = roles["modules"][name]
            hp = entry.get("horizon_preference_jensen_scores", {})
            row[f"module_{short}_sizes"] = entry.get("module_sizes_active")
            row[f"module_{short}_horizon_peak_centred_log2"] = hp.get("peak_abs_centred_log2_enrichment_future")
            row[f"module_{short}_horizon_p"] = hp.get("p_unrestricted_future")
            row[f"module_{short}_horizon_anatomy_normalized_peak"] = hp.get("peak_abs_log2_enrichment_future_anatomy_normalized")
            row[f"module_{short}_horizon_anatomy_normalized_p"] = hp.get("p_anatomy_normalized_future")
            row[f"module_{short}_preferred_future_horizons"] = hp.get("preferred_future_horizon")
            ip = entry.get("information_profiles", {}).get("unrestricted", {})
            row[f"module_{short}_info_future_locations_p"] = ip.get("interaction_future_locations_p")
            row[f"module_{short}_info_future_locations_z"] = ip.get("interaction_future_locations_z")
            row[f"module_{short}_info_max_centred_excess_future_locations"] = ip.get("max_abs_centred_excess_future_locations")
            row[f"module_{short}_knn_purity"] = entry.get("anatomy", {}).get("knn_purity")
            row[f"module_{short}_knn_purity_z"] = entry.get("anatomy", {}).get("knn_purity_z")
        row["module_port_h0_enrichment"] = pattern.get("port_module", {}).get("h0_enrichment")
        row["functional_cluster_knn_purity"] = roles["functional_clusters"]["anatomy"]["knn_purity"]
        row["functional_cluster_knn_purity_z"] = roles["functional_clusters"]["anatomy"]["knn_purity_z"]
        row["functional_cluster_excess_connectivity_z_stratified"] = roles["functional_clusters"]["excess_connectivity"]["z_stratified"]
        row["n_inactive_units"] = roles["n_units"] - roles["n_active_units"]
        active = roles.get("distance_excess_active_units_only", {})
        row["distance_excess_p_active_units"] = active.get("p")
        row["distance_excess_z_active_units"] = active.get("z_vs_null")
    if record["lag_profiles"]["available"]:
        row["csubs_future_decoding_accuracy"] = record["lag_profiles"]["decoding"]["future_mean_balanced_accuracy"]
        for name, quantity in record["lag_profiles"]["quantities"].items():
            for key in ("linear_lag_distance_rho", "circular_lag_distance_rho", "quarter_distance_rho",
                        "quarter_projection_ordered", "mean_fold_profile_correlation_descriptive"):
                row[f"{name}_{key}"] = quantity["representation"][key]
            for key in ("median_z_overlap", "median_unit_overlap", "median_z_sd_mm",
                        "quarter_z_strictly_increasing", "quarter_anchor_strictly_increasing"):
                row[f"{name}_{key}"] = quantity["anatomy"][key]
            for q in range(4):
                row[f"{name}_q{q}_z"] = quantity["anatomy"]["quarter_surface_z_com_mm"][q]
                row[f"{name}_q{q}_anchor"] = quantity["anatomy"]["quarter_anchor_distance_com_mm"][q]
    for q, quarter in zip(QUARTER_NAMES, record["local_rsa_quarters"]):
        row[f"{q}_beta_mean"] = quarter.get("beta_mean")
        row[f"{q}_fraction_positive"] = quarter.get("fraction_positive")
        row[f"{q}_p90_cutoff"] = quarter.get("recomputed_p90_cutoff", quarter["saved_p90_cutoff"])
        row[f"{q}_component_mass"] = quarter.get("strongest_component_mass", quarter["saved_component_mass"])
        row[f"{q}_component_size"] = quarter.get("strongest_component_size")
        row[f"{q}_component_beta_min"] = quarter.get("component_beta_min")
        row[f"{q}_valid"] = quarter.get("recomputed_positive_evidence_valid", quarter["saved_positive_evidence_valid"])
        row[f"{q}_com_surface_z"] = quarter.get("recomputed_com_surface_z", quarter["saved_com_surface_z"])
        row[f"{q}_com_anchor_distance_mm"] = quarter.get("recomputed_com_anchor_distance_mm")
        row[f"{q}_pearson_beta_vs_anchor_distance"] = quarter.get("pearson_beta_vs_anchor_distance")
        row[f"{q}_recomputation_matches_saved"] = quarter.get("recomputation_matches_saved")
    return row


def write_diagnostic_index(summary_dir: Path, output_root: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Human-readable entry point; all quantitative decisions stay in JSON/CSV."""
    import html
    import os

    h1_included = any(float(record.get("reward_state_reset_strength", 0)) > 0 for record in records)
    intro = (
        "Exploratory diagnostics on saved checkpoints/trials only. "
        + ("H1 included by explicit request; H2 excluded. " if h1_included else "H1 and H2 excluded. ")
        +
        "Four-quarter groupings are (0–2, 3–5, 6–8, 9–11); no requirement that all 12 horizons be monotonic. "
        "Raw positive partial R² is held-out error reduction, not raw firing; negative values are shown separately as prediction cost. "
        "Csubs filter norms and Haufe patterns are not unique or causal contributions. "
        "Densities show contribution mass, not statistical uncertainty. "
        "Population PCA lines connect horizon labels, not measured neural time points. "
        "Signed content-code geometry retains location identity and controls the existing Raw nuisances, "
        "but does not establish independent simultaneous slots or post-reward content transfer. "
        "Cyclic task structure can produce ordered latent codes without a conveyor. "
        "Four-quarter distance correlations have only six dependent pairs; adjusted values are descriptive, not evidence of significance. "
        "Community nulls refit partitions in 39 distance-bin shuffles (0.5 mm), preserving distance distributions but not node degrees. "
        "All new screens are complementary and cannot rescue a failed frozen primary RSA result. "
        "The Jensen conveyor figure is an ANALOGUE of Jensen et al. 2025 Fig. 4E (cycle position for neural time, normalized horizon for "
        "future-to-go, target slot for absolute time; held-out configuration and position, with a current-location baseline). "
        "Module-role tests ask whether saved weight modules prefer horizons or carry different information, with anatomy-stratified nulls, "
        "inactive units removed and both significance and effect-size gates; pattern 1/2/3 = conveyor without weight modularity / "
        "functional modules anatomically intermixed / representational plus anatomical modular organisation."
    )
    body = ["<!doctype html><html><head><meta charset='utf-8'><title>ABCD population and anatomy diagnostics</title>",
            "<style>body{font-family:system-ui;margin:2em;max-width:1400px}img{max-width:900px;width:100%}td,th{padding:.4em;border-bottom:1px solid #ccc;text-align:left}details{margin:1em 0}</style></head><body>",
            "<h1>ABCD: population lag codes, anatomy and recurrent communities</h1>", f"<p>{html.escape(intro)}</p>",
            "<p><a href='summary_table.csv'>Full quantitative table</a> · <a href='summary.json'>Numerical records and provenance</a></p>"]
    for record in records:
        name = record["run"]
        run_root = resolve_diagnostic_run_root(output_root, name)
        number = run_root.name.partition("_")[0]
        title = f"{number}. {short_run_label(name)}" if number.isdigit() else short_run_label(name)
        body.append(f"<h2>{html.escape(title)}</h2><p>{html.escape(record['mechanism'])}</p>")
        if not record["lag_profiles"]["available"]:
            body.append("<p><strong>Full-reference Raw/Csubs and population diagnostics UNASSESSABLE: no complete frozen collection. Weight diagnostics remain available; any partial RSA diagnostics below are separate.</strong></p>")
        partial = run_root / "exploratory_partial_rsa" / "README.md"
        if partial.is_file():
            relative = os.path.relpath(partial, summary_dir)
            body.append("<p><strong>PARTIAL / EXPLORATORY / BEHAVIOURALLY INELIGIBLE:</strong> "
                        f"<a href='{html.escape(relative)}'>separate surviving-block RSA report</a>. "
                        "Not part of the full-reference results above; some surviving designs cannot identify quarter maps.</p>")
            subsets = [partial.parent] + sorted(p for p in partial.parent.glob("balanced_*") if p.is_dir())
            for subset in subsets:
                status_path = subset / "diagnostics" / "local_rsa_status.json"
                if not status_path.is_file():
                    continue
                status = json.loads(status_path.read_text())
                label = "main surviving-cell subset" if subset == partial.parent else subset.name
                link = os.path.relpath(status_path, summary_dir)
                body.append(f"<p>{html.escape(label)} — <a href='{html.escape(link)}'>exploratory diagnostic status</a>; "
                            f"rank {status['design_rank']}/{status['design_columns']}; "
                            f"maps {'estimable' if status['available'] else 'NOT ESTIMABLE'}.</p>")
                for filename in status["outputs"]:
                    if not filename.endswith(".png"):
                        continue
                    relative = os.path.relpath(subset / "diagnostics" / filename, summary_dir)
                    body.append(f"<details><summary>PARTIAL RSA — {html.escape(label)} — {html.escape(filename)}</summary>"
                                f"<a href='{html.escape(relative)}'><img loading='lazy' src='{html.escape(relative)}' alt='{PARTIAL_RSA_LABEL}'></a></details>")
        # Weight matrix comes before community/sequence claims, as requested.
        images = ["recurrent_weight_matrix.png", conveyor_analogue.DIAGNOSTIC_FIGURE, module_roles.OUTPUT_FILES[0],
                  "population_content_trajectory.png", "population_content_distance.png"]
        images += [f"{key}_{suffix}.png" for key in LAG_QUANTITIES for suffix in ("population_profiles", "z_distributions_4quarters", "z_distributions")]
        images += [name for name in record["outputs"] if name.endswith(".png") and name not in images]
        for filename in images:
            if filename not in record["outputs"]:
                continue
            relative = os.path.relpath(run_root / DIAGNOSTICS_DIRNAME / filename, summary_dir)
            body.append(f"<details><summary>{html.escape(filename)}</summary><a href='{html.escape(relative)}'><img loading='lazy' src='{html.escape(relative)}' alt='{html.escape(filename)}'></a></details>")
    body.append("</body></html>")
    (summary_dir / "index.html").write_text("\n".join(body))
    (summary_dir / "METHODS.md").write_text("# Additional ABCD diagnostics\n\n" + intro + "\n\n"
        "Run with `python scripts/ABCD_task/diagnose_abcd_models.py`. This modifies diagnostic outputs only, "
        "checks saved checkpoint/config/output hashes before use, and verifies that those inputs are unchanged afterward.\n\n"
        "Interpretation: A requires both credible population organization and the unchanged positive-evidence four-quarter anatomical RSA target; "
        "B-compatible denotes distributed ordered population coding, not proven conveyor transport; C means the diagnostic has not established ordered coding, "
        "not that all possible codes are absent. Missing full collections are unassessable, outside A/B/C.\n")


def short_run_label(run_name: str) -> str:
    """Drop the ``abcd_`` prefix and the trailing 10-character config hash."""

    stem = run_name[5:] if run_name.startswith("abcd_") else run_name
    head, _, tail = stem.rpartition("_")
    return head if head and len(tail) == 10 else stem


def plot_cross_model_summary(path: Path, records: Sequence[Mapping[str, Any]], profiles: Mapping[str, dict[str, np.ndarray]]) -> None:
    names = [r["run"] for r in records]
    short = [short_run_label(n) for n in names]
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(names), 2)))
    figure, axes = plt.subplots(2, 2, figsize=(17, 11), constrained_layout=True)
    floor = 1e-8

    ax = axes[0, 0]
    for color, name, label in zip(colors, names, short):
        prof = profiles[name]
        ax.plot(prof["bin_centre_mm"], np.maximum(prof["trained_relative"], floor), "-", color=color, lw=1.4, label=label)
        ax.plot(prof["bin_centre_mm"], np.maximum(prof["initial_relative"], floor), "--", color=color, lw=0.8, alpha=0.6)
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.set_yscale("log")
    # Pure-kernel initial AND trained profiles decay to ~1e-19 far from the
    # seed; values are floored at 1e-8 here so the other runs stay legible.
    ax.set_ylim(floor * 0.5, 1e2)
    ax.set_xlabel("surface geodesic distance (mm)")
    ax.set_ylabel(f"|W_eff| / mean |W_eff| (values floored at {floor:g})")
    ax.set_title("trained (solid) vs initial (dashed) recurrent strength by distance")
    ax.legend(fontsize=6.5, ncol=2)

    ax = axes[0, 1]
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [r["recurrent_initial"]["spearman_abs_weight_vs_distance"] for r in records], width=0.4, color="C0", label="initial")
    ax.bar(xs + 0.2, [r["recurrent_trained"]["spearman_abs_weight_vs_distance"] for r in records], width=0.4, color="C3", label="trained")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(short, rotation=70, ha="right", fontsize=7)
    ax.set_ylabel("Spearman(|W_eff|, distance)")
    ax.set_title("residual distance dependence after training")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    markers = {"q0": "o", "q1": "s", "q2": "D", "q3": "^"}
    for i, record in enumerate(records):
        quarters = record["local_rsa_quarters"]
        if not quarters:
            ax.text(i, 0.0, "no RSA", rotation=90, ha="center", va="bottom", fontsize=7, color="0.4")
            continue
        for q, quarter in zip(QUARTER_NAMES, quarters):
            z = quarter.get("recomputed_com_surface_z", quarter["saved_com_surface_z"])
            valid = quarter.get("recomputed_positive_evidence_valid", quarter["saved_positive_evidence_valid"])
            colour = f"C{int(q[1])}"
            ax.scatter(i + (int(q[1]) - 1.5) * 0.15, z, marker=markers[q], s=42,
                       facecolors=colour if valid else "none", edgecolors=colour)
    handles = [Line2D([], [], marker=markers[q], color=f"C{int(q[1])}", ls="", markersize=7, label=q) for q in QUARTER_NAMES]
    handles += [
        Line2D([], [], marker="o", color="0.3", ls="", markersize=7, label="filled: passes positivity gate"),
        Line2D([], [], marker="o", markerfacecolor="none", color="0.3", ls="", markersize=7, label="hollow: fails positivity gate"),
    ]
    ax.set_xticks(xs)
    ax.set_xticklabels(short, rotation=70, ha="right", fontsize=7)
    ax.set_ylabel("p90 strongest-component COM, fsLR surface z (mm)")
    ax.set_title("local-RSA quarter centres of mass")
    ax.legend(handles=handles, fontsize=7, loc="upper left")

    ax = axes[1, 1]
    for i, record in enumerate(records):
        for q, quarter in zip(QUARTER_NAMES, record["local_rsa_quarters"]):
            r_value = quarter.get("pearson_beta_vs_anchor_distance")
            if r_value is not None and np.isfinite(r_value):
                ax.scatter(i + (int(q[1]) - 1.5) * 0.15, r_value, marker=markers[q], s=42, color=f"C{int(q[1])}")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(short, rotation=70, ha="right", fontsize=7)
    ax.set_ylabel("Pearson(beta, distance to Area-25 seed)")
    ax.set_title("whole-map beta gradient per quarter (positive = larger beta farther from the seed)")
    ax.legend(handles=handles[:4], fontsize=7, loc="lower left")
    figure.suptitle("Which models combine recurrent locality with ordered anatomical RSA maps?\nABCD managed runs: frozen local-RSA and weight diagnostics", fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_conveyor_module_summary(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Cross-model view of the Jensen conveyor analogue and the module-role pattern."""
    rows = [r for r in records if r.get("jensen_conveyor", {}).get("status") == "complete"]
    if not rows:
        return
    short = [short_run_label(r["run"]) for r in rows]
    xs = np.arange(len(rows))
    figure, axes = plt.subplots(2, 2, figsize=(17, 11), constrained_layout=True)
    ax = axes[0, 0]
    rel = [r["jensen_conveyor"]["relative_fold"]["mean"] for r in rows]
    rel_sd = [r["jensen_conveyor"]["relative_fold"]["sd"] for r in rows]
    ab = [r["jensen_conveyor"]["absolute_fold"]["mean"] for r in rows]
    base = [float(np.mean(r["jensen_conveyor"]["current_location_baseline_by_h"])) for r in rows]
    ax.bar(xs - 0.27, rel, 0.27, yerr=rel_sd, capsize=2, color="C0", label="relative decoder (conveyor-type)")
    ax.bar(xs, ab, 0.27, color="C1", label="absolute (slot-locked) decoder")
    ax.bar(xs + 0.27, base, 0.27, color="0.6", label="current-location-only baseline")
    ax.axhline(1 / 9, color="k", ls=":", lw=1)
    ax.set_xticks(xs, short, rotation=70, ha="right", fontsize=7)
    ax.set(ylabel="held-out accuracy (fold SD)", title="Jensen analogue: relative vs absolute transfer (chance 1/9)")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.bar(xs - 0.2, [r["jensen_conveyor"]["verdict"]["rho_linear"] for r in rows], 0.4, color="C4", label="ρ(similarity, linear horizon distance)")
    ax.bar(xs + 0.2, [r["jensen_conveyor"]["verdict"]["rho_circular"] for r in rows], 0.4, color="C7", label="ρ(similarity, circular horizon distance)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs, [f"{s} [{r['jensen_conveyor']['verdict']['geometry']}]" for s, r in zip(short, rows)], rotation=70, ha="right", fontsize=7)
    ax.set(ylabel="Spearman ρ", title="Decoder geometry: more negative with circular distance = cyclic slot structure\n(verdict in brackets)")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1, 0]
    peak = [r["module_roles"]["modules"][r["module_roles"]["pattern"]["primary_partition"]].get("horizon_preference_jensen_scores", {}).get("peak_abs_centred_log2_enrichment_future", np.nan)
            if r.get("module_roles", {}).get("status") == "complete" else np.nan for r in rows]
    excess = [r["module_roles"]["modules"][r["module_roles"]["pattern"]["primary_partition"]].get("information_profiles", {}).get("unrestricted", {}).get("max_abs_centred_excess_future_locations", np.nan)
              if r.get("module_roles", {}).get("status") == "complete" else np.nan for r in rows]
    ax.bar(xs - 0.2, peak, 0.4, color="C2", label="peak centred |log₂ horizon enrichment| of weight modules")
    ax.axhline(module_roles.MIN_PEAK_LOG2_ENRICHMENT, color="C2", ls="--", lw=1)
    ax2 = ax.twinx()
    ax2.bar(xs + 0.2, excess, 0.4, color="C5", label="max |doubly-centred future-location information excess| (accuracy)")
    ax2.axhline(module_roles.MIN_INFORMATION_EXCESS, color="C5", ls="--", lw=1)
    ax.set_xticks(xs, short, rotation=70, ha="right", fontsize=7)
    ax.set(ylabel="log₂ enrichment", title="Weight-module horizon preference and information differences\n(dashed lines = effect-size gates)")
    ax2.set_ylabel("accuracy excess")
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax = axes[1, 1]
    patterns = [r["module_roles"]["pattern"]["pattern"] if r.get("module_roles", {}).get("status") == "complete" else np.nan for r in rows]
    purity = [r["module_roles"]["modules"][r["module_roles"]["pattern"]["primary_partition"]].get("anatomy", {}).get("knn_purity", np.nan)
              if r.get("module_roles", {}).get("status") == "complete" else np.nan for r in rows]
    colours = ["0.6" if not np.isfinite(p) else {0: "k", 1: "C0", 2: "C1", 3: "C3"}[int(p)] for p in patterns]
    ax.bar(xs, purity, color=colours)
    for i, p in enumerate(patterns):
        ax.text(i, 0.02, "n/a" if not np.isfinite(p) else f"pattern {int(p)}", rotation=90, ha="center", va="bottom", fontsize=7, color="w")
    ax.axhline(module_roles.MIN_KNN_PURITY, color="k", ls="--", lw=1)
    ax.set_xticks(xs, short, rotation=70, ha="right", fontsize=7)
    ax.set(ylabel="kNN module purity (anatomical segregation of weight modules)", ylim=(0, 1),
           title="Pattern per run\n1 conveyor without weight modularity (blue) · 2 functional modules intermixed (orange) · 3 representational + anatomical (red)")
    figure.suptitle("Representational conveyor (Jensen analogue) and recurrent module roles across ABCD runs", fontsize=12)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def discover_runs(models_root: Path, requested: Sequence[str] | None, *, include_h1: bool = False) -> list[Path]:
    available = sorted(p for p in models_root.iterdir() if (p / "checkpoints" / "best.pt").is_file()) if models_root.is_dir() else []
    eligible = []
    for path in available:
        kwargs, _ = load_training_config(path / "config.yaml")
        h1 = float(kwargs.get("reward_state_reset_strength", 0)) > 0
        h2 = float(kwargs.get("reward_cyclic_transport_strength", 0)) > 0
        if h2 or (h1 and not include_h1):
            if requested and path.name in requested:
                reason = "H2 is always excluded" if h2 else "H1 requires --include-h1"
                raise ValueError(f"H1/H2 excluded from this diagnostic: {path.name} ({reason})")
            continue
        eligible.append(path)
    available = eligible
    if not requested:
        if not available:
            raise FileNotFoundError(f"No managed runs with checkpoints/best.pt under {models_root}")
        return available
    runs = []
    for name in requested:
        if Path(name).name != name or not FOLDER_NAME_PATTERN.fullmatch(name):
            raise ValueError(f"--runs expects exact managed run basenames, got {name!r}")
        run_dir = models_root / name
        if not (run_dir / "checkpoints" / "best.pt").is_file():
            raise FileNotFoundError(
                f"No checkpoints/best.pt for run {name!r} under {models_root}. "
                f"Available: {', '.join(p.name for p in available) or 'none'}"
            )
        runs.append(run_dir)
    return runs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*", default=None, help="managed run basenames under --models-root (default: every best.pt except H1/H2, excluded by stored config)")
    parser.add_argument("--include-h1", action="store_true", help="explicitly include reward-reset H1 runs; H2 remains excluded regardless of this flag")
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT, help=f"directory of managed runs (default: {MODELS_ROOT.relative_to(REPO_ROOT)})")
    parser.add_argument("--analyses-root", type=Path, default=ANALYSES_ROOT, help=f"directory holding <run>/analysis_manifest.json and frozen stage outputs (default: {ANALYSES_ROOT.relative_to(REPO_ROOT)})")
    parser.add_argument("--output-root", type=Path, default=None, help="write <run>/diagnostics/ under this directory instead of --analyses-root (inputs are still read from --analyses-root)")
    parser.add_argument("--summary-dir", type=Path, default=None, help=f"cross-model summary directory (default: <output-root>/{SUMMARY_DIRNAME})")
    parser.add_argument("--refresh-plots", action="store_true", help="resume from existing diagnostic arrays; redraw figures without refitting content patterns or community nulls")
    parser.add_argument("--exploratory-rsa-only", action="store_true", help="diagnose saved partial-RSA maps only, in separate exploratory directories; no RSA fitting or model reconstruction")
    parser.add_argument("--summary-only", action="store_true", help="rebuild the cross-model summary table, figures and index from every saved <run>/diagnostics/diagnostics.json without touching any run")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        runs = discover_runs(args.models_root.resolve(), args.runs, include_h1=args.include_h1)
    except (FileNotFoundError, ValueError) as error:
        print(f"[diagnose] error: {error}", file=sys.stderr)
        return 2
    analyses_root = args.analyses_root.resolve()
    output_root = (args.output_root or args.analyses_root).resolve()
    summary_dir = (args.summary_dir or (output_root / SUMMARY_DIRNAME)).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)
    if args.exploratory_rsa_only:
        partial_records, failures = [], []
        for run_dir in runs:
            root = resolve_diagnostic_run_root(analyses_root, run_dir.name)
            if not (root / "exploratory_partial_rsa").is_dir():
                continue
            try:
                records = diagnose_partial_rsa_outputs(run_dir, root, resolve_diagnostic_run_root(output_root, run_dir.name))
                partial_records.extend(records)
                print(f"[partial diagnostics] {root.name}: " + ", ".join(
                    f"{r['subset']}: {'maps' if r['available'] else 'not estimable'} (rank {r['design_rank']}/{r['design_columns']})"
                    for r in records), flush=True)
            except Exception as error:
                failures.append({"run": run_dir.name, "error": str(error)})
                traceback.print_exc()
        # Keep the complete cached index (including H1), not just this subset.
        cached = []
        for path in output_root.glob("*/diagnostics/diagnostics.json"):
            cached.append(json.loads(path.read_text()))
        cached.sort(key=lambda r: (
            int(resolve_diagnostic_run_root(output_root, r["run"]).name.partition("_")[0])
            if resolve_diagnostic_run_root(output_root, r["run"]).name.partition("_")[0].isdigit() else 10**9, r["run"]))
        if cached:
            write_diagnostic_index(summary_dir, output_root, cached)
        write_json(summary_dir / "exploratory_rsa_diagnostics.json", {
            "status": PARTIAL_RSA_LABEL, "subsets": partial_records, "failures": failures,
            "note": "Full-reference summary tables and availability flags are unchanged; no model runs or RSA fitting."})
        return 1 if failures else 0
    records: list[dict[str, Any]] = []
    profiles: dict[str, dict[str, np.ndarray]] = {}
    failures: list[dict[str, str]] = []
    if args.summary_only:
        for run_dir in runs:
            out = resolve_diagnostic_run_root(output_root, run_dir.name) / DIAGNOSTICS_DIRNAME
            if not (out / "diagnostics.json").is_file():
                continue
            record = json.loads((out / "diagnostics.json").read_text())
            profile_rows = list(csv.DictReader((out / "recurrent_distance_profile.csv").open()))
            centre = np.array([(float(r["bin_left_mm"]) + float(r["bin_right_mm"])) / 2 for r in profile_rows])
            trained = np.array([float(r["trained_mean_abs_weight"]) for r in profile_rows]) / record["recurrent_trained"]["mean_abs_weight"]
            initial = np.array([float(r["initial_mean_abs_weight"]) for r in profile_rows]) / record["recurrent_initial"]["mean_abs_weight"]
            records.append(record)
            profiles[run_dir.name] = {"bin_centre_mm": centre, "trained_relative": trained, "initial_relative": initial}
        if records:
            write_csv(summary_dir / "summary_table.csv", [summary_row(r) for r in records])
            plot_cross_model_summary(summary_dir / "summary_figure.png", records, profiles)
            plot_conveyor_module_summary(summary_dir / "summary_conveyor_modules.png", records)
            write_diagnostic_index(summary_dir, output_root, records)
        write_json(summary_dir / "summary.json", {"n_runs": len(runs), "n_diagnosed": len(records), "failures": [],
                                                   "runs": [r["run"] for r in records], "mode": "summary-only from saved diagnostics"})
        print(f"[diagnose] summary rebuilt for {len(records)} saved runs in {summary_dir}", flush=True)
        return 0
    for run_dir in runs:
        print(f"[diagnose] {run_dir.name}", flush=True)
        try:
            driver = refresh_diagnostic_plots if args.refresh_plots else diagnose_run
            record, profile = driver(run_dir, analyses_root, output_root)
        except Exception as error:  # noqa: BLE001 - keep going across runs
            failures.append({"run": run_dir.name, "error": f"{type(error).__name__}: {error}"})
            traceback.print_exc()
            continue
        records.append(record)
        profiles[run_dir.name] = profile
        print(f"    mechanism={record['mechanism']}; best.pt update={record['best_checkpoint_update']}; "
              f"Spearman(|W|,D) trained={record['recurrent_trained']['spearman_abs_weight_vs_distance']:+.3f} "
              f"initial={record['recurrent_initial']['spearman_abs_weight_vs_distance']:+.3f}; "
              f"local RSA: {record['local_rsa']['status']}", flush=True)
    if records:
        write_csv(summary_dir / "summary_table.csv", [summary_row(r) for r in records])
        plot_cross_model_summary(summary_dir / "summary_figure.png", records, profiles)
        plot_conveyor_module_summary(summary_dir / "summary_conveyor_modules.png", records)
        write_diagnostic_index(summary_dir, output_root, records)
    write_json(summary_dir / "summary.json", {"n_runs": len(runs), "n_diagnosed": len(records), "failures": failures,
                                               "runs": [r["run"] for r in records]})
    print(f"[diagnose] wrote {summary_dir / 'summary_table.csv'} and {summary_dir / 'summary_figure.png'}; "
          f"{len(records)}/{len(runs)} runs diagnosed, {len(failures)} failed", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
