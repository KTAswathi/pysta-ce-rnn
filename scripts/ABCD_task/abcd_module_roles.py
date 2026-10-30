"""Do recurrent weight modules support different future horizons or information roles?

Extends the exploratory community diagnostic in ``diagnose_abcd_models.py``.  The
existing diagnostic asks only whether ``W_eff`` has strength communities and whether
they exceed a distance-matched null.  This module asks what the discovered modules
*do*, for two partitions:

* ``conventional_module`` - the saved strength communities (dominated by cortical
  distance for distance-kernel networks), and
* ``distance_excess_active_module`` - the distance-conditioned partition refitted on
  active units only (the structure that survives distance control once zero-variance
  units are removed).

Tests
1. Horizon preference.  Module-by-horizon enrichment of the per-horizon unit scores
   (Jensen-analogue relative decoders; also the frozen Csubs primary map).  The
   statistic is the within-module SD across future horizons of log2 enrichment, so a
   module that simply carries more of everything (port gain) scores zero.  Nulls:
   unrestricted label shuffles, and the same test on anatomy-normalised scores
   (each unit's score divided by the mean score of units at the same anchor-distance
   octile), which removes preferences explained by cortical position alone.
2. Information profiles.  Leave-base-out decoders restricted to each module's units
   for ten task variables, compared with size-matched random unit partitions.  The
   module x variable interaction is computed on the doubly-centred excess matrix
   (module and variable main effects removed), both for all variables and for
   future/goal variables only (current location excluded, because with a localized
   location input it is trivially concentrated at the port).  An anatomy-stratified
   partition null is also reported, together with how degenerate it is when modules
   coincide with anatomical strata.
3. Anatomical segregation.  k-nearest-neighbour label purity on geodesic distance
   versus label permutation, plus within/between-module distance.
4. Functional clusters.  Units grouped by their horizon profile (not weights):
   anatomical segregation and excess within-cluster connectivity after distance
   conditioning (are units that encode the same horizons wired together beyond what
   proximity predicts?).

Pattern classification (significance AND effect-size gates, see constants)
  1. representational conveyor with no weight modularity,
  2. representational conveyor supported by functional modules that are
     anatomically intermixed,
  3. representational + anatomical modular organisation.
Nothing here reruns a frozen stage; all inputs are saved checkpoints, saved
collections and saved diagnostic arrays.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

PERIOD = 12
N_STRATA = 8
KNN_K = 10
# Effect-size gates: a statistically detectable but tiny preference must not be called a module role.
MIN_PEAK_LOG2_ENRICHMENT = 0.4      # >= 1.32-fold over/under-representation of some future horizon in some module
MIN_INFORMATION_EXCESS = 0.08       # >= 8 percentage points of module-specific (doubly-centred) accuracy excess (~3-4 null SDs of a cell)
MIN_KNN_PURITY = 0.5                # at least half of a unit's 10 nearest neighbours share its module
MIN_NULL_Z = 3.0
MIN_MODULE_UNITS = 15               # smaller modules are pooled into one fragment bucket that cannot drive the specialisation statistics
LOG2_CLIP = 3.0
OUTPUT_FILES = ("recurrent_module_roles.png", "recurrent_module_roles.json", "recurrent_module_roles.npz")
# The gated information-role test uses the homogeneous location family only (same 9 classes, labels generalise
# across held-out configurations).  abstract_goal_index and cycle_position do not generalise across configurations
# (held-out decoding sits at or below chance for every module) and the two binary rule variables are of a different
# nature; they are reported descriptively.
ROLE_VARIABLES = ("location_h1", "location_h3", "location_h6", "location_h9", "current_target_location")
FUTURE_GOAL_VARIABLES = ROLE_VARIABLES + ("abstract_goal_index", "cycle_position", "instruction_direction", "execution_relation")

VARIABLE_SHORT = {"current_location": "cur loc", "location_h1": "loc +1", "location_h3": "loc +3", "location_h6": "loc +6",
                  "location_h9": "loc +9", "current_target_location": "cur target", "abstract_goal_index": "goal ABCD*",
                  "cycle_position": "cycle pos*", "instruction_direction": "instr dir", "execution_relation": "exec rel"}

VARIABLE_DEFINITIONS: dict[str, tuple[str, Callable[[Mapping[str, np.ndarray]], np.ndarray]]] = {
    "current_location": ("current location (h0)", lambda d: np.asarray(d["future_locations"])[:, 0]),
    "location_h1": ("location 1 step ahead", lambda d: np.asarray(d["future_locations"])[:, 1]),
    "location_h3": ("location 3 ahead (next goal, same phase)", lambda d: np.asarray(d["future_locations"])[:, 3]),
    "location_h6": ("location 6 ahead (two goals)", lambda d: np.asarray(d["future_locations"])[:, 6]),
    "location_h9": ("location 9 ahead (three goals)", lambda d: np.asarray(d["future_locations"])[:, 9]),
    "current_target_location": ("current goal's physical location", lambda d: np.asarray(d["target_physical_location"])),
    "abstract_goal_index": ("abstract goal A/B/C/D", lambda d: np.asarray(d["abstract_goal"])),
    "cycle_position": ("normalized cycle position (12)", lambda d: np.asarray(d["normalized_position"])),
    "instruction_direction": ("instruction direction", lambda d: np.asarray(d["instruction_direction"])),
    "execution_relation": ("execution relation", lambda d: np.asarray(d["execution_relation"])),
}


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def active_unit_mask(rs: np.ndarray, tolerance: float = 1e-12) -> np.ndarray:
    """Units whose activity varies across the saved navigation rows."""
    return np.asarray(rs, float).std(axis=0) > tolerance


def anatomical_strata(axis: np.ndarray, n_strata: int = N_STRATA) -> np.ndarray:
    """Quantile bins of a 1-D anatomical coordinate; used to constrain or normalise by anatomy."""
    axis = np.asarray(axis, float)
    edges = np.quantile(axis, np.linspace(0, 1, n_strata + 1)[1:-1])
    return np.searchsorted(edges, axis, side="right")


def permute_within_strata(labels: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.asarray(labels).copy()
    for stratum in np.unique(strata):
        idx = np.flatnonzero(strata == stratum)
        out[idx] = out[rng.permutation(idx)]
    return out


def permutation_p(observed: float, null: np.ndarray, *, two_sided: bool = False) -> float:
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or len(null) == 0:
        return float("nan")
    if two_sided:
        return float((1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null)))
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


def relabel_compact(labels: np.ndarray) -> np.ndarray:
    _, compact = np.unique(np.asarray(labels), return_inverse=True)
    return compact.astype(int)


def anatomy_normalized_scores(score: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Divide each unit's score at each horizon by the mean score of units in the same anatomical stratum.

    After this normalisation a module whose horizon preference is only a consequence of where its units sit
    has no preference left; a genuine within-depth specialisation survives."""
    values = np.maximum(np.nan_to_num(np.asarray(score, float)), 0.0)
    out = np.zeros_like(values)
    for stratum in np.unique(strata):
        cols = strata == stratum
        mean = values[:, cols].mean(axis=1, keepdims=True)
        out[:, cols] = np.divide(values[:, cols], mean, out=np.zeros_like(values[:, cols]), where=mean > 1e-12)
    return out


# --------------------------------------------------------------------------- #
# 1. horizon preference
# --------------------------------------------------------------------------- #
def mass_enrichment(score: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """fraction of nonnegative score mass in a module / fraction of units in it, per horizon.  Shape (modules, horizons)."""
    values = np.where(np.isfinite(score), np.maximum(np.asarray(score, float), 0.0), 0.0)
    labels = np.asarray(labels, int)
    if values.ndim != 2 or values.shape[1] != len(labels):
        raise ValueError("score must have shape (horizons, units) matching labels.")
    total = values.sum(axis=1)
    modules = np.unique(labels)
    out = np.full((len(modules), len(values)), np.nan)
    for row, module in enumerate(modules):
        nodes = labels == module
        np.divide(values[:, nodes].sum(axis=1), total * nodes.mean(), out=out[row], where=total > 0)
    return out


def _log_enrichment(enrichment: np.ndarray) -> np.ndarray:
    return np.clip(np.log2(np.maximum(np.nan_to_num(enrichment, nan=1.0), 1e-6)), -LOG2_CLIP, LOG2_CLIP)


def _selectivity(enrichment: np.ndarray, horizons: slice) -> float:
    """Mean over modules of the SD across horizons of log2 enrichment (a module's overall gain cancels)."""
    return float(np.nanmean(_log_enrichment(enrichment)[:, horizons].std(axis=1)))


def horizon_preference(score: np.ndarray, labels: np.ndarray, strata: np.ndarray, rng: np.random.Generator,
                       n_perm: int = 500, exclude: tuple[int, ...] = ()) -> dict[str, Any]:
    """Module-by-horizon enrichment; selectivity versus unrestricted shuffles, on raw and anatomy-normalised scores.

    ``exclude`` lists module indices (e.g. a fragment bucket) that are reported but cannot drive the statistics."""
    labels = relabel_compact(labels)
    keep = np.array([m not in exclude for m in range(int(labels.max()) + 1)])
    if keep.sum() < 2:
        keep[:] = True
    future = slice(1, None)
    normalized_score = anatomy_normalized_scores(score, strata)
    enrichment = mass_enrichment(score, labels)
    enrichment_norm = mass_enrichment(normalized_score, labels)
    observed = {"raw_future": _selectivity(enrichment[keep], future), "raw_all": _selectivity(enrichment[keep], slice(None)),
                "anatomy_normalized_future": _selectivity(enrichment_norm[keep], future)}
    null = {key: np.zeros(n_perm) for key in observed}
    for k in range(n_perm):
        shuffled = labels[rng.permutation(len(labels))]
        e_raw = mass_enrichment(score, shuffled)[keep]
        e_norm = mass_enrichment(normalized_score, shuffled)[keep]
        null["raw_future"][k] = _selectivity(e_raw, future)
        null["raw_all"][k] = _selectivity(e_raw, slice(None))
        null["anatomy_normalized_future"][k] = _selectivity(e_norm, future)
    log_future_full = _log_enrichment(enrichment)[:, 1:]
    log_future = log_future_full[keep]
    log_future_norm = _log_enrichment(enrichment_norm)[keep][:, 1:]
    centred = log_future - log_future.mean(axis=1, keepdims=True)
    return {
        "enrichment": enrichment, "enrichment_anatomy_normalized": enrichment_norm, "module_sizes": np.bincount(labels).tolist(),
        "modules_used_for_statistics": np.flatnonzero(keep).tolist(),
        "preferred_future_horizon": [int(1 + np.argmax(row)) for row in log_future_full],
        "h0_enrichment": enrichment[:, 0].tolist(),
        "peak_abs_log2_enrichment_future": float(np.max(np.abs(log_future))),
        "peak_abs_centred_log2_enrichment_future": float(np.max(np.abs(centred))),
        "peak_abs_log2_enrichment_future_anatomy_normalized": float(np.max(np.abs(log_future_norm))),
        "selectivity_future": observed["raw_future"], "selectivity_all": observed["raw_all"],
        "selectivity_future_anatomy_normalized": observed["anatomy_normalized_future"],
        "p_unrestricted_future": permutation_p(observed["raw_future"], null["raw_future"]),
        "p_unrestricted_all": permutation_p(observed["raw_all"], null["raw_all"]),
        "p_anatomy_normalized_future": permutation_p(observed["anatomy_normalized_future"], null["anatomy_normalized_future"]),
        "null_future_mean": float(null["raw_future"].mean()), "null_future_sd": float(null["raw_future"].std()),
        "n_perm": int(n_perm),
        "definition": "selectivity = mean over modules of SD across horizons of log2 enrichment (within-module shape; module gain cancels). "
                      "Unrestricted null shuffles module labels across active units. The anatomy-normalised variant divides each unit's score by "
                      "the mean score of its anchor-distance octile before computing enrichment, removing preferences explained by position alone.",
    }


# --------------------------------------------------------------------------- #
# 2. information profiles
# --------------------------------------------------------------------------- #
def restricted_decoding_accuracy(rs: np.ndarray, y: np.ndarray, base: np.ndarray, units: np.ndarray) -> float:
    """Leave-base-out accuracy of an L2 logistic decoder restricted to ``units``."""
    X = np.asarray(rs, float)[:, units]
    accs = []
    for b in np.unique(base):
        train, test = base != b, base == b
        mean, sd = X[train].mean(0), X[train].std(0)
        keep = sd > 1e-12
        if keep.sum() == 0 or len(np.unique(y[train])) < 2:
            accs.append(np.nan)
            continue
        Xtr = (X[train][:, keep] - mean[keep]) / sd[keep]
        Xte = (X[test][:, keep] - mean[keep]) / sd[keep]
        clf = LogisticRegression(C=1.0, max_iter=200, class_weight="balanced", tol=1e-3).fit(Xtr, y[train])
        accs.append(float(np.mean(clf.predict(Xte) == y[test])))
    return float(np.nanmean(accs))


def _nanmax_abs(values: np.ndarray) -> float:
    values = np.abs(np.asarray(values, float))
    return float(np.max(values[np.isfinite(values)])) if np.any(np.isfinite(values)) else float("nan")


def double_centre(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, float)
    return m - np.nanmean(m, axis=0, keepdims=True) - np.nanmean(m, axis=1, keepdims=True) + np.nanmean(m)


def information_profiles(rs: np.ndarray, variables: Mapping[str, np.ndarray], base: np.ndarray, labels: np.ndarray,
                         strata: np.ndarray, rng: np.random.Generator, n_null: int = 20, exclude: tuple[int, ...] = ()) -> dict[str, Any]:
    """Per-module restricted decoding of each variable versus size-matched random partitions.

    ``rs``/``labels``/``strata`` are restricted to active units.  The interaction statistic is the sum of squares of the
    doubly-centred excess matrix (module gain and variable difficulty removed), computed for all variables and for
    future/goal variables only."""
    labels = relabel_compact(labels)
    modules = np.unique(labels)
    keep_rows = np.array([m not in exclude for m in modules])
    if keep_rows.sum() < 2:
        keep_rows[:] = True
    names = list(variables)
    future_cols = np.array([name in FUTURE_GOAL_VARIABLES for name in names])
    if not future_cols.any():
        future_cols = np.ones(len(names), dtype=bool)
    role_cols = np.array([name in ROLE_VARIABLES for name in names])
    if not role_cols.any():
        role_cols = future_cols
    acc = np.full((len(modules), len(names)), np.nan)
    whole = np.full(len(names), np.nan)
    for j, name in enumerate(names):
        whole[j] = restricted_decoding_accuracy(rs, variables[name], base, np.arange(rs.shape[1]))
        for i, module in enumerate(modules):
            acc[i, j] = restricted_decoding_accuracy(rs, variables[name], base, np.flatnonzero(labels == module))
    draws = {"unrestricted": np.full((n_null, len(modules), len(names)), np.nan),
             "stratified": np.full((n_null, len(modules), len(names)), np.nan)}
    changed = {"unrestricted": [], "stratified": []}
    for kind in draws:
        for k in range(n_null):
            perm = permute_within_strata(labels, strata, rng) if kind == "stratified" else labels[rng.permutation(len(labels))]
            changed[kind].append(float(np.mean(perm != labels)))
            for j, name in enumerate(names):
                for i, module in enumerate(modules):
                    draws[kind][k, i, j] = restricted_decoding_accuracy(rs, variables[name], base, np.flatnonzero(perm == module))

    def interaction(matrix: np.ndarray, cols: np.ndarray) -> float:
        return float(np.nansum(double_centre(matrix[keep_rows][:, cols]) ** 2))

    out: dict[str, Any] = {"variables": names, "module_sizes": np.bincount(labels).tolist(), "accuracy": acc,
                           "modules_used_for_statistics": np.flatnonzero(keep_rows).tolist(),
                           "whole_population_accuracy": whole, "n_null": int(n_null),
                           "chance": [1.0 / len(np.unique(variables[name])) for name in names],
                           "future_goal_variables": [name for name, keep in zip(names, future_cols) if keep],
                           "role_variables": [name for name, keep in zip(names, role_cols) if keep]}
    all_cols = np.ones(len(names), dtype=bool)
    for kind, matrix in draws.items():
        mean, sd = np.nanmean(matrix, 0), np.nanstd(matrix, 0, ddof=1)
        excess = acc - mean
        z = np.divide(excess, sd, out=np.full_like(excess, np.nan), where=sd > 1e-12)
        entry = {"null_mean": mean, "null_sd": sd, "excess": excess, "z": z, "centred_excess": double_centre(excess),
                 "max_abs_excess": _nanmax_abs(excess), "max_abs_z": _nanmax_abs(z),
                 "cells_abs_z_above_3": int(np.nansum(np.abs(z) > 3)),
                 "mean_fraction_of_labels_changed_by_null": float(np.mean(changed[kind]))}
        for tag, cols in (("all", all_cols), ("future_goal", future_cols), ("future_locations", role_cols)):
            observed = interaction(excess, cols)
            null = np.array([interaction(draw - mean, cols) for draw in matrix])
            entry[f"interaction_{tag}"] = observed
            entry[f"interaction_{tag}_null"] = null
            entry[f"interaction_{tag}_p"] = permutation_p(observed, null)
            entry[f"interaction_{tag}_z"] = float((observed - null.mean()) / max(null.std(ddof=1), 1e-12)) if len(null) > 1 else float("nan")
            entry[f"max_abs_centred_excess_{tag}"] = _nanmax_abs(double_centre(excess[keep_rows][:, cols]))
        out[kind] = entry
    out["stratified"]["degenerate"] = bool(out["stratified"]["mean_fraction_of_labels_changed_by_null"] < 0.2)
    out["definition"] = ("Leave-base-out L2 logistic decoders restricted to each module's active units; nulls are random size-matched "
                         "unit partitions (unrestricted, or stratified by anchor-distance octile; the stratified null is flagged degenerate when it "
                         "relabels <20% of units because modules coincide with anatomy). interaction = sum of squares of the doubly-centred "
                         "excess matrix (module gain and variable difficulty removed), for all variables and for future/goal variables.")
    return out


# --------------------------------------------------------------------------- #
# 3. anatomical segregation
# --------------------------------------------------------------------------- #
def nearest_neighbours(distance: np.ndarray, k: int = KNN_K) -> np.ndarray:
    distance = np.asarray(distance, float).copy()
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1)[:, :k]


def knn_purity(labels: np.ndarray, distance: np.ndarray, k: int = KNN_K, neighbours: np.ndarray | None = None) -> float:
    labels = np.asarray(labels)
    if neighbours is None:
        neighbours = nearest_neighbours(distance, k)
    return float(np.mean(labels[neighbours] == labels[:, None]))


def anatomical_segregation(labels: np.ndarray, distance: np.ndarray, rng: np.random.Generator, n_perm: int = 1000,
                           k: int = KNN_K) -> dict[str, Any]:
    labels = relabel_compact(labels)
    neighbours = nearest_neighbours(distance, k)
    observed = knn_purity(labels, distance, k, neighbours)
    null = np.array([knn_purity(labels[rng.permutation(len(labels))], distance, k, neighbours) for _ in range(n_perm)])
    same = labels[:, None] == labels[None, :]
    off = ~np.eye(len(labels), dtype=bool)
    within = float(np.mean(distance[same & off])) if np.any(same & off) else float("nan")
    between = float(np.mean(distance[~same])) if np.any(~same) else float("nan")
    return {"knn_purity": observed, "knn_purity_null_mean": float(null.mean()), "knn_purity_null_sd": float(null.std()),
            "knn_purity_z": float((observed - null.mean()) / max(null.std(), 1e-12)), "knn_purity_p": permutation_p(observed, null),
            "within_module_mean_distance_mm": within, "between_module_mean_distance_mm": between,
            "within_over_between_distance": within / between if between > 0 else float("nan"), "k": int(k), "n_perm": int(n_perm)}


# --------------------------------------------------------------------------- #
# 4. functional clusters and connectivity control
# --------------------------------------------------------------------------- #
def functional_clusters(score: np.ndarray, n_clusters: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Group units by their normalised horizon profile (what they encode), not by their weights."""
    profiles = np.maximum(np.nan_to_num(np.asarray(score, float)), 0).T  # (units, horizons)
    norm = np.linalg.norm(profiles, axis=1, keepdims=True)
    profiles = np.divide(profiles, norm, out=np.zeros_like(profiles), where=norm > 1e-12)
    n_clusters = int(max(2, min(n_clusters, len(profiles) // 10)))
    labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(profiles)
    centroids = np.stack([profiles[labels == c].mean(0) for c in range(n_clusters)])
    return labels, centroids


def excess_connectivity(labels: np.ndarray, residual_affinity: np.ndarray, strata: np.ndarray, rng: np.random.Generator,
                        n_perm: int = 500) -> dict[str, Any]:
    """Within-group minus between-group mean distance-conditioned affinity, versus label shuffles (unrestricted and stratified)."""
    labels = relabel_compact(labels)
    off = ~np.eye(len(labels), dtype=bool)

    def statistic(lab: np.ndarray) -> float:
        same = (lab[:, None] == lab[None, :]) & off
        return float(residual_affinity[same].mean() - residual_affinity[~same & off].mean())

    observed = statistic(labels)
    null_s = np.array([statistic(permute_within_strata(labels, strata, rng)) for _ in range(n_perm)])
    null_u = np.array([statistic(labels[rng.permutation(len(labels))]) for _ in range(n_perm)])
    return {"within_minus_between_residual_affinity": observed,
            "z_stratified": float((observed - null_s.mean()) / max(null_s.std(), 1e-12)), "p_stratified": permutation_p(observed, null_s),
            "z_unrestricted": float((observed - null_u.mean()) / max(null_u.std(), 1e-12)), "p_unrestricted": permutation_p(observed, null_u),
            "n_perm": int(n_perm)}


# --------------------------------------------------------------------------- #
# pattern classification
# --------------------------------------------------------------------------- #
def partition_specialisation(entry: Mapping[str, Any], alpha: float = 0.05) -> dict[str, Any]:
    """Apply significance and effect-size gates to one partition's horizon and information tests.

    ``weak_evidence`` flags a statistically detectable but sub-gate effect, so small differences are reported
    rather than silently dropped."""
    def ok(p):
        return bool(p is not None and np.isfinite(p) and p < alpha)
    hp = entry.get("horizon_preference_jensen_scores", {})
    ip = entry.get("information_profiles", {})
    unrestricted = ip.get("unrestricted", {})
    stratified = ip.get("stratified", {})
    horizon = ok(hp.get("p_unrestricted_future")) and hp.get("peak_abs_centred_log2_enrichment_future", 0.0) >= MIN_PEAK_LOG2_ENRICHMENT
    horizon_anatomy = (ok(hp.get("p_anatomy_normalized_future"))
                       and hp.get("peak_abs_log2_enrichment_future_anatomy_normalized", 0.0) >= MIN_PEAK_LOG2_ENRICHMENT)
    def info_gate(block):
        return (ok(block.get("interaction_future_locations_p")) and block.get("interaction_future_locations_z", 0.0) > MIN_NULL_Z
                and block.get("max_abs_centred_excess_future_locations", 0.0) >= MIN_INFORMATION_EXCESS)
    info = info_gate(unrestricted)
    info_anatomy = info_gate(stratified) and not stratified.get("degenerate", True)
    anatomy = entry.get("anatomy", {})
    segregated = bool(np.isfinite(anatomy.get("knn_purity_z", np.nan)) and anatomy.get("knn_purity_z", 0) > MIN_NULL_Z
                      and anatomy.get("knn_purity", 0) >= MIN_KNN_PURITY)
    weak_horizon = ok(hp.get("p_unrestricted_future")) and not horizon
    weak_info = (ok(unrestricted.get("interaction_future_locations_p")) and unrestricted.get("interaction_future_locations_z", 0.0) > MIN_NULL_Z
                 and not info)
    return {"horizon_specialised": bool(horizon), "horizon_specialised_after_anatomy_normalisation": bool(horizon_anatomy),
            "information_specialised_future_locations": bool(info), "information_specialised_after_stratified_null": bool(info_anatomy),
            "specialised": bool(horizon or info), "specialised_beyond_anatomy": bool(horizon_anatomy or info_anatomy),
            "anatomically_segregated": segregated,
            "weak_evidence_horizon": bool(weak_horizon), "weak_evidence_information": bool(weak_info),
            "weak_evidence": bool(weak_horizon or weak_info)}


def classify_pattern(partitions: Mapping[str, Mapping[str, bool]], *, conveyor_present: bool | None,
                     weight_modularity_beyond_distance: bool, functional_cluster_segregated: bool,
                     functional_cluster_wired: bool) -> dict[str, Any]:
    specialised_segregated = [name for name, p in partitions.items() if p["specialised"] and p["anatomically_segregated"]]
    specialised_intermixed = [name for name, p in partitions.items() if p["specialised"] and not p["anatomically_segregated"]]
    beyond_anatomy = [name for name, p in partitions.items() if p["specialised_beyond_anatomy"]]
    if conveyor_present is False:
        pattern, label = 0, "no representational conveyor (relative coding absent)"
    elif specialised_segregated:
        pattern, label = 3, "representational + anatomical modular organisation"
    elif specialised_intermixed or beyond_anatomy or functional_cluster_wired:
        pattern, label = 2, "representational conveyor supported by functional modules that are anatomically intermixed"
    else:
        pattern, label = 1, "representational conveyor with no supporting weight modularity"
    weak = [name for name, p in partitions.items() if p.get("weak_evidence") and not p["specialised"]]
    if pattern == 1 and weak:
        label += " (weak, sub-gate horizon/information differences detected: " + ", ".join(weak) + ")"
    return {"pattern": pattern, "label": label, "weak_evidence_partitions": weak,
            "weight_modularity_beyond_distance": bool(weight_modularity_beyond_distance),
            "partitions": {name: dict(p) for name, p in partitions.items()},
            "specialised_and_segregated_partitions": specialised_segregated,
            "specialised_and_intermixed_partitions": specialised_intermixed,
            "specialised_beyond_anatomy_partitions": beyond_anatomy,
            "functional_clusters_anatomically_segregated": bool(functional_cluster_segregated),
            "functional_clusters_wired_beyond_distance": bool(functional_cluster_wired),
            "effect_size_gates": {"min_peak_centred_log2_enrichment_future": MIN_PEAK_LOG2_ENRICHMENT, "min_centred_information_excess": MIN_INFORMATION_EXCESS,
                                  "min_knn_purity": MIN_KNN_PURITY, "min_null_z": MIN_NULL_Z, "alpha": 0.05},
            "rule": "A partition is 'specialised' if its future-horizon enrichment shape (h0 excluded) or its doubly-centred future-location information "
                    "profile (h1/h3/h6/h9/current target) passes p<0.05, null z>3 and the effect gate. 3 if some specialised partition is anatomically segregated (kNN purity z>3 and >=0.5); "
                    "2 if some specialised partition is intermixed, or specialisation survives anatomy normalisation / a non-degenerate stratified null, "
                    "or functional clusters are wired beyond distance (p<0.05, z>3); else 1. 0 if relative coding is absent."}


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def diagnose_module_roles(
    out_dir: Path, run_name: str, *, weight: np.ndarray, distance_mm: np.ndarray, surface_z: np.ndarray,
    anchor_distance_mm: np.ndarray, data: Mapping[str, np.ndarray], module_labels: Mapping[str, np.ndarray],
    unit_score: np.ndarray, frozen_csubs_map: np.ndarray | None, residual_affinity: np.ndarray,
    conveyor_present: bool | None, distance_excess_p: float, distance_excess_sizes: list[int],
    community_statistics: Callable[..., tuple[dict, dict]] | None = None, seed: int = 2203, n_null: int = 20,
    n_perm: int = 500,
) -> tuple[dict[str, Any], list[str]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rs = np.asarray(data["rs"], float)
    base = np.asarray(data["base_configuration_index"], int)
    active = active_unit_mask(rs)
    idx = np.flatnonzero(active)
    distance_a = np.asarray(distance_mm, float)[np.ix_(idx, idx)]
    residual_a = np.asarray(residual_affinity, float)[np.ix_(idx, idx)]
    anchor_a = np.asarray(anchor_distance_mm, float)[idx]
    z_a = np.asarray(surface_z, float)[idx]
    strata = anatomical_strata(anchor_a)
    rs_a = rs[:, idx]
    score_a = np.asarray(unit_score, float)[:, idx]
    variables = {name: np.asarray(fn(data), int) for name, (_, fn) in VARIABLE_DEFINITIONS.items()}

    record: dict[str, Any] = {
        "run": run_name, "n_units": int(len(active)), "n_active_units": int(active.sum()),
        "inactive_unit_indices": np.flatnonzero(~active).tolist(),
        "inactive_note": "Units with zero activity variance across saved navigation rows are removed from every module statistic; "
                         "their membership in the saved partitions is reported below.",
        "inactive_units_by_saved_module": {name: np.bincount(np.asarray(lab)[~active], minlength=int(np.max(lab)) + 1).tolist()
                                            for name, lab in module_labels.items()},
        "conveyor_present_input": conveyor_present,
    }
    arrays: dict[str, np.ndarray] = {"active_unit_mask": active}

    # distance-excess community statistic recomputed on active units only
    beyond_distance = bool(np.isfinite(distance_excess_p) and distance_excess_p < 0.05
                           and sum(size >= 0.05 * len(active) for size in distance_excess_sizes) >= 2)
    record["distance_excess_saved"] = {"p": distance_excess_p, "module_sizes": distance_excess_sizes,
                                       "nontrivial_modules_beyond_distance": beyond_distance,
                                       "note": "Saved partition includes inactive units; tiny saved modules typically are the inactive units."}
    partitions: dict[str, np.ndarray] = {}
    for name, labels_full in module_labels.items():
        partitions[name] = relabel_compact(np.asarray(labels_full)[idx])
    if community_statistics is not None:
        stats_active, arrays_active = community_statistics(np.asarray(weight, float)[np.ix_(idx, idx)], distance_a, n_null=39, seed=seed)
        sizes_active = np.bincount(arrays_active["distance_excess_module"]).tolist()
        z_active = (stats_active["distance_excess_score"] - stats_active["distance_null_mean"]) / max(stats_active["distance_null_sd"], 1e-12)
        beyond_active = bool(stats_active["distance_null_p_uncorrected"] < 0.05 and z_active > MIN_NULL_Z
                             and sum(s >= 0.05 * len(idx) for s in sizes_active) >= 2)
        record["distance_excess_active_units_only"] = {
            "p": stats_active["distance_null_p_uncorrected"], "p_resolution": stats_active["distance_null_p_resolution"],
            "score": stats_active["distance_excess_score"], "z_vs_null": float(z_active),
            "null_mean": stats_active["distance_null_mean"], "null_sd": stats_active["distance_null_sd"], "module_sizes": sizes_active,
            "conventional_modularity": stats_active["conventional_modularity"],
            "conventional_module_sizes": np.bincount(arrays_active["conventional_module"]).tolist(),
            "nontrivial_modules_beyond_distance": beyond_active}
        beyond_distance = beyond_distance or beyond_active
        # order modules by mean z, as the saved partitions are
        for key in ("conventional_module", "distance_excess_module"):
            lab = np.asarray(arrays_active[key])
            order = sorted(np.unique(lab), key=lambda m: float(np.mean(z_a[lab == m])))
            arrays_active[key] = np.asarray([order.index(m) for m in lab], dtype=int)
        arrays["conventional_module_active_only"] = arrays_active["conventional_module"]
        arrays["distance_excess_module_active_only"] = arrays_active["distance_excess_module"]
        partitions["distance_excess_active_module"] = arrays_active["distance_excess_module"]

    record["modules"] = {}
    information_partitions = {"conventional_module", "distance_excess_active_module"}
    min_units = max(MIN_MODULE_UNITS, int(np.ceil(0.03 * len(idx))))
    record["min_module_units_for_statistics"] = int(min_units)
    for name, labels in partitions.items():
        sizes = np.bincount(labels)
        entry: dict[str, Any] = {"module_sizes_active": sizes.tolist(), "n_modules": int(len(sizes)),
                                 "module_mean_surface_z": [float(np.mean(z_a[labels == m])) for m in range(len(sizes))],
                                 "module_mean_anchor_distance_mm": [float(np.mean(anchor_a[labels == m])) for m in range(len(sizes))]}
        arrays[f"{name}_labels_active"] = labels
        if name == "distance_excess_module":
            entry["status"] = "saved partition includes inactive units; superseded by distance_excess_active_module"
            record["modules"][name] = entry
            continue
        usable = sizes >= min_units
        if usable.sum() < 2:
            entry["status"] = f"fewer than two modules with >={min_units} active units; functional tests skipped"
            record["modules"][name] = entry
            continue
        # modules below the size threshold are pooled into one fragment bucket (index 0) that is reported but excluded from statistics
        tested = labels.copy()
        exclude: tuple[int, ...] = ()
        if not usable.all():
            tested[~usable[labels]] = -1
            tested = relabel_compact(tested)
            exclude = (0,)
            entry["fragment_bucket"] = {"index": 0, "n_modules_pooled": int((~usable).sum()), "n_units": int((~usable[labels]).sum())}
        arrays[f"{name}_labels_tested"] = tested
        entry["status"] = "complete"
        hp = horizon_preference(score_a, tested, strata, rng, n_perm, exclude=exclude)
        arrays[f"{name}_enrichment_jensen"] = hp.pop("enrichment")
        arrays[f"{name}_enrichment_jensen_anatomy_normalized"] = hp.pop("enrichment_anatomy_normalized")
        entry["horizon_preference_jensen_scores"] = hp
        if frozen_csubs_map is not None:
            hpf = horizon_preference(np.asarray(frozen_csubs_map, float)[:, idx], tested, strata, rng, n_perm, exclude=exclude)
            arrays[f"{name}_enrichment_frozen"] = hpf.pop("enrichment")
            hpf.pop("enrichment_anatomy_normalized")
            entry["horizon_preference_frozen_csubs"] = hpf
        entry["module_mean_surface_z_tested"] = [float(np.mean(z_a[tested == m])) for m in range(int(tested.max()) + 1)]
        entry["anatomy"] = anatomical_segregation(tested, distance_a, rng, n_perm=1000)
        entry["excess_connectivity"] = excess_connectivity(tested, residual_a, strata, rng, n_perm)
        if name in information_partitions:
            info = information_profiles(rs_a, variables, base, tested, strata, rng, n_null, exclude=exclude)
            for key in ("accuracy", "whole_population_accuracy"):
                arrays[f"{name}_info_{key}"] = info.pop(key)
            for kind in ("unrestricted", "stratified"):
                for key in ("null_mean", "null_sd", "excess", "z", "centred_excess", "interaction_all_null", "interaction_future_goal_null", "interaction_future_locations_null"):
                    arrays[f"{name}_info_{kind}_{key}"] = info[kind].pop(key)
            entry["information_profiles"] = info
        entry["specialisation"] = partition_specialisation(entry)
        record["modules"][name] = entry

    # functional clusters from horizon profiles
    primary_name = "conventional_module" if "conventional_module" in partitions else next(iter(partitions))
    n_clusters = record["modules"][primary_name].get("n_modules", 4)
    f_labels, centroids = functional_clusters(score_a, n_clusters, seed)
    fc_anatomy = anatomical_segregation(f_labels, distance_a, rng, n_perm=1000)
    fc_conn = excess_connectivity(f_labels, residual_a, strata, rng, n_perm)
    record["functional_clusters"] = {
        "n_clusters": int(len(centroids)), "sizes": np.bincount(f_labels).tolist(),
        "centroid_profiles": centroids, "preferred_future_horizon": [int(1 + np.argmax(c[1:])) for c in centroids],
        "anatomy": fc_anatomy, "excess_connectivity": fc_conn,
        "overlap_with_weight_modules_adjusted_rand": None,
    }
    try:
        from sklearn.metrics import adjusted_rand_score
        record["functional_clusters"]["overlap_with_weight_modules_adjusted_rand"] = float(
            adjusted_rand_score(partitions[primary_name], f_labels))
    except Exception:  # pragma: no cover
        pass
    arrays["functional_cluster_labels_active"] = f_labels

    tested_partitions = {name: entry["specialisation"] for name, entry in record["modules"].items() if "specialisation" in entry}
    record["pattern"] = classify_pattern(
        tested_partitions, conveyor_present=conveyor_present, weight_modularity_beyond_distance=beyond_distance,
        functional_cluster_segregated=bool(fc_anatomy["knn_purity_z"] > MIN_NULL_Z and fc_anatomy["knn_purity"] >= MIN_KNN_PURITY),
        functional_cluster_wired=bool(fc_conn["p_stratified"] < 0.05 and fc_conn["z_stratified"] > MIN_NULL_Z))
    record["pattern"]["primary_partition"] = primary_name
    hp0 = record["modules"][primary_name].get("horizon_preference_jensen_scores", {})
    record["pattern"]["port_module"] = {
        "note": "Module most enriched for the current location (h0); with a localized location input this is the input-port zone, "
                "an information-role segregation of present vs future that is imposed by the port, not a future-horizon module organisation.",
        "module": int(np.argmax(hp0["h0_enrichment"])) if hp0.get("h0_enrichment") else None,
        "h0_enrichment": float(max(hp0["h0_enrichment"])) if hp0.get("h0_enrichment") else None}

    plot_module_roles(out_dir / OUTPUT_FILES[0], run_name, record, arrays, z_a, anchor_a,
                      np.asarray(surface_z)[~active], np.asarray(anchor_distance_mm)[~active])
    np.savez_compressed(out_dir / OUTPUT_FILES[2], **arrays)
    with open(out_dir / OUTPUT_FILES[1], "w") as handle:
        json.dump(json_ready(record), handle, indent=2)
    return record, list(OUTPUT_FILES)


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def _enrichment_panel(ax, fig, arrays, entry, name, title_prefix):
    hp = entry["horizon_preference_jensen_scores"]
    enrichment = _log_enrichment(arrays[f"{name}_enrichment_jensen"])
    n_modules = enrichment.shape[0]
    im = ax.imshow(enrichment, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(PERIOD), [f"h{h}" for h in range(PERIOD)])
    sizes = hp["module_sizes"]
    means = entry.get("module_mean_surface_z_tested", entry["module_mean_surface_z"])
    frag = entry.get("fragment_bucket", {}).get("index")
    ax.set_yticks(range(n_modules), [(f"frag<{MIN_MODULE_UNITS} n={sizes[m]} (excl.)" if m == frag else f"M{m} n={sizes[m]} z̄{means[m]:.0f}") for m in range(n_modules)], fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="log₂ enrichment")
    ax.set_title(f"{title_prefix} horizon preference of weight modules\n"
                 f"shape selectivity {hp['selectivity_future']:.3f} (p={hp['p_unrestricted_future']:.3f}); peak centred |log₂| {hp['peak_abs_centred_log2_enrichment_future']:.2f} (gate {MIN_PEAK_LOG2_ENRICHMENT})\n"
                 f"anatomy-normalised: p={hp['p_anatomy_normalized_future']:.3f}, peak {hp['peak_abs_log2_enrichment_future_anatomy_normalized']:.2f}; preferred h {hp['preferred_future_horizon']}", fontsize=8.5)
    ax.set_xlabel("normalized future horizon", fontsize=9)


def _information_panel(ax, fig, arrays, entry, name, title_prefix):
    info = entry["information_profiles"]
    z = arrays[f"{name}_info_unrestricted_z"]
    acc = arrays[f"{name}_info_accuracy"]
    im = ax.imshow(z, cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(info["variables"])), [VARIABLE_SHORT.get(v, v) for v in info["variables"]], rotation=90, fontsize=8)
    frag = entry.get("fragment_bucket", {}).get("index")
    ax.set_yticks(range(z.shape[0]), [("frag" if m == frag else f"M{m}") for m in range(z.shape[0])], fontsize=8)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{acc[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="k")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="z vs size-matched partitions")
    u, s = info["unrestricted"], info["stratified"]
    ax.set_title(f"{title_prefix} information carried by each module (cells: held-out accuracy)\n"
                 f"future-location interaction (doubly centred): p={u['interaction_future_locations_p']:.3f}, z={u['interaction_future_locations_z']:.1f}, "
                 f"max |centred excess| {u['max_abs_centred_excess_future_locations']:.3f} (gate {MIN_INFORMATION_EXCESS})\n"
                 f"all variables p={u['interaction_all_p']:.3f}; stratified-null p={s['interaction_future_locations_p']:.3f}{' (degenerate)' if s['degenerate'] else ''}; "
                 f"* = not decodable across held-out configurations", fontsize=8.5)


def _anatomy_panel(ax, labels, z_active, anchor_active, entry, title_prefix, z_inactive=None, anchor_inactive=None):
    n_modules = int(labels.max()) + 1
    colors = plt.cm.tab10(np.arange(max(n_modules, 2)) % 10)
    for m in range(n_modules):
        sel = labels == m
        ax.scatter(anchor_active[sel], z_active[sel], s=12, color=colors[m], label=f"M{m}", alpha=0.85)
    if z_inactive is not None and len(z_inactive):
        ax.scatter(anchor_inactive, z_inactive, s=16, marker="x", color="0.3", label=f"inactive ({len(z_inactive)})")
    an = entry.get("anatomy", {})
    ec = entry.get("excess_connectivity", {})
    ax.set(xlabel="geodesic distance from Area-25 anchor (mm)", ylabel="surface z (mm)")
    ax.set_title(f"{title_prefix} anatomy of the modules\nkNN purity {an.get('knn_purity', np.nan):.2f} "
                 f"(z={an.get('knn_purity_z', np.nan):.1f}; gate ≥{MIN_KNN_PURITY}); within/between distance {an.get('within_over_between_distance', np.nan):.2f}\n"
                 f"excess within-module connectivity after distance control: z={ec.get('z_stratified', np.nan):.1f}", fontsize=8.5)
    ax.legend(fontsize=7, markerscale=1.4, ncol=2)


def plot_module_roles(path: Path, run_name: str, record: dict[str, Any], arrays: dict[str, np.ndarray],
                      z_active: np.ndarray, anchor_active: np.ndarray, z_inactive: np.ndarray, anchor_inactive: np.ndarray) -> None:
    conventional = record["modules"].get("conventional_module", {})
    excess = record["modules"].get("distance_excess_active_module", {})
    fig, axs = plt.subplots(3, 3, figsize=(26, 19), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.08, wspace=0.04, hspace=0.06)

    if conventional.get("status") == "complete":
        _enrichment_panel(axs[0, 0], fig, arrays, conventional, "conventional_module", "1a. Conventional W_eff modules:")
        _information_panel(axs[0, 1], fig, arrays, conventional, "conventional_module", "2a. Conventional modules:")
        _anatomy_panel(axs[0, 2], arrays["conventional_module_labels_tested"], z_active, anchor_active, conventional, "3a. Conventional modules:", z_inactive, anchor_inactive)
    else:
        for ax in axs[0]:
            ax.text(0.5, 0.5, conventional.get("status", "conventional partition unavailable"), ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()

    if excess.get("status") == "complete":
        _enrichment_panel(axs[1, 0], fig, arrays, excess, "distance_excess_active_module", "1b. Distance-controlled modules (active units):")
        if "information_profiles" in excess:
            _information_panel(axs[1, 1], fig, arrays, excess, "distance_excess_active_module", "2b. Distance-controlled modules:")
        else:
            axs[1, 1].set_axis_off()
        _anatomy_panel(axs[1, 2], arrays["distance_excess_active_module_labels_tested"], z_active, anchor_active, excess, "3b. Distance-controlled modules:")
    else:
        for ax in axs[1]:
            ax.text(0.5, 0.5, excess.get("status", "distance-conditioned partition on active units unavailable"), ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_axis_off()

    fc = record["functional_clusters"]
    f_labels = arrays["functional_cluster_labels_active"]
    ax = axs[2, 0]
    for c in range(fc["n_clusters"]):
        sel = f_labels == c
        ax.scatter(anchor_active[sel], z_active[sel], s=12, color=plt.cm.Set2(c % 8), label=f"F{c} (n={fc['sizes'][c]}, prefers h{fc['preferred_future_horizon'][c]})", alpha=0.85)
    ari = fc["overlap_with_weight_modules_adjusted_rand"]
    ax.set(xlabel="geodesic distance from Area-25 anchor (mm)", ylabel="surface z (mm)")
    ax.set_title(f"4. Functional clusters (grouped by horizon profile, not weights)\nkNN purity {fc['anatomy']['knn_purity']:.2f} (z={fc['anatomy']['knn_purity_z']:.1f}); "
                 f"excess distance-conditioned connectivity within clusters z={fc['excess_connectivity']['z_stratified']:.1f} (p={fc['excess_connectivity']['p_stratified']:.3f})\n"
                 f"agreement with conventional weight modules (adjusted Rand) {'n/a' if ari is None else round(ari, 2)}", fontsize=8.5)
    ax.legend(fontsize=7, markerscale=1.4)
    ax = axs[2, 1]
    for c, centroid in enumerate(np.asarray(fc["centroid_profiles"])):
        ax.plot(range(PERIOD), centroid, "o-", color=plt.cm.Set2(c % 8), label=f"F{c}")
    ax.set(xlabel="normalized horizon", ylabel="mean normalised unit score", title="4. Functional-cluster horizon profiles", xticks=range(PERIOD))
    ax.legend(fontsize=8)

    ax = axs[2, 2]
    ax.set_axis_off()
    pat = record["pattern"]
    de = record.get("distance_excess_active_units_only", record["distance_excess_saved"])
    lines = [f"PATTERN {pat['pattern']}: {pat['label']}", "",
             f"relative (conveyor-type) coding present: {record['conveyor_present_input']}",
             f"weight modularity beyond distance (active units): {de.get('nontrivial_modules_beyond_distance')}",
             f"   p = {de.get('p', np.nan):.3f} (floor {de.get('p_resolution', np.nan):.3f}), z = {de.get('z_vs_null', np.nan):.1f}; sizes {de.get('module_sizes')}"]
    for name, spec in pat["partitions"].items():
        lines += ["", f"{name}:",
                  f"   horizon shape specialised: {spec['horizon_specialised']}  (after anatomy normalisation: {spec['horizon_specialised_after_anatomy_normalisation']})",
                  f"   information roles (future locations, doubly centred): {spec['information_specialised_future_locations']}  (stratified null: {spec['information_specialised_after_stratified_null']})",
                  f"   anatomically segregated: {spec['anatomically_segregated']}"]
    lines += ["", f"port module M{pat['port_module']['module']}: h0 (current location) enrichment {pat['port_module']['h0_enrichment']:.2f}",
              f"functional clusters anatomically segregated: {pat['functional_clusters_anatomically_segregated']}",
              f"functional clusters wired together beyond distance: {pat['functional_clusters_wired_beyond_distance']}",
              f"inactive units removed: {record['n_units'] - record['n_active_units']} of {record['n_units']}", "",
              "1 = conveyor without weight modularity; 2 = conveyor with functional modules anatomically intermixed;",
              "3 = representational + anatomical modular organisation. Exploratory; single seed per run."]
    import textwrap
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, 95, subsequent_indent="      ") or [""])
    ax.text(0.0, 1.0, "\n".join(wrapped), va="top", ha="left", fontsize=9, family="monospace", transform=ax.transAxes)
    fig.suptitle(f"Do recurrent modules support different future horizons or information roles?  {run_name}", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def replot_module_roles(out_dir: Path, run_name: str, surface_z: np.ndarray, anchor_distance_mm: np.ndarray) -> None:
    """Redraw the module-role figure from the saved json/npz (no recomputation)."""
    out_dir = Path(out_dir)
    record = json.loads((out_dir / OUTPUT_FILES[1]).read_text())
    with np.load(out_dir / OUTPUT_FILES[2]) as source:
        arrays = {key: source[key] for key in source.files}
    active = np.asarray(arrays["active_unit_mask"], bool)
    z, anchor = np.asarray(surface_z, float), np.asarray(anchor_distance_mm, float)
    plot_module_roles(out_dir / OUTPUT_FILES[0], run_name, record, arrays, z[active], anchor[active], z[~active], anchor[~active])
