#!/usr/bin/env python3
"""Lag subspaces identified in three ways: anatomy, gradient and mutual angles.

This library extends the decoder-gradient analysis
(``abcd_decoder_gradient.py``).  For every family of slots (step lag, goal
lag) and both estimates (raw activity, and activity from which the recent
observations have been removed) it identifies one subspace per slot with

A. ``joint``        the existing method: all slots are fitted together by
                    ``pysta.subspace_utils.find_orthogonal_subspaces`` with its
                    penalty on overlap between decoders (the call is
                    ``abcd_decoder_gradient.fit_relative_subspaces``, unchanged);
B. ``independent``  the same decoder, loss, optimiser and stopping rule, fitted
                    for one slot at a time with the overlap penalty set to zero,
                    so nothing in the fit can make slots orthogonal;
C. activity-based subspaces, with no decoder at all:
   ``pca_marginal`` PCA of the class means of activity for the slot's label
                    (lag-conditioned activity);
   ``pca_partial``  PCA of the part of activity uniquely explained by the
                    slot's label once the labels of every other slot have been
                    partialled out (lag-specific activity).  Future locations
                    at neighbouring lags are correlated variables, so the class
                    means of one lag contain the code of the others; the
                    partial variant removes that.

All methods use the same rows of the same activity for a given slot (verified
by row hashes).  For each one the module returns

* a unit contribution map per slot (mass summing to one over units), its centre
  of mass on the anatomical axes, the slope over future slots with the
  coordinate-permutation test, and the share inside the location-input band,
  all computed by the existing ``anatomy_summary``;
* an orthonormal basis per slot and the principal angles between slots, as a
  full-data matrix and as a split-half matrix whose diagonal is the angle
  between two estimates of the *same* slot (the floor set by estimation noise);
* two dimension-matched chance levels for every pair: random subspaces drawn
  from the covariance of the activity itself, and random subspaces in unit
  space.

The comparison with the untrained control goes through the existing
``compare_with_control`` (matched sampling verified from hashes).

Nothing here touches the model, the task or the training code.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pysta.subspace_utils as subspace_utils  # noqa: E402
from scripts.ABCD_task import abcd_decoder_gradient as core  # noqa: E402

SCHEMA = "subspace_methods/v1"
DECODER_METHODS = ("joint", "independent")
PCA_METHODS = ("pca_marginal", "pca_partial")
METHODS = DECODER_METHODS + PCA_METHODS
ESTIMATES = ("raw", "residualised")
METHOD_LABELS = {
    "joint": "A  joint decoders with overlap penalty (existing method)",
    "independent": "B  independent decoders, no overlap penalty",
    "pca_marginal": "C(i)  lag-conditioned PCA (class means of each lag)",
    "pca_partial": "C(ii)  lag-specific PCA (other lags partialled out)",
}
METHOD_SHORT = {"joint": "A joint", "independent": "B independent", "pca_marginal": "C(i) PCA marginal", "pca_partial": "C(ii) PCA partial"}
ESTIMATE_LABELS = {"raw": "raw activity (maze-matched)", "residualised": "recent observations removed"}
SURFACE_FILE = REPO_ROOT / "data/embedding/raw_surface_data/human/fs_lr32/surf/fs_lr32.l.midthickness.surf.gii"
SULC_FILE = REPO_ROOT / "data/embedding/raw_surface_data/human/fs_lr32/fs_lr32.l.sulc_data.func.gii"

DEFAULT_SETTINGS = {
    **core.DEFAULT_SETTINGS,
    # dimension of a subspace: smallest number of components reaching this share of its energy ...
    "subspace_energy": 0.9,
    # ... or a fixed number of components when > 0
    "fixed_dim": 0,
    "n_angle_null": 300,
    "n_pca_permutations": 200,
    # fit every method on two disjoint halves of the blocks (same-slot floor of the angle matrix)
    "angle_split_halves": True,
    "max_covariance_rows": 20000,
}
# settings that must agree between a checkpoint and its control (split halves only add the floor of the angle matrix)
METHOD_SETTINGS = ("subspace_energy", "fixed_dim", "n_angle_null", "n_pca_permutations", "max_covariance_rows")
# the orthogonality index is reported only where chance lies at least this many degrees above the same-slot floor
MIN_INDEX_GAP = 10.0


# ---------------------------------------------------------------------------
# rows: identical for every method
# ---------------------------------------------------------------------------


def prepare_slots(data, family, *, min_time, max_rows_per_slot, seed, residualise=False, row_filter=None):
    """Rows, activity and labels of every slot, selected exactly as the joint fit selects them.

    This repeats the row selection of ``core.fit_relative_subspaces`` (same
    validity rule, same named random stream for the subsample, same rule for
    dropping slots whose label is fixed by the residualisation strata), so the
    independent decoders and the PCA see the rows the joint fit sees.  The
    hashes it returns are compared with the joint fit's own hashes.
    """

    spec = data["families"][family]
    labels = spec["labels"]
    usable = data["time"] >= int(min_time)
    if row_filter is not None:
        usable = usable & row_filter
    residual_strata = data.get("stratum_residual", data["stratum"])
    source = core.residualise_on_strata(data["rates"], residual_strata, usable) if residualise else data["rates"]
    slots = []
    for column, slot in enumerate(spec["slots"]):
        valid = (labels[:, column] >= 0) & usable
        rows = np.flatnonzero(valid)
        if residualise and rows.size and not core.labels_vary_within_strata(labels[rows, column], residual_strata[rows]):
            continue
        if rows.size > int(max_rows_per_slot):
            rows = np.sort(core.named_rng(seed, family, slot, "subspace").choice(rows, int(max_rows_per_slot), replace=False))
        if rows.size < 60 or len(np.unique(labels[rows, column])) < 2:
            continue
        slots.append({
            "slot": int(slot), "column": int(column), "rows": rows,
            "rows_sha256": core.hash_arrays(data["block"][rows], data["time"][rows]),
        })
    return {"slots": slots, "source": source, "usable": usable, "labels": labels, "residualise": bool(residualise),
            "n_classes": int(data["n_classes"])}


def permutation_strata(data, rows, labels, residualise):
    """Strata within which a slot's labels are exchangeable under the null (as in ``core.decodability``)."""

    strata = (data.get("stratum_residual", data["stratum"]) if residualise else data["stratum"])[rows]
    if not core.labels_vary_within_strata(labels, strata):
        position = data.get("stratum_position")
        strata = position[rows] if position is not None else np.zeros(len(rows), dtype=np.int64)
    return strata


# ---------------------------------------------------------------------------
# B. independent decoders (same fitter, one slot at a time, no overlap penalty)
# ---------------------------------------------------------------------------


def fit_independent_decoders(prepared, *, seed, warmup=500, max_iters=2000):
    """One call of the maze fitter per slot with ``overlap_alpha = 0``.

    Loss, regularisers (L2 1e-3, L1 1e-4), optimiser, learning-rate, minimum
    and maximum number of iterations and stopping rule are those of the joint
    fit.  With a single slot and a zero overlap coefficient no term of the
    loss relates one slot to another, or one class decoder to another.
    """

    n_classes = prepared["n_classes"]
    decoders, accuracy = [], []
    for item in prepared["slots"]:
        rates = torch.tensor(prepared["source"][item["rows"]].T, dtype=torch.float32)
        targets = torch.nn.functional.one_hot(
            torch.tensor(prepared["labels"][item["rows"], item["column"]], dtype=torch.int64), num_classes=n_classes).T
        pairs = [[(0, item["slot"])]]
        torch_state = torch.random.get_rng_state()
        try:
            torch.manual_seed(int(seed))
            with core._prepared_subspace_data((pairs, pairs, [rates], [targets], n_classes)), contextlib.redirect_stdout(io.StringIO()):
                normalised, raw, biases = subspace_utils.find_orthogonal_subspaces(
                    None, slot_type="relative", return_all=True, warmup=int(warmup), max_iters=int(max_iters), overlap_alpha=0.0)
            accuracy.append(float(subspace_utils.calc_decoding_accs([rates], [targets], torch.tensor(raw), torch.tensor(biases))[0]))
        finally:
            torch.random.set_rng_state(torch_state)
        decoders.append(np.asarray(normalised[0], dtype=np.float64))
    return {"Csubs": np.asarray(decoders), "slots": [item["slot"] for item in prepared["slots"]],
            "n_rows": [int(item["rows"].size) for item in prepared["slots"]],
            "rows_sha256": [item["rows_sha256"] for item in prepared["slots"]], "training_accuracy": accuracy}


# ---------------------------------------------------------------------------
# subspace bases
# ---------------------------------------------------------------------------


def choose_dimension(energies, *, energy=0.9, fixed_dim=0, cap=None):
    """Number of leading components: fixed, or the fewest reaching ``energy`` of the total."""

    energies = np.asarray(energies, dtype=float)
    positive = int(np.sum(energies > 1e-12 * max(float(energies.max(initial=0.0)), 1e-300)))
    if positive == 0:
        return 0
    if int(fixed_dim) > 0:
        dimension = int(fixed_dim)
    else:
        cumulative = np.cumsum(energies[:positive]) / energies[:positive].sum()
        dimension = int(np.searchsorted(cumulative, float(energy) - 1e-12) + 1)
    dimension = min(dimension, positive)
    if cap is not None:
        dimension = min(dimension, int(cap))
    return max(dimension, 0)


def decoder_basis(decoders, present, *, energy=0.9, fixed_dim=0):
    """Orthonormal basis (rows) of the space spanned by one slot's class decoders.

    ``decoders`` is (classes, units), unit-normalised per class as the fitter
    returns it.  Classes that do not occur in the slot's rows are left out;
    the mean over classes is removed (a softmax decoder is defined up to a
    vector common to all classes).
    """

    matrix = np.asarray(decoders, dtype=float)[np.asarray(present, dtype=bool)]
    if matrix.shape[0] < 2:
        return None
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    dimension = choose_dimension(singular**2, energy=energy, fixed_dim=fixed_dim, cap=matrix.shape[0] - 1)
    if dimension == 0:
        return None
    return {"basis": vt[:dimension], "energies": singular**2, "dimension": int(dimension),
            "energy_captured": float((singular[:dimension]**2).sum() / (singular**2).sum())}


# ---------------------------------------------------------------------------
# C. activity-based subspaces: PCA of the activity explained by one slot's label
# ---------------------------------------------------------------------------


def _one_hot(labels, n_columns):
    labels = np.asarray(labels, dtype=np.int64)
    return scipy.sparse.csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), int(n_columns)))


def _covariate_basis(covariates, n_rows):
    """Orthonormal basis of the intercept plus one-hot codes of the other slots' labels (-1 = no such step)."""

    columns = [np.ones((n_rows, 1))]
    for values in covariates:
        values = np.asarray(values, dtype=np.int64)
        levels, codes = np.unique(values, return_inverse=True)
        if len(levels) > 1:
            columns.append(_one_hot(codes, len(levels)).toarray())
    design = np.concatenate(columns, axis=1)
    left, singular, _ = np.linalg.svd(design, full_matrices=False)
    return left[:, singular > 1e-8 * singular[0]]


def _explained_factor(onehot, counts, adjusted, covariate_basis):
    """Factor M (rank x units) with M'M = activity variance uniquely explained by the labels.

    ``adjusted`` is the activity with the covariates projected out.  With D the
    one-hot label matrix, D~ its part orthogonal to the covariates and
    G = D~'D~, the explained sum of squares is X~'D~ G^+ D~'X~, so
    M = G^{-1/2} D'X~ / sqrt(n) (D~'X~ = D'X~ because X~ is orthogonal to the
    covariates).
    """

    n_rows = onehot.shape[0]
    sums = np.asarray(onehot.T @ adjusted)                                 # (classes, units)
    projected = np.asarray(onehot.T @ covariate_basis)                     # (classes, covariate dims)
    gram = np.diag(counts.astype(float)) - projected @ projected.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    keep = eigenvalues > 1e-9 * max(float(eigenvalues.max()), 1.0)
    factor = (eigenvectors[:, keep] / np.sqrt(eigenvalues[keep])).T @ sums / np.sqrt(n_rows)
    return factor, int(keep.sum())


def lag_pca(activity, labels, n_classes, *, covariates=(), strata=None, n_permutations=200, rng=None,
            energy=0.9, fixed_dim=0, alpha=0.05):
    """Activity subspace associated with one slot's label.

    Without covariates this is PCA of the class means (between-class
    covariance, classes weighted by their frequency).  With covariates (the
    labels of the other slots on the same rows) it is PCA of the covariance
    uniquely explained by this slot's label in an additive model.

    Estimation noise inflates explained variance by ``rank/n`` times the
    residual covariance; that expectation is subtracted before the
    eigen-decomposition.  The number of dimensions that exceed a permutation
    null (labels permuted within ``strata``; statistic: the largest explained
    variance of the uncorrected factor) caps the dimension of the subspace.
    """

    activity = np.asarray(activity, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n_rows, n_units = activity.shape
    basis_z = _covariate_basis(covariates, n_rows)
    adjusted = activity - basis_z @ (basis_z.T @ activity)
    counts = np.bincount(labels, minlength=n_classes)
    onehot = _one_hot(labels, n_classes)
    factor, rank = _explained_factor(onehot, counts, adjusted, basis_z)
    explained = factor.T @ factor                                           # (units, units), rank <= classes - 1
    total = adjusted.T @ adjusted / n_rows
    dof = max(n_rows - basis_z.shape[1] - rank, 1)
    residual = (total - explained) * (n_rows / dof)
    corrected = explained - (rank / n_rows) * residual
    eigenvalues, eigenvectors = np.linalg.eigh(corrected)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    observed = np.sort(np.linalg.eigvalsh(factor @ factor.T))[::-1]         # uncorrected explained variances

    out = {
        "n_rows": int(n_rows), "rank": int(rank), "n_classes_present": int(np.sum(counts > 0)),
        "explained_variance_fraction": float(np.trace(explained) / max(np.trace(total), 1e-300)),
        "explained_variance_fraction_corrected": float(max(np.trace(corrected), 0.0) / max(np.trace(total), 1e-300)),
        "covariate_dimensions": int(basis_z.shape[1] - 1),
    }
    n_significant = None
    if n_permutations and rng is not None:
        strata = np.zeros(n_rows, dtype=np.int64) if strata is None else np.asarray(strata)
        null_top = np.empty(int(n_permutations))
        for index in range(int(n_permutations)):
            permuted = core.permute_within_strata(labels, strata, rng)
            null_factor, _ = _explained_factor(_one_hot(permuted, n_classes), counts, adjusted, basis_z)
            null_top[index] = np.linalg.eigvalsh(null_factor @ null_factor.T)[-1]
        threshold = float(np.quantile(null_top, 1.0 - float(alpha)))
        n_significant = int(np.sum(observed > threshold))
        out.update({
            "p_value": float((1 + np.sum(null_top >= observed[0])) / (1 + len(null_top))),
            "top_explained_variance": float(observed[0]), "null_top_explained_variance_q95": threshold,
            "n_significant_dimensions": n_significant,
        })
    positive = np.clip(eigenvalues, 0.0, None)
    dimension = choose_dimension(positive, energy=energy, fixed_dim=fixed_dim, cap=rank)
    if n_significant is not None and n_significant >= 1 and not int(fixed_dim) > 0:
        dimension = min(dimension, n_significant)
    out["dimension"] = int(dimension)
    if dimension == 0:
        out.update({"basis": None, "unit_amplitude": np.full(n_units, 1.0 / n_units), "energy_captured": 0.0, "no_positive_variance": True})
        return out
    basis = eigenvectors[:, :dimension].T
    out.update({
        "basis": basis, "energies": positive,
        "energy_captured": float(positive[:dimension].sum() / max(positive.sum(), 1e-300)),
        # amplitude of each unit's activity inside the retained components
        "unit_amplitude": np.sqrt((basis**2 * positive[:dimension, None]).sum(axis=0)),
    })
    return out


def fit_lag_pca(data, family, prepared, variant, *, seed, n_permutations, energy, fixed_dim, alpha, tag=""):
    """``lag_pca`` for every prepared slot (variant: ``pca_marginal`` or ``pca_partial``)."""

    fits = []
    for item in prepared["slots"]:
        rows = item["rows"]
        labels = prepared["labels"][rows, item["column"]]
        covariates = []
        if variant == "pca_partial":
            covariates = [prepared["labels"][rows, other["column"]] for other in prepared["slots"] if other["slot"] != item["slot"]]
        fit = lag_pca(
            prepared["source"][rows], labels, prepared["n_classes"], covariates=covariates,
            strata=permutation_strata(data, rows, labels, prepared["residualise"]), n_permutations=n_permutations,
            rng=core.named_rng(seed, family, item["slot"], variant, "pca-null", prepared["residualise"], tag),
            energy=energy, fixed_dim=fixed_dim, alpha=alpha)
        fit["slot"] = item["slot"]
        fits.append(fit)
    return fits


# ---------------------------------------------------------------------------
# principal angles and their chance levels
# ---------------------------------------------------------------------------


def principal_angles(basis_a, basis_b):
    """Principal angles in degrees between two subspaces given by orthonormal rows."""

    cosines = np.linalg.svd(np.asarray(basis_a) @ np.asarray(basis_b).T, compute_uv=False)
    return np.degrees(np.arccos(np.clip(cosines, 0.0, 1.0)))


def covariance_factor(activity, rows, *, max_rows, rng):
    """F with F F' = covariance of the activity rows (for activity-aligned random subspaces)."""

    rows = np.asarray(rows)
    if rows.size > int(max_rows):
        rows = np.sort(rng.choice(rows, int(max_rows), replace=False))
    sample = np.asarray(activity[rows], dtype=np.float64)
    sample = sample - sample.mean(axis=0, keepdims=True)
    covariance = sample.T @ sample / max(len(sample) - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    participation = float(eigenvalues.sum()**2 / max((eigenvalues**2).sum(), 1e-300))
    return eigenvectors * np.sqrt(eigenvalues), participation


class AngleNull:
    """Mean principal angle of random subspace pairs with given dimensions (cached per dimension pair)."""

    def __init__(self, factor, n_units, n_draws, rng):
        self.factor, self.n_units, self.n_draws, self.rng = factor, int(n_units), int(n_draws), rng
        self.cache = {}

    def _random_basis(self, dimension):
        sample = self.rng.standard_normal((self.n_units, dimension))
        if self.factor is not None:
            sample = self.factor @ sample
        return np.linalg.qr(sample)[0].T

    def draws(self, dim_a, dim_b):
        key = (min(dim_a, dim_b), max(dim_a, dim_b))
        if key not in self.cache:
            self.cache[key] = np.array([
                principal_angles(self._random_basis(key[0]), self._random_basis(key[1])).mean() for _ in range(self.n_draws)])
        return self.cache[key]


def _pair_statistics(observed, draws):
    return {
        "null_mean": float(draws.mean()), "null_sd": float(draws.std()),
        "null_q025": float(np.quantile(draws, 0.025)), "null_q975": float(np.quantile(draws, 0.975)),
        "z": float((observed - draws.mean()) / max(draws.std(), 1e-9)),
        "p_more_orthogonal": float((1 + np.sum(draws >= observed)) / (1 + len(draws))),
        "p_more_aligned": float((1 + np.sum(draws <= observed)) / (1 + len(draws))),
    }


def angle_analysis(bases, half_bases, slots, nulls):
    """Pairwise principal angles between slot subspaces with floors and chance levels.

    ``bases[i]`` is the basis of slot i from all rows (or None); ``half_bases``
    is None or two such lists from disjoint halves of the blocks.  Returned
    matrices are (slots, slots) in degrees, NaN where a subspace is missing:

    ``full``        mean principal angle between full-data subspaces
                    (diagonal NaN);
    ``split``       mean over the two orderings of the angle between slot i
                    from one half and slot j from the other; the diagonal is
                    the same-slot angle between halves, i.e. the floor;
    ``null_*``      mean of the dimension-matched chance level for the pair;
    ``index_*``     (angle - floor) / (chance - floor) on the split matrix:
                    0 = as close as two estimates of one subspace, 1 = as far
                    apart as random subspaces.  NaN where chance is less than
                    ``MIN_INDEX_GAP`` degrees above the floor, i.e. where the
                    subspaces are estimated too unreliably to tell the two
                    apart.
    """

    n = len(slots)
    dims = [None if b is None else int(b.shape[0]) for b in bases]
    full = np.full((n, n), np.nan)
    minimum = np.full((n, n), np.nan)
    out = {"slots": [int(s) for s in slots], "dimensions": dims, "pairs": []}
    null_full = {name: np.full((n, n), np.nan) for name in nulls}
    for i in range(n):
        for j in range(i + 1, n):
            if bases[i] is None or bases[j] is None:
                continue
            angles = principal_angles(bases[i], bases[j])
            full[i, j] = full[j, i] = angles.mean()
            minimum[i, j] = minimum[j, i] = angles.min()
            pair = {"slots": [int(slots[i]), int(slots[j])], "dimensions": [dims[i], dims[j]],
                    "angles": [float(a) for a in angles], "mean_angle": float(angles.mean()),
                    "alignment": float(np.mean(np.cos(np.radians(angles))**2))}
            for name, null in nulls.items():
                draws = null.draws(dims[i], dims[j])
                pair[name] = _pair_statistics(float(angles.mean()), draws)
                null_full[name][i, j] = null_full[name][j, i] = draws.mean()
            out["pairs"].append(pair)
    out["full"] = full
    out["full_min_angle"] = minimum
    for name in nulls:
        out[f"null_{name}_full"] = null_full[name]
    if half_bases is not None:
        split = np.full((n, n), np.nan)
        null_split = {name: np.full((n, n), np.nan) for name in nulls}
        half_dims = [[None if b is None else int(b.shape[0]) for b in half] for half in half_bases]
        for i in range(n):
            for j in range(i, n):
                values, chance = [], {name: [] for name in nulls}
                for first, second in ((0, 1), (1, 0)):
                    a, b = half_bases[first][i], half_bases[second][j]
                    if a is None or b is None:
                        continue
                    values.append(principal_angles(a, b).mean())
                    for name, null in nulls.items():
                        chance[name].append(null.draws(a.shape[0], b.shape[0]).mean())
                if values:
                    split[i, j] = split[j, i] = float(np.mean(values))
                    for name in nulls:
                        null_split[name][i, j] = null_split[name][j, i] = float(np.mean(chance[name]))
        out["split"] = split
        out["half_dimensions"] = half_dims
        floor = np.diag(split)
        pair_floor = 0.5 * (floor[:, None] + floor[None, :])
        for name in nulls:
            out[f"null_{name}_split"] = null_split[name]
            gap = null_split[name] - pair_floor
            with np.errstate(invalid="ignore", divide="ignore"):
                index = np.where(gap >= MIN_INDEX_GAP, (split - pair_floor) / gap, np.nan)
            index[np.eye(n, dtype=bool)] = np.nan
            out[f"index_{name}"] = index
    return out


def summarise_angles(analysis, gate_slots):
    """Averages over pairs of future slots (and over pairs of gated future slots)."""

    slots = analysis["slots"]
    future = [i for i, s in enumerate(slots) if s >= 1]
    gated = [i for i, s in enumerate(slots) if s >= 1 and s in set(gate_slots)]

    def mean_pairs(matrix, members):
        values = [matrix[i, j] for a, i in enumerate(members) for j in members[a + 1:]]
        values = [v for v in values if np.isfinite(v)]
        return float(np.mean(values)) if values else None

    def mean_diagonal(matrix, members):
        values = [matrix[i, i] for i in members if np.isfinite(matrix[i, i])]
        return float(np.mean(values)) if values else None

    def by_distance(matrix, members):
        grouped = {}
        for a, i in enumerate(members):
            for j in members[a + 1:]:
                if np.isfinite(matrix[i, j]):
                    grouped.setdefault(abs(slots[i] - slots[j]), []).append(matrix[i, j])
        return {str(distance): float(np.mean(values)) for distance, values in sorted(grouped.items())}

    summary = {}
    for label, members in (("future", future), ("gated_future", gated)):
        entry = {"n_slots": len(members), "full_mean_angle": mean_pairs(analysis["full"], members),
                 "full_angle_by_lag_distance": by_distance(analysis["full"], members)}
        for key in analysis:
            if key.startswith("null_") and key.endswith("_full"):
                entry[key + "_mean"] = mean_pairs(analysis[key], members)
        if "split" in analysis:
            entry["split_mean_angle"] = mean_pairs(analysis["split"], members)
            entry["split_angle_by_lag_distance"] = by_distance(analysis["split"], members)
            entry["same_slot_floor"] = mean_diagonal(analysis["split"], members)
            for key in analysis:
                if key.startswith("index_") or (key.startswith("null_") and key.endswith("_split")):
                    entry[key + "_mean"] = mean_pairs(analysis[key], members)
        summary[label] = entry
    return summary


# ---------------------------------------------------------------------------
# all methods on one dataset
# ---------------------------------------------------------------------------


def _decoder_bases(fit, prepared, settings):
    bases, info = [], []
    for index, item in enumerate(prepared["slots"]):
        present = np.bincount(prepared["labels"][item["rows"], item["column"]], minlength=prepared["n_classes"]) > 0
        basis = decoder_basis(fit["Csubs"][index], present, energy=settings["subspace_energy"], fixed_dim=settings["fixed_dim"])
        bases.append(None if basis is None else basis["basis"])
        info.append(None if basis is None else {"dimension": basis["dimension"], "energy_captured": basis["energy_captured"]})
    return bases, info


def _fit_method(method, data, family, prepared, settings, *, row_filter, tag):
    """Fit one method on prepared rows; returns (weights, bases, record)."""

    seed = int(settings["seed"])
    if method in DECODER_METHODS:
        if method == "joint":
            fit = core.fit_relative_subspaces(
                data, family, min_time=settings["min_time"], max_rows_per_slot=prepared["max_rows"], seed=seed,
                row_filter=row_filter, residualise=prepared["residualise"],
                warmup=settings["subspace_warmup"], max_iters=settings["subspace_max_iters"])
            if fit is None:
                return None
            if fit["rows_sha256"] != [item["rows_sha256"] for item in prepared["slots"]]:
                raise RuntimeError("the joint fit and the other methods did not receive the same rows")
        else:
            fit = fit_independent_decoders(prepared, seed=seed, warmup=settings["subspace_warmup"], max_iters=settings["subspace_max_iters"])
        weights = core.unit_mass(fit["Csubs"])
        bases, info = _decoder_bases(fit, prepared, settings)
        record = {"slots": fit["slots"], "n_rows": fit["n_rows"], "rows_sha256": fit["rows_sha256"],
                  "training_accuracy": fit["training_accuracy"], "subspace": info}
        return weights, bases, record
    fits = fit_lag_pca(
        data, family, prepared, method, seed=seed, n_permutations=settings["n_pca_permutations"],
        energy=settings["subspace_energy"], fixed_dim=settings["fixed_dim"], alpha=settings["alpha"], tag=tag)
    amplitude = np.stack([fit["unit_amplitude"] for fit in fits])
    weights = amplitude / amplitude.sum(axis=1, keepdims=True)
    record = {
        "slots": [fit["slot"] for fit in fits], "n_rows": [fit["n_rows"] for fit in fits],
        "rows_sha256": [item["rows_sha256"] for item in prepared["slots"]],
        "subspace": [{key: fit.get(key) for key in (
            "dimension", "energy_captured", "rank", "explained_variance_fraction", "explained_variance_fraction_corrected",
            "p_value", "n_significant_dimensions", "top_explained_variance", "null_top_explained_variance_q95",
            "covariate_dimensions", "no_positive_variance")} for fit in fits],
    }
    return weights, [fit["basis"] for fit in fits], record


def analyse_methods(data, axes, band, settings, *, methods=METHODS, progress=None):
    """Decodability once, then every method on both estimates, with anatomy and angles.

    Returns ``(result, arrays)``.  ``result["families"][family]`` holds the
    shared decodability and, per estimate and method, the slot list, the row
    hashes, the anatomy summary and the angle analysis; ``arrays`` holds the
    unit maps (``<family>__<estimate>__<method>__weights``), the slot lists
    and the angle matrices.
    """

    def say(message):
        if progress is not None:
            progress(message)

    settings = {**DEFAULT_SETTINGS, **settings}
    seed = int(settings["seed"])
    band = np.asarray(band, dtype=bool)
    result = {
        "schema": SCHEMA, "settings": dict(settings), "settings_sha256": core.settings_signature(settings),
        "collection": data["collection"], "stratum_definition": data.get("stratum_definition"),
        "residual_stratum_definition": data.get("stratum_residual_definition", data.get("stratum_definition")),
        "n_units": int(data["rates"].shape[1]), "axes": sorted(axes), "methods": list(methods), "families": {},
    }
    arrays = {f"axis_{name}": np.asarray(axis, dtype=float) for name, axis in axes.items()}
    arrays["band"] = band
    n_units = int(data["rates"].shape[1])
    halves = [(data["block"] % 2) == half for half in (0, 1)] if settings["angle_split_halves"] else []

    for family, spec in data["families"].items():
        started = time.time()
        entries = core.decodability(
            data, family, min_time=settings["min_time"], n_permutations=settings["n_label_permutations"],
            ridge_lambda=settings["ridge_lambda"], logistic_C=settings["logistic_C"], seed=seed)
        say(f"{family}: decodability done in {time.time() - started:.0f} s")
        decodable_future = [e["slot"] for e in entries if e["slot"] >= 1 and e.get("p_value") is not None and e["p_value"] < settings["alpha"]]
        family_result = {"label": spec["label"], "slots": [int(s) for s in spec["slots"]], "decodability": entries,
                         "decodable_future_slots": decodable_future, "estimates": {}}
        for estimate in ESTIMATES:
            residualise = estimate == "residualised"
            if residualise and not settings.get("residualised", True):
                continue
            prepared = prepare_slots(data, family, min_time=settings["min_time"], max_rows_per_slot=settings["max_rows_per_slot"],
                                     seed=seed, residualise=residualise)
            if len(prepared["slots"]) < 2:
                family_result["estimates"][estimate] = None
                continue
            prepared["max_rows"] = settings["max_rows_per_slot"]
            prepared_halves = []
            for half in halves:
                item = prepare_slots(data, family, min_time=settings["min_time"], max_rows_per_slot=settings["max_rows_per_slot"] // 2,
                                     seed=seed, residualise=residualise, row_filter=half)
                item["max_rows"] = settings["max_rows_per_slot"] // 2
                prepared_halves.append(item)
            slots = [item["slot"] for item in prepared["slots"]]
            halves_usable = bool(prepared_halves) and all([i["slot"] for i in p["slots"]] == slots for p in prepared_halves)

            factor, participation = covariance_factor(
                prepared["source"], np.flatnonzero(prepared["usable"]), max_rows=settings["max_covariance_rows"],
                rng=core.named_rng(seed, family, estimate, "covariance"))
            nulls = {
                "activity": AngleNull(factor, n_units, settings["n_angle_null"], core.named_rng(seed, family, estimate, "angle-null-activity")),
                "isotropic": AngleNull(None, n_units, settings["n_angle_null"], core.named_rng(seed, family, estimate, "angle-null-isotropic")),
            }
            estimate_result = {"slots": slots, "activity_participation_ratio": participation,
                               "split_halves": halves_usable, "methods": {}}
            for method in methods:
                started = time.time()
                fitted = _fit_method(method, data, family, prepared, settings, row_filter=None, tag="full")
                if fitted is None:
                    estimate_result["methods"][method] = None
                    continue
                weights, bases, record = fitted
                half_bases = None
                if halves_usable:
                    half_bases = []
                    for index, half_prepared in enumerate(prepared_halves):
                        half_fit = _fit_method(method, data, family, half_prepared, settings, row_filter=halves[index], tag=f"half{index}")
                        half_bases.append(None if half_fit is None else half_fit[1])
                    if any(b is None for b in half_bases):
                        half_bases = None
                # one gate for every method: is the slot's label decodable at all (current location held out)?
                gate = list(decodable_future)
                record["gate"] = "future slots decodable above the label-permutation null with the current location held out"
                record["gated_future_slots"] = gate
                if method in PCA_METHODS:
                    # reported beside the gate: slots whose label-related activity exceeds its own permutation null
                    record["pca_significant_slots"] = [
                        s for s, sub in zip(record["slots"], record["subspace"])
                        if sub.get("p_value") is not None and sub["p_value"] < settings["alpha"]]
                record["anatomy"] = core.anatomy_summary(
                    weights, record["slots"], axes, band, gate,
                    lambda *names: core.named_rng(seed, family, "axis", estimate, method, *names), settings["n_axis_permutations"])
                angles = angle_analysis(bases, half_bases, record["slots"], nulls)
                record["angles"] = {key: value for key, value in angles.items() if not isinstance(value, np.ndarray)}
                record["angle_summary"] = summarise_angles(angles, gate)
                prefix = f"{family}__{estimate}__{method}"
                arrays[f"{prefix}__weights"] = weights
                arrays[f"{prefix}__slots"] = np.asarray(record["slots"])
                for key, value in angles.items():
                    if isinstance(value, np.ndarray):
                        arrays[f"{prefix}__angles_{key}"] = value
                estimate_result["methods"][method] = record
                say(f"{family} [{estimate}] {method}: done in {time.time() - started:.0f} s")
            family_result["estimates"][estimate] = estimate_result
        result["families"][family] = family_result
    return result, arrays


# ---------------------------------------------------------------------------
# comparison with the untrained control (existing criteria, per method)
# ---------------------------------------------------------------------------


def method_view(result, arrays, method):
    """Present one method in the layout ``core.compare_with_control`` expects."""

    view = {key: result[key] for key in ("schema", "settings", "collection", "axes")}
    view["checkpoint"] = result.get("checkpoint")
    view["families"] = {}
    view_arrays = {key: value for key, value in arrays.items() if key.startswith("axis_") or key == "band"}
    for family, entry in result["families"].items():
        raw = (entry["estimates"].get("raw") or {}).get("methods", {}).get(method)
        if raw is None:
            continue
        family_view = {"decodability": entry["decodability"], "decodable_future_slots": raw["gated_future_slots"],
                       "anatomy": raw["anatomy"], "subspaces": {"slots": raw["slots"], "rows_sha256": raw["rows_sha256"]}}
        view_arrays[f"{family}_weights"] = arrays[f"{family}__raw__{method}__weights"]
        view_arrays[f"{family}_slots"] = arrays[f"{family}__raw__{method}__slots"]
        residual = (entry["estimates"].get("residualised") or {}).get("methods", {}).get(method)
        if residual is not None:
            family_view["anatomy_residualised"] = residual["anatomy"]
            family_view["subspaces_residualised"] = {"slots": residual["slots"], "rows_sha256": residual["rows_sha256"]}
            view_arrays[f"{family}_weights_residualised"] = arrays[f"{family}__residualised__{method}__weights"]
            view_arrays[f"{family}_slots_residualised"] = arrays[f"{family}__residualised__{method}__slots"]
        view["families"][family] = family_view
    return view, view_arrays


def compare_methods_with_control(result, arrays, control, control_arrays):
    """The existing three criteria (``core.compare_with_control``) for every method.

    Every method is judged with the same gate (decodable future slots), the
    same slope test and the same paired comparison with the untrained control
    under matched sampling; only the unit maps differ.
    """

    if not all(result["settings"].get(k) == control["settings"].get(k) for k in METHOD_SETTINGS):
        raise ValueError("checkpoint and control analyses used different subspace-method settings")
    out = {"same_method_settings": True, "methods": {}}
    for method in result["methods"]:
        view, view_arrays = method_view(result, arrays, method)
        control_view, control_view_arrays = method_view(control, control_arrays, method)
        if not view["families"]:
            continue
        out["methods"][method] = core.compare_with_control(view, view_arrays, control_view, control_view_arrays)
    out["matched_sampling"] = next(iter(out["methods"].values()))["matched_sampling"] if out["methods"] else None
    return out


# ---------------------------------------------------------------------------
# cortical surface maps and figures
# ---------------------------------------------------------------------------


def load_sheet_geometry(model):
    """Medial-surface geometry of the sheet: every unit is a vertex of the fsLR midthickness surface.

    Returns None for synthetic embeddings.  The map is drawn in the sagittal
    plane (anterior to the right, dorsal up); the vertical coordinate is the
    surface z used for the gradient.  Every face of the sheet faces medially,
    so the projection hides no unit.
    """

    embedding_dir = Path(model._embedding_dir()) if hasattr(model, "_embedding_dir") else None
    return sheet_geometry_from_directory(embedding_dir)


def sheet_geometry_from_directory(embedding_dir):
    """Geometry from an embedding directory (None if it has no surface mapping)."""

    if embedding_dir is None:
        return None
    embedding_dir = Path(embedding_dir)
    if not (embedding_dir / "vertex_to_cluster.npy").is_file() or not SURFACE_FILE.is_file():
        return None
    import nibabel as nib

    coords, faces = nib.load(str(SURFACE_FILE)).agg_data()
    coords, faces = np.asarray(coords, dtype=float), np.asarray(faces, dtype=np.int64)
    unit_of_vertex = np.load(embedding_dir / "vertex_to_cluster.npy").astype(np.int64).reshape(-1)
    in_sheet = unit_of_vertex >= 0
    sheet_faces = faces[in_sheet[faces].all(axis=1)]
    y, z = coords[:, 1], coords[:, 2]
    margin = 9.0
    lower = np.array([y[in_sheet].min() - margin, z[in_sheet].min() - margin])
    upper = np.array([y[in_sheet].max() + margin, z[in_sheet].max() + margin])
    triangles = coords[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    centre = triangles.mean(axis=1)
    context = ((normals[:, 0] > 0) & (centre[:, 0] > -22.0) & (centre[:, 1] > lower[0]) & (centre[:, 1] < upper[0])
               & (centre[:, 2] > lower[1]) & (centre[:, 2] < upper[1]) & ~in_sheet[faces].all(axis=1))
    context_faces = faces[context][np.argsort(centre[context, 0])]
    shade = np.zeros(len(coords))
    if SULC_FILE.is_file():
        shade = np.asarray(nib.load(str(SULC_FILE)).darrays[0].data, dtype=float).reshape(-1)
    return {"y": y, "z": z, "unit_of_vertex": unit_of_vertex, "faces": sheet_faces, "context_faces": context_faces,
            "shade": shade, "limits": (lower, upper)}


def band_outline(geometry, band):
    """Boundary segments of the set of faces whose three units all belong to the band."""

    faces = geometry["faces"]
    inside = np.asarray(band, dtype=bool)[geometry["unit_of_vertex"][faces]].all(axis=1)
    edges = {}
    for face in faces[inside]:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (min(a, b), max(a, b))
            edges[key] = edges.get(key, 0) + 1
    return [[(geometry["y"][a], geometry["z"][a]), (geometry["y"][b], geometry["z"][b])] for (a, b), count in edges.items() if count == 1]


def plot_unit_map(axis, values, geometry, *, vmax, band=None, centre_of_mass=None, cmap="magma_r", title=None):
    """Draw unit values (one per unit) on the medial surface patch of the sheet."""

    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection

    y, z = geometry["y"], geometry["z"]
    if len(geometry["context_faces"]):
        context = mtri.Triangulation(y, z, triangles=geometry["context_faces"])
        shade = geometry["shade"][geometry["context_faces"]].mean(axis=1)
        scale = max(float(np.abs(shade).max()), 1e-9)                       # light greys: sulcal depth as relief only
        axis.tripcolor(context, facecolors=shade, cmap="Greys", vmin=-1.8 * scale, vmax=6.2 * scale, edgecolors="none", rasterized=True)
    vertex_values = np.zeros(len(y))
    in_sheet = geometry["unit_of_vertex"] >= 0
    vertex_values[in_sheet] = np.asarray(values, dtype=float)[geometry["unit_of_vertex"][in_sheet]]
    sheet = mtri.Triangulation(y, z, triangles=geometry["faces"])
    image = axis.tripcolor(sheet, vertex_values, shading="gouraud", cmap=cmap, vmin=0.0, vmax=vmax, rasterized=True)
    if band is not None:
        axis.add_collection(LineCollection(band_outline(geometry, band), colors="tab:cyan", linewidths=0.9))
    lower, upper = geometry["limits"]
    if centre_of_mass is not None:
        axis.plot([lower[0] + 1.0, lower[0] + 6.0], [centre_of_mass, centre_of_mass], color="k", lw=1.6, solid_capstyle="butt")
    axis.set_xlim(lower[0], upper[0])
    axis.set_ylim(lower[1], upper[1])
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    if title:
        axis.set_title(title, fontsize=8)
    return image


def _annotated_heatmap(axis, matrix, slots, *, chance=None, title="", dims=None, vmin=0.0, vmax=90.0):
    image = axis.imshow(matrix, vmin=vmin, vmax=vmax, cmap="viridis")
    labels = [f"{s}" if dims is None or dims[i] is None else f"{s}\n(d={dims[i]})" for i, s in enumerate(slots)]
    axis.set_xticks(range(len(slots)))
    axis.set_yticks(range(len(slots)))
    axis.set_xticklabels(labels, fontsize=6.5)
    axis.set_yticklabels([str(s) for s in slots], fontsize=7)
    for i in range(len(slots)):
        for j in range(len(slots)):
            if np.isfinite(matrix[i, j]):
                text = f"{matrix[i, j]:.0f}"
                if chance is not None and i != j and np.isfinite(chance[i, j]):
                    text += f"\n({chance[i, j]:.0f})"
                axis.text(j, i, text, ha="center", va="center", fontsize=6.3,
                          color="w" if matrix[i, j] < 0.55 * vmax else "k")
    axis.set_title(title, fontsize=7.5)
    return image


def plot_method_comparison(path, result, arrays, family, estimate, geometry, *, controls=(), comparisons=(),
                           methods=METHODS, axis_name="surface_z_mm", title=""):
    """One row per method: unit maps on the surface, centre of mass against lag, angle heatmaps.

    ``controls`` is a sequence of ``(label, result, arrays)`` for untrained
    networks analysed under matched sampling; the first one supplies the
    control heatmap.  ``comparisons`` are the matching outputs of
    ``compare_methods_with_control`` (same order).
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entry = result["families"][family]
    estimate_result = entry["estimates"].get(estimate)
    if estimate_result is None:
        return False
    methods = [m for m in methods if estimate_result["methods"].get(m) is not None]
    fitted = {int(s) for m in methods for s in estimate_result["methods"][m]["slots"]}
    all_slots = [s for s in entry["slots"] if s in fitted]
    n_maps = len(all_slots)
    axis_name = axis_name if f"axis_{axis_name}" in arrays else sorted(k[5:] for k in arrays if k.startswith("axis_"))[0]
    coordinate = arrays[f"axis_{axis_name}"]
    band = arrays["band"]
    n_units = len(coordinate)
    has_control = len(controls) > 0
    n_columns = n_maps + 2 + (1 if has_control else 0)
    width_ratios = [1.0] * n_maps + [1.9, 1.75] + ([1.75] if has_control else [])
    figure = plt.figure(figsize=(1.75 * n_maps + 4.3 + 3.8 + (3.8 if has_control else 0), 3.25 * len(methods) + 1.1))
    grid = figure.add_gridspec(len(methods), n_columns, width_ratios=width_ratios, hspace=0.42, wspace=0.28,
                               left=0.035, right=0.985, top=1 - 0.95 / (3.25 * len(methods) + 1.1), bottom=0.9 / (3.25 * len(methods) + 1.1))
    unit_word = {"step_lag": "move", "goal_lag": "goal"}.get(family, "slot")
    lag_word = {"step_lag": "d", "goal_lag": "h"}.get(family, "slot ")

    for row, method in enumerate(methods):
        record = estimate_result["methods"][method]
        prefix = f"{family}__{estimate}__{method}"
        weights, slots = arrays[f"{prefix}__weights"], [int(s) for s in arrays[f"{prefix}__slots"]]
        relative = weights * n_units                                         # 1 = every unit contributes equally
        vmax = float(np.quantile(relative, 0.995))
        anatomy = record["anatomy"]["axes"][axis_name]
        gate = set(record["gated_future_slots"])
        image = None
        for column, slot in enumerate(all_slots):
            panel = figure.add_subplot(grid[row, column])
            if slot not in slots or geometry is None:
                panel.axis("off")
                panel.text(0.5, 0.5, "not fitted" if slot not in slots else "no surface\ngeometry",
                           ha="center", va="center", fontsize=7, color="0.4", transform=panel.transAxes)
                continue
            index = slots.index(slot)
            marker = "" if slot == 0 else (" *" if slot in gate else " (n.s.)")
            if method in PCA_METHODS and slot not in record.get("pca_significant_slots", []):
                marker += " †"
            image = plot_unit_map(panel, relative[index], geometry, vmax=vmax, band=band,
                                  centre_of_mass=anatomy["centre_of_mass"][index] if axis_name == "surface_z_mm" else None,
                                  title=f"{lag_word} = {slot}{marker}\nband {record['anatomy']['band_mass_fraction'][index]:.2f}")
            if column == 0:
                panel.text(-0.06, 0.5, "ventral  →  dorsal", rotation=90, ha="center", va="center", fontsize=6.5, transform=panel.transAxes)
        title_y = grid[row, 0].get_position(figure).y1 + 0.42 / figure.get_figheight()
        if image is not None:
            colour_axis = figure.add_axes([0.40, title_y + 0.004, 0.08, 0.0055])
            bar = figure.colorbar(image, cax=colour_axis, orientation="horizontal")
            bar.ax.tick_params(labelsize=6, pad=1)
            figure.text(0.395, title_y + 0.0065, "contribution (1 = uniform)", fontsize=6.5, ha="right", va="center")

        panel = figure.add_subplot(grid[row, n_maps])
        panel.axhline(anatomy["uniform_centre_of_mass"], color="0.7", lw=0.8)
        panel.plot(slots, anatomy["centre_of_mass"], "o-", color="tab:blue", label="network", zorder=3)
        for index, slot in enumerate(slots):
            if slot >= 1 and slot not in gate:
                panel.plot(slot, anatomy["centre_of_mass"][index], "o", color="tab:blue", mfc="w", zorder=4)
        for number, (label, control, control_arrays) in enumerate(controls):
            key = f"{prefix}__weights"
            if key in control_arrays:
                control_slots = [int(s) for s in control_arrays[f"{prefix}__slots"]]
                panel.plot(control_slots, control_arrays[key] @ coordinate, "s--", color="tab:orange", ms=3.5, lw=1,
                           alpha=0.9, label="untrained" if number == 0 else None)
        text = ""
        future = anatomy["future_slots"]
        if future:
            text = f"slope {future['slope']:+.2f} mm/{unit_word}, p={future['p_two_sided']:.4f}"
        differences = []
        for comparison in comparisons:
            paired = ((comparison or {}).get("methods", {}).get(method, {}).get("families", {}).get(family, {}).get("axes", {}).get(axis_name))
            if paired is None:
                continue
            block = paired.get("residualised") if estimate == "residualised" else paired
            if block and block.get("future_slots"):
                differences.append((block["future_slots"]["difference"], block["future_slots"]["p_one_sided_greater"], block["gradient_supported"]))
        if differences:
            text += "\nvs untrained: " + ", ".join(f"{d:+.2f} (p={p:.3f})" for d, p, _ in differences)
            text += "\nsupported: " + ", ".join(str(s) for _, _, s in differences)
        panel.set_title(text, fontsize=7.5)
        panel.set_xlabel(f"future lag {lag_word.strip()} ({unit_word}s ahead)", fontsize=8)
        panel.set_ylabel(f"centre of mass, {axis_name.replace('_', ' ')}", fontsize=8)
        panel.set_xticks(all_slots)
        panel.tick_params(labelsize=7)
        panel.legend(frameon=False, fontsize=6.5, loc="best")
        figure.text(0.035, title_y, METHOD_LABELS[method], fontsize=10, fontweight="bold", ha="left", va="bottom")

        for offset, (source_arrays, source_record, label) in enumerate(
                [(arrays, record, "network")] + ([(controls[0][2], ((controls[0][1]["families"][family]["estimates"].get(estimate) or {}).get("methods", {}).get(method)), "untrained")] if has_control else [])):
            panel = figure.add_subplot(grid[row, n_maps + 1 + offset])
            split_key, full_key = f"{prefix}__angles_split", f"{prefix}__angles_full"
            if source_record is None or full_key not in source_arrays:
                panel.axis("off")
                continue
            source_slots = [int(s) for s in source_arrays[f"{prefix}__slots"]]
            use_split = split_key in source_arrays
            matrix = source_arrays[split_key if use_split else full_key]
            chance = source_arrays.get(f"{prefix}__angles_null_activity_{'split' if use_split else 'full'}")
            summary = source_record["angle_summary"]["future"]
            note = "enforced by the fit" if method == "joint" else "not enforced"
            heading = (f"{label}: principal angles (deg), {note}\n"
                       + (f"future pairs {summary['split_mean_angle']:.0f}, same-lag floor {summary['same_slot_floor']:.0f}, "
                          f"chance {summary['null_activity_split_mean']:.0f} / {summary['null_isotropic_split_mean']:.0f}"
                          if use_split and summary.get("split_mean_angle") is not None else
                          (f"future pairs {summary['full_mean_angle']:.0f}" if summary.get("full_mean_angle") is not None else "")))
            image = _annotated_heatmap(panel, matrix, source_slots, chance=chance, title=heading,
                                       dims=source_record["angles"]["dimensions"])
            panel.set_xlabel(f"lag {lag_word.strip()}", fontsize=7)
    collection = result["collection"]
    figure.suptitle(
        f"{title}   {family.replace('_', ' ')}   estimate: {ESTIMATE_LABELS[estimate]}   "
        f"blocks {collection['n_completed_blocks']}/{collection['n_blocks']}", fontsize=11, y=0.995)
    figure.text(
        0.035, 0.004,
        "Maps: unit contribution to the slot's subspace on the medial surface of the sheet (cyan outline = location-input band; black tick = centre of mass along z; "
        "* = the slot's label is decodable above its permutation null on held-out data, n.s. = it is not; † = no label-related activity above its permutation null).\n"
        "Centre-of-mass panels: filled = decodable slot; orange = untrained network(s) under matched sampling.  Heatmaps: mean principal angle between slot subspaces; "
        "off-diagonal cells show the angle and, in brackets, the chance level for activity-aligned random subspaces of the same dimensions;\n"
        "with split halves the diagonal is the angle between two estimates of the same slot (floor).  'chance a / b' = activity-aligned / isotropic random subspaces.",
        fontsize=6.8, va="bottom")
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return True


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


def summary_rows(result, comparisons=(), control_labels=(), axis_names=None):
    """Flat table: one row per family, estimate, method and axis."""

    rows = []
    for family, entry in result["families"].items():
        for estimate, estimate_result in entry["estimates"].items():
            if estimate_result is None:
                continue
            for method, record in estimate_result["methods"].items():
                if record is None:
                    continue
                for axis_name, axis in record["anatomy"]["axes"].items():
                    if axis_names is not None and axis_name not in axis_names:
                        continue
                    future, gated = axis["future_slots"], axis["decodable_future_slots"]
                    outside = axis.get("outside_band", {}).get("future_slots")
                    row = {
                        "family": family, "estimate": estimate, "method": method, "axis": axis_name,
                        "slots": " ".join(str(s) for s in record["slots"]),
                        "gated_future_slots": " ".join(str(s) for s in record["gated_future_slots"]),
                        "dimensions": " ".join("-" if d is None else str(d) for d in record["angles"]["dimensions"]),
                        "centre_of_mass": " ".join(f"{v:.2f}" for v in axis["centre_of_mass"]),
                        "band_share": " ".join(f"{v:.3f}" for v in record["anatomy"]["band_mass_fraction"]),
                        "slope_future": future["slope"] if future else None,
                        "slope_future_p": future["p_two_sided"] if future else None,
                        "slope_gated": gated["slope"] if gated else None,
                        "slope_gated_p": gated["p_two_sided"] if gated else None,
                        "slope_outside_band": outside["slope"] if outside else None,
                        "slope_outside_band_p": outside["p_two_sided"] if outside else None,
                    }
                    summary = record["angle_summary"]["future"]
                    for key in ("full_mean_angle", "split_mean_angle", "same_slot_floor", "null_activity_split_mean",
                                "null_isotropic_split_mean", "index_activity_mean", "index_isotropic_mean",
                                "null_activity_full_mean", "null_isotropic_full_mean"):
                        row[f"angle_{key}"] = summary.get(key)
                    for label, comparison in zip(control_labels, comparisons):
                        paired = ((comparison or {}).get("methods", {}).get(method, {}).get("families", {}).get(family, {})
                                  .get("axes", {}).get(axis_name))
                        if paired is None:
                            continue
                        block = paired.get("residualised") if estimate == "residualised" else paired
                        if not block:
                            continue
                        item = block.get("future_slots")
                        row[f"control_slope_{label}"] = item["control_slope"] if item else None
                        row[f"difference_{label}"] = item["difference"] if item else None
                        row[f"difference_p_{label}"] = item["p_one_sided_greater"] if item else None
                        row[f"supported_{label}"] = block.get("gradient_supported")
                    rows.append(row)
    return rows


def write_csv(path, rows):
    import csv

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
        writer.writerows(rows)


def print_summary(result, comparisons=(), control_labels=(), axis_name="surface_z_mm"):
    for row in summary_rows(result, comparisons, control_labels):
        if row["axis"] != axis_name and axis_name in result["axes"]:
            continue
        text = (f"{row['family']:9s} {row['estimate']:12s} {METHOD_SHORT[row['method']]:18s} COM [{row['centre_of_mass']}] "
                f"slope {row['slope_future']:+.3f} (p {row['slope_future_p']:.4f}) gate [{row['gated_future_slots']}]")
        if row.get("angle_split_mean_angle") is not None:
            text += (f" | angle {row['angle_split_mean_angle']:.0f} floor {row['angle_same_slot_floor']:.0f} "
                     f"chance {row['angle_null_activity_split_mean']:.0f}/{row['angle_null_isotropic_split_mean']:.0f}")
        elif row.get("angle_full_mean_angle") is not None:
            text += f" | angle {row['angle_full_mean_angle']:.0f}"
        for label in control_labels:
            if f"difference_{label}" in row and row[f"difference_{label}"] is not None:
                text += f" | vs {label}: {row[f'difference_{label}']:+.3f} (p {row[f'difference_p_{label}']:.4f}) supported {row[f'supported_{label}']}"
        print(text, flush=True)
