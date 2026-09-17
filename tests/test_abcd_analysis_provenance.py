"""Focused provenance checks for cortical ABCD mechanism sweeps."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts.ABCD_task.abcd_analysis_common import (
    build_cortical_mechanism_manifest,
    resolve_anchor_reference_units,
)


class _CorticalModelStub:
    Nrec = 8
    Nin = 5
    local_fraction = 0.5
    dist_reg = 1e-7
    line_decay = 0.12
    use_local_init = True
    line_init_scale = 1.0
    readout_mode = "global"
    input_routing_modes = {
        "current_location": "same_end",
        "instruction_location": "same_end",
        "phase": "global",
    }

    def __init__(self, embedding_dir):
        self._embedding_directory = embedding_dir
        self.env = type(
            "EnvStub",
            (),
            {"obs_inds": lambda _: {
                "current_location": np.asarray([0, 1]),
                "instruction_location": np.asarray([2, 3]),
                "phase": np.asarray([4]),
            }},
        )()
        self.same_end_unit_mask = torch.tensor(
            [1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32
        )
        self.anatomical_anchor_unit_indices = [1, 3]
        self.input_mask_buffers = {
            "current_location": "mask_current_location",
            "instruction_location": "mask_instruction_location",
            "phase": "mask_phase",
        }
        local = self.same_end_unit_mask[:, None]
        self.mask_current_location = torch.zeros(self.Nrec, self.Nin)
        self.mask_current_location[:, :2] = local
        self.mask_instruction_location = torch.zeros(self.Nrec, self.Nin)
        self.mask_instruction_location[:, 2:4] = local
        self.mask_phase = torch.zeros(self.Nrec, self.Nin)
        self.mask_phase[:, 4] = 1

    def _embedding_dir(self):
        return self._embedding_directory


def test_manifest_separates_fixed_anchor_from_expanded_input_zone(tmp_path):
    np.save(tmp_path / "anchor_unit_indices.npy", np.asarray([3, 1], dtype=np.int32))
    provenance = build_cortical_mechanism_manifest(_CorticalModelStub(tmp_path))

    assert provenance["resolved_parameters"] == {
        "recurrent_mode": "legacy",
        "recurrent_kernel_floor": 0.0,
        "recurrent_kernel_rms_scale": 1.0,
        "recurrent_global_rank": 0,
        "recurrent_global_alpha": 0.0,
        "recurrent_global_local_rms_ratio": 0.0,
        "recurrent_shared_gain": 0.0,
        "recurrent_shared_gain_initial": 0.0,
        "recurrent_branch_normalized_reference_total_rms": 0.0,
        "recurrent_global_factor_seed": None,
        "recurrent_local_scale": 1.0,
        "recurrent_global_scale": 0.0,
        "recurrent_target_global_rms": 0.0,
        "recurrent_target_total_rms": 0.0,
        "local_fraction": 0.5,
        "dist_reg": 1e-7,
        "line_decay": 0.12,
        "use_local_init": True,
        "line_init_scale": 1.0,
        "readout_mode": "global",
    }
    recipient = provenance["local_input_recipient_zone"]
    seed = provenance["anatomical_anchor_seed"]
    reference = provenance["anchor_distance_reference"]
    assert recipient["unit_count"] == 4
    assert recipient["unit_indices"].tolist() == [0, 1, 2, 3]
    assert recipient["observation_groups"] == [
        "current_location",
        "instruction_location",
    ]
    assert seed["unit_count"] == 2
    assert seed["unit_indices"].tolist() == [1, 3]
    assert reference["unit_indices"].tolist() == [1, 3]
    assert reference["uses_expanded_input_recipient_zone"] is False

    manifest = {"cortical_mechanism": provenance}
    resolved = resolve_anchor_reference_units(manifest, tmp_path, n_units=8)
    np.testing.assert_array_equal(resolved, [1, 3])


def test_manifest_records_floored_recurrent_mode(tmp_path):
    np.save(tmp_path / "anchor_unit_indices.npy", np.asarray([3, 1], dtype=np.int32))
    model = _CorticalModelStub(tmp_path)
    model.recurrent_mode = "persistent_geodesic_floored"
    model.recurrent_kernel_floor = 0.05
    model.recurrent_kernel_rms_scale = 0.8174818

    resolved = build_cortical_mechanism_manifest(model)["resolved_parameters"]
    assert resolved["recurrent_mode"] == "persistent_geodesic_floored"
    assert resolved["recurrent_kernel_floor"] == 0.05
    assert resolved["recurrent_kernel_rms_scale"] == pytest.approx(0.8174818)


def test_manifest_records_separate_lowrank_recurrent_branches(tmp_path):
    np.save(tmp_path / "anchor_unit_indices.npy", np.asarray([3, 1], dtype=np.int32))
    model = _CorticalModelStub(tmp_path)
    model.recurrent_mode = "persistent_geodesic_lowrank_global"
    model.recurrent_global_rank = 8
    model.recurrent_global_alpha = 0.05
    model.recurrent_global_factor_seed = 9_876_543
    model.recurrent_local_scale = torch.tensor(0.8042)
    model.recurrent_global_scale = torch.tensor(0.1173)
    model.recurrent_target_global_rms = torch.tensor(0.0041)
    model.recurrent_target_total_rms = torch.tensor(0.0207)

    resolved = build_cortical_mechanism_manifest(model)["resolved_parameters"]
    assert resolved["recurrent_mode"] == "persistent_geodesic_lowrank_global"
    assert resolved["recurrent_global_rank"] == 8
    assert resolved["recurrent_global_alpha"] == 0.05
    assert resolved["recurrent_global_factor_seed"] == 9_876_543
    assert resolved["recurrent_local_scale"] == pytest.approx(0.8042)
    assert resolved["recurrent_global_scale"] == pytest.approx(0.1173)
    assert resolved["recurrent_target_global_rms"] == pytest.approx(0.0041)
    assert resolved["recurrent_target_total_rms"] == pytest.approx(0.0207)


def test_manifest_records_branch_normalized_recurrent_controls(tmp_path):
    np.save(tmp_path / "anchor_unit_indices.npy", np.asarray([3, 1], dtype=np.int32))
    model = _CorticalModelStub(tmp_path)
    model.recurrent_mode = "persistent_geodesic_lowrank_global_normalized"
    model.recurrent_global_rank = 8
    model.recurrent_global_alpha = 0.05
    model.recurrent_global_local_rms_ratio = 0.49
    model.recurrent_shared_gain = torch.nn.Parameter(torch.tensor(0.0042))
    model.recurrent_shared_gain_initial = torch.tensor(0.0038)
    model.recurrent_branch_normalized_reference_total_rms = torch.tensor(0.0043)

    resolved = build_cortical_mechanism_manifest(model)["resolved_parameters"]
    assert resolved["recurrent_mode"] == (
        "persistent_geodesic_lowrank_global_normalized"
    )
    assert resolved["recurrent_global_rank"] == 8
    assert resolved["recurrent_global_alpha"] == 0.05
    assert resolved["recurrent_global_local_rms_ratio"] == 0.49
    assert resolved["recurrent_shared_gain"] == pytest.approx(0.0042)
    assert resolved["recurrent_shared_gain_initial"] == pytest.approx(0.0038)
    assert resolved[
        "recurrent_branch_normalized_reference_total_rms"
    ] == pytest.approx(0.0043)


def test_manifest_rejects_tampered_recipient_zone(tmp_path):
    np.save(tmp_path / "anchor_unit_indices.npy", np.asarray([1, 3], dtype=np.int64))
    provenance = build_cortical_mechanism_manifest(_CorticalModelStub(tmp_path))
    broken = deepcopy(provenance)
    broken["local_input_recipient_zone"]["unit_mask"][0] = 0

    with pytest.raises(ValueError, match="mask and indices disagree"):
        resolve_anchor_reference_units(
            {"cortical_mechanism": broken}, tmp_path, n_units=8
        )
