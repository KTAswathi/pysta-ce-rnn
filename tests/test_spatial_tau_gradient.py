"""Focused contracts for the opt-in cortical spatial-timescale gradient.

The scientific experiment keeps the scalar ``tau`` as the arithmetic-mean
timescale and, only when explicitly enabled on a cortical model, assigns the
fixed 0.6*tau ... 1.4*tau profile by stable rank of mean geodesic distance to
the complete anatomical Area-25-facing seed.  These tests use a tiny synthetic
cortical embedding; no N480 model is trained or analysis is run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import pysta
from pysta import run_manager
from pysta.abcd_env import ABCDFMRIEnv, FORWARD, SAME
from pysta.agents import CorticallyEmbeddedRNN
from scripts.ABCD_task.abcd_analysis_common import (
    build_cortical_mechanism_manifest,
    infer_portable_files,
    reconstruct_trained_model,
)
from scripts.ABCD_task import abcd_reference_analysis_orchestrator as wrapper


REPO_ROOT = Path(__file__).resolve().parents[1]
N480_EMBEDDING = (
    REPO_ROOT
    / "data"
    / "embedding"
    / "subsampled"
    / "human"
    / "mpfc_projected_mask_linear0p1"
    / "units=480_seed=42"
)
_OMITTED = object()


def _make_env(*, seed: int = 7) -> ABCDFMRIEnv:
    return ABCDFMRIEnv(
        batch_size=1,
        seed=seed,
        configuration_bank=[(0, 2, 8, 6)],
        instruction_directions=[FORWARD],
        execution_relations=[SAME],
        num_loops=1,
        instruction_repeats=2,
        max_navigation_steps=50,
        start_policy="fixed",
        fixed_start=4,
    )


@pytest.fixture
def tiny_cortical_embedding(monkeypatch, tmp_path):
    """Install a deterministic non-collinear embedding with a multi-unit seed."""

    coordinates = torch.tensor(
        [
            [0.00, 0.00],
            [0.08, 0.14],
            [0.24, -0.05],
            [0.19, 0.37],
            [0.51, 0.08],
            [0.67, 0.48],
            [0.91, 0.21],
            [1.20, 0.62],
        ],
        dtype=torch.float32,
    )
    distance = torch.cdist(coordinates, coordinates)
    distance = distance / distance.mean()
    anatomical_seed = torch.tensor([0, 1, 3], dtype=torch.long)
    embedding_dir = tmp_path / "synthetic_cortical_embedding"

    def load_embedding(self):
        return (
            distance.clone(),
            ["25" if index in anatomical_seed.tolist() else "32" for index in range(8)],
            torch.arange(8, dtype=torch.long),
        )

    monkeypatch.setattr(
        CorticallyEmbeddedRNN, "_load_cortical_embedding", load_embedding
    )
    monkeypatch.setattr(
        CorticallyEmbeddedRNN,
        "_load_auto_anchor_unit_indices",
        lambda self: anatomical_seed.clone(),
    )
    monkeypatch.setattr(
        CorticallyEmbeddedRNN,
        "_embedding_dir",
        lambda self: embedding_dir,
    )
    return distance, anatomical_seed


def _mode_kwargs(recurrent_mode: str) -> dict:
    if recurrent_mode == "persistent_geodesic_floored":
        return {"recurrent_kernel_floor": 0.05}
    if recurrent_mode == "persistent_geodesic_lowrank_global":
        return {
            "recurrent_global_rank": 3,
            "recurrent_global_alpha": 0.05,
        }
    if recurrent_mode == "persistent_geodesic_lowrank_global_normalized":
        return {
            "recurrent_global_rank": 3,
            "recurrent_global_alpha": 0.05,
            "recurrent_global_local_rms_ratio": 0.49,
        }
    return {}


def _make_cortical(
    recurrent_mode: str = "persistent_geodesic_lowrank_global_normalized",
    *,
    spatial_tau_mode=_OMITTED,
    seed: int = 123,
    **overrides,
) -> CorticallyEmbeddedRNN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    kwargs = {
        "Nrec": 8,
        "W_reg": 2e-7,
        "r_reg": 0.0,
        "dist_reg": 0.0,
        "line_decay": 0.12,
        "line_init_scale": 1.0,
        "use_local_init": True,
        "local_fraction": 0.25,
        "readout_mode": "global",
        "rec_noise": 0.0,
        "iters_per_action": 3,
        "tau": 5.0,
        "greedy": True,
        "force_optimal": False,
        "recurrent_mode": recurrent_mode,
        "embedding_name": "synthetic",
        "embedding_species": "human",
        "embedding_seed": 42,
        "anchor_area_names": ["25"],
        **_mode_kwargs(recurrent_mode),
    }
    if spatial_tau_mode is not _OMITTED:
        kwargs["spatial_tau_mode"] = spatial_tau_mode
    kwargs.update(overrides)
    return CorticallyEmbeddedRNN(_make_env(seed=seed), **kwargs)


def _numpy_rng_states_equal(first, second) -> bool:
    return (
        first[0] == second[0]
        and np.array_equal(first[1], second[1])
        and first[2:] == second[2:]
    )


def _parsed_kwargs(monkeypatch, *, spatial_tau_mode: str) -> dict:
    monkeypatch.setattr(sys, "argv", ["train"])
    return pysta.argparser.parse_args(
        task="abcd_fmri",
        model_type="corticallyembedded",
        recurrent_mode="persistent_geodesic_lowrank_global_normalized",
        recurrent_global_rank=3,
        recurrent_global_alpha=0.05,
        recurrent_global_local_rms_ratio=0.49,
        recurrent_kernel_floor=0.0,
        spatial_tau_mode=spatial_tau_mode,
        Nrec=8,
        batch_size=1,
        num_train_configurations=1,
        num_eval=1,
        num_epochs=1,
        eval_freq=1,
        n_loops=1,
        instruction_repeats=1,
        max_navigation_steps=4,
        iters_per_action=3,
        tau=5.0,
        rec_noise=0.0,
        dist_reg=0.0,
        line_decay=0.12,
        line_init_scale=1.0,
        use_local_init=1,
        local_fraction=0.25,
        run_final_fmri_evaluation=0,
        embedding_name="synthetic",
        embedding_species="human",
        embedding_seed=42,
        anchor_area_names=["25"],
        run_name="spatial-tau-reconstruction-test",
        seed=19,
    )


def test_spatial_tau_cli_default_and_explicit_directions(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train"])
    defaults = pysta.argparser.parse_args(task="abcd_fmri")
    assert defaults["spatial_tau_mode"] == "uniform"

    for mode in ("uniform", "forward", "reversed"):
        monkeypatch.setattr(
            sys, "argv", ["train", "--spatial_tau_mode", mode]
        )
        parsed = pysta.argparser.parse_args(task="abcd_fmri")
        assert parsed["spatial_tau_mode"] == mode

    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--spatial_tau_mode", "not-a-tau-mode"],
    )
    with pytest.raises(SystemExit):
        pysta.argparser.parse_args(task="abcd_fmri")


def test_forward_and_reversed_profiles_use_full_anatomical_seed(
    tiny_cortical_embedding,
):
    distance, anatomical_seed = tiny_cortical_embedding
    uniform = _make_cortical(spatial_tau_mode="uniform", seed=31)
    uniform_torch_rng = torch.random.get_rng_state().clone()
    uniform_numpy_rng = np.random.get_state()
    forward = _make_cortical(spatial_tau_mode="forward", seed=31)
    forward_torch_rng = torch.random.get_rng_state().clone()
    forward_numpy_rng = np.random.get_state()
    reversed_model = _make_cortical(spatial_tau_mode="reversed", seed=31)
    reversed_torch_rng = torch.random.get_rng_state().clone()
    reversed_numpy_rng = np.random.get_state()

    # The tau profile is deterministic and must not shift parameter or process
    # RNG initialization between the two polarity controls.
    assert torch.equal(uniform_torch_rng, forward_torch_rng)
    assert torch.equal(forward_torch_rng, reversed_torch_rng)
    assert _numpy_rng_states_equal(uniform_numpy_rng, forward_numpy_rng)
    assert _numpy_rng_states_equal(forward_numpy_rng, reversed_numpy_rng)
    assert "tau_per_unit" not in uniform.state_dict()
    for name, value in uniform.state_dict().items():
        assert torch.equal(value, forward.state_dict()[name]), name
    assert set(forward.state_dict()) == set(reversed_model.state_dict())
    for name, value in forward.state_dict().items():
        if name != "tau_per_unit":
            assert torch.equal(value, reversed_model.state_dict()[name]), name

    anchor_distance = distance[:, anatomical_seed].mean(dim=1)
    distance_order = torch.argsort(anchor_distance, stable=True)
    expected_values = torch.linspace(3.0, 7.0, steps=8)
    assert torch.equal(forward.tau_per_unit[distance_order], expected_values)
    assert torch.equal(
        reversed_model.tau_per_unit[distance_order], expected_values.flip(0)
    )
    assert torch.equal(
        torch.sort(forward.tau_per_unit).values,
        torch.sort(reversed_model.tau_per_unit).values,
    )
    assert float(forward.tau_per_unit.mean()) == pytest.approx(5.0, abs=1e-7)
    assert float(reversed_model.tau_per_unit.mean()) == pytest.approx(5.0, abs=1e-7)
    assert float(forward.tau_per_unit.min()) == pytest.approx(3.0)
    assert float(forward.tau_per_unit.max()) == pytest.approx(7.0)
    torch.testing.assert_close(
        forward.tau_per_unit + reversed_model.tau_per_unit,
        torch.full((8,), 10.0),
        rtol=0.0,
        atol=1e-6,
    )

    # Guard the important scientific distinction: the profile uses mean
    # distance to the complete anatomical seed, not the representative anchor
    # or the expanded local-input recipient mask.
    representative_order = torch.argsort(
        distance[:, int(forward.anchor_index)], stable=True
    )
    assert not torch.equal(distance_order, representative_order)
    assert anatomical_seed.tolist() == forward.anatomical_anchor_unit_indices
    assert int(forward.same_end_unit_mask.sum()) == 2
    assert len(forward.anatomical_anchor_unit_indices) == 3


@pytest.mark.skipif(
    not N480_EMBEDDING.is_dir(),
    reason="The preserved N480 cortical embedding artifact is not installed.",
)
def test_n480_profile_uses_actual_area25_seed_and_120_input_zone_is_distinct():
    torch.manual_seed(1)
    np.random.seed(1)
    model = CorticallyEmbeddedRNN(
        _make_env(seed=1),
        Nrec=480,
        W_reg=2e-7,
        r_reg=1e-5,
        dist_reg=0.0,
        line_decay=0.12,
        line_init_scale=1.0,
        use_local_init=True,
        recurrent_mode="persistent_geodesic_lowrank_global_normalized",
        recurrent_global_rank=8,
        recurrent_global_alpha=0.05,
        recurrent_global_local_rms_ratio=0.49,
        spatial_tau_mode="forward",
        local_fraction=0.25,
        readout_mode="global",
        embedding_name="mpfc_projected_mask_linear0p1",
        embedding_species="human",
        embedding_seed=42,
        anchor_area_names=["25"],
        rec_noise=0.0,
        iters_per_action=1,
        tau=5.0,
    )
    anchors = torch.as_tensor(model.anatomical_anchor_unit_indices)
    distance_order = torch.argsort(
        model.distance_matrix[:, anchors].mean(dim=1), stable=True
    )
    assert len(model.anatomical_anchor_unit_indices) == 80
    assert int(model.same_end_unit_mask.sum()) == 120
    assert torch.equal(
        model.tau_per_unit[distance_order],
        torch.linspace(3.0, 7.0, steps=480),
    )


def test_spatial_tau_is_used_in_every_recurrent_microstep(
    tiny_cortical_embedding,
):
    _ = tiny_cortical_embedding
    agent = _make_cortical(
        recurrent_mode="persistent_geodesic",
        spatial_tau_mode="forward",
        seed=37,
        iters_per_action=4,
    )
    with torch.no_grad():
        agent.z0.copy_(torch.linspace(0.2, 1.0, steps=agent.Nrec)[:, None])
        agent.Vrec.copy_(
            torch.linspace(0.01, 0.16, steps=agent.Nrec**2).reshape(
                agent.Nrec, agent.Nrec
            )
        )
        agent.Win.zero_()
        agent.brec.zero_()
        agent.Wout.zero_()
        agent.bout.zero_()
    observation = agent.env.observation()
    agent.reset()

    effective = agent.Wrec_effective.detach()
    tau = agent.tau_per_unit[None, :, None]
    expected_z = agent.z0[None, ...].detach().clone()
    expected_r = torch.relu(expected_z)
    scalar_z = expected_z.clone()
    scalar_r = expected_r.clone()
    for _ in range(int(agent.iters_per_action)):
        expected_z = (1.0 - 1.0 / tau) * expected_z + (
            1.0 / tau
        ) * (effective @ expected_r)
        expected_r = torch.relu(expected_z)
        scalar_z = (1.0 - 1.0 / agent.tau) * scalar_z + (
            1.0 / agent.tau
        ) * (effective @ scalar_r)
        scalar_r = torch.relu(scalar_z)

    agent.step(observation)
    assert torch.equal(agent.z, expected_z)
    assert torch.equal(agent.r, expected_r)
    assert not torch.allclose(agent.z, scalar_z)
    assert not torch.allclose(agent.r, scalar_r)


def test_tau_profile_is_a_fixed_buffer_while_recurrent_weights_learn(
    tiny_cortical_embedding,
):
    _ = tiny_cortical_embedding
    agent = _make_cortical(
        recurrent_mode="persistent_geodesic",
        spatial_tau_mode="forward",
        seed=41,
    )
    parameter_names = dict(agent.named_parameters())
    buffer_names = dict(agent.named_buffers())
    assert "tau_per_unit" not in parameter_names
    assert "tau_per_unit" in buffer_names
    assert buffer_names["tau_per_unit"].requires_grad is False

    tau_before = agent.tau_per_unit.detach().clone()
    latent_before = agent.Vrec.detach().clone()
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.01)
    agent.reset()
    agent.step(agent.env.observation())
    loss = agent.r.square().sum()
    optimizer.zero_grad()
    loss.backward()
    assert agent.tau_per_unit.grad is None
    assert agent.Vrec.grad is not None
    assert torch.isfinite(agent.Vrec.grad).all()
    assert torch.count_nonzero(agent.Vrec.grad) > 0
    optimizer.step()

    assert torch.equal(agent.tau_per_unit, tau_before)
    assert not torch.equal(agent.Vrec, latent_before)


@pytest.mark.parametrize(
    "recurrent_mode",
    [
        "legacy",
        "persistent_geodesic",
        "persistent_geodesic_floored",
        "persistent_geodesic_lowrank_global",
        "persistent_geodesic_lowrank_global_normalized",
    ],
)
def test_uniform_default_is_bit_exact_and_config_invisible(
    tiny_cortical_embedding, recurrent_mode
):
    _ = tiny_cortical_embedding
    omitted = _make_cortical(
        recurrent_mode, spatial_tau_mode=_OMITTED, seed=47
    )
    omitted_torch_rng = torch.random.get_rng_state().clone()
    omitted_numpy_rng = np.random.get_state()
    explicit = _make_cortical(
        recurrent_mode, spatial_tau_mode="uniform", seed=47
    )
    explicit_torch_rng = torch.random.get_rng_state().clone()
    explicit_numpy_rng = np.random.get_state()

    assert omitted.spatial_tau_mode == explicit.spatial_tau_mode == "uniform"
    assert not hasattr(omitted, "tau_per_unit")
    assert not hasattr(explicit, "tau_per_unit")
    assert omitted.name == explicit.name
    assert torch.equal(omitted_torch_rng, explicit_torch_rng)
    assert _numpy_rng_states_equal(omitted_numpy_rng, explicit_numpy_rng)
    assert set(omitted.state_dict()) == set(explicit.state_dict())
    for name, expected in omitted.state_dict().items():
        assert torch.equal(explicit.state_dict()[name], expected), name

    omitted_observation = omitted.env.observation()
    explicit_observation = explicit.env.observation()
    assert torch.equal(omitted_observation, explicit_observation)
    omitted.step(omitted_observation)
    explicit.step(explicit_observation)
    for name in ("z", "r", "logpi", "pi"):
        assert torch.equal(getattr(omitted, name), getattr(explicit, name)), name

    common_arguments = {
        "task": "abcd_fmri",
        "model_type": "corticallyembedded",
        "seed": 47,
        "recurrent_mode": recurrent_mode,
        **_mode_kwargs(recurrent_mode),
    }
    historical = run_manager.build_training_config(
        common_arguments,
        omitted.env,
        omitted,
        repo_root=REPO_ROOT,
    )
    current = run_manager.build_training_config(
        dict(common_arguments, spatial_tau_mode="uniform"),
        explicit.env,
        explicit,
        repo_root=REPO_ROOT,
    )
    assert current == historical
    assert run_manager.experiment_config_hash(current) == (
        run_manager.experiment_config_hash(historical)
    )


@pytest.mark.parametrize("spatial_tau_mode", ["forward", "reversed"])
def test_managed_checkpoint_and_analysis_wrapper_reconstruct_active_profile(
    monkeypatch, tiny_cortical_embedding, tmp_path, spatial_tau_mode
):
    _ = tiny_cortical_embedding
    kwargs = _parsed_kwargs(monkeypatch, spatial_tau_mode=spatial_tau_mode)
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    training_config = run_manager.build_training_config(
        kwargs, environment, model, repo_root=REPO_ROOT
    )
    assert training_config["arguments"]["spatial_tau_mode"] == spatial_tau_mode
    profile = training_config["derived"]["spatial_tau_profile"]
    assert profile["mode"] == spatial_tau_mode
    assert profile["minimum"] == pytest.approx(3.0)
    assert profile["maximum"] == pytest.approx(7.0)
    assert profile["arithmetic_mean"] == pytest.approx(5.0)

    mechanism = build_cortical_mechanism_manifest(model)
    assert mechanism["resolved_parameters"]["spatial_tau_mode"] == (
        spatial_tau_mode
    )
    assert mechanism["spatial_tau_profile"]["mode"] == spatial_tau_mode

    run_dir, document = run_manager.prepare_run_directory(
        basedir=tmp_path,
        repo_root=REPO_ROOT,
        run_name="spatial-tau-reconstruction-test",
        training_config=training_config,
        launch_controls={"training_device": "cpu"},
        resume=False,
    )
    checkpoint = run_manager.save_checkpoint(
        run_dir,
        run_manager.checkpoint_payload(
            kind="best",
            config_hash=document["config_hash"]["full"],
            resume_provenance_hash=run_manager.resume_provenance_hash(document),
            completed_updates=0,
            model=model,
            best_validation_loss=1.0,
            best_update=0,
        ),
    )

    # This is the same canonical-best resolution and strict reconstruction path
    # used by the frozen ABCD analysis wrapper before trial collection.
    paths = wrapper.resolve_managed_run(run_dir.name, repo_root=tmp_path)
    assert paths.checkpoint == checkpoint.resolve()
    state_path, config_path = infer_portable_files(paths.checkpoint)
    reconstructed, loaded_kwargs = reconstruct_trained_model(
        state_path, config_path
    )
    assert loaded_kwargs["spatial_tau_mode"] == spatial_tau_mode
    assert reconstructed.spatial_tau_mode == spatial_tau_mode
    assert set(reconstructed.state_dict()) == set(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(reconstructed.state_dict()[name], expected), name
    assert torch.equal(reconstructed.tau_per_unit, model.tau_per_unit)

    observation = model.env.observation()
    reconstructed_observation = reconstructed.env.observation()
    assert torch.equal(observation, reconstructed_observation)
    model.step(observation)
    reconstructed.step(reconstructed_observation)
    for name in ("z", "r", "logpi", "pi"):
        assert torch.equal(getattr(reconstructed, name), getattr(model, name)), name


def test_historical_normalized_config_without_tau_knob_reconstructs_strictly(
    monkeypatch, tiny_cortical_embedding, tmp_path
):
    _ = tiny_cortical_embedding
    kwargs = _parsed_kwargs(monkeypatch, spatial_tau_mode="uniform")
    kwargs.pop("spatial_tau_mode")
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    assert model.spatial_tau_mode == "uniform"
    assert "tau_per_unit" not in model.state_dict()

    training_config = run_manager.build_training_config(
        kwargs, environment, model, repo_root=REPO_ROOT
    )
    assert "spatial_tau_mode" not in training_config["arguments"]
    run_dir, document = run_manager.prepare_run_directory(
        basedir=tmp_path,
        repo_root=REPO_ROOT,
        run_name="historical-spatial-tau-test",
        training_config=training_config,
        launch_controls={"training_device": "cpu"},
        resume=False,
    )
    checkpoint = run_manager.save_checkpoint(
        run_dir,
        run_manager.checkpoint_payload(
            kind="best",
            config_hash=document["config_hash"]["full"],
            resume_provenance_hash=run_manager.resume_provenance_hash(document),
            completed_updates=0,
            model=model,
            best_validation_loss=1.0,
            best_update=0,
        ),
    )
    reconstructed, loaded_kwargs = reconstruct_trained_model(
        checkpoint, run_dir / "config.yaml"
    )
    assert "spatial_tau_mode" not in loaded_kwargs
    assert reconstructed.spatial_tau_mode == "uniform"
    assert "tau_per_unit" not in reconstructed.state_dict()
    assert set(reconstructed.state_dict()) == set(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(reconstructed.state_dict()[name], expected), name
