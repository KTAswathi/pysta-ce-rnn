"""Focused contracts for the opt-in persistent-geodesic recurrent modes.

These tests deliberately use tiny line-embedded ABCD models for dynamics and
optimizer checks.  The line model exercises the same recurrent implementation
without training an N480 cortical model.  One initialization-only test uses the
preserved N480 embedding to verify the scientifically important baseline match.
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
from pysta.agents import CorticallyEmbeddedRNN, LineEmbeddedRNN
from scripts.ABCD_task.abcd_analysis_common import (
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


def _make_line(
    recurrent_mode: str = "legacy",
    *,
    seed: int = 123,
    **overrides,
) -> LineEmbeddedRNN:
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
        "iters_per_action": 2,
        "tau": 2.0,
        "greedy": True,
        "force_optimal": False,
        "recurrent_mode": recurrent_mode,
    }
    kwargs.update(overrides)
    return LineEmbeddedRNN(_make_env(), **kwargs)


def _pre_change_line_parameters(*, seed: int, nrec: int, nin: int, nout: int):
    """Replay the legacy initializer that existed before recurrent modes.

    Keeping this independent reference in the test makes the compatibility
    check meaningful: comparing only two constructors from the new code would
    not establish that the old RNG draw order and numerical initialization were
    preserved.
    """

    torch.manual_seed(seed)
    z0 = torch.randn(nrec, 1)
    positions = torch.linspace(0.0, 1.0, steps=nrec)
    distance = torch.abs(positions[:, None] - positions[None, :])
    distance = distance / distance.mean().clamp(min=1e-8)
    kernel = torch.exp(-distance / 0.12)
    raw_recurrent = torch.randn(nrec, nrec) / np.sqrt(nrec)
    win = torch.randn(nrec, nin) / np.sqrt(nin)
    wout = torch.randn(nout, nrec) / np.sqrt(nrec)
    return {
        "z0": z0,
        "Wrec": raw_recurrent * kernel,
        "Win": win,
        "brec": torch.zeros(nrec, 1),
        "Wout": wout,
        "bout": torch.zeros(nout, 1),
    }


def _pre_change_raw_recurrent(*, seed: int, nrec: int) -> torch.Tensor:
    """Return the legacy initializer's recurrent Gaussian before localization."""

    torch.manual_seed(seed)
    torch.randn(nrec, 1)  # z0 was the first constructor draw
    return torch.randn(nrec, nrec) / np.sqrt(nrec)


def _manual_line_step(agent: LineEmbeddedRNN, observation: torch.Tensor):
    z = agent.z0[None, ...].clone()
    r = torch.relu(z)
    input_weight = agent.Win * agent.mask_input
    effective = agent.effective_recurrent_weight()
    for _ in range(int(agent.iters_per_action)):
        recurrent_input = effective @ r
        feedforward_input = input_weight @ observation[..., None]
        z = (1 - 1 / agent.tau) * z + (1 / agent.tau) * (
            recurrent_input + feedforward_input + agent.brec
        )
        r = torch.relu(z)
    logpi = (agent.Wout @ r + agent.bout)[..., 0]
    logpi = logpi - logpi.logsumexp(-1, keepdims=True)
    return z, r, logpi, logpi.exp()


def _parsed_kwargs(
    monkeypatch,
    *,
    recurrent_mode: str,
    recurrent_kernel_floor: float = 0.0,
    recurrent_global_rank: int = 0,
    recurrent_global_alpha: float = 0.0,
    recurrent_global_local_rms_ratio: float = 0.0,
) -> dict:
    monkeypatch.setattr(sys, "argv", ["train"])
    return pysta.argparser.parse_args(
        task="abcd_fmri",
        model_type="lineembedded",
        recurrent_mode=recurrent_mode,
        recurrent_kernel_floor=recurrent_kernel_floor,
        recurrent_global_rank=recurrent_global_rank,
        recurrent_global_alpha=recurrent_global_alpha,
        recurrent_global_local_rms_ratio=recurrent_global_local_rms_ratio,
        Nrec=8,
        batch_size=1,
        num_train_configurations=1,
        num_eval=1,
        num_epochs=1,
        eval_freq=1,
        n_loops=1,
        instruction_repeats=1,
        max_navigation_steps=4,
        iters_per_action=1,
        tau=1.0,
        rec_noise=0.0,
        dist_reg=0.0,
        line_decay=0.12,
        line_init_scale=1.0,
        use_local_init=1,
        local_fraction=0.25,
        run_final_fmri_evaluation=0,
        run_name="persistent-reconstruction-test",
        seed=19,
    )


def _make_lowrank(
    *,
    seed: int = 123,
    rank: int = 8,
    alpha: float = 0.05,
    **overrides,
) -> LineEmbeddedRNN:
    return _make_line(
        "persistent_geodesic_lowrank_global",
        seed=seed,
        recurrent_global_rank=rank,
        recurrent_global_alpha=alpha,
        **overrides,
    )


def _make_normalized_lowrank(
    *,
    seed: int = 123,
    rank: int = 8,
    alpha: float = 0.05,
    ratio: float = 0.49,
    **overrides,
) -> LineEmbeddedRNN:
    return _make_line(
        "persistent_geodesic_lowrank_global_normalized",
        seed=seed,
        recurrent_global_rank=rank,
        recurrent_global_alpha=alpha,
        recurrent_global_local_rms_ratio=ratio,
        **overrides,
    )


def _rms(value: torch.Tensor) -> torch.Tensor:
    return value.square().mean().sqrt()


def test_cli_legacy_default_and_persistent_modes_are_explicit(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train"])
    defaults = pysta.argparser.parse_args(task="abcd_fmri")
    assert defaults["recurrent_mode"] == "legacy"
    assert defaults["recurrent_kernel_floor"] == 0.0

    persistent = _parsed_kwargs(
        monkeypatch, recurrent_mode="persistent_geodesic"
    )
    assert persistent["recurrent_mode"] == "persistent_geodesic"
    assert persistent["recurrent_kernel_floor"] == 0.0

    floored = _parsed_kwargs(
        monkeypatch,
        recurrent_mode="persistent_geodesic_floored",
        recurrent_kernel_floor=0.05,
    )
    assert floored["recurrent_mode"] == "persistent_geodesic_floored"
    assert floored["recurrent_kernel_floor"] == 0.05

    lowrank = _parsed_kwargs(
        monkeypatch,
        recurrent_mode="persistent_geodesic_lowrank_global",
        recurrent_global_rank=8,
        recurrent_global_alpha=0.05,
    )
    assert lowrank["recurrent_mode"] == "persistent_geodesic_lowrank_global"
    assert lowrank["recurrent_kernel_floor"] == 0.0
    assert lowrank["recurrent_global_rank"] == 8
    assert lowrank["recurrent_global_alpha"] == 0.05

    normalized = _parsed_kwargs(
        monkeypatch,
        recurrent_mode="persistent_geodesic_lowrank_global_normalized",
        recurrent_global_rank=8,
        recurrent_global_alpha=0.05,
        recurrent_global_local_rms_ratio=0.49,
    )
    assert normalized["recurrent_mode"] == (
        "persistent_geodesic_lowrank_global_normalized"
    )
    assert normalized["recurrent_global_rank"] == 8
    assert normalized["recurrent_global_alpha"] == 0.05
    assert normalized["recurrent_global_local_rms_ratio"] == 0.49

    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--recurrent_mode", "not-a-recurrent-mode"],
    )
    with pytest.raises(SystemExit):
        pysta.argparser.parse_args(task="abcd_fmri")


@pytest.mark.parametrize(
    ("mode", "rank", "alpha"),
    [
        ("legacy", 0, 0.0),
        ("persistent_geodesic", 0, 0.0),
        ("persistent_geodesic_lowrank_global", 8, 0.05),
    ],
)
def test_new_ratio_default_does_not_change_existing_managed_identity(
    monkeypatch, mode, rank, alpha
):
    kwargs = _parsed_kwargs(
        monkeypatch,
        recurrent_mode=mode,
        recurrent_global_rank=rank,
        recurrent_global_alpha=alpha,
    )
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    current = run_manager.build_training_config(
        kwargs, environment, model, repo_root=REPO_ROOT
    )

    historical_kwargs = dict(kwargs)
    historical_kwargs.pop("recurrent_global_local_rms_ratio")
    historical = run_manager.build_training_config(
        historical_kwargs, environment, model, repo_root=REPO_ROOT
    )
    assert current == historical
    assert run_manager.experiment_config_hash(current) == (
        run_manager.experiment_config_hash(historical)
    )


@pytest.mark.parametrize("rank", [0, -1, 9, 1.5, True])
def test_lowrank_mode_rejects_invalid_rank(rank):
    with pytest.raises((TypeError, ValueError), match="recurrent_global_rank"):
        _make_lowrank(rank=rank)


@pytest.mark.parametrize("alpha", [-0.01, 0.0, 1.0, np.inf, np.nan])
def test_lowrank_mode_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="recurrent_global_alpha"):
        _make_lowrank(alpha=alpha)


@pytest.mark.parametrize("ratio", [-0.01, 0.0, np.inf, np.nan])
def test_normalized_lowrank_mode_rejects_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="recurrent_global_local_rms_ratio"):
        _make_normalized_lowrank(ratio=ratio)


@pytest.mark.parametrize(
    ("mode", "overrides"),
    [
        ("legacy", {"recurrent_global_rank": 1}),
        ("persistent_geodesic", {"recurrent_global_alpha": 0.05}),
        (
            "persistent_geodesic_floored",
            {"recurrent_kernel_floor": 0.05, "recurrent_global_rank": 1},
        ),
        (
            "persistent_geodesic_lowrank_global",
            {
                "recurrent_global_rank": 2,
                "recurrent_global_alpha": 0.05,
                "recurrent_kernel_floor": 0.05,
            },
        ),
        (
            "persistent_geodesic_lowrank_global",
            {
                "recurrent_global_rank": 2,
                "recurrent_global_alpha": 0.05,
                "recurrent_global_local_rms_ratio": 0.49,
            },
        ),
        (
            "persistent_geodesic_lowrank_global_normalized",
            {
                "recurrent_global_rank": 2,
                "recurrent_global_alpha": 0.05,
                "recurrent_global_local_rms_ratio": 0.49,
                "recurrent_kernel_floor": 0.05,
            },
        ),
    ],
)
def test_recurrent_modes_reject_controls_from_other_parameterizations(
    mode, overrides
):
    with pytest.raises(ValueError, match="only used"):
        _make_line(mode, **overrides)


def test_lowrank_mode_requires_local_init_and_finite_positive_scales():
    with pytest.raises(ValueError, match="use_local_init=True"):
        _make_lowrank(use_local_init=False)
    with pytest.raises(ValueError, match="line_decay"):
        _make_lowrank(line_decay=0.0)
    with pytest.raises(ValueError, match="line_init_scale"):
        _make_lowrank(line_init_scale=np.inf)


@pytest.mark.parametrize("floor", [-0.01, 1.0, np.inf, np.nan])
def test_floored_mode_rejects_invalid_floor(floor):
    with pytest.raises(ValueError, match="recurrent_kernel_floor"):
        _make_line(
            "persistent_geodesic_floored",
            recurrent_kernel_floor=floor,
        )


@pytest.mark.parametrize("mode", ["legacy", "persistent_geodesic"])
def test_existing_modes_reject_irrelevant_nonzero_floor(mode):
    with pytest.raises(ValueError, match="only used"):
        _make_line(mode, recurrent_kernel_floor=0.05)


def test_legacy_initialization_and_forward_are_numerically_unchanged():
    reference = _pre_change_line_parameters(seed=123, nrec=8, nin=24, nout=4)
    explicit = _make_line("legacy", seed=123)

    # Omitting recurrent_mode must retain the exact old constructor semantics.
    torch.manual_seed(123)
    np.random.seed(123)
    implicit = LineEmbeddedRNN(
        _make_env(),
        Nrec=8,
        W_reg=2e-7,
        r_reg=0.0,
        dist_reg=0.0,
        line_decay=0.12,
        line_init_scale=1.0,
        use_local_init=True,
        local_fraction=0.25,
        readout_mode="global",
        rec_noise=0.0,
        iters_per_action=2,
        tau=2.0,
        greedy=True,
        force_optimal=False,
    )

    assert explicit.recurrent_mode == implicit.recurrent_mode == "legacy"
    assert hasattr(explicit, "Wrec")
    assert not hasattr(explicit, "Vrec")
    assert not hasattr(explicit, "recurrent_kernel")
    assert set(explicit.state_dict()) == set(implicit.state_dict())
    for name, expected in reference.items():
        assert torch.equal(getattr(explicit, name), expected), name
        assert torch.equal(getattr(implicit, name), expected), name
    for name, expected in explicit.state_dict().items():
        assert torch.equal(implicit.state_dict()[name], expected), name

    observation = explicit.env.observation()
    expected_z, expected_r, expected_logpi, expected_pi = _manual_line_step(
        explicit, observation
    )
    explicit.step(observation)
    assert torch.equal(explicit.z, expected_z)
    assert torch.equal(explicit.r, expected_r)
    assert torch.equal(explicit.logpi, expected_logpi)
    assert torch.equal(explicit.pi, expected_pi)

    # Whole-object checkpoints created before this option existed have no
    # recurrent_mode attribute. Their methods must still take the legacy path.
    del implicit.recurrent_mode
    assert implicit.effective_recurrent_weight() is implicit.Wrec
    assert "_rec" not in implicit.name
    assert torch.equal(implicit.calc_parameter_reg(), explicit.calc_parameter_reg())


def test_existing_persistent_initialization_and_forward_are_unchanged():
    persistent = _make_line("persistent_geodesic", seed=29)
    expected_latent = _pre_change_raw_recurrent(seed=29, nrec=8)
    expected_kernel = torch.exp(
        -persistent.distance_matrix / persistent.line_decay
    )

    assert persistent.recurrent_kernel_floor == 0.0
    assert persistent.recurrent_kernel_rms_scale == 1.0
    assert torch.equal(persistent.Vrec, expected_latent)
    assert torch.equal(persistent.recurrent_kernel, expected_kernel)
    assert torch.equal(
        persistent.Wrec_effective, expected_kernel * expected_latent
    )

    observation = persistent.env.observation()
    expected_z, expected_r, expected_logpi, expected_pi = _manual_line_step(
        persistent, observation
    )
    persistent.step(observation)
    assert torch.equal(persistent.z, expected_z)
    assert torch.equal(persistent.r, expected_r)
    assert torch.equal(persistent.logpi, expected_logpi)
    assert torch.equal(persistent.pi, expected_pi)


def test_existing_persistent_microstep_gradient_is_numerically_unchanged():
    """Replay the established per-microstep K*V graph independently."""

    persistent = _make_line(
        "persistent_geodesic",
        seed=43,
        Nrec=8,
        iters_per_action=4,
        tau=2.0,
    )
    observation = persistent.env.observation()

    persistent.reset()
    persistent.step(observation)
    actual_loss = persistent.r.square().sum()
    actual_gradient = torch.autograd.grad(actual_loss, persistent.Vrec)[0]

    reference_latent = persistent.Vrec.detach().clone().requires_grad_(True)
    reference_z = persistent.z0[None, ...].detach().clone()
    reference_r = torch.relu(reference_z)
    input_weight = (persistent.Win * persistent.mask_input).detach()
    feedforward = input_weight @ observation[..., None]
    for _ in range(int(persistent.iters_per_action)):
        # This multiplication intentionally occurs once per microstep, exactly
        # as in the established persistent_geodesic implementation.
        recurrent_input = (persistent.recurrent_kernel * reference_latent) @ reference_r
        reference_z = (1 - 1 / persistent.tau) * reference_z + (
            1 / persistent.tau
        ) * (recurrent_input + feedforward + persistent.brec.detach())
        reference_r = torch.relu(reference_z)
    reference_loss = reference_r.square().sum()
    reference_gradient = torch.autograd.grad(reference_loss, reference_latent)[0]

    assert torch.equal(persistent.r, reference_r)
    assert torch.equal(actual_gradient, reference_gradient)


def test_floored_kernel_formula_and_kernel_rms_match():
    alpha = 0.05
    agent = _make_line(
        "persistent_geodesic_floored",
        seed=37,
        recurrent_kernel_floor=alpha,
    )
    pure_kernel = torch.exp(-agent.distance_matrix / agent.line_decay)
    mixed = (1.0 - alpha) * pure_kernel + alpha
    expected_scale = torch.sqrt(
        pure_kernel.square().mean() / mixed.square().mean()
    )
    expected_kernel = expected_scale * mixed

    torch.testing.assert_close(
        agent.recurrent_kernel, expected_kernel, rtol=1e-7, atol=1e-8
    )
    assert agent.recurrent_kernel_rms_scale == pytest.approx(
        expected_scale.item(), rel=1e-7
    )
    torch.testing.assert_close(
        agent.recurrent_kernel.square().mean(),
        pure_kernel.square().mean(),
        rtol=1e-7,
        atol=1e-9,
    )
    torch.testing.assert_close(
        agent.recurrent_kernel.diagonal(),
        torch.full(
            (agent.Nrec,),
            expected_scale.item(),
            dtype=agent.recurrent_kernel.dtype,
        ),
    )
    assert torch.all(agent.recurrent_kernel > 0)
    assert torch.equal(agent.recurrent_kernel, agent.recurrent_kernel.T)


def test_zero_floor_is_bit_exact_with_existing_persistent_mode():
    pure = _make_line("persistent_geodesic", seed=41)
    floored_zero = _make_line(
        "persistent_geodesic_floored",
        seed=41,
        recurrent_kernel_floor=0.0,
    )
    assert set(pure.state_dict()) == set(floored_zero.state_dict())
    for name, value in pure.state_dict().items():
        assert torch.equal(value, floored_zero.state_dict()[name]), name
    assert torch.equal(pure.Wrec_effective, floored_zero.Wrec_effective)


def test_floor_is_explicit_in_model_name_and_managed_identity(monkeypatch):
    first_kwargs = _parsed_kwargs(
        monkeypatch,
        recurrent_mode="persistent_geodesic_floored",
        recurrent_kernel_floor=0.05,
    )
    second_kwargs = dict(first_kwargs, recurrent_kernel_floor=0.10)
    configurations = []
    names = []
    for kwargs in (first_kwargs, second_kwargs):
        torch.manual_seed(int(kwargs["seed"]))
        np.random.seed(int(kwargs["seed"]))
        environment = pysta.tasks.make_environment(kwargs, split="train")
        model = pysta.train_rnn._make_rnn(environment, kwargs)
        names.append(model.name)
        configurations.append(
            run_manager.build_training_config(
                kwargs, environment, model, repo_root=REPO_ROOT
            )
        )
    assert "_rkf0.05" in names[0]
    assert "_rkf0.1" in names[1]
    assert run_manager.experiment_config_hash(configurations[0]) != (
        run_manager.experiment_config_hash(configurations[1])
    )


def test_lowrank_initial_rms_contract_and_common_initialization_are_exact():
    """Match the realized same-seed floored comparator, not an expectation."""

    seed = 53
    alpha = 0.05
    floored = _make_line(
        "persistent_geodesic_floored",
        seed=seed,
        Nrec=12,
        recurrent_kernel_floor=alpha,
    )
    floored_torch_state = torch.random.get_rng_state().clone()
    floored_numpy_state = np.random.get_state()
    lowrank = _make_lowrank(seed=seed, Nrec=12, rank=8, alpha=alpha)
    lowrank_torch_state = torch.random.get_rng_state().clone()
    lowrank_numpy_state = np.random.get_state()

    # The factor branch has a namespace-separated generator and must not shift
    # any existing parameter or the process-wide RNG stream.
    assert torch.equal(lowrank_torch_state, floored_torch_state)
    assert lowrank_numpy_state[0] == floored_numpy_state[0]
    np.testing.assert_array_equal(lowrank_numpy_state[1], floored_numpy_state[1])
    assert lowrank_numpy_state[2:] == floored_numpy_state[2:]
    assert torch.equal(lowrank.Vrec, floored.Vrec)
    for name in ("z0", "Win", "brec", "Wout", "bout"):
        assert torch.equal(getattr(lowrank, name), getattr(floored, name)), name

    kernel = torch.exp(-lowrank.distance_matrix / lowrank.line_decay)
    assert torch.equal(lowrank.recurrent_kernel, kernel)
    mixed = (1.0 - alpha) * kernel + alpha
    reference_scale = torch.sqrt(
        kernel.square().mean() / mixed.square().mean()
    )
    reference_global = reference_scale * alpha * lowrank.Vrec
    reference_total = reference_scale * mixed * lowrank.Vrec
    target_global = _rms(reference_global)
    target_total = _rms(reference_total)

    torch.testing.assert_close(
        lowrank.recurrent_target_global_rms,
        target_global,
        rtol=1e-6,
        atol=1e-9,
    )
    torch.testing.assert_close(
        lowrank.recurrent_target_total_rms,
        target_total,
        rtol=1e-6,
        atol=1e-9,
    )
    torch.testing.assert_close(
        lowrank.recurrent_target_total_rms,
        _rms(floored.Wrec_effective),
        rtol=1e-6,
        atol=1e-9,
    )

    raw_local = kernel * lowrank.Vrec
    raw_global = (
        lowrank.Vrec_global_left @ lowrank.Vrec_global_right.T
    )
    expected_global_scale = target_global / _rms(raw_global)
    torch.testing.assert_close(
        lowrank.recurrent_global_scale,
        expected_global_scale,
        rtol=1e-6,
        atol=1e-9,
    )

    scaled_global = lowrank.recurrent_global_scale * raw_global
    local_square = raw_local.to(torch.float64).square().mean()
    cross = (
        raw_local.to(torch.float64) * scaled_global.to(torch.float64)
    ).mean()
    constant = (
        scaled_global.to(torch.float64).square().mean()
        - target_total.to(torch.float64).square()
    )
    discriminant = cross.square() - local_square * constant
    expected_positive_root = (
        -cross + torch.sqrt(discriminant)
    ) / local_square
    negative_root = (-cross - torch.sqrt(discriminant)) / local_square
    assert expected_positive_root > 0
    assert negative_root < 0
    torch.testing.assert_close(
        lowrank.recurrent_local_scale.to(torch.float64),
        expected_positive_root,
        rtol=1e-6,
        atol=1e-9,
    )

    torch.testing.assert_close(
        _rms(lowrank.global_recurrent_weight()),
        lowrank.recurrent_target_global_rms,
        rtol=2e-6,
        atol=1e-9,
    )
    torch.testing.assert_close(
        _rms(lowrank.effective_recurrent_weight()),
        lowrank.recurrent_target_total_rms,
        rtol=2e-6,
        atol=1e-9,
    )
    assert tuple(lowrank.Vrec_global_left.shape) == (12, 8)
    assert tuple(lowrank.Vrec_global_right.shape) == (12, 8)
    assert int(torch.linalg.matrix_rank(lowrank.global_recurrent_weight())) <= 8
    assert isinstance(lowrank.recurrent_global_factor_seed, int)


def test_lowrank_branch_formula_and_no_double_localization():
    agent = _make_lowrank(seed=59, Nrec=10, rank=3, alpha=0.05)
    with torch.no_grad():
        agent.Vrec.fill_(1.0)
        agent.Vrec_global_left.zero_()
        agent.Vrec_global_right.zero_()

    expected_local = agent.recurrent_local_scale * agent.recurrent_kernel
    assert torch.equal(agent.local_recurrent_weight(), expected_local)
    assert torch.equal(agent.Wrec_local_effective, expected_local)
    assert torch.count_nonzero(agent.global_recurrent_weight()) == 0
    assert torch.equal(agent.effective_recurrent_weight(), expected_local)
    assert not torch.equal(
        expected_local,
        agent.recurrent_local_scale * agent.recurrent_kernel.square(),
    )

    with torch.no_grad():
        agent.Vrec.zero_()
        agent.Vrec_global_left.copy_(
            torch.arange(30, dtype=agent.Vrec.dtype).reshape(10, 3) / 30
        )
        agent.Vrec_global_right.copy_(
            torch.flip(agent.Vrec_global_left, dims=(0,))
        )
    expected_global = agent.recurrent_global_scale * (
        agent.Vrec_global_left @ agent.Vrec_global_right.T
    )
    assert torch.equal(agent.global_recurrent_weight(), expected_global)
    assert torch.equal(agent.Wrec_global_effective, expected_global)
    assert torch.equal(agent.effective_recurrent_weight(), expected_global)
    assert not torch.equal(
        expected_global, agent.recurrent_kernel * expected_global
    )


def test_lowrank_per_microstep_forward_and_all_branch_gradients_are_exact():
    agent = _make_lowrank(
        seed=61,
        Nrec=10,
        rank=3,
        alpha=0.05,
        iters_per_action=4,
        tau=2.0,
    )
    observation = agent.env.observation()
    agent.reset()
    agent.step(observation)
    actual_loss = agent.r.square().sum()
    actual_gradients = torch.autograd.grad(
        actual_loss,
        (agent.Vrec, agent.Vrec_global_left, agent.Vrec_global_right),
    )

    latent = agent.Vrec.detach().clone().requires_grad_(True)
    left = agent.Vrec_global_left.detach().clone().requires_grad_(True)
    right = agent.Vrec_global_right.detach().clone().requires_grad_(True)
    z = agent.z0[None, ...].detach().clone()
    r = torch.relu(z)
    feedforward = (
        (agent.Win * agent.mask_input).detach() @ observation[..., None]
    )
    kernel = agent.recurrent_kernel.detach()
    local_scale = agent.recurrent_local_scale.detach()
    global_scale = agent.recurrent_global_scale.detach()
    for _ in range(int(agent.iters_per_action)):
        effective = local_scale * (kernel * latent) + global_scale * (
            left @ right.T
        )
        recurrent = effective @ r
        z = (1 - 1 / agent.tau) * z + (1 / agent.tau) * (
            recurrent + feedforward + agent.brec.detach()
        )
        r = torch.relu(z)
    reference_gradients = torch.autograd.grad(
        r.square().sum(), (latent, left, right)
    )

    assert torch.equal(agent.r, r)
    for actual, expected in zip(actual_gradients, reference_gradients):
        assert torch.equal(actual, expected)


def test_lowrank_fixed_buffers_and_optimizer_update_all_learned_branches():
    agent = _make_lowrank(seed=67, Nrec=10, rank=3, alpha=0.05)
    parameter_names = dict(agent.named_parameters())
    buffer_names = dict(agent.named_buffers())
    for name in ("Vrec", "Vrec_global_left", "Vrec_global_right"):
        assert name in parameter_names
    fixed_names = (
        "recurrent_kernel",
        "recurrent_local_scale",
        "recurrent_global_scale",
        "recurrent_target_global_rms",
        "recurrent_target_total_rms",
    )
    for name in fixed_names:
        assert name in buffer_names
        assert buffer_names[name].requires_grad is False
    fixed_before = {
        name: buffer_names[name].detach().clone() for name in fixed_names
    }
    learned_before = {
        name: parameter_names[name].detach().clone()
        for name in ("Vrec", "Vrec_global_left", "Vrec_global_right")
    }

    optimizer = torch.optim.Adam(agent.parameters(), lr=0.01)
    probe = torch.linspace(0.1, 1.0, steps=agent.Nrec)[:, None]
    loss = (agent.effective_recurrent_weight() @ probe).square().sum()
    optimizer.zero_grad()
    loss.backward()
    for name in learned_before:
        gradient = parameter_names[name].grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0
    for name in fixed_names:
        assert buffer_names[name].grad is None
    optimizer.step()

    for name, before in fixed_before.items():
        assert torch.equal(buffer_names[name], before), name
    for name, before in learned_before.items():
        assert not torch.equal(parameter_names[name], before), name
    assert torch.equal(
        agent.effective_recurrent_weight(),
        agent.local_recurrent_weight() + agent.global_recurrent_weight(),
    )
    assert int(torch.linalg.matrix_rank(agent.global_recurrent_weight())) <= 3


def test_normalized_lowrank_initial_match_and_exact_branch_ratio():
    seed = 71
    old = _make_lowrank(seed=seed, Nrec=12, rank=4, alpha=0.05)
    old_rng_state = torch.random.get_rng_state().clone()
    normalized = _make_normalized_lowrank(
        seed=seed,
        Nrec=12,
        rank=4,
        alpha=0.05,
        ratio=0.49,
    )
    normalized_rng_state = torch.random.get_rng_state().clone()

    # The opt-in parameterization reuses every stochastic draw and starts at
    # the same total recurrent RMS as the established two-branch model.
    assert torch.equal(old_rng_state, normalized_rng_state)
    assert torch.equal(old.Vrec, normalized.Vrec)
    assert torch.equal(old.Vrec_global_left, normalized.Vrec_global_left)
    assert torch.equal(old.Vrec_global_right, normalized.Vrec_global_right)
    for name in ("z0", "Win", "brec", "Wout", "bout"):
        assert torch.equal(getattr(old, name), getattr(normalized, name)), name
    torch.testing.assert_close(
        _rms(normalized.Wrec_effective),
        _rms(old.Wrec_effective),
        rtol=2e-6,
        atol=1e-10,
    )

    local = normalized.Wrec_local_effective
    global_ = normalized.Wrec_global_effective
    torch.testing.assert_close(
        _rms(global_) / _rms(local),
        torch.tensor(0.49, dtype=local.dtype),
        rtol=2e-6,
        atol=1e-8,
    )
    assert torch.equal(normalized.Wrec_effective, local + global_)
    assert normalized.recurrent_shared_gain.requires_grad
    assert torch.equal(
        normalized.recurrent_shared_gain.detach(),
        normalized.recurrent_shared_gain_initial,
    )
    assert torch.equal(
        normalized.recurrent_branch_normalized_reference_total_rms,
        _rms(old.Wrec_effective),
    )


def test_normalized_lowrank_formula_microsteps_gradients_and_optimizer(
    monkeypatch,
):
    agent = _make_normalized_lowrank(
        seed=73,
        Nrec=10,
        rank=3,
        alpha=0.05,
        ratio=0.49,
        iters_per_action=4,
        tau=2.0,
    )
    fixed_names = (
        "recurrent_kernel",
        "recurrent_local_scale",
        "recurrent_global_scale",
        "recurrent_target_global_rms",
        "recurrent_target_total_rms",
        "recurrent_branch_normalized_reference_total_rms",
        "recurrent_shared_gain_initial",
    )
    fixed_before = {
        name: getattr(agent, name).detach().clone() for name in fixed_names
    }

    raw_local = agent.recurrent_local_scale * (
        agent.recurrent_kernel * agent.Vrec
    )
    raw_global = agent.recurrent_global_scale * (
        agent.Vrec_global_left @ agent.Vrec_global_right.T
    )
    expected_local = agent.recurrent_shared_gain * (
        raw_local / _rms(raw_local)
    )
    expected_global = (
        agent.recurrent_shared_gain
        * 0.49
        * (raw_global / _rms(raw_global))
    )
    assert torch.equal(agent.Wrec_local_effective, expected_local)
    assert torch.equal(agent.Wrec_global_effective, expected_global)
    assert torch.equal(
        agent.Wrec_effective, expected_local + expected_global
    )

    # The same normalized matrix is resolved inside each recurrent microstep.
    observation = agent.env.observation()
    agent.reset()
    effective_calls = []
    effective_recurrent_weight = agent.effective_recurrent_weight

    def counted_effective_recurrent_weight():
        effective_calls.append(None)
        return effective_recurrent_weight()

    monkeypatch.setattr(
        agent, "effective_recurrent_weight", counted_effective_recurrent_weight
    )
    agent.step(observation)
    assert len(effective_calls) == int(agent.iters_per_action)
    z, r, logpi, pi = _manual_line_step(agent, observation)
    assert torch.equal(agent.z, z)
    assert torch.equal(agent.r, r)
    assert torch.equal(agent.logpi, logpi)
    assert torch.equal(agent.pi, pi)

    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    probe = torch.linspace(0.1, 1.0, steps=agent.Nrec)[:, None]
    initial_gain = agent.recurrent_shared_gain.detach().clone()
    learned_names = (
        "Vrec",
        "Vrec_global_left",
        "Vrec_global_right",
        "recurrent_shared_gain",
    )
    for _ in range(12):
        target = torch.flip(probe, dims=(0,))
        loss = ((agent.Wrec_effective @ probe) - target).square().sum()
        optimizer.zero_grad()
        loss.backward()
        for name in learned_names:
            gradient = getattr(agent, name).grad
            assert gradient is not None, name
            assert torch.isfinite(gradient).all(), name
            assert torch.count_nonzero(gradient) > 0, name
        optimizer.step()

        local = agent.Wrec_local_effective
        global_ = agent.Wrec_global_effective
        assert torch.isfinite(agent.Wrec_effective).all()
        torch.testing.assert_close(
            _rms(global_) / _rms(local),
            torch.tensor(0.49, dtype=local.dtype),
            rtol=2e-6,
            atol=1e-8,
        )
        assert int(torch.linalg.matrix_rank(global_)) <= 3

    assert not torch.equal(agent.recurrent_shared_gain.detach(), initial_gain)
    for name, before in fixed_before.items():
        assert torch.equal(getattr(agent, name), before), name


def test_normalized_lowrank_l2_uses_effective_weight_not_scale_gauges():
    established = _make_lowrank(
        seed=79,
        Nrec=10,
        rank=3,
        alpha=0.05,
        W_reg=3e-7,
    )
    established_expected = established.W_reg * torch.stack(
        [parameter.square().sum() for parameter in established.parameters()]
    ).sum()
    assert torch.equal(established.calc_parameter_reg(), established_expected)

    agent = _make_normalized_lowrank(
        seed=79,
        Nrec=10,
        rank=3,
        alpha=0.05,
        ratio=0.49,
        W_reg=3e-7,
    )
    recurrent_ids = {
        id(agent.Vrec),
        id(agent.Vrec_global_left),
        id(agent.Vrec_global_right),
        id(agent.recurrent_shared_gain),
    }
    expected_terms = [
        parameter.square().sum()
        for parameter in agent.parameters()
        if id(parameter) not in recurrent_ids
    ]
    expected_terms.append(agent.Wrec_effective.square().sum())
    expected = agent.W_reg * torch.stack(expected_terms).sum()
    assert torch.equal(agent.calc_parameter_reg(), expected)

    # Rescaling latent coordinates does not change either the effective matrix
    # or its regularizer; those scales are not part of the scientific model.
    before = agent.Wrec_effective.detach().clone()
    before_regularizer = agent.calc_parameter_reg().detach().clone()
    with torch.no_grad():
        agent.Vrec.mul_(2.0)
        agent.Vrec_global_left.mul_(3.0)
    torch.testing.assert_close(agent.Wrec_effective, before, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(
        agent.calc_parameter_reg(), before_regularizer, rtol=1e-6, atol=1e-8
    )


def test_lowrank_rank_and_alpha_are_in_name_and_managed_identity(monkeypatch):
    variants = [
        (8, 0.05),
        (4, 0.05),
        (8, 0.10),
    ]
    names = []
    hashes = []
    for rank, alpha in variants:
        kwargs = _parsed_kwargs(
            monkeypatch,
            recurrent_mode="persistent_geodesic_lowrank_global",
            recurrent_global_rank=rank,
            recurrent_global_alpha=alpha,
        )
        torch.manual_seed(int(kwargs["seed"]))
        np.random.seed(int(kwargs["seed"]))
        environment = pysta.tasks.make_environment(kwargs, split="train")
        model = pysta.train_rnn._make_rnn(environment, kwargs)
        names.append(model.name)
        config = run_manager.build_training_config(
            kwargs, environment, model, repo_root=REPO_ROOT
        )
        hashes.append(run_manager.experiment_config_hash(config))
    assert all("persistent_geodesic_lowrank_global" in name for name in names)
    assert len(set(names)) == len(variants)
    assert len(set(hashes)) == len(variants)


@pytest.mark.parametrize(
    ("recurrent_mode", "recurrent_kernel_floor"),
    [
        ("persistent_geodesic", 0.0),
        ("persistent_geodesic_floored", 0.05),
    ],
)
def test_persistent_dynamics_use_kernel_times_latent_at_every_microstep(
    recurrent_mode, recurrent_kernel_floor
):
    agent = _make_line(
        recurrent_mode,
        Nrec=6,
        iters_per_action=3,
        tau=1.0,
        recurrent_kernel_floor=recurrent_kernel_floor,
    )
    with torch.no_grad():
        agent.z0.copy_(torch.linspace(0.2, 1.2, steps=6)[:, None])
        values = torch.linspace(0.02, 0.20, steps=36).reshape(6, 6)
        agent.Vrec.copy_(values)
        agent.Win.zero_()
        agent.brec.zero_()
        agent.Wout.zero_()
        agent.bout.zero_()
    agent.reset()

    effective = agent.recurrent_kernel * agent.Vrec
    expected = torch.relu(agent.z0[None, ...])
    for _ in range(3):
        expected = torch.relu(effective @ expected)

    agent.step(agent.env.observation())
    assert torch.equal(agent.effective_recurrent_weight(), effective)
    assert torch.equal(agent.Wrec_effective, effective)
    assert torch.equal(agent.r, expected)
    assert torch.equal(agent.z, expected)


@pytest.mark.parametrize(
    ("recurrent_mode", "recurrent_kernel_floor"),
    [
        ("persistent_geodesic", 0.0),
        ("persistent_geodesic_floored", 0.05),
    ],
)
def test_kernel_is_fixed_while_gradients_and_optimizer_update_vrec(
    recurrent_mode, recurrent_kernel_floor
):
    agent = _make_line(
        recurrent_mode,
        seed=31,
        recurrent_kernel_floor=recurrent_kernel_floor,
    )
    named_parameters = dict(agent.named_parameters())
    named_buffers = dict(agent.named_buffers())
    assert "Vrec" in named_parameters
    assert "recurrent_kernel" not in named_parameters
    assert "recurrent_kernel" in named_buffers
    assert agent.recurrent_kernel.requires_grad is False

    kernel_before = agent.recurrent_kernel.detach().clone()
    latent_before = agent.Vrec.detach().clone()
    effective_before = agent.Wrec_effective.detach().clone()
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.01)
    probe = torch.linspace(-1.0, 1.0, steps=agent.Nrec)[:, None]
    loss = (agent.effective_recurrent_weight() @ probe).square().sum()
    optimizer.zero_grad()
    loss.backward()
    assert agent.recurrent_kernel.grad is None
    assert agent.Vrec.grad is not None
    assert torch.isfinite(agent.Vrec.grad).all()
    assert torch.count_nonzero(agent.Vrec.grad) > 0
    optimizer.step()

    assert torch.equal(agent.recurrent_kernel, kernel_before)
    assert not torch.equal(agent.Vrec, latent_before)
    assert not torch.equal(agent.Wrec_effective, effective_before)
    assert torch.equal(
        agent.Wrec_effective, agent.recurrent_kernel * agent.Vrec
    )


def test_no_double_localization_and_tiny_initial_effective_match():
    legacy = _make_line("legacy", seed=47, W_reg=3e-7)
    persistent = _make_line(
        "persistent_geodesic", seed=47, W_reg=3e-7
    )

    # Persistent V receives the same unlocalized Gaussian draw that the old
    # initializer used before its one and only locality multiplication.
    expected_latent = _pre_change_raw_recurrent(seed=47, nrec=legacy.Nrec)
    assert torch.equal(persistent.Vrec, expected_latent)
    assert torch.equal(persistent.Wrec_effective, legacy.Wrec)
    assert torch.equal(
        persistent.Wrec_effective,
        persistent.recurrent_kernel * persistent.Vrec,
    )

    # An all-one latent matrix distinguishes K from an accidental K squared.
    with torch.no_grad():
        persistent.Vrec.fill_(1.0)
    assert torch.equal(
        persistent.effective_recurrent_weight(), persistent.recurrent_kernel
    )
    assert not torch.equal(
        persistent.effective_recurrent_weight(),
        persistent.recurrent_kernel.square(),
    )

    # The existing objective remains literal parameter L2. Vrec is the learned
    # recurrent parameter in this mode; no new effective-weight special case is
    # introduced into the frozen training objective.
    persistent = _make_line(
        "persistent_geodesic", seed=47, W_reg=3e-7
    )
    expected_parameter_l2 = persistent.W_reg * torch.stack(
        [parameter.square().sum() for parameter in persistent.parameters()]
    ).sum()
    assert torch.equal(
        persistent.calc_parameter_reg(), expected_parameter_l2
    )

    floored = _make_line(
        "persistent_geodesic_floored",
        seed=47,
        W_reg=3e-7,
        recurrent_kernel_floor=0.05,
    )
    assert torch.equal(floored.Vrec, expected_latent)
    with torch.no_grad():
        floored.Vrec.fill_(1.0)
    assert torch.equal(floored.Wrec_effective, floored.recurrent_kernel)
    assert not torch.equal(
        floored.Wrec_effective, floored.recurrent_kernel.square()
    )
    pure_kernel = torch.exp(-floored.distance_matrix / floored.line_decay)
    assert not torch.equal(
        floored.Wrec_effective, pure_kernel * floored.recurrent_kernel
    )


@pytest.mark.skipif(
    not N480_EMBEDDING.is_dir(),
    reason="The preserved N480 cortical embedding artifact is not installed.",
)
def test_n480_initial_effective_floored_and_lowrank_rms_matching():
    common = {
        "Nrec": 480,
        "W_reg": 2e-7,
        "r_reg": 1e-5,
        "line_decay": 0.12,
        "line_init_scale": 1.0,
        "use_local_init": True,
        "local_fraction": 0.25,
        "readout_mode": "global",
        "embedding_name": "mpfc_projected_mask_linear0p1",
        "embedding_species": "human",
        "embedding_seed": 42,
        "rec_noise": 0.0,
        "iters_per_action": 1,
        "tau": 5.0,
    }
    torch.manual_seed(1)
    np.random.seed(1)
    legacy = CorticallyEmbeddedRNN(
        _make_env(seed=1),
        recurrent_mode="legacy",
        dist_reg=1e-7,
        **common,
    )
    torch.manual_seed(1)
    np.random.seed(1)
    persistent = CorticallyEmbeddedRNN(
        _make_env(seed=1),
        recurrent_mode="persistent_geodesic",
        dist_reg=0.0,
        **common,
    )
    torch.manual_seed(1)
    np.random.seed(1)
    floored = CorticallyEmbeddedRNN(
        _make_env(seed=1),
        recurrent_mode="persistent_geodesic_floored",
        recurrent_kernel_floor=0.05,
        dist_reg=0.0,
        **common,
    )
    floored_rng_state = torch.random.get_rng_state().clone()
    torch.manual_seed(1)
    np.random.seed(1)
    lowrank = CorticallyEmbeddedRNN(
        _make_env(seed=1),
        recurrent_mode="persistent_geodesic_lowrank_global",
        recurrent_global_rank=8,
        recurrent_global_alpha=0.05,
        dist_reg=0.0,
        **common,
    )
    lowrank_rng_state = torch.random.get_rng_state().clone()
    torch.manual_seed(1)
    np.random.seed(1)
    normalized = CorticallyEmbeddedRNN(
        _make_env(seed=1),
        recurrent_mode="persistent_geodesic_lowrank_global_normalized",
        recurrent_global_rank=8,
        recurrent_global_alpha=0.05,
        recurrent_global_local_rms_ratio=0.49,
        dist_reg=0.0,
        **common,
    )
    normalized_rng_state = torch.random.get_rng_state().clone()

    assert torch.equal(persistent.distance_matrix, legacy.distance_matrix)
    assert torch.equal(
        persistent.recurrent_kernel,
        torch.exp(-persistent.distance_matrix / 0.12),
    )
    assert torch.equal(persistent.Wrec_effective, legacy.Wrec)
    for name in ("z0", "Win", "brec", "Wout", "bout"):
        assert torch.equal(getattr(persistent, name), getattr(legacy, name)), name

    # The new mode preserves the same iid latent draw and all unrelated
    # initialization. Its fixed c matches kernel RMS (and hence expected
    # effective RMS), without making the anatomical kernel seed-dependent.
    assert torch.equal(floored.distance_matrix, persistent.distance_matrix)
    assert torch.equal(floored.Vrec, persistent.Vrec)
    for name in ("z0", "Win", "brec", "Wout", "bout"):
        assert torch.equal(getattr(floored, name), getattr(persistent, name)), name
    alpha = 0.05
    pure_kernel = persistent.recurrent_kernel
    mixed = (1.0 - alpha) * pure_kernel + alpha
    expected_scale = torch.sqrt(
        pure_kernel.square().mean() / mixed.square().mean()
    )
    expected_floored = expected_scale * mixed
    torch.testing.assert_close(
        floored.recurrent_kernel, expected_floored, rtol=1e-7, atol=1e-8
    )
    assert floored.recurrent_kernel_rms_scale == pytest.approx(
        0.8175, abs=5e-5
    )
    torch.testing.assert_close(
        floored.recurrent_kernel.square().mean(),
        pure_kernel.square().mean(),
        rtol=1e-7,
        atol=1e-9,
    )
    pure_effective_rms = persistent.Wrec_effective.square().mean().sqrt()
    floored_effective_rms = floored.Wrec_effective.square().mean().sqrt()
    realized_rms_ratio = float(
        (floored_effective_rms / pure_effective_rms).detach()
    )
    assert realized_rms_ratio == pytest.approx(1.0, rel=0.02)

    # The actual seed-1 N480 experiment matches both realized RMS targets while
    # leaving every shared initialization draw and the training RNG unchanged.
    assert torch.equal(lowrank.recurrent_kernel, persistent.recurrent_kernel)
    assert torch.equal(lowrank.Vrec, floored.Vrec)
    for name in ("z0", "Win", "brec", "Wout", "bout"):
        assert torch.equal(getattr(lowrank, name), getattr(floored, name)), name
    assert torch.equal(lowrank_rng_state, floored_rng_state)
    torch.testing.assert_close(
        _rms(lowrank.Wrec_effective),
        _rms(floored.Wrec_effective),
        rtol=1e-7,
        atol=1e-10,
    )
    reference_global = expected_scale * alpha * lowrank.Vrec
    torch.testing.assert_close(
        _rms(lowrank.Wrec_global_effective),
        _rms(reference_global),
        rtol=1e-7,
        atol=1e-10,
    )
    assert int(torch.linalg.matrix_rank(lowrank.Wrec_global_effective)) == 8

    # The branch-normalized experiment keeps the same stochastic
    # initialization and old total RMS, while declaring exactly the fixed
    # global/local branch RMS ratio used for the new hypothesis test.
    assert torch.equal(normalized_rng_state, lowrank_rng_state)
    assert torch.equal(normalized.Vrec, lowrank.Vrec)
    assert torch.equal(
        normalized.Vrec_global_left, lowrank.Vrec_global_left
    )
    assert torch.equal(
        normalized.Vrec_global_right, lowrank.Vrec_global_right
    )
    for name in ("z0", "Win", "brec", "Wout", "bout"):
        assert torch.equal(getattr(normalized, name), getattr(lowrank, name)), name
    torch.testing.assert_close(
        _rms(normalized.Wrec_effective),
        _rms(lowrank.Wrec_effective),
        rtol=2e-6,
        atol=1e-10,
    )
    observed_ratio = _rms(normalized.Wrec_global_effective) / _rms(
        normalized.Wrec_local_effective
    )
    torch.testing.assert_close(
        observed_ratio,
        torch.tensor(0.49, dtype=observed_ratio.dtype),
        rtol=2e-6,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    ("recurrent_mode", "recurrent_kernel_floor"),
    [
        ("persistent_geodesic", 0.0),
        ("persistent_geodesic_floored", 0.05),
    ],
)
def test_managed_best_checkpoint_and_analysis_reconstruction_support_modes(
    monkeypatch, tmp_path, recurrent_mode, recurrent_kernel_floor
):
    kwargs = _parsed_kwargs(
        monkeypatch,
        recurrent_mode=recurrent_mode,
        recurrent_kernel_floor=recurrent_kernel_floor,
    )
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    training_config = run_manager.build_training_config(
        kwargs,
        environment,
        model,
        repo_root=REPO_ROOT,
    )
    assert training_config["arguments"]["recurrent_mode"] == recurrent_mode
    assert training_config["arguments"]["recurrent_kernel_floor"] == (
        recurrent_kernel_floor
    )

    run_dir, document = run_manager.prepare_run_directory(
        basedir=tmp_path,
        repo_root=REPO_ROOT,
        run_name="persistent-reconstruction-test",
        training_config=training_config,
        launch_controls={"training_device": "cpu"},
        resume=False,
    )
    mechanism = document["summary"]["cortical_mechanism"]
    assert mechanism["recurrent_mode"] == recurrent_mode
    assert mechanism["recurrent_kernel_floor"] == recurrent_kernel_floor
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

    # The existing wrapper resolves the canonical best.pt, and its collection
    # reconstruction helper strictly reloads the new parameter/buffer layout.
    paths = wrapper.resolve_managed_run(run_dir.name, repo_root=tmp_path)
    assert paths.checkpoint == checkpoint.resolve()
    state_path, config_path = infer_portable_files(paths.checkpoint)
    reconstructed, loaded_kwargs = reconstruct_trained_model(
        state_path, config_path
    )
    assert loaded_kwargs["recurrent_mode"] == recurrent_mode
    assert loaded_kwargs["recurrent_kernel_floor"] == recurrent_kernel_floor
    assert reconstructed.recurrent_mode == recurrent_mode
    assert reconstructed.recurrent_kernel_floor == recurrent_kernel_floor
    assert set(reconstructed.state_dict()) == set(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(reconstructed.state_dict()[name], expected), name
    assert torch.equal(
        reconstructed.Wrec_effective, reconstructed.recurrent_kernel * reconstructed.Vrec
    )


def test_managed_checkpoint_and_analysis_reconstruct_lowrank_mode(
    monkeypatch, tmp_path
):
    kwargs = _parsed_kwargs(
        monkeypatch,
        recurrent_mode="persistent_geodesic_lowrank_global",
        recurrent_global_rank=8,
        recurrent_global_alpha=0.05,
    )
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    training_config = run_manager.build_training_config(
        kwargs, environment, model, repo_root=REPO_ROOT
    )
    assert training_config["arguments"]["recurrent_mode"] == (
        "persistent_geodesic_lowrank_global"
    )
    assert training_config["arguments"]["recurrent_global_rank"] == 8
    assert training_config["arguments"]["recurrent_global_alpha"] == 0.05

    run_dir, document = run_manager.prepare_run_directory(
        basedir=tmp_path,
        repo_root=REPO_ROOT,
        run_name="lowrank-reconstruction-test",
        training_config=training_config,
        launch_controls={"training_device": "cpu"},
        resume=False,
    )
    mechanism = document["summary"]["cortical_mechanism"]
    assert mechanism["recurrent_mode"] == "persistent_geodesic_lowrank_global"
    assert mechanism["recurrent_global_rank"] == 8
    assert mechanism["recurrent_global_alpha"] == 0.05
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

    paths = wrapper.resolve_managed_run(run_dir.name, repo_root=tmp_path)
    assert paths.checkpoint == checkpoint.resolve()
    state_path, config_path = infer_portable_files(paths.checkpoint)
    reconstructed, loaded_kwargs = reconstruct_trained_model(
        state_path, config_path
    )
    assert loaded_kwargs["recurrent_mode"] == (
        "persistent_geodesic_lowrank_global"
    )
    assert loaded_kwargs["recurrent_global_rank"] == 8
    assert loaded_kwargs["recurrent_global_alpha"] == 0.05
    assert reconstructed.recurrent_global_factor_seed == (
        model.recurrent_global_factor_seed
    )
    assert set(reconstructed.state_dict()) == set(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(reconstructed.state_dict()[name], expected), name
    assert torch.equal(
        reconstructed.Wrec_local_effective,
        model.Wrec_local_effective,
    )
    assert torch.equal(
        reconstructed.Wrec_global_effective,
        model.Wrec_global_effective,
    )
    assert torch.equal(reconstructed.Wrec_effective, model.Wrec_effective)


def test_managed_checkpoint_and_analysis_reconstruct_normalized_lowrank_mode(
    monkeypatch, tmp_path
):
    kwargs = _parsed_kwargs(
        monkeypatch,
        recurrent_mode="persistent_geodesic_lowrank_global_normalized",
        recurrent_global_rank=8,
        recurrent_global_alpha=0.05,
        recurrent_global_local_rms_ratio=0.49,
    )
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    training_config = run_manager.build_training_config(
        kwargs, environment, model, repo_root=REPO_ROOT
    )

    run_dir, document = run_manager.prepare_run_directory(
        basedir=tmp_path,
        repo_root=REPO_ROOT,
        run_name="normalized-lowrank-reconstruction-test",
        training_config=training_config,
        launch_controls={"training_device": "cpu"},
        resume=False,
    )
    mechanism = document["summary"]["cortical_mechanism"]
    assert mechanism["recurrent_mode"] == (
        "persistent_geodesic_lowrank_global_normalized"
    )
    assert mechanism["recurrent_global_rank"] == 8
    assert mechanism["recurrent_global_alpha"] == 0.05
    assert mechanism["recurrent_global_local_rms_ratio"] == 0.49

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
    paths = wrapper.resolve_managed_run(run_dir.name, repo_root=tmp_path)
    assert paths.checkpoint == checkpoint.resolve()
    state_path, config_path = infer_portable_files(paths.checkpoint)
    reconstructed, loaded_kwargs = reconstruct_trained_model(
        state_path, config_path
    )

    assert loaded_kwargs["recurrent_mode"] == (
        "persistent_geodesic_lowrank_global_normalized"
    )
    assert loaded_kwargs["recurrent_global_local_rms_ratio"] == 0.49
    assert set(reconstructed.state_dict()) == set(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(reconstructed.state_dict()[name], expected), name
    assert torch.equal(
        reconstructed.Wrec_local_effective, model.Wrec_local_effective
    )
    assert torch.equal(
        reconstructed.Wrec_global_effective, model.Wrec_global_effective
    )
    assert torch.equal(reconstructed.Wrec_effective, model.Wrec_effective)


def test_old_config_without_recurrent_mode_reconstructs_legacy_checkpoint(
    monkeypatch, tmp_path
):
    kwargs = _parsed_kwargs(monkeypatch, recurrent_mode="legacy")
    kwargs.pop("recurrent_mode")
    kwargs.pop("recurrent_kernel_floor")
    kwargs.pop("recurrent_global_rank")
    kwargs.pop("recurrent_global_alpha")
    kwargs.pop("recurrent_global_local_rms_ratio")
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    assert model.recurrent_mode == "legacy"
    assert "recurrent_kernel" not in model.state_dict()
    assert "Vrec" not in model.state_dict()

    training_config = run_manager.build_training_config(
        kwargs, environment, model, repo_root=REPO_ROOT
    )
    assert "recurrent_mode" not in training_config["arguments"]
    assert "recurrent_kernel_floor" not in training_config["arguments"]
    assert "recurrent_global_rank" not in training_config["arguments"]
    assert "recurrent_global_alpha" not in training_config["arguments"]
    assert "recurrent_global_local_rms_ratio" not in training_config["arguments"]
    run_dir, document = run_manager.prepare_run_directory(
        basedir=tmp_path,
        repo_root=REPO_ROOT,
        run_name="historical-legacy-test",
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
    assert "recurrent_mode" not in loaded_kwargs
    assert "recurrent_kernel_floor" not in loaded_kwargs
    assert "recurrent_global_rank" not in loaded_kwargs
    assert "recurrent_global_alpha" not in loaded_kwargs
    assert "recurrent_global_local_rms_ratio" not in loaded_kwargs
    assert reconstructed.recurrent_mode == "legacy"
    assert reconstructed.recurrent_kernel_floor == 0.0
    assert reconstructed.recurrent_global_rank == 0
    assert reconstructed.recurrent_global_alpha == 0.0
    assert reconstructed.recurrent_global_local_rms_ratio == 0.0
    assert set(reconstructed.state_dict()) == set(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(reconstructed.state_dict()[name], expected), name


def test_old_persistent_config_without_floor_reconstructs_checkpoint(
    monkeypatch, tmp_path
):
    kwargs = _parsed_kwargs(monkeypatch, recurrent_mode="persistent_geodesic")
    kwargs.pop("recurrent_kernel_floor")
    kwargs.pop("recurrent_global_rank")
    kwargs.pop("recurrent_global_alpha")
    kwargs.pop("recurrent_global_local_rms_ratio")
    torch.manual_seed(int(kwargs["seed"]))
    np.random.seed(int(kwargs["seed"]))
    environment = pysta.tasks.make_environment(kwargs, split="train")
    model = pysta.train_rnn._make_rnn(environment, kwargs)
    assert model.recurrent_mode == "persistent_geodesic"
    assert model.recurrent_kernel_floor == 0.0

    training_config = run_manager.build_training_config(
        kwargs, environment, model, repo_root=REPO_ROOT
    )
    assert "recurrent_kernel_floor" not in training_config["arguments"]
    assert "recurrent_global_rank" not in training_config["arguments"]
    assert "recurrent_global_alpha" not in training_config["arguments"]
    assert "recurrent_global_local_rms_ratio" not in training_config["arguments"]
    run_dir, document = run_manager.prepare_run_directory(
        basedir=tmp_path,
        repo_root=REPO_ROOT,
        run_name="historical-persistent-test",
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
    assert loaded_kwargs["recurrent_mode"] == "persistent_geodesic"
    assert "recurrent_kernel_floor" not in loaded_kwargs
    assert "recurrent_global_rank" not in loaded_kwargs
    assert "recurrent_global_alpha" not in loaded_kwargs
    assert "recurrent_global_local_rms_ratio" not in loaded_kwargs
    assert reconstructed.recurrent_mode == "persistent_geodesic"
    assert reconstructed.recurrent_kernel_floor == 0.0
    assert reconstructed.recurrent_global_rank == 0
    assert reconstructed.recurrent_global_alpha == 0.0
    assert reconstructed.recurrent_global_local_rms_ratio == 0.0
    assert set(reconstructed.state_dict()) == set(model.state_dict())
    for name, expected in model.state_dict().items():
        assert torch.equal(reconstructed.state_dict()[name], expected), name
