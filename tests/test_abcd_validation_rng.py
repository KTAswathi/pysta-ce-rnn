"""Focused contracts for deterministic, training-neutral ABCD validation."""

from __future__ import annotations

import csv

import numpy as np
import torch

import pysta
from pysta import run_manager


def _kwargs():
    return {
        "task": "abcd_fmri",
        "batch_size": 1,
        "seed": 7,
        "configuration_seed": 11,
        "train_configuration_seed": 13,
        "num_train_configurations": 5,
        "n_loops": 1,
        "instruction_repeats": 1,
        "max_navigation_steps": 6,
        "start_position_policy": "exclude_first_goal",
        "min_goal_distance": 2,
        "evaluation_mode": "familiar",
    }


def _numpy_rng_equal(left, right):
    return (
        left[0] == right[0]
        and np.array_equal(left[1], right[1])
        and left[2:] == right[2:]
    )


def _environment_signature(env):
    return {
        "rng": run_manager.canonical_json(env.rng.bit_generator.state),
        "block_counter": int(env._block_counter),
        "configuration": env.configuration.clone(),
        "instruction_direction": env.instruction_direction.clone(),
        "execution_relation": env.execution_relation.clone(),
        "loc": env.loc.clone(),
        "phase": env.phase.clone(),
        "finished": env.finished.clone(),
    }


def _assert_environment_signature_equal(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if torch.is_tensor(left[key]):
            assert torch.equal(left[key], right[key])
        else:
            assert left[key] == right[key]


def _make_agent(train_env):
    return pysta.agents.VanillaRNN(
        train_env,
        Nrec=4,
        rec_noise=0.01,
        iters_per_action=[1, 2],
        tau=2,
        force_optimal=True,
        W_reg=1e-4,
        r_reg=1e-5,
        ent_reg=1e-4,
    )


def test_routine_validation_is_repeatable_and_restores_rng_and_state():
    torch.manual_seed(123)
    np.random.seed(124)
    train_env = pysta.tasks.make_environment(_kwargs(), split="train")
    eval_env = pysta.tasks.make_environment(_kwargs(), split="eval")
    agent = _make_agent(train_env)

    torch_before = torch.random.get_rng_state().clone()
    numpy_before = np.random.get_state()
    eval_before = _environment_signature(eval_env)
    eval_rng_before = eval_env.rng
    eval_transient_before = {
        name: getattr(eval_env, name)
        for name in pysta.train_rnn._ABCD_ENV_TRANSIENT_STATE_NAMES
        if hasattr(eval_env, name)
    }
    parameters_before = {
        name: value.detach().clone()
        for name, value in agent.state_dict().items()
    }
    transient_before = {
        name: getattr(agent, name)
        for name in pysta.train_rnn._AGENT_TRANSIENT_STATE_NAMES
        if hasattr(agent, name)
    }

    first = pysta.train_rnn._evaluate_abcd(
        agent, eval_env, 1, evaluation_mode="familiar"
    )
    second = pysta.train_rnn._evaluate_abcd(
        agent, eval_env, 1, evaluation_mode="familiar"
    )

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert run_manager.metrics_json_safe(first[2]) == run_manager.metrics_json_safe(
        second[2]
    )
    assert first[2]["validation_recurrent_noise_seed"] == eval_env.seed
    assert first[2]["validation_rng_replayed"] is True
    assert torch.equal(torch.random.get_rng_state(), torch_before)
    assert _numpy_rng_equal(np.random.get_state(), numpy_before)
    _assert_environment_signature_equal(
        _environment_signature(eval_env), eval_before
    )
    assert eval_env.rng is eval_rng_before
    for name, value in eval_transient_before.items():
        assert getattr(eval_env, name) is value
    assert agent.env is train_env
    assert agent.greedy is False
    assert agent.force_optimal is True
    for name, value in transient_before.items():
        assert getattr(agent, name) is value
    for name, value in agent.state_dict().items():
        assert torch.equal(value, parameters_before[name])


def _one_training_update(*, insert_validation):
    torch.manual_seed(333)
    np.random.seed(444)
    train_env = pysta.tasks.make_environment(_kwargs(), split="train")
    eval_env = pysta.tasks.make_environment(_kwargs(), split="eval")
    agent = _make_agent(train_env)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)

    if insert_validation:
        pysta.train_rnn._evaluate_abcd(
            agent, eval_env, 1, evaluation_mode="familiar"
        )

    optimizer.zero_grad()
    loss = agent.forward()
    loss.backward()
    optimizer.step()
    return {
        "loss": loss.detach().clone(),
        "model": {
            name: value.detach().clone()
            for name, value in agent.state_dict().items()
        },
        "optimizer": [
            value.detach().clone()
            for state in optimizer.state.values()
            for value in state.values()
            if torch.is_tensor(value)
        ],
        "torch_rng": torch.random.get_rng_state().clone(),
        "numpy_rng": np.random.get_state(),
        "train_environment": _environment_signature(train_env),
    }


def test_next_training_update_is_unchanged_when_validation_is_inserted():
    direct = _one_training_update(insert_validation=False)
    validated = _one_training_update(insert_validation=True)

    assert torch.equal(direct["loss"], validated["loss"])
    assert direct["model"].keys() == validated["model"].keys()
    for name in direct["model"]:
        assert torch.equal(direct["model"][name], validated["model"][name])
    assert len(direct["optimizer"]) == len(validated["optimizer"])
    for left, right in zip(direct["optimizer"], validated["optimizer"]):
        assert torch.equal(left, right)
    assert torch.equal(direct["torch_rng"], validated["torch_rng"])
    assert _numpy_rng_equal(direct["numpy_rng"], validated["numpy_rng"])
    _assert_environment_signature_equal(
        direct["train_environment"], validated["train_environment"]
    )


def test_best_checkpoint_ranks_accuracy_then_total_validation_loss():
    better = pysta.train_rnn._validation_checkpoint_is_better

    # Accuracy is primary even when the candidate has a higher loss.
    assert better(0.7, 9.0, best_accuracy=0.6, best_loss=1.0) is True
    assert better(0.5, 0.1, best_accuracy=0.6, best_loss=1.0) is False

    # Total validation loss is consulted only on an exact accuracy tie.
    assert better(0.6, 0.9, best_accuracy=0.6, best_loss=1.0) is True
    assert better(0.6, 1.1, best_accuracy=0.6, best_loss=1.0) is False
    assert better(0.6, 1.0, best_accuracy=0.6, best_loss=1.0) is False


def test_validation_curve_infers_same_accuracy_first_checkpoint_rule():
    history = [
        {"update": 0, "accuracy": 0.4, "loss": 0.2},
        {"update": 5, "accuracy": 0.6, "loss": 2.0},
        {"update": 10, "accuracy": 0.6, "loss": 1.0},
        {"update": 15, "accuracy": 0.6, "loss": 1.0},
    ]
    summary = run_manager._validation_curve_checkpoint_summary(history)
    assert summary["best_update"] == 10
    assert summary["best_row"] == history[2]
    assert pysta.train_rnn._best_accuracy_from_history(history, 10) == 0.6


def test_validation_curve_identifies_best_and_latest_checkpoint_metrics(tmp_path):
    history = [
        {
            "update": 0,
            "loss": 2.0,
            "accuracy": 0.2,
            "best_loss": 2.0,
            "elapsed_minutes": 0.0,
        },
        {
            "update": 5,
            "loss": 1.0,
            "accuracy": 0.8,
            "best_loss": 1.0,
            "elapsed_minutes": 1.0,
        },
        {
            "update": 10,
            "loss": 1.5,
            "accuracy": 0.8,
            "best_loss": 1.0,
            "elapsed_minutes": 2.0,
        },
    ]
    run_manager.save_validation_metrics(
        tmp_path,
        [
            {"update": row["update"], "loss": row["loss"], "accuracy": row["accuracy"]}
            for row in history
        ],
    )
    csv_path, png_path = run_manager.save_validation_curve(
        tmp_path,
        history,
        best_update=5,
        latest_checkpoint_update=11,
    )

    with csv_path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["checkpoint_role"] == "best.pt"
    assert rows[1]["loss"] == "1.0"
    assert rows[1]["accuracy"] == "0.8"
    assert rows[2]["checkpoint_role"] == "latest.pt:last_validation"
    assert rows[2]["latest_checkpoint_update"] == "11"
    assert rows[2]["loss"] == "1.5"
    assert rows[2]["accuracy"] == "0.8"
    metrics = run_manager.load_validation_metrics(tmp_path)
    assert [(row["update"], row["loss"], row["accuracy"]) for row in metrics] == [
        (row["update"], row["loss"], row["accuracy"]) for row in history
    ]
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # The single-marker path handles best.pt and latest.pt at the same point.
    same_dir = tmp_path / "same"
    same_dir.mkdir()
    _, same_png = run_manager.save_validation_curve(
        same_dir,
        history[:1],
        best_update=0,
        latest_checkpoint_update=0,
    )
    assert same_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
