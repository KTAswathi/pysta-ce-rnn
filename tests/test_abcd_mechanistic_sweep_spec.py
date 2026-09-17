import json
from pathlib import Path
import sys

import pytest

import pysta
from scripts.ABCD_task import launch_abcd_mechanistic_sweep as launcher


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "configs" / "abcd_fmri_mechanistic_sweep.yaml"


EXPECTED_CONDITIONS = [
    ("baseline", 0.25, 1e-7, 0.12, 1.0, 1),
    ("dr0_ld006", 0.25, 0.0, 0.06, 1.63336540619044, 1),
    ("dr0_ld012", 0.25, 0.0, 0.12, 1.0, 1),
    ("dr0_ld024", 0.25, 0.0, 0.24, 0.5570192237699464, 1),
    ("dr1e7_ld006", 0.25, 1e-7, 0.06, 1.63336540619044, 1),
    ("dr1e7_ld024", 0.25, 1e-7, 0.24, 0.5570192237699464, 1),
    ("dr1e6_ld006", 0.25, 1e-6, 0.06, 1.63336540619044, 1),
    ("dr1e6_ld012", 0.25, 1e-6, 0.12, 1.0, 1),
    ("dr1e6_ld024", 0.25, 1e-6, 0.24, 0.5570192237699464, 1),
    ("input80", 1.0 / 6.0, 1e-7, 0.12, 1.0, 1),
    ("global_input", 1.0, 1e-7, 0.12, 1.0, 1),
    ("reg_only_rmsmatched", 0.25, 1e-7, 0.12, 0.09321772706517362, 0),
    ("no_rec_geometry_rmsmatched", 0.25, 0.0, 0.12, 0.09321772706517362, 0),
    (
        "global_no_rec_geometry_rmsmatched",
        1.0,
        0.0,
        0.12,
        0.09321772706517362,
        0,
    ),
]


def test_frozen_sweep_spec_has_exact_declared_conditions_and_settings():
    spec = launcher.load_spec(SPEC_PATH)
    actual = [
        (
            cell["tag"],
            cell["local_fraction"],
            cell["dist_reg"],
            cell["line_decay"],
            cell["line_init_scale"],
            cell["use_local_init"],
        )
        for cell in spec["conditions"]
    ]
    assert actual == EXPECTED_CONDITIONS
    assert spec["model_seeds"] == [1]
    assert spec["training_updates"] == 50000
    fixed = spec["fixed_cli_arguments"]
    assert fixed["num_epochs"] == 50000
    assert fixed["Nrec"] == 480
    assert fixed["lrate"] == pytest.approx(1e-4)
    assert fixed["batch_size"] == 8
    assert fixed["run_final_fmri_evaluation"] == 1
    assert fixed["readout_mode"] == "global"
    assert spec["fixed_design"]["checkpoint_selection"] == (
        "highest validation accuracy; ties broken by lower total validation loss"
    )
    assert spec["fixed_design"]["trial_collection_frozen"] is True
    assert spec["fixed_design"]["analysis_pipeline_frozen"] is True


def test_launcher_serializes_spec_values_without_rederiving_them():
    spec = launcher.load_spec(SPEC_PATH)
    commands = launcher.selected_commands(
        spec,
        tags=["reg_only_rmsmatched"],
        seeds=[1],
        python_executable="python",
    )
    assert len(commands) == 1
    command = commands[0]

    def value_after(option):
        return command[command.index(option) + 1]

    assert command[:3] == ["python", "-m", "pysta.train_rnn"]
    assert value_after("--num_epochs") == "50000"
    assert value_after("--seed") == "1"
    assert value_after("--train_task_seed") == "1"
    assert value_after("--local_fraction") == "0.25"
    assert value_after("--dist_reg") == "1e-07"
    assert value_after("--line_decay") == "0.12"
    assert value_after("--line_init_scale") == "0.09321772706517362"
    assert value_after("--use_local_init") == "0"
    assert value_after("--run_name") == "abcd_mech_reg_only_rmsmatched_s1"


def test_baseline_command_round_trips_through_training_parser(monkeypatch):
    spec = launcher.load_spec(SPEC_PATH)
    command = launcher.selected_commands(
        spec,
        tags=["baseline"],
        seeds=[1],
        python_executable="python",
    )[0]
    monkeypatch.setattr(sys, "argv", ["train_rnn.py", *command[3:]])
    parsed = pysta.argparser.parse_args()
    assert parsed["task"] == "abcd_fmri"
    assert parsed["num_epochs"] == 50000
    assert parsed["seed"] == parsed["train_task_seed"] == 1
    assert parsed["run_final_fmri_evaluation"] is True
    assert len(pysta.tasks.make_fmri_evaluation_schedule(parsed)) == 20


def test_launcher_defaults_to_all_fourteen_cells_and_rejects_unknown_subset():
    spec = launcher.load_spec(SPEC_PATH)
    assert len(launcher.selected_commands(spec, python_executable="python")) == 14
    assert len(
        launcher.selected_commands(
            spec,
            excluded_tags=["baseline"],
            python_executable="python",
        )
    ) == 13
    with pytest.raises(ValueError, match="Unknown condition"):
        launcher.selected_commands(spec, tags=["not_declared"])
    with pytest.raises(ValueError, match="Undeclared model seed"):
        launcher.selected_commands(spec, seeds=[999])


def test_spec_is_json_compatible_yaml_without_optional_parser_dependency():
    with SPEC_PATH.open("r", encoding="utf-8") as handle:
        parsed = json.load(handle)
    assert parsed["schema"] == "abcd_fmri_mechanistic_sweep/v1"
