# Experiment configurations: one architecture, three tasks, switchable hypotheses

Every file in this directory describes an experiment for the shared cortical
RNN (`pysta.agents.CorticallyEmbeddedRNN` on the N480 human mPFC embedding
with the Area-25 anchor) in four sections: `task`, `model`, `hypotheses`,
`training` (with `task_overrides`), plus `task_options` for the environment
settings that only one task has, and an optional `run` block for managed
runs. `extends:` composes files (child entries override the parent). The
resolver in `pysta/experiment_config.py` turns a file into exactly the
keyword arguments that `pysta.argparser.parse_args` would produce for an
equivalent command line, so task-conditioned defaults, validations and the
managed-run identity hash remain the property of the existing CLI.

```bash
# print the equivalent CLI command (nothing runs)
python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml --print-command
# same hypothesis configuration on the other task
python scripts/train_from_config.py configs/experiments/two_port_symmetric.yaml --task maze --print-command
# build the environment and model, print the identity hash and routing, do not train
python scripts/train_from_config.py configs/experiments/maze_baseline.yaml --dry-run
# override any entry from the command line
python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml \
    --set training.seed=2 --set hypotheses.conduction_delay.enabled=true --dry-run
# train (managed run under models/experiments/<task>/<run.name>_<hash>/)
python scripts/train_from_config.py configs/experiments/two_port_conduction_delay.yaml --task maze
```

Switching `task` keeps `model` and `hypotheses` identical; only
`training.task_overrides.<task>` and `task_options.<task>` differ, which is
where the task-forced differences (inputs, outputs, trial structure, learning
rate, batch size) live.

## Files

| file | purpose |
|---|---|
| `shared_architecture.yaml` | the shared RNN/embedding/training scaffold and the four hypotheses that the bare CLI defaults already enable |
| `abcd_baseline.yaml` | ABCD reference baseline (identical to the frozen sweep's `baseline` cell) |
| `maze_baseline.yaml` | maze default: the configuration of the trained reference maze model (`.../N480_linout_cortical_mpfc_projected_mask_linear0p1_..._lfrac0.1666..._roglobal_anchorautoanchor/model0.p`) with seed 0 and 200000 updates, but on the shared 1/4 input footprint (120-unit band) rather than that model's 1/6 (80-unit seed band) |
| `two_port_symmetric.yaml` | two-port scaffold (goal input at the far band, readout at the Area-25 band) on a symmetric persistent kernel; for ABCD this reproduces the established control run identity `908c1701fa` |
| `two_port_conduction_delay.yaml` | the two-port scaffold plus geodesic conduction delays |
| `all_hypotheses_reference.yaml` | every registered hypothesis with its parameters, all switched off |
| `abcd_linear.yaml` | third task, `abcd_linear`: the ABCD instruction and navigation task with a single A→B→C→D pass, on the maze reference model's routing (current location to the 80-unit Area-25 band, instruction to all units, global readout) and training values (batch 200, learning rate 3e-4, seed 0, 200000 updates), with a permanent snapshot every 5000 updates. Not trained yet. Full description: `reports/LINEAR_ABCD_IMPLEMENTATION.md` |

## Linear ABCD and the decoder-gradient analysis

```bash
# inspect, then launch (models/experiments/abcd_linear/abcd_linear_baseline_s0_cb5607059f/)
python scripts/train_from_config.py configs/experiments/abcd_linear.yaml --describe
python scripts/train_from_config.py configs/experiments/abcd_linear.yaml
# task performance, future-location decodability and anatomical gradient for every snapshot,
# each compared with the untrained network (update 0) under matched sampling; re-runnable during training
python scripts/ABCD_task/abcd_decoder_gradient_trajectory.py models/experiments/abcd_linear/abcd_linear_baseline_s0_cb5607059f
# one checkpoint against the untrained control
python scripts/ABCD_task/abcd_decoder_gradient.py RUN/checkpoints/best.pt --control RUN/checkpoints/snapshots/update_0000000.pt
# the same analysis on the trained maze N480 model and untrained networks of that architecture
python scripts/ABCD_task/maze_decoder_gradient_reference.py --n-batches 20 --n-label-permutations 200 \
    --n-axis-permutations 5000 --max-rows-per-slot 8000 --control-seeds 0 1 2
```

The directory suffix `cb5607059f` holds when torch runs with four or more threads
(the default on the workstation). The identity contains the hash of the distance
matrix, whose float32 normalisation rounds differently with three or fewer threads
(for example `OMP_NUM_THREADS=2`), giving `91091dc517` for the same configuration.
Launch and resume a run with the same kind of thread setting; `--dry-run` prints
the thread count and the directory for the current one.

`run.checkpoint_every` (CLI `--checkpoint_every`, a multiple of `eval_freq`) keeps
`checkpoints/snapshots/update_<n>.pt` for update 0 and every n-th update. It is a
launch control and does not change the run identity. The task, routing, analysis
method, controls and validation are documented in `reports/LINEAR_ABCD_IMPLEMENTATION.md`.

## Reproducing stored models

"Reproduce" here means: the command resolves to exactly the arguments recorded
with the stored model (checked key by key against the model's saved `kwargs`
or `config.yaml`; every argument added to the code after a model was trained
resolves to its disabled value). Bit-identical weights additionally need the
same code version, torch build and hardware, which no configuration can
guarantee. Configuration-launched runs are written under
`models/experiments/<task>/`, never into the original folders, and `--run-name`
keeps the original run name.

### The reference maze model

`models/MazeEnv_L4_max6/landscape_changing-rew_dynamic-rew_constant-maze/allo_planrew_plan5-6-7/CorticallyEmbeddedRNN/iter10_tau5.0_opt/N480_linout_cortical_mpfc_projected_mask_linear0p1_eseed42_ld0.12_dr1e-07_lfrac0.16666666666666666_loc1_rew0_wall0_roglobal_anchorautoanchor/model0.p`

```bash
# configuration route: managed run under models/experiments/maze/maze_baseline_s0_<hash>/
python scripts/train_from_config.py configs/experiments/maze_baseline.yaml \
    --set hypotheses.local_input_footprint.fraction=0.16666666666666666

# the original legacy-layout command (maze CLI defaults supply everything else:
# model_type, learning rate 3e-4, batch 200, 200000 updates, tau 5, 10 microsteps,
# geodesic initialisation with decay 0.12, distance regularisation 1e-7, legacy mode,
# global readout, location input localized); it refuses to overwrite the stored
# model, so give it a prefix:
python -m pysta.train_rnn --task maze --Nrec 480 --embedding_name mpfc_projected_mask_linear0p1 \
    --local_fraction 0.16666666666666666 --seed 0 --prefix repro_
```

Both resolve to the stored `kwargs` with no difference on any shared key. The
only difference from `maze_baseline.yaml` itself is the footprint: the default
keeps the shared 1/4 (120-unit band); that model used 1/6 (the 80-unit Area-25
seed band).

### Stored ABCD runs

Every command below resolves to exactly the arguments recorded in the run's
`config.yaml` (verified for all eight). The last column says whether the new
managed folder gets the same identity hash suffix as the stored one. The three
oldest runs were recorded before `recurrent_mode`, `recurrent_kernel_floor`,
`recurrent_global_rank` and `recurrent_global_alpha` entered the identity (and
`abcd_persistent_geometry_ld012_s1` additionally stored a distance matrix that
differs from the current one by float rounding below 5e-7), so their rebuilt
hash differs although the configuration is identical; the later runs reproduce
their hash exactly.

| stored run | command | identity |
|---|---|---|
| `abcd_mech_baseline_s1_c9f1c0d6ee` (frozen-sweep baseline) | `python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml --run-name abcd_mech_baseline_s1` | configuration identical; hash differs (older identity schema) |
| `abcd_mech_input80_s1_54723007f4` (80-unit input band) | `python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml --set hypotheses.local_input_footprint.fraction=0.16666666666666666 --run-name abcd_mech_input80_s1` | configuration identical; hash differs (older identity schema) |
| `abcd_persistent_geometry_ld012_s1_9fe307df67` (persistent kernel) | `python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml --set hypotheses.persistent_geodesic_kernel.enabled=true --set hypotheses.persistent_geodesic_kernel.decay=0.12 --set hypotheses.distance_regularisation.enabled=false --run-name abcd_persistent_geometry_ld012_s1` | configuration identical; hash differs (older identity schema, rounding) |
| `abcd_persistent_twobranch_norm_tau_fwd_s1_343f6d1530` (normalized two-branch + tau gradient) | `python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml --set hypotheses.normalized_global_branch.enabled=true --set hypotheses.normalized_global_branch.decay=0.12 --set hypotheses.normalized_global_branch.rank=8 --set hypotheses.normalized_global_branch.alpha=0.05 --set hypotheses.normalized_global_branch.rms_ratio=0.49 --set hypotheses.spatial_tau_gradient.enabled=true --set hypotheses.spatial_tau_gradient.direction=forward --set hypotheses.distance_regularisation.enabled=false --run-name abcd_persistent_twobranch_norm_tau_fwd_s1` | exact (`343f6d1530`) |
| `abcd_twoport_dir_g05_ld05_s1_bb22c1337e` (two-port directional kernel) | `python scripts/train_from_config.py configs/experiments/two_port_symmetric.yaml --set hypotheses.persistent_geodesic_kernel.enabled=false --set hypotheses.directional_kernel.enabled=true --set hypotheses.directional_kernel.decay=0.5 --set hypotheses.directional_kernel.bias=0.5 --run-name abcd_twoport_dir_g05_ld05_s1` | exact (`bb22c1337e`) |
| `abcd_twoport_sym_sfa05_ta100_s1_c50b9bd9d5` (two-port + adaptation) | `python scripts/train_from_config.py configs/experiments/two_port_symmetric.yaml --set hypotheses.spike_frequency_adaptation.enabled=true --set hypotheses.spike_frequency_adaptation.strength=0.5 --set hypotheses.spike_frequency_adaptation.tau=100 --run-name abcd_twoport_sym_sfa05_ta100_s1` | exact (`c50b9bd9d5`) |
| `abcd_twoport_sym_pnzg300_s1_f397c56d2d` (two-port + graded port noise) | `python scripts/train_from_config.py configs/experiments/two_port_symmetric.yaml --set hypotheses.zone_noise.enabled=true --set hypotheses.zone_noise.multiplier=300 --set hypotheses.zone_noise.zone=gradient --run-name abcd_twoport_sym_pnzg300_s1` | exact (`f397c56d2d`) |
| `abcd_twoport_sym_rsr1_cv029_s1_39d1fa052a` (two-port + H1 reset + conduction delay) | `python scripts/train_from_config.py configs/experiments/two_port_symmetric.yaml --set hypotheses.reward_state_reset.enabled=true --set hypotheses.reward_state_reset.strength=1.0 --set hypotheses.conduction_delay.enabled=true --set hypotheses.conduction_delay.velocity=0.029 --set hypotheses.conduction_delay.bin_microsteps=4 --run-name abcd_twoport_sym_rsr1_cv029_s1` | exact (`39d1fa052a`) |

The untrained two-port control (`abcd_twoport_sym_ld05_s1`, identity
`908c1701fa`) is `two_port_symmetric.yaml` itself with
`--run-name abcd_twoport_sym_ld05_s1`. Add `--print-command` to any line to see
the equivalent `python -m pysta.train_rnn` command, or `--dry-run` to confirm
the identity hash without training.

## Hypothesis inventory

Generated from `pysta/hypotheses.py` (`python scripts/train_from_config.py --inventory`).
"CLI default state" says whether the bare command line already enables the
hypothesis; a configuration that does not mention a hypothesis keeps that
state, and `enabled: false` writes the values that remove its effect.

| # | hypothesis | category | parameters (defaults when enabled) | CLI keys | maze | ABCD | models | CLI default state |
|---|---|---|---|---|---|---|---|---|
| 1 | `local_input_footprint` | input_routing | fraction | local_fraction | yes | yes | lineembedded, corticallyembedded | on |
| 2 | `localized_location_input` | input_routing | - | localize_loc_input | yes | yes | lineembedded, corticallyembedded | on |
| 3 | `goal_input_routing` | input_routing | mode='local' | instruction_routing, localize_rew_input, goal_input_routing | yes | yes | lineembedded, corticallyembedded | on |
| 4 | `localized_wall_input` | input_routing | - | localize_wall_input | yes | no: the ABCD observation has no wall channels (open 3x3 grid) | lineembedded, corticallyembedded | off |
| 5 | `readout_locality` | readout | mode='same_end' | readout_mode | yes | yes | lineembedded, corticallyembedded | off |
| 6 | `geodesic_recurrent_initialisation` | connectivity_initialisation | decay, scale | use_local_init, line_decay, line_init_scale | yes | yes | lineembedded, corticallyembedded | on |
| 7 | `distance_regularisation` | regularisation | strength=1e-07 | dist_reg | yes | yes | lineembedded, corticallyembedded | on |
| 8 | `persistent_geodesic_kernel` | recurrent_parameterisation | decay | recurrent_mode, line_decay | yes | yes | lineembedded, corticallyembedded | off |
| 9 | `kernel_floor` | recurrent_parameterisation | decay, floor=0.05 | recurrent_mode, line_decay, recurrent_kernel_floor | yes | yes | lineembedded, corticallyembedded | off |
| 10 | `lowrank_global_branch` | recurrent_parameterisation | decay, rank=8, alpha=0.05 | recurrent_mode, line_decay, recurrent_global_rank, recurrent_global_alpha | yes | yes | lineembedded, corticallyembedded | off |
| 11 | `normalized_global_branch` | recurrent_parameterisation | decay, rank=8, alpha=0.05, rms_ratio=0.49 | recurrent_mode, line_decay, recurrent_global_rank, recurrent_global_alpha, recurrent_global_local_rms_ratio | yes | yes | lineembedded, corticallyembedded | off |
| 12 | `directional_kernel` | recurrent_parameterisation | decay, bias=0.5 | recurrent_mode, line_decay, recurrent_direction_bias | yes | yes | corticallyembedded | off |
| 13 | `spatial_tau_gradient` | dynamics | direction='forward' | spatial_tau_mode | yes | yes | corticallyembedded | off |
| 14 | `conduction_delay` | dynamics | velocity=0.029, bin_microsteps=4, mode='geodesic' | conduction_velocity, conduction_delay_bin_microsteps, conduction_delay_mode | yes | yes | lineembedded, corticallyembedded | off |
| 15 | `zone_noise` | dynamics | multiplier=300.0, zone='same_end' | input_zone_noise_multiplier, noise_multiplier_zone | yes | yes | lineembedded, corticallyembedded | off |
| 16 | `divisive_normalization` | dynamics | strength=3.0, radius=0.29 | divisive_normalization_strength, divisive_normalization_radius | yes | yes | lineembedded, corticallyembedded | off |
| 17 | `spike_frequency_adaptation` | dynamics | strength=0.5, tau=100.0 | adaptation_strength, adaptation_tau | yes | yes | lineembedded, corticallyembedded | off |
| 18 | `reward_gated_shift` | event_locked | bias=0.0, gate='reward' | reward_gated_shift, reward_gated_shift_bias, reward_gated_shift_gate | no: the maze observation has no reward_event or phase channel; reward is a continuous landscape read every step, so there is no discrete reward-dwell event to lock onto (a maze analogue would be a new hypothesis) | yes | lineembedded, corticallyembedded | off |
| 19 | `reward_state_reset` | event_locked | strength=1.0, profile='area25_linear' | reward_state_reset_strength, reward_state_reset_profile | no: the maze observation has no reward_event or phase channel; reward is a continuous landscape read every step, so there is no discrete reward-dwell event to lock onto (a maze analogue would be a new hypothesis) | yes | corticallyembedded | off |
| 20 | `reward_cyclic_transport` | event_locked | strength=1.0, displacement=0.5 | reward_cyclic_transport_strength, reward_cyclic_transport_displacement, reward_cyclic_transport_mode | no: the maze observation has no reward_event or phase channel; reward is a continuous landscape read every step, so there is no discrete reward-dwell event to lock onto (a maze analogue would be a new hypothesis) | yes | corticallyembedded | off |
| 21 | `protected_cycle` | event_locked | slots=4 | reward_cyclic_transport_strength, reward_cyclic_transport_mode, reward_cyclic_transport_slots | no: the maze observation has no reward_event or phase channel; reward is a continuous landscape read every step, so there is no discrete reward-dwell event to lock onto (a maze analogue would be a new hypothesis); protected_cycle hard-requires the ABCD instruction/current-location/phase channels and instruction_routing='opposite' | yes | corticallyembedded | off |

### How disabling removes an effect

* `local_input_footprint` off sets `local_fraction` 1.0: every unit receives the spatial inputs (the frozen sweep's `global_input` control).
* `localized_location_input`, `goal_input_routing`, `localized_wall_input` off route the group to every unit (`global`).
* `readout_locality` off reads out from every unit.
* `geodesic_recurrent_initialisation` off sets `use_local_init` 0; the initial scale stays as configured, so RMS-matched scales (as in the frozen sweep's `*_rmsmatched` cells) must be given explicitly.
* `distance_regularisation` off sets `dist_reg` 0.
* the five recurrent parameterisations off set `recurrent_mode` legacy and zero their companions; at most one may be enabled.
* `spatial_tau_gradient` off restores the scalar `tau`.
* `conduction_delay`, `zone_noise`, `divisive_normalization`, `spike_frequency_adaptation`, `reward_gated_shift`, `reward_state_reset`, `reward_cyclic_transport`, `protected_cycle` off restore their disabling CLI defaults, which the run identity omits (`run_manager.OPTIONAL_MECHANISM_ARGUMENTS`), so a run with every mechanism off has the same hash as one that never mentioned them.

## Task-specific differences and limitations

* **Inputs.** Maze observations are `loc` (16), `goal` (reward landscape, 7 x 16 under `max_steps` 6) and `walls` (32); ABCD observations are `current_location` (9), `instruction_location` (9), `execution_rule` (2), `phase` (3) and `reward_event` (1). No artificial wall channels are added to ABCD and no phase/reward channels to the maze. Each environment declares its groups through `obs_inds()`; the model builds routing masks from those groups, so the input dimension is task-defined.
* **Routing.** The same principle maps to different switches: location input is `localize_loc_input` for the maze and fixed-on by `ABCDFMRIEnv.input_routing` for ABCD; goal information is `instruction_routing` for ABCD and `localize_rew_input`/`goal_input_routing` for the maze (the new `opposite` option gives the maze the two-port scaffold). Wall routing exists only for the maze. Context channels (rule, phase, reward event) are always global in ABCD.
* **Outputs and loss.** Maze: 16 allocentric location logits (or 5 egocentric actions), loss over the execution steps after a planning period of `planning_steps`. ABCD: 4 action logits, loss over navigation steps only, with an explicit reward-dwell timestep after every goal. Both use the shared `BaseAgent.forward` loss (cross-entropy on optimal actions plus rate, weight and entropy regularisers); the environments supply the loss masks.
* **Trial structure.** Maze trials last `max_steps` actions after a variable planning period; ABCD blocks last 8 instruction steps plus up to 200 navigation steps and 20 reward dwells. Validation differs accordingly: ABCD runs an autonomous evaluation on the familiar bank with accuracy-first checkpoint selection; the maze keeps its original same-environment evaluation with loss-first selection.
* **Event-locked hypotheses** (`reward_gated_shift`, `reward_state_reset`, `reward_cyclic_transport`, `protected_cycle`) need the ABCD `reward_event` (and `phase`) channel. The maze reward is a continuous landscape read on every step, so there is no discrete reward-dwell event; the resolver refuses to enable them for the maze and the model refuses the observation. A maze analogue would be a new hypothesis and is out of scope for this stage.
* **Task-forced training values.** The reference ABCD set-up trains with batch 8 and learning rate 1e-4 (and runs the final factorial evaluation); the maze trains with batch 200 and learning rate 3e-4, as all existing maze models did. These live in `training.task_overrides`. The maze default additionally keeps the trained reference model's seed 0 and 200000 updates (its 1/6 footprint is not kept: both defaults use the shared 1/4 footprint); the ABCD baseline keeps the frozen sweep's seed 1 and 50000 updates. Running `maze_baseline.yaml` with `--task abcd_fmri` therefore gives the frozen baseline cell's model at seed 0 for 200000 updates.
* **Embedding.** The bare maze CLI defaults still point at the older N347 `mpfc_union_gradient_nearest_a24_25_anchor25` embedding with `local_fraction` 1/6 (how the existing maze models were trained); the shared configuration puts both tasks on the ABCD N480 embedding with `local_fraction` 1/4. A maze model trained on N480 (`local_fraction` 1/6, global readout, legacy mode) already exists under `models/MazeEnv_L4_max6/.../CorticallyEmbeddedRNN/`.
* **Managed runs.** `--run_name` now works for both tasks. Runs launched from these configurations are written under `models/experiments/<task>/<run.name>_<hash>/` (`run.root` in the file, default `experiments/{task}`), a systematic location kept apart from the hand-launched `models/abcd_fmri/` and legacy `models/MazeEnv_*/` folders; the location is a launch control and never enters the run identity. The frozen ABCD reference analysis wrapper resolves a run basename from either `models/abcd_fmri/` or `models/experiments/abcd_fmri/`.
