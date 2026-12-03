# pysta-cernn

(Ongoing research) code for training and analysing cortically embedded recurrent neural networks for planning representations.

This repository is adapted from an earlier spacetime-attractor/RNN codebase and is currently being extended to test whether planning representations in RNNs can develop spatial gradients when recurrent units are embedded on an mPFC cortical surface.

The project is under active development

## Human 7T-fMRI ABCD task

The human ABCD instruction/navigation task is available alongside the original
maze task; select ABCD with `--task abcd_fmri`. One episode is one complete
recurrent block:
four locations are shown sequentially (twice by default), then the agent
navigates continuously through five circular four-goal loops with one explicit
reward-dwell timestep after every correct goal. The environment is implemented
in `pysta/abcd_env.py`; the original `MazeEnv` remains the default task.

The ABCD observation is exactly 24 channels:

| Group | Slice | Routing |
|---|---:|---|
| `current_location` | `0:9` | local cortical anchor zone |
| `instruction_location` | `9:18` | local cortical anchor zone |
| `execution_rule` (`SAME`, `REVERSE`) | `18:20` | global |
| `phase` (`INSTRUCTION`, `NAVIGATION`, `REWARD`) | `20:23` | global |
| `reward_event` | `23:24` | global |

Only the phase-appropriate groups are active. In particular, configuration,
rule, target identity/location, distance, and future path are absent during
navigation. The ABCD readout is four logits ordered `up, down, left, right`;
boundary attempts remain possible model errors.

Task-conditioned defaults use the preserved human N480
`mpfc_projected_mask_linear0p1` cortical embedding and a global readout. For
full-block BPTT the ABCD batch default is 8 (the Maze default remains 200).
The ABCD local-input fraction is `1/4`: both spatial observation groups route
to the same 120 of 480 units proximal to the fixed Area-25-facing anatomical
seed. Context groups remain global. The corresponding maze default remains
`1/6`.

The direct mechanism controls are deliberately separate: `local_fraction`
sets the spatial-input footprint, `use_local_init` switches the geodesic
recurrent initialization on/off, `line_decay` affects that initialization only,
and `dist_reg` weights the geodesic recurrent penalty during optimization. The
legacy `localize_*` flags do not alter ABCD semantic routing. `--help` tags every
argument by ABCD applicability and marks ignored training/routing options.
The ordinary `familiar` evaluation mode is a training-time performance monitor;
`heldout` is the separate strict schema-generalisation monitor. For example
(this starts real N480 training, so choose resources deliberately):

```bash
python -m pysta.train_rnn --task abcd_fmri \
  --n_loops 5 --instruction_repeats 2 \
  --num_train_configurations 12 --evaluation_mode familiar
```

Explicit ordered `A,B,C,D` banks can be supplied as semicolon-separated rows,
for example `--train_configurations '0,2,8,6;8,6,0,2'`. Generated banks are
seeded, enforce the goal-distance constraint, and held-out banks exclude both
directions and every cyclic rotation of each training route.

The final scanner-style evaluation is a distinct deterministic factorial
schedule: exactly five base spatial configurations are each
crossed with both instruction directions and both execution relations, yielding
20 independent blocks in base-major, `FORWARD`/`BACKWARD`, then
`SAME`/`REVERSE` order. Opt in with `--run_final_fmri_evaluation 1`. Because the
PDFs do not publish Svenja's five coordinate tuples, an explicitly labelled
synthetic fallback is built in:

```text
0,2,4,8;2,6,8,0;5,1,3,7;6,8,0,4;7,3,5,1
```

The fallback is defined as `DEFAULT_FMRI_BASE_CONFIGURATIONS` near the top of
`pysta/abcd_env.py`. It satisfies the reported all-pairs distance constraint
and achieves the best possible location-frequency balance (cell counts
`3,2,2,2,2,2,2,2,3`). Each abstract label occupies five distinct cells with a
grid-centre centroid, and each circular transition position has equal aggregate
distance.
Its circular mean subpath length is 2.4 rather than the paper's approximately
2.6: exhaustive search over valid five-cycle-class banks shows that exact 2.6
and optimal location balance cannot both be obtained under the
open-grid/all-pairs constraints. Exact coordinates can replace the fallback
without a code edit via `--fmri_base_configurations`, using exactly five
semicolon-separated rows of four integer location IDs (the fallback itself
would be written as
`'0,2,4,8;2,6,8,0;5,1,3,7;6,8,0,4;7,3,5,1'`). An explicit value always takes
precedence. During a final-factorial run, the five resolved bases are prepended
to seven deterministic fillers in the default 12-configuration training bank;
reversed copies are represented by the factorial conditions, not duplicated in
the bank. Ordinary ABCD runs that do not request the final factorial retain the
previous seeded generated-bank behaviour.

Two lightweight verification commands do not train N480:

```bash
python scripts/trace_abcd_block.py
python scripts/smoke_abcd_overfit.py
```

Before a long run, one complete N480 forward/backward/Adam step can be checked
without saving a model:

```bash
python scripts/check_abcd_n480_backward.py --batch-size 1 --json
python scripts/check_abcd_n480_backward.py --batch-size 8 --json
```

Calling `agent.forward(store=True)` records exact inputs, activity/potentials,
policies/actions, phase and task state, transition endpoints, reward/correctness,
and padding masks. `pysta.abcd_analysis_utils.save_agent_store` exports these
records, while `extract_navigation_trajectories` constructs arbitrary future
physical-location lags using navigation actions only (instruction and reward
dwell timesteps are ignored). It intentionally does not compute or reinterpret
the existing planning/Csubs analyses.

The current proof-of-concept analysis pipeline is documented in
`scripts/ABCD_task/README.md`. It collects two autonomous frozen-model repeats
and produces three deliberately distinct summaries: nuisance-controlled raw
activity, cross-fitted Csubs decoder allocation, and local reference-matched
RSA. All outputs for one checkpoint live under a single
`abcd_reference_analysis/` directory. Saved ABCD runs also write portable
resolved kwargs and an exact CPU best-checkpoint state dict so the collector
can reconstruct future mechanism-sweep models without loading a pickled
training object.

## Unified task framework (maze and ABCD on one architecture)

Both behavioural tasks train the same `CorticallyEmbeddedRNN` on the same
N480 human mPFC embedding, and every biological hypothesis is a named switch
that applies to either task. Experiments are described by YAML files under
`configs/experiments/` with four sections (`task`, `model`, `hypotheses`,
`training` with `task_overrides`, plus `task_options` for environment settings
that only one task has). `pysta/experiment_config.py` resolves a file into
exactly the keyword arguments the command line would produce, so defaults,
validations and the managed-run identity hash stay with `pysta.argparser`;
`pysta/hypotheses.py` is the registry of the 21 switchable hypotheses with
their CLI mappings, parameters and task applicability
(`python scripts/train_from_config.py --inventory`). Managed runs
(`--run_name`) now work for both tasks; runs launched from configurations are
written under `models/experiments/<task>/<run_name>_<hash>/` (`--run_root` is
the launch control; hand-launched CLI runs keep `models/<task>/`).

```bash
python scripts/train_from_config.py configs/experiments/abcd_baseline.yaml --print-command
python scripts/train_from_config.py configs/experiments/two_port_symmetric.yaml --task maze --dry-run
python scripts/train_from_config.py configs/experiments/two_port_conduction_delay.yaml --task maze
```

Task differences are confined to each environment's observation groups and
routing hook (`obs_inds()` / `input_routing()`), the loss masks the
environment supplies, and the `task_overrides`/`task_options` blocks. The maze
gains `--goal_input_routing {flag,local,global,opposite}` so the two-port
scaffold (goal information at the far band) can be stated for it exactly as
`--instruction_routing opposite` states it for ABCD; `flag` (the default)
keeps the legacy `--localize_rew_input` behaviour and every established maze
model name. The reward-locked mechanisms (reward-gated shift, H1 reset, H2
transport) need the ABCD reward-dwell channel and are refused for the maze
with that reason; see `configs/experiments/README.md` for the full inventory
and the documented limitations.

## Installation

Create and activate a conda environment:

```bash
conda create -n pysta python=3.12 pip
conda activate pysta
```

Install the package requirements:

```bash
pip install -r requirements.txt
pip install -e .
```

Current `requirements.txt`:

```text
numpy<2
scikit-learn
scipy

matplotlib
svgpathtools
svgpath2mpl

torch==2.2.2

gdist
nibabel
nilearn
```
