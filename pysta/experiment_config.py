"""Task-independent experiment configurations for the shared cortical RNN.

One YAML (or JSON) file describes an experiment in four sections::

    task: maze            # or abcd_fmri
    model: {...}          # shared RNN / embedding settings (CLI model keys)
    hypotheses: {...}     # switchable biological hypotheses, by registry name
    training: {...}       # shared training settings, with task_overrides
    task_options: {...}   # per-task environment options (maze: ..., abcd_fmri: ...)
    run: {...}            # optional managed-run name template and launch flags

The resolver turns the file into exactly the keyword arguments that
``pysta.argparser.parse_args`` would produce for an equivalent command line,
so run identities, task-conditioned defaults and every validation stay the
property of the existing CLI.  Hypotheses are resolved through
``pysta.hypotheses``; a configuration that does not mention a hypothesis
leaves its CLI defaults untouched, and one that disables it writes the values
that genuinely remove its effect.  Two sources that assign different values to
the same CLI key are an error rather than a silent override, except that
``training.task_overrides.<task>`` deliberately overrides ``training``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import pysta.argparser
from pysta.hypotheses import (
    HYPOTHESES,
    HypothesisError,
    TASKS,
    TASK_FAMILY,
    get_hypothesis,
    hypothesis_cli_keys,
)

SECTIONS = ("extends", "description", "tag", "task", "model", "hypotheses", "training", "task_options", "run")
RUN_KEYS = ("name", "root", "checkpoint_every", "resume", "resume_accept_platform_change", "overwrite", "save_results", "prefix")
# Managed runs launched from configurations are written under
# models/<DEFAULT_RUN_ROOT>/<task>/<run_name>_<hash>/, apart from the
# established hand-launched folders (models/abcd_fmri, models/MazeEnv_*).
DEFAULT_RUN_ROOT = "experiments/{task}"
# CLI keys that may appear directly under ``model``.  Everything else that is
# shared between tasks belongs under ``training``; task-specific keys belong
# under ``task_options.<task>``; hypothesis-controlled keys are rejected
# outside ``hypotheses``.
MODEL_KEYS = frozenset(
    {
        "model_type",
        "Nrec",
        "embedding_name",
        "embedding_species",
        "embedding_seed",
        "anchor_area_names",
        "anchor_vertex_file",
        "tau",
        "iters_per_action",
        "rec_noise",
        "nonlin_output",
        "W_reg",
        "r_reg",
        "ent_reg",
    }
)
TRAINING_KEYS = frozenset(
    {
        "num_epochs",
        "lrate",
        "batch_size",
        "eval_freq",
        "num_eval",
        "seed",
        "force_optimal",
        "evaluation_mode",
        "run_final_fmri_evaluation",
        "warm_start_checkpoint",
    }
)


class ConfigError(ValueError):
    """The configuration file is malformed or internally inconsistent."""


@dataclass
class Assignment:
    value: Any
    source: str


@dataclass
class ResolvedExperiment:
    """Outcome of resolving one configuration for one task."""

    task: str
    kwargs: dict[str, Any]
    assignments: dict[str, Assignment]
    enabled_hypotheses: list[str]
    disabled_hypotheses: list[str]
    config: dict[str, Any]
    path: Path | None = None

    @property
    def explicit(self) -> dict[str, Any]:
        """CLI assignments made by the configuration (in assignment order)."""

        return {key: item.value for key, item in self.assignments.items()}


# ---------------------------------------------------------------------------
# CLI introspection
# ---------------------------------------------------------------------------


class _ParserCaptured(Exception):
    pass


def cli_actions() -> dict[str, argparse.Action]:
    """Return every CLI argument by destination, with its argparse action."""

    original = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):  # noqa: ANN001 - argparse signature
        raise _ParserCaptured(self)

    argv = sys.argv
    argparse.ArgumentParser.parse_args = capture
    try:
        sys.argv = ["pysta.train_rnn"]
        try:
            pysta.argparser.parse_args()
        except _ParserCaptured as captured:
            parser = captured.args[0]
        else:  # pragma: no cover - parse_args always reaches the parser
            raise RuntimeError("could not capture the argument parser")
    finally:
        argparse.ArgumentParser.parse_args = original
        sys.argv = argv
    return {
        action.dest: action
        for action in parser._actions
        if action.option_strings and action.dest != "help"
    }


def _argument_tag(action: argparse.Action) -> str:
    text = action.help or ""
    return text.split("]")[0] + "]" if text.startswith("[") else ""


def cli_task_restrictions() -> dict[str, str]:
    """Map CLI keys that belong to exactly one task to that task."""

    restrictions: dict[str, str] = {}
    for name, action in cli_actions().items():
        tag = _argument_tag(action)
        if tag == pysta.argparser.MAZE_ONLY:
            restrictions[name] = "maze"
        elif tag == pysta.argparser.ABCD_TASK:
            restrictions[name] = "abcd_fmri"
    return restrictions


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _read_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf8")
    try:
        import yaml  # type: ignore
    except ImportError:  # pragma: no cover - exercised only without PyYAML
        yaml = None
    if yaml is not None:
        loaded = yaml.safe_load(text)
    else:
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as error:
            raise ConfigError(
                f"{path}: PyYAML is not installed and the file is not JSON-formatted YAML"
            ) from error
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, Mapping):
        raise ConfigError(f"{path}: the configuration must be a mapping at top level")
    return dict(loaded)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a configuration, resolving ``extends`` relative to the file."""

    path = Path(path).resolve()
    if path in _seen:
        raise ConfigError(f"circular extends chain: {[str(p) for p in _seen + (path,)]}")
    config = _read_mapping(path)
    unknown = sorted(set(config) - set(SECTIONS))
    if unknown:
        raise ConfigError(f"{path}: unknown top-level section(s) {unknown}; expected {list(SECTIONS)}")
    parent = config.pop("extends", None)
    if parent is None:
        return config
    if not isinstance(parent, str):
        raise ConfigError(f"{path}: extends must be a path string")
    base = load_config((path.parent / parent).resolve(), _seen + (path,))
    return _deep_merge(base, config)


def apply_overrides(config: Mapping[str, Any], overrides: Sequence[str] | Mapping[str, Any] | None) -> dict[str, Any]:
    """Apply ``section.key[.subkey]=value`` overrides (values parsed as YAML/JSON scalars)."""

    result = copy.deepcopy(dict(config))
    if not overrides:
        return result
    items = overrides.items() if isinstance(overrides, Mapping) else []
    if not isinstance(overrides, Mapping):
        parsed = []
        for text in overrides:
            if "=" not in text:
                raise ConfigError(f"override {text!r} must have the form section.key=value")
            key, raw = text.split("=", 1)
            parsed.append((key.strip(), _parse_scalar(raw.strip())))
        items = parsed
    for dotted, value in items:
        parts = dotted.split(".")
        target: MutableMapping[str, Any] = result
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], MutableMapping):
                target[part] = {}
            target = target[part]
        target[parts[-1]] = value
    return result


def _parse_scalar(text: str) -> Any:
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:  # pragma: no cover
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------


def _as_mapping(config: Mapping[str, Any], section: str) -> dict[str, Any]:
    value = config.get(section)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"section {section!r} must be a mapping")
    return dict(value)


def resolve_experiment(
    config: Mapping[str, Any] | str | Path,
    *,
    task: str | None = None,
    overrides: Sequence[str] | Mapping[str, Any] | None = None,
    run_name: str | None = None,
) -> ResolvedExperiment:
    """Resolve a configuration into CLI keyword arguments for one task."""

    path = None
    if isinstance(config, (str, Path)):
        path = Path(config)
        config = load_config(path)
    config = apply_overrides(config, overrides)

    task = task or config.get("task")
    if task not in TASKS:
        raise ConfigError(f"task must be one of {list(TASKS)}, got {task!r}")

    actions = cli_actions()
    restrictions = cli_task_restrictions()
    controlled = hypothesis_cli_keys()
    assignments: dict[str, Assignment] = {}

    def assign(key: str, value: Any, source: str, *, override: bool = False) -> None:
        if key not in actions:
            raise ConfigError(f"{source}: {key!r} is not a training CLI argument")
        restricted_to = restrictions.get(key)
        if restricted_to is not None and restricted_to != TASK_FAMILY[task]:
            raise ConfigError(
                f"{source}: {key!r} belongs to the {restricted_to} task and cannot be set for {task}"
            )
        value = _coerce_like_cli(actions[key], value, source)
        previous = assignments.get(key)
        if previous is not None and not override and previous.value != value:
            raise ConfigError(
                f"{source} sets {key}={value!r} but {previous.source} already set "
                f"{key}={previous.value!r}; state the hypothesis parameters consistently"
            )
        assignments[key] = Assignment(value, source)

    assign("task", task, "task")

    model = _as_mapping(config, "model")
    for key, value in model.items():
        if key in controlled:
            raise ConfigError(
                f"model.{key} is controlled by a hypothesis; set it under hypotheses"
            )
        if key not in MODEL_KEYS:
            raise ConfigError(
                f"model.{key} is not a shared model key; allowed: {sorted(MODEL_KEYS)}"
            )
        assign(key, value, f"model.{key}")

    training = _as_mapping(config, "training")
    task_overrides = training.pop("task_overrides", None) or {}
    if not isinstance(task_overrides, Mapping):
        raise ConfigError("training.task_overrides must be a mapping of task -> settings")
    unknown_tasks = sorted(set(task_overrides) - set(TASKS))
    if unknown_tasks:
        raise ConfigError(f"training.task_overrides has unknown task(s) {unknown_tasks}")
    for key, value in training.items():
        if key in controlled:
            raise ConfigError(f"training.{key} is controlled by a hypothesis; set it under hypotheses")
        if key not in TRAINING_KEYS:
            raise ConfigError(
                f"training.{key} is not a shared training key; allowed: {sorted(TRAINING_KEYS)}"
            )
        assign(key, value, f"training.{key}")
    for key, value in dict(task_overrides.get(task) or {}).items():
        if key in controlled:
            raise ConfigError(
                f"training.task_overrides.{task}.{key} is controlled by a hypothesis"
            )
        if key not in TRAINING_KEYS:
            raise ConfigError(
                f"training.task_overrides.{task}.{key} is not a shared training key"
            )
        assign(key, value, f"training.task_overrides.{task}.{key}", override=True)

    task_options = _as_mapping(config, "task_options")
    unknown_tasks = sorted(set(task_options) - set(TASKS))
    if unknown_tasks:
        raise ConfigError(f"task_options has unknown task(s) {unknown_tasks}")
    for key, value in dict(task_options.get(task) or {}).items():
        if key in controlled:
            raise ConfigError(
                f"task_options.{task}.{key} is controlled by a hypothesis; set it under hypotheses"
            )
        if key in MODEL_KEYS or key in TRAINING_KEYS:
            raise ConfigError(
                f"task_options.{task}.{key} is a shared key; set it under model/training"
            )
        assign(key, value, f"task_options.{task}.{key}")

    hypotheses = _as_mapping(config, "hypotheses")
    enabled_names: list[str] = []
    disabled_names: list[str] = []
    groups: dict[str, str] = {}
    model_type = assignments.get("model_type")
    effective_model_type = (
        model_type.value
        if model_type is not None
        else pysta.argparser.TASK_DEFAULTS[task]["model_type"]
    )
    parsed_hypotheses: list[tuple[str, Any, bool, dict[str, Any]]] = []
    for name, spec in hypotheses.items():
        try:
            hypothesis = get_hypothesis(name)
        except HypothesisError as error:
            raise ConfigError(str(error)) from error
        if isinstance(spec, bool):
            enabled, params = spec, {}
        elif spec is None:
            enabled, params = True, {}
        elif isinstance(spec, Mapping):
            params = dict(spec)
            enabled = params.pop("enabled", True)
            if not isinstance(enabled, bool):
                raise ConfigError(f"hypotheses.{name}.enabled must be true or false")
        else:
            raise ConfigError(
                f"hypotheses.{name} must be true/false or a mapping with 'enabled' and parameters"
            )
        parsed_hypotheses.append((name, hypothesis, enabled, params))
    # Enabled hypotheses are applied first so that a disabled member of an
    # exclusive group (e.g. the kernel switched off while the directional
    # kernel is on) never overwrites the switch its enabled sibling set.
    parsed_hypotheses.sort(key=lambda item: not item[2])
    for name, hypothesis, enabled, params in parsed_hypotheses:
        if enabled:
            if effective_model_type not in hypothesis.model_types:
                raise ConfigError(
                    f"hypothesis {name!r} requires model_type in {list(hypothesis.model_types)}, "
                    f"but this experiment uses {effective_model_type!r}"
                )
            if hypothesis.exclusive_group is not None:
                other = groups.get(hypothesis.exclusive_group)
                if other is not None:
                    raise ConfigError(
                        f"hypotheses {other!r} and {name!r} both set the "
                        f"{hypothesis.exclusive_group} switch; enable at most one"
                    )
                groups[hypothesis.exclusive_group] = name
        try:
            values = hypothesis.resolve(task, enabled, params)
        except HypothesisError as error:
            raise ConfigError(str(error)) from error
        if not enabled and hypothesis.exclusive_group in groups:
            sibling = f"hypotheses.{groups[hypothesis.exclusive_group]}"
            values = {
                key: value
                for key, value in values.items()
                if key not in assignments or assignments[key].source != sibling
            }
        for key, value in values.items():
            assign(key, value, f"hypotheses.{name}")
        (enabled_names if enabled else disabled_names).append(name)

    run = _as_mapping(config, "run")
    unknown_run = sorted(set(run) - set(RUN_KEYS))
    if unknown_run:
        raise ConfigError(f"run has unknown key(s) {unknown_run}; allowed {list(RUN_KEYS)}")
    if run_name is None and run.get("name"):
        run_name = str(run["name"])
    if run_name is not None:
        seed = assignments["seed"].value if "seed" in assignments else actions["seed"].default
        run_name = run_name.format(task=task, seed=seed, tag=config.get("tag", ""))
        assign("run_name", run_name, "run.name")
        root = str(run.get("root") or DEFAULT_RUN_ROOT).format(task=task)
        assign("run_root", root, "run.root")
    for key in ("checkpoint_every", "resume", "resume_accept_platform_change", "overwrite", "save_results", "prefix"):
        if key in run:
            assign(key, run[key], f"run.{key}")

    explicit = {key: item.value for key, item in assignments.items()}
    kwargs = _parse_cli(explicit)
    return ResolvedExperiment(
        task=task,
        kwargs=kwargs,
        assignments=assignments,
        enabled_hypotheses=enabled_names,
        disabled_hypotheses=disabled_names,
        config=dict(config),
        path=path,
    )


def _coerce_like_cli(action: argparse.Action, value: Any, source: str) -> Any:
    """Apply the argument's declared CLI type, as argparse would to a token.

    A YAML ``100`` for a float argument must become ``100.0``: the run identity
    is a canonical JSON hash, in which ``100`` and ``100.0`` differ, so values
    that bypass argparse must be converted exactly as command-line tokens are.
    """

    converter = action.type
    if converter is None or value is None or isinstance(value, bool):
        return value
    try:
        if isinstance(value, (list, tuple)):
            return [converter(item) for item in value]
        return converter(value)
    except (TypeError, ValueError) as error:
        raise ConfigError(
            f"{source}: value {value!r} is not valid for --{action.dest} "
            f"({getattr(converter, '__name__', converter)})"
        ) from error


def _parse_cli(explicit: Mapping[str, Any]) -> dict[str, Any]:
    """Run the real CLI parser on the explicit assignments (argv neutralised)."""

    argv = sys.argv
    sys.argv = ["pysta.train_rnn"]
    try:
        return pysta.argparser.parse_args(**dict(explicit))
    finally:
        sys.argv = argv


# ---------------------------------------------------------------------------
# command rendering
# ---------------------------------------------------------------------------


def _cli_tokens(key: str, value: Any) -> list[str]:
    tokens = [f"--{key}"]
    if isinstance(value, bool):
        tokens.append("1" if value else "0")
    elif isinstance(value, (list, tuple)):
        tokens.extend(str(item) for item in value)
    else:
        tokens.append(str(value))
    return tokens


def experiment_argv(resolved: ResolvedExperiment) -> list[str]:
    """Command-line arguments equivalent to the resolved configuration."""

    argv: list[str] = []
    for key, value in resolved.explicit.items():
        argv.extend(_cli_tokens(key, value))
    return argv


def experiment_command(resolved: ResolvedExperiment, python_executable: str = sys.executable) -> list[str]:
    return [python_executable, "-m", "pysta.train_rnn", *experiment_argv(resolved)]


def describe(resolved: ResolvedExperiment) -> str:
    """Human-readable summary of what the configuration resolved to."""

    lines = [f"task: {resolved.task}"]
    if resolved.enabled_hypotheses:
        lines.append("enabled hypotheses: " + ", ".join(resolved.enabled_hypotheses))
    if resolved.disabled_hypotheses:
        lines.append("explicitly disabled: " + ", ".join(resolved.disabled_hypotheses))
    mentioned = set(resolved.enabled_hypotheses) | set(resolved.disabled_hypotheses)
    silent_on = [
        h.name for h in HYPOTHESES
        if h.name not in mentioned and h.default_state == "on" and h.applicable(resolved.task)
    ]
    if silent_on:
        lines.append(
            "on by CLI default (not mentioned): " + ", ".join(silent_on)
        )
    lines.append("CLI assignments:")
    for key, item in resolved.assignments.items():
        lines.append(f"  --{key} {item.value!r}    [{item.source}]")
    return "\n".join(lines)
