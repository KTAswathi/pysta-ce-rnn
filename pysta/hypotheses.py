"""Registry of the biological hypotheses that the shared RNN can express.

Every hypothesis is already implemented somewhere in ``pysta.agents`` (or in
the environments' input-routing hooks); this module only *describes* them in
one place so that experiment configurations can switch them on and off by
name, for either task, without touching model code.  Each entry records:

* the CLI arguments it controls and the values that enable or disable it
  (per task where the mapping differs),
* which task and model types it applies to, with the reason when it does not,
* the parameters a configuration may set, with the defaults used when a
  hypothesis is enabled without explicit parameters,
* an ``exclusive_group`` for hypotheses that share one CLI switch
  (for example the recurrent parameterisations all set ``recurrent_mode``).

The registry never changes CLI defaults: resolving a configuration that does
not mention a hypothesis leaves the command line exactly as it would be
without the configuration layer.  ``default_state`` documents which
hypotheses the bare CLI defaults already enable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

TASKS = ("maze", "abcd_fmri", "abcd_linear")
# abcd_linear is ABCDFMRIEnv with a single pass: identical channels, so every
# hypothesis applies to it exactly as it does to abcd_fmri.
TASK_FAMILY = {"maze": "maze", "abcd_fmri": "abcd_fmri", "abcd_linear": "abcd_fmri"}
EMBEDDED_MODELS = ("lineembedded", "corticallyembedded")
CORTICAL_MODELS = ("corticallyembedded",)

CATEGORIES = (
    "input_routing",
    "readout",
    "connectivity_initialisation",
    "regularisation",
    "recurrent_parameterisation",
    "dynamics",
    "event_locked",
)


class HypothesisError(ValueError):
    """A configuration asked for a hypothesis the task or model cannot express."""


@dataclass(frozen=True)
class Parameter:
    """One configurable parameter of a hypothesis."""

    name: str
    description: str
    default: Any = None
    choices: tuple[Any, ...] | None = None


@dataclass(frozen=True)
class Hypothesis:
    """Declarative description of one switchable biological hypothesis."""

    name: str
    category: str
    summary: str
    implementation: str
    parameters: tuple[Parameter, ...]
    # task -> None when applicable, otherwise the reason it is not
    task_support: Mapping[str, str | None]
    model_types: tuple[str, ...]
    # (task, enabled, params) -> CLI assignments
    resolver: Callable[[str, bool, Mapping[str, Any]], Mapping[str, Any]]
    # CLI keys this hypothesis may assign (documentation and conflict checks)
    cli_keys: tuple[str, ...]
    default_state: str  # "on" or "off": state implied by the bare CLI defaults
    exclusive_group: str | None = None
    notes: str = ""

    def applicable(self, task: str) -> bool:
        return self.task_support.get(TASK_FAMILY.get(task, task), "unknown task") is None

    def reason(self, task: str) -> str | None:
        return self.task_support.get(TASK_FAMILY.get(task, task), f"unknown task {task!r}")

    def parameter(self, name: str) -> Parameter:
        for parameter in self.parameters:
            if parameter.name == name:
                return parameter
        raise HypothesisError(
            f"hypothesis {self.name!r} has no parameter {name!r}; "
            f"known: {[p.name for p in self.parameters]}"
        )

    def resolve(
        self, task: str, enabled: bool, params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return the CLI assignments for this hypothesis in the given state."""

        if task not in TASKS:
            raise HypothesisError(f"unknown task {task!r}")
        params = dict(params or {})
        if enabled and not self.applicable(task):
            raise HypothesisError(
                f"hypothesis {self.name!r} cannot be enabled for task {task!r}: "
                f"{self.reason(task)}"
            )
        for key in params:
            self.parameter(key)  # unknown parameter names are errors
        for parameter in self.parameters:
            value = params.get(parameter.name, parameter.default)
            if (
                parameter.choices is not None
                and value is not None
                and value not in parameter.choices
            ):
                raise HypothesisError(
                    f"hypothesis {self.name!r}: parameter {parameter.name!r} must be "
                    f"one of {list(parameter.choices)}, got {value!r}"
                )
            params[parameter.name] = value
        return dict(self.resolver(TASK_FAMILY[task], enabled, params))


def _both_tasks() -> dict[str, str | None]:
    return {"maze": None, "abcd_fmri": None}


def _abcd_only(reason_for_maze: str) -> dict[str, str | None]:
    return {"maze": reason_for_maze, "abcd_fmri": None}


def _maze_only(reason_for_abcd: str) -> dict[str, str | None]:
    return {"maze": None, "abcd_fmri": reason_for_abcd}


def _simple(
    *,
    enabled: Mapping[str, Any],
    disabled: Mapping[str, Any],
    param_keys: Mapping[str, str] = (),
) -> Callable[[str, bool, Mapping[str, Any]], Mapping[str, Any]]:
    """Resolver for hypotheses whose CLI mapping is task independent.

    ``param_keys`` maps parameter names to CLI keys; those are only written
    when the hypothesis is enabled.
    """

    def resolve(task: str, on: bool, params: Mapping[str, Any]) -> Mapping[str, Any]:
        if not on:
            return dict(disabled)
        values = dict(enabled)
        for parameter, cli_key in dict(param_keys).items():
            if params.get(parameter) is not None:
                values[cli_key] = params[parameter]
        return values

    return resolve


# ---------------------------------------------------------------------------
# routing hypotheses (task-specific CLI mappings)
# ---------------------------------------------------------------------------


def _resolve_local_input_footprint(task, on, params):
    if not on:
        return {"local_fraction": 1.0}
    fraction = params.get("fraction")
    return {} if fraction is None else {"local_fraction": float(fraction)}


def _resolve_localized_location_input(task, on, params):
    if task == "maze":
        return {"localize_loc_input": bool(on)}
    if not on:
        raise HypothesisError(
            "localized_location_input cannot be switched off for abcd_fmri: the "
            "ABCD environment always routes current_location to the "
            "Area-25-proximal band; use local_input_footprint with fraction 1.0 "
            "(the frozen sweep's global_input control) to remove the localisation"
        )
    return {}


def _resolve_goal_input_routing(task, on, params):
    mode = "global" if not on else params["mode"]
    if task == "abcd_fmri":
        return {"instruction_routing": mode}
    if mode == "opposite":
        return {"localize_rew_input": False, "goal_input_routing": "opposite"}
    return {"localize_rew_input": mode == "local", "goal_input_routing": "flag"}


def _resolve_localized_wall_input(task, on, params):
    return {"localize_wall_input": bool(on)}


def _resolve_readout_locality(task, on, params):
    return {"readout_mode": params["mode"] if on else "global"}


def _resolve_distance_regularisation(task, on, params):
    if not on:
        return {"dist_reg": 0.0}
    values: dict[str, Any] = {}
    strength = params.get("strength")
    if strength is not None:
        strength_val = float(strength)
        if not math.isfinite(strength_val) or strength_val < 0.0:
            raise HypothesisError(
                f"distance_regularisation: strength must be finite and >= 0, got {strength!r}"
            )
        values["dist_reg"] = strength_val
    if strength is not None and float(strength) == 0.0:
        return values
    power = params.get("power")
    if power is not None:
        power_val = float(power)
        if not math.isfinite(power_val) or power_val <= 0.0:
            raise HypothesisError(
                f"distance_regularisation: power must be finite and > 0, got {power!r}"
            )
        if power_val != 1.0:
            values["dist_reg_power"] = power_val
    norm = params.get("norm")
    if norm is not None and norm != "l1":
        values["dist_reg_norm"] = str(norm)
    return values


def _resolve_spatial_tau_gradient(task, on, params):
    if not on:
        return {"spatial_tau_mode": "uniform"}
    min_factor = float(params["min_factor"])
    max_factor = float(params["max_factor"])
    if not math.isfinite(min_factor) or min_factor <= 0.0:
        raise HypothesisError(
            f"spatial_tau_gradient: min_factor must be finite and > 0, got {params['min_factor']!r}"
        )
    if not math.isfinite(max_factor) or max_factor < min_factor:
        raise HypothesisError(
            f"spatial_tau_gradient: max_factor must be finite and >= min_factor ({min_factor}), got {params['max_factor']!r}"
        )
    values: dict[str, Any] = {"spatial_tau_mode": str(params["direction"])}
    if min_factor != 0.6:
        values["spatial_tau_min_factor"] = min_factor
    if max_factor != 1.4:
        values["spatial_tau_max_factor"] = max_factor
    if params["spacing"] != "linear":
        values["spatial_tau_spacing"] = str(params["spacing"])
    if params["assignment"] != "rank":
        values["spatial_tau_assignment"] = str(params["assignment"])
    if params["noise_scaling"] != "inverse_tau":
        values["spatial_tau_noise_scaling"] = str(params["noise_scaling"])
    return values


def _resolve_inter_timescale_inhibition(task, on, params):
    if not on:
        return {"inter_timescale_inhibition_strength": 0.0}
    strength = float(params["strength"])
    radius = float(params["radius"])
    if not math.isfinite(strength) or strength < 0.0:
        raise HypothesisError(
            f"inter_timescale_inhibition: strength must be finite and >= 0, got {params['strength']!r}"
        )
    if not math.isfinite(radius) or (strength > 0.0 and radius <= 0.0):
        raise HypothesisError(
            f"inter_timescale_inhibition: radius must be finite and > 0 when strength > 0, got {params['radius']!r}"
        )
    if strength == 0.0:
        return {"inter_timescale_inhibition_strength": 0.0}
    return {
        "inter_timescale_inhibition_strength": strength,
        "inter_timescale_inhibition_radius": radius,
        "inter_timescale_inhibition_direction": str(params["direction"]),
        "inter_timescale_inhibition_basis": str(params["basis"]),
        "inter_timescale_inhibition_mode": str(params["mode"]),
    }


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------

_NO_REWARD_CHANNEL = (
    "the maze observation has no reward_event or phase channel; reward is a "
    "continuous landscape read every step, so there is no discrete reward-dwell "
    "event to lock onto (a maze analogue would be a new hypothesis)"
)
_NO_WALLS = "the ABCD observation has no wall channels (open 3x3 grid)"
_PROTECTED_CYCLE_ABCD = (
    "protected_cycle hard-requires the ABCD instruction/current-location/phase "
    "channels and instruction_routing='opposite'"
)

HYPOTHESES: tuple[Hypothesis, ...] = (
    # ---- input routing -------------------------------------------------
    Hypothesis(
        name="local_input_footprint",
        category="input_routing",
        summary=(
            "Spatial inputs reach only a band of units nearest the Area-25 seed "
            "(fraction of all units); 1.0 removes the footprint restriction"
        ),
        implementation="pysta/agents.py CorticallyEmbeddedRNN.initialise_weights "
        "(same_end_unit_mask from local_fraction); LineEmbeddedRNN._make_unit_band_mask",
        parameters=(
            Parameter(
                "fraction",
                "fraction of units in the input band (task CLI default: ABCD 1/4, maze 1/6)",
            ),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_resolve_local_input_footprint,
        cli_keys=("local_fraction",),
        default_state="on",
    ),
    Hypothesis(
        name="localized_location_input",
        category="input_routing",
        summary="Current-location input is confined to the Area-25-proximal band",
        implementation="pysta/agents.py LineEmbeddedRNN._build_input_masks "
        "(maze: localize_loc_input flag; ABCD: ABCDFMRIEnv.input_routing fixes it on)",
        parameters=(),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_resolve_localized_location_input,
        cli_keys=("localize_loc_input",),
        default_state="on",
        notes="ABCD: always on by the environment hook; disable only via local_input_footprint=1.0.",
    ),
    Hypothesis(
        name="goal_input_routing",
        category="input_routing",
        summary=(
            "Where goal information enters: maze reward landscape / ABCD instruction "
            "locations routed to the Area-25 band (local), everywhere (global) or the "
            "band farthest from the seed (opposite; the two-port scaffold)"
        ),
        implementation="pysta/abcd_env.py ABCDFMRIEnv.input_routing (instruction_routing); "
        "pysta/agents.py LineEmbeddedRNN._build_input_masks (maze localize_rew_input / goal_input_routing)",
        parameters=(
            Parameter("mode", "local, global or opposite", default="local",
                      choices=("local", "global", "opposite")),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_resolve_goal_input_routing,
        cli_keys=("instruction_routing", "localize_rew_input", "goal_input_routing"),
        default_state="on",
        notes="Disabled means global. The bare CLI default is local for ABCD and global for maze.",
    ),
    Hypothesis(
        name="localized_wall_input",
        category="input_routing",
        summary="Maze wall (transition-structure) input confined to the Area-25 band",
        implementation="pysta/agents.py LineEmbeddedRNN._build_input_masks (localize_wall_input)",
        parameters=(),
        task_support=_maze_only(_NO_WALLS),
        model_types=EMBEDDED_MODELS,
        resolver=_resolve_localized_wall_input,
        cli_keys=("localize_wall_input",),
        default_state="off",
    ),
    # ---- readout --------------------------------------------------------
    Hypothesis(
        name="readout_locality",
        category="readout",
        summary="Action readout restricted to the Area-25 band (same_end) or the far band (opposite_end)",
        implementation="pysta/agents.py LineEmbeddedRNN/CorticallyEmbeddedRNN.initialise_weights (readout_unit_mask)",
        parameters=(
            Parameter("mode", "same_end or opposite_end", default="same_end",
                      choices=("same_end", "opposite_end")),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_resolve_readout_locality,
        cli_keys=("readout_mode",),
        default_state="off",
    ),
    # ---- connectivity initialisation and regularisation -----------------
    Hypothesis(
        name="geodesic_recurrent_initialisation",
        category="connectivity_initialisation",
        summary="Initial recurrent weights decay with geodesic distance, exp(-D/decay)",
        implementation="pysta/agents.py LineEmbeddedRNN._initialise_recurrent_weights (use_local_init, line_decay, line_init_scale)",
        parameters=(
            Parameter("decay", "e-fold distance in normalized geodesic units (unset: CLI default 0.12 or the kernel decay)"),
            Parameter("scale", "weight scale before locality modulation (unset: CLI default 1.0)"),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={"use_local_init": True},
            disabled={"use_local_init": False},
            param_keys={"decay": "line_decay", "scale": "line_init_scale"},
        ),
        cli_keys=("use_local_init", "line_decay", "line_init_scale"),
        default_state="on",
        notes="Disabling keeps line_init_scale as configured; RMS-matched scales must be supplied explicitly.",
    ),
    Hypothesis(
        name="distance_regularisation",
        category="regularisation",
        summary="Training penalty dist_reg * sum (|W_rec| or W_rec^2) * D^power on the effective recurrent matrix",
        implementation="pysta/agents.py LineEmbeddedRNN.calc_parameter_reg (dist_reg, dist_reg_power, dist_reg_norm)",
        parameters=(
            Parameter("strength", "penalty weight", default=1e-7),
            Parameter("power", "distance exponent p > 0", default=1.0),
            Parameter("norm", "weight norm: l1 or l2", default="l1", choices=("l1", "l2")),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_resolve_distance_regularisation,
        cli_keys=("dist_reg", "dist_reg_power", "dist_reg_norm"),
        default_state="on",
    ),
    # ---- recurrent parameterisation (mutually exclusive) ----------------
    Hypothesis(
        name="persistent_geodesic_kernel",
        category="recurrent_parameterisation",
        summary="Recurrent matrix = fixed geodesic kernel exp(-D/decay) times a learned latent (locality persists through training)",
        implementation="pysta/agents.py recurrent_mode=persistent_geodesic (_initialise_recurrent_weights, effective_recurrent_weight)",
        parameters=(Parameter("decay", "kernel e-fold distance (unset: CLI default 0.12)"),),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={"recurrent_mode": "persistent_geodesic"},
            disabled={"recurrent_mode": "legacy"},
            param_keys={"decay": "line_decay"},
        ),
        cli_keys=("recurrent_mode", "line_decay"),
        default_state="off",
        exclusive_group="recurrent_mode",
    ),
    Hypothesis(
        name="kernel_floor",
        category="recurrent_parameterisation",
        summary="Persistent geodesic kernel with an RMS-matched additive floor (long-range leak)",
        implementation="pysta/agents.py recurrent_mode=persistent_geodesic_floored (recurrent_kernel_floor)",
        parameters=(
            Parameter("decay", "kernel e-fold distance (unset: CLI default 0.12)"),
            Parameter("floor", "floor fraction alpha", default=0.05),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={"recurrent_mode": "persistent_geodesic_floored"},
            disabled={"recurrent_mode": "legacy", "recurrent_kernel_floor": 0.0},
            param_keys={"decay": "line_decay", "floor": "recurrent_kernel_floor"},
        ),
        cli_keys=("recurrent_mode", "line_decay", "recurrent_kernel_floor"),
        default_state="off",
        exclusive_group="recurrent_mode",
    ),
    Hypothesis(
        name="lowrank_global_branch",
        category="recurrent_parameterisation",
        summary="Persistent geodesic branch plus a learned low-rank global (distance-blind) branch",
        implementation="pysta/agents.py recurrent_mode=persistent_geodesic_lowrank_global (recurrent_global_rank, recurrent_global_alpha)",
        parameters=(
            Parameter("decay", "kernel e-fold distance (unset: CLI default 0.12)"),
            Parameter("rank", "rank of the global branch", default=8),
            Parameter("alpha", "global-branch scale", default=0.05),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={"recurrent_mode": "persistent_geodesic_lowrank_global"},
            disabled={
                "recurrent_mode": "legacy",
                "recurrent_global_rank": 0,
                "recurrent_global_alpha": 0.0,
            },
            param_keys={
                "decay": "line_decay",
                "rank": "recurrent_global_rank",
                "alpha": "recurrent_global_alpha",
            },
        ),
        cli_keys=("recurrent_mode", "line_decay", "recurrent_global_rank", "recurrent_global_alpha"),
        default_state="off",
        exclusive_group="recurrent_mode",
    ),
    Hypothesis(
        name="normalized_global_branch",
        category="recurrent_parameterisation",
        summary="Two-branch recurrence with a persistent global/local RMS ratio and shared gain",
        implementation="pysta/agents.py recurrent_mode=persistent_geodesic_lowrank_global_normalized (recurrent_global_local_rms_ratio)",
        parameters=(
            Parameter("decay", "kernel e-fold distance (unset: CLI default 0.12)"),
            Parameter("rank", "rank of the global branch", default=8),
            Parameter("alpha", "global-branch scale", default=0.05),
            Parameter("rms_ratio", "persistent global/local RMS ratio", default=0.49),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={"recurrent_mode": "persistent_geodesic_lowrank_global_normalized"},
            disabled={
                "recurrent_mode": "legacy",
                "recurrent_global_rank": 0,
                "recurrent_global_alpha": 0.0,
                "recurrent_global_local_rms_ratio": 0.0,
            },
            param_keys={
                "decay": "line_decay",
                "rank": "recurrent_global_rank",
                "alpha": "recurrent_global_alpha",
                "rms_ratio": "recurrent_global_local_rms_ratio",
            },
        ),
        cli_keys=(
            "recurrent_mode",
            "line_decay",
            "recurrent_global_rank",
            "recurrent_global_alpha",
            "recurrent_global_local_rms_ratio",
        ),
        default_state="off",
        exclusive_group="recurrent_mode",
    ),
    Hypothesis(
        name="directional_kernel",
        category="recurrent_parameterisation",
        summary="Persistent geodesic kernel biased along the Area-25-distance axis (positive = dorsal-to-ventral), RMS-matched",
        implementation="pysta/agents.py recurrent_mode=persistent_geodesic_directional (_directional_geodesic_kernel, recurrent_direction_bias)",
        parameters=(
            Parameter("decay", "kernel e-fold distance (unset: CLI default 0.12; the two-port family used 0.5)"),
            Parameter("bias", "direction bias in (-1, 1)", default=0.5),
        ),
        task_support=_both_tasks(),
        model_types=CORTICAL_MODELS,
        resolver=_simple(
            enabled={"recurrent_mode": "persistent_geodesic_directional"},
            disabled={"recurrent_mode": "legacy", "recurrent_direction_bias": 0.0},
            param_keys={"decay": "line_decay", "bias": "recurrent_direction_bias"},
        ),
        cli_keys=("recurrent_mode", "line_decay", "recurrent_direction_bias"),
        default_state="off",
        exclusive_group="recurrent_mode",
    ),
    # ---- dynamics -------------------------------------------------------
    Hypothesis(
        name="spatial_tau_gradient",
        category="dynamics",
        summary="Fixed per-unit timescales along the Area-25 distance axis (forward: fast ventral to slow dorsal; reversed: mirror)",
        implementation="pysta/agents.py _initialise_spatial_tau_profile (spatial_tau_mode, _min_factor, _max_factor, _spacing, _assignment, _noise_scaling)",
        parameters=(
            Parameter("direction", "forward (fast ventral) or reversed", default="forward",
                      choices=("forward", "reversed")),
            Parameter("min_factor", "minimum tau_i / tau", default=0.6),
            Parameter("max_factor", "maximum tau_i / tau", default=1.4),
            Parameter("spacing", "linear or log spacing", default="linear", choices=("linear", "log")),
            Parameter("assignment", "rank or distance assignment", default="rank", choices=("rank", "distance")),
            Parameter("noise_scaling", "inverse_tau or sqrt_inverse_tau noise scaling", default="inverse_tau", choices=("inverse_tau", "sqrt_inverse_tau")),
        ),
        task_support=_both_tasks(),
        model_types=CORTICAL_MODELS,
        resolver=_resolve_spatial_tau_gradient,
        cli_keys=(
            "spatial_tau_mode",
            "spatial_tau_min_factor",
            "spatial_tau_max_factor",
            "spatial_tau_spacing",
            "spatial_tau_assignment",
            "spatial_tau_noise_scaling",
        ),
        default_state="off",
    ),
    Hypothesis(
        name="conduction_delay",
        category="dynamics",
        summary="Every recurrent connection is delayed by round(D/velocity) microsteps (binned); shuffled is the topography control",
        implementation="pysta/agents.py _initialise_optional_mechanisms / _recurrent_drive (conduction_velocity)",
        parameters=(
            Parameter("velocity", "normalized geodesic units per microstep (0.029 = 6 action steps across the N480 bands)", default=0.029),
            Parameter("bin_microsteps", "lag bin width in microsteps", default=4),
            Parameter("mode", "geodesic or shuffled", default="geodesic", choices=("geodesic", "shuffled")),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={}, disabled={"conduction_velocity": 0.0},
            param_keys={
                "velocity": "conduction_velocity",
                "bin_microsteps": "conduction_delay_bin_microsteps",
                "mode": "conduction_delay_mode",
            },
        ),
        cli_keys=("conduction_velocity", "conduction_delay_bin_microsteps", "conduction_delay_mode"),
        default_state="off",
    ),
    Hypothesis(
        name="zone_noise",
        category="dynamics",
        summary="Recurrent noise multiplied in one band or along a graded Area-25-distance profile",
        implementation="pysta/agents.py _initialise_optional_mechanisms (recurrent_noise_scale_per_unit)",
        parameters=(
            Parameter("multiplier", "noise multiplier (1 = off)", default=300.0),
            Parameter("zone", "same_end, opposite_end, global, gradient or reversed_gradient", default="same_end",
                      choices=("same_end", "opposite_end", "global", "gradient", "reversed_gradient")),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={}, disabled={"input_zone_noise_multiplier": 1.0},
            param_keys={"multiplier": "input_zone_noise_multiplier", "zone": "noise_multiplier_zone"},
        ),
        cli_keys=("input_zone_noise_multiplier", "noise_multiplier_zone"),
        default_state="off",
        notes="gradient/reversed_gradient need the cortical Area-25 seed.",
    ),
    Hypothesis(
        name="divisive_normalization",
        category="dynamics",
        summary="r = relu(z) / (1 + k * neighbourhood-mean rate) within a geodesic radius",
        implementation="pysta/agents.py step() (divisive_normalization_strength, divisive_normalization_radius)",
        parameters=(
            Parameter("strength", "k", default=3.0),
            Parameter("radius", "pool e-fold radius in normalized units (<= 0 pools the whole sheet)", default=0.29),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={}, disabled={"divisive_normalization_strength": 0.0},
            param_keys={"strength": "divisive_normalization_strength", "radius": "divisive_normalization_radius"},
        ),
        cli_keys=("divisive_normalization_strength", "divisive_normalization_radius"),
        default_state="off",
    ),
    Hypothesis(
        name="spike_frequency_adaptation",
        category="dynamics",
        summary="Uniform subtractive adaptation current strength * a_i tracking each unit's own rate",
        implementation="pysta/agents.py step() (adaptation_strength, adaptation_tau)",
        parameters=(
            Parameter("strength", "adaptation strength", default=0.5),
            Parameter("tau", "adaptation time constant in microsteps", default=100.0),
        ),
        task_support=_both_tasks(),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={}, disabled={"adaptation_strength": 0.0},
            param_keys={"strength": "adaptation_strength", "tau": "adaptation_tau"},
        ),
        cli_keys=("adaptation_strength", "adaptation_tau"),
        default_state="off",
    ),
    Hypothesis(
        name="inter_timescale_inhibition",
        category="dynamics",
        summary="Local asymmetric subtractive inhibition (faster ventral units inhibit neighbouring slower dorsal units)",
        implementation="pysta/agents.py _initialise_optional_mechanisms / step() (inter_timescale_inhibition_strength, K_inh, V_inh_raw)",
        parameters=(
            Parameter("strength", "inhibitory coupling strength", default=0.5),
            Parameter("radius", "geodesic e-fold radius in normalized units", default=0.29),
            Parameter("direction", "ventral_to_dorsal, dorsal_to_ventral, symmetric, or shuffled", default="ventral_to_dorsal",
                      choices=("ventral_to_dorsal", "dorsal_to_ventral", "symmetric", "shuffled")),
            Parameter("basis", "anchor_distance or timescale", default="anchor_distance",
                      choices=("anchor_distance", "timescale")),
            Parameter("mode", "fixed_kernel or learned_nonneg", default="fixed_kernel",
                      choices=("fixed_kernel", "learned_nonneg")),
        ),
        task_support=_both_tasks(),
        model_types=CORTICAL_MODELS,
        resolver=_resolve_inter_timescale_inhibition,
        cli_keys=(
            "inter_timescale_inhibition_strength",
            "inter_timescale_inhibition_radius",
            "inter_timescale_inhibition_direction",
            "inter_timescale_inhibition_basis",
            "inter_timescale_inhibition_mode",
        ),
        default_state="off",
    ),
    # ---- event-locked (reward-dwell) mechanisms -------------------------
    Hypothesis(
        name="reward_gated_shift",
        category="event_locked",
        summary="Second learned latent under a fixed (optionally direction-biased) geodesic kernel, active only during the reward-dwell channel",
        implementation="pysta/agents.py _initialise_optional_mechanisms / step() (reward_gated_shift, Vrec_shift)",
        parameters=(
            Parameter("bias", "kernel anisotropy in (-1, 1)", default=0.0),
            Parameter("gate", "reward (dwell channel) or navigation (timing control)", default="reward",
                      choices=("reward", "navigation")),
        ),
        task_support=_abcd_only(_NO_REWARD_CHANNEL),
        model_types=EMBEDDED_MODELS,
        resolver=_simple(
            enabled={"reward_gated_shift": True},
            disabled={"reward_gated_shift": False, "reward_gated_shift_bias": 0.0, "reward_gated_shift_gate": "reward"},
            param_keys={"bias": "reward_gated_shift_bias", "gate": "reward_gated_shift_gate"},
        ),
        cli_keys=("reward_gated_shift", "reward_gated_shift_bias", "reward_gated_shift_gate"),
        default_state="off",
        notes="Requires a kernel-only persistent recurrent mode.",
    ),
    Hypothesis(
        name="reward_state_reset",
        category="event_locked",
        summary="H1: once per reward-dwell event z_i <- (1 - s * p_i) z_i, p linear in Area-25 distance (ventral wiped at s = 1)",
        implementation="pysta/agents.py _initialise_optional_mechanisms / step() (reward_state_reset_strength, reward_state_reset_profile)",
        parameters=(
            Parameter("strength", "reset strength in [0, 1]", default=1.0),
            Parameter("profile", "area25_linear or reversed_area25_linear", default="area25_linear",
                      choices=("area25_linear", "reversed_area25_linear")),
        ),
        task_support=_abcd_only(_NO_REWARD_CHANNEL),
        model_types=CORTICAL_MODELS,
        resolver=_simple(
            enabled={}, disabled={"reward_state_reset_strength": 0.0},
            param_keys={"strength": "reward_state_reset_strength", "profile": "reward_state_reset_profile"},
        ),
        cli_keys=("reward_state_reset_strength", "reward_state_reset_profile"),
        default_state="off",
    ),
    Hypothesis(
        name="reward_cyclic_transport",
        category="event_locked",
        summary="H2 (gaussian): once per reward-dwell event the state field is resampled one displacement closer to the seed and recycled at the ventral edge",
        implementation="pysta/agents.py _cyclic_transport_operator / step() (reward_cyclic_transport_strength, _displacement, mode gaussian)",
        parameters=(
            Parameter("strength", "mixing strength in [0, 1]", default=1.0),
            Parameter("displacement", "displacement per event in normalized units", default=0.5),
        ),
        task_support=_abcd_only(_NO_REWARD_CHANNEL),
        model_types=CORTICAL_MODELS,
        resolver=_simple(
            enabled={"reward_cyclic_transport_mode": "gaussian"},
            disabled={"reward_cyclic_transport_strength": 0.0},
            param_keys={
                "strength": "reward_cyclic_transport_strength",
                "displacement": "reward_cyclic_transport_displacement",
            },
        ),
        cli_keys=("reward_cyclic_transport_strength", "reward_cyclic_transport_displacement", "reward_cyclic_transport_mode"),
        default_state="off",
        exclusive_group="reward_cyclic_transport",
    ),
    Hypothesis(
        name="protected_cycle",
        category="event_locked",
        summary="H2 (protected_cycle): exact one-bank cyclic permutation of equal-size memory banks per reward with a shared bank-local reader",
        implementation="pysta/agents.py _initialise_h2_protected_cycle / _h2_prepare_read (reward_cyclic_transport_mode=protected_cycle, _slots)",
        parameters=(Parameter("slots", "number of memory banks (Nrec divisible)", default=4),),
        task_support=_abcd_only(_NO_REWARD_CHANNEL + "; " + _PROTECTED_CYCLE_ABCD),
        model_types=CORTICAL_MODELS,
        resolver=_simple(
            enabled={
                "reward_cyclic_transport_strength": 1.0,
                "reward_cyclic_transport_mode": "protected_cycle",
            },
            disabled={"reward_cyclic_transport_strength": 0.0},
            param_keys={"slots": "reward_cyclic_transport_slots"},
        ),
        cli_keys=("reward_cyclic_transport_strength", "reward_cyclic_transport_mode", "reward_cyclic_transport_slots"),
        default_state="off",
        exclusive_group="reward_cyclic_transport",
        notes="Requires readout same_end, instruction opposite, local_fraction = 1/slots, and no other mechanism.",
    ),
)

HYPOTHESES_BY_NAME: Mapping[str, Hypothesis] = {h.name: h for h in HYPOTHESES}


def get_hypothesis(name: str) -> Hypothesis:
    try:
        return HYPOTHESES_BY_NAME[name]
    except KeyError as error:
        raise HypothesisError(
            f"unknown hypothesis {name!r}; known: {sorted(HYPOTHESES_BY_NAME)}"
        ) from error


def hypothesis_cli_keys() -> frozenset[str]:
    """Every CLI key that some hypothesis controls."""

    return frozenset(key for h in HYPOTHESES for key in h.cli_keys)


def inventory_rows() -> list[dict[str, Any]]:
    """Flat inventory for documentation or tabular display."""

    rows = []
    for index, h in enumerate(HYPOTHESES, start=1):
        rows.append(
            {
                "index": index,
                "name": h.name,
                "category": h.category,
                "summary": h.summary,
                "parameters": ", ".join(
                    f"{p.name}={p.default!r}" if p.default is not None else p.name
                    for p in h.parameters
                ),
                "cli_keys": ", ".join(h.cli_keys),
                "maze": "yes" if h.applicable("maze") else f"no: {h.reason('maze')}",
                "abcd_fmri": "yes" if h.applicable("abcd_fmri") else f"no: {h.reason('abcd_fmri')}",
                "model_types": ", ".join(h.model_types),
                "default_state": h.default_state,
                "exclusive_group": h.exclusive_group or "",
                "implementation": h.implementation,
                "notes": h.notes,
            }
        )
    return rows


def inventory_markdown() -> str:
    """Render the inventory as a Markdown table."""

    header = (
        "| # | hypothesis | category | parameters (defaults when enabled) | CLI keys | maze | ABCD | models | CLI default state |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for row in inventory_rows():
        lines.append(
            f"| {row['index']} | `{row['name']}` | {row['category']} | {row['parameters'] or '-'} | "
            f"{row['cli_keys']} | {row['maze']} | {row['abcd_fmri']} | {row['model_types']} | {row['default_state']} |"
        )
    return header + "\n".join(lines) + "\n"
