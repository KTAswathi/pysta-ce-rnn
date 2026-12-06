import argparse


# Keep command-line applicability visible and machine-searchable.  In
# particular, ``[ABCD cortical]`` means that the option affects an ABCD run
# when the cortically embedded model is selected; it does not imply that the
# option is meaningful for the vanilla model.
ABCD_AND_MAZE = "[ABCD + maze]"
ABCD_TASK = "[ABCD task]"
ABCD_EMBEDDED = "[ABCD cortical/line-embedded]"
ABCD_CORTICAL = "[ABCD cortical]"
MAZE_ONLY = "[maze only; ignored by ABCD]"
ABCD_ROUTING_IGNORED = "[ABCD: routing ignored]"
ABCD_TRAINING_IGNORED = "[ABCD: training ignored]"


def _tagged(tag, description):
    """Prefix an argparse description with a consistent applicability tag."""
    return f"{tag} {description}"


TASK_DEFAULTS = {
    "maze": {
        "model_type": "corticallyembedded",
        "Nrec": 347,
        "batch_size": 200,
        "embedding_name": "mpfc_union_gradient_nearest_a24_25_anchor25",
        "embedding_species": "human",
        "embedding_seed": 42,
        "local_fraction": 1.0 / 6.0,
        "lrate": 3e-4,
    },
    "abcd_fmri": {
        "model_type": "corticallyembedded",
        "Nrec": 480,
        "batch_size": 8,
        "embedding_name": "mpfc_projected_mask_linear0p1",
        "embedding_species": "human",
        "embedding_seed": 42,
        "local_fraction": 1.0 / 4.0,
        "lrate": 1e-4,
    },
    # Single-pass ABCD on the maze-matched scaffold (the trained N480 maze
    # reference): 80-unit location footprint, batch 200, learning rate 3e-4.
    "abcd_linear": {
        "model_type": "corticallyembedded",
        "Nrec": 480,
        "batch_size": 200,
        "embedding_name": "mpfc_projected_mask_linear0p1",
        "embedding_species": "human",
        "embedding_seed": 42,
        "local_fraction": 1.0 / 6.0,
        "lrate": 3e-4,
        "n_loops": 1,
    },
}


def apply_task_defaults(parameters):
    """Return a copy with task-conditioned model/batch defaults filled."""
    parameters = dict(parameters)
    task = parameters.get("task", "maze")
    if task not in TASK_DEFAULTS:
        raise ValueError(f"Unknown task: {task}")
    for key, value in TASK_DEFAULTS[task].items():
        if parameters.get(key) is None:
            parameters[key] = value
    return parameters


def parse_args(**kwargs):
    """
    Parameters
    -----------
    new_kwargs : dict
        Additional keyword arguments to override the default values.
    """
    
    parser = argparse.ArgumentParser()

    # task selection. Keep MazeEnv as the default so existing commands continue
    # to construct exactly the same task.
    parser.add_argument(
        '--task',
        choices=['maze', 'abcd_fmri', 'abcd_linear'],
        default='maze',
        help=_tagged(ABCD_AND_MAZE, "behavioural task to train: maze or ABCD fMRI"),
    )

    # environment args
    parser.add_argument('--side_length', type=int, default=4, help=_tagged(MAZE_ONLY, "arena side length; ABCD is fixed at 3"))
    parser.add_argument('--max_steps', type=int, default=6, help=_tagged(MAZE_ONLY, "movement steps in a trial"))
    parser.add_argument('--changing_trial_maze', default=0, type=int, help=_tagged(MAZE_ONLY, "whether the maze changes between trials"))
    parser.add_argument('--dynamic_rew', default=1, type=int, help=_tagged(MAZE_ONLY, "whether the reward function varies in time"))
    parser.add_argument('--sample_wall_num', default=10, type=int, help=_tagged(MAZE_ONLY, "number of different mazes in each batch"))
    parser.add_argument('--rew_landscape', default=1, type=int, help=_tagged(MAZE_ONLY, "if true, use an iid spatial/temporal reward function; otherwise use an absorbing goal"))
    parser.add_argument('--relative_rew', default=1, type=int, help=_tagged(MAZE_ONLY, "whether the reward input is relative in time"))
    parser.add_argument('--output_format', default="allocentric", type=str, help=_tagged(MAZE_ONLY, "egocentric or allocentric output"))
    parser.add_argument('--planning_steps', nargs="+", type=int, default=[5, 6, 7], help=_tagged(MAZE_ONLY, "environment planning steps before execution; ABCD has no planning period"))
    parser.add_argument('--working_memory', default=1, type=int, help=_tagged(MAZE_ONLY, "if true, suppress reward input during execution"))
    parser.add_argument('--inp_noise', type=float, default=1e-3, help=_tagged(MAZE_ONLY, "input-noise fraction during execution"))
    parser.add_argument('--inp_noise_planning', type=float, default=1e-3, help=_tagged(MAZE_ONLY, "input-noise fraction during planning"))

    # model args
    # These task-dependent defaults are filled after command-line and
    # programmatic overrides have both been applied (see below).
    parser.add_argument('--Nrec', type=int, default=None, help=_tagged(ABCD_AND_MAZE, "number of recurrent hidden units (task-conditioned default)"))
    parser.add_argument('--nonlin_output', default=0, type=int, help=_tagged(ABCD_AND_MAZE, "if true, include a hidden layer in the RNN readout"))
    parser.add_argument('--r_reg', type=float, default=1e-5, help=_tagged(ABCD_AND_MAZE, "firing-rate regularisation strength"))
    parser.add_argument('--W_reg', type=float, default=2e-7, help=_tagged(ABCD_AND_MAZE, "L2 parameter-regularisation strength"))
    parser.add_argument('--ent_reg', type=float, default=1e-4, help=_tagged(ABCD_AND_MAZE, "policy-entropy regularisation strength"))
    parser.add_argument('--rec_noise', type=float, default=1e-3, help=_tagged(ABCD_AND_MAZE, "recurrent-noise magnitude"))
    parser.add_argument('--force_optimal', default=1, type=int, help=_tagged(ABCD_AND_MAZE, "if true, use an optimal environment action to advance training trajectories; ABCD evaluation remains autonomous"))
    parser.add_argument('--iters_per_action', nargs="+", type=int, default=[10], help=_tagged(ABCD_AND_MAZE, "recurrent microsteps per environment timestep"))
    parser.add_argument('--tau', default=5.0, type=float, help=_tagged(ABCD_AND_MAZE, "leaky-RNN update timescale; 1 removes externally imposed autocorrelation"))
    parser.add_argument(
        '--spatial_tau_mode',
        choices=['uniform', 'forward', 'reversed'],
        default='uniform',
        help=_tagged(
            ABCD_CORTICAL,
            "fixed Area-25-distance timescale assignment: uniform keeps the "
            "legacy scalar tau; forward assigns min_factor*tau to max_factor*tau "
            "from Area-25-near to far, and reversed assigns the same values in "
            "the opposite order",
        ),
    )
    parser.add_argument(
        '--spatial_tau_min_factor',
        type=float,
        default=0.6,
        help=_tagged(
            ABCD_CORTICAL,
            "minimum per-unit timescale factor tau_min / tau (> 0; enforces min_factor * tau >= 1.0 when spatial_tau_mode != uniform)",
        ),
    )
    parser.add_argument(
        '--spatial_tau_max_factor',
        type=float,
        default=1.4,
        help=_tagged(
            ABCD_CORTICAL,
            "maximum per-unit timescale factor tau_max / tau (>= spatial_tau_min_factor)",
        ),
    )
    parser.add_argument(
        '--spatial_tau_spacing',
        choices=['linear', 'log'],
        default='linear',
        help=_tagged(
            ABCD_CORTICAL,
            "spacing of per-unit timescales between min_factor*tau and max_factor*tau: linear or log",
        ),
    )
    parser.add_argument(
        '--spatial_tau_assignment',
        choices=['rank', 'distance'],
        default='rank',
        help=_tagged(
            ABCD_CORTICAL,
            "how per-unit timescales map to Area-25 distance: rank (quantile/rank order) or distance (linear in normalized anchor distance)",
        ),
    )
    parser.add_argument(
        '--spatial_tau_noise_scaling',
        choices=['inverse_tau', 'sqrt_inverse_tau'],
        default='inverse_tau',
        help=_tagged(
            ABCD_CORTICAL,
            "recurrent noise scaling under spatial_tau_mode: inverse_tau (1/tau_i * noise) or sqrt_inverse_tau (1/sqrt(tau * tau_i) * noise)",
        ),
    )

    # mini-CERNN args
    parser.add_argument(
        '--model_type',
        default=None,
        type=str,
        help=_tagged(ABCD_AND_MAZE, "RNN type: vanilla, lineembedded, or corticallyembedded (task-conditioned default)"),
    )
    parser.add_argument('--dist_reg', type=float, default=1e-7, help=_tagged(ABCD_EMBEDDED, "distance-weighted recurrent-connection regularisation strength"))
    parser.add_argument(
        '--dist_reg_power',
        type=float,
        default=1.0,
        help=_tagged(ABCD_EMBEDDED, "exponent p applied to normalized distance D^p in distance regularisation (> 0)"),
    )
    parser.add_argument(
        '--dist_reg_norm',
        choices=['l1', 'l2'],
        default='l1',
        help=_tagged(ABCD_EMBEDDED, "norm applied to recurrent weights in distance regularisation: l1 (|W_rec|*D^p) or l2 (W_rec^2*D^p)"),
    )
    parser.add_argument('--use_local_init', default=1, type=int, help=_tagged(ABCD_EMBEDDED, "if true, apply distance-biased recurrent initialisation"))
    parser.add_argument('--line_decay', type=float, default=0.12, help=_tagged(ABCD_EMBEDDED, "distance-decay scale for recurrent initialisation"))
    parser.add_argument('--line_init_scale', type=float, default=1.0, help=_tagged(ABCD_EMBEDDED, "scale of recurrent weights before locality modulation"))
    parser.add_argument(
        '--recurrent_mode',
        choices=[
            'legacy',
            'persistent_geodesic',
            'persistent_geodesic_floored',
            'persistent_geodesic_lowrank_global',
            'persistent_geodesic_lowrank_global_normalized',
            'persistent_geodesic_directional',
        ],
        default='legacy',
        help=_tagged(
            ABCD_EMBEDDED,
            "recurrent parameterization: directly learned Wrec (legacy default), "
            "a fixed pure/floored geodesic kernel times learned dense Vrec, "
            "separate persistent-geodesic and low-rank global branches, "
            "the same branches with a persistent RMS ratio and shared gain, or "
            "a pure persistent geodesic kernel whose magnitude is biased along "
            "the Area-25-distance axis and RMS-matched to the symmetric kernel "
            "(persistent_geodesic_directional; cortical models only)",
        ),
    )
    parser.add_argument(
        '--recurrent_direction_bias',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_CORTICAL,
            "direction bias in (-1, 1) of the persistent_geodesic_directional "
            "kernel: kernel = exp(-D/line_decay) * (1 + bias * radial cosine), "
            "RMS-matched to the symmetric kernel; positive favours "
            "Area-25-far (dorsal) to Area-25-near (ventral) transmission, "
            "negative is the polarity control; must be zero for other modes",
        ),
    )

    # optional conveyor-belt mechanisms; every default disables its mechanism
    # and is omitted from the managed run identity
    parser.add_argument(
        '--reward_gated_shift',
        type=int,
        default=0,
        help=_tagged(
            ABCD_EMBEDDED,
            "if true, add a second learned latent Vrec_shift under a fixed "
            "geodesic kernel (same line_decay) that drives the recurrent update "
            "only while the gate channel is on; requires a kernel-only "
            "persistent recurrent_mode",
        ),
    )
    parser.add_argument(
        '--reward_gated_shift_bias',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_CORTICAL,
            "spatial anisotropy in (-1, 1) of the gated kernel, RMS-matched to "
            "the symmetric kernel: 0 = undirected, positive favours Area-25-far "
            "(dorsal) to Area-25-near (ventral) transmission, negative the "
            "reverse; only used with --reward_gated_shift 1",
        ),
    )
    parser.add_argument(
        '--reward_gated_shift_gate',
        choices=['reward', 'navigation'],
        default='reward',
        help=_tagged(
            ABCD_CORTICAL,
            "which observation channel gates the shift channel: the reward_event "
            "dwell (default) or the NAVIGATION phase channel (timing control)",
        ),
    )
    parser.add_argument(
        '--conduction_velocity',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "0 disables; otherwise every recurrent connection is delayed by "
            "round(D/velocity) microsteps, D in normalized geodesic units "
            "(N480 human embedding: 1 unit = 20.67 mm), binned by "
            "--conduction_delay_bin_microsteps",
        ),
    )
    parser.add_argument(
        '--conduction_delay_bin_microsteps',
        type=int,
        default=4,
        help=_tagged(ABCD_EMBEDDED, "lag bin width in microsteps for conduction delays (floor binning, so the shortest lags stay zero)"),
    )
    parser.add_argument(
        '--conduction_delay_mode',
        choices=['geodesic', 'shuffled'],
        default='geodesic',
        help=_tagged(
            ABCD_EMBEDDED,
            "geodesic: lag follows cortical distance; shuffled: the same lag "
            "matrix under a seeded unit permutation (same lag multiset, no "
            "relation to the kernel geometry; the topography control)",
        ),
    )
    parser.add_argument(
        '--input_zone_noise_multiplier',
        type=float,
        default=1.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "1 disables; otherwise recurrent noise in the selected zone is "
            "multiplied by this factor (port-degradation gradient)",
        ),
    )
    parser.add_argument(
        '--noise_multiplier_zone',
        choices=['same_end', 'opposite_end', 'global', 'gradient', 'reversed_gradient'],
        default='same_end',
        help=_tagged(
            ABCD_EMBEDDED,
            "zone receiving the noise multiplier: the Area-25-proximal band "
            "(default), the opposite band, every unit (magnitude control), or a "
            "graded profile linear in normalized seed distance: 'gradient' puts "
            "the full multiplier at the seed and 1 at the farthest unit, "
            "'reversed_gradient' is its mirror (polarity control)",
        ),
    )
    parser.add_argument(
        '--divisive_normalization_strength',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "0 disables; otherwise r <- relu(z) / (1 + strength * neighbourhood-"
            "mean rate), a local capacity limit",
        ),
    )
    parser.add_argument(
        '--divisive_normalization_radius',
        type=float,
        default=0.29,
        help=_tagged(
            ABCD_EMBEDDED,
            "e-fold radius of the normalization pool in normalized geodesic "
            "units (default 0.29 = 6 mm on the N480 embedding); <= 0 pools over "
            "the whole sheet (the locality control)",
        ),
    )
    parser.add_argument(
        '--adaptation_strength',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "0 disables; otherwise uniform spike-frequency adaptation: every "
            "unit receives a subtractive current strength * a_i, where a_i "
            "tracks its own firing rate with time constant --adaptation_tau",
        ),
    )
    parser.add_argument(
        '--adaptation_tau',
        type=float,
        default=50.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "time constant of the adaptation variable in recurrent microsteps "
            "(10 microsteps = one task event); only used with a positive "
            "--adaptation_strength",
        ),
    )
    parser.add_argument(
        '--inter_timescale_inhibition_strength',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_CORTICAL,
            "0 disables; otherwise subtractive local asymmetric inhibitory coupling strength",
        ),
    )
    parser.add_argument(
        '--inter_timescale_inhibition_radius',
        type=float,
        default=0.29,
        help=_tagged(
            ABCD_CORTICAL,
            "geodesic e-fold radius in normalized units for inter_timescale_inhibition (default 0.29 = 6 mm on N480)",
        ),
    )
    parser.add_argument(
        '--inter_timescale_inhibition_direction',
        choices=['ventral_to_dorsal', 'dorsal_to_ventral', 'symmetric', 'shuffled'],
        default='ventral_to_dorsal',
        help=_tagged(
            ABCD_CORTICAL,
            "directionality of inter_timescale_inhibition: ventral_to_dorsal (default), dorsal_to_ventral, symmetric, or shuffled",
        ),
    )
    parser.add_argument(
        '--inter_timescale_inhibition_basis',
        choices=['anchor_distance', 'timescale'],
        default='anchor_distance',
        help=_tagged(
            ABCD_CORTICAL,
            "coordinate ordering basis for inter_timescale_inhibition: anchor_distance (default) or timescale (requires nonuniform spatial_tau_mode)",
        ),
    )
    parser.add_argument(
        '--inter_timescale_inhibition_mode',
        choices=['fixed_kernel', 'learned_nonneg'],
        default='fixed_kernel',
        help=_tagged(
            ABCD_CORTICAL,
            "parameterisation of inter_timescale_inhibition: fixed_kernel (default) or learned_nonneg (K_inh * softplus(V_inh_raw))",
        ),
    )
    parser.add_argument(
        '--reward_state_reset_strength',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_CORTICAL,
            "0 disables; otherwise, once per reward-dwell event, the recurrent "
            "state is multiplied by 1 - strength * profile_i (H1: reward-locked "
            "graded reset); at strength 1 the unit nearest the Area-25 seed is "
            "wiped and the farthest unit is untouched",
        ),
    )
    parser.add_argument(
        '--reward_state_reset_profile',
        choices=['area25_linear', 'reversed_area25_linear'],
        default='area25_linear',
        help=_tagged(
            ABCD_CORTICAL,
            "area25_linear: profile = 1 at the nearest-to-seed unit, 0 at the "
            "farthest, linear in normalized seed distance; reversed_area25_linear "
            "is the mirror-image polarity control; only used with a positive "
            "--reward_state_reset_strength",
        ),
    )
    parser.add_argument(
        '--reward_cyclic_transport_strength',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_CORTICAL,
            "0 completely disables H2; protected_cycle requires strength 1. "
            "In the legacy gaussian mode, once per reward-dwell event, z <- (1 - g) z + "
            "g T z where T is the fixed, content-agnostic, row-normalized "
            "transport operator that resamples the state field one displacement "
            "closer to the Area-25 seed and recycles the ventral edge to the far "
            "edge (H2: reward-clocked cyclic transport)",
        ),
    )
    parser.add_argument(
        '--reward_cyclic_transport_mode',
        choices=['gaussian', 'protected_cycle'],
        default='gaussian',
        help=_tagged(
            ABCD_CORTICAL,
            "gaussian preserves the original H2 resampling implementation; "
            "protected_cycle uses exact cyclic permutation of protected memory "
            "banks, with a shared bank-local reader and no inter-bank navigation "
            "recurrence; ignored when --reward_cyclic_transport_strength is 0",
        ),
    )
    parser.add_argument(
        '--reward_cyclic_transport_slots',
        type=int,
        default=4,
        help=_tagged(
            ABCD_CORTICAL,
            "number of equal-size memory banks (existing near port first, "
            "remaining units ranked by Area-25 distance) for "
            "protected_cycle; Nrec must be divisible by this number; ignored "
            "when H2 is disabled or mode is gaussian",
        ),
    )
    parser.add_argument(
        '--reward_cyclic_transport_displacement',
        type=float,
        default=0.5,
        help=_tagged(
            ABCD_CORTICAL,
            "displacement per reward event in normalized geodesic units (N480 "
            "human embedding: 1 unit = 20.67 mm); the interpolation width is "
            "displacement / 3; only used with a positive "
            "--reward_cyclic_transport_strength in gaussian mode; ignored by "
            "protected_cycle, which advances exactly one bank per reward",
        ),
    )
    parser.add_argument(
        '--recurrent_kernel_floor',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "alpha in the RMS-matched floored kernel; must be zero unless "
            "--recurrent_mode persistent_geodesic_floored is selected",
        ),
    )
    parser.add_argument(
        '--recurrent_global_rank',
        type=int,
        default=0,
        help=_tagged(
            ABCD_EMBEDDED,
            "rank of the learned global branch; must be zero unless a "
            "persistent_geodesic_lowrank_global recurrent mode is selected",
        ),
    )
    parser.add_argument(
        '--recurrent_global_alpha',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "reference floor fraction whose realized global and total initial "
            "RMS define the low-rank modes' matched initialization; in the "
            "normalized mode the explicit branch ratio replaces its global "
            "RMS after preserving the reference total RMS",
        ),
    )
    parser.add_argument(
        '--recurrent_global_local_rms_ratio',
        type=float,
        default=0.0,
        help=_tagged(
            ABCD_EMBEDDED,
            "fixed effective global/local branch RMS ratio; must be positive "
            "only when --recurrent_mode "
            "persistent_geodesic_lowrank_global_normalized is selected",
        ),
    )

    # local input/output anatomy options
    parser.add_argument('--localize_loc_input', default=1, type=int, help=_tagged(ABCD_ROUTING_IGNORED, "legacy maze-routing flag; it is stored in the model name but ABCD routes current and instruction locations locally through its environment interface"))
    parser.add_argument('--localize_rew_input', default=0, type=int, help=_tagged(ABCD_ROUTING_IGNORED, "legacy maze-routing flag; it is stored in the model name but ABCD routes reward/context inputs globally through its environment interface"))
    parser.add_argument('--localize_wall_input', default=0, type=int, help=_tagged(ABCD_ROUTING_IGNORED, "legacy maze-routing flag; it is stored in the model name but ABCD has no wall-input group"))
    parser.add_argument('--local_fraction', type=float, default=None, help=_tagged(ABCD_EMBEDDED, "fraction of recurrent units in each local input/readout band (task default: maze=1/6, ABCD=1/4)"))
    parser.add_argument('--readout_mode', default='global', type=str, help=_tagged(ABCD_EMBEDDED, "readout routing: global, same_end, or opposite_end"))
    parser.add_argument(
        '--instruction_routing',
        choices=['local', 'global', 'opposite'],
        default='local',
        help=_tagged(
            ABCD_EMBEDDED,
            "cortical routing of the ABCD instruction-location channels only: "
            "local (default; the same Area-25-proximal band as current "
            "location), global, or opposite (the band farthest from the "
            "Area-25 seed); current location always stays local",
        ),
    )

    # cortical embedding options
    parser.add_argument(
        '--goal_input_routing',
        choices=['flag', 'local', 'global', 'opposite'],
        default='flag',
        help=_tagged(
            MAZE_ONLY,
            "maze reward/goal-landscape input routing: flag (default) follows "
            "the legacy --localize_rew_input switch; local/global/opposite "
            "route the goal channels to the Area-25-proximal band, every unit, "
            "or the band farthest from the seed (the maze counterpart of "
            "--instruction_routing; ABCD routes instruction channels with that "
            "option instead and rejects this one)",
        ),
    )
    parser.add_argument(
        '--embedding_name',
        default=None,
        type=str,
        help=_tagged(ABCD_CORTICAL, "name of the saved cortical-embedding ROI (task-conditioned default)"),
    )
    parser.add_argument('--embedding_species', default=None, type=str, help=_tagged(ABCD_CORTICAL, "species folder containing the saved embedding (task-conditioned default)"))
    parser.add_argument('--embedding_seed', default=None, type=int, help=_tagged(ABCD_CORTICAL, "seed identifying the saved cortical embedding (task-conditioned default)"))
    parser.add_argument(
        '--anchor_area_names',
        nargs="+",
        default=["25"],
        help=_tagged(ABCD_CORTICAL, "fallback parcel labels defining the proxy hippocampal-facing anchor when the embedding has no anchor_unit_indices.npy"),
    )
    parser.add_argument(
        '--anchor_vertex_file',
        default=None,
        type=str,
        help=(
            f"{ABCD_TRAINING_IGNORED} embedding-generation input only; the training "
            "constructor does not consume this option. Create the saved "
            "embedding/anchor files before training instead."
        ),
    )

    # training args
    parser.add_argument('--batch_size', type=int, default=None, help=_tagged(ABCD_AND_MAZE, "training batch size (task default: maze=200, ABCD=8)"))
    parser.add_argument('--seed', type=int, default=0, help=_tagged(ABCD_AND_MAZE, "model/training random seed; also the default ABCD training-task seed"))
    parser.add_argument('--overwrite', default=0, type=int, help=_tagged(ABCD_AND_MAZE, "allow overwriting an existing legacy-layout model; managed --run_name directories never overwrite"))
    parser.add_argument('--eval_freq', type=int, default=200, help=_tagged(ABCD_AND_MAZE, "training batches between evaluation/checkpoint operations"))
    parser.add_argument('--num_eval', type=int, default=10, help=_tagged(ABCD_AND_MAZE, "evaluation batches/blocks per monitoring operation"))
    parser.add_argument(
        '--evaluation_mode',
        choices=['familiar', 'heldout'],
        default='familiar',
        help=(
            f"{ABCD_TASK} evaluation configuration set: 'familiar' reuses the "
            "training/familiarisation bank for ordinary performance monitoring, "
            "whereas 'heldout' evaluates schema generalisation on a disjoint bank"
        ),
    )
    parser.add_argument('--num_epochs', type=int, default=200000, help=_tagged(ABCD_AND_MAZE, "number of optimizer steps/training batches"))
    parser.add_argument('--prefix', type=str, default="", help=_tagged(ABCD_AND_MAZE, "optional prefix for the saved model name"))
    parser.add_argument('--lrate', type=float, default=None, help=_tagged(ABCD_AND_MAZE, "Adam learning rate (task default: maze=3e-4, ABCD=1e-4)"))
    parser.add_argument('--save_results', type=int, default=1, help=_tagged(ABCD_AND_MAZE, "whether to save checkpoints and training metadata"))
    parser.add_argument(
        '--run_name',
        type=str,
        default=None,
        help=_tagged(
            ABCD_AND_MAZE,
            "short human-readable name enabling the managed models/<run_root>/<name>_<config-hash>/ layout; omitted preserves the legacy layout",
        ),
    )
    parser.add_argument(
        '--run_root',
        type=str,
        default=None,
        help=_tagged(
            ABCD_AND_MAZE,
            "directory under models/ that holds managed runs (a launch control, "
            "never part of the run identity); omitted keeps the established "
            "models/<task>/ location, the YAML launcher uses experiments/<task>",
        ),
    )
    parser.add_argument(
        '--resume',
        default=0,
        type=int,
        help=_tagged(
            ABCD_AND_MAZE,
            "resume an interrupted managed --run_name launch from checkpoints/latest.pt; the exact resolved configuration must match",
        ),
    )
    parser.add_argument(
        '--checkpoint_every',
        default=0,
        type=int,
        help=_tagged(
            ABCD_AND_MAZE,
            "managed runs: additionally keep a permanent full checkpoint every "
            "this many updates under checkpoints/snapshots/ (0 disables; must be "
            "a multiple of --eval_freq; a launch control, not part of the run identity)",
        ),
    )
    parser.add_argument(
        '--resume_accept_platform_change',
        default=0,
        type=int,
        help=_tagged(
            ABCD_AND_MAZE,
            "with --resume 1, continue even if only the recorded platform string "
            "(e.g. the macOS version) differs from launch; source files, runtime "
            "libraries, device and backend settings must still match exactly, "
            "and the acceptance is audited in the run's resume_events.json",
        ),
    )
    parser.add_argument(
        '--warm_start_checkpoint',
        default=None,
        type=str,
        help=_tagged(
            ABCD_AND_MAZE,
            "optional checkpoint path (managed checkpoint or raw state_dict) to warm-start model weights from at update 0 (fresh optimizer; incompatible with --resume 1)",
        ),
    )

    # ABCD fMRI-task arguments. They are harmless extras for MazeEnv, whose
    # constructor already accepts unused keyword arguments. Configuration
    # strings encode ordered location IDs separated by semicolons; parsing the
    # task-level structure is delegated to pysta.tasks / pysta.abcd_env.
    parser.add_argument('--n_loops', type=int, default=None, help=_tagged(ABCD_TASK, "continuous four-goal loops in one recurrent block (default 5)"))
    parser.add_argument('--instruction_repeats', type=int, default=None, help=_tagged(ABCD_TASK, "presentations of the four-location instruction (default 2)"))
    parser.add_argument('--configuration_seed', type=int, default=0, help=_tagged(ABCD_TASK, "base seed used when task-specific configuration seeds are omitted"))
    parser.add_argument('--train_configuration_seed', type=int, default=None, help=_tagged(ABCD_TASK, "seed for generating the training configuration bank"))
    parser.add_argument('--eval_configuration_seed', type=int, default=None, help=_tagged(ABCD_TASK, "seed for generating the held-out evaluation bank; used only with --evaluation_mode heldout"))
    parser.add_argument('--train_configurations', type=str, default=None, help=_tagged(ABCD_TASK, "explicit semicolon-separated ordered training configurations"))
    parser.add_argument('--familiar_configurations', type=str, default=None, help=_tagged(ABCD_TASK, "optional exact ordered training-bank subset for familiar monitoring"))
    parser.add_argument('--eval_configurations', type=str, default=None, help=_tagged(ABCD_TASK, "explicit semicolon-separated held-out configurations; used only with --evaluation_mode heldout"))
    parser.add_argument(
        '--synthetic_fmri_bank_objective',
        choices=['balance_first', 'distance_first'],
        default=None,
        help=(
            f"{ABCD_TASK} use a deterministic synthetic "
            "10-configuration/five-inverse-pair "
            "training/comparison bank; explicitly choose the location-balance "
            "versus mean-distance priority (these are not Svenja's coordinates "
            "and this option is not used by final factorial fMRI evaluation)"
        ),
    )
    parser.add_argument('--num_train_configurations', type=int, default=None, help=_tagged(ABCD_TASK, "number of generated training physical-cycle representatives (default 12)"))
    parser.add_argument('--num_eval_configurations', type=int, default=None, help=_tagged(ABCD_TASK, "number of generated held-out physical-cycle representatives (default 6; heldout mode only)"))
    parser.add_argument('--train_task_seed', type=int, default=None, help=_tagged(ABCD_TASK, "RNG seed for sampling training blocks"))
    parser.add_argument('--eval_task_seed', type=int, default=None, help=_tagged(ABCD_TASK, "independent RNG seed for sampling monitoring blocks"))
    parser.add_argument(
        '--start_position_policy',
        choices=['exclude_first_goal', 'uniform', 'fixed'],
        default=None,
        help=_tagged(ABCD_TASK, "start policy: default excludes the first target; uniform samples all 9 cells; fixed also requires --start_position"),
    )
    parser.add_argument('--start_position', type=int, default=None, help=_tagged(ABCD_TASK, "fixed start-location ID used with --start_position_policy fixed"))
    parser.add_argument('--max_navigation_steps', type=int, default=None, help=_tagged(ABCD_TASK, "maximum navigation actions in one block (default 200)"))
    parser.add_argument('--instruction_directions', nargs='+', type=str, default=None, help=_tagged(ABCD_TASK, "allowed instruction directions (FORWARD/BACKWARD)"))
    parser.add_argument('--execution_relations', nargs='+', type=str, default=None, help=_tagged(ABCD_TASK, "allowed execution relations (SAME/REVERSE)"))
    parser.add_argument('--min_goal_distance', type=int, default=None, help=_tagged(ABCD_TASK, "minimum goal-to-goal Manhattan distance; generated/fMRI banks enforce it for every pair"))
    parser.add_argument(
        '--fmri_base_configurations',
        type=str,
        default=None,
        help=(
            f"{ABCD_TASK} optional override containing exactly five familiar "
            "base spatial "
            "configurations for the final scanner-style evaluation; without "
            "it, a documented synthetic balance-controlled five-base fallback "
            "is used; direction/reversal is crossed factorially and must not "
            "be duplicated in this bank"
        ),
    )
    parser.add_argument(
        '--fmri_evaluation_seed',
        type=int,
        default=None,
        help=(
            f"{ABCD_TASK} deterministic task/start and recurrent-noise seed "
            "for the final "
            "20-block factorial fMRI evaluation"
        ),
    )
    parser.add_argument(
        '--run_final_fmri_evaluation',
        default=0,
        type=int,
        help=(
            f"{ABCD_TASK} after training, run once over five resolved base "
            "configurations "
            "x two instruction directions x two execution relations"
        ),
    )

    # parse command line arguments
    parameters = vars(parser.parse_args())

    for key, value in kwargs.items():
        parameters[key] = value

    parameters = apply_task_defaults(parameters)
    if parameters["task"] == "abcd_linear" and int(parameters["n_loops"]) != 1:
        raise ValueError("abcd_linear is a single A->B->C->D pass: n_loops must be 1")
    if int(parameters.get("checkpoint_every") or 0) % int(parameters["eval_freq"]) != 0:
        raise ValueError("checkpoint_every must be a multiple of eval_freq")

    if parameters["spatial_tau_mode"] not in {
        "uniform",
        "forward",
        "reversed",
    }:
        raise ValueError(
            "spatial_tau_mode must be uniform, forward, or reversed; "
            f"got {parameters['spatial_tau_mode']!r}"
        )
    if (
        parameters["spatial_tau_mode"] != "uniform"
        and parameters["model_type"] != "corticallyembedded"
    ):
        raise ValueError(
            "spatial_tau_mode forward/reversed is available only for "
            "model_type=corticallyembedded"
        )
    import math
    dist_reg_power = float(parameters["dist_reg_power"])
    if not math.isfinite(dist_reg_power) or dist_reg_power <= 0.0:
        raise ValueError(
            f"dist_reg_power must be finite and > 0, got {parameters['dist_reg_power']!r}"
        )
    parameters["dist_reg_power"] = dist_reg_power
    if parameters["dist_reg_norm"] not in {"l1", "l2"}:
        raise ValueError(
            f"dist_reg_norm must be 'l1' or 'l2', got {parameters['dist_reg_norm']!r}"
        )
    min_factor = float(parameters["spatial_tau_min_factor"])
    max_factor = float(parameters["spatial_tau_max_factor"])
    if not math.isfinite(min_factor) or min_factor <= 0.0:
        raise ValueError(
            f"spatial_tau_min_factor must be finite and > 0, got {parameters['spatial_tau_min_factor']!r}"
        )
    if not math.isfinite(max_factor) or max_factor < min_factor:
        raise ValueError(
            f"spatial_tau_max_factor must be finite and >= spatial_tau_min_factor ({min_factor}), got {parameters['spatial_tau_max_factor']!r}"
        )
    parameters["spatial_tau_min_factor"] = min_factor
    parameters["spatial_tau_max_factor"] = max_factor
    if parameters["spatial_tau_spacing"] not in {"linear", "log"}:
        raise ValueError(
            f"spatial_tau_spacing must be 'linear' or 'log', got {parameters['spatial_tau_spacing']!r}"
        )
    if parameters["spatial_tau_assignment"] not in {"rank", "distance"}:
        raise ValueError(
            f"spatial_tau_assignment must be 'rank' or 'distance', got {parameters['spatial_tau_assignment']!r}"
        )
    if parameters["spatial_tau_noise_scaling"] not in {"inverse_tau", "sqrt_inverse_tau"}:
        raise ValueError(
            f"spatial_tau_noise_scaling must be 'inverse_tau' or 'sqrt_inverse_tau', got {parameters['spatial_tau_noise_scaling']!r}"
        )
    if parameters["spatial_tau_mode"] != "uniform":
        tau_val = float(parameters["tau"])
        if not math.isfinite(tau_val) or min_factor * tau_val < 1.0:
            raise ValueError(
                f"spatial_tau_min_factor * tau must be >= 1.0 when spatial_tau_mode != 'uniform', got {min_factor * tau_val!r}"
            )
    inh_strength = float(parameters["inter_timescale_inhibition_strength"])
    inh_radius = float(parameters["inter_timescale_inhibition_radius"])
    if not math.isfinite(inh_strength) or inh_strength < 0.0:
        raise ValueError(
            f"inter_timescale_inhibition_strength must be finite and >= 0, got {parameters['inter_timescale_inhibition_strength']!r}"
        )
    if not math.isfinite(inh_radius):
        raise ValueError(
            f"inter_timescale_inhibition_radius must be finite, got {parameters['inter_timescale_inhibition_radius']!r}"
        )
    parameters["inter_timescale_inhibition_strength"] = inh_strength
    parameters["inter_timescale_inhibition_radius"] = inh_radius
    if parameters["inter_timescale_inhibition_direction"] not in {
        "ventral_to_dorsal",
        "dorsal_to_ventral",
        "symmetric",
        "shuffled",
    }:
        raise ValueError(
            f"inter_timescale_inhibition_direction invalid: {parameters['inter_timescale_inhibition_direction']!r}"
        )
    if parameters["inter_timescale_inhibition_basis"] not in {
        "anchor_distance",
        "timescale",
    }:
        raise ValueError(
            f"inter_timescale_inhibition_basis invalid: {parameters['inter_timescale_inhibition_basis']!r}"
        )
    if parameters["inter_timescale_inhibition_mode"] not in {
        "fixed_kernel",
        "learned_nonneg",
    }:
        raise ValueError(
            f"inter_timescale_inhibition_mode invalid: {parameters['inter_timescale_inhibition_mode']!r}"
        )
    if inh_strength > 0.0:
        if inh_radius <= 0.0:
            raise ValueError(
                f"inter_timescale_inhibition_radius must be > 0 when strength > 0, got {inh_radius!r}"
            )
        if parameters["model_type"] != "corticallyembedded":
            raise ValueError(
                "inter_timescale_inhibition is available only for model_type=corticallyembedded"
            )
        if (
            parameters["inter_timescale_inhibition_basis"] == "timescale"
            and parameters["spatial_tau_mode"] == "uniform"
        ):
            raise ValueError(
                "inter_timescale_inhibition_basis='timescale' requires spatial_tau_mode != 'uniform' when strength > 0"
            )
    if (
        parameters.get("warm_start_checkpoint") is not None
        and bool(parameters.get("resume", False))
    ):
        raise ValueError(
            "--warm_start_checkpoint cannot be combined with --resume 1"
        )
    if (
        parameters["recurrent_mode"] == "persistent_geodesic_directional"
        and parameters["model_type"] != "corticallyembedded"
    ):
        raise ValueError(
            "recurrent_mode persistent_geodesic_directional is available only "
            "for model_type=corticallyembedded"
        )
    if (
        parameters["instruction_routing"] != "local"
        and parameters["model_type"] == "vanilla"
    ):
        raise ValueError(
            "instruction_routing global/opposite requires an embedded model "
            "(model_type=lineembedded or corticallyembedded)"
        )
    if (
        parameters["reward_gated_shift_bias"] != 0.0
        and parameters["model_type"] != "corticallyembedded"
    ):
        raise ValueError(
            "a direction-biased reward_gated_shift is available only for "
            "model_type=corticallyembedded"
        )
    if parameters["reward_gated_shift"] and parameters["model_type"] == "vanilla":
        raise ValueError("reward_gated_shift requires an embedded model")
    if parameters["model_type"] == "vanilla" and (
        parameters["conduction_velocity"] != 0.0
        or parameters["input_zone_noise_multiplier"] != 1.0
        or parameters["divisive_normalization_strength"] != 0.0
        or parameters["adaptation_strength"] != 0.0
    ):
        raise ValueError(
            "conduction delays, zone noise multipliers, divisive normalization "
            "and spike-frequency adaptation require an embedded model"
        )
    if parameters.get("goal_input_routing", "flag") != "flag":
        if parameters["task"] != "maze":
            raise ValueError(
                "goal_input_routing applies to the maze task only; route ABCD "
                "instruction channels with --instruction_routing"
            )
        if parameters["model_type"] == "vanilla":
            raise ValueError("goal_input_routing requires an embedded model")
    if parameters["model_type"] != "corticallyembedded" and (
        parameters["reward_state_reset_strength"] != 0.0
        or parameters["reward_cyclic_transport_strength"] != 0.0
    ):
        raise ValueError(
            "reward_state_reset and reward_cyclic_transport require "
            "model_type=corticallyembedded (they use the Area-25 seed distance)"
        )

    bool_parameters = [
        "changing_trial_maze",
        "dynamic_rew",
        "rew_landscape",
        "relative_rew",
        "working_memory",
        "nonlin_output",
        "force_optimal",
        "save_results",
        "use_local_init",
        "localize_loc_input",
        "localize_rew_input",
        "localize_wall_input",
        "run_final_fmri_evaluation",
        "resume",
        "resume_accept_platform_change",
        "reward_gated_shift",
    ]

    for parameter in bool_parameters:
        parameters[parameter] = bool(parameters[parameter])
    
    if (type(parameters["iters_per_action"]) != int) and (len(parameters["iters_per_action"]) == 1):
        parameters["iters_per_action"] = parameters["iters_per_action"][0]
        
    return parameters
