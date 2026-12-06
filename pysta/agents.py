
import math
import numpy as np
import pickle
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from collections.abc import Mapping
from pathlib import Path
from pysta.embedding.mpfc_embedding import load_embedding


RECURRENT_MODES = (
    "legacy",
    "persistent_geodesic",
    "persistent_geodesic_floored",
    "persistent_geodesic_lowrank_global",
    "persistent_geodesic_lowrank_global_normalized",
    "persistent_geodesic_directional",
)
PERSISTENT_RECURRENT_MODES = RECURRENT_MODES[1:]
BRANCH_NORMALIZED_RECURRENT_MODE = (
    "persistent_geodesic_lowrank_global_normalized"
)
LOWRANK_GLOBAL_RECURRENT_MODES = (
    "persistent_geodesic_lowrank_global",
    BRANCH_NORMALIZED_RECURRENT_MODE,
)
# Opt-in two-port family: a pure persistent geodesic kernel whose magnitude is
# biased along the Area-25-distance axis (positive bias favours transmission
# from Area-25-far/dorsal units toward Area-25-near/ventral units) and is then
# RMS-matched to the symmetric kernel so only direction, not total recurrent
# strength, differs from ``persistent_geodesic``.
DIRECTIONAL_RECURRENT_MODE = "persistent_geodesic_directional"
KERNEL_ONLY_PERSISTENT_RECURRENT_MODES = (
    "persistent_geodesic",
    "persistent_geodesic_floored",
    DIRECTIONAL_RECURRENT_MODE,
)
# Optional, independently switchable conveyor-belt mechanisms.  Every one of
# them is disabled by its default value, adds no parameters/buffers and
# consumes no RNG when disabled, and is omitted from the managed run identity
# at its default, so historical configurations are bit-for-bit unchanged.
SHIFT_GATE_MODES = ("reward", "navigation")
CONDUCTION_DELAY_MODES = ("geodesic", "shuffled")
NOISE_MULTIPLIER_ZONES = (
    "same_end",
    "opposite_end",
    "global",
    "gradient",
    "reversed_gradient",
)
GRADED_NOISE_MULTIPLIER_ZONES = ("gradient", "reversed_gradient")
# H1: reward-locked graded state reset (profile in normalized seed distance);
# H2: reward-clocked content-preserving cyclic transport.  Both act once per
# reward-dwell event, are content-agnostic, and are disabled at strength 0.
REWARD_STATE_RESET_PROFILES = ("area25_linear", "reversed_area25_linear")
# Maze goal/reward-landscape input routing.  "flag" keeps the legacy
# ``localize_rew_input`` behaviour; the explicit modes mirror the ABCD
# ``instruction_routing`` choices so the same routing hypothesis can be stated
# for both tasks (ABCD ignores this knob and uses the environment hook).
GOAL_INPUT_ROUTING_MODES = ("flag", "local", "global", "opposite")
_SHIFT_RECURRENT_SEED_OFFSET = 0x53484946545F5631  # "SHIFT_V1"
_CONDUCTION_SHUFFLE_SEED_OFFSET = 0x44454C41595F5631  # "DELAY_V1"
_INH_SHUFFLE_SEED_OFFSET = 0x494E4849425F5631  # "INHIB_V1"
SPATIAL_TAU_MODES = ("uniform", "forward", "reversed")
SPATIAL_TAU_MIN_FACTOR = 0.6
SPATIAL_TAU_MAX_FACTOR = 1.4
SPATIAL_TAU_SPACINGS = ("linear", "log")
SPATIAL_TAU_ASSIGNMENTS = ("rank", "distance")
SPATIAL_TAU_NOISE_SCALINGS = ("inverse_tau", "sqrt_inverse_tau")
DIST_REG_NORMS = ("l1", "l2")
INTER_TIMESCALE_INHIBITION_DIRECTIONS = (
    "ventral_to_dorsal",
    "dorsal_to_ventral",
    "symmetric",
    "shuffled",
)
INTER_TIMESCALE_INHIBITION_BASES = ("anchor_distance", "timescale")
INTER_TIMESCALE_INHIBITION_MODES = ("fixed_kernel", "learned_nonneg")

_LOWRANK_RECURRENT_SEED_OFFSET = 0x4C4F5752414E4B

#%% base agent
class BaseAgent(nn.Module):
    classname = "BaseAgent"
    label = "base"

    def __init__(self, env, rec_noise = 1e-3, ent_reg = 1e-5, greedy = False, force_optimal = False, iters_per_action = 1, tau = 1, **kwargs):
        """
        RNN agent that learns to navigate in a maze

        Parameters
        ----------
        env : MazeEnv
            Environment that the agent is going to interact with
        rec_noise : float
            Noise added to the recurrent dynamics
        ent_reg: float
            Amount of entropy regularization to add
        greedy : bool
            If True, take greedy actions, otherwise sample from the policy
        force_optimal : bool
            Only allow optimal actions. If there are multiple actions, renormalize the policy over these.
        iters_per_action : int or list of ints
            Number of RNN iterations to run for each environment iteration.
        tau : float
            timescale of the dynamics. r_{t+1} = (1-1/tau) * r_t + (1/tau) * f(r_t, x_{t+1})
        """
        
        # pytorch boilerplate
        super().__init__()

        # store some hyperparameters
        self.env = env
        self.greedy = greedy
        self.force_optimal = force_optimal
        self.iters_per_action = iters_per_action
        self.tau = tau
        self.rec_noise = rec_noise
        self.store_all_activity = False
        self.ent_reg = ent_reg
    
        # and get some from the environment
        self.Nout = self.env.output_dim # dimensionality of the policy we're learning
        self.Nin = self.env.obs_dim # dimensionality of the observations

        # instantiate parameters
        self.initialise_weights()
        
        # reset the model to its initial conditions
        self.reset()
        
        return
        
    def initialise_weights(self):
        """
        Instantiate the model parameters
        """
        raise NotImplementedError
    
    def allo_to_ego_pi(self, allo_pi):
        """
        Convert an allocentric policy to an egocentric policy by renormalizing over neighboring states
        In this version, each action is given the non-normalized probability associated with the resulting state (instead of distributing the probability mass)
        This is done to ensure that the greedy actions agree
        """
        
        ego_pi = torch.zeros(allo_pi.shape[0], self.env.num_actions) # new egocentric policy
        new_locs = self.env.neighbors[self.env.batch_inds, self.env.loc, :] # for each action, where do I end up
        for a in range(self.env.num_actions): # for each action
            new_locs_a = new_locs[:, a] # where would I end up
            ego_pi[:, a] = allo_pi[self.env.batch_inds, new_locs_a] # what is the probability of going here
        return ego_pi / ego_pi.sum(-1, keepdims = True)
        
    @property
    def name(self):
        """Generates a string representation of the agent"""
        if type(self.iters_per_action) in [int, np.int32, np.int64]:
            iter_str = f"iter{self.iters_per_action}"
        else:
            iter_str = f"iter{'-'.join([str(val) for val in self.iters_per_action])}"

        tau_str = f"tau{self.tau}"
        force_str = "opt" if self.force_optimal else "agent"
        return f"{self.classname}/{iter_str}_{tau_str}_{force_str}"

    def reset(self):
        """
        Reset the agent.
        This function sets the initial condition and empties caches storing data.
        """
        
        # no gradients for resetting environment
        with torch.no_grad():
            self.env.reset() # reset environment state

            # also initialise some lists to store data along the way
            self.store = [] # store many things at the time of each action
            # Microstep-resolution activity storage.  Keep the original three
            # positional lists for backwards compatibility:
            #   0: recurrent activity, 1: physical location,
            #   2: the environment's native time coordinate.
            # The original MazeEnv therefore continues to store ``step_num`` in the
            # third list. Environments without those planning semantics can
            # expose their own time coordinate (ABCD uses ``block_timestep``).
            self.all_acts = [[], [], []]
            self.all_acts_time_name = None
            self.all_acts_metadata = []
            
        # need gradients for setting initial z
        self.z = torch.zeros(torch.Size([self.env.batch])+self.z0.shape, device = self.z0.device) + self.z0[None, ...]
        self.r = self.phi(self.z)
        
        # instantiate loss functions
        self.acc_loss = torch.tensor(0.0, device=self.z0.device) # accuracy
        self.weight_loss = self.env.batch * self.calc_parameter_reg() # parameter regularization
        self.rate_loss = self.calc_activity_reg() # rate regularization
        self.ent_loss = torch.tensor(0.0, device=self.z0.device) # entropy regularization
        self.update_optimal_actions() # cache optimal actions
        
        return

    def _as_batch_mask(self, mask, name, device):
        """Convert an environment mask to a boolean tensor of shape ``(batch,)``."""
        mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
        if mask.ndim == 0:
            mask = mask.expand(self.env.batch)
        if tuple(mask.shape) != (self.env.batch,):
            raise ValueError(
                f"{name} must have shape ({self.env.batch},), got {tuple(mask.shape)}."
            )
        return mask

    def _policy_loss_mask(self, device=None):
        """Return the trials whose current action contributes to policy metrics/loss."""
        device = self.z0.device if device is None else device
        policy_loss_mask = getattr(self.env, "policy_loss_mask", None)
        if callable(policy_loss_mask):
            return self._as_batch_mask(
                policy_loss_mask(), "env.policy_loss_mask()", device
            )

        # Original MazeEnv fallback: execution phase and unfinished trials only.
        not_finished = self._as_batch_mask(
            ~torch.as_tensor(self.env.finished, dtype=torch.bool),
            "~env.finished",
            device,
        )
        step_num = torch.as_tensor(self.env.step_num, device=device)
        execution_phase = self._as_batch_mask(
            step_num >= 0, "env.step_num >= 0", device
        )
        return execution_phase & not_finished

    def _action_sampling_mask(self, device, dtype):
        """Return an optional per-trial mask over actions available for sampling."""
        action_sampling_mask = getattr(self.env, "action_sampling_mask", None)
        if callable(action_sampling_mask):
            mask = action_sampling_mask()
            if mask is None:
                return None
        elif getattr(self.env, "output_format", None) == "allocentric":
            # Original MazeEnv fallback: allocentric outputs denote destination states,
            # so only adjacent states may be sampled.
            mask = self.env.adjacency[
                self.env.batch_inds, self.env.loc, :
            ]
            assert mask.sum(-1).min() >= 2
        else:
            # Original egocentric policies already enumerate valid actions.
            return None

        mask = torch.as_tensor(mask, dtype=dtype, device=device)
        if mask.ndim == 1 and tuple(mask.shape) == (self.Nout,):
            mask = mask[None, :].expand(self.env.batch, -1)
        if tuple(mask.shape) != (self.env.batch, self.Nout):
            raise ValueError(
                "env.action_sampling_mask() must have shape "
                f"({self.env.batch}, {self.Nout}), got {tuple(mask.shape)}."
            )
        if not torch.isfinite(mask).all() or torch.any(mask < 0):
            raise ValueError("Action-sampling masks must be finite and non-negative.")
        return mask

    @staticmethod
    def _snapshot_value(value):
        """Copy mutable environment metadata before the environment advances again."""
        if torch.is_tensor(value):
            return value.detach().clone()
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, Mapping):
            return {
                key: BaseAgent._snapshot_value(item) for key, item in value.items()
            }
        if isinstance(value, list):
            return [BaseAgent._snapshot_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(BaseAgent._snapshot_value(item) for item in value)
        return value

    @staticmethod
    def _activity_snapshot(value):
        """Make a detached CPU snapshot suitable for long-lived analysis data."""
        if torch.is_tensor(value):
            return value.detach().cpu().numpy().copy()
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, Mapping):
            return {
                key: BaseAgent._activity_snapshot(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [BaseAgent._activity_snapshot(item) for item in value]
        if isinstance(value, tuple):
            return tuple(BaseAgent._activity_snapshot(item) for item in value)
        return value

    def _activity_time(self):
        """Return an environment-native time label without imposing Maze semantics."""
        # Preserve the exact coordinate for legacy environments. ABCD
        # deliberately has no ``step_num`` because it has no planning period;
        # its native coordinate is elapsed time within the recurrent block.
        for name in ("step_num", "block_timestep"):
            if hasattr(self.env, name):
                return name, self._activity_snapshot(getattr(self.env, name))
        return None, None

    def _record_all_activity(self, recurrent_iteration, recurrent_iterations):
        """Store one recurrent microstep plus environment-native metadata.

        ``all_acts`` retains its historical positional representation.  The
        parallel ``all_acts_metadata`` records the meaning of its third field
        and phase/task-specific state, so consumers need not reinterpret an
        ABCD block time as the original planning/execution ``step_num``.
        """
        # Old pickled agents and a few legacy analysis scripts may replace
        # ``all_acts`` directly instead of calling reset().  Initialise (or
        # realign) the new parallel metadata cache lazily in that case.
        existing_count = len(self.all_acts[0])
        if (
            not hasattr(self, "all_acts_metadata")
            or len(self.all_acts_metadata) != existing_count
        ):
            self.all_acts_metadata = [None] * existing_count
        if not hasattr(self, "all_acts_time_name"):
            self.all_acts_time_name = None

        time_name, activity_time = self._activity_time()
        self.all_acts_time_name = time_name

        activity = self._activity_snapshot(self.r)
        location = self._activity_snapshot(getattr(self.env, "loc", None))
        self.all_acts[0].append(activity)
        self.all_acts[1].append(location)
        self.all_acts[2].append(activity_time)

        # Prefer a purpose-built lightweight hook when an environment exposes
        # one, otherwise reuse its ordinary pre-transition trajectory metadata.
        metadata_hook = getattr(self.env, "activity_metadata", None)
        if not callable(metadata_hook):
            metadata_hook = getattr(self.env, "trajectory_metadata", None)
        if callable(metadata_hook):
            environment_metadata = metadata_hook()
            if environment_metadata is None:
                environment_metadata = {}
            if not isinstance(environment_metadata, Mapping):
                raise TypeError(
                    "env.activity_metadata()/trajectory_metadata() must return "
                    "a mapping or None."
                )
            metadata = self._activity_snapshot(environment_metadata)
        else:
            metadata = {}

        metadata.update(
            {
                "rnn_microstep_index": len(self.all_acts_metadata),
                "recurrent_iteration": int(recurrent_iteration),
                "recurrent_iterations": int(recurrent_iterations),
                "activity_time_name": time_name,
                "activity_time": self._activity_snapshot(activity_time),
                "location": self._activity_snapshot(location),
            }
        )
        self.all_acts_metadata.append(metadata)

    def _environment_metadata(self, hook_name):
        """Read and snapshot optional environment-specific trajectory metadata."""
        hook = getattr(self.env, hook_name, None)
        if not callable(hook):
            return {}
        metadata = hook()
        if metadata is None:
            return {}
        if not isinstance(metadata, Mapping):
            raise TypeError(f"env.{hook_name}() must return a mapping or None.")
        return {
            key: self._snapshot_value(value) for key, value in metadata.items()
        }
    
    def sample_action(self):
        """
        This function samples an action for each trial in a batch from the current policy.
        Note that 'self.action' is the action chosen by an unconstrained agent.
        'self.env_action' is the action passed to the environment and can be different if we enforce optimality.
        We distinguish between the two because e.g. accuracies are still computed from the sampled action.

        Returns
        ----------
        action : tensor
            action taken for each trial in the batch

        """
        
        with torch.no_grad():
            pi = self.pi
            sampling_mask = self._action_sampling_mask(pi.device, pi.dtype)
            active = self._policy_loss_mask(pi.device)

            if sampling_mask is not None:
                # Add jitter only to permitted actions. Rows outside the policy-loss
                # phase may legitimately expose an empty mask because their action is
                # ignored; retain the unconstrained policy for those rows so sampling
                # remains numerically defined.
                masked_pi = (pi + 1e-20) * sampling_mask
                normalizer = masked_pi.sum(-1, keepdim=True)
                valid_rows = normalizer[..., 0] > 0
                if torch.any(active & ~valid_rows):
                    raise ValueError(
                        "env.action_sampling_mask() permits no actions for an active trial."
                    )
                normalized_masked_pi = masked_pi / normalizer.clamp_min(
                    torch.finfo(pi.dtype).tiny
                )
                pi = torch.where(valid_rows[:, None], normalized_masked_pi, pi)
                
            if self.greedy: # pick the most likely action
                self.action = torch.argmax(pi, -1)
            else: # sample an action
                try:
                    self.action = torch.multinomial(pi, 1)[..., 0]
                except RuntimeError:
                    # something went wrong, so we save the current state of the agent for debugging.
                    # This may happen if the policy becomes near-deterministic, and it can often be resolved by increasing the entropy regularisation.
                    print(pi.min(), pi.max(), self.pi.min(), self.pi.max(), self.logpi.min(), self.logpi.max())
                    pickle.dump(self, open("./temp.p", "wb"))
                    raise
                
            # Outside the policy-loss phase the environment ignores the action. Start
            # from the unconstrained sample, then enforce optimality only for active rows.
            self.env_action = self.action.clone()
            teacher_rows = active
            if not callable(getattr(self.env, "policy_loss_mask", None)):
                # Exact original-task fallback: the old agent teacher-forced every row,
                # including planning/finished rows whose actions were ignored.
                teacher_rows = torch.ones_like(active)
            if self.force_optimal and torch.any(teacher_rows):
                optimal_actions = torch.as_tensor(
                    self.optimal_actions, dtype=pi.dtype, device=pi.device
                )
                if tuple(optimal_actions.shape) != tuple(pi.shape):
                    raise ValueError(
                        "env.optimal_actions() must have shape "
                        f"{tuple(pi.shape)}, got {tuple(optimal_actions.shape)}."
                    )

                opt_pis = pi[teacher_rows] * optimal_actions[teacher_rows]
                jitter = torch.rand_like(opt_pis) * 1e-20
                if sampling_mask is not None:
                    jitter = jitter * (sampling_mask[teacher_rows] > 0).to(pi.dtype)
                opt_pis = opt_pis + jitter

                if torch.any(opt_pis.sum(-1) <= 0):
                    raise ValueError("No optimal action is available for an active trial.")
                if self.greedy: # pick most likely action
                    optimal_samples = torch.argmax(opt_pis, -1)
                else: # sample an action
                    optimal_samples = torch.multinomial(opt_pis, 1)[..., 0]
                self.env_action[teacher_rows] = optimal_samples
            
        return self.action
    
    def step(self, observation):
        """
        Perform all the computations happening before the next environment update step
        This can include multiple iterations of recurrent network dynamics.

        Parameters
        ----------
        observation : tensor
            The observation at this point in time

        Returns
        ----------
        action : tensor
            action taken for each trial in the batch
        """
        
        raise NotImplementedError
    
    def calc_activity_reg(self, not_finished = None):
        """
        Compute firing rate regularization loss. 0 by default.
        """
        return 0.0
    
    def calc_parameter_reg(self):
        """
        Compute weight regularization loss. 0 by default.
        """
        return 0.0

    def update_loss(self, loss_mask=None):
        """
        Accumulate losses.
        Treat accuracy loss, rate loss, and parameter loss separately.
        Losses are only added for trials that have not finished.
        """
        
        loss_mask = (
            self._policy_loss_mask(self.pi.device)
            if loss_mask is None
            else self._as_batch_mask(loss_mask, "loss_mask", self.pi.device)
        )

        if torch.any(loss_mask):
            # policy loss (sum_{a \in opt_as} pi(a))
            optimal_actions = torch.as_tensor(
                self.optimal_actions, dtype=self.pi.dtype, device=self.pi.device
            )
            opt_probs = (self.pi * optimal_actions)[loss_mask, :].sum(-1)
            assert opt_probs.max() < 1.0 + 1e-5 # check that things are not too crazy
            self.acc_loss = self.acc_loss + (1.0 - opt_probs).sum() # turn our objective into a loss and sum across batches
            
            # entropy loss
            jitter = 1e-5 # add a little bit of jitter to avoid nans
            pi_ent = (self.pi + jitter) / (1+self.pi.shape[-1] * jitter) # make sure things are normalised
            self.ent_loss = self.ent_loss + self.ent_reg * (pi_ent*pi_ent.log())[loss_mask, :].sum() # want to maximize entropy; minimize -H = E[pi logpi]
    
        return
    
    def update_store(self, loss_mask=None, observation=None):
        """
        Update list of environment/agent states to include the current state.
        """
        
        loss_mask = (
            self._policy_loss_mask(self.action.device)
            if loss_mask is None
            else self._as_batch_mask(loss_mask, "loss_mask", self.action.device)
        )
        optimal_actions = torch.as_tensor(
            self.optimal_actions, dtype=self.pi.dtype, device=self.action.device
        )
        batch_inds = torch.arange(self.env.batch, device=self.action.device)
        corrects = optimal_actions[batch_inds, self.action].clone()
        if callable(getattr(self.env, "policy_loss_mask", None)):
            corrects[~loss_mask] = torch.nan
        else:
            # Preserve the original stored planning correctness values; only
            # already-finished trials were NaN in the original store format.
            finished = self._as_batch_mask(
                self.env.finished, "env.finished", self.action.device
            )
            corrects[finished] = torch.nan
        if observation is None:
            observation = self.env.observation().to(self.z0.device)

        record = {
            "rs": self.r.detach(), # firing rate
            "zs": self.z.detach(), # neural potential
            "action": self.action, # action generated by the agent
            "env_action": self.env_action, # action passed to the environment
            "optimal_actions": self.optimal_actions, # optimal action
            "finished": self._snapshot_value(self.env.finished), # which trials have finished
            "loss_mask": loss_mask.detach().clone(), # which actions contribute to policy loss/accuracy
            "pi": self.pi.detach(), # policy
            "xs": observation.detach(), # exact inputs used for this RNN/environment step
            "corrects": corrects, # whether actions are correct
        }

        # Keep the original task's established fields when the environment exposes them,
        # without requiring them from generic environments.
        if hasattr(self.env, "loc"):
            record["loc"] = self._snapshot_value(self.env.loc)
        if hasattr(self.env, "step_num"):
            record["step_num"] = self._snapshot_value(self.env.step_num)

        record.update(self._environment_metadata("trajectory_metadata"))
        self.store.append(record)

    def update_post_step_store(self):
        """Attach optional post-transition metadata to the most recent record."""
        if len(self.store) == 0:
            return
        self.store[-1].update(self._environment_metadata("post_step_metadata"))
        
    def update_optimal_actions(self):
        """
        Cache optimal actions
        """
        with torch.no_grad():
            self.optimal_actions = torch.as_tensor(
                self.env.optimal_actions(), dtype=self.z0.dtype, device=self.z0.device
            ) # tensor (batch, output_dim)

    def forward(self, store = False):
        """
        Run a single batch of trials

        Parameters
        ----------
        store : bool
            if true, store environment and agent states after every action
            
        Returns
        ----------
        avg_loss : tensor
            average loss across trials in a batch
        """
        
        self.reset() # reset agent
        
        while not torch.all(self.env.finished): # as long as there are some trials left to act in
            self.update_optimal_actions() # cache the optimal actions at the current location
            
            x = self.env.observation().to(self.z0.device) # observation at this point in time
            self.step(x) # update RNN state, compute policy, and sample an action
            loss_mask = self._policy_loss_mask(self.pi.device)
            self.update_loss(loss_mask) # update performance and entropy loss
            
            # now update environment and optionally store env+agent state (don't propagate gradients through this)
            with torch.no_grad():
                if store:
                    self.update_store(loss_mask, observation=x)
                self.env.step(self.env_action) # action passed to the environment (optionally restricted to be optimal)
                if store:
                    self.update_post_step_store()
        
        # loss is combined accuracy and regularization losses, normalized by the batch size
        return (self.acc_loss + self.weight_loss + self.rate_loss + self.ent_loss) / self.env.batch

    def eval(self, num_eval = 5):
        """
        Compute average loss and accuracy across a number of trials

        Parameters
        ----------
        num_eval : int
            number of batches to average over
            
        Returns
        ----------
        avg_loss : float
            average loss across trials in all batches
        avg_acc : float
            average accuracy across trials in all batches
        """
        losses, accs = [], [] # lists to concatenate across batches
        for _ in range(num_eval): # for each batch
            # simulate the trials
            loss = self.forward(store = True).detach().cpu().numpy()
            losses.append(loss) # append loss
            corrects = torch.stack([s["corrects"] for s in self.store])
            loss_masks = torch.stack([s["loss_mask"] for s in self.store]).to(
                device=corrects.device, dtype=torch.bool
            )
            corrects = corrects.masked_fill(~loss_masks, torch.nan)
            per_trial_acc = torch.nanmean(corrects, dim=0)
            accs.append(torch.nanmean(per_trial_acc).detach().cpu().item())
            
        return np.mean(losses), np.mean(accs)
            
    def plot_trial(self, filename = None, run_trial = True, trial_num = 0, values = True, vmap = None, cmap = "coolwarm"):
        """
        Plot a summary plot for a trial

        Parameters
        ----------
        filename : str
            filename to save to
        run_trial : bool
            whether to run a new trial (True) or use cached information (False)
        trial_num : int
            which trial number within the batch to plot
        values : bool
            for the reward landscape task, whether to plot a value map (True) or reward map (False)
        vmap : tensor
            optional data to plot as a heatmap for each time point
        cmap : str
            colormap to use
        """
        
        if run_trial: # optionally simulate a new trial
            self.forward(store = True)
        
        # find out which time points have not finished
        fs = 1 - np.array([store["finished"][trial_num].numpy() for store in self.store])
        T = min(np.sum(fs)+1, len(self.store)) # number of time points to plot
        fig, axs = plt.subplots(1, T, figsize = (2*T, 2))
        for t, ax in enumerate(axs): # for each time point
            data = self.store[t] # get data for this time point
            # plot a panel
            vmap_t = None if vmap is None else vmap[t] # optionally plot some useful data
            self.env.plot(loc = data["loc"][trial_num], step_num = data["step_num"], ax = ax, trial_num = trial_num, values = values, cmap = cmap, vmap = vmap_t)
        plt.tight_layout = True
        if filename is not None:
            plt.savefig(filename, bbox_inches = "tight")
        plt.close()
        
        return


#%% Vanilla RNN

class VanillaRNN(BaseAgent):
    classname = "VanillaRNN"
    label = "rnn"
    
    def __init__(self, env, Nrec = 800, W_reg = 1e-3, r_reg = 1e-3, nonlin_output = False, **kwargs):
        """
        RNN agent that learns to navigate in a maze

        Parameters
        ----------
        env : MazeEnv
            Environment that the agent is going to interact with
        Nrec : int
            Number of relu units in the RNN's hidden layer
        W_reg : float
            Regularization strength for the parameters
        r_reg : float
            Regularization strength for the hidden layer activity
        nonlin_output : bool
            If True, have an additional hidden layer in the readout. Otherwise use a linear readout from the hidden state.
        """
    
        # store some model-specific parameters
        self.Nrec = Nrec
        self.nonlin_output = nonlin_output
        self.W_reg, self.r_reg = W_reg, r_reg 
        self.phi = F.relu # use a ReLU nonlinearity
        
        # initialise BaseAgent
        super().__init__(env, **kwargs)
        
    @property
    def name(self):
        """generates a string representation of the agent"""
        nonlin_str = "nonlinout" if self.nonlin_output else "linout"
        basename = super(VanillaRNN, self).name
        return f"{basename}/N{self.Nrec}_{nonlin_str}"
    
    def initialise_weights(self):
        """
        Instantiate the learnable model parameters.
        We just initialise the parameters as iid Gaussian variables.
        """

        # RNN initial condition
        self.z0 = nn.Parameter(torch.randn(self.Nrec, 1), requires_grad=True)
        # recurrent weight matrix
        self.Wrec = nn.Parameter(torch.randn(self.Nrec, self.Nrec) / np.sqrt(self.Nrec), requires_grad=True)
        # input weight matrix
        self.Win = nn.Parameter(torch.randn(self.Nrec, self.Nin) / np.sqrt(self.Nin), requires_grad=True)
        # hidden state bias
        self.brec = nn.Parameter(torch.zeros(self.Nrec, 1), requires_grad=True)
        
        # now initialise the output function, which can be either nonlinear or linear
        if self.nonlin_output:
            # create one hidden layer between the RNN and policy

            # weights and bias to hidden output layer
            self.Wout1 = nn.Parameter(torch.randn(int(np.round(self.Nrec/2)), self.Nrec) / np.sqrt(self.Nrec), requires_grad=True)
            self.bout1 = nn.Parameter(torch.zeros(self.Wout1.shape[0], 1), requires_grad=True)

            # weights and bias to policy
            self.Wout = nn.Parameter(torch.randn(self.Nout, self.Wout1.shape[0]) / np.sqrt(self.Wout1.shape[0]), requires_grad=True)
            self.bout = nn.Parameter(torch.zeros(self.Nout, 1), requires_grad=True)

        else:
            # just a single weight and bias for a linear readout to out policy
            self.Wout = nn.Parameter(torch.randn(self.Nout, self.Nrec) / np.sqrt(self.Nrec), requires_grad=True)
            self.bout = nn.Parameter(torch.zeros(self.Nout, 1), requires_grad=True)
        
        return

    def step(self, observation):
        """
        Perform all the computations happening before the next environment update step
        This can include multiple iterations of recurrent network dynamics.

        Parameters
        ----------
        observation : tensor
            The observation at this point in time

        Returns
        ----------
        action : tensor
            action taken for each trial in the batch
        """
        
        batch = observation.shape[0] # batch size
        
        # decide how many network iterations to run for this environment iteration
        network_iters = self.iters_per_action if type(self.iters_per_action) in [int, np.int32, np.int64] else np.random.choice(self.iters_per_action)
        for iter_ in range(network_iters): # optionally several network iterations
            
            # recurrent noise
            rec_noise = torch.randn(batch, self.Nrec, 1, device = self.z0.device) * self.rec_noise
            
            # feedforward input
            ff_inp = self.Win @ observation[..., None]
            
            # recurrent input
            rec_inp =  self.Wrec @ self.r

            # update neuron potentials
            self.z = (1 - 1/self.tau) * self.z + (1/self.tau)*(rec_inp + ff_inp + self.brec + rec_noise)
            
            # compute firing rates
            self.r = self.phi(self.z) # firing rate
            
            # update rate loss for trials that have not finished
            self.rate_loss = self.rate_loss + self.calc_activity_reg(torch.where(~self.env.finished)[0])
            
            if self.store_all_activity: # optionally store activity at every RNN iteration
                self._record_all_activity(iter_, network_iters)
        
        # compute output
        if self.nonlin_output:
            rout = self.phi(self.Wout1 @ self.r + self.bout1) # pass through hidden layer
        else:
            rout = self.r # just linear readout
        self.logpi = (self.Wout @ rout + self.bout)[..., 0] # flatten for each batch (batch x actions x 1) -> (batch, actions)

        # normalize log policy
        self.logpi = self.logpi - self.logpi.logsumexp(-1, keepdims = True)
        self.pi = self.logpi.exp() # compute policy (batch, actions)
        
        # sample an action from the policy
        self.action = self.sample_action()
        
        return self.action
    
    def calc_activity_reg(self, not_finished = None):
        """
        Compute firing rate regularization loss

        Parameters
        ----------
        not_finished : bool
            trials within the batch which have not yet finished.
            if None: assume no trials are finished.

        Returns
        ----------
        reg_loss : tensor
            firing rate regularization loss. Summed across trials and neurons
        """
        
        if not_finished is None:
            reg_loss = self.r_reg * (self.r**2).sum() # magnitude of hidden state vector
        else:
            reg_loss = self.r_reg * (self.r[not_finished]**2).sum() # magnitude of hidden state vector
        return reg_loss
    
    def calc_parameter_reg(self):
        """
        Compute weight regularization loss
            
        Returns
        ----------
        reg_loss : tensor
            weight regularization loss. sum across all parameters.
        """
        
        reg_loss = self.W_reg * torch.stack([torch.square(p).sum() for p in self.parameters()]).sum() # magnitude of total weight vecto

        return reg_loss
    
# line-embedded version of VanillaRNN with optional local input/output anatomy
class LineEmbeddedRNN(VanillaRNN):
    classname = "LineEmbeddedRNN"
    label = "line_rnn"

    def __init__(
        self,
        env,
        Nrec=800,
        W_reg=1e-3,
        r_reg=1e-3,
        nonlin_output=False,
        dist_reg=1e-7,
        dist_reg_power=1.0,
        dist_reg_norm="l1",
        line_decay=0.12,
        line_init_scale=1.5,
        use_local_init=True,
        recurrent_mode="legacy",
        recurrent_kernel_floor=0.0,
        recurrent_global_rank=0,
        recurrent_global_alpha=0.0,
        recurrent_global_local_rms_ratio=0.0,
        spatial_tau_mode="uniform",
        spatial_tau_min_factor=SPATIAL_TAU_MIN_FACTOR,
        spatial_tau_max_factor=SPATIAL_TAU_MAX_FACTOR,
        spatial_tau_spacing="linear",
        spatial_tau_assignment="rank",
        spatial_tau_noise_scaling="inverse_tau",
        localize_loc_input=False,
        localize_rew_input=False,
        localize_wall_input=False,
        local_fraction=1.0 / 6.0,
        readout_mode="global",
        recurrent_direction_bias=0.0,
        reward_gated_shift=False,
        reward_gated_shift_bias=0.0,
        reward_gated_shift_gate="reward",
        conduction_velocity=0.0,
        conduction_delay_bin_microsteps=4,
        conduction_delay_mode="geodesic",
        input_zone_noise_multiplier=1.0,
        noise_multiplier_zone="same_end",
        divisive_normalization_strength=0.0,
        divisive_normalization_radius=0.29,
        adaptation_strength=0.0,
        adaptation_tau=50.0,
        inter_timescale_inhibition_strength=0.0,
        inter_timescale_inhibition_radius=0.29,
        inter_timescale_inhibition_direction="ventral_to_dorsal",
        inter_timescale_inhibition_basis="anchor_distance",
        inter_timescale_inhibition_mode="fixed_kernel",
        reward_state_reset_strength=0.0,
        reward_state_reset_profile="area25_linear",
        reward_cyclic_transport_strength=0.0,
        reward_cyclic_transport_displacement=0.5,
        reward_cyclic_transport_mode="gaussian",
        reward_cyclic_transport_slots=4,
        goal_input_routing="flag",
        **kwargs,
    ):
        # geometry-related hyperparameters
        self.dist_reg = dist_reg
        self.dist_reg_power = float(dist_reg_power)
        self.dist_reg_norm = str(dist_reg_norm)
        if not math.isfinite(self.dist_reg_power) or self.dist_reg_power <= 0.0:
            raise ValueError(
                f"dist_reg_power must be finite and > 0, got {dist_reg_power!r}"
            )
        if self.dist_reg_norm not in DIST_REG_NORMS:
            raise ValueError(
                f"dist_reg_norm must be one of {list(DIST_REG_NORMS)}, got {dist_reg_norm!r}"
            )
        self.line_decay = line_decay
        self.line_init_scale = line_init_scale
        self.use_local_init = use_local_init
        self.recurrent_mode = str(recurrent_mode)
        self.recurrent_kernel_floor = float(recurrent_kernel_floor)
        self.recurrent_global_rank = recurrent_global_rank
        self.recurrent_global_alpha = float(recurrent_global_alpha)
        self.recurrent_global_local_rms_ratio = float(
            recurrent_global_local_rms_ratio
        )
        self.spatial_tau_mode = str(spatial_tau_mode)
        self.spatial_tau_min_factor = float(spatial_tau_min_factor)
        self.spatial_tau_max_factor = float(spatial_tau_max_factor)
        self.spatial_tau_spacing = str(spatial_tau_spacing)
        self.spatial_tau_assignment = str(spatial_tau_assignment)
        self.spatial_tau_noise_scaling = str(spatial_tau_noise_scaling)
        if not math.isfinite(self.spatial_tau_min_factor) or self.spatial_tau_min_factor <= 0.0:
            raise ValueError(
                f"spatial_tau_min_factor must be finite and > 0, got {spatial_tau_min_factor!r}"
            )
        if (
            not math.isfinite(self.spatial_tau_max_factor)
            or self.spatial_tau_max_factor < self.spatial_tau_min_factor
        ):
            raise ValueError(
                f"spatial_tau_max_factor must be finite and >= spatial_tau_min_factor, got {spatial_tau_max_factor!r}"
            )
        if self.spatial_tau_spacing not in SPATIAL_TAU_SPACINGS:
            raise ValueError(
                f"spatial_tau_spacing must be one of {list(SPATIAL_TAU_SPACINGS)}, got {spatial_tau_spacing!r}"
            )
        if self.spatial_tau_assignment not in SPATIAL_TAU_ASSIGNMENTS:
            raise ValueError(
                f"spatial_tau_assignment must be one of {list(SPATIAL_TAU_ASSIGNMENTS)}, got {spatial_tau_assignment!r}"
            )
        if self.spatial_tau_noise_scaling not in SPATIAL_TAU_NOISE_SCALINGS:
            raise ValueError(
                f"spatial_tau_noise_scaling must be one of {list(SPATIAL_TAU_NOISE_SCALINGS)}, got {spatial_tau_noise_scaling!r}"
            )
        if self.spatial_tau_mode != "uniform":
            tau_val = float(kwargs.get("tau", 1))
            if not math.isfinite(tau_val) or self.spatial_tau_min_factor * tau_val < 1.0:
                raise ValueError(
                    "spatial_tau_min_factor * tau must be >= 1.0 when spatial_tau_mode != 'uniform', "
                    f"got {self.spatial_tau_min_factor * tau_val!r}"
                )
        self.recurrent_direction_bias = float(recurrent_direction_bias)
        # optional conveyor-belt mechanisms (all disabled at their defaults)
        self.reward_gated_shift = bool(reward_gated_shift)
        self.reward_gated_shift_bias = float(reward_gated_shift_bias)
        self.reward_gated_shift_gate = str(reward_gated_shift_gate)
        self.conduction_velocity = float(conduction_velocity)
        self.conduction_delay_bin_microsteps = conduction_delay_bin_microsteps
        self.conduction_delay_mode = str(conduction_delay_mode)
        self.input_zone_noise_multiplier = float(input_zone_noise_multiplier)
        self.noise_multiplier_zone = str(noise_multiplier_zone)
        self.reward_state_reset_strength = float(reward_state_reset_strength)
        self.reward_state_reset_profile = str(reward_state_reset_profile)
        self.reward_cyclic_transport_strength = float(reward_cyclic_transport_strength)
        self.reward_cyclic_transport_displacement = float(
            reward_cyclic_transport_displacement
        )
        self.reward_cyclic_transport_mode = str(reward_cyclic_transport_mode)
        self.reward_cyclic_transport_slots = reward_cyclic_transport_slots
        self.divisive_normalization_strength = float(divisive_normalization_strength)
        self.divisive_normalization_radius = float(divisive_normalization_radius)
        self.adaptation_strength = float(adaptation_strength)
        self.adaptation_tau = float(adaptation_tau)
        self.inter_timescale_inhibition_strength = float(
            inter_timescale_inhibition_strength
        )
        self.inter_timescale_inhibition_radius = float(
            inter_timescale_inhibition_radius
        )
        self.inter_timescale_inhibition_direction = str(
            inter_timescale_inhibition_direction
        )
        self.inter_timescale_inhibition_basis = str(
            inter_timescale_inhibition_basis
        )
        self.inter_timescale_inhibition_mode = str(
            inter_timescale_inhibition_mode
        )
        self._validate_optional_mechanisms()

        if self.recurrent_mode not in RECURRENT_MODES:
            raise ValueError(
                f"recurrent_mode must be one of {list(RECURRENT_MODES)}, "
                f"got {self.recurrent_mode!r}"
            )
        if self.spatial_tau_mode not in SPATIAL_TAU_MODES:
            raise ValueError(
                f"spatial_tau_mode must be one of {list(SPATIAL_TAU_MODES)}, "
                f"got {self.spatial_tau_mode!r}"
            )
        if (
            not np.isfinite(self.recurrent_kernel_floor)
            or not 0.0 <= self.recurrent_kernel_floor < 1.0
        ):
            raise ValueError(
                "recurrent_kernel_floor must be finite and in [0, 1), "
                f"got {self.recurrent_kernel_floor!r}"
            )
        if (
            self.recurrent_mode != "persistent_geodesic_floored"
            and self.recurrent_kernel_floor != 0.0
        ):
            raise ValueError(
                "recurrent_kernel_floor is only used by "
                "persistent_geodesic_floored recurrence"
            )
        is_integer_rank = (
            isinstance(self.recurrent_global_rank, (int, np.integer))
            and not isinstance(self.recurrent_global_rank, (bool, np.bool_))
        )
        if not is_integer_rank:
            raise ValueError(
                "recurrent_global_rank must be an integer, "
                f"got {self.recurrent_global_rank!r}"
            )
        self.recurrent_global_rank = int(self.recurrent_global_rank)
        if not np.isfinite(self.recurrent_global_alpha):
            raise ValueError(
                "recurrent_global_alpha must be finite, "
                f"got {self.recurrent_global_alpha!r}"
            )
        if self.recurrent_mode in LOWRANK_GLOBAL_RECURRENT_MODES:
            if not 1 <= self.recurrent_global_rank <= int(Nrec):
                raise ValueError(
                    f"{self.recurrent_mode} recurrence requires "
                    f"recurrent_global_rank in [1, Nrec], got "
                    f"{self.recurrent_global_rank!r} for Nrec={Nrec}"
                )
            if not 0.0 < self.recurrent_global_alpha < 1.0:
                raise ValueError(
                    f"{self.recurrent_mode} recurrence requires "
                    "recurrent_global_alpha in (0, 1), got "
                    f"{self.recurrent_global_alpha!r}"
                )
            if not np.isfinite(self.line_decay) or self.line_decay <= 0.0:
                raise ValueError(
                    f"{self.recurrent_mode} recurrence requires a "
                    f"positive, finite line_decay, got {self.line_decay!r}"
                )
            if not np.isfinite(self.line_init_scale) or self.line_init_scale <= 0.0:
                raise ValueError(
                    f"{self.recurrent_mode} recurrence requires a "
                    "positive, finite line_init_scale, got "
                    f"{self.line_init_scale!r}"
                )
            if self.recurrent_mode == BRANCH_NORMALIZED_RECURRENT_MODE:
                if (
                    not np.isfinite(self.recurrent_global_local_rms_ratio)
                    or self.recurrent_global_local_rms_ratio <= 0.0
                ):
                    raise ValueError(
                        f"{BRANCH_NORMALIZED_RECURRENT_MODE} recurrence requires "
                        "a positive, finite recurrent_global_local_rms_ratio, "
                        f"got {self.recurrent_global_local_rms_ratio!r}"
                    )
            elif self.recurrent_global_local_rms_ratio != 0.0:
                raise ValueError(
                    "recurrent_global_local_rms_ratio is only used by "
                    f"{BRANCH_NORMALIZED_RECURRENT_MODE} recurrence"
                )
        elif (
            self.recurrent_global_rank != 0
            or self.recurrent_global_alpha != 0.0
            or self.recurrent_global_local_rms_ratio != 0.0
        ):
            raise ValueError(
                "recurrent_global_rank, recurrent_global_alpha, and "
                "recurrent_global_local_rms_ratio are only used by the "
                "persistent-geodesic low-rank global recurrence modes"
            )
        if self.recurrent_mode in PERSISTENT_RECURRENT_MODES and not self.use_local_init:
            raise ValueError(
                f"{self.recurrent_mode} recurrence requires use_local_init=True: "
                "the fixed kernel localizes the effective recurrent matrix, "
                "while the learned latent Vrec itself remains unlocalized."
            )
        if (
            self.recurrent_mode == "persistent_geodesic_floored"
            and (not np.isfinite(self.line_decay) or self.line_decay <= 0.0)
        ):
            raise ValueError(
                "persistent_geodesic_floored recurrence requires a positive, "
                f"finite line_decay, got {self.line_decay!r}"
            )
        if (
            not np.isfinite(self.recurrent_direction_bias)
            or not -1.0 < self.recurrent_direction_bias < 1.0
        ):
            raise ValueError(
                "recurrent_direction_bias must be finite and strictly inside "
                f"(-1, 1), got {self.recurrent_direction_bias!r}"
            )
        if (
            self.recurrent_mode != DIRECTIONAL_RECURRENT_MODE
            and self.recurrent_direction_bias != 0.0
        ):
            raise ValueError(
                "recurrent_direction_bias is only used by "
                f"{DIRECTIONAL_RECURRENT_MODE} recurrence"
            )
        if (
            self.recurrent_mode == DIRECTIONAL_RECURRENT_MODE
            and (not np.isfinite(self.line_decay) or self.line_decay <= 0.0)
        ):
            raise ValueError(
                f"{DIRECTIONAL_RECURRENT_MODE} recurrence requires a positive, "
                f"finite line_decay, got {self.line_decay!r}"
            )

        # local input/ output options
        self.localize_loc_input = localize_loc_input
        self.localize_rew_input = localize_rew_input
        self.localize_wall_input = localize_wall_input
        self.local_fraction = local_fraction
        self.readout_mode = readout_mode
        self.goal_input_routing = str(goal_input_routing)
        if self.goal_input_routing not in GOAL_INPUT_ROUTING_MODES:
            raise ValueError(
                "goal_input_routing must be one of "
                f"{list(GOAL_INPUT_ROUTING_MODES)}, got {goal_input_routing!r}"
            )

        if self.readout_mode not in ["global", "same_end", "opposite_end"]:
            raise ValueError(
                f"readout_mode must be one of ['global', 'same_end', 'opposite_end'], got {self.readout_mode}"
            )

        super().__init__(
            env,
            Nrec=Nrec,
            W_reg=W_reg,
            r_reg=r_reg,
            nonlin_output=nonlin_output,
            **kwargs,
        )

    @property
    def name(self):
        # append line-embedding + local I/O details
        nonlin_str = "nonlinout" if self.nonlin_output else "linout"
        basename = super(VanillaRNN, self).name
        recurrence_str = self._recurrent_name_suffix()
        spatial_tau_str = self._spatial_tau_name_suffix()
        mechanism_str = self._mechanism_name_suffix()
        return (
            f"{basename}/N{self.Nrec}_{nonlin_str}"
            f"_line_ld{self.line_decay}_dr{self.dist_reg}"
            f"{self._dist_reg_name_suffix()}"
            f"{recurrence_str}"
            f"{spatial_tau_str}"
            f"{mechanism_str}"
            f"_lfrac{self.local_fraction}"
            f"_loc{int(self.localize_loc_input)}"
            f"_rew{int(self.localize_rew_input)}"
            f"_wall{int(self.localize_wall_input)}"
            f"{self._goal_routing_name_suffix()}"
            f"_ro{self.readout_mode}"
        )

    def _dist_reg_name_suffix(self):
        """Identify non-legacy distance regularisation power/norm without changing legacy names."""
        if float(getattr(self, "dist_reg", 0.0)) == 0.0:
            return ""
        power = float(getattr(self, "dist_reg_power", 1.0))
        norm = str(getattr(self, "dist_reg_norm", "l1"))
        parts = []
        if power != 1.0:
            parts.append(f"_drp{power}")
        if norm != "l1":
            parts.append(f"_drn{norm}")
        return "".join(parts)

    def _goal_routing_name_suffix(self):
        """Suffix for an explicit maze goal routing; empty for the legacy flag."""
        mode = getattr(self, "goal_input_routing", "flag")
        return "" if mode == "flag" else f"_goal{mode}"

    def _recurrent_name_suffix(self):
        """Identify opt-in recurrence modes without changing legacy names."""

        recurrent_mode = getattr(self, "recurrent_mode", "legacy")
        if recurrent_mode == "legacy":
            return ""
        suffix = f"_rec{recurrent_mode}"
        if recurrent_mode == "persistent_geodesic_floored":
            floor = getattr(self, "recurrent_kernel_floor", 0.0)
            suffix += f"_rkf{floor}"
        elif recurrent_mode in LOWRANK_GLOBAL_RECURRENT_MODES:
            rank = getattr(self, "recurrent_global_rank", 0)
            alpha = getattr(self, "recurrent_global_alpha", 0.0)
            suffix += f"_rgr{rank}_rga{alpha}"
            if recurrent_mode == BRANCH_NORMALIZED_RECURRENT_MODE:
                ratio = getattr(self, "recurrent_global_local_rms_ratio", 0.0)
                suffix += f"_rglr{ratio}"
        elif recurrent_mode == DIRECTIONAL_RECURRENT_MODE:
            bias = getattr(self, "recurrent_direction_bias", 0.0)
            suffix += f"_rdb{bias}"
        return suffix

    def _spatial_tau_name_suffix(self):
        """Identify the opt-in tau gradient without changing legacy names."""

        mode = getattr(self, "spatial_tau_mode", "uniform")
        if mode == "uniform":
            return ""
        suffix = f"_stau{mode}"
        min_factor = float(
            getattr(self, "spatial_tau_min_factor", SPATIAL_TAU_MIN_FACTOR)
        )
        max_factor = float(
            getattr(self, "spatial_tau_max_factor", SPATIAL_TAU_MAX_FACTOR)
        )
        spacing = str(getattr(self, "spatial_tau_spacing", "linear"))
        assignment = str(getattr(self, "spatial_tau_assignment", "rank"))
        noise_scaling = str(
            getattr(self, "spatial_tau_noise_scaling", "inverse_tau")
        )
        if min_factor != SPATIAL_TAU_MIN_FACTOR or max_factor != SPATIAL_TAU_MAX_FACTOR:
            suffix += f"_r{min_factor}-{max_factor}"
        if spacing != "linear":
            suffix += f"_{spacing}"
        if assignment != "rank":
            suffix += f"_{assignment}"
        if noise_scaling != "inverse_tau":
            suffix += f"_{noise_scaling}"
        return suffix

    # ------------------------------------------------------------------
    # optional conveyor-belt mechanisms
    # ------------------------------------------------------------------
    def _validate_optional_mechanisms(self):
        """Validate the opt-in mechanisms and derive their enabled flags."""

        bias = self.reward_gated_shift_bias
        if not np.isfinite(bias) or not -1.0 < bias < 1.0:
            raise ValueError(
                "reward_gated_shift_bias must be finite and strictly inside "
                f"(-1, 1), got {bias!r}"
            )
        if self.reward_gated_shift_gate not in SHIFT_GATE_MODES:
            raise ValueError(
                f"reward_gated_shift_gate must be one of {list(SHIFT_GATE_MODES)}, "
                f"got {self.reward_gated_shift_gate!r}"
            )
        # The master switch enables the phasic channel; the bias only sets its
        # spatial anisotropy (0 = symmetric, undirected gated kernel).
        self.reward_gated_shift_enabled = bool(self.reward_gated_shift)
        if not self.reward_gated_shift_enabled and (
            bias != 0.0 or self.reward_gated_shift_gate != "reward"
        ):
            raise ValueError(
                "reward_gated_shift_bias and reward_gated_shift_gate are only "
                "used when reward_gated_shift is enabled"
            )
        if (
            self.reward_gated_shift_enabled
            and self.recurrent_mode not in KERNEL_ONLY_PERSISTENT_RECURRENT_MODES
        ):
            raise ValueError(
                "reward_gated_shift requires a kernel-only persistent "
                f"recurrent_mode {list(KERNEL_ONLY_PERSISTENT_RECURRENT_MODES)}, "
                f"got {self.recurrent_mode!r}"
            )

        velocity = self.conduction_velocity
        if not np.isfinite(velocity) or velocity < 0.0:
            raise ValueError(
                "conduction_velocity must be finite and non-negative (0 disables "
                f"conduction delays), got {velocity!r}"
            )
        bins = self.conduction_delay_bin_microsteps
        if (
            not isinstance(bins, (int, np.integer))
            or isinstance(bins, (bool, np.bool_))
            or int(bins) < 1
        ):
            raise ValueError(
                "conduction_delay_bin_microsteps must be a positive integer, "
                f"got {bins!r}"
            )
        self.conduction_delay_bin_microsteps = int(bins)
        if self.conduction_delay_mode not in CONDUCTION_DELAY_MODES:
            raise ValueError(
                "conduction_delay_mode must be one of "
                f"{list(CONDUCTION_DELAY_MODES)}, got {self.conduction_delay_mode!r}"
            )
        self.conduction_delays_enabled = velocity > 0.0

        multiplier = self.input_zone_noise_multiplier
        if not np.isfinite(multiplier) or multiplier <= 0.0:
            raise ValueError(
                "input_zone_noise_multiplier must be finite and positive "
                f"(1 disables it), got {multiplier!r}"
            )
        if self.noise_multiplier_zone not in NOISE_MULTIPLIER_ZONES:
            raise ValueError(
                "noise_multiplier_zone must be one of "
                f"{list(NOISE_MULTIPLIER_ZONES)}, got {self.noise_multiplier_zone!r}"
            )
        self.noise_multiplier_enabled = multiplier != 1.0

        strength = self.divisive_normalization_strength
        if not np.isfinite(strength) or strength < 0.0:
            raise ValueError(
                "divisive_normalization_strength must be finite and non-negative "
                f"(0 disables it), got {strength!r}"
            )
        if not np.isfinite(self.divisive_normalization_radius):
            raise ValueError(
                "divisive_normalization_radius must be finite (<= 0 pools over "
                f"the whole sheet), got {self.divisive_normalization_radius!r}"
            )
        self.divisive_normalization_enabled = strength > 0.0

        adaptation = self.adaptation_strength
        if not np.isfinite(adaptation) or adaptation < 0.0:
            raise ValueError(
                "adaptation_strength must be finite and non-negative (0 disables "
                f"spike-frequency adaptation), got {adaptation!r}"
            )
        if not np.isfinite(self.adaptation_tau) or self.adaptation_tau < 1.0:
            raise ValueError(
                "adaptation_tau must be a finite number of microsteps >= 1, "
                f"got {self.adaptation_tau!r}"
            )
        self.adaptation_enabled = adaptation > 0.0

        inh_strength = self.inter_timescale_inhibition_strength
        if not np.isfinite(inh_strength) or inh_strength < 0.0:
            raise ValueError(
                "inter_timescale_inhibition_strength must be finite and non-negative "
                f"(0 disables inter-timescale inhibition), got {inh_strength!r}"
            )
        if not np.isfinite(self.inter_timescale_inhibition_radius):
            raise ValueError(
                "inter_timescale_inhibition_radius must be finite, "
                f"got {self.inter_timescale_inhibition_radius!r}"
            )
        if (
            self.inter_timescale_inhibition_direction
            not in INTER_TIMESCALE_INHIBITION_DIRECTIONS
        ):
            raise ValueError(
                "inter_timescale_inhibition_direction must be one of "
                f"{list(INTER_TIMESCALE_INHIBITION_DIRECTIONS)}, "
                f"got {self.inter_timescale_inhibition_direction!r}"
            )
        if (
            self.inter_timescale_inhibition_basis
            not in INTER_TIMESCALE_INHIBITION_BASES
        ):
            raise ValueError(
                "inter_timescale_inhibition_basis must be one of "
                f"{list(INTER_TIMESCALE_INHIBITION_BASES)}, "
                f"got {self.inter_timescale_inhibition_basis!r}"
            )
        if (
            self.inter_timescale_inhibition_mode
            not in INTER_TIMESCALE_INHIBITION_MODES
        ):
            raise ValueError(
                "inter_timescale_inhibition_mode must be one of "
                f"{list(INTER_TIMESCALE_INHIBITION_MODES)}, "
                f"got {self.inter_timescale_inhibition_mode!r}"
            )
        self.inter_timescale_inhibition_enabled = inh_strength > 0.0
        if self.inter_timescale_inhibition_enabled:
            if getattr(self, "classname", None) != "CorticallyEmbeddedRNN":
                raise ValueError(
                    "inter_timescale_inhibition requires model_type=corticallyembedded"
                )
            if self.inter_timescale_inhibition_radius <= 0.0:
                raise ValueError(
                    "inter_timescale_inhibition_radius must be > 0 when strength > 0, "
                    f"got {self.inter_timescale_inhibition_radius!r}"
                )
            if (
                self.inter_timescale_inhibition_basis == "timescale"
                and self.spatial_tau_mode == "uniform"
            ):
                raise ValueError(
                    "inter_timescale_inhibition_basis='timescale' requires "
                    "spatial_tau_mode != 'uniform' when strength > 0"
                )

        reset_strength = self.reward_state_reset_strength
        if not np.isfinite(reset_strength) or not 0.0 <= reset_strength <= 1.0:
            raise ValueError(
                "reward_state_reset_strength must be finite and within [0, 1] "
                f"(0 disables the reward-locked reset), got {reset_strength!r}"
            )
        if self.reward_state_reset_profile not in REWARD_STATE_RESET_PROFILES:
            raise ValueError(
                "reward_state_reset_profile must be one of "
                f"{list(REWARD_STATE_RESET_PROFILES)}, "
                f"got {self.reward_state_reset_profile!r}"
            )
        self.reward_state_reset_enabled = reset_strength > 0.0

        transport_strength = self.reward_cyclic_transport_strength
        if not np.isfinite(transport_strength) or not 0.0 <= transport_strength <= 1.0:
            raise ValueError(
                "reward_cyclic_transport_strength must be finite and within [0, 1] "
                "(0 disables the reward-clocked transport), "
                f"got {transport_strength!r}"
            )
        displacement = self.reward_cyclic_transport_displacement
        if not np.isfinite(displacement) or displacement <= 0.0:
            raise ValueError(
                "reward_cyclic_transport_displacement must be a finite positive "
                f"number of normalized geodesic units, got {displacement!r}"
            )
        self.reward_cyclic_transport_enabled = transport_strength > 0.0
        # Gaussian is the historical implementation. New companions are inert
        # when the master is off, including for old whole-object checkpoints.
        self.h2_protected_cycle_enabled = (
            self.reward_cyclic_transport_enabled
            and self.reward_cyclic_transport_mode == "protected_cycle"
        )
        if self.reward_cyclic_transport_enabled:
            if self.reward_cyclic_transport_mode not in ("gaussian", "protected_cycle"):
                raise ValueError("reward_cyclic_transport_mode must be gaussian or protected_cycle")
            if self.h2_protected_cycle_enabled:
                if transport_strength != 1.0:
                    raise ValueError("protected_cycle requires transport strength 1 (or master 0 to disable); fractional mixing is not content-preserving")
                slots = self.reward_cyclic_transport_slots
                if isinstance(slots, bool) or not isinstance(slots, (int, np.integer)) or slots < 2:
                    raise ValueError("protected_cycle slots must be an integer >= 2")
                incompatible = (
                    self.reward_state_reset_enabled or self.conduction_delays_enabled
                    or self.reward_gated_shift_enabled or self.noise_multiplier_enabled
                    or self.adaptation_enabled or self.divisive_normalization_enabled
                    or self.inter_timescale_inhibition_enabled
                    or self.spatial_tau_mode != "uniform"
                )
                if incompatible:
                    raise ValueError("protected_cycle cannot be combined with reset, delays, shift, noise profiles, adaptation, normalization, or nonuniform tau")

    def _mechanism_name_suffix(self):
        """Identify enabled opt-in mechanisms without changing legacy names."""

        parts = []
        if getattr(self, "reward_gated_shift_enabled", False):
            gate = self.reward_gated_shift_gate
            parts.append(
                f"_shift_b{self.reward_gated_shift_bias}"
                + ("" if gate == "reward" else f"_{gate}")
            )
        if getattr(self, "conduction_delays_enabled", False):
            mode = self.conduction_delay_mode
            parts.append(
                f"_cv{self.conduction_velocity}_cb{self.conduction_delay_bin_microsteps}"
                + ("" if mode == "geodesic" else f"_{mode}")
            )
        if getattr(self, "noise_multiplier_enabled", False):
            zone = self.noise_multiplier_zone
            parts.append(
                f"_pnz{self.input_zone_noise_multiplier}"
                + ("" if zone == "same_end" else f"_{zone}")
            )
        if getattr(self, "divisive_normalization_enabled", False):
            parts.append(
                f"_dvn{self.divisive_normalization_strength}"
                f"_r{self.divisive_normalization_radius}"
            )
        if getattr(self, "adaptation_enabled", False):
            parts.append(f"_sfa{self.adaptation_strength}_ta{self.adaptation_tau}")
        if getattr(self, "inter_timescale_inhibition_enabled", False):
            parts.append(
                f"_inh{self.inter_timescale_inhibition_strength}"
                f"_r{self.inter_timescale_inhibition_radius}"
                f"_{self.inter_timescale_inhibition_direction}"
                f"_{self.inter_timescale_inhibition_basis}"
                f"_{self.inter_timescale_inhibition_mode}"
            )
        if getattr(self, "reward_state_reset_enabled", False):
            profile = self.reward_state_reset_profile
            parts.append(
                f"_rsr{self.reward_state_reset_strength}"
                + ("" if profile == "area25_linear" else "_reversed")
            )
        if getattr(self, "reward_cyclic_transport_enabled", False):
            if getattr(self, "h2_protected_cycle_enabled", False):
                parts.append(f"_rct{self.reward_cyclic_transport_strength}_protected_cycle_s{self.reward_cyclic_transport_slots}")
            else:
                parts.append(
                    f"_rct{self.reward_cyclic_transport_strength}"
                    f"_d{self.reward_cyclic_transport_displacement}"
                )
        return "".join(parts)

    def _dedicated_generator(self, offset):
        """Return a generator that leaves the shared initialization RNG intact."""

        max_seed = (1 << 63) - 1
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int((int(torch.initial_seed()) + offset) % max_seed))
        return generator

    def _initialise_optional_mechanisms(self, locality):
        """Build the buffers/parameters of every enabled opt-in mechanism.

        Called at the very end of ``initialise_weights``.  Nothing here touches
        the process-wide RNG (a dedicated generator draws the shift latent),
        so every mechanism can be added to a model without changing the
        initialization of any shared parameter.
        """

        if getattr(self, "reward_gated_shift_enabled", False):
            kernel, scale = self._directional_geodesic_kernel(
                locality, bias=self.reward_gated_shift_bias
            )
            self.reward_gated_shift_kernel_rms_scale = scale
            self.register_buffer("reward_gated_shift_kernel", kernel)
            generator = self._dedicated_generator(_SHIFT_RECURRENT_SEED_OFFSET)
            latent = (
                self.line_init_scale
                * torch.randn(
                    self.Nrec,
                    self.Nrec,
                    generator=generator,
                    dtype=locality.dtype,
                )
                / np.sqrt(self.Nrec)
            )
            self.Vrec_shift = nn.Parameter(latent, requires_grad=True)
            inds = self.env.obs_inds()
            if self.reward_gated_shift_gate == "reward":
                if "reward_event" not in inds:
                    raise ValueError(
                        "reward_gated_shift_gate='reward' requires an environment "
                        "with a 'reward_event' observation group"
                    )
                channels = np.asarray(inds["reward_event"], dtype=np.int64).reshape(-1)
            else:
                phase_names = getattr(self.env, "phase_names", None)
                if "phase" not in inds or phase_names is None:
                    raise ValueError(
                        "reward_gated_shift_gate='navigation' requires an "
                        "environment with a 'phase' group and phase_names"
                    )
                phase_channels = np.asarray(inds["phase"], dtype=np.int64).reshape(-1)
                channels = phase_channels[[list(phase_names).index("NAVIGATION")]]
            self.register_buffer(
                "reward_gated_shift_gate_channels",
                torch.as_tensor(channels, dtype=torch.long),
            )

        if getattr(self, "conduction_delays_enabled", False):
            lag = torch.round(self.distance_matrix / self.conduction_velocity).to(
                torch.long
            )
            if self.conduction_delay_mode == "shuffled":
                # Same multiset of pairwise lags, same symmetry, no relation to
                # the geodesic kernel: the topography control.
                generator = self._dedicated_generator(_CONDUCTION_SHUFFLE_SEED_OFFSET)
                permutation = torch.randperm(self.Nrec, generator=generator)
                lag = lag[permutation][:, permutation]
            width = self.conduction_delay_bin_microsteps
            bin_index = torch.div(lag, width, rounding_mode="floor")
            unique_bins = torch.unique(bin_index)
            self.register_buffer("conduction_delay_bin_index", bin_index)
            self.register_buffer("conduction_delay_lags", unique_bins * width)
            self.register_buffer(
                "_conduction_delay_masks",
                torch.stack(
                    [(bin_index == value).to(locality.dtype) for value in unique_bins]
                ),
                persistent=False,
            )
            self.conduction_delay_max_lag = int((unique_bins.max() * width).item())
            self._r_history = []

        if getattr(self, "noise_multiplier_enabled", False):
            zone = self.noise_multiplier_zone
            if zone in GRADED_NOISE_MULTIPLIER_ZONES:
                # graded profile: linear in each unit's normalized geodesic
                # distance to the Area-25 seed.  ``gradient`` places the full
                # multiplier at the seed and exactly 1 at the farthest unit;
                # ``reversed_gradient`` is the mirror-image polarity control.
                try:
                    anchor_distance = self._anchor_axis_distance()
                except ValueError as error:
                    raise ValueError(
                        f"noise_multiplier_zone={zone!r} requires a cortical "
                        "embedding with fixed anatomical anchor_unit_indices.npy"
                    ) from error
                fraction = anchor_distance / anchor_distance.max()
                if zone == "gradient":
                    fraction = 1.0 - fraction
                zone_mask = fraction.to(locality.dtype)
            elif zone == "global":
                zone_mask = torch.ones(self.Nrec, dtype=locality.dtype)
            elif zone == "same_end":
                zone_mask = self.same_end_unit_mask.to(locality.dtype)
            else:
                zone_mask = self.opposite_end_unit_mask.to(locality.dtype)
            self.register_buffer(
                "recurrent_noise_scale_per_unit",
                1.0 + (self.input_zone_noise_multiplier - 1.0) * zone_mask,
            )

        if getattr(self, "divisive_normalization_enabled", False):
            radius = self.divisive_normalization_radius
            if radius > 0.0:
                pool = torch.exp(-self.distance_matrix / radius)
            else:
                pool = torch.ones_like(self.distance_matrix)
            pool = pool / pool.sum(dim=1, keepdim=True)
            self.register_buffer("divisive_pool_kernel", pool.detach().clone())

        if getattr(self, "inter_timescale_inhibition_enabled", False):
            basis = self.inter_timescale_inhibition_basis
            direction = self.inter_timescale_inhibition_direction
            if basis == "timescale":
                if not hasattr(self, "tau_per_unit"):
                    raise ValueError(
                        "inter_timescale_inhibition_basis='timescale' requires "
                        "nonuniform spatial_tau_mode (tau_per_unit buffer)"
                    )
                coord = self.tau_per_unit
            else:
                try:
                    coord = self._anchor_axis_distance()
                except ValueError as error:
                    raise ValueError(
                        "inter_timescale_inhibition requires a cortical embedding "
                        "with fixed anatomical anchor_unit_indices.npy"
                    ) from error
            off_diag = ~torch.eye(
                self.Nrec,
                dtype=torch.bool,
                device=self.distance_matrix.device,
            )
            if direction in ("ventral_to_dorsal", "shuffled"):
                mask_dir = (coord[None, :] < coord[:, None]) & off_diag
            elif direction == "dorsal_to_ventral":
                mask_dir = (coord[None, :] > coord[:, None]) & off_diag
            else:
                mask_dir = off_diag
            raw_kernel = torch.exp(
                -self.distance_matrix / self.inter_timescale_inhibition_radius
            ) * mask_dir.to(self.distance_matrix.dtype)
            row_sums = raw_kernel.sum(dim=1)
            positive_rows = row_sums > 0.0
            if not torch.any(positive_rows):
                raise ValueError(
                    "inter_timescale_inhibition kernel has no positive entries"
                )
            k_inh = (raw_kernel / row_sums[positive_rows].mean()).to(locality.dtype)
            if direction == "shuffled":
                generator = self._dedicated_generator(_INH_SHUFFLE_SEED_OFFSET)
                perm = torch.randperm(
                    self.Nrec, generator=generator, device="cpu"
                ).to(k_inh.device)
                k_inh = k_inh[perm][:, perm]
            self.register_buffer("K_inh", k_inh.detach().clone())
            if self.inter_timescale_inhibition_mode == "learned_nonneg":
                init_val = math.log(math.e - 1.0)
                self.V_inh_raw = nn.Parameter(
                    torch.full(
                        (self.Nrec, self.Nrec),
                        init_val,
                        dtype=locality.dtype,
                        device=locality.device,
                    ),
                    requires_grad=True,
                )

        reset_enabled = getattr(self, "reward_state_reset_enabled", False)
        transport_enabled = getattr(self, "reward_cyclic_transport_enabled", False)
        if reset_enabled or transport_enabled:
            inds = self.env.obs_inds()
            if "reward_event" not in inds:
                raise ValueError(
                    "reward_state_reset and reward_cyclic_transport require an "
                    "environment with a 'reward_event' observation group"
                )
            channels = np.asarray(inds["reward_event"], dtype=np.int64).reshape(-1)
            self.register_buffer(
                "reward_event_gate_channels",
                torch.as_tensor(channels, dtype=torch.long),
            )
            try:
                anchor_distance = self._anchor_axis_distance()
            except ValueError as error:
                raise ValueError(
                    "reward_state_reset and reward_cyclic_transport require a "
                    "cortical embedding with fixed anatomical "
                    "anchor_unit_indices.npy"
                ) from error
            span = anchor_distance.max() - anchor_distance.min()
            if not torch.isfinite(span) or span <= 0.0:
                raise ValueError(
                    "reward-locked mechanisms require units at distinct "
                    "normalized seed distances"
                )
        if reset_enabled:
            # H1 profile: 1 at the unit nearest the Area-25 seed, 0 at the
            # farthest unit, linear in normalized seed distance in between
            # (reversed: the mirror image).  factor_i = 1 - strength * p_i.
            fraction = (anchor_distance - anchor_distance.min()) / span
            profile = (
                1.0 - fraction
                if self.reward_state_reset_profile == "area25_linear"
                else fraction
            )
            self.register_buffer(
                "reward_state_reset_profile_per_unit", profile.to(locality.dtype)
            )
            self.register_buffer(
                "reward_state_reset_factor",
                (1.0 - self.reward_state_reset_strength * profile).to(locality.dtype),
            )
        if transport_enabled:
            if getattr(self, "h2_protected_cycle_enabled", False):
                self._initialise_h2_protected_cycle(anchor_distance)
            else:
                self.register_buffer(
                    "reward_cyclic_transport_operator",
                    self._cyclic_transport_operator(anchor_distance).to(locality.dtype),
                )

    def _initialise_h2_protected_cycle(self, anchor_distance):
        """H2-only exact cyclic access; never uses goal labels or target state.

        Equal-capacity banks (the unchanged near port, then anatomical ranks)
        impose serial memory positions.
        Bijective geodesic lane matching preserves each whole content vector,
        including at the seam. This is not the old Gaussian resampler.
        """
        from scipy.optimize import linear_sum_assignment

        slots = int(self.reward_cyclic_transport_slots)
        if self.Nrec % slots:
            raise ValueError("protected_cycle requires Nrec divisible by slots")
        width = self.Nrec // slots
        front = torch.where(self.same_end_unit_mask.bool())[0]
        if self.readout_mode != "same_end" or len(front) != width:
            raise ValueError("protected_cycle requires same_end readout and local_fraction = 1 / slots")
        inds = self.env.obs_inds()
        if not all(key in inds for key in ("instruction_location", "current_location", "phase")):
            raise ValueError("protected_cycle requires ABCD instruction/current-location/phase observations")
        if getattr(self.env, "instruction_routing", "same_end") != "opposite":
            raise ValueError("protected_cycle requires instruction_routing='opposite'")
        current = torch.as_tensor(inds["current_location"], dtype=torch.long)
        recipients = torch.any(self.mask_input[:, current] != 0, dim=1)
        if not torch.equal(recipients, self.same_end_unit_mask.bool()):
            raise ValueError("protected_cycle requires current-location input restricted to the same_end bank")
        names = tuple(self.env.phase_names)
        if not all(name in names for name in ("INSTRUCTION", "NAVIGATION", "REWARD")):
            raise ValueError("protected_cycle requires the ABCD public phase channels")

        axis = anchor_distance.detach().cpu().numpy()
        order = np.lexsort((np.arange(self.Nrec), axis))
        # The established near port is selected by distance to the *nearest*
        # seed vertex, not the mean-seed axis. Do not redefine that port.
        front_np = front.detach().cpu().numpy()
        is_front = np.isin(order, front_np)
        order = np.concatenate((order[is_front], order[~is_front]))
        banks = order.reshape(slots, width).copy()
        distance = self.distance_matrix.detach().cpu().numpy()
        for slot in range(1, slots):
            cost = distance[np.ix_(banks[slot - 1], banks[slot])].copy()
            # Every non-wrap lane must advance inward along the anatomical
            # axis, even where the fixed near port overlaps the next bank.
            cost[axis[banks[slot]][None, :] < axis[banks[slot - 1]][:, None]] = np.inf
            try:
                rows, columns = linear_sum_assignment(cost)
            except ValueError as error:
                raise ValueError("protected_cycle cannot match monotonic lanes without changing the existing input port") from error
            assert np.array_equal(rows, np.arange(width))
            banks[slot] = banks[slot, columns]
        bank_indices = torch.as_tensor(banks.copy(), dtype=torch.long)
        flat = bank_indices.reshape(-1)
        permutation = torch.empty(self.Nrec, dtype=torch.long)
        permutation[flat] = bank_indices.roll(-1, dims=0).reshape(-1)
        self.register_buffer("h2_bank_indices", bank_indices)
        self.register_buffer("h2_bank_inverse", torch.argsort(flat))
        self.register_buffer("h2_permutation", permutation)
        self.register_buffer(
            "reward_cyclic_transport_operator",
            torch.eye(self.Nrec, dtype=self.distance_matrix.dtype)[permutation],
        )
        phase_channels = torch.as_tensor(inds["phase"], dtype=torch.long)
        self.register_buffer("h2_phase_channels", phase_channels[
            torch.as_tensor([names.index(name) for name in ("INSTRUCTION", "NAVIGATION", "REWARD")])
        ])
        context = torch.zeros(self.Nin, dtype=self.distance_matrix.dtype)
        for group in ("phase", "reward_event", "execution_rule"):
            if group in inds:
                context[torch.as_tensor(inds[group], dtype=torch.long)] = 1.0
        current_mask = torch.zeros_like(context)
        current_mask[current] = 1.0
        self.register_buffer("h2_context_channel_mask", context)
        self.register_buffer("h2_current_channel_mask", current_mask)

    def h2_reader_lane_weight(self):
        """Shared within-bank reader; the dense base matrix is the loader."""
        if not getattr(self, "h2_protected_cycle_enabled", False):
            raise RuntimeError("H2 reader weights exist only for protected_cycle")
        front = self.h2_bank_indices[0]
        return self.effective_recurrent_weight().index_select(0, front).index_select(1, front)

    def h2_reader_recurrent_weight(self):
        """Full physical-coordinate reader matrix for H2 diagnostics only."""
        block = self.h2_reader_lane_weight()
        grouped = torch.block_diag(*([block] * int(self.reward_cyclic_transport_slots)))
        inverse = self.h2_bank_inverse
        return grouped.index_select(0, inverse).index_select(1, inverse)

    def _h2_prepare_read(self, observation):
        """Freeze instruction-loaded content, then hold/permute it exactly.

        Only publicly observable phase/reward channels control the operation.
        The auxiliary per-neuron memory is noiseless; rec_noise still acts on
        the loader/working reader. No working-state history bypasses the queue.
        """
        phase = observation.index_select(1, self.h2_phase_channels)
        instruction = phase[:, 0] > 0
        reading = (phase[:, 1] > 0) | (phase[:, 2] > 0)
        self.h2_memory_loaded = self.h2_memory_loaded & ~instruction
        capture = reading & ~self.h2_memory_loaded
        self.h2_memory = torch.where(capture[:, None, None], self.z, self.h2_memory)
        self.h2_memory_loaded = self.h2_memory_loaded | capture
        reward = observation.index_select(1, self.reward_event_gate_channels).sum(1) > 0
        advance = reading & reward
        self.h2_memory = torch.where(
            advance[:, None, None],
            self.h2_memory.index_select(1, self.h2_permutation),
            self.h2_memory,
        )
        self.z = torch.where(reading[:, None, None], self.h2_memory, self.z)
        self.r = self.phi(self.z)
        return reading

    def _h2_reader_drive(self, observation):
        """A tied feature basis at every bank; sensory location stays ventral."""
        banks = self.h2_bank_indices
        front = banks[0]
        rates = self.r[:, banks, :]
        recurrent = self.h2_reader_lane_weight() @ rates
        win = (self.Win * self.mask_input).index_select(0, front)
        context = win @ (observation * self.h2_context_channel_mask)[..., None]
        current = win @ (observation * self.h2_current_channel_mask)[..., None]
        # Context is global; only the reader at the existing near port sees location.
        first = torch.arange(banks.shape[0], device=observation.device) == 0
        feedforward = context[:, None] + first[None, :, None, None] * current[:, None]
        bias = self.brec.index_select(0, front).expand(banks.shape[0], -1, -1)
        inverse = self.h2_bank_inverse
        return (
            recurrent.flatten(1, 2).index_select(1, inverse),
            feedforward.flatten(1, 2).index_select(1, inverse),
            bias.flatten(0, 1).index_select(0, inverse),
        )

    def _cyclic_transport_operator(self, anchor_distance):
        """Fixed, content-agnostic advection of the state field toward the seed.

        Row ``i`` (destination) interpolates the recurrent state at the point
        ``displacement`` farther from the Area-25 seed along the geodesic: it
        weights sources ``j`` by a Gaussian (width ``displacement / 2``) in
        both the geodesic distance ``D_ij - displacement`` and the seed-distance
        offset ``(a_j - a_i) - displacement``, so the sampled point lies straight
        away from the seed.  The width is ``displacement / 3``: on the N480
        embedding that is 0.17 normalized units, about 2.4 median unit
        spacings, which resamples without aliasing while keeping roughly half
        of a narrow bump's peak per event (``displacement / 2`` keeps a third).  Destinations whose sampling point would lie beyond
        the farthest unit (``a_i + displacement > a_max``) wrap: they sample the
        ventral edge at the cyclic offset ``a_j + L - a_i``, with
        ``L = a_max - a_min``, using seed distance alone because the two sheet
        edges have no lateral correspondence.  Rows are normalized to sum to
        one, so the operator resamples (amplitude-preserving) rather than
        re-weights, contains no learned parameter, and applies the identical
        map to whatever content the network stores.
        """

        distance = self.distance_matrix.to(torch.float64)
        axis = anchor_distance.to(torch.float64)
        displacement = float(self.reward_cyclic_transport_displacement)
        cycle_length = float(axis.max() - axis.min())
        if displacement >= cycle_length:
            raise ValueError(
                "reward_cyclic_transport_displacement must be smaller than the "
                f"seed-distance extent of the sheet ({cycle_length:.4f} normalized "
                f"units), got {displacement!r}"
            )
        width = displacement / 3.0
        offset = axis[None, :] - axis[:, None]  # a_j - a_i for W[i, j]
        gaussian = lambda value: torch.exp(-(value.square()) / (2.0 * width**2))
        local = gaussian(offset - displacement) * gaussian(distance - displacement)
        wrapped = gaussian(offset + cycle_length - displacement)
        # a destination wraps when its sampling point lies beyond the farthest
        # unit; the small tolerance keeps a point that coincides with the far
        # edge (up to float32 rounding of the seed distances) on the local side
        wraps = (axis + displacement) > axis.max() + 1e-6 * cycle_length
        kernel = torch.where(wraps[:, None], wrapped, local)
        row_sums = kernel.sum(dim=1, keepdim=True)
        if not torch.all(row_sums > 0.0):
            raise ValueError("reward_cyclic_transport operator has an empty row")
        self.reward_cyclic_transport_cycle_length = cycle_length
        self.reward_cyclic_transport_width = width
        return kernel / row_sums

    def _lagged_rate(self, lag):
        """Return the firing rate ``lag`` microsteps ago (zeros before block start)."""

        index = len(self._r_history) - 1 - int(lag)
        if index < 0:
            return torch.zeros_like(self.r)
        return self._r_history[index]

    def _recurrent_drive(self, weight):
        """Apply a recurrent matrix to the (optionally delayed) firing rates."""

        if not getattr(self, "conduction_delays_enabled", False):
            return weight @ self.r
        drive = None
        for mask, lag in zip(self._conduction_delay_masks, self.conduction_delay_lags):
            term = (weight * mask) @ self._lagged_rate(int(lag))
            drive = term if drive is None else drive + term
        return drive

    def reset(self):
        super().reset()
        if getattr(self, "conduction_delays_enabled", False):
            self._r_history = [self.r]
        if getattr(self, "adaptation_enabled", False):
            # slow adaptation current starts at zero for every block
            self.adaptation = torch.zeros_like(self.z)
        if getattr(self, "h2_protected_cycle_enabled", False):
            self.h2_memory = torch.zeros_like(self.z)
            self.h2_memory_loaded = torch.zeros(self.z.shape[0], dtype=torch.bool, device=self.z.device)

    def _initialise_spatial_tau_profile(self):
        """Create the fixed per-unit tau profile for the cortical experiment.

        Units are ordered by their mean normalized geodesic distance to every
        unit in the fixed anatomical Area-25-facing seed.  Legacy settings use
        rank ordering with linear spacing over [0.6*tau, 1.4*tau]; extended
        options allow custom min/max factors, log spacing, and distance-based
        interpolation.
        """

        mode = getattr(self, "spatial_tau_mode", "uniform")
        if mode == "uniform":
            return
        if not hasattr(self, "anatomical_anchor_unit_indices"):
            raise ValueError(
                "spatial_tau_mode forward/reversed requires a cortical "
                "embedding with fixed anatomical anchor_unit_indices.npy"
            )
        if self.Nrec < 2:
            raise ValueError("spatial_tau_mode requires at least two units")
        if not np.isfinite(self.tau) or self.tau <= 0.0:
            raise ValueError(
                "spatial_tau_mode requires a positive, finite scalar tau, "
                f"got {self.tau!r}"
            )

        min_factor = float(
            getattr(self, "spatial_tau_min_factor", SPATIAL_TAU_MIN_FACTOR)
        )
        max_factor = float(
            getattr(self, "spatial_tau_max_factor", SPATIAL_TAU_MAX_FACTOR)
        )
        spacing = str(getattr(self, "spatial_tau_spacing", "linear"))
        assignment = str(getattr(self, "spatial_tau_assignment", "rank"))
        min_tau = min_factor * float(self.tau)
        max_tau = max_factor * float(self.tau)
        if min_tau < 1.0:
            raise ValueError(
                "spatial_tau_min_factor * tau must be >= 1.0 when "
                f"spatial_tau_mode != 'uniform', got {min_tau!r}"
            )
        if max_tau < min_tau:
            raise ValueError(
                "spatial_tau_max_factor must be >= spatial_tau_min_factor"
            )

        anchor_units = torch.as_tensor(
            self.anatomical_anchor_unit_indices,
            dtype=torch.long,
            device=self.distance_matrix.device,
        )
        if anchor_units.numel() == 0:
            raise ValueError("The anatomical Area-25 anchor seed is empty")
        anchor_distance = self.distance_matrix[:, anchor_units].mean(dim=1)
        dtype = self.distance_matrix.dtype
        device = self.distance_matrix.device

        if assignment == "rank":
            distance_order = torch.argsort(anchor_distance, stable=True)
            if spacing == "linear":
                ordered_tau = torch.linspace(
                    min_tau,
                    max_tau,
                    steps=self.Nrec,
                    dtype=dtype,
                    device=device,
                )
            elif spacing == "log":
                ordered_tau = torch.exp(
                    torch.linspace(
                        math.log(min_tau),
                        math.log(max_tau),
                        steps=self.Nrec,
                        dtype=dtype,
                        device=device,
                    )
                )
            else:
                raise ValueError(f"Unknown spatial_tau_spacing: {spacing!r}")
            if mode == "reversed":
                ordered_tau = ordered_tau.flip(0)
            tau_per_unit = torch.empty_like(ordered_tau)
            tau_per_unit[distance_order] = ordered_tau
        elif assignment == "distance":
            span = anchor_distance.max() - anchor_distance.min()
            if not torch.isfinite(span) or span <= 0.0:
                raise ValueError(
                    "spatial_tau_assignment='distance' requires units at "
                    "distinct normalized seed distances"
                )
            fraction = (anchor_distance - anchor_distance.min()) / span
            if mode == "reversed":
                fraction = 1.0 - fraction
            if spacing == "linear":
                tau_per_unit = min_tau + (max_tau - min_tau) * fraction
            elif spacing == "log":
                tau_per_unit = torch.exp(
                    math.log(min_tau)
                    + (math.log(max_tau) - math.log(min_tau)) * fraction
                )
            else:
                raise ValueError(f"Unknown spatial_tau_spacing: {spacing!r}")
            tau_per_unit = tau_per_unit.to(dtype=dtype, device=device)
        else:
            raise ValueError(f"Unknown spatial_tau_assignment: {assignment!r}")

        is_legacy_profile = (
            min_factor == SPATIAL_TAU_MIN_FACTOR
            and max_factor == SPATIAL_TAU_MAX_FACTOR
            and spacing == "linear"
            and assignment == "rank"
        )
        if is_legacy_profile:
            if not torch.isclose(
                tau_per_unit.mean(),
                torch.as_tensor(
                    self.tau,
                    dtype=tau_per_unit.dtype,
                    device=tau_per_unit.device,
                ),
                rtol=0.0,
                atol=8.0 * torch.finfo(tau_per_unit.dtype).eps,
            ):
                raise RuntimeError("Spatial tau profile does not preserve mean tau")
        if not torch.isfinite(tau_per_unit).all() or torch.any(tau_per_unit <= 0.0):
            raise RuntimeError(
                "Spatial tau profile must be strictly positive and finite"
            )
        self.register_buffer("tau_per_unit", tau_per_unit.detach().clone())

    def _initialise_recurrent_weights(self, locality):
        """Create the legacy weight or the persistent-kernel latent weight.

        The random draw deliberately precedes the mode branch.  Under a matched
        seed, ``persistent_geodesic`` therefore starts with an effective matrix
        exactly equal to the legacy locally initialized matrix. Persistent
        modes avoid a second application of their kernel to the learned latent
        ``Vrec``.
        """

        raw_recurrent = (
            self.line_init_scale
            * torch.randn(self.Nrec, self.Nrec)
            / np.sqrt(self.Nrec)
        )
        recurrent_mode = getattr(self, "recurrent_mode", "legacy")
        if recurrent_mode == "legacy":
            Wrec = raw_recurrent
            if self.use_local_init:
                Wrec = Wrec * locality
            self.Wrec = nn.Parameter(Wrec, requires_grad=True)
            return

        if recurrent_mode not in PERSISTENT_RECURRENT_MODES:
            raise ValueError(f"Unknown recurrent_mode: {recurrent_mode!r}")

        if recurrent_mode == "persistent_geodesic":
            # Keep the established persistent mode numerically unchanged.
            recurrent_kernel = locality.detach().clone()
            kernel_rms_scale = 1.0
        elif recurrent_mode == "persistent_geodesic_floored":
            alpha = getattr(self, "recurrent_kernel_floor", 0.0)
            if alpha == 0.0:
                # Preserve exact equality with the pure persistent kernel at
                # the boundary, without reduction-order rounding differences.
                recurrent_kernel = locality.detach().clone()
                kernel_rms_scale = 1.0
            else:
                mixed_kernel = (1.0 - alpha) * locality + alpha
                rms_scale = torch.sqrt(
                    locality.square().mean() / mixed_kernel.square().mean()
                )
                recurrent_kernel = (rms_scale * mixed_kernel).detach().clone()
                kernel_rms_scale = float(rms_scale.detach().cpu())
        elif recurrent_mode in LOWRANK_GLOBAL_RECURRENT_MODES:
            recurrent_kernel = locality.detach().clone()
            kernel_rms_scale = 1.0
        elif recurrent_mode == DIRECTIONAL_RECURRENT_MODE:
            recurrent_kernel, kernel_rms_scale = self._directional_geodesic_kernel(
                locality
            )
        else:  # pragma: no cover - guarded by constructor validation
            raise ValueError(f"Unknown recurrent_mode: {recurrent_mode!r}")

        self.recurrent_kernel_rms_scale = kernel_rms_scale
        self.register_buffer("recurrent_kernel", recurrent_kernel)
        self.Vrec = nn.Parameter(raw_recurrent, requires_grad=True)

        if recurrent_mode in LOWRANK_GLOBAL_RECURRENT_MODES:
            self._initialise_lowrank_global_branch(locality, raw_recurrent)
        if recurrent_mode == BRANCH_NORMALIZED_RECURRENT_MODE:
            self._initialise_branch_normalization()

    @staticmethod
    def _matrix_rms(matrix):
        return matrix.square().mean().sqrt()

    def _anchor_axis_distance(self):
        """Return each unit's mean normalized geodesic distance to the seed.

        This is the same ventral-to-dorsal axis used by the spatial-tau
        profile: the fixed anatomical Area-25-facing embedding seed defines
        "near".  Only the cortical model supplies that seed.
        """

        anchor_units = getattr(self, "anatomical_anchor_unit_indices", None)
        if anchor_units is None or len(anchor_units) == 0:
            raise ValueError(
                f"{DIRECTIONAL_RECURRENT_MODE} recurrence requires a cortical "
                "embedding with fixed anatomical anchor_unit_indices.npy"
            )
        anchor_units = torch.as_tensor(
            anchor_units,
            dtype=torch.long,
            device=self.distance_matrix.device,
        )
        return self.distance_matrix[:, anchor_units].mean(dim=1)

    def _directional_geodesic_kernel(self, locality, bias=None):
        """Bias the symmetric geodesic kernel along the Area-25-distance axis.

        For a connection from unit ``j`` to unit ``i`` (``W[i, j]``), the
        radial direction cosine is ``c_ij = (a_j - a_i) / D_ij``, where ``a``
        is the mean geodesic distance to the anatomical seed.  By the triangle
        inequality ``|c_ij| <= 1``; it is +1 for a connection pointing straight
        from far (dorsal) to near (ventral) and -1 for the reverse.  The kernel
        is ``exp(-D / line_decay) * (1 + bias * c)``, rescaled so its RMS equals
        the symmetric kernel's RMS.  A positive bias therefore strengthens
        dorsal-to-ventral transmission and weakens ventral-to-dorsal
        transmission by the same factor, without changing total recurrent
        strength; a negative bias is the exact polarity control, and zero
        reproduces ``persistent_geodesic`` bit-for-bit.
        """

        bias = float(self.recurrent_direction_bias if bias is None else bias)
        if bias == 0.0:
            return locality.detach().clone(), 1.0

        if hasattr(self, "recurrent_direction_cosine"):
            direction_cosine = self.recurrent_direction_cosine
        else:
            axis = self._anchor_axis_distance()
            radial = axis[None, :] - axis[:, None]
            separation = self.distance_matrix.clamp_min(
                torch.finfo(self.distance_matrix.dtype).tiny
            )
            direction_cosine = (radial / separation).clamp(-1.0, 1.0)
            direction_cosine = direction_cosine.masked_fill(
                torch.eye(self.Nrec, dtype=torch.bool, device=locality.device), 0.0
            )
            self.register_buffer(
                "recurrent_direction_cosine", direction_cosine.detach().clone()
            )
        directional = locality * (1.0 + bias * direction_cosine)
        rms_scale = torch.sqrt(
            locality.square().mean() / directional.square().mean()
        )
        kernel = (rms_scale * directional).detach().clone()
        return kernel, float(rms_scale.detach().cpu())

    def _initialise_lowrank_global_branch(self, locality, raw_recurrent):
        """Initialize a separately measurable persistent local/global split.

        The reference is the same-seed floored-kernel model at
        ``recurrent_kernel_floor == recurrent_global_alpha``.  The low-rank
        global branch is matched to that reference's realized dense floor RMS,
        and the local gain is then solved so the combined effective matrix has
        the reference's realized total RMS.  The independent factor draw uses a
        dedicated generator, so adding this branch cannot shift Win/readout or
        the subsequent training RNG stream.
        """

        alpha = self.recurrent_global_alpha
        mixed_kernel = (1.0 - alpha) * locality + alpha
        reference_scale = torch.sqrt(
            locality.square().mean() / mixed_kernel.square().mean()
        )
        reference_total = reference_scale * mixed_kernel * raw_recurrent
        reference_global = reference_scale * alpha * raw_recurrent

        # Derive a deterministic namespace-separated seed without consuming the
        # process-wide RNG used by the shared model initialization and training.
        max_seed = (1 << 63) - 1
        factor_seed = int(
            (int(torch.initial_seed()) + _LOWRANK_RECURRENT_SEED_OFFSET) % max_seed
        )
        factor_generator = torch.Generator(device="cpu")
        factor_generator.manual_seed(factor_seed)
        rank = self.recurrent_global_rank
        left_raw = torch.randn(
            self.Nrec,
            rank,
            generator=factor_generator,
            dtype=raw_recurrent.dtype,
        )
        right_raw = torch.randn(
            self.Nrec,
            rank,
            generator=factor_generator,
            dtype=raw_recurrent.dtype,
        )
        # Orthonormal columns fix the initial A/B scale gauge and give every
        # global mode equal initial singular strength before the fixed gain.
        left = torch.linalg.qr(left_raw, mode="reduced").Q
        right = torch.linalg.qr(right_raw, mode="reduced").Q
        raw_global = left @ right.T

        # Moment calculations in float64 make the two RMS constraints stable;
        # the resulting fixed gains are stored in the model's working dtype.
        local64 = (locality * raw_recurrent).to(dtype=torch.float64)
        raw_global64 = raw_global.to(dtype=torch.float64)
        target_total_rms64 = self._matrix_rms(
            reference_total.to(dtype=torch.float64)
        )
        target_global_rms64 = self._matrix_rms(
            reference_global.to(dtype=torch.float64)
        )
        raw_global_rms64 = self._matrix_rms(raw_global64)
        if not torch.isfinite(raw_global_rms64) or raw_global_rms64 <= 0:
            raise RuntimeError("Degenerate low-rank recurrent initialization.")
        global_scale64 = target_global_rms64 / raw_global_rms64
        global64 = global_scale64 * raw_global64

        local_square = local64.square().mean()
        global_square = global64.square().mean()
        cross = (local64 * global64).mean()
        discriminant = cross.square() + local_square * (
            target_total_rms64.square() - global_square
        )
        if (
            not torch.isfinite(local_square)
            or local_square <= 0
            or not torch.isfinite(discriminant)
            or discriminant < 0
        ):
            raise RuntimeError("Invalid low-rank recurrent RMS-matching solution.")
        local_scale64 = (-cross + torch.sqrt(discriminant)) / local_square
        if not torch.isfinite(local_scale64) or local_scale64 <= 0:
            raise RuntimeError("Low-rank recurrent local gain must be positive.")

        scalar_options = {
            "dtype": raw_recurrent.dtype,
            "device": raw_recurrent.device,
        }
        self.recurrent_global_factor_seed = factor_seed
        self.register_buffer(
            "recurrent_local_scale", local_scale64.to(**scalar_options)
        )
        self.register_buffer(
            "recurrent_global_scale", global_scale64.to(**scalar_options)
        )
        self.register_buffer(
            "recurrent_target_global_rms",
            target_global_rms64.to(**scalar_options),
        )
        self.register_buffer(
            "recurrent_target_total_rms",
            target_total_rms64.to(**scalar_options),
        )
        self.Vrec_global_left = nn.Parameter(left, requires_grad=True)
        self.Vrec_global_right = nn.Parameter(right, requires_grad=True)

    def _initialise_branch_normalization(self):
        """Match initial total RMS while fixing the branch RMS ratio.

        The local and global directions and the reference total RMS are reused
        from ``persistent_geodesic_lowrank_global``.  Only the branch-amplitude
        parameterization changes: both branches are RMS-normalized throughout
        learning and multiplied by one shared learned gain.
        """

        local = self._unnormalized_local_recurrent_weight()
        global_ = self._unnormalized_global_recurrent_weight()
        local_unit = self._unit_rms_matrix(local)
        global_unit = self._unit_rms_matrix(global_)
        ratio = self.recurrent_global_local_rms_ratio

        # Match the realized old two-branch total RMS under the same seed. This
        # leaves the requested 0.49 ratio as the only (sub-percent) difference
        # from that initialization and avoids matching only in expectation.
        reference_total_rms = self._matrix_rms(local + global_).detach()
        normalized_sum_rms = self._matrix_rms(
            local_unit + ratio * global_unit
        ).detach()
        initial_gain = reference_total_rms / normalized_sum_rms

        self.register_buffer(
            "recurrent_branch_normalized_reference_total_rms",
            reference_total_rms.clone(),
        )
        self.register_buffer(
            "recurrent_shared_gain_initial",
            initial_gain.detach().clone(),
        )
        self.recurrent_shared_gain = nn.Parameter(
            initial_gain.detach().clone(), requires_grad=True
        )

    @classmethod
    def _unit_rms_matrix(cls, matrix):
        """Return a differentiably unit-RMS matrix without changing direction."""

        rms = cls._matrix_rms(matrix)
        # Normal training starts far above this floor. The clamp prevents an
        # accidental zero latent matrix from producing NaNs while retaining
        # exact normalization for every nondegenerate branch.
        return matrix / rms.clamp_min(torch.finfo(matrix.dtype).tiny)

    def _unnormalized_local_recurrent_weight(self):
        return self.recurrent_local_scale * (
            self.recurrent_kernel * self.Vrec
        )

    def _unnormalized_global_recurrent_weight(self):
        return self.recurrent_global_scale * (
            self.Vrec_global_left @ self.Vrec_global_right.T
        )

    def local_recurrent_weight(self):
        """Return the new mode's persistently geodesic local contribution."""

        recurrent_mode = getattr(self, "recurrent_mode", "legacy")
        if recurrent_mode not in LOWRANK_GLOBAL_RECURRENT_MODES:
            raise RuntimeError(
                "Separate recurrent branches exist only in "
                "persistent-geodesic low-rank global modes."
            )
        local = self._unnormalized_local_recurrent_weight()
        if recurrent_mode == BRANCH_NORMALIZED_RECURRENT_MODE:
            return self.recurrent_shared_gain * self._unit_rms_matrix(local)
        return local

    def global_recurrent_weight(self):
        """Return the new mode's learned unmasked low-rank contribution."""

        recurrent_mode = getattr(self, "recurrent_mode", "legacy")
        if recurrent_mode not in LOWRANK_GLOBAL_RECURRENT_MODES:
            raise RuntimeError(
                "Separate recurrent branches exist only in "
                "persistent-geodesic low-rank global modes."
            )
        global_ = self._unnormalized_global_recurrent_weight()
        if recurrent_mode == BRANCH_NORMALIZED_RECURRENT_MODE:
            return (
                self.recurrent_shared_gain
                * self.recurrent_global_local_rms_ratio
                * self._unit_rms_matrix(global_)
            )
        return global_

    def effective_recurrent_weight(self):
        """Base recurrent matrix (H2 protected mode: instruction loader).

        All other modes use it at every step. Protected H2's execution-phase
        matrix is separately exposed by h2_reader_recurrent_weight().
        """

        recurrent_mode = getattr(self, "recurrent_mode", "legacy")
        if recurrent_mode == "legacy":
            return self.Wrec
        if recurrent_mode in KERNEL_ONLY_PERSISTENT_RECURRENT_MODES:
            return self.recurrent_kernel * self.Vrec
        if recurrent_mode in LOWRANK_GLOBAL_RECURRENT_MODES:
            return self.local_recurrent_weight() + self.global_recurrent_weight()
        raise ValueError(f"Unknown recurrent_mode: {recurrent_mode!r}")

    @property
    def Wrec_effective(self):
        """Diagnostic alias for the current effective recurrent matrix."""

        return self.effective_recurrent_weight()

    def effective_inter_timescale_inhibition_weight(self) -> torch.Tensor | None:
        """Return non-negative inhibitory coupling strength * W_inh, or None when disabled."""

        if not getattr(self, "inter_timescale_inhibition_enabled", False):
            return None
        strength = float(self.inter_timescale_inhibition_strength)
        if (
            getattr(self, "inter_timescale_inhibition_mode", "fixed_kernel")
            == "learned_nonneg"
        ):
            w_inh = self.K_inh * F.softplus(self.V_inh_raw)
        else:
            w_inh = self.K_inh
        return strength * w_inh

    def effective_net_recurrent_weight(self) -> torch.Tensor:
        """Return net recurrent coupling W_rec_eff - strength * W_inh."""

        w_rec = self.effective_recurrent_weight()
        w_inh = self.effective_inter_timescale_inhibition_weight()
        if w_inh is None:
            return w_rec
        return w_rec - w_inh

    @property
    def Wrec_local_effective(self):
        """Diagnostic alias for the structured branch in the two-branch mode."""

        return self.local_recurrent_weight()

    @property
    def Wrec_global_effective(self):
        """Diagnostic alias for the global branch in the two-branch mode."""

        return self.global_recurrent_weight()

    # helper: how many units belong to the local band
    def _local_band_size(self):
        return max(1, int(np.round(self.local_fraction * self.Nrec)))

    # helper: first k units = same_end, last k units = opposite_end
    def _make_unit_band_mask(self, mode):
        mask = torch.zeros(self.Nrec, dtype=torch.float32)
        k = self._local_band_size()

        if mode == "global":
            mask[:] = 1.0
        elif mode == "same_end":
            mask[:k] = 1.0
        elif mode == "opposite_end":
            mask[-k:] = 1.0
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return mask

    # helper: build input routing masks from env.obs_inds()
    def _build_input_masks(self):
        inds = self.env.obs_inds()
        if not isinstance(inds, Mapping):
            raise TypeError("env.obs_inds() must return a mapping of groups to indices.")

        routing_hook = getattr(self.env, "input_routing", None)
        routing_hook_name = "input_routing"
        if not callable(routing_hook):
            routing_hook = getattr(self.env, "cortical_input_routing", None)
            routing_hook_name = "cortical_input_routing"

        if callable(routing_hook):
            routing = routing_hook()
            if not isinstance(routing, Mapping):
                raise TypeError(
                    f"env.{routing_hook_name}() must return a mapping of groups to modes."
                )
            buffer_names = {group: f"mask_{group}" for group in inds}
        else:
            # Exact original MazeEnv fallback, retaining its legacy flags and
            # public buffer names for existing models and analyses.
            expected_groups = {"loc", "goal", "walls"}
            if set(inds) != expected_groups:
                raise ValueError(
                    "An environment without input_routing() or "
                    "cortical_input_routing() must expose original MazeEnv groups "
                    f"{sorted(expected_groups)}, got {sorted(inds)}."
                )
            goal_mode = getattr(self, "goal_input_routing", "flag")
            if goal_mode == "flag":
                goal_mode = "local" if self.localize_rew_input else "global"
            routing = {
                "loc": "local" if self.localize_loc_input else "global",
                "goal": goal_mode,
                "walls": "local" if self.localize_wall_input else "global",
            }
            buffer_names = {
                "loc": "mask_loc",
                "goal": "mask_rew",
                "walls": "mask_wall",
            }

        if set(routing) != set(inds):
            missing = sorted(set(inds) - set(routing))
            extra = sorted(set(routing) - set(inds))
            raise ValueError(
                "Input-routing groups must exactly match env.obs_inds(); "
                f"missing={missing}, extra={extra}."
            )

        combined_mask = torch.zeros(self.Nrec, self.Nin, dtype=torch.float32)
        covered_inputs = torch.zeros(self.Nin, dtype=torch.bool)
        input_mask_buffers = {}
        input_routing_modes = {}

        mode_aliases = {
            "local": "same_end",
            "same_end": "same_end",
            "global": "global",
            "opposite": "opposite_end",
            "opposite_end": "opposite_end",
        }
        unit_masks = {
            "same_end": self.same_end_unit_mask,
            "global": torch.ones(self.Nrec, dtype=torch.float32),
            "opposite_end": self.opposite_end_unit_mask,
        }

        for group, group_inds in inds.items():
            if not isinstance(group, str):
                raise TypeError("env.obs_inds() group names must be strings.")

            group_inds = torch.as_tensor(group_inds)
            if group_inds.ndim != 1:
                raise ValueError(
                    f"Observation indices for group '{group}' must be one-dimensional."
                )
            if group_inds.dtype not in {
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            }:
                raise TypeError(
                    f"Observation indices for group '{group}' must be integers."
                )
            group_inds = group_inds.to(dtype=torch.long)
            if group_inds.numel() != torch.unique(group_inds).numel():
                raise ValueError(
                    f"Observation group '{group}' contains duplicate indices."
                )
            if group_inds.numel() > 0 and (
                torch.any(group_inds < 0) or torch.any(group_inds >= self.Nin)
            ):
                raise ValueError(
                    f"Observation group '{group}' contains indices outside 0..{self.Nin - 1}."
                )
            if torch.any(covered_inputs[group_inds]):
                raise ValueError(
                    f"Observation group '{group}' overlaps another input group."
                )

            mode = routing[group]
            if mode not in mode_aliases:
                raise ValueError(
                    f"Unknown routing mode '{mode}' for group '{group}'; expected "
                    "'local'/'same_end', 'global', or 'opposite'/'opposite_end'."
                )
            normalized_mode = mode_aliases[mode]
            group_mask = torch.zeros(self.Nrec, self.Nin, dtype=torch.float32)
            group_mask[:, group_inds] = unit_masks[normalized_mode][:, None]

            buffer_name = buffer_names[group]
            if not buffer_name.isidentifier() or buffer_name == "mask_input":
                raise ValueError(
                    f"Observation group '{group}' cannot be registered as buffer '{buffer_name}'."
                )
            self.register_buffer(buffer_name, group_mask)
            input_mask_buffers[group] = buffer_name
            input_routing_modes[group] = normalized_mode
            combined_mask = combined_mask + group_mask
            covered_inputs[group_inds] = True

        if not torch.all(covered_inputs):
            missing_inputs = torch.where(~covered_inputs)[0].tolist()
            raise ValueError(
                "env.obs_inds() must cover every observation channel exactly once; "
                f"missing indices={missing_inputs}."
            )

        self.input_mask_buffers = input_mask_buffers
        self.input_routing_modes = input_routing_modes
        self.register_buffer("mask_input", combined_mask)

    def initialise_weights(self):
        """
        Same overall architecture as VanillaRNN, but recurrent weights are
        initialised with a distance-biased random pattern on a 1D line.
        Inputs and readout can optionally be localized.
        """

        # RNN initial condition
        self.z0 = nn.Parameter(torch.randn(self.Nrec, 1), requires_grad=True)

        # 1D line embedding: unit positions and distance matrix
        positions = torch.linspace(0.0, 1.0, steps=self.Nrec)
        D = torch.abs(positions[:, None] - positions[None, :])

        # rescale distances so the regulariser is numerically well-behaved
        D = D / D.mean().clamp(min=1e-8)

        self.register_buffer("unit_positions", positions)
        self.register_buffer("distance_matrix", D)

        # define same-end and opposite-end bands once, for reuse in input/output routing
        self.register_buffer("same_end_unit_mask", self._make_unit_band_mask("same_end"))
        self.register_buffer("opposite_end_unit_mask", self._make_unit_band_mask("opposite_end"))

        if self.readout_mode == "global":
            readout_mask = self._make_unit_band_mask("global")
        elif self.readout_mode == "same_end":
            readout_mask = self._make_unit_band_mask("same_end")
        elif self.readout_mode == "opposite_end":
            readout_mask = self._make_unit_band_mask("opposite_end")
        else:
            raise ValueError(f"Unknown readout_mode: {self.readout_mode}")

        self.register_buffer("readout_unit_mask", readout_mask)

        # Line embeddings have no anatomical Area-25 seed. This is a no-op for
        # the legacy uniform mode and gives a clear error for accidental use.
        self._initialise_spatial_tau_profile()

        # nearby units connect more strongly at init
        locality = torch.exp(-self.distance_matrix / self.line_decay)

        # signed recurrent weights: directly learned in legacy mode, or a
        # dense latent Vrec under a fixed kernel in persistent mode
        self._initialise_recurrent_weights(locality)

        # input matrix is still learnable, but routing will be controlled by masks
        self.Win = nn.Parameter(
            torch.randn(self.Nrec, self.Nin) / np.sqrt(self.Nin),
            requires_grad=True,
        )

        # hidden state bias
        self.brec = nn.Parameter(torch.zeros(self.Nrec, 1), requires_grad=True)

        # build input routing masks after Win/Nin/Nrec are known
        self._build_input_masks()

        # opt-in conveyor-belt mechanisms (no-op and RNG-free when disabled)
        self._initialise_optional_mechanisms(locality)

        # output layer stays exactly like VanillaRNN
        if self.nonlin_output:
            self.Wout1 = nn.Parameter(
                torch.randn(int(np.round(self.Nrec / 2)), self.Nrec)
                / np.sqrt(self.Nrec),
                requires_grad=True,
            )
            self.bout1 = nn.Parameter(
                torch.zeros(self.Wout1.shape[0], 1),
                requires_grad=True,
            )

            self.Wout = nn.Parameter(
                torch.randn(self.Nout, self.Wout1.shape[0])
                / np.sqrt(self.Wout1.shape[0]),
                requires_grad=True,
            )
            self.bout = nn.Parameter(torch.zeros(self.Nout, 1), requires_grad=True)

        else:
            self.Wout = nn.Parameter(
                torch.randn(self.Nout, self.Nrec) / np.sqrt(self.Nrec),
                requires_grad=True,
            )
            self.bout = nn.Parameter(torch.zeros(self.Nout, 1), requires_grad=True)

        return

    def step(self, observation):
        """
        Perform all computations before the next environment update step.
        Same as VanillaRNN, but with optional local input routing and optional local/global readout.
        """

        batch = observation.shape[0]
        protected_cycle = getattr(self, "h2_protected_cycle_enabled", False)
        if protected_cycle:
            h2_reading = self._h2_prepare_read(observation)[:, None, None]

        network_iters = (
            self.iters_per_action
            if type(self.iters_per_action) in [int, np.int32, np.int64]
            else np.random.choice(self.iters_per_action)
        )
        for iter_ in range(network_iters):
            rec_noise = torch.randn(batch, self.Nrec, 1, device=self.z0.device) * self.rec_noise
            if getattr(self, "noise_multiplier_enabled", False):
                # opt-in port-degradation gradient: same draw, zone-scaled
                rec_noise = rec_noise * self.recurrent_noise_scale_per_unit[None, :, None]

            # Apply the validated combined routing mask. Whole-object legacy
            # checkpoints created before generic routing have the three legacy
            # masks but no ``mask_input`` buffer, so retain a read-only fallback.
            obs_col = observation[..., None]  # (batch, Nin, 1)
            reset_enabled = getattr(self, "reward_state_reset_enabled", False)
            transport_enabled = (
                getattr(self, "reward_cyclic_transport_enabled", False)
                and not protected_cycle
            )
            if iter_ == 0 and (reset_enabled or transport_enabled):
                # Reward-locked events act exactly once per reward-dwell
                # environment step (the first microstep), on the state carried
                # into the dwell; the gate is the reward_event channel, so
                # navigation and instruction steps are untouched (gate = 0).
                gate = obs_col[:, self.reward_event_gate_channels, :].sum(
                    dim=1, keepdim=True
                )
                if reset_enabled:
                    # H1: z_i <- (1 - strength * profile_i) z_i
                    self.z = self.z * (
                        1.0 - gate * (1.0 - self.reward_state_reset_factor)[None, :, None]
                    )
                if transport_enabled:
                    # H2: z <- (1 - g) z + g T z with the fixed transport T
                    transported = self.reward_cyclic_transport_operator @ self.z
                    self.z = self.z + gate * self.reward_cyclic_transport_strength * (
                        transported - self.z
                    )
                self.r = self.phi(self.z)
                if getattr(self, "divisive_normalization_enabled", False):
                    pooled = self.divisive_pool_kernel @ self.r
                    self.r = self.r / (1.0 + self.divisive_normalization_strength * pooled)
                if getattr(self, "conduction_delays_enabled", False):
                    # lag 0 must see the post-event rates
                    self._r_history[-1] = self.r
            if hasattr(self, "mask_input"):
                input_mask = self.mask_input
            else:
                input_mask = self.mask_loc + self.mask_rew + self.mask_wall
            ff_inp = (self.Win * input_mask) @ obs_col

            # Deliberately resolve the effective matrix inside every microstep.
            # Besides stating the persistent-kernel contract directly, this
            # preserves the established persistent_geodesic autograd graph and
            # therefore its numerical training trajectory.  Without conduction
            # delays ``_recurrent_drive`` is literally ``W @ self.r``.
            rec_inp = self._recurrent_drive(self.effective_recurrent_weight())
            recurrent_bias = self.brec
            if protected_cycle:
                reader_rec, reader_ff, reader_bias = self._h2_reader_drive(observation)
                rec_inp = torch.where(h2_reading, reader_rec, rec_inp)
                ff_inp = torch.where(h2_reading, reader_ff, ff_inp)
                recurrent_bias = torch.where(h2_reading, reader_bias, self.brec)

            if getattr(self, "reward_gated_shift_enabled", False):
                # opt-in phasic shift channel: active only while its gate
                # channel (reward_event, or the NAVIGATION phase control) is on
                gate = obs_col[:, self.reward_gated_shift_gate_channels, :].sum(
                    dim=1, keepdim=True
                )
                rec_inp = rec_inp + gate * self._recurrent_drive(
                    self.reward_gated_shift_kernel * self.Vrec_shift
                )

            if getattr(self, "adaptation_enabled", False):
                # opt-in spike-frequency adaptation: a uniform, content-blind
                # slow subtractive current that tracks each unit's own rate,
                # folded into the recurrent drive so the established update
                # expressions below stay literal
                rec_inp = rec_inp - self.adaptation_strength * self.adaptation

            inh_weight = self.effective_inter_timescale_inhibition_weight()
            if inh_weight is not None:
                rec_inp = rec_inp - (inh_weight @ self.r)

            if getattr(self, "spatial_tau_mode", "uniform") == "uniform":
                # Preserve the literal established scalar update for every
                # existing model/configuration, including old whole objects
                # without the new attribute.
                self.z = (1 - 1 / self.tau) * self.z + (1 / self.tau) * (
                    rec_inp + ff_inp + recurrent_bias + rec_noise
                )
            else:
                inverse_tau = self.tau_per_unit.reciprocal()[None, :, None]
                if (
                    getattr(self, "spatial_tau_noise_scaling", "inverse_tau")
                    == "sqrt_inverse_tau"
                ):
                    step_noise = rec_noise * torch.sqrt(
                        self.tau_per_unit / float(self.tau)
                    )[None, :, None]
                else:
                    step_noise = rec_noise
                self.z = (1 - inverse_tau) * self.z + inverse_tau * (
                    rec_inp + ff_inp + recurrent_bias + step_noise
                )

            self.r = self.phi(self.z)
            if getattr(self, "divisive_normalization_enabled", False):
                # opt-in local capacity limit: divisive normalization by the
                # geodesic-neighbourhood mean rate
                pooled = self.divisive_pool_kernel @ self.r
                self.r = self.r / (1.0 + self.divisive_normalization_strength * pooled)
            if getattr(self, "conduction_delays_enabled", False):
                self._r_history.append(self.r)
                if len(self._r_history) > self.conduction_delay_max_lag + 1:
                    del self._r_history[0]
            if getattr(self, "adaptation_enabled", False):
                inverse_adaptation_tau = 1.0 / self.adaptation_tau
                self.adaptation = (
                    1.0 - inverse_adaptation_tau
                ) * self.adaptation + inverse_adaptation_tau * self.r

            self.rate_loss = self.rate_loss + self.calc_activity_reg(
                torch.where(~self.env.finished)[0]
            )

            if self.store_all_activity:
                self._record_all_activity(iter_, network_iters)

        # restrict which units contribute to the readout
        masked_r = self.r * self.readout_unit_mask[None, :, None]

        if self.nonlin_output:
            rout = self.phi(self.Wout1 @ masked_r + self.bout1)
        else:
            rout = masked_r

        self.logpi = (self.Wout @ rout + self.bout)[..., 0]

        self.logpi = self.logpi - self.logpi.logsumexp(-1, keepdims=True)
        self.pi = self.logpi.exp()

        self.action = self.sample_action()

        return self.action

    def _parameter_l2_base(self):
        """Return the unscaled L2 quantity for this parameterization."""

        recurrent_mode = getattr(self, "recurrent_mode", "legacy")
        if recurrent_mode == BRANCH_NORMALIZED_RECURRENT_MODE:
            # Branch normalization makes the radial scales of Vrec/A/B pure
            # coordinate gauges. Penalizing those raw scales would drive them
            # toward zero without shrinking the recurrent dynamics. Preserve
            # the legacy meaning of W_reg by penalizing Wrec_effective once,
            # while all non-recurrent parameters retain their existing L2.
            recurrent_parameter_ids = {
                id(self.Vrec),
                id(self.Vrec_global_left),
                id(self.Vrec_global_right),
                id(self.recurrent_shared_gain),
            }
            l2_terms = [
                torch.square(parameter).sum()
                for parameter in self.parameters()
                if id(parameter) not in recurrent_parameter_ids
            ]
            l2_terms.append(torch.square(self.effective_recurrent_weight()).sum())
            return torch.stack(l2_terms).sum()

        # Keep every established mode's parameter-L2 objective bitwise
        # unchanged. Persistent modes historically penalize latent Vrec.
        return torch.stack(
            [torch.square(parameter).sum() for parameter in self.parameters()]
        ).sum()

    def calc_parameter_reg(self):
        """
        Original L2 penalty + distance-weighted recurrent penalty.
        """

        recurrent_mode = getattr(self, "recurrent_mode", "legacy")
        l2_loss = self.W_reg * self._parameter_l2_base()

        if recurrent_mode == "legacy":
            recurrent_weight = self.Wrec
        else:
            recurrent_weight = self.effective_recurrent_weight()

        # distance penalty on the matrix used by recurrent dynamics
        dist_power = float(getattr(self, "dist_reg_power", 1.0))
        dist_norm = str(getattr(self, "dist_reg_norm", "l1"))
        if dist_power == 1.0:
            dist_weight = self.distance_matrix
        else:
            dist_weight = self.distance_matrix.pow(dist_power)
        if dist_norm == "l1":
            weight_term = torch.abs(recurrent_weight)
        elif dist_norm == "l2":
            weight_term = torch.square(recurrent_weight)
        else:
            raise ValueError(f"Unknown dist_reg_norm: {dist_norm!r}")

        dist_loss = self.dist_reg * (weight_term * dist_weight).sum()

        return l2_loss + dist_loss


# corticallyembedded version of LineEmbeddedRNN
class CorticallyEmbeddedRNN(LineEmbeddedRNN):
    classname = "CorticallyEmbeddedRNN"
    label = "cortical_rnn"

    def __init__(
        self,
        env,
        Nrec=800,
        W_reg=1e-3,
        r_reg=1e-3,
        nonlin_output=False,
        dist_reg=1e-7,
        dist_reg_power=1.0,
        dist_reg_norm="l1",
        line_decay=0.12,
        line_init_scale=1.5,
        use_local_init=True,
        recurrent_mode="legacy",
        recurrent_kernel_floor=0.0,
        recurrent_global_rank=0,
        recurrent_global_alpha=0.0,
        recurrent_global_local_rms_ratio=0.0,
        spatial_tau_mode="uniform",
        spatial_tau_min_factor=SPATIAL_TAU_MIN_FACTOR,
        spatial_tau_max_factor=SPATIAL_TAU_MAX_FACTOR,
        spatial_tau_spacing="linear",
        spatial_tau_assignment="rank",
        spatial_tau_noise_scaling="inverse_tau",
        localize_loc_input=False,
        localize_rew_input=False,
        localize_wall_input=False,
        local_fraction=1.0 / 6.0,
        readout_mode="global",
        embedding_name="mpfc_very_focused",
        embedding_species="human",
        embedding_seed=42,
        anchor_area_names=None,
        recurrent_direction_bias=0.0,
        reward_gated_shift=False,
        reward_gated_shift_bias=0.0,
        reward_gated_shift_gate="reward",
        conduction_velocity=0.0,
        conduction_delay_bin_microsteps=4,
        conduction_delay_mode="geodesic",
        input_zone_noise_multiplier=1.0,
        noise_multiplier_zone="same_end",
        divisive_normalization_strength=0.0,
        divisive_normalization_radius=0.29,
        adaptation_strength=0.0,
        adaptation_tau=50.0,
        inter_timescale_inhibition_strength=0.0,
        inter_timescale_inhibition_radius=0.29,
        inter_timescale_inhibition_direction="ventral_to_dorsal",
        inter_timescale_inhibition_basis="anchor_distance",
        inter_timescale_inhibition_mode="fixed_kernel",
        reward_state_reset_strength=0.0,
        reward_state_reset_profile="area25_linear",
        reward_cyclic_transport_strength=0.0,
        reward_cyclic_transport_displacement=0.5,
        reward_cyclic_transport_mode="gaussian",
        reward_cyclic_transport_slots=4,
        goal_input_routing="flag",
        **kwargs,
    ):
        self.embedding_name = embedding_name
        self.embedding_species = embedding_species
        self.embedding_seed = embedding_seed
        self.anchor_area_names = (
            ["p32", "p32pr", "d32"]
            if anchor_area_names is None
            else list(anchor_area_names)
        )

        super().__init__(
            env,
            Nrec=Nrec,
            W_reg=W_reg,
            r_reg=r_reg,
            nonlin_output=nonlin_output,
            dist_reg=dist_reg,
            dist_reg_power=dist_reg_power,
            dist_reg_norm=dist_reg_norm,
            line_decay=line_decay,
            line_init_scale=line_init_scale,
            use_local_init=use_local_init,
            recurrent_mode=recurrent_mode,
            recurrent_kernel_floor=recurrent_kernel_floor,
            recurrent_global_rank=recurrent_global_rank,
            recurrent_global_alpha=recurrent_global_alpha,
            recurrent_global_local_rms_ratio=(
                recurrent_global_local_rms_ratio
            ),
            spatial_tau_mode=spatial_tau_mode,
            spatial_tau_min_factor=spatial_tau_min_factor,
            spatial_tau_max_factor=spatial_tau_max_factor,
            spatial_tau_spacing=spatial_tau_spacing,
            spatial_tau_assignment=spatial_tau_assignment,
            spatial_tau_noise_scaling=spatial_tau_noise_scaling,
            recurrent_direction_bias=recurrent_direction_bias,
            reward_gated_shift=reward_gated_shift,
            reward_gated_shift_bias=reward_gated_shift_bias,
            reward_gated_shift_gate=reward_gated_shift_gate,
            conduction_velocity=conduction_velocity,
            conduction_delay_bin_microsteps=conduction_delay_bin_microsteps,
            conduction_delay_mode=conduction_delay_mode,
            input_zone_noise_multiplier=input_zone_noise_multiplier,
            noise_multiplier_zone=noise_multiplier_zone,
            divisive_normalization_strength=divisive_normalization_strength,
            divisive_normalization_radius=divisive_normalization_radius,
            adaptation_strength=adaptation_strength,
            adaptation_tau=adaptation_tau,
            inter_timescale_inhibition_strength=inter_timescale_inhibition_strength,
            inter_timescale_inhibition_radius=inter_timescale_inhibition_radius,
            inter_timescale_inhibition_direction=inter_timescale_inhibition_direction,
            inter_timescale_inhibition_basis=inter_timescale_inhibition_basis,
            inter_timescale_inhibition_mode=inter_timescale_inhibition_mode,
            reward_state_reset_strength=reward_state_reset_strength,
            reward_state_reset_profile=reward_state_reset_profile,
            reward_cyclic_transport_strength=reward_cyclic_transport_strength,
            reward_cyclic_transport_displacement=reward_cyclic_transport_displacement,
            reward_cyclic_transport_mode=reward_cyclic_transport_mode,
            reward_cyclic_transport_slots=reward_cyclic_transport_slots,
            goal_input_routing=goal_input_routing,
            localize_loc_input=localize_loc_input,
            localize_rew_input=localize_rew_input,
            localize_wall_input=localize_wall_input,
            local_fraction=local_fraction,
            readout_mode=readout_mode,
            **kwargs,
        )

    @property
    def name(self):
        nonlin_str = "nonlinout" if self.nonlin_output else "linout"
        basename = super(VanillaRNN, self).name
        recurrence_str = self._recurrent_name_suffix()
        spatial_tau_str = self._spatial_tau_name_suffix()
        mechanism_str = self._mechanism_name_suffix()

        # if embedding has auto anchor-unit file, name the run accordingly
        if (self._embedding_dir() / "anchor_unit_indices.npy").exists():
            anchor_str = "autoanchor"
        else:
            anchor_str = "-".join(self.anchor_area_names)

        return (
            f"{basename}/N{self.Nrec}_{nonlin_str}"
            f"_cortical_{self.embedding_name}_eseed{self.embedding_seed}"
            f"_ld{self.line_decay}_dr{self.dist_reg}"
            f"{self._dist_reg_name_suffix()}"
            f"{recurrence_str}"
            f"{spatial_tau_str}"
            f"{mechanism_str}"
            f"_lfrac{self.local_fraction}"
            f"_loc{int(self.localize_loc_input)}"
            f"_rew{int(self.localize_rew_input)}"
            f"_wall{int(self.localize_wall_input)}"
            f"{self._goal_routing_name_suffix()}"
            f"_ro{self.readout_mode}"
            f"_anchor{anchor_str}"
        )

    def _embedding_dir(self):
        repo_root = Path(__file__).resolve().parents[1]
        return (
            repo_root
            / "data"
            / "embedding"
            / "subsampled"
            / self.embedding_species
            / self.embedding_name
            / f"units={self.Nrec}_seed={self.embedding_seed}"
        )

    def _load_cortical_embedding(self):
        embedding_dir = self._embedding_dir()
        if not embedding_dir.exists():
            raise FileNotFoundError(
                f"Could not find cortical embedding at {embedding_dir}. "
                "Create it first with pysta.embedding.mpfc_embedding."
            )

        embedding = load_embedding(embedding_dir)

        D = torch.tensor(embedding["distance_matrix"], dtype=torch.float32)
        if D.shape != (self.Nrec, self.Nrec):
            raise ValueError(
                f"Embedding distance matrix has shape {tuple(D.shape)}, "
                f"expected {(self.Nrec, self.Nrec)}."
            )

        # keep distance scale numerically similar to line version
        D = D / D.mean().clamp(min=1e-8) 

        area_labels = list(embedding["area_labels"])
        sampled_indices = torch.tensor(embedding["sampled_indices"], dtype=torch.long)

        return D, area_labels, sampled_indices

    def _load_auto_anchor_unit_indices(self):
        # auto-load anchor/input zone from embedding dir if present
        anchor_path = self._embedding_dir() / "anchor_unit_indices.npy"

        if not anchor_path.exists():
            return None

        anchor_unit_indices = np.load(anchor_path).astype(np.int64).reshape(-1)
        anchor_unit_indices = np.unique(anchor_unit_indices).astype(np.int64)

        if len(anchor_unit_indices) == 0:
            raise ValueError(f"Auto anchor file is empty: {anchor_path}")

        if np.min(anchor_unit_indices) < 0 or np.max(anchor_unit_indices) >= self.Nrec:
            raise ValueError(
                f"Auto anchor indices in {anchor_path} are outside valid unit range "
                f"0..{self.Nrec - 1}."
            )

        print("\nUsing anatomical Area-25-facing anchor seed from embedding:")
        print(f"  {anchor_path}")
        print(f"  seed units: {len(anchor_unit_indices)} / {self.Nrec}")
        print(f"  seed fraction: {len(anchor_unit_indices) / float(self.Nrec):.4f}")

        return torch.tensor(anchor_unit_indices, dtype=torch.long)

    def _make_cortical_band_mask_from_anchor(self, anchor_idx):
        mask = torch.zeros(self.Nrec, dtype=torch.float32)
        k = self._local_band_size()
        nearest = torch.argsort(self.distance_matrix[anchor_idx])[:k]
        mask[nearest] = 1.0
        return mask

    def _make_cortical_band_mask_from_unit_indices(self, unit_indices):
        """Expand the anatomical anchor seed to the requested local_fraction."""
        mask = torch.zeros(self.Nrec, dtype=torch.float32)

        unit_indices = torch.as_tensor(
            unit_indices,
            dtype=torch.long,
            device=self.distance_matrix.device,
        )

        k = self._local_band_size()

        # distance of every RNN unit to the nearest anatomical anchor-seed unit
        distance_to_anchor_zone = self.distance_matrix[:, unit_indices].min(dim=1).values

        # k closest cortical units to the Area-25-facing seed zone
        nearest = torch.argsort(distance_to_anchor_zone)[:k]
        mask[nearest] = 1.0

        return mask

    def _choose_anchor_index(self, area_labels):
        candidate_inds = [i for i, area in enumerate(area_labels) if area in self.anchor_area_names]
        if len(candidate_inds) == 0:
            raise ValueError(
                f"None of anchor_area_names={self.anchor_area_names} "
                "were present in sampled area labels."
            )

        cand = torch.tensor(candidate_inds, dtype=torch.long)

        # choose centroid-most sampled unit within proxy hippocampal-facing subset
        cand_D = self.distance_matrix[cand][:, cand]
        anchor_local = torch.argmin(cand_D.mean(dim=1))

        return int(cand[anchor_local].item())

    def _choose_anchor_index_from_unit_indices(self, unit_indices):
        # representative anchor for an explicit anchor/input zone
        cand = torch.as_tensor(unit_indices, dtype=torch.long)

        if len(cand) == 1:
            return int(cand[0].item())

        cand_D = self.distance_matrix[cand][:, cand]
        anchor_local = torch.argmin(cand_D.mean(dim=1))

        return int(cand[anchor_local].item())

    def initialise_weights(self):
        """
        Same logic as LineEmbeddedRNN, but replace the 1D line geometry
        with the saved cortical MPFC embedding.
        """

        # RNN initial condition
        self.z0 = nn.Parameter(torch.randn(self.Nrec, 1), requires_grad=True)

        # load cortical embedding
        D, area_labels, sampled_indices = self._load_cortical_embedding()
        self.sampled_area_labels = area_labels

        self.register_buffer("sampled_vertex_indices", sampled_indices)
        self.register_buffer("distance_matrix", D)

        # prefer auto anchor/input zone saved inside embedding dir
        auto_anchor_unit_indices = self._load_auto_anchor_unit_indices()

        if auto_anchor_unit_indices is not None:
            anchor_idx = self._choose_anchor_index_from_unit_indices(
                auto_anchor_unit_indices
            )

            same_end_mask = self._make_cortical_band_mask_from_unit_indices(
                auto_anchor_unit_indices
            )
            print(
                "  routed local-input units: "
                f"{int(same_end_mask.sum().item())} / {self.Nrec} "
                f"(local_fraction={self.local_fraction})"
            )

            # opposite end = unit farthest on average from full input/anchor zone
            mean_distance_to_anchor_zone = self.distance_matrix[
                :, auto_anchor_unit_indices
            ].mean(dim=1)
            opposite_anchor_idx = int(torch.argmax(mean_distance_to_anchor_zone).item())

            # anatomical Area-25-facing seed supplied by the embedding
            self.anatomical_anchor_unit_indices = [
                int(x) for x in auto_anchor_unit_indices.detach().cpu().numpy()
            ]

            # actual input zone after applying local_fraction
            self.anchor_unit_indices = (
                torch.where(same_end_mask > 0)[0]
                .detach()
                .cpu()
                .tolist()
            )

        else:
            # original behaviour: define anchor by sampled parcel labels
            anchor_idx = self._choose_anchor_index(area_labels)
            opposite_anchor_idx = int(torch.argmax(self.distance_matrix[anchor_idx]).item())

            same_end_mask = self._make_cortical_band_mask_from_anchor(anchor_idx)
            self.anchor_unit_indices = None

        self.anchor_index = anchor_idx
        self.opposite_anchor_index = opposite_anchor_idx

        self.register_buffer("same_end_unit_mask", same_end_mask)
        self.register_buffer(
            "opposite_end_unit_mask",
            self._make_cortical_band_mask_from_anchor(opposite_anchor_idx),
        )

        if self.readout_mode == "global":
            readout_mask = torch.ones(self.Nrec, dtype=torch.float32)
        elif self.readout_mode == "same_end":
            readout_mask = self.same_end_unit_mask.clone()
        elif self.readout_mode == "opposite_end":
            readout_mask = self.opposite_end_unit_mask.clone()
        else:
            raise ValueError(f"Unknown readout_mode: {self.readout_mode}")

        self.register_buffer("readout_unit_mask", readout_mask)

        # Register this fixed buffer before any further parameter draws. The
        # operation consumes no RNG, so matched uniform/forward/reversed models
        # have identical parameter initialization and training RNG state.
        self._initialise_spatial_tau_profile()

        # local recurrent init on cortical geodesic distances
        locality = torch.exp(-self.distance_matrix / self.line_decay)

        self._initialise_recurrent_weights(locality)

        # input matrix is learnable; routing handled by masks
        self.Win = nn.Parameter(
            torch.randn(self.Nrec, self.Nin) / np.sqrt(self.Nin),
            requires_grad=True,
        )

        self.brec = nn.Parameter(torch.zeros(self.Nrec, 1), requires_grad=True)

        # re-use existing input routing
        self._build_input_masks()

        # opt-in conveyor-belt mechanisms (no-op and RNG-free when disabled)
        self._initialise_optional_mechanisms(locality)

        # output layer exactly as before
        if self.nonlin_output:
            self.Wout1 = nn.Parameter(
                torch.randn(int(np.round(self.Nrec / 2)), self.Nrec)
                / np.sqrt(self.Nrec),
                requires_grad=True,
            )
            self.bout1 = nn.Parameter(
                torch.zeros(self.Wout1.shape[0], 1),
                requires_grad=True,
            )

            self.Wout = nn.Parameter(
                torch.randn(self.Nout, self.Wout1.shape[0])
                / np.sqrt(self.Wout1.shape[0]),
                requires_grad=True,
            )
            self.bout = nn.Parameter(torch.zeros(self.Nout, 1), requires_grad=True)

        else:
            self.Wout = nn.Parameter(
                torch.randn(self.Nout, self.Nrec) / np.sqrt(self.Nrec),
                requires_grad=True,
            )
            self.bout = nn.Parameter(torch.zeros(self.Nout, 1), requires_grad=True)

        return

#%% Handcrafted spacetime attractor

class SpaceTimeAttractor(BaseAgent):
    classname = "SpaceTimeAttractor"
    label = "sta"
    
    def __init__(self, env, beta = 9.0, tau = 50, iters_per_action = 400, shift_time = 2.0, rec_noise = 1e-1, adj_noise = 1e-2, **kwargs):
        """
        Spacetime attractor that optimises a reward function

        Parameters
        ----------
        env : MazeEnv
            Environment that the agent is going to interact with
        beta : Float
            Temperature parameter for the reward function. Performance is somewhat sensitive to this.
            If beta is too low, the network can converge to a diffuse representation instead of a clean trajectory to the goal.
            If beta is too high, the representation can 'teleport' for long trajectories.
        tau : Float
            Time constant for the dynamics
        shift_time : Float
            Number of time constants for which a feedforward component is included in the dynamics.
        rec_noise : Float
            Magnitude of the noise added to the recurrent dynamics.
        adj_noise : Float
            Magnitude of the noise added to each element of the recurrent weights
        """
        
        # set some hyperparameters
        self.num_modules = env.max_steps+1 # Number of subspaces; current loc plus max_steps future locs
        self.num_locs = env.num_locs
        self.batch = env.batch
        self.adj_noise = adj_noise
        self.shift_time = shift_time
        
        self.Nrec = self.num_modules * self.num_locs # total number of neurons across modules
        self.beta = beta # reward function temperature parameters
        self.exact = False # perform exact inference
        
        # initialise BaseAgent
        kwargs["tau"] = tau
        kwargs["iters_per_action"] = iters_per_action
        super(SpaceTimeAttractor, self).__init__(env, **kwargs)
        self.rec_noise = rec_noise # recurrent noise to ensure robustness
    
    def phi(self, x):
        """
        We use an exponential nonlinearity.
        """
        return x.exp()
    
    def initialise_weights(self):
        """
        Instantiate the handcrafted model parameters
        """

        A = self.env.adjacency.clone() # adjacency matrix of the environment
        adj_noise = self.adj_noise # how much noise will we add
        bias = -5e-3 # bias added to the noise
        
        # instantiate recurrent weight matrices
        self.Wrec_fwd, self.Wrec_bwd = [torch.zeros(self.batch, self.Nrec, self.Nrec) for _ in range(2)]
        self.Win = torch.zeros(self.Nrec, self.Nin) # input weights
        self.Wout = torch.zeros(self.env.num_locs, self.Nrec) # inherently allocentric; can convert to egocentric subsequently
        self.Wrec_shift = torch.zeros(self.Nrec, self.Nrec) # weights for the 'shift' dynamics
        
        # set recurrent weights
        for mod1 in range(self.num_modules-1): # for each subspace
            # indices of the weight matrices corresponding to this subspace and the next
            mod1_inds, mod2_inds = [torch.arange(self.num_locs)+self.num_locs*ind for ind in [mod1, mod1+1]]
            self.Wrec_shift[mod1_inds, mod2_inds] = torch.ones(self.num_locs) # shift connections from delta+1 to delta
            for i1, ind1 in enumerate(mod1_inds):
                for i2, ind2 in enumerate(mod2_inds):
                    # weights are just the adjacency matrix plus some noise
                    self.Wrec_fwd[:, ind2, ind1] = A[:, i2, i1].clone() + (torch.rand(self.batch) - 2.0)*adj_noise + bias
                    self.Wrec_bwd[:, ind1, ind2] = A[:, i1, i2].clone() + (torch.rand(self.batch) - 2.0)*adj_noise + bias
        
        # total recurrent weights combine forward and backward connections between subspaces
        self.Wrec = self.Wrec_fwd + self.Wrec_bwd
        
        # input weights
        self.Win[:self.num_locs, :self.num_locs] = torch.eye(self.num_locs) # current loc
        self.Win[self.num_locs:, 2*self.num_locs:-2*self.num_locs] = torch.eye(self.Win.shape[0] - self.num_locs) # future reward (zero for _current_ reward)
        
        # output is just the delta=1 subspace
        self.Wout[:, self.num_locs:2*self.num_locs] = torch.eye(self.num_locs)
        
        # initial condition is uniform in space at each time
        self.z0 = torch.log(torch.ones(self.num_modules, self.num_locs) / self.num_locs)
        
        #bias is zero for this agent 
        self.brec = torch.zeros(self.Nrec, 1)
        
        return

    def calc_policy(self):
        """compute policy from firing rate"""
        self.pi = (self.Wout @ self.r.reshape(self.batch, -1, 1))[..., 0] # policy ends up being activity in second module
        if self.env.output_format == "egocentric": # optionally convert to an egocentric policy
            self.pi = self.allo_to_ego_pi(self.pi)

    def obs_to_rew_func(self, observation, flat = False):
        """This function extract the location and reward information from the inputs and puts it into the right format"""
        obs_mod = observation.reshape(self.batch, -1, self.num_locs) # batch by input type by location within module
        rew_inds = torch.cat([torch.arange(1), torch.arange(2, obs_mod.shape[1]-2)]) # indicies of the inputs corresponding to current location and future reward
        logrews = obs_mod[:, rew_inds, :] # reward function (batch, modules, locs)
        logrews[:, 0, :] *= 20.0 # strong signal to start at current location
        logrews *= self.beta # multiply by temperature parameter
        logrews -= logrews.logsumexp(axis = -1, keepdims = True) # turn into a distribution over locations and add final vector dimension 
        if flat: # flatten back into a vector instead of a matrix
            obs_mod[:, rew_inds, :] = logrews # replace reward function in observation
            return obs_mod.reshape(self.batch, -1, 1)
        else:
            return logrews[..., None]

    def step(self, observation):

        clip_minval = torch.tensor(-100) # threshold value for inhbition

        # first extract reward function from observation
        logrews = self.obs_to_rew_func(observation.clone(), flat = True) # flatten for each trial (batch, modules*locs)

        # select how many network iterations to run
        network_iters = self.iters_per_action if type(self.iters_per_action) in [int, np.int32, np.int64] else np.random.choice(self.iters_per_action)
        
        for iter_ in range(network_iters): # for each iteration

            rs = self.r.reshape(self.batch, -1, 1) # firing rate but add vector dimension
            # compute change in activity
            dzdt = (self.Win @ logrews + torch.maximum(clip_minval.exp(), self.Wrec_fwd @ rs).log() + torch.maximum(clip_minval.exp(), self.Wrec_bwd @ rs).log())

            # optionally add a 'shift component' to the dynamics for a period after each action
            if (iter_ < self.tau*self.shift_time) and (self.env.step_num > 0):
                dzdt += torch.maximum(clip_minval.exp(), self.Wrec_shift @ rs).log()
            
            # reshape update and bias
            dzdt = dzdt.reshape(self.batch, -1, self.num_locs)
            bias = self.brec.reshape(1, -1, self.num_locs)

            # sample recurrent noise
            rec_noise = torch.randn(dzdt.shape, device = self.z0.device) * self.rec_noise

            # update activity
            self.z = (1-1/self.tau) * self.z + 1/self.tau * (dzdt + rec_noise + bias)
            
            # normalize and threshold
            self.z = self.z - self.z.logsumexp(axis = -1, keepdims = True) # normalise
            self.z = torch.clip(self.z, min = clip_minval, max = 0.0) # threshold
            self.r = self.phi(self.z) # apply exponential nonlinearity to compute firing rates

            if self.store_all_activity: # optionally store activity at every RNN iteration
                self._record_all_activity(iter_, network_iters)

        #compute the policy
        self.calc_policy()
        # sample an action from the policy
        self.action = self.sample_action()
        
        return self.action
            
    def reset(self):
        """Reset the agent. This involves the BaseAgent reset and then re-initialising weights in case the environment changed"""
        super(SpaceTimeAttractor, self).reset()
        self.initialise_weights() # reinitialize weights
        
        return

    def plot_representation(self, filename = None, trial_num = 0, **kwargs):
        """
        Generate a summaruy plot for a trial

        Parameters
        ----------
        filename : str
            filename to save to
        trial_num : int
            which trial number within the batch to plot
        """

        # find out which time points have not finished
        fig, axs = plt.subplots(1, self.num_modules, figsize = (2*self.num_modules, 2))
        for t, ax in enumerate(axs): # for each time point, plot a panel
            loc = self.env.loc[trial_num] if t == 0 else torch.argmax(self.r[trial_num, t]) # predicted location at this time
            self.env.plot(loc = loc, vmap = self.r[trial_num, t, :], step_num = t, ax = ax, trial_num = trial_num,
                          cmap  = "YlOrRd", plot_optimal_actions = t<len(axs)-1, vmin = -0.1, vmax = 1.2, **kwargs)
        plt.tight_layout = True
        if filename is not None:
            plt.savefig(filename, bbox_inches = "tight")
        plt.close()
        
        return

    
#%% Successor representation agent
class SRLearner(BaseAgent):
    classname = "SRLearner"
    label = "sr"

    def __init__(self, env, gamma = 0.95, beta = 5.0, **kwargs):
        """
        Successor representation agent that navigates in a maze

        Parameters
        ----------
        env : MazeEnv
            Environment that the agent is going to interact with
        gamma : Float
            The discount factor used to compute the successor matrix
        beta : Float
            The temperature parameter used to compute the policy
        """
        
        # instantiate class and save some parameters
        self.gamma = gamma
        self.beta = beta # temperature parameter
        super(SRLearner, self).__init__(env, **kwargs)
        self.Nrec = 2*self.env.num_locs # expected occupancy of each location and expected value of each location
        
        return
    
    def phi(self, x):
        return x # no nonlinearity
    
    def reset(self):
        """Reset Baseagent then recompute successor matrix"""
        super(SRLearner, self).reset()
        adj = self.env.adjacency # (batch, to, from)
        T = adj / adj.sum(1, keepdims = True) # transition matrix
        self.M = torch.linalg.inv(torch.eye(T.shape[-1])[None, ...] - self.gamma*T) # analytically compute successor matrix
        self.r = None # no neural activity
        
        return
    
    def initialise_weights(self):
        """
        Model parameters are empty; we will compute everything analytically
        """
        self.z0 = torch.zeros(self.env.num_locs) # z is value, which we initialize to zero
        return

    def step(self, observation):
        """
        Perform one 'update step'
        For simplicity, we just multiply the average occupancy with the average reward function.
        If the reward format is 'relative', this ends up being the 'reward-to-go'.
        In the future, we could think about also using the 'occupancy-to-go' instead of just exponentially decayed occupancy.

        Parameters
        ----------
        observation : tensor
            The observation at this point in time

        Returns
        ----------
        action : tensor
            action taken for each trial in the batch
        """

        rew_func = observation.reshape(self.env.batch, -1, self.env.num_locs)[:, 1:-2, :].clone() # reward function (batch, steps, locs)

        # compute average reward
        mean_rew = rew_func[:, 1:, :].mean(1, keepdims = True) # ignore reward at current time
        
        # compute value function
        self.values = (mean_rew @ self.M)[:, 0, :] # (batch, locs)
        self.z = self.values # neural potential is just the value function
        exp_occ = self.M[self.env.batch_inds, :, self.env.loc] # expected occupancy
        # 'neural activity' is values and occupancy. This is not used for any computation, but may be interesting for decoding analyses.
        self.r = torch.cat([self.values, exp_occ], 1)[..., None]
        
        # compute policy
        self.pi = (self.beta * self.values).exp() # allocentric policy
        self.pi /= self.pi.sum(-1, keepdims = True) # normalize
        
        if self.env.output_format == "egocentric":
            self.pi = self.allo_to_ego_pi(self.pi) # optionally convert to egocentric policy

        self.action = self.sample_action() # sample an action from the policy
        
        return self.action
    
    def plot_trial_values(self, filename = None, run_trial = True, trial_num = 0, cmap = "coolwarm"):
        """Function for plotting the value function for a trial"""
        
        if run_trial: # optionally simulate a new trial
            self.forward(store = True)
        vmap = [s["zs"][trial_num].flatten() for s in self.store]
            
        self.plot_trial(filename = filename, run_trial = False, trial_num = trial_num, vmap = vmap, cmap = cmap)

#%% TD learning agent

class TDLearner(BaseAgent):
    classname = "TDLearner"
    label = "td"

    def __init__(self, env, beta = 5.0, tau = 20, **kwargs):
        """
        Temporal difference learner that navigates in a maze

        Parameters
        ----------
        env : MazeEnv
            Environment that the agent is going to interact with
        beta : Float
            The temperature parameter used to compute a policy
        tau : Float
            The inverse of the learning rate
        """
        
        # instantiate super class
        self.beta = beta # temperature parameter
        kwargs["tau"] = tau
        super(TDLearner, self).__init__(env, **kwargs)
        
        return
    
    def phi(self, x):
        return x # no nonlinearity
    
    def reset(self):
        """Reset BaseAgent and store initial location"""
        super(TDLearner, self).reset()
        self.prev_loc = self.env.loc
        self.prev_not_finished = torch.ones(self.env.num_locs)
        return
    
    def initialise_weights(self):
        """
        Model parameters are the values
        """
        self.values = torch.zeros(self.env.num_locs)+1.0 # optimistic value initialisation
        self.z0 = self.values.clone() # our firing rates will also be the values
        return
    
    def run_td_update(self):
        """Run a TD update on the value function"""
        
        new_rew = self.env.latest_rew # the reward we just got
        prev_V = self.values[self.prev_loc] # value of previous location
        new_V = self.values[self.env.loc] * (~self.env.finished).to(float) # value of new location (no more value for finished trials)
        
        self.td_error = (new_rew + new_V - prev_V) * self.prev_not_finished  # TD error (set to zero for finished episodes)
        
        # previous locations
        prev_locs_1hot = F.one_hot(self.prev_loc, num_classes = self.env.num_locs) # (batch, num_locs)
        # batched TD update
        updates = (prev_locs_1hot * self.td_error[:, None]).sum(0) / self.prev_not_finished.sum() # avg over all td errors for each location in the batch
        self.values += (1/self.tau)*updates # update values

    def step(self, observation):
        """
        Perform one 'update step'
        This involves both choosing an action and updating our value function

        Parameters
        ----------
        observation : tensor
            The observation at this point in time

        Returns
        ----------
        action : tensor
            action taken for each trial in the batch
        """

        # first select an action
        self.pi = (self.beta * self.values).exp()[None, ...] + torch.zeros(observation.shape[0], self.env.num_locs) # # allocentric policy is proportional to exponential value
        self.pi /= self.pi.sum(-1, keepdims = True) # normalize
        if self.env.output_format == "egocentric":
            self.pi = self.allo_to_ego_pi(self.pi) # optionally convert to egocentric

        self.action = self.sample_action() # sample an action from the policy
        
        # now update our values based on previous experience
        if self.env.step_num >= 1: # can only run a TD update once we start collecting experience
            self.run_td_update()
            
        self.z = self.values[None, :] + torch.zeros(self.env.batch, self.env.num_locs) # potential is just value
        self.r = self.phi(self.z) # firing rate is just value (this is not used for computation, just for visualisation)
        self.prev_loc = self.env.loc # save previous location
        self.prev_not_finished = (~self.env.finished).to(float) # which trials are done?
        
        return self.action
    
    def forward(self, store = False):
        """
        Run a single batch of trials

        Parameters
        ----------
        store : bool
            if true, store environment and agent states after every action
            
        Returns
        ----------
        avg_loss : tensor
            average loss across trials in a batch
        """
        
        loss = super(TDLearner, self).forward(store = store) # run default forward pass
        self.run_td_update() # important to update values based on final sample as well
        return loss
    
    def plot_trial_values(self, filename = None, run_trial = True, trial_num = 0, cmap = "YlOrRd"):
        """Function for plotting value function after a batch of trials"""
        if run_trial: # optionally simulate a new trial
            self.forward(store = True)
        vmap = [s["zs"][trial_num].flatten() for s in self.store]
            
        self.plot_trial(filename = filename, run_trial = False, trial_num = trial_num, vmap = vmap, cmap = cmap)



#%% Dynamic programming agent (value agent in space and time)

class DPAgent(BaseAgent):
    classname = "DPAgent"
    label = "dp"
    
    def __init__(self, env, beta = 5.0, **kwargs):
        """
        Dynamic programming agent that just computes an optimal spacetime value function once and for all

        Parameters
        ----------
        env : MazeEnv
            Environment that the agent is going to interact with
        beta : Float
            Temperature parameter for computing a policy
        """
        
        # store parameters
        self.beta = beta
        self.Nrec = env.num_locs + env.max_steps + np.prod(env.vs[0].shape) # location, time-in-trial, and spacetime value function
        
        # initialise BaseAgent
        super(DPAgent, self).__init__(env, **kwargs)
        
        return
    
    def phi(self, x):
        return x # no nonlinearity
    
    def initialise_weights(self):
        self.z0 = torch.zeros(self.Nrec, 1) # no parameters
    
    def update_z_and_r(self):
        """This just involves concatenating the relevant environment variables into a vector that will be used for decoding analyses"""
        self.t = torch.tensor(max(0, self.env.step_num)) # current time (everything during planning is called '0')
        self.flat_t = F.one_hot(self.t, num_classes = self.env.max_steps)+torch.zeros(self.env.batch, self.env.max_steps) # one-hot version
        self.loc = F.one_hot(self.env.loc, num_classes = self.env.num_locs) # current location as a one-hot
        
        self.values = self.env.vs # value function
        # set potential and firing rate to the concatenation of time, location, and values
        self.z = torch.cat([self.values.reshape(self.env.batch, -1), self.loc, self.flat_t], dim = -1)[..., None]
        self.r = self.z.clone()
        
    def reset(self):
        """Run BaseAgent reset step, and then re-cache the value function and recompute representation since the environment may have changed"""
        super(DPAgent, self).reset()
        self.values = self.env.vs
        self.update_z_and_r()
        
        return
    
    def step(self, observation):
        """
        Perform one 'update step'
        This involves updating the neural representation and sampling an action

        Parameters
        ----------
        observation : tensor
            The observation at this point in time

        Returns
        ----------
        action : tensor
            action taken for each trial in the batch
        """

        # first update representations
        self.update_z_and_r()
        
        # then compute policy
        next_values = self.values[:, self.t+1, :] # values at every upcoming point in spacetime
        
        self.pi = (self.beta * next_values).exp() # allocentric policy is proportional to exponential value
        self.pi /= self.pi.sum(-1, keepdims = True) # normalize
        
        if self.env.output_format == "egocentric":
            self.pi = self.allo_to_ego_pi(self.pi) # optionally convert to egocentric

        # and sample an action
        self.action = self.sample_action() # sample an action from the policy
        
        return self.action
