"""
XRO ENSO Environment for Gymnasium.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from utils.physics import xro_step_end_state, xro_step_mean_restart
from utils.data_processing import get_data


class XROMultiYearEnv(gym.Env):
    """
    CONTINUOUS CLIMATE ENVIRONMENT for ENSO control.
    - No artificial episode boundaries
    - Agent learns long-term climate control
    - Preserves multi-year ENSO memory and continuity
    """
    
    def __init__(self, params, train_ds, var_names, max_steps=None,
                 seed_init=None, seed_physics=None, reseed_on_reset=True):
        """
        Initialize XRO environment.

        Args:
            params (dict): Parameters from data processing (model, fit_ds, etc.)
            train_ds: Training dataset (xarray)
            var_names (list): Variable names
            max_steps (int or None): Maximum steps per episode (None = continuous)
            seed_init (int or None): Seed for the start-state sampling stream
                (randomness axis #4). Independent of seed_physics so the two axes can
                be studied separately.
            seed_physics (int or None): Seed for the XRO climate-noise stream
                (randomness axis #5). "end_state" stepping draws XRO's red-noise
                innovations from it; "mean_restart" draws one integer per step to seed
                XRO.simulate.
            reseed_on_reset (bool): If True (default), reset(seed=X) re-derives both
                generators deterministically from X, so reset(seed) fixes both the
                start state AND the noise sequence — the contract the paired-comparison
                analyses in utils/evaluation.py depend on. If False (training env),
                reset ignores the passed seed and the constructor-seeded generators
                persist, so SB3's reset(seed=weight_seed) cannot couple axes #4/#5 to
                the weight axis.
        """
        super(XROMultiYearEnv, self).__init__()
        self.params = params
        self.train_ds = train_ds
        self.var_names = var_names
        self.n_modes = len(var_names)
        self.max_steps = max_steps
        self.current_step = 0
        self.month_offset = 0  # set per-reset to the sampled state's real month
        # Independent RNG streams for the two environment randomness axes.
        self.rng_init = np.random.default_rng(seed_init)        # axis #4: start state
        self.rng_physics = np.random.default_rng(seed_physics)  # axis #5: climate noise
        self._reseed_on_reset = reseed_on_reset

        # How XRO is advanced each month (EnvConfig.xro_stepping; utils/physics.py).
        # params built by hand without the key keep the original behaviour.
        self.xro_stepping = params.get('xro_stepping', 'mean_restart')
        if self.xro_stepping not in ('end_state', 'mean_restart'):
            raise ValueError(f"unknown xro_stepping {self.xro_stepping!r}")
        # "end_state" carries two hidden quantities between months: the end-of-month
        # integrated state (where the next month's integration resumes) and XRO's
        # unit red-noise state. self.state is the reported month mean.
        self.x_dyn = None
        self.noise_red = None
        
        # Action space: 9D continuous [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(9,),
            dtype=np.float32
        )
        
        # Event class the reward targets and the index its counter runs on 
        self.target_event = params.get('target_event', 'multi')
        self.reward_index = params.get('reward_index', 'raw')

        # Observation space: State (10D) + month (1D) + ENSO-event duration (1D)
        # = n_modes + 2. (Phase sign is omitted: it is just thresholded Nino3.4,
        # already in state[0], so it adds no information without gap-tolerant
        # event tracking. Re-add it alongside any grace/gap logic.)
        # oni_lag1 appends the previous month's Nino3.4
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_modes + 2 + (self.reward_index == 'oni_lag1'),),
            dtype=np.float32
        )
        
        self.enso_history = []
        self.consecutive_enso_months = 0
        self.enso_phase_sign = 0  # +1 El Nino, -1 La Nina, 0 neutral
        self.threshold = params.get('threshold', 0.5)

        # Reward weights (defaults mirror EnvConfig.reward_config)
        reward_config = params.get('reward_config', {})
        self.action_penalty_weight = reward_config.get('action_penalty_weight', 0.002)
        self.realism_penalty_weight = reward_config.get('realism_penalty_weight', 0.05)
        # Phase-specific duration ceilings + ramp (discourage unrealistic persistence)
        self.duration_ceiling_el_nino = reward_config.get('duration_ceiling_el_nino', 24)
        self.duration_ceiling_la_nina = reward_config.get('duration_ceiling_la_nina', 24)
        self.duration_penalty_rate = reward_config.get('duration_penalty_rate', 0.3)
        # Saturation caps for the two soft-constraint penalties. See _calculate_reward / _realism_penalty for the tanh ramp.
        self.duration_penalty_cap = reward_config.get('duration_penalty_cap', 5.0)
        self.realism_penalty_cap = reward_config.get('realism_penalty_cap', 3.0)
        # Duration staircase as [max_k, reward]; last max_k None = open-ended.
        self.duration_bands = reward_config.get(
            'duration_bands', [[6, 0.1], [12, 0.3], [None, 1.0]])
        # Scale for the duration feature in the observation (months); ~1.0 at the
        # end of the target band (2 years multi-year, 1 year single-year).
        self._duration_norm = 12.0 if self.target_event == 'single' else 24.0

        # State-plausibility (Mahalanobis) reference from observed climatology.
        # Catches extreme/implausible single states; the duration ramp above
        # handles the temporal (over-persistence) failure mode it cannot see.
        self._init_realism_reference(train_ds, var_names)

    def _init_realism_reference(self, train_ds, var_names):
        """Precompute mean, inverse covariance, and the activation threshold of the
        observed state distribution for the Mahalanobis penalty.

        The threshold is anchored to the observed climatology's *empirical* envelope:
        the largest squared Mahalanobis distance of any real observed state. The
        penalty is therefore zero for any state as plausible as the real climate and
        only fires on states more extreme than anything ever observed"""
        # Stack observed states into [n_time, n_modes] and drop incomplete rows
        obs_states = np.column_stack([
            np.asarray(train_ds[name].values, dtype=np.float64) for name in var_names
        ])
        obs_states = obs_states[~np.isnan(obs_states).any(axis=1)]

        self._realism_mean = obs_states.mean(axis=0)
        # Per-mode climatology mean/std for z-scoring the observation handed to the
        # policy (see _get_obs). Reuse _realism_mean as the centering vector; the
        # epsilon floor guards against any zero-variance mode.
        self._state_mean = self._realism_mean
        self._state_std = np.maximum(obs_states.std(axis=0), 1e-8)
        cov = np.cov(obs_states, rowvar=False)
        # Small ridge for numerical stability of the inverse
        cov += np.eye(cov.shape[0]) * 1e-6
        self._realism_inv_cov = np.linalg.inv(cov)
        # Activation threshold = max squared Mahalanobis distance over observed states
        # (the empirical envelope). States beyond it are penalized.
        delta = obs_states - self._realism_mean
        d2_obs = np.einsum('ni,ij,nj->n', delta, self._realism_inv_cov, delta)
        self._realism_threshold = float(d2_obs.max())

    def reset(self, seed=None, options=None):
        """Reset environment to initial state.

        When reseed_on_reset is True and an explicit seed is given, both the
        start-state and physics generators are re-derived deterministically from it
        (two independent sub-streams), so the same seed fixes both the start state and
        the noise sequence — required for the paired baseline/intervention analyses.
        When False (training env), the constructor-seeded generators persist and the
        passed seed is ignored, keeping axes #4/#5 decoupled from SB3's reset seed.
        """
        super().reset(seed=seed)
        if self._reseed_on_reset and seed is not None:
            ci, cp = np.random.SeedSequence(seed).spawn(2)
            self.rng_init = np.random.default_rng(ci)
            self.rng_physics = np.random.default_rng(cp)

        # Generate random starting date
        random_year = self.rng_init.integers(1979, 2023)
        random_month = self.rng_init.integers(1, 13)
        self.state = np.array(get_data(self.train_ds, self.var_names, random_year, random_month), dtype=np.float32)
        self.state_unclipped = self.state.copy()   # no dynamics have run yet
        # The observed month mean stands in for the state entering the next month;
        # the red noise starts from its stationary (unit-variance) distribution.
        # (Only drawn for "end_state": an extra draw would shift the original
        # stepping's noise stream and break reproduction of old runs.)
        self.x_dyn = self.state.astype(np.float64)
        self.noise_red = (self.rng_physics.standard_normal(self.n_modes)
                          if self.xro_stepping == 'end_state' else None)

        # Align the seasonal clock to the sampled state's real calendar month so
        # the state evolves under its true season (e.g. an August state advances
        # through Sep, Oct, ...) instead of being pinned to January. ENSO is
        # strongly seasonally phase-locked, so injecting a real state at the
        # wrong calendar phase is physically inconsistent. month_offset shifts
        # current_step (0-based) onto the real month (also 0-based).
        self.month_offset = int(random_month) - 1

        self.current_step = 0
        self.enso_history = [self.state[0]]
        self.consecutive_enso_months = 0
        self.enso_phase_sign = 0

        return self._get_obs(), {}

    def perturb_state(self, idx, delta):
        """Add `delta` to state mode `idx` (e.g. an initial-condition pulse).

        Use this instead of editing env.state directly: under "end_state" stepping the
        next month integrates from x_dyn, so a change to state alone would be ignored.
        """
        self.state = np.array(self.state, copy=True)
        self.state[idx] += delta
        if self.x_dyn is not None:
            self.x_dyn = np.array(self.x_dyn, dtype=np.float64, copy=True)
            self.x_dyn[idx] += delta

    def _get_obs(self):
        """Get observation: z-scored state + seasonal-month feature + current
        ENSO-event duration.

        The 10 physical modes are standardized against the observed climatology so the
        policy sees unit-scale inputs (raw WWV has ~10-25x the std of the other modes,
        which otherwise dominates the network input). The raw physical state lives in
        self.state and drives the reward; downstream analysis reads env.state, not this
        observation. The appended month/duration features are already normalized.
        """
        month_feature = ((self.current_step + self.month_offset) % 12) / 12.0
        duration_feature = self.consecutive_enso_months / self._duration_norm
        norm_state = (self.state - self._state_mean) / self._state_std
        extra = [month_feature, duration_feature]
        if self.reward_index == 'oni_lag1':
            # Previous month's Nino3.4 (the current value at reset, when none exists) z-scored like state[0].
            prev = self.enso_history[-2] if len(self.enso_history) > 1 else self.state[0]
            extra.append((prev - self._state_mean[0]) / self._state_std[0])
        return np.concatenate([norm_state, extra], dtype=np.float32)

    def step(self, action):
        """
        Execute one step in the environment.
        
        Args:
            action (np.ndarray): 9D action vector
            
        Returns:
            tuple: (observation, reward, terminated, truncated, info)
        """
        # Step the model. Pass the season-aligned calendar index so the XRO
        # seasonal parameters match the state's real month (see month_offset).
        _diag = {}
        if self.xro_stepping == 'end_state':
            self.x_dyn, state, self.noise_red = xro_step_end_state(
                self.x_dyn, self.noise_red, self.params, action, self.rng_physics,
                self.current_step + self.month_offset, diag=_diag)
            self.state = state
        else:
            self.state = xro_step_mean_restart(self.state, self.params, action, self.rng_physics,
                                               self.current_step + self.month_offset, diag=_diag)
        # Raw dynamics output before the safety clip (one-step overshoot diagnostic).
        self.state_unclipped = _diag.get('pre_clip_state', self.state).copy()
        self.enso_history.append(self.state[0])
        self.current_step += 1
        
        # Time-limit handling. ENSO control is a *continuing* task — there is no
        # genuine terminal state — so episode-length resets are TRUNCATIONS, not
        # terminations.
        truncated = self.max_steps is not None and self.current_step >= self.max_steps

        # Calculate reward
        reward = self._calculate_reward(action)

        return self._get_obs(), reward, False, truncated, {}

    def _calculate_reward(self, action):
        """
        Calculate reward based on ENSO state and duration.
        
        Args:
            action (np.ndarray): Control actions taken
            
        Returns:
            float: Reward value
        """
        if self.reward_index == 'oni_lag1':
            # Centred ONI of month t-1 = mean of raw Nino3.4 at t-2..t. Near reset,
            # average what exists, as running_mean does at record boundaries.
            enso_index = float(np.mean(self.enso_history[-3:]))
        else:
            enso_index = self.state[0]
        threshold = self.threshold

        # Initialize reward components
        action_penalty = -self.action_penalty_weight * np.sum(action ** 2)
        duration_reward = 0.0

        # ENSO duration tracking (sign-aware: a phase flip starts a new event,
        # so an El Nino -> La Nina swing is not counted as one continuous event)
        if enso_index > threshold:
            current_sign = 1
        elif enso_index < -threshold:
            current_sign = -1
        else:
            current_sign = 0

        if current_sign == 0:
            # Neutral: event ends
            self.consecutive_enso_months = 0
        elif current_sign == self.enso_phase_sign:
            # Same phase persists
            self.consecutive_enso_months += 1
        else:
            # New event of the opposite (or first) phase
            self.consecutive_enso_months = 1
        self.enso_phase_sign = current_sign
        
        # Duration reward: full in the multi-year band, then a soft per-phase
        # over-persistence penalty beyond the observed ceiling. The ramp (not a
        # cliff) keeps realistic long events fully rewarded while making
        # physically impossible persistence (e.g. a 100-year La Nina) unviable —
        # a temporal failure the per-state Mahalanobis term cannot detect.
        duration_penalty = 0.0
        if self.consecutive_enso_months > 0:
            # Staircase from duration_bands. Multi-year default: 0.1 (months 1-6),
            # 0.3 (7-12), 1.0 (13+). Single-year: 0.1, 1.0 (6-11), 0 beyond.
            for max_k, band_reward in self.duration_bands:
                if max_k is None or self.consecutive_enso_months <= max_k:
                    duration_reward = band_reward
                    break

            # Phase-specific over-persistence penalty. Saturating (tanh) ramp: slope
            # ~= duration_penalty_rate near the ceiling , asymptoting at
            # duration_penalty_cap. Keeps the deterrent monotonic while bounding the
            # magnitude so a single far-tail event can't blow up value targets.
            ceiling = (self.duration_ceiling_el_nino if current_sign > 0
                       else self.duration_ceiling_la_nina)
            if self.consecutive_enso_months > ceiling:
                over = self.consecutive_enso_months - ceiling
                cap = self.duration_penalty_cap
                duration_penalty = -cap * np.tanh(self.duration_penalty_rate * over / cap)

        # State-plausibility (Mahalanobis) penalty: discourage extreme/implausible
        # single states regardless of duration. Zero inside the observed envelope.
        realism_penalty = self._realism_penalty()

        # Combine all components
        total_reward = duration_reward + duration_penalty + realism_penalty + action_penalty

        return float(total_reward)

    def _realism_penalty(self):
        """Penalize states outside the observed multivariate envelope.

        Returns 0 when the squared Mahalanobis distance of the current state
        from the observed climatology is within the chi-squared threshold, and
        a negative penalty proportional to the excess otherwise.
        """
        delta = self.state - self._realism_mean
        d2 = float(delta @ self._realism_inv_cov @ delta)
        excess = max(0.0, d2 - self._realism_threshold)
        # Saturating (tanh) ramp, mirroring the duration penalty: slope ~=
        # realism_penalty_weight near the activation threshold, asymptoting at
        # realism_penalty_cap so a single extreme state can't dominate value targets.
        cap = self.realism_penalty_cap
        return -cap * float(np.tanh(self.realism_penalty_weight * excess / cap))
