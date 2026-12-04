"""
Evaluation utilities for ENSO RL agent.
"""
import numpy as np
from config.env_config import EnvConfig
from utils.actions import scale_actions


def env_target(env):
    """Event class the env's reward targets ('multi' or 'single').

    Every occupancy metric below scores this class, so an agent is never scored on
    the class it was not trained for. Envs predating target_event are multi-year.
    """
    return getattr(getattr(env, 'unwrapped', env), 'target_event', 'multi')


def evaluate_agent(env, agent=None, continuous_steps=6000, return_reward=False,
                   seed=None):
    """
    Evaluate agent performance over continuous steps.

    Args:
        env: Gymnasium environment
        agent: Trained agent (if None, uses zero actions)
        continuous_steps (int): Number of steps to evaluate
        return_reward (bool): If True, also return the mean per-step RAW reward.
            This env is unwrapped, so its reward is in true units — unlike the
            VecNormalize-wrapped training env. Default False keeps the legacy
            single-value return for existing callers.
        seed (int or None): Optional reset seed. Reuse it for agent and baseline
            to compare identical initial conditions and physics noise.

    Returns:
        float: Probability of multi-year events (percentage of months in 24+ month
            events). If return_reward=True, returns (mye_probability, mean_reward).
    """
    from utils.enso_classifier import (ONI_SMOOTH_MONTHS, classify_enso_event,
                                       mye_fraction_by_phase)

    enso_history = []
    obs, _ = env.reset(seed=seed)
    enso_history.append(env.state[0])
    total_reward = 0.0

    for step in range(continuous_steps):
        if agent:
            action, _ = agent.predict(obs, deterministic=True)
        else:
            action = np.zeros(9)

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        enso_history.append(env.state[0])

    # Classify events and calculate multi-year probability
    # Multi-year runs keep the raw monthly index (the shipped m1 checkpoints were
    # selected on it). Single-year runs use the ONI: on the raw index a one-month dip
    # splits an event, so selection would favour policies that game dips.
    target = env_target(env)
    classified = classify_enso_event(
        enso_history, threshold=env.threshold, min_duration=12,
        smooth_window=ONI_SMOOTH_MONTHS if target == 'single' else 1)
    mye_probability = mye_fraction_by_phase(classified, target=target)['total']

    if return_reward:
        return mye_probability, total_reward / continuous_steps
    return mye_probability


def rollout_mye_phased(env, agent=None, num_months=1200, seed=None):
    """Single rollout returning multi-year-ENSO probability split by phase.

    Used by the lift analysis (paper points 1.1 quantified lift and 1.2 El Nino
    vs La Nina separation). Pass the SAME seed for the agent and baseline rollouts
    to get a paired comparison (identical start state and noise sequence).

    Args:
        env: Gymnasium environment
        agent: Trained agent (if None, uses zero actions = free-running baseline)
        num_months (int): Rollout length in months
        seed (int or None): Reset seed. Fixes initial conditions AND noise.

    Returns:
        dict: {'total', 'el_nino', 'la_nina'} — fraction of months in a
              multi-year event of each type.
    """
    from utils.enso_classifier import (ONI_SMOOTH_MONTHS, classify_enso_event,
                                       mye_fraction_by_phase)

    obs, _ = env.reset(seed=seed)
    enso_history = [env.state[0]]
    for _ in range(num_months):
        if agent is not None:
            action, _ = agent.predict(obs, deterministic=True)
        else:
            action = np.zeros(env.action_space.shape)
        obs, _, _, _, _ = env.step(action)
        enso_history.append(env.state[0])

    classified = classify_enso_event(enso_history, threshold=env.threshold,
                                     smooth_window=ONI_SMOOTH_MONTHS)
    return mye_fraction_by_phase(classified, target=env_target(env))


def rollout_mye_events(env, agent=None, num_months=1200, seed=None, min_duration=12,
                       smooth_window=None):
    """Single rollout returning, per phase, the multi-year-ENSO time-fraction PLUS
    the count and per-event durations (months) of multi-year events.

    This disentangles the two ingredients of mye_prob (time-fraction ≈ event
    frequency × mean duration): does the agent raise P(MYE) by making events
    MORE FREQUENT or LONGER? A multi-year event is a continuous same-sign run of
    |Nino3.4|>threshold lasting > min_duration months (matches classify_enso_event).

    `smooth_window` defaults to ONI_SMOOTH_MONTHS -- the counts and durations here
    are reported quantities, so they use the same ONI-convention index as
    classify_enso_event. Pass 1 for raw monthly.

    Returns dict phase -> {'frac', 'count', 'durations'(list of months)}.
    """
    from utils.enso_classifier import (ONI_SMOOTH_MONTHS, classify_enso_event,
                                       mye_fraction_by_phase, running_mean,
                                       _find_continuous_runs)

    if smooth_window is None:
        smooth_window = ONI_SMOOTH_MONTHS

    obs, _ = env.reset(seed=seed)
    enso_history = [env.state[0]]
    for _ in range(num_months):
        if agent is not None:
            action, _ = agent.predict(obs, deterministic=True)
        else:
            action = np.zeros(env.action_space.shape)
        obs, _, _, _, _ = env.step(action)
        enso_history.append(env.state[0])

    # Smooth once and threshold the same series the classifier sees, so the counts
    # and durations below cannot drift from `frac`.
    enso = running_mean(enso_history, smooth_window)
    thr = env.threshold
    target = env_target(env)
    frac = mye_fraction_by_phase(classify_enso_event(enso, threshold=thr), target=target)

    # Same run-length rule as classify_enso_event: multi-year > min_duration,
    # single-year 6..min_duration.
    if target == 'single':
        in_class = lambda length: 6 <= length <= min_duration
    else:
        in_class = lambda length: length > min_duration

    out = {}
    binmap = {'el_nino': (enso >= thr).astype(int), 'la_nina': (enso <= -thr).astype(int)}
    for ph, b in binmap.items():
        durs = [length for _s, _e, length in _find_continuous_runs(b) if in_class(length)]
        out[ph] = {'frac': frac[ph], 'count': len(durs), 'durations': durs}
    out['total'] = {'frac': frac['total'],
                    'count': out['el_nino']['count'] + out['la_nina']['count'],
                    'durations': out['el_nino']['durations'] + out['la_nina']['durations']}
    return out


def simulate_trajectory(env, agent=None, num_months=6000, disable_control_for_idx=None,
                       debug_mode=False, seed=None, smooth_window=None):
    """
    Simulate a continuous trajectory with optional action disabling.

    Args:
        env: Gymnasium environment
        agent: Trained agent (if None, uses zero actions)
        num_months (int): Duration of simulation
        disable_control_for_idx (int or None): Index of action to disable
        debug_mode (bool): Print debug info
        seed (int or None): Random seed for env.reset(). Fixes initial conditions
              AND noise sequence. Use the same seed across baseline + interventions
              for paired comparison.
        smooth_window (int or None): Centered running-mean window applied to
              Nino3.4 before event classification. None uses ONI_SMOOTH_MONTHS
              (the reporting convention); pass 1 for raw monthly.

              This is the analysis/reporting boundary. `simulate_trajectory` feeds
              every *reported* event statistic, so it smooths; `evaluate_agent`
              feeds the training callback's checkpoint-selection metric and
              deliberately does not, so the policy that ships is unchanged.

    Returns:
        dict: Simulation data with trajectories and statistics. Two action arrays:
            'raw_actions_traj' [T, 9] -- policy output in [-1, 1]
            'actions_traj'     [T, 9] -- that action scaled by the per-mode, per-month
                action_scale at the TRUE calendar month (step + month_offset) % 12,
                i.e. the forcing the dynamics actually applied.
        Two Nino3.4 series:
            'enso_traj' [T+1] -- raw monthly, for spectra / phase / composites
            'enso_oni'  [T+1] -- centered `smooth_window`-month mean, what the
                event labels were computed from.
    """
    import time
    from utils.enso_classifier import (ONI_SMOOTH_MONTHS, classify_enso_event,
                                       running_mean, summarize_classification,
                                       target_labels)

    if smooth_window is None:
        smooth_window = ONI_SMOOTH_MONTHS

    start_time = time.perf_counter()

    # Take the action scale from the ENV, not a fresh EnvConfig(): the recorded
    # forcing must be what the dynamics applied. (action_scale_median exists in the
    # config and is unused -- the day an env is built with it, a config-derived
    # recorder would silently diverge again.)
    base_env = getattr(env, 'unwrapped', env)
    try:
        action_scale_matrix = np.asarray(base_env.params['action_scale'], dtype=np.float64)
    except (AttributeError, KeyError, TypeError) as exc:
        raise AttributeError(
            "env.params['action_scale'] is missing; cannot record the forcing the "
            "dynamics applied. See utils.actions."
        ) from exc

    simulation_data = []
    obs, _ = env.reset(seed=seed)

    # reset() starts the seasonal clock at the SAMPLED state's calendar month, so the
    # scale applied at step t is column (t + start_month) % 12. Read it after reset()
    # and fail loudly if absent: silently defaulting to 0 is indistinguishable from a
    # January rollout, which is exactly how the month-offset bug survived.
    if not hasattr(base_env, 'month_offset'):
        raise AttributeError(
            "env has no month_offset; cannot record actions at the true calendar "
            "month. See XROMultiYearEnv.reset and utils.actions."
        )
    start_month = int(base_env.month_offset)

    sim_enso_history = [env.state[0]]
    actions_history = []
    states_history = [env.state.copy()]
    # Raw dynamics output before the safety clip (see diag= in utils/physics.py). Equals
    # states_history wherever the clip did not bind.
    states_unclipped_history = [getattr(env, 'state_unclipped', env.state).copy()]
    total_rewards = 0.0
    
    if debug_mode:
        if disable_control_for_idx is not None:
            print(f"Starting Simulation with disabled action {disable_control_for_idx} for {num_months/12:.1f} years...")
        else:
            print(f"Starting Simulation for {num_months/12:.1f} years...")

    for step in range(num_months):
        if agent:
            action, _ = agent.predict(obs, deterministic=True)
        else:
            action = np.zeros(env.action_space.shape)
        
        if disable_control_for_idx is not None:
            action[disable_control_for_idx] = 0.0
        
        # Record the RAW policy action; the month-indexed scaling is applied once,
        # vectorized, after the loop (see below).
        actions_history.append(np.asarray(action, dtype=np.float64))

        obs, reward, terminated, truncated, _ = env.step(action)
        total_rewards += reward
        sim_enso_history.append(env.state[0])
        states_history.append(env.state.copy())
        states_unclipped_history.append(getattr(env, 'state_unclipped', env.state).copy())
    
    end_time = time.perf_counter()
    elapsed = end_time - start_time
    
    # Events are defined on the ONI-convention index (centered 3-month mean), while
    # the raw monthly series is kept for the dynamical diagnostics -- spectra, phase
    # leads, coherence and the lifecycle composites. A running mean is a low-pass
    # filter, so smoothing before a Welch spectrum would suppress high frequencies by
    # construction; those must stay on 'enso_traj'.
    enso_oni = running_mean(sim_enso_history, smooth_window)
    classified_event_array = classify_enso_event(enso_oni, threshold=env.threshold)
    classified_event = summarize_classification(classified_event_array)
    avg_reward = total_rewards / num_months
    
    # Fraction of months in events of the env's target class (multi-year unless
    # the agent was trained for single-year events).
    target_nino, target_nina = target_labels(env_target(env))
    mye_months = np.sum((classified_event_array == target_nino) |
                        (classified_event_array == target_nina))
    mye_prob = mye_months / len(classified_event_array)

    # Apply the month-indexed scaling once, at the TRUE calendar month the physics
    # used. Both arrays are returned so no downstream consumer ever has to unscale.
    raw_actions = np.array(actions_history)                                 # [T, 9]
    scaled_actions = scale_actions(raw_actions, start_month, action_scale_matrix)

    simulation_data = {
        'no_months': len(sim_enso_history) - 1,
        'enso_traj': np.array(sim_enso_history), # raw monthly Nino3.4 (env.state[0]); NOT smoothed
        'enso_oni': enso_oni,              # centered smooth_window-month mean; the
                                           # series the event labels were computed from
        'smooth_window': int(smooth_window),
        # REQUESTED forcing in each mode's physical units, scaled at the true calendar
        # month. Note: under clip_mode 'pre'/'both' the pre-dynamics state clip can
        # absorb part of it (~8% overall, IOB 13% / WWV 12% -- see EnvConfig.clip_mode),
        # so requested != realised for legacy-config runs.
        'actions_traj': scaled_actions,
        'raw_actions_traj': raw_actions,   # policy output, in [-1, 1]
        'states_traj': np.array(states_history),
        'states_unclipped_traj': np.array(states_unclipped_history),
        'classified_event': classified_event,  # Summary string
        'classified_event_array': classified_event_array,  # Detailed month-by-month
        # 0-based calendar month of step 0 (env.month_offset = sampled start month - 1).
        # Needed to bin actions/states by TRUE calendar month, since reset() starts the
        # seasonal clock at the sampled state's month, not January.
        'month_offset': start_month,
        'avg_reward': avg_reward,
        'mye_probability': mye_prob,  # Percentage of months in multi-year events
        'mye_months': mye_months,  # Actual count of multi-year months
        'elapsed_time': elapsed,
    }
    
    if debug_mode:
        print(f"[OK] Simulated {len(sim_enso_history)-1} months in {elapsed:.2f}s")
        print(f"Avg Reward: {avg_reward:.4f}")

    return simulation_data
