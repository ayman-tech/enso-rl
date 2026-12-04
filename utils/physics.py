"""
Physics simulation functions for XRO climate model.

Two ways of advancing XRO by one month (EnvConfig.xro_stepping):

- "end_state" (xro_step_end_state, default): integrate the month directly with XRO's
  own integrator from the END-of-month state of the previous month, carrying XRO's
  red-noise state from month to month, and report the month's mean. This is exactly
  what one long XRO.simulate run does internally (tests/test_physics_stepping.py).
- "mean_restart" (xro_step_mean_restart, original): one model.simulate(nyear=1) call per
  month, restarting from the previous month's AVERAGE state with freshly drawn noise.
  simulate() returns the month mean (the average of its 10 sub-steps), which sits only
  about half-way through the month, so each step advanced ENSO by ~half a month while
  the seasonal clock advanced a full month. Kept so models trained in it can be re-run.
"""
import numpy as np
import xarray as xr

from utils.actions import calendar_month, scale_for_step

N_SUBSTEPS = 10          # XRO.simulate's default nstep (integration steps per month)
N_MONTHS = 12


def _clip_to_bounds(x, var_names, bounds):
    """Clip each mode of x (in place) to its [min, max] bound, if it has one."""
    for i, var_name in enumerate(var_names):
        if var_name in bounds:
            lo, hi = bounds[var_name]
            x[i] = np.clip(x[i], lo, hi)
    return x


def _control_forcing(action, params, month):
    """[10] state increment for a 9-D action: scaled at `month`, no direct Nino3.4 forcing."""
    scale = scale_for_step(month, 0, params.get('action_scale', None))
    return np.insert(np.asarray(action, dtype=np.float64) * scale, 0, 0.0)


def red_noise_update(noise_red, a1, rng):
    """One month of XRO's unit red noise: red <- a1*red + sqrt(1-a1^2)*z (XRO.gen_noise)."""
    return a1 * noise_red + np.sqrt(1.0 - a1 * a1) * rng.standard_normal(noise_red.shape)


def xro_month(x_start, month, ops, noise, nstep=N_SUBSTEPS):
    """Integrate XRO over one calendar month with XRO's own integrator.

    Args:
        x_start: [10] state entering the month.
        month: 0-based calendar month being integrated (selects the seasonal operators;
            0 = January, the same cycle index XRO.simulate uses).
        ops: params['xro_ops'] (from prepare_xro_parameters).
        noise: [10] stochastic forcing for this month (held constant over the month,
            as in XRO.simulate).

    Returns:
        (x_end, x_mean): end-of-month state, and the month mean of the sub-steps
        (what XRO.simulate reports for this month).
    """
    from XRO.core import XRO
    m = int(month) % N_MONTHS
    X = np.array(x_start, dtype=np.float64).reshape(-1, 1)   # copy: the core mutates X
    X_end, X_mean = XRO._integration_core(
        X, ops['Lac'][:, :, m], ops['NLb'][:, m], ops['NLc'][:, m],
        ops['NROT'][:, m], ops['NROH'][:, m],
        np.asarray(noise, dtype=np.float64).reshape(-1, 1),
        1.0 / N_MONTHS / nstep, nstep)
    return X_end[:, 0].copy(), X_mean[:, 0].copy()


def xro_step_end_state(x_dyn, noise_red, params, action, rng, step_idx, diag=None,
                       noise_z=None):
    """Advance XRO one month from the end-of-month state (the "end_state" stepping).

    Args:
        x_dyn: [10] end-of-month state of the previous month (where integration resumes).
        noise_red: [10] XRO unit red-noise state carried from the previous month.
        params: env params (xro_ops, action_scale, bounds, clip_mode, var_names).
        action: [9] raw policy action in [-1, 1].
        rng: the env's physics generator (randomness axis #5).
        step_idx: true calendar month of the CURRENT state (current_step + month_offset),
            i.e. the month the agent just observed. The month produced is the next one.
        diag: optional dict; 'pre_clip_state' receives the unclipped month mean.
        noise_z: optional [10] standard-normal innovation to use instead of drawing from
            rng (tests use it to replay XRO.simulate's noise exactly).

    Returns:
        (x_end, state, noise_red): next end-of-month state, the reported state (month
        mean, after the post-dynamics clip), and the updated noise state.

    Calendar: XRO integrates the state entering month j with operator j and reports
    month j's mean. The current state is month L's mean, so the month produced is L+1
    and uses operator L+1. The action keeps the scale of month L (the month it was
    decided on), matching utils.actions and the recorders in utils/evaluation.py.
    """
    ops, var_names = params['xro_ops'], params['var_names']
    bounds = params.get('bounds', {})
    clip_mode = params.get('clip_mode', 'both')
    label_month = int(calendar_month(step_idx))
    month = (label_month + 1) % N_MONTHS

    x_start = np.asarray(x_dyn, dtype=np.float64) + _control_forcing(action, params, label_month)
    if clip_mode in ('both', 'pre'):
        _clip_to_bounds(x_start, var_names, bounds)

    a1 = ops['a1']
    if noise_z is None:
        noise_red = red_noise_update(np.asarray(noise_red, dtype=np.float64), a1, rng)
    else:
        noise_red = a1 * np.asarray(noise_red, dtype=np.float64) + np.sqrt(1.0 - a1 * a1) * noise_z
    noise = ops['xi_std'][:, month] * noise_red

    x_end, x_mean = xro_month(x_start, month, ops, noise)
    if diag is not None:
        diag['pre_clip_state'] = x_mean.copy()
    if clip_mode in ('both', 'post'):
        _clip_to_bounds(x_end, var_names, bounds)
        _clip_to_bounds(x_mean, var_names, bounds)

    if not (np.all(np.isfinite(x_end)) and np.all(np.isfinite(x_mean))):
        # Same fallback as the original stepping: restart from climatology.
        zeros = np.zeros_like(x_mean)
        return zeros, zeros.copy(), np.zeros_like(noise_red)
    return x_end, x_mean, noise_red


def xro_step_mean_restart(state, params, action, rng, step_idx, xro_debug=False, diag=None):
    """
    ORIGINAL stepping ("mean_restart"; see the module docstring for why it runs slow).
    Adds Action (Tuned) to the state and advances the XRO model by one month
    using model.simulate(), restarting from the returned month-MEAN state.

    Args:
        state (np.ndarray): Current state (10 variables)
        params (dict): Parameters dict containing model, fit_ds, var_names, bounds, action_scale
        action (np.ndarray): Control action (9D)
        rng: Random number generator
        step_idx (int): Step index to determine current month
        xro_debug (bool): If True, return debug info
        diag (dict, optional): If given, 'pre_clip_state' is written into it with
            the raw post-simulate state, recorded BEFORE the safety clip. Lets the
            analysis see how hard the clip binds. NOTE this is a ONE-STEP overshoot,
            not an unclipped trajectory: step t+1 still continues from the CLIPPED
            state, so it answers "how far did this month want to go", not "what
            would the event have reached without clipping".
        
    Returns:
        next_state (np.ndarray): Next state or tuple of (control_actions, updated_state, next_state) if debug
    """
    model = params['model']
    # TRUE 0-based calendar month: callers pass step_idx = current_step + month_offset
    # (see XROMultiYearEnv.step), so no further offset is applied here.
    current_month_idx = int(calendar_month(step_idx))

    # Roll parameters to align with the current calendar month.
    # There are only 12 distinct rolls (one per month); rolling the xarray
    # Dataset every step is a major per-step cost, so prefer the precomputed
    # cache built in prepare_xro_parameters. The roll is read-only downstream
    # (only passed to model.simulate), so reusing cached views is equivalent
    # to rolling fresh each step. Fall back to an on-the-fly roll if a caller
    # built params without the cache.
    rolled = params.get('fit_ds_rolled')
    if rolled is not None:
        fit_ds = rolled[current_month_idx]
    else:
        fit_ds = params['fit_ds'].roll(
            cycle=-current_month_idx,
            roll_coords=False
        )

    var_names = params['var_names']
    bounds = params.get('bounds', {})
    action_scale_matrix = params.get('action_scale', None)
    # Monthly action scale: pick the column for the current month. Shared with the
    # recorders in utils/evaluation.py via utils.actions, so the value stored for
    # analysis is the value the dynamics actually applied.
    action_scale = scale_for_step(current_month_idx, 0, action_scale_matrix)
    # 1. Apply Control Action
    control_actions = np.zeros_like(state)
    control_actions = action * action_scale
    control_actions = np.insert(control_actions, 0, 0)  # add 0 at beginning for nino action = 0

    # Update State & Safety clip.
    # clip_mode selects which of the two safety clips are active:
    #   'both'       (default, unchanged behaviour) -- clip here AND after simulate
    #   'post'       -- clip only AFTER simulate (bounds the realised state; the only
    #                   clip that can bound Nino3.4, and leaves the recorded action
    #                   equal to the applied action)
    #   'pre'        -- clip only HERE, before the dynamics (9 forced modes only)
    #   'none'       -- no state clip; the Mahalanobis realism penalty is the sole
    #                   constraint
    clip_mode = params.get('clip_mode', 'both')
    updated_state = state + control_actions
    if clip_mode in ('both', 'pre'):
        for i, var_name in enumerate(var_names):
            if var_name in bounds:
                min_val, max_val = bounds[var_name]
                updated_state[i] = np.clip(updated_state[i], min_val, max_val)

    # 2. Prepare Input for XRO.simulate
    data_dict = {
        name: float(val)
        for name, val in zip(var_names, updated_state)
    }
    input_ds = xr.Dataset(data_dict)

    # 3. Compute Dynamics using model.simulate
    #
    # XRO.gen_noise seeds and draws from the GLOBAL NumPy RNG (np.random.seed +
    # np.random.normal) on every call. That global RNG is also what PPO's mini-batch
    # shuffle uses, so an unguarded simulate would (a) clobber the shuffle ordering
    # (entangling the physics-noise axis with the shuffle axis) and (b) let the eval
    # environment perturb training. Snapshot and restore the global RNG state around
    # the call to isolate XRO's noise. Physics noise stays reproducible because the
    # per-step seed below comes from `rng` (the env's physics generator, axis #5).
    seed = int(rng.integers(0, 1_000_000))
    np_state = np.random.get_state()
    try:
        prediction_ds = model.simulate(
            fit_ds=fit_ds,
            X0_ds=input_ds,
            nyear=1,
            seed=seed
        )

        # 4. Extract the next state (t+1)
        next_state_ds = prediction_ds.isel(time=0)

        # Handle member dimension if it exists
        if 'member' in next_state_ds.coords or 'member' in next_state_ds.dims:
            next_state_ds = next_state_ds.isel(member=0)

        # Ensure next_state is always a 1D array of scalars
        next_state = np.array(
            [float(next_state_ds[name]) for name in var_names]
        )

    except Exception as e:
        print(f"Warning: Simulation failed at step {step_idx}. Resetting state. Error: {e}")
        return np.zeros_like(state)
    finally:
        # Always restore the global NumPy RNG, even if simulate raised partway
        # through gen_noise (which advances it).
        np.random.set_state(np_state)

    # 5. Safety Clipping and NaN check (see clip_mode above).
    # Record the raw dynamics output first, so the clip is measurable.
    if diag is not None:
        diag['pre_clip_state'] = next_state.copy()
    if clip_mode in ('both', 'post'):
        for i, var_name in enumerate(var_names):
            if var_name in bounds:
                min_val, max_val = bounds[var_name]
                next_state[i] = np.clip(next_state[i], min_val, max_val)

    # If we still have NaNs, replace with zeros
    if np.isnan(next_state).any():
        return np.zeros_like(state)

    if xro_debug:
        return control_actions, updated_state, next_state

    return next_state
