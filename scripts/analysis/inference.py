"""
Unified inference pass: paired rollouts → raw per-step data for lift + seasonality.

Runs `n_rollouts` paired (agent vs baseline, same random seed) rollouts for each
ensemble seed. Saves the full per-step observations, actions, and MYE labels to a
single rich npz so the notebook can do all aggregation, statistics, and plotting
without re-running simulation.

Output: plots/{model}/inference.npz

npz arrays:
  schema_version      scalar (=3)               see utils.nb_helper.load_inference
  reward_config       scalar str (JSON)         the full reward weights of this run;
                                                 read via nb_helper.inference_reward_config
  var_names           [10]                      XRO mode names (Nino3.4 … SASD)
  action_names        [9]                       forcing mode names (var_names[1:])
  seeds               [n_seeds]                 model seed indices used
  rollout_seeds       [n_seeds, n_rollouts]      RNG seed for each rollout pair
  rollout_start_month [n_seeds, n_rollouts]      0-based calendar month of step 0
                                                 (reset() starts the seasonal clock at the
                                                 sampled state's month; needed to bin by
                                                 TRUE calendar month = (step+start)%12)
  n_rollouts          scalar
  months              scalar                    T (steps per rollout)
  spinup              scalar (=12)              months to skip for seasonality binning

  agent_obs           [n_seeds, n_rollouts, T, 10]  full state after each step
  agent_actions       [n_seeds, n_rollouts, T, 9]   forcing applied, in each mode's
                                                 physical units
  agent_actions_raw   [n_seeds, n_rollouts, T, 9]   policy output, in [-1, 1]
  agent_mye_label     [n_seeds, n_rollouts, T]       int8 MYE category (see below)
  agent_nino34_oni    [n_seeds, n_rollouts, T]       Nino3.4 as a centered
                                                 nino34_smooth_months mean -- the
                                                 series agent_mye_label was computed
                                                 from. agent_obs[..., 0] stays RAW.

Action scaling invariant (schema v2):
  agent_actions[s, r, t, m]
      == agent_actions_raw[s, r, t, m]
         * action_scale[m, (t + rollout_start_month[s, r]) % 12]

  reset() starts the seasonal clock at the SAMPLED state's calendar month, so the
  scale column is the TRUE calendar month, NOT t % 12. Schema v1 files used t % 12
  and are wrong for the ~90% of rollouts that do not start in January; read every
  inference.npz through utils.nb_helper.load_inference, which rejects them.
  Consumers wanting effort comparable across modes should use agent_actions_raw --
  no unscaling by hand.

  base_obs            [n_seeds, n_rollouts, T, 10]  baseline (no agent) state
  base_mye_label      [n_seeds, n_rollouts, T]
  base_nino34_oni     [n_seeds, n_rollouts, T]
  nino34_smooth_months scalar (=3)               ONI convention: events are defined on
                                                 a centered 3-month mean of Nino3.4.
                                                 Recorded so a consumer can assert which
                                                 convention produced the labels.

  xro_stepping        str (schema v6)           "end_state" | "mean_restart"; files
                                                 without it are "mean_restart".

Which series to use (schema v5):
  Event statistics  -> *_mye_label / *_nino34_oni   (ONI, centered 3-month mean)
  Dynamical         -> *_obs[..., 0]                (RAW monthly)
  Use raw monthly series for spectra, cross-spectral phase leads and coherence.
  Lifecycle composites may show the centered Niño3.4 index to match event onset;
  label this explicitly and retain raw monthly values for the other modes.

MYE label encoding:
  0 = Neutral
  1 = Single-year El Niño
  2 = Single-year La Niña
  3 = Multi-year El Niño
  4 = Multi-year La Niña

Notebook recipes:
  nino34_agent  = d['agent_obs'][:, :, :, 0]          # RAW monthly Nino3.4
  nino34_oni    = d['agent_nino34_oni']                # ONI index behind the labels
  tna_agent     = d['agent_obs'][:, :, :, var_names.index('TNA')]
  mye_mask      = d['agent_mye_label'] >= 3            # any MYE month
  lift_per_roll = mye_mask.mean(-1) - (d['base_mye_label'] >= 3).mean(-1)

Alignment note:
  states_traj from simulate_trajectory is shape (T+1, 10) — initial obs prepended.
  We store states_traj[1:] so index t aligns with action t and mye_label t.

Usage:
    uv run scripts/analysis/inference.py --model ensemble
    uv run scripts/analysis/inference.py --model ensemble --n-rollouts 5 --months 120

Seeds are auto-detected from all existing models/{model}_seed*.zip files.
"""
import sys
import json
import time
import argparse
import numpy as np
import multiprocessing as mp
from multiprocessing import cpu_count
from pathlib import Path

repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root))
from utils.parallel import default_workers  # noqa: E402

from utils.model_io import load_environment, resolve_env_config, envconfig_path
from utils.enso_classifier import ONI_SMOOTH_MONTHS
from utils.evaluation import simulate_trajectory
from utils import suppress_warnings
from utils.seeding import discover_seeds
from config import EnvConfig

from utils.nb_helper import INFERENCE_SCHEMA

SPINUP = 12  # months to skip as transient at the start of each rollout. NOTE: reset()
             # starts the seasonal clock at the sampled state's calendar month (not Jan),
             # so bin by TRUE calendar month via rollout_start_month, not step % 12.

# String labels produced by classify_enso_event → int8 encoding
_LABEL_MAP = {
    'Neutral':              0,
    'Single-year El Nino':  1,
    'Single-year La Nina':  2,
    'Multi-year El Nino':   3,
    'Multi-year La Nina':   4,
}


def _encode_classified(classified_array):
    """Convert string classified_event_array [T+1] → int8 [T] (skip index 0)."""
    return np.array([_LABEL_MAP.get(s, 0) for s in classified_array[1:]], dtype=np.int8)


# discover_seeds now lives in utils.seeding (shared with shapley/counterfactual).


def _print_summary(seeds_used, agent_mye_label, base_mye_label, target='multi'):
    # Codes of the target class: 3/4 multi-year, 1/2 single-year (see _LABEL_MAP).
    codes = [1, 2] if target == 'single' else [3, 4]
    tag = 'SYE' if target == 'single' else 'MYE'
    print(f"\n{'='*55}")
    print(f"{'Seed':>6} | {'Agent ' + tag + '%':>10} | {'Base ' + tag + '%':>10} | {'Lift':>8}")
    print(f"{'-'*55}")
    for si, seed in enumerate(seeds_used):
        a_frac = np.isin(agent_mye_label[si], codes).mean() * 100
        b_frac = np.isin(base_mye_label[si], codes).mean() * 100
        print(f"{seed:>6} | {a_frac:>10.1f}% | {b_frac:>10.1f}% | {a_frac - b_frac:>+7.1f}%")
    overall_a = np.isin(agent_mye_label, codes).mean() * 100
    overall_b = np.isin(base_mye_label, codes).mean() * 100
    print(f"{'all':>6} | {overall_a:>10.1f}% | {overall_b:>10.1f}% | {overall_a - overall_b:>+7.1f}%")
    print(f"{'='*55}")


def _worker_seed(wargs):
    """Run all paired rollouts for one trained seed.

    Spawn-safe: heavy imports and model loading happen here, not in the parent.
    The rollout seeds are precomputed by the parent and passed in, so results are
    bit-identical to the serial version and independent of completion order.
    Returns the per-seed arrays for the parent to assemble in seed order.
    """
    si, seed, model_name, r_seeds, T, env_config = wargs
    suppress_warnings()
    model, env, vnames = load_environment(model_name, env_config)

    n_r = len(r_seeds)
    a_obs = np.zeros((n_r, T, 10), dtype=np.float32)
    a_act = np.zeros((n_r, T,  9), dtype=np.float32)
    a_raw = np.zeros((n_r, T,  9), dtype=np.float32)
    a_mye = np.zeros((n_r, T),     dtype=np.int8)
    a_oni = np.zeros((n_r, T),     dtype=np.float32)
    b_obs = np.zeros((n_r, T, 10), dtype=np.float32)
    b_mye = np.zeros((n_r, T),     dtype=np.int8)
    b_oni = np.zeros((n_r, T),     dtype=np.float32)
    a_start = np.zeros(n_r,        dtype=np.int8)  # 0-based calendar month of step 0

    for ri, rs in enumerate(r_seeds):
        sim_a = simulate_trajectory(env, agent=model, num_months=T, seed=rs)
        sim_b = simulate_trajectory(env, agent=None,  num_months=T, seed=rs)
        a_obs[ri] = sim_a['states_traj'][1:].astype(np.float32)
        a_act[ri] = sim_a['actions_traj'].astype(np.float32)
        a_raw[ri] = sim_a['raw_actions_traj'].astype(np.float32)
        a_mye[ri] = _encode_classified(sim_a['classified_event_array'])
        # [1:] to match states_traj/actions alignment, as for the labels.
        a_oni[ri] = sim_a['enso_oni'][1:].astype(np.float32)
        b_obs[ri] = sim_b['states_traj'][1:].astype(np.float32)
        b_mye[ri] = _encode_classified(sim_b['classified_event_array'])
        b_oni[ri] = sim_b['enso_oni'][1:].astype(np.float32)
        # agent & baseline share the same seed -> same start month; record once.
        a_start[ri] = sim_a['month_offset']

    codes = [1, 2] if env.target_event == 'single' else [3, 4]
    af = np.isin(a_mye, codes).mean() * 100
    bf = np.isin(b_mye, codes).mean() * 100
    print(f"  [seed {seed}] done — agent={af:.1f}%  base={bf:.1f}%  lift={af-bf:+.1f}%", flush=True)
    return (si, seed, vnames, a_obs, a_act, a_raw, a_mye, a_oni,
            b_obs, b_mye, b_oni, a_start)


def main():
    parser = argparse.ArgumentParser(description="Unified inference: paired rollouts → raw npz")
    parser.add_argument("--model",       type=str, default="ensemble",
                        help="Ensemble prefix — auto-loads all models/{model}_seed*.zip")
    parser.add_argument("--n-rollouts",  type=int, default=30,
                        help="Paired rollouts per seed")
    parser.add_argument("--months",      type=int, default=1200,
                        help="Simulation months per rollout (T)")
    parser.add_argument("--master-seed", type=int, default=42)
    parser.add_argument("--bounds-scale", type=float, default=None,
                        help="State-bound multiplier used to train the model")
    parser.add_argument("--clip-mode",   type=str, default=None,
                        choices=("both", "pre", "post", "none"),
                        help="State safety clip used to train the model. Defaults to "
                             "EnvConfig.clip_mode. Models trained before clip_mode "
                             "existed (model4..model10) need --clip-mode both "
                             "--bounds-scale 1.0 to reproduce their rollouts.")
    parser.add_argument("--out",         type=str, default=None,
                        help="Output npz path (default: plots/{model}/inference.npz). "
                             "Use it to write a verification run without clobbering.")
    parser.add_argument("--workers",     type=int, default=None,
                        help="Parallel seeds at once (default: Slurm allocation, else cpu_count - 2; use 1 "
                             "for serial). Mirrors shapley/counterfactual_analysis; "
                             "results are identical to serial.")
    args = parser.parse_args()

    suppress_warnings()
    start_time = time.time()

    # Auto-detect all trained seeds from the model files.
    valid_seeds = discover_seeds(args.model)
    if not valid_seeds:
        raise FileNotFoundError(
            f"No models/{args.model}_seed*.zip found — check --model.")

    output_dir = Path("plots") / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else output_dir / "inference.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Config the models were TRAINED under, from the sidecar written by train.py.
    # Falls back (with a warning) to current defaults for models that predate it.
    first_model = f"{args.model}_seed{valid_seeds[0]}"
    env_config = resolve_env_config(first_model)
    cfg_source = (str(envconfig_path(first_model))
                  if envconfig_path(first_model).exists() else "EnvConfig() defaults")

    # An ensemble whose seeds disagree on the physics is not an ensemble.
    for seed in valid_seeds[1:]:
        other_path = envconfig_path(f"{args.model}_seed{seed}")
        if not other_path.exists():
            continue
        other = resolve_env_config(f"{args.model}_seed{seed}")
        mismatched = {k: (getattr(env_config, k), getattr(other, k))
                      for k in ("clip_mode", "bounds_scale", "target_event",
                                "reward_index")
                      if getattr(env_config, k) != getattr(other, k)}
        if mismatched:
            parser.error(
                f"seed {valid_seeds[0]} and seed {seed} of '{args.model}' were trained "
                f"under different settings: {mismatched}. Averaging them is meaningless.")

    # Explicit flags override the sidecar (and are the only way to set these for
    # pre-sidecar models).
    if args.bounds_scale is not None:
        if args.bounds_scale < 1.0:
            parser.error("--bounds-scale must be >= 1.0")
        env_config.bounds_scale = args.bounds_scale
    if args.clip_mode is not None:
        env_config.clip_mode = args.clip_mode
    master_rng = np.random.default_rng(args.master_seed)

    print("=" * 60)
    print("INFERENCE — paired rollouts → raw per-step data")
    print("=" * 60)
    print(f"  model      = {args.model}")
    print(f"  seeds      = {valid_seeds}")
    print(f"  n_rollouts = {args.n_rollouts}")
    print(f"  months     = {args.months}")
    print(f"  clip_mode  = {env_config.clip_mode}")
    print(f"  bounds     = {env_config.bounds_scale}x")
    print(f"  lambda     = {env_config.reward_config['action_penalty_weight']}"
          f"  (action_penalty_weight)")
    print(f"  env config = {cfg_source}")
    print(f"  output     = {out_path}")
    print()

    n_seeds = len(valid_seeds)
    T = args.months
    n_r = args.n_rollouts

    # Pre-allocate
    agent_obs       = np.zeros((n_seeds, n_r, T, 10), dtype=np.float32)
    agent_actions   = np.zeros((n_seeds, n_r, T,  9), dtype=np.float32)
    agent_actions_raw = np.zeros((n_seeds, n_r, T, 9), dtype=np.float32)
    agent_mye_label = np.zeros((n_seeds, n_r, T),     dtype=np.int8)
    agent_nino34_oni = np.zeros((n_seeds, n_r, T),    dtype=np.float32)
    base_obs        = np.zeros((n_seeds, n_r, T, 10), dtype=np.float32)
    base_mye_label  = np.zeros((n_seeds, n_r, T),     dtype=np.int8)
    base_nino34_oni = np.zeros((n_seeds, n_r, T),     dtype=np.float32)
    rollout_seeds   = np.zeros((n_seeds, n_r),         dtype=np.int64)
    rollout_start_month = np.zeros((n_seeds, n_r),     dtype=np.int8)  # 0-based calendar month of step 0

    # Common random numbers ACROSS trained seeds: derive ONE set of rollout seeds
    # from the master RNG and score every model on it. Because each model sees the
    # identical eval draws, differencing across models cancels evaluation-draw noise,
    # so the across-seed spread reflects only the trained weights — not which eval
    # conditions a given model happened to be tested on. (Depends only on
    # --master-seed, so it stays reproducible and order-independent for parallelism.)
    r_seeds = [int(master_rng.integers(0, 2**31)) for _ in range(n_r)]
    worker_args = []
    for si, seed in enumerate(valid_seeds):
        rollout_seeds[si] = r_seeds
        worker_args.append((si, seed, f"{args.model}_seed{seed}", r_seeds, T, env_config))

    n_workers = args.workers if args.workers else default_workers()
    n_workers = min(n_workers, n_seeds)  # no more workers than seeds

    if n_workers > 1:
        print(f"  Parallel across {n_seeds} seeds with {n_workers} workers\n", flush=True)
        with mp.Pool(processes=n_workers) as pool:
            results = pool.map(_worker_seed, worker_args)
    else:
        print("  Serial (workers=1)\n", flush=True)
        results = [_worker_seed(wa) for wa in worker_args]

    # Assemble per-seed results into the pre-allocated arrays (by seed index).
    var_names = None
    for (si, seed, vnames, a_obs, a_act, a_raw, a_mye, a_oni,
         b_obs, b_mye, b_oni, a_start) in results:
        if var_names is None:
            var_names = vnames
        agent_obs[si]       = a_obs
        agent_actions[si]   = a_act
        agent_actions_raw[si] = a_raw
        agent_mye_label[si] = a_mye
        agent_nino34_oni[si] = a_oni
        base_obs[si]        = b_obs
        base_mye_label[si]  = b_mye
        base_nino34_oni[si] = b_oni
        rollout_start_month[si] = a_start

    _print_summary(valid_seeds, agent_mye_label, base_mye_label,
                   target=env_config.target_event)

    np.savez(
        out_path,
        schema_version=INFERENCE_SCHEMA,
        var_names=np.array(var_names),
        action_names=np.array(list(var_names[1:])),
        seeds=np.array(valid_seeds),
        rollout_seeds=rollout_seeds,
        rollout_start_month=rollout_start_month,
        n_rollouts=n_r,
        months=T,
        spinup=SPINUP,
        bounds_scale=env_config.bounds_scale,
        clip_mode=env_config.clip_mode,
        # How XRO was stepped (schema v6): "end_state" (corrected) or "mean_restart"
        # (original, ~half-month-per-step). Ensembles in different physics must not
        # be compared directly; see utils.nb_helper.inference_xro_stepping.
        xro_stepping=env_config.xro_stepping,
        reward_config=json.dumps(env_config.reward_config, sort_keys=True),
        # Event class the agents were trained for; *_mye_label keeps all five
        # classes either way (1/2 single-year, 3/4 multi-year).
        target_event=env_config.target_event,
        reward_index=env_config.reward_index,
        # The [9,12] scale THIS run used. Recorded because EnvConfig.action_scale can
        # change between runs (it was halved historically), and without it a consumer
        # silently rescales old files with today's table.
        action_scale=np.asarray(env_config.action_scale, dtype=np.float64),
        agent_obs=agent_obs,
        agent_actions=agent_actions,
        agent_actions_raw=agent_actions_raw,
        agent_mye_label=agent_mye_label,
        agent_nino34_oni=agent_nino34_oni,
        base_obs=base_obs,
        base_mye_label=base_mye_label,
        base_nino34_oni=base_nino34_oni,
        # Provenance for the event definition. Without this a consumer cannot tell
        # which convention produced *_mye_label, which is exactly how a stale file
        # slips through unnoticed.
        nino34_smooth_months=ONI_SMOOTH_MONTHS,
        nino34_smooth_alignment="centered",
    )
    print(f"\nSaved → {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")

    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\n{'='*60}")
    print(f"INFERENCE COMPLETE — {h}h {m}m {s}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
