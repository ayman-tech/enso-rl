"""
Shapley Value Analysis for ENSO RL Agent Actions (ensemble mode).

Computes permutation-sampling Shapley values aggregated across independently
trained seeds; saves results for notebook plotting.

Usage:
    uv run scripts/analysis/shapley_analysis.py --model ensemble \
        --n-runs 30 --months 1200
"""
import sys
import os
import time
import argparse
import numpy as np
import wandb
from datetime import datetime
from pathlib import Path
from scipy import stats as sp_stats
import multiprocessing as mp
from multiprocessing import cpu_count

# Add repo root to path (must precede any repo-local imports)
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root))
from utils.parallel import default_workers  # noqa: E402

from utils import suppress_warnings
from utils.results_io import save_csv
from utils.seeding import discover_seeds

# Fixed variable names — avoids loading PyTorch in main process before fork
ACTION_NAMES = ['WWV', 'NPMM', 'SPMM', 'IOB', 'IOD', 'SIOD', 'TNA', 'ATL3', 'SASD']

METRIC_LABELS = {
    'mye_prob': 'MYE Probability',
    'enso_months': 'Total ENSO Months',
    'avg_reward': 'Average Reward',
}


def compute_metric_from_trajectory(enso_history, threshold, metric, target='multi'):
    """Compute a scalar metric from an ENSO trajectory.

    Args:
        enso_history: List/array of Nino3.4 values
        threshold: ENSO event threshold
        metric: One of 'mye_prob', 'enso_months'
        target: Event class 'mye_prob*' scores ('multi' or 'single'; see
            EnvConfig.target_event)

    Returns:
        float: Metric value
    """
    from utils.enso_classifier import (ONI_SMOOTH_MONTHS, classify_enso_event,
                                       mye_fraction_by_phase, running_mean)
    enso = np.array(enso_history)

    if metric in ('mye_prob', 'mye_prob_el_nino', 'mye_prob_la_nina'):
        classified = classify_enso_event(enso, threshold=threshold,
                                         smooth_window=ONI_SMOOTH_MONTHS)
        phase = mye_fraction_by_phase(classified, target=target)
        return {'mye_prob': phase['total'], 'mye_prob_el_nino': phase['el_nino'],
                'mye_prob_la_nina': phase['la_nina']}[metric]

    if metric == '_unused_legacy_mye':
        classified = classify_enso_event(enso, threshold=threshold,
                                         smooth_window=ONI_SMOOTH_MONTHS)
        mye_months = np.sum(
            (classified == 'Multi-year El Nino') | (classified == 'Multi-year La Nina')
        )
        return mye_months / len(classified)

    elif metric == 'enso_months':
        # Same ONI index as the event metrics above, so the two cannot disagree.
        return float(np.sum(np.abs(running_mean(enso, ONI_SMOOTH_MONTHS)) >= threshold))

    raise ValueError(f"Unknown metric: {metric}")


def load_environment(model_path: str):
    """Load trained model and create environment."""
    from stable_baselines3 import PPO
    from config import EnvConfig
    from utils.data_processing import load_observational_data, prepare_xro_parameters
    from envs import XROMultiYearEnv
    from XRO.core import XRO

    from utils.model_io import resolve_env_config

    # The config the model was trained under (target event, reward index, obs size).
    env_config = resolve_env_config(model_path)
    model_path_str = model_path
    if not model_path_str.endswith('.zip'):
        model_path_str += '.zip'
    if not model_path_str.startswith('models'):
        model_path_str = f'models/{model_path_str}'

    model_path = Path(model_path_str)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    obs_ds, train_ds, var_names, bounds = load_observational_data(
        env_config.data_config["data_path"],
        env_config.data_config["train_start"],
        env_config.data_config["train_end"]
    )

    model_xro = XRO()
    params = prepare_xro_parameters(model_xro, train_ds, var_names,
                                    config=env_config)
    params['threshold'] = env_config.threshold

    env = XROMultiYearEnv(
        params=params, train_ds=train_ds,
        var_names=var_names, max_steps=env_config.max_steps
    )

    model = PPO.load(str(model_path), env=env)
    return model, env


def simulate_with_coalition(env, model, coalition_mask, num_months, seed, metric):
    """
    Simulate with only a subset of actions active.
    Actions outside the coalition are clamped to zero.

    Args:
        env: Environment
        model: Trained PPO model
        coalition_mask: Boolean array [9]. True = action active.
        num_months: Simulation duration
        seed: Random seed for env.reset()
        metric: Value function - 'mye_prob', 'enso_months', or 'avg_reward'

    Returns:
        float: Metric value from the simulation
    """
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    enso_history = [float(env.state[0])]

    for step in range(num_months):
        action, _ = model.predict(obs, deterministic=True)
        action = action * coalition_mask.astype(np.float32)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        enso_history.append(float(env.state[0]))

    if metric == 'avg_reward':
        return total_reward / num_months

    return compute_metric_from_trajectory(enso_history, env.threshold, metric,
                                          target=env.target_event)


def compute_shapley_for_seed(env, model, num_months, n_permutations, seed, metric='mye_prob'):
    """
    Compute Shapley values for a single seed via permutation sampling.

    Args:
        env: Environment
        model: Trained model
        num_months: Months per simulation
        n_permutations: Number of random permutations
        seed: Seed for env.reset() (shared across all coalition evaluations)
        metric: Value function metric

    Returns:
        np.ndarray: Shapley values for this seed [9]
        np.ndarray: Per-permutation marginals [n_permutations, 9]
    """
    n_actions = 9
    all_marginals = np.zeros((n_permutations, n_actions))

    for perm_idx in range(n_permutations):
        perm = np.random.permutation(n_actions)

        prev_value = simulate_with_coalition(
            env, model,
            coalition_mask=np.zeros(n_actions, dtype=bool),
            num_months=num_months, seed=seed, metric=metric
        )

        for pos in range(n_actions):
            feature_idx = perm[pos]
            coalition = np.zeros(n_actions, dtype=bool)
            coalition[perm[:pos + 1]] = True

            current_value = simulate_with_coalition(
                env, model, coalition_mask=coalition,
                num_months=num_months, seed=seed, metric=metric
            )
            all_marginals[perm_idx, feature_idx] = current_value - prev_value
            prev_value = current_value

    shapley_values = all_marginals.mean(axis=0)
    return shapley_values, all_marginals


def simulate_coalition_phase_metrics(env, model, coalition_mask, num_months, seed):
    """Run ONE coalition rollout and read every phase metric from it.

    The rollout trajectory does not depend on which metric is scored, so the
    three phase fractions (total / el_nino / la_nina) are all obtained from a
    single classification of one trajectory (see mye_fraction_by_phase). This is
    the core of the phase-fusion optimization: it replaces the three separate
    rollouts the ensemble path used to run (one per phase) with a single rollout,
    cutting the physics cost ~3x. Numerically it is identical to calling
    compute_metric_from_trajectory once per phase on the same trajectory.

    Returns dict {'total', 'el_nino', 'la_nina'} of multi-year fractions, plus
    {'count_total', 'count_el_nino', 'count_la_nina'} of multi-year events per
    century, both read from the same classified rollout.
    """
    from utils.enso_classifier import (ONI_SMOOTH_MONTHS, classify_enso_event,
                                       mye_event_rate_by_phase, mye_fraction_by_phase)

    obs, _ = env.reset(seed=seed)
    enso_history = [float(env.state[0])]
    for _step in range(num_months):
        action, _ = model.predict(obs, deterministic=True)
        action = action * coalition_mask.astype(np.float32)
        obs, _reward, _terminated, _truncated, _ = env.step(action)
        enso_history.append(float(env.state[0]))

    classified = classify_enso_event(np.asarray(enso_history), threshold=env.threshold,
                                     smooth_window=ONI_SMOOTH_MONTHS)
    out = mye_fraction_by_phase(classified, target=env.target_event)
    # [1:] drops the initial-state label so month indexing matches inference.npz.
    events = mye_event_rate_by_phase(classified[1:], target=env.target_event)
    out.update({f'count_{k}': v for k, v in events.items()})
    return out


def compute_shapley_phases_for_seed(env, model, num_months, n_permutations, seed):
    """Permutation-sampling Shapley for one env seed, all phases at once.

    Uses ONE set of permutations and ONE rollout per coalition, reading every
    phase metric from that rollout (fusion). Sharing permutations and the env
    seed across phases is "common random numbers": besides the 3x speedup it also
    cancels cross-phase sampling noise. The empty-coalition baseline is
    deterministic for a fixed seed, so it is computed once per permutation set
    instead of being re-simulated inside every permutation.

    Returns dict {phase: shapley_array[9]} for the occupancy phases
    (total / el_nino / la_nina) and the event-count phases (COUNT_PHASES).
    """
    n_actions = 9
    phases = tuple(PHASE_METRICS.keys()) + COUNT_PHASES
    marginals = {p: np.zeros((n_permutations, n_actions)) for p in phases}

    # Baseline (empty coalition) is identical for a fixed seed -> compute once.
    base = simulate_coalition_phase_metrics(
        env, model, np.zeros(n_actions, dtype=bool), num_months, seed
    )

    for perm_idx in range(n_permutations):
        perm = np.random.permutation(n_actions)
        prev = base
        for pos in range(n_actions):
            feature_idx = perm[pos]
            coalition = np.zeros(n_actions, dtype=bool)
            coalition[perm[:pos + 1]] = True

            current = simulate_coalition_phase_metrics(
                env, model, coalition, num_months, seed
            )
            for p in phases:
                marginals[p][perm_idx, feature_idx] = current[p] - prev[p]
            prev = current

    return {p: marginals[p].mean(axis=0) for p in phases}


def _worker_shapley(args):
    """
    Worker function for multiprocessing.
    Each worker loads its own model/env to avoid shared state issues.
    All heavy imports (PyTorch, SB3) happen here, not in the main process.
    """
    run_idx, seed, model_path, num_months, n_permutations, metric, perm_seed = args

    from utils import suppress_warnings
    suppress_warnings()
    np.random.seed(perm_seed)

    model, env = load_environment(model_path)

    sv, marginals = compute_shapley_for_seed(
        env, model, num_months, n_permutations, seed, metric=metric
    )

    top_idx = np.argmax(np.abs(sv))
    print(f"  [Worker] Run {run_idx+1} (seed={seed}) done — top: {ACTION_NAMES[top_idx]} (SV={sv[top_idx]:+.6f})", flush=True)

    return run_idx, sv, marginals


def compute_statistics(shapley_per_run, action_names):
    """
    Compute paired-run statistics on Shapley values.

    Args:
        shapley_per_run: [N_RUNS, 9] Shapley values per run
        action_names: list of action names

    Returns:
        list of dicts with per-feature statistics
    """
    n_runs = shapley_per_run.shape[0]
    stats = []

    for i, name in enumerate(action_names):
        values = shapley_per_run[:, i]
        mean_sv = values.mean()
        std_sv = values.std(ddof=1)
        se_sv = std_sv / np.sqrt(n_runs)
        ci_95 = sp_stats.t.ppf(0.975, df=n_runs - 1) * se_sv

        # t-test: is Shapley value significantly different from 0?
        t_stat = mean_sv / se_sv if se_sv > 0 else 0
        p_value = 2 * sp_stats.t.sf(abs(t_stat), df=n_runs - 1)

        stats.append({
            'feature': name,
            'mean': mean_sv,
            'std': std_sv,
            'ci_95': ci_95,
            'p_value': p_value,
        })

    return stats


PHASE_METRICS = {'total': 'mye_prob', 'el_nino': 'mye_prob_el_nino',
                 'la_nina': 'mye_prob_la_nina'}
# Event-frequency counterparts of the occupancy phases (events per century). Saved
# under these names (mean_count_total, q_count_el_nino, ...) so the occupancy keys
# stay unchanged.
COUNT_PHASES = ('count_total', 'count_el_nino', 'count_la_nina')


# Per-process cache: trained seed -> (model, env, global-RNG state right after load).
# Workers are reused across tasks, so each process loads a given seed's model once.
_SEED_CACHE = {}


def _load_seed(s, model_name, master_seed):
    """Load (model, env) for trained seed `s` once per process.

    Mirrors the original per-seed worker exactly: seed np.random from the trained
    seed, THEN load (in case loading touches the global RNG), and remember the
    resulting RNG state. Every run of this seed starts its permutation stream from
    that state, so results match the old one-worker-per-seed loop bit-for-bit.
    """
    if s not in _SEED_CACHE:
        np.random.seed(master_seed + 1 + s)
        try:
            model, env = load_environment(model_name)
        except FileNotFoundError:
            _SEED_CACHE[s] = None
            return None
        _SEED_CACHE[s] = (model, env, np.random.get_state())
    return _SEED_CACHE[s]


def _worker_shapley_run(task):
    """Worker: one (trained seed, env run) pair -> Shapley per feature, every phase.

    The unit of parallel work is a single run (not a whole seed), so up to
    n_seeds * n_runs workers can be busy at once instead of n_seeds.

    Reproducibility: originally each trained seed ran its runs sequentially from
    one np.random stream seeded with master_seed + 1 + s. The only global-RNG
    draws inside a run are the n_permutations np.random.permutation(9) calls
    (env randomness uses the env's own generators, reseeded on every reset, and
    XRO's global-RNG noise draws are snapshot/restored in utils/physics.py). So
    run `ri` starts from the post-load state advanced by ri * n_permutations
    permutation draws; replaying those draws reproduces the sequential stream
    exactly, independent of execution order or worker count.

    Phase fusion: every run scores all phases from ONE set of rollouts
    (compute_shapley_phases_for_seed). Returns (seed, ri, {phase: sv[9]}) or
    (seed, ri, None) if the model is missing.
    """
    s, ri, model_name, months, n_permutations, master_seed, es = task

    from utils import suppress_warnings
    suppress_warnings()

    loaded = _load_seed(s, model_name, master_seed)
    if loaded is None:
        return s, ri, None
    model, env, post_load_state = loaded

    np.random.set_state(post_load_state)
    for _ in range(ri * n_permutations):  # replay earlier runs' permutation draws
        np.random.permutation(len(ACTION_NAMES))

    sv_phase = compute_shapley_phases_for_seed(env, model, months, n_permutations, es)
    return s, ri, sv_phase


def run_ensemble(args, output_dir):
    """Cross-seed, phase-resolved Shapley: per-seed mean SV -> CIs across seeds.

    Work is split into (trained seed, env run) tasks and parallelized across
    processes (--workers; default: Slurm allocation, else cpu_count-2; 1 = serial). Permutation sampling
    is seeded deterministically per trained seed and replayed per run (see
    _worker_shapley_run), so serial and parallel paths with any worker count
    produce identical results; aggregation happens here in deterministic order.
    Saves shapley_ensemble.npz for the convergence figure (Part D).
    """
    from scipy.stats import t as t_dist
    from utils.nb_helper import _fdr, _ttest_zero_p
    phases = list(PHASE_METRICS.keys())
    count_phases = list(COUNT_PHASES)
    all_phases = phases + count_phases
    per_seed = {p: [] for p in all_phases}
    used = []
    feat = ACTION_NAMES

    env_rng = np.random.default_rng(args.master_seed)
    env_seeds = [int(env_rng.integers(0, 2**31)) for _ in range(args.n_runs)]

    # One task per (trained seed, env run): n_seeds * n_runs independent units.
    tasks = [(s, ri, f"{args.model}_seed{s}", args.months, args.n_permutations,
              args.master_seed, es)
             for s in args.seeds for ri, es in enumerate(env_seeds)]

    n_workers = args.workers if args.workers else default_workers()
    n_workers = min(n_workers, len(tasks))  # no more workers than tasks

    results = []
    if n_workers > 1:
        print(f"  Parallel: {len(tasks)} tasks ({len(args.seeds)} seeds x "
              f"{args.n_runs} runs) on {n_workers} workers", flush=True)
        with mp.Pool(processes=n_workers) as pool:
            for r in pool.imap_unordered(_worker_shapley_run, tasks, chunksize=1):
                results.append(r)
                print(f"  [{len(results)}/{len(tasks)}] seed={r[0]} run={r[1]} done",
                      flush=True)
    else:
        print(f"  Serial (workers=1): {len(tasks)} tasks", flush=True)
        for t in tasks:
            results.append(_worker_shapley_run(t))

    # Per-seed mean over runs, assembled in run order (independent of completion
    # order), so it is numerically identical to the sequential per-seed loop.
    by_task = {(s, ri): out for s, ri, out in results}
    for s in args.seeds:
        runs = [by_task[(s, ri)] for ri in range(args.n_runs)]
        out = None
        if all(r is not None for r in runs):
            out = {p: np.stack([r[p] for r in runs]).mean(axis=0) for p in all_phases}
        if out is None:
            print(f"  [skip] models/{args.model}_seed{s}.zip not found", flush=True)
            continue
        for p in all_phases:
            per_seed[p].append(out[p])
        used.append(s)
        print(f"  seed={s} done", flush=True)

    if not used:
        raise FileNotFoundError("No ensemble models found (scripts/train_ensemble.py first).")

    n_seeds = len(used)
    save_kw = {'features': np.array(feat), 'phases': np.array(phases),
               'count_phases': np.array(count_phases),
               'seeds': np.array(used), 'n_runs': args.n_runs,
               'months': args.months, 'n_permutations': args.n_permutations}
    for p in all_phases:
        M = np.vstack(per_seed[p])
        mean = M.mean(axis=0)
        ci = (t_dist.ppf(0.975, df=n_seeds - 1) * M.std(axis=0, ddof=1) / np.sqrt(n_seeds)
              if n_seeds > 1 else np.zeros_like(mean))
        pvals = _ttest_zero_p(M)
        save_kw[f'mean_{p}'] = mean
        save_kw[f'ci_{p}'] = ci
        save_kw[f'p_{p}'] = pvals
        save_kw[f'per_seed_{p}'] = M  # [n_seeds, n_features] — for seed-stability plots

    # Benjamini-Hochberg across a WHOLE family (n_features x n_phases tests). One
    # test per (mode, phase) means raw p overstates significance across the family.
    # Occupancy and event count are corrected as two separate families: count is a
    # secondary metric, and pooling it would weaken the occupancy results.
    for family, label in ((phases, 'ΔP(MYE)'), (count_phases, 'Δ events/century')):
        _P = np.vstack([save_kw[f'p_{p}'] for p in family])
        _Q = _fdr(_P)
        for _i, p in enumerate(family):
            save_kw[f'q_{p}'] = _Q[_i]
            print(f"\n  === Shapley {label} — {p} (N={n_seeds} seeds, BH-FDR) ===")
            for fi in np.argsort(save_kw[f'mean_{p}'])[::-1]:
                q = _Q[_i, fi]
                sig = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"
                print(f"    {feat[fi]:<10} {save_kw[f'mean_{p}'][fi]:+.5f} "
                      f"± {save_kw[f'ci_{p}'][fi]:.5f}  p={save_kw[f'p_{p}'][fi]:.4f} "
                      f"q={q:.4f}  {sig}")
        print(f"\n  significant ({label}): raw p<0.05 = {(_P < 0.05).sum()}/{_P.size}  ->  "
              f"BH-FDR q<0.05 = {(_Q < 0.05).sum()}/{_Q.size}")

    # Event class the occupancy deltas score, from the trained models' sidecar.
    from utils.model_io import resolve_env_config
    save_kw['target_event'] = resolve_env_config(
        f"{args.model}_seed{args.seeds[0]}").target_event
    np.savez(output_dir / 'shapley_ensemble.npz', **save_kw)
    print(f"\n  Saved {output_dir / 'shapley_ensemble.npz'}")

    # Tidy CSVs alongside the npz (survive lost logs; easy notebook loading).
    summary_rows, per_seed_rows = [], []
    for p in phases:
        for fi, feature in enumerate(feat):
            summary_rows.append({'phase': p, 'feature': feature,
                                 'mean_shapley': float(save_kw[f'mean_{p}'][fi]),
                                 'ci95': float(save_kw[f'ci_{p}'][fi]),
                                 'p': float(save_kw[f'p_{p}'][fi]),
                                 'q_fdr': float(save_kw[f'q_{p}'][fi])})
            for si, s in enumerate(used):
                per_seed_rows.append({'phase': p, 'seed': int(s), 'feature': feature,
                                      'shapley': float(save_kw[f'per_seed_{p}'][si, fi])})
    save_csv(output_dir / 'shapley_ensemble.csv', summary_rows)
    save_csv(output_dir / 'shapley_ensemble_per_seed.csv', per_seed_rows)

    # Event-count results in their own CSVs, so the occupancy files keep their shape.
    count_rows, count_seed_rows = [], []
    for p in count_phases:
        for fi, feature in enumerate(feat):
            count_rows.append({'phase': p.removeprefix('count_'), 'feature': feature,
                               'mean_shapley_events_per_century': float(save_kw[f'mean_{p}'][fi]),
                               'ci95': float(save_kw[f'ci_{p}'][fi]),
                               'p': float(save_kw[f'p_{p}'][fi]),
                               'q_fdr': float(save_kw[f'q_{p}'][fi])})
            for si, s in enumerate(used):
                count_seed_rows.append({'phase': p.removeprefix('count_'), 'seed': int(s),
                                        'feature': feature,
                                        'shapley_events_per_century': float(save_kw[f'per_seed_{p}'][si, fi])})
    save_csv(output_dir / 'shapley_ensemble_count.csv', count_rows)
    save_csv(output_dir / 'shapley_ensemble_count_per_seed.csv', count_seed_rows)


def main():
    # Use 'spawn' to avoid PyTorch fork deadlocks on Linux
    mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser(description="Shapley Value Analysis (ensemble)")
    parser.add_argument("--model", type=str, default="ensemble", help="Ensemble model prefix")
    parser.add_argument("--months", type=int, default=600, help="Simulation months per evaluation")
    parser.add_argument("--n-runs", type=int, default=30, help="Independent paired runs per seed")
    parser.add_argument("--n-permutations", type=int, default=20, help="Permutations per run")
    parser.add_argument("--master-seed", type=int, default=42, help="Master random seed")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel workers (default: Slurm allocation, else cpu_count - 2; use 1 for serial)")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable W&B logging")
    args = parser.parse_args()

    # Ensemble members are always auto-detected from disk.
    args.seeds = discover_seeds(args.model)
    if not args.seeds:
        raise SystemExit(f"No models found matching models/{args.model}_seed*.zip")
    print(f"Auto-detected {len(args.seeds)} seed(s): {args.seeds}")

    suppress_warnings()
    np.random.seed(args.master_seed)
    out = Path("plots") / args.model / "shapley"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("SHAPLEY — ENSEMBLE (cross-seed, phase-resolved)", flush=True)
    print("=" * 70, flush=True)
    start_time = time.time()

    run_ensemble(args, out)

    elapsed = time.time() - start_time
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\n{'='*70}")
    print(f"SHAPLEY ANALYSIS COMPLETE — Total time: {hours}h {minutes}m {seconds}s")
    print(f"{'='*70}")

    elapsed = time.time() - start_time
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\n{'=' * 70}")
    print(f"SHAPLEY ANALYSIS COMPLETE — Total time: {hours}h {minutes}m {seconds}s")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
