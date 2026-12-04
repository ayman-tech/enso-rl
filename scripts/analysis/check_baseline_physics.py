"""Does the zero-action env behave like XRO itself (and like the observations)?

Run from repository root:
  uv run scripts/analysis/check_baseline_physics.py            # 30 x 100-yr runs each
  uv run scripts/analysis/check_baseline_physics.py --runs 8   # quicker

Compares, on the centred 3-month Nino3.4 (first 12 months dropped):
  native XRO            one long XRO.simulate run per member (the reference)
  env end_state         the env with no agent, corrected stepping, configured clip
  env end_state, no clip  same, clip_mode="none" (should equal native XRO)
  env mean_restart      the original stepping (restarts each month from the month mean)
  ORAS5                 observations, 1979-2024
Metrics: multi-year per single-year event, % multi-year, events per century, SD,
lag-6/12/18 autocorrelation, and the calendar month of peak Nino3.4 variance.
Pass/fail compares "end_state, no clip" with native XRO.
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils import suppress_warnings  # noqa: E402
suppress_warnings()
from config import EnvConfig  # noqa: E402
from envs import XROMultiYearEnv  # noqa: E402
from utils.data_processing import load_observational_data, prepare_xro_parameters  # noqa: E402
from utils.enso_classifier import _find_continuous_runs, running_mean, ONI_SMOOTH_MONTHS  # noqa: E402
from XRO.core import XRO  # noqa: E402

SPIN = 12
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def stats(series, months):
    """series: list of ONI arrays; months: matching 0-based calendar-month arrays."""
    sy = my = 0
    for x in series:
        for sign in (1, -1):
            for s, e, length in _find_continuous_runs((sign * x >= .5).astype(int)):
                if s > 0 and e < len(x) - 1:       # complete events only
                    sy += 6 <= length <= 12
                    my += length > 12
    years = sum(len(x) for x in series) / 12

    def acf(lag):
        return float(np.mean([np.corrcoef(x[:-lag], x[lag:])[0, 1] for x in series]))
    allx, allm = np.concatenate(series), np.concatenate(months)
    var_by_month = [allx[allm == m].var() for m in range(12)]
    return dict(years=years, my_per_sy=my / max(sy, 1), my_pct=100 * my / max(sy + my, 1),
                per_century=100 * (sy + my) / years, sd=float(np.mean([x.std() for x in series])),
                acf6=acf(6), acf12=acf(12), acf18=acf(18), peak=int(np.argmax(var_by_month)))


def oni(x):
    return running_mean(np.asarray(x, float), ONI_SMOOTH_MONTHS)


def env_runs(params, train_ds, var_names, n, months, seed0=1000):
    env = XROMultiYearEnv(params=params, train_ds=train_ds, var_names=var_names, max_steps=None)
    zero = np.zeros(9, dtype=np.float32)
    series, cal = [], []
    for r in range(n):
        env.reset(seed=seed0 + r)
        x, m = [float(env.state[0])], [env.month_offset % 12]
        for _ in range(months):
            env.step(zero)
            x.append(float(env.state[0]))
            m.append((env.current_step + env.month_offset) % 12)
        series.append(oni(x)[SPIN:])
        cal.append(np.asarray(m)[SPIN:])
    return series, cal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=30, help="runs (members) per configuration")
    ap.add_argument("--years", type=int, default=100, help="years per run")
    args = ap.parse_args()
    months = 12 * args.years

    cfg = EnvConfig()
    obs_ds, train_ds, var_names, _ = load_observational_data(
        str(ROOT / cfg.data_config["data_path"]), cfg.data_config["train_start"],
        cfg.data_config["train_end"])
    assert var_names[0] == "Nino34"
    model = XRO()

    def params_for(c):
        p = prepare_xro_parameters(model, train_ds, var_names, config=c)
        p["threshold"] = c.threshold
        return p

    res = {}
    t = time.time()
    p0 = params_for(cfg)
    X0 = obs_ds.isel(time=0)[var_names]
    sim = model.simulate(fit_ds=p0["fit_ds"], X0_ds=X0, nyear=args.years, ncopy=args.runs, seed=7)
    nat = sim["Nino34"].transpose("member", "time").values
    cal = np.arange(months) % 12                       # simulate starts in January
    res["native XRO"] = stats([oni(m)[SPIN:] for m in nat], [cal[SPIN:]] * args.runs)
    print(f"native XRO: {time.time() - t:.0f}s", flush=True)

    for label, c in [(f"env end_state ({cfg.clip_mode})", cfg),
                     ("env end_state, no clip", replace(cfg, clip_mode="none")),
                     (f"env mean_restart ({cfg.clip_mode})", replace(cfg, xro_stepping="mean_restart"))]:
        t = time.time()
        res[label] = stats(*env_runs(params_for(c), train_ds, var_names, args.runs, months))
        print(f"{label}: {time.time() - t:.0f}s", flush=True)

    ds = xr.open_dataset(ROOT / cfg.data_config["data_path"])
    res["ORAS5 observed"] = stats([oni(ds["Nino34"].values)], [ds["time"].dt.month.values - 1])

    print(f"\n{'':28s} {'yrs':>5s} {'MY/SY':>6s} {'MY%':>4s} {'ev/100y':>7s} {'SD':>5s} "
          f"{'acf6':>6s} {'acf12':>6s} {'acf18':>6s} {'peak':>5s}")
    for k, v in res.items():
        print(f"{k:28s} {v['years']:5.0f} {v['my_per_sy']:6.2f} {v['my_pct']:4.0f} {v['per_century']:7.1f} "
              f"{v['sd']:5.2f} {v['acf6']:+6.2f} {v['acf12']:+6.2f} {v['acf18']:+6.2f} {MONTH_NAMES[v['peak']]:>5s}")

    nat, new = res["native XRO"], res["env end_state, no clip"]
    month_gap = min((new["peak"] - nat["peak"]) % 12, (nat["peak"] - new["peak"]) % 12)
    checks = [
        ("MY/SY within 0.2 of native", abs(new["my_per_sy"] - nat["my_per_sy"]) <= 0.2),
        ("lag-12 acf within 0.1 of native", abs(new["acf12"] - nat["acf12"]) <= 0.1),
        ("SD within 10% of native", abs(new["sd"] / nat["sd"] - 1) <= 0.10),
        ("peak-variance month within 1 of native", month_gap <= 1),
    ]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("\nAll checks passed." if all(ok for _, ok in checks) else "\nSome checks FAILED.")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
