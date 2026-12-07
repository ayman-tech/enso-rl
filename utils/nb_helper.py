"""
Shared constants and helper functions for the ENSO-RL analysis notebooks.

Imported by both:
  - notebooks/analysis.ipynb       (simulation / behavior figures, uses inference.npz)
  - notebooks/analysis_xai.ipynb   (driver-attribution figures, uses per-method npz)

Keeping these here avoids duplicating the setup logic across the two notebooks.
"""
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

# Phase keys, display labels, and plot colors used across every figure.
PHASES       = ["total", "el_nino", "la_nina"]
PHASE_LABELS = {"total": "Total MYE", "el_nino": "Multi-year El Niño", "la_nina": "Multi-year La Niña"}
# One phase palette for the whole paper: El Nino is ALWAYS red, La Nina ALWAYS blue.
PHASE_COLORS = {"total": "#6A3D9A", "el_nino": "#C1524E", "la_nina": "#4878CF"}

# PHASE_COLORS: red and blue must mean El Nino and La Nina everywhere in the paper and
METHOD_COLORS  = {"counterfactual": "#4D4D4D", "shapley": "#E08214",
                  "interventional": "#01665E"}
SIGN_COLORS    = {"pos": "#E08214", "neg": "#01665E"}   # sustain / brake
NS_COLOR       = "#cccccc"                              # not significant, all figures
DIVERGING_CMAP = "BrBG"                                 # signed heatmaps (not RdBu)
XRO_MODES    = ["WWV", "NPMM", "SPMM", "IOB", "IOD", "SIOD", "TNA", "ATL3", "SASD"]
SPINUP       = 12  # months skipped for seasonality binning (fixed by XRO env)

# Int8 MYE-label masks (encoding from inference.py: 3 = Multi-year El Niño, 4 = La Niña)
PHASE_MASKS = {
    'total':   lambda l: l >= 3,
    'el_nino': lambda l: l == 3,
    'la_nina': lambda l: l == 4,
}
# Same masks for single-year archives (1 = Single-year El Niño, 2 = La Niña). Pick
# with phase_masks(d['target_event']) so a notebook scores the class trained for.
SY_PHASE_MASKS = {
    'total':   lambda l: (l == 1) | (l == 2),
    'el_nino': lambda l: l == 1,
    'la_nina': lambda l: l == 2,
}


def phase_masks(target='multi'):
    """Label masks for an archive's target class ('multi' or 'single')."""
    return SY_PHASE_MASKS if str(target) == 'single' else PHASE_MASKS


ROOT = Path(__file__).resolve().parents[1]


def target_of(npz_or_path):
    """Event class an archive was produced for; 'multi' if it predates the field."""
    d = np.load(npz_or_path, allow_pickle=True) if isinstance(npz_or_path, (str, Path)) \
        else npz_or_path
    return str(d['target_event']) if 'target_event' in d.files else 'multi'


def target_of_model(prefix):
    """Event class an ensemble was trained for.

    Reads plots/<prefix>/inference.npz, else seed 0's envconfig sidecar (models are
    often not copied back from the cluster). Warns before falling back to 'multi'.
    """
    archive = ROOT / "plots" / prefix / "inference.npz"
    if archive.exists():
        return target_of(archive)
    sidecar = next((p for p in (ROOT / "models" / prefix / f"{prefix}_seed0_envconfig.json",
                                ROOT / "models" / f"{prefix}_seed0_envconfig.json") if p.exists()),
                   None)
    if sidecar is not None:
        return json.loads(sidecar.read_text()).get('target_event', 'multi')
    warnings.warn(f"No inference.npz or envconfig for {prefix!r}; assuming multi-year.",
                  stacklevel=2)
    return 'multi'


def target_spec(target='multi'):
    """Everything a notebook needs to switch between multi-year and single-year runs.

    codes / other_codes -- label codes of the target class and of the other class
    masks, labels       -- phase_masks(target) and the matching PHASE_LABELS
    prefix, abbr        -- 'Multi-year'/'MY' or 'Single-year'/'SY' for titles
    band                -- event length range of the class in months (None = open)
    """
    single = str(target) == 'single'
    my, sy = {'el_nino': 3, 'la_nina': 4}, {'el_nino': 1, 'la_nina': 2}
    prefix, abbr = ('Single-year', 'SY') if single else ('Multi-year', 'MY')
    return {
        'target': 'single' if single else 'multi',
        'codes': sy if single else my,
        'other_codes': my if single else sy,
        'masks': phase_masks(target),
        'prefix': prefix,
        'abbr': abbr,
        'labels': {'total': f'Total {abbr}E', 'el_nino': f'{prefix} El Niño',
                   'la_nina': f'{prefix} La Niña'},
        'band': (6, 12) if single else (13, None),
    }


def figs_dir(name):
    """Paper-figure folder: one flat figs/ for every model, uploaded to Overleaf as is.
    Notebooks keep single- and multi-year exports apart by name, not folder: single-year
    figures add a "_single" suffix (FIG_SUFFIX in each notebook's setup cell). `name` is
    kept so existing calls still work."""
    out = ROOT / "figs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _zscore(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else x - x.mean()


def _sig_stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _fdr(pvals):
    """Benjamini-Hochberg FDR-adjusted p-values (q-values) for a whole test family.

    The driver figures run one t-test per (mode, phase) -- 9 x 3 = 27 per analysis --
    so raw p-values overstate significance across the family: at alpha=0.05 roughly one
    of 27 is expected to pass by chance alone. BH controls the expected proportion of
    false discoveries among the calls actually made, which is the right criterion here
    (we want a reliable driver *set*, not protection against a single false positive,
    which is what the far stricter Bonferroni gives).

    Pass every p-value in the family AT ONCE -- all phases together, not phase by phase.
    Correcting within a phase would leave the across-phase family uncontrolled.

    Args:
        pvals: array-like of raw p-values; shape is preserved in the return value.

    Returns:
        np.ndarray of q-values, same shape as `pvals`.
    """
    p = np.asarray(pvals, float)
    flat = p.ravel()
    n = flat.size
    order = np.argsort(flat)
    q = np.empty(n)
    # BH step-up: q_(i) = min_{j >= i} ( n/j * p_(j) ), enforced by a reverse cumulative
    # minimum so q stays monotone in p.
    q[order] = np.minimum.accumulate(
        (flat[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0.0, 1.0).reshape(p.shape)


def _ttest_zero_p(M):
    """One-sample t-test p-values against zero, one per column of M [n_seeds, n_features].

    A column with no spread across seeds has an undefined t statistic, so scipy
    returns NaN -- and a single NaN makes _fdr return NaN for the WHOLE family.
    That is common for integer metrics such as event counts, where a weak mode can
    change the count by exactly 0 in every seed. Such columns get p = 1 when the
    constant is 0 (no effect) and p = 0 when it is non-zero (the same effect in
    every seed). All other columns are unchanged. Returns ones for a single seed.
    """
    from scipy.stats import ttest_1samp
    M = np.asarray(M, float)
    if M.shape[0] < 2:
        return np.ones(M.shape[1])
    p = np.array([ttest_1samp(M[:, fi], 0).pvalue for fi in range(M.shape[1])])
    flat = np.ptp(M, axis=0) == 0
    p[flat] = np.where(M[0, flat] == 0, 1.0, 0.0)
    return p


def _add_sig_labels(ax, x_positions, values, pvals, cis=None, offset_frac=0.05):
    """Annotate a bar chart with significance stars, clear of the error whiskers.

    Labels sit beyond the WHISKER TIP (value +/- ci), not the bar top. Placing them at
    the bar top -- as this did previously -- drops the star on its own error bar
    whenever the CI is wide, which is exactly the case where the reader most needs to
    see both. Pass `cis` whenever the bars are drawn with `yerr`; omitting it falls
    back to bar-top placement, so existing callers are unaffected.

    The y-limits are widened to fit whatever was drawn, so labels are never clipped.

    Args:
        ax: target axes.
        x_positions: bar x centres.
        values: bar heights, in the same order.
        pvals: p- (or q-) values used to pick the star, same order.
        cis: half-width of each error bar, same order. None -> treated as zeros.
        offset_frac: gap between whisker tip and label, as a fraction of the y-range.
    """
    values = np.asarray(values, float)
    cis = np.zeros_like(values) if cis is None else np.abs(np.asarray(cis, float))
    lo, hi = ax.get_ylim()
    offset = (hi - lo) * offset_frac
    ymin, ymax = lo, hi
    for xi, val, p, ci in zip(x_positions, values, pvals, cis):
        up = val >= 0
        tip = val + ci if up else val - ci      # outer end of the whisker
        y = tip + offset if up else tip - offset
        ax.text(xi, y, _sig_stars(p), ha="center", va="bottom" if up else "top",
                fontsize=9, fontweight="bold")
        ymax = max(ymax, y + offset)            # headroom for the glyph itself
        ymin = min(ymin, y - offset)
    ax.set_ylim(ymin, ymax)


def _mean_ci(arr):
    """Mean and 95% CI (t-distribution) across seeds."""
    n = len(arr)
    ci = t_dist.ppf(0.975, df=n - 1) * arr.std(ddof=1) / np.sqrt(n)
    return arr.mean(), ci


# --- Figure output ---------------------------------------------------------
# Every figure in this project is LINE ART (lines, bars, fill_between, small
# scatters, text). Vector output stays sharp at any zoom; a 300-dpi raster does not,
# and reviewers zoom. PDF is therefore the submission format.
#
# pdf.fonttype: matplotlib defaults to 3 (Type 3), which many journal production
# systems reject and some viewers render badly. 42 = TrueType, which is what you want.
# This is the single setting that makes a PDF switch worth doing.
SAVE_FORMATS = ("pdf",)   # PDF only -- paper/results.tex references figs/*.pdf.
                          # Add "png" here if you want raster previews alongside.

PAPER_RC = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,     # only affects PNG and any rasterized artist
}


def apply_paper_style(**overrides):
    """Apply the publication rcParams (call once in a notebook's setup cell)."""
    import matplotlib.pyplot as plt
    rc = dict(PAPER_RC)
    rc.update(overrides)
    plt.rcParams.update(rc)
    return rc


def save_fig(fig, path, formats=SAVE_FORMATS, **kwargs):
    """Save `fig` once per format, vector first.

    `path` may carry any extension (or none) -- it is replaced per format, so call
    sites can keep their existing '...png' paths unchanged.

    Font types are forced here rather than relying on the notebook's setup cell,
    so a figure can never be written with Type 3 fonts by accident.
    """
    import matplotlib as mpl
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42

    path = Path(path)
    kwargs.setdefault("bbox_inches", "tight")
    kwargs.setdefault("dpi", 300)

    written = []
    for ext in formats:
        out = path.with_suffix(f".{ext}")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, **kwargs)
        written.append(out)
    return written


def _load_npz(path):
    """Load npz and return as a dict-like NpzFile (supports 'key in d.files')."""
    return np.load(path, allow_pickle=True)


# inference.npz schema history:
#   v1 -- 'agent_actions' scaled by step % 12 (WRONG for any rollout not starting in
#         January, i.e. ~90% of them); no 'agent_actions_raw'.
#   v2 -- 'agent_actions' scaled at the TRUE calendar month (step + rollout_start_month)
#         % 12, and 'agent_actions_raw' (policy output in [-1, 1]) stored alongside.
#   v3 -- 'reward_config' recorded, so a file says which reward weights the run was
#         trained under.
#   v4 -- events are defined on the ONI convention: '*_mye_label' is computed from a
#         TRAILING 3-month mean of Nino3.4, stored as '*_nino34_oni', with the window
#         recorded in 'nino34_smooth_months'. '*_obs[..., 0]' remains RAW monthly.
#
#   v5 -- centered three-month event index; explicit smoothing alignment metadata.
# WRITER version -- what inference.py stamps on new files.
INFERENCE_SCHEMA = 6  # v6: records xro_stepping (v5 files stay loadable)
# Reject old conventions rather than silently mixing event dates across analyses.
MIN_INFERENCE_SCHEMA = 5


def load_inference(path, require=MIN_INFERENCE_SCHEMA):
    """Load inference.npz, refusing schema versions with the month-offset action bug.

    The dangerous direction is an old npz read by a migrated notebook: the actions
    would be silently mis-scaled and every conditional average (event composites,
    per-phase KDEs) would be biased by up to ~20%. Fail loudly instead.
    """
    d = np.load(path, allow_pickle=True)
    version = int(d['schema_version']) if 'schema_version' in d.files else 1
    if version < require:
        raise ValueError(
            f"{path} is inference.npz schema v{version}, need v{require}.\n"
            f"  v1 scaled 'agent_actions' by step % 12 instead of the true calendar "
            f"month, and has no 'agent_actions_raw'.\n"
            f"  v2/v3 defined events on the RAW monthly Nino3.4; v4 uses the ONI "
            f"convention (trailing 3-month mean), so their event labels are not "
            f"comparable. v5 uses centered means; v4 archives must be migrated.\n"
            f"  Migrate v4: python scripts/analysis/center_inference.py {path}\n"
            f"  Regenerate it:  uv run scripts/analysis/inference.py --model <name>\n"
            f"  (models predating clip_mode need --clip-mode both --bounds-scale 1.0)"
        )
    if version >= 5 and str(d['nino34_smooth_alignment']) != 'centered':
        raise ValueError(f"{path}: schema v5 requires centered event smoothing")
    return d


def inference_smooth_months(d):
    """Running-mean window the event labels in `d` were computed with.

    Returns 1 for files written before schema v4, where '*_mye_label' was
    thresholded on the raw monthly index. Use this to assert which event
    definition a figure is reading rather than assuming it.
    """
    if 'nino34_smooth_months' not in d.files:
        return 1
    return int(d['nino34_smooth_months'])


def inference_xro_stepping(d):
    """XRO stepping the rollouts in `d` were simulated with.

    Files written before schema v6 predate the "end_state" correction, so they are
    "mean_restart". Assert equality before combining two ensembles in one figure.
    """
    if 'xro_stepping' not in d.files:
        return 'mean_restart'
    return str(d['xro_stepping'])


def inference_reward_config(d):
    """Reward weights the run used; {} for files written before schema v3.

    An empty dict means "not recorded", NOT "no penalties" -- a v2 file was produced
    before the field existed and says nothing about which reward trained the model.
    """
    if 'reward_config' not in d.files:
        return {}
    return json.loads(str(d['reward_config']))


def _median_iqr(arr, axis=0):
    """Median and the 25th/75th percentiles along `axis` (the IQR band).

    Used for ensemble learning curves: median across seeds with a shaded 25-75%
    band. Robust to the non-normal, outlier-prone spread of RL runs across seeds,
    per rliable's recommendation. NaNs (e.g. the first PPO update before the logger
    is populated) are ignored.
    """
    arr = np.asarray(arr, float)
    with warnings.catch_warnings():  # all-NaN column (metric absent in a run) -> NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(arr, axis=axis)
        q25, q75 = np.nanpercentile(arr, [25, 75], axis=axis)
    return median, q25, q75


def _bootstrap_ci(values, statistic=np.mean, n=10000, ci=95, seed=0):
    """Bootstrap point estimate and a two-sided CI for `statistic` over `values`.

    Resamples `values` with replacement `n` times. Used for the headline final-lift
    number (stratified across the seed ensemble). Returns (point, lo, hi).
    """
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    boot = statistic(values[idx], axis=1)
    lo, hi = np.percentile(boot, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(statistic(values)), float(lo), float(hi)
