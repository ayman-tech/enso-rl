"""Shared model-loading utility used by analysis scripts.

Where model files live
----------------------
New runs are stored one folder per run, keeping the full name on each file:

    models/<run>/<run>_seed<k>.zip
    models/<run>/<run>_seed<k>_envconfig.json
    models/<run>/run.json                      (what the run is; see write_run_manifest)
    models/<run>/bestlift/<run>_seed<k>.zip    (best-lift checkpoint; see BESTLIFT_DIR)

Older runs stored everything flat (models/<run>_seed<k>.zip). Both layouts are read:
`resolve_model_path` / `envconfig_path` look in the run folder first, then the flat
location, and a file that exists in neither resolves to the run folder, so newly
trained models land there. `scripts/organize_models.py` moves flat runs into folders.
"""
import re
import sys
import json
import warnings
from dataclasses import asdict, fields, replace
from pathlib import Path

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from stable_baselines3 import PPO
from config import EnvConfig
from utils.data_processing import load_observational_data, prepare_xro_parameters
from envs import XROMultiYearEnv
from XRO.core import XRO

# Written next to models/<name>.zip by scripts/train.py.
ENVCONFIG_SUFFIX = "_envconfig.json"
# XRO stepping of every model trained before EnvConfig.xro_stepping existed.
LEGACY_STEPPING = "mean_restart"


MODELS_DIR = "models"
RUN_MANIFEST = "run.json"
# Training keeps the FINAL policy as models/<run>/<name>.zip (what every analysis
# loads). The checkpoint with the best multi-year lift seen during training is kept
# apart, as models/<run>/bestlift/<name>.zip, for sensitivity checks only: selecting
# on the reported metric inflates it and ignores the reward's penalties.
BESTLIFT_DIR = "bestlift"
_RUN_OF = re.compile(r"(?P<run>.+?)_seed[^/]*")


def run_of(name: str) -> str:
    """Run (ensemble) a model belongs to: 'm5_seed3' -> 'm5', 'rng_seed0-1-2-3-4' -> 'rng'.

    A name without '_seed' is its own run.
    """
    m = _RUN_OF.fullmatch(name)
    return m.group("run") if m else name


def model_file(model_path, suffix: str = ".zip", models_dir=MODELS_DIR) -> Path:
    """Path of a model's file (the .zip, or a sidecar such as _envconfig.json).

    Accepts a bare name ('m5_seed0'), with or without '.zip' or a leading 'models/'.
    A bare name is looked up in models/<run>/ first, then flat in models/; if the file
    is in neither, the run folder is returned (where new files are written). Anything
    with more path parts ('models/m5/m5_seed0', '/abs/path') is taken as given, with
    relative paths placed under models/ as before.
    """
    s = str(model_path)
    for known in (".zip", ENVCONFIG_SUFFIX):
        if s.endswith(known):
            s = s[:-len(known)]
            break
    p = Path(s)
    if p.is_absolute():
        return Path(s + suffix)
    rel = p.parts[1:] if p.parts and p.parts[0] == MODELS_DIR else p.parts
    root = Path(models_dir)
    if len(rel) != 1:
        return root.joinpath(*rel[:-1], rel[-1] + suffix)
    name = rel[0]
    in_folder = root / run_of(name) / (name + suffix)
    flat = root / (name + suffix)
    if in_folder.exists():
        return in_folder
    if flat.exists():
        return flat
    return in_folder


def resolve_model_path(model_path) -> Path:
    """Where a model's .zip is (or will be written): see model_file."""
    return model_file(model_path, ".zip")


def bestlift_path(model_path) -> Path:
    """Where the best-lift checkpoint of a model goes: <run folder>/bestlift/<name>.zip.

    Load it for a sensitivity check with its explicit path, e.g.
    load_environment("models/m5/bestlift/m5_seed0", ...).
    """
    z = resolve_model_path(model_path)
    return z.parent / BESTLIFT_DIR / z.name


_resolve_model_path = resolve_model_path   # old private name, kept for callers


def require_model(model_path) -> Path:
    """resolve_model_path, raising FileNotFoundError if the .zip is missing."""
    p = resolve_model_path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Model not found: {p} (also looked for the flat "
                                f"{MODELS_DIR}/{p.name})")
    return p


def envconfig_path(model_path) -> Path:
    """Sidecar config path for a model, kept beside its .zip."""
    z = resolve_model_path(model_path)
    if z.exists():
        return z.with_name(z.stem + ENVCONFIG_SUFFIX)
    return model_file(model_path, ENVCONFIG_SUFFIX)


def _git(*args):
    try:
        import subprocess
        return subprocess.run(["git", *args], cwd=repo_root, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def write_run_manifest(run: str, info: dict, models_dir=MODELS_DIR,
                       record_source: bool = True) -> Path:
    """Write models/<run>/run.json: a short, human-readable record of what a run is.

    Model names like 'm5' say nothing about the run, so this records the settings that
    tell runs apart (action penalty, target, steps, seeds, XRO stepping) plus the git
    commit and the command, next to the models themselves. record_source=False leaves
    out the commit/command/date (for records rebuilt later from old sidecars, where the
    current checkout says nothing about how the run was trained).
    """
    from datetime import datetime
    out = Path(models_dir) / run / RUN_MANIFEST
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"run": run, **info}
    if record_source:
        status = _git("status", "--porcelain", "--untracked-files=no")
        data.update({"git_commit": _git("rev-parse", "HEAD"),
                     "git_dirty": bool(status) if status is not None else None,
                     "created": datetime.now().isoformat(timespec="seconds"),
                     "command": " ".join(sys.argv)})
    out.write_text(json.dumps(data, indent=2, default=str) + "\n")
    return out


def save_env_config(model_path: str, env_config: EnvConfig) -> Path:
    """Write the EnvConfig a model was trained under, beside its .zip.

    Without this, the only record of a run's regime / clip_mode / bounds_scale /
    action_scale is whatever EnvConfig happens to default to when someone later runs
    inference -- which is how model10 became unreproducible after the defaults moved.
    """
    out = envconfig_path(model_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(env_config), indent=2, sort_keys=True))
    return out


def resolve_env_config(model_path: str, base: EnvConfig = None) -> EnvConfig:
    """The EnvConfig a model was trained under: its sidecar if present, else `base`.

    Falls back with a warning rather than an error, so models predating the sidecar
    (model4..model12) still load -- but the warning is the cue that clip_mode /
    bounds_scale / regime must be supplied by hand for those.

    xro_stepping: every model whose sidecar predates the field, and every model with no
    sidecar at all, was trained with the original "mean_restart" stepping, so that is
    what they resolve to (not the current "end_state" default). New sidecars record it.
    """
    path = envconfig_path(model_path)
    if not path.exists():
        warnings.warn(
            f"No {path.name} beside {Path(model_path).name} -- falling back to the "
            f"current EnvConfig defaults (with the original mean_restart XRO stepping). "
            f"Pass --clip-mode/--bounds-scale/--regime explicitly if this model was "
            f"trained under different settings.",
            stacklevel=2)
        return replace(base if base is not None else EnvConfig(), xro_stepping=LEGACY_STEPPING)

    data = json.loads(path.read_text())
    data.setdefault("xro_stepping", LEGACY_STEPPING)
    known = {f.name for f in fields(EnvConfig)}
    unknown = set(data) - known
    if unknown:
        # A config written by a newer revision than this checkout. Dropping keys
        # silently would reintroduce exactly the bug this file exists to prevent.
        raise ValueError(
            f"{path} has fields unknown to this EnvConfig: {sorted(unknown)}. "
            f"The checkout is older than the model.")
    return EnvConfig(**data)


def load_environment(model_path: str, env_config: EnvConfig):
    """Load a trained PPO model and its paired XROMultiYearEnv.

    Args:
        model_path: Model name or path (with or without .zip / models/ prefix).
        env_config: Environment configuration.

    Returns:
        (model, env, var_names)
    """
    p = require_model(model_path)

    obs_ds, train_ds, var_names, bounds = load_observational_data(
        env_config.data_config["data_path"],
        env_config.data_config["train_start"],
        env_config.data_config["train_end"],
    )

    model_xro = XRO()
    params = prepare_xro_parameters(model_xro, train_ds, var_names,
                                    config=env_config)
    params['threshold'] = env_config.threshold

    env = XROMultiYearEnv(
        params=params, train_ds=train_ds,
        var_names=var_names, max_steps=env_config.max_steps,
    )

    model = PPO.load(str(p), env=env)
    return model, env, var_names
