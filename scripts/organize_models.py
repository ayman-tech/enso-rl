"""
Move flat model files into one folder per run.

    models/m4_seed0.zip, models/m4_seed0_envconfig.json, ...
        ->  models/m4/m4_seed0.zip, models/m4/m4_seed0_envconfig.json, ...

File names are kept, so every script finds the models either way (utils/model_io
reads both layouts). Each run folder also gets a run.json rebuilt from its seed-0
envconfig sidecar (action penalty, target, XRO stepping, seeds), marked
"rebuilt_from_sidecars", unless one is already there.

Shows what it would do by default; nothing moves without --apply.

Usage:
    uv run scripts/organize_models.py                 # dry run, all runs
    uv run scripts/organize_models.py m3 m4           # dry run, these runs only
    uv run scripts/organize_models.py --apply         # move everything
    uv run scripts/organize_models.py m4 --apply
"""
import sys
import json
import argparse
from collections import defaultdict
from pathlib import Path

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))
from utils.model_io import (run_of, write_run_manifest, ENVCONFIG_SUFFIX,  # noqa: E402
                            RUN_MANIFEST)


def flat_runs(models_dir: Path):
    """{run: [flat files]} for the .zip models and envconfig sidecars directly in models/."""
    runs = defaultdict(list)
    for p in sorted(models_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(ENVCONFIG_SUFFIX):
            name = p.name[:-len(ENVCONFIG_SUFFIX)]
        elif p.suffix == ".zip" and not p.name.endswith(".tmp.zip"):
            name = p.stem
        else:
            continue
        runs[run_of(name)].append(p)
    return runs


def rebuilt_manifest(run: str, folder: Path):
    zips = sorted(folder.glob(f"{run}_seed*.zip"))
    seeds = []
    for z in zips:
        tok = z.stem[len(run) + len("_seed"):]
        seeds.append(int(tok) if tok.isdigit() else tok)
    info = {"kind": "ensemble" if seeds else "single", "rebuilt_from_sidecars": True,
            "n_seeds": len(seeds), "seeds": sorted(seeds, key=lambda s: (isinstance(s, str), s))}
    sidecars = sorted(folder.glob(f"*{ENVCONFIG_SUFFIX}"))
    if sidecars:
        cfg = json.loads(sidecars[0].read_text())
        info["action_penalty"] = cfg.get("reward_config", {}).get("action_penalty_weight")
        for k in ("target_event", "xro_stepping", "clip_mode", "bounds_scale", "regime"):
            if k in cfg:
                info[k] = cfg[k]
        info["xro_stepping"] = cfg.get("xro_stepping", "mean_restart")
    return info


def main():
    ap = argparse.ArgumentParser(description="Move flat models/ files into per-run folders")
    ap.add_argument("runs", nargs="*", help="Runs to move (default: all flat runs)")
    ap.add_argument("--apply", action="store_true", help="Actually move (default: dry run)")
    ap.add_argument("--models-dir", default=str(repo_root / "models"))
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    runs = flat_runs(models_dir)
    wanted = args.runs or sorted(runs)
    missing = [r for r in wanted if r not in runs]
    if missing:
        print(f"No flat files for: {', '.join(missing)}")

    n_moved = n_conflict = 0
    for run in wanted:
        files = runs.get(run, [])
        if not files:
            continue
        folder = models_dir / run
        conflicts = [p for p in files if (folder / p.name).exists()]
        n_zip = sum(p.suffix == ".zip" for p in files)
        print(f"{run:24s} {len(files):3d} files ({n_zip} models) -> {folder.relative_to(models_dir.parent)}/"
              + (f"   [{len(conflicts)} already in folder, left in place]" if conflicts else ""))
        n_conflict += len(conflicts)
        if not args.apply:
            continue
        folder.mkdir(exist_ok=True)
        for p in files:
            if p in conflicts:
                continue
            p.rename(folder / p.name)
            n_moved += 1
        if not (folder / RUN_MANIFEST).exists():
            write_run_manifest(run, rebuilt_manifest(run, folder), models_dir=models_dir,
                               record_source=False)

    if args.apply:
        print(f"\nMoved {n_moved} files." + (f" {n_conflict} left in place (a file of the same "
              f"name is already in the run folder; check and remove one by hand)." if n_conflict else ""))
    else:
        print("\nDry run: nothing moved. Add --apply to move.")


if __name__ == "__main__":
    main()
