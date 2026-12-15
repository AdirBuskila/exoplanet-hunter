# AI-assisted (Claude): upload our code and data to a PRIVATE Kaggle dataset, only when something changed.
"""Usage:  python scripts/kaggle_sync_data.py [--no-lc] [--models RUN_DIR ...]

Builds kaggle/build/upload/ with:
  transit_hunter-*.whl   our package (built with `uv build --wheel`)
  tests.zip              the offline tests (the GPU job runs them as a health check)
  catalogs/              mdwarf_targets.csv and the TOI table
  lc.zip                 all processed light curves (skip with --no-lc)
  models/<run>/          trained runs for the search job (--models; model.pt, config.json, metrics.json)
Creates <user>/transit-hunter-data the first time (private), then uploads a new version only if
the upload folder's fingerprint changed. Credentials come from .env (see .env.example).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from transit_hunter.config import CATALOG_DIR, LC_DIR, ROOT
import yaml

from transit_hunter.kaggle_ops import KAGGLE_DIR, check_sync_models, copy_models, fingerprint, load_kaggle_env

DATASET_SLUG = "transit-hunter-data"
BUILD = KAGGLE_DIR / "build"
UPLOAD = BUILD / "upload"
FP_FILE = BUILD / "data_fingerprint.txt"


def zip_dir(src, dest, pattern="*"):
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as z:   # .npz is already compressed
        for p in sorted(src.rglob(pattern)):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(src))


def build_upload(include_lc: bool, model_dirs=()):
    if UPLOAD.exists():
        shutil.rmtree(UPLOAD)
    (UPLOAD / "catalogs").mkdir(parents=True)
    subprocess.run(["uv", "build", "--wheel", "-o", str(UPLOAD), str(ROOT)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    zip_dir(ROOT / "tests", UPLOAD / "tests.zip", "*.py")
    for name in ("mdwarf_targets.csv", "exofop_toi.csv", "crossfit_folds.csv"):   # folds: 5 Dec (AI-assisted)
        if (CATALOG_DIR / name).exists():
            shutil.copy2(CATALOG_DIR / name, UPLOAD / "catalogs" / name)
    if include_lc:
        zip_dir(LC_DIR, UPLOAD / "lc.zip", "TIC*_SPOC.npz")
    if model_dirs:   # AI-assisted (Claude), 5 Dec: checkpoints for job: search
        copy_models(model_dirs, UPLOAD / "models")


def preflight():
    """AI-assisted (Claude), 15 Dec: run the packaged tests the way Kaggle does, away from the repo, before a 3 GB
    upload. Twice (8 and 15 Dec) a test that needed a repo file passed here and stopped the job on Kaggle."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(ROOT / "src" / "transit_hunter", tmp / "site" / "transit_hunter")
        with zipfile.ZipFile(UPLOAD / "tests.zip") as z:
            z.extractall(tmp / "run" / "tests")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=tmp / "run",
                           env={**os.environ, "PYTHONPATH": str(tmp / "site")}, capture_output=True, text=True)
    print("Tests as Kaggle runs them:", (r.stdout.strip().splitlines() or ["no output"])[-1], flush=True)
    if r.returncode:
        print(r.stdout[-3000:])
        sys.exit("The tests fail outside the repo, so the Kaggle job would stop. Nothing uploaded.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-lc", action="store_true", help="leave the light curves out (fast first upload)")
    ap.add_argument("--models", nargs="+", default=[], help="run folders (with model.pt) to include")
    args = ap.parse_args()
    check_sync_models(yaml.safe_load((KAGGLE_DIR / "job" / "job.yaml").read_text()), args.models)

    user = load_kaggle_env()
    from kaggle.api.kaggle_api_extended import KaggleApi   # after load_kaggle_env: kaggle logs in on import
    api = KaggleApi()
    api.authenticate()

    build_upload(include_lc=not args.no_lc, model_dirs=args.models)
    files = [p for p in UPLOAD.rglob("*") if p.is_file()]
    # The wheel's bytes change on every build (timestamps), so fingerprint its name + the sources instead.
    src_files = sorted((ROOT / "src").rglob("*.py")) + [ROOT / "pyproject.toml"]
    fp = fingerprint([p for p in files if p.suffix != ".whl"] + src_files)
    if FP_FILE.exists() and FP_FILE.read_text().strip() == fp:
        print("Kaggle dataset is up to date; nothing uploaded.")
        return
    preflight()
    # AI-assisted (Claude), 2 Dec: a version stamp the GPU notebook checks. Kaggle can start a job on the
    # PREVIOUS dataset version while a new one is still processing (run 6 got the old wheel).
    (UPLOAD / "data_version.txt").write_text(fp)
    size_mb = sum(p.stat().st_size for p in files) / 1e6
    (UPLOAD / "dataset-metadata.json").write_text(json.dumps(
        {"title": "transit-hunter-data", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "CC0-1.0"}]}))

    mine = {d.ref for d in (api.dataset_list(mine=True) or []) if d is not None}
    print(f"Uploading {len(files)} files ({size_mb:.0f} MB) to {user}/{DATASET_SLUG} (private) ...", flush=True)
    if f"{user}/{DATASET_SLUG}" in mine:
        api.dataset_create_version(str(UPLOAD), version_notes="sync", dir_mode="zip", convert_to_csv=False)
    else:
        api.dataset_create_new(str(UPLOAD), public=False, dir_mode="zip", convert_to_csv=False)
    FP_FILE.write_text(fp)
    print("Done. Kaggle needs a minute or two to process a new version before notebooks can use it.")


if __name__ == "__main__":
    sys.exit(main())
