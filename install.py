"""One-command setup: python install.py

Checks the Python version, creates .venv, installs from requirements.lock and
verifies the key imports. Everything is logged to install_log.txt.

Flags:
  --force   delete .venv and reinstall everything from scratch
  --update  install from requirements.txt and rewrite requirements.lock
            (use after editing requirements.txt)
"""
import argparse
import datetime
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"   # direct deps (human-edited)
LOCKFILE = ROOT / "requirements.lock"      # every package pinned (what gets installed)
LOG = ROOT / "install_log.txt"

REQUIRED = (3, 10)   # minimum supported
TOO_NEW = (3, 11)    # torch==1.13.1 / numpy==1.26.4 pins do not install here


def base_python():
    """Interpreter outside any venv, so --force can safely delete .venv even
    when the script itself was started from inside it."""
    if sys.prefix == sys.base_prefix:
        return sys.executable
    exe = Path(sys.base_prefix) / ("python.exe" if sys.platform == "win32" else "bin/python3")
    return str(exe if exe.exists() else sys.executable)


def log(msg=""):
    print(msg)
    with LOG.open("a") as f:
        f.write(msg + "\n")


def fail(msg):
    log(f"\nERROR: {msg}")
    log(f"Details are in {LOG.name}")
    sys.exit(1)


def run(cmd):
    log(f"$ {' '.join(map(str, cmd))}")
    with LOG.open("a") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    return result.returncode


def check_python():
    v = sys.version_info[:3]
    log(f"Python {v[0]}.{v[1]}.{v[2]} ({sys.executable})")
    if v[:2] < REQUIRED:
        fail(
            f"Python {REQUIRED[0]}.{REQUIRED[1]} is required, you have {v[0]}.{v[1]}.\n"
            f"Run this script with a Python {REQUIRED[0]}.{REQUIRED[1]} interpreter, "
            f"e.g. 'python3.10 install.py'."
        )
    if v[:2] >= TOO_NEW:
        fail(
            f"Python {v[0]}.{v[1]} is too recent. This project pins old libraries "
            f"(torch==1.13.1, numpy==1.26.4) that do not install on Python >= "
            f"{TOO_NEW[0]}.{TOO_NEW[1]}.\n"
            f"Use Python {REQUIRED[0]}.{REQUIRED[1]} (see .python-version), for example:\n"
            f"  conda create -n deepsynth python=3.10 && conda activate deepsynth\n"
            f"  python install.py\n"
            f"or: pyenv install 3.10.12 && pyenv local 3.10.12 && python install.py"
        )


def main():
    ap = argparse.ArgumentParser(description="Set up the DeepSynth environment.")
    ap.add_argument("--force", action="store_true", help="delete .venv and reinstall from scratch")
    ap.add_argument("--update", action="store_true", help="install requirements.txt and rewrite requirements.lock")
    args = ap.parse_args()

    LOG.write_text(f"Install started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
    log(f"Platform: {sys.platform}")
    check_python()

    if not REQUIREMENTS.exists():
        fail(f"{REQUIREMENTS.name} not found next to install.py.")

    if args.force and VENV.exists():
        log("--force: removing existing .venv ...")
        shutil.rmtree(VENV)

    if not VENV.exists():
        log("Creating virtual environment in .venv ...")
        if run([base_python(), "-m", "venv", str(VENV)]) != 0:
            fail("Could not create the virtual environment.")
    else:
        log(".venv already exists, reusing it.")

    py = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    log("Upgrading pip ...")
    if run([py, "-m", "pip", "install", "--upgrade", "pip"]) != 0:
        fail("Could not upgrade pip.")

    stale = LOCKFILE.exists() and REQUIREMENTS.stat().st_mtime > LOCKFILE.stat().st_mtime
    if stale and not args.update:
        log("requirements.txt is newer than requirements.lock: updating the lock automatically.")
    target = REQUIREMENTS if (args.update or stale or not LOCKFILE.exists()) else LOCKFILE
    log(f"Installing from {target.name} (this can take several minutes) ...")
    if run([py, "-m", "pip", "install", "-r", str(target)]) != 0:
        fail(
            f"pip failed to install {target.name}. "
            "See install_log.txt for the package that failed."
        )

    if target == REQUIREMENTS:
        log("Writing requirements.lock ...")
        with LOCKFILE.open("w") as f:
            r = subprocess.run([py, "-m", "pip", "freeze", "--exclude-editable"], stdout=f, cwd=ROOT)
        if r.returncode != 0:
            fail("Could not write requirements.lock.")

    log("Verifying imports ...")
    check = "import torch, numpy, pandas, sklearn, optuna; print(torch.__version__, numpy.__version__)"
    if run([py, "-c", check]) != 0:
        fail("Installed, but the verification import failed.")

    activate = r".venv\Scripts\activate" if sys.platform == "win32" else "source .venv/bin/activate"
    log("\nDone. To use the environment (in every new terminal, from the repository root):")
    log(f"  {activate}")
    log("  python -m pytest")


if __name__ == "__main__":
    main()
