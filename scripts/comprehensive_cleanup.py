#!/usr/bin/env python3
"""
Reset the platform to the state of a fresh installation (for testing).

Deletes ALL project data: images, annotations, the Label Studio database, trained
models and the generated credentials (.env). Code and Docker images are kept.
The platform is not started again: run ./start.sh (or start.bat) afterwards,
exactly as a new user would.

Usage:  python3 scripts/comprehensive_cleanup.py [--yes]

sudo is not needed: files written by the containers belong to other users, so
they are deleted from inside a small temporary container.
See docs/CLEANUP_ANALYSIS.md.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Same image as the init-permissions service in docker-compose.yml
HELPER_IMAGE = "busybox:1.37"

# Folders whose whole content is deleted
DATA_DIRS = {
    "label-studio-data": "Label Studio database, users and projects",
    "s3-data": "images and annotations",
    "models/checkpoints": "trained models and the test split",
    "models/brush_cache": "cached brush masks",
    "models/saved_models": "models saved by older versions",
}

# Empty folders a new installation starts with (same as start.sh / start.bat).
# Label Studio must create its own subfolders, otherwise it cannot write to them.
FRESH_DIRS = ["label-studio-data", "s3-data/buckets", "s3-data/meta", "models/checkpoints"]

ENV_FILE = ".env"


class ResetError(Exception):
    """The reset cannot continue."""


def run(args, timeout=180):
    """Run a command in the project folder and return its output."""
    try:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise ResetError(f"'{args[0]}' was not found")
    except subprocess.TimeoutExpired:
        raise ResetError(f"'{' '.join(args[:3])}' did not finish within {timeout} s")
    if result.returncode != 0:
        raise ResetError(f"'{' '.join(args[:3])}' failed:\n{result.stderr.strip()}")
    return result.stdout


def stop_containers():
    """Stop and remove the containers, which also removes files stored inside them."""
    run(["docker", "compose", "down", "--remove-orphans"])
    if run(["docker", "compose", "ps", "--all", "--quiet"]).strip():
        raise ResetError("some containers of this project still exist")


def existing_data_dirs():
    return [d for d in DATA_DIRS if (ROOT / d).is_dir()]


def delete_data():
    """Empty the data folders from inside a container, then remove them."""
    dirs = existing_data_dirs()
    if dirs:
        command = ["docker", "run", "--rm", "--network", "none"]
        for i, d in enumerate(dirs):
            command += ["--mount", f"type=bind,source={ROOT / d},target=/reset/{i}"]
        # mindepth 2 keeps the mount points themselves
        run(command + [HELPER_IMAGE, "find", "/reset", "-mindepth", "2", "-delete"])
        for d in dirs:
            os.rmdir(ROOT / d)
    (ROOT / ENV_FILE).unlink(missing_ok=True)


def create_fresh_dirs():
    for d in FRESH_DIRS:
        (ROOT / d).mkdir(parents=True, exist_ok=True)


def find_leftovers():
    """Return everything that should have been deleted but still exists."""
    allowed = {ROOT / d for d in FRESH_DIRS}
    leftovers = [ENV_FILE] if (ROOT / ENV_FILE).exists() else []
    for d in existing_data_dirs():
        leftovers += [str(p.relative_to(ROOT)) for p in (ROOT / d).rglob("*") if p not in allowed]
    return leftovers


def confirm():
    print(f"This resets the installation in {ROOT}\n")
    print("It permanently deletes:")
    for d in existing_data_dirs():
        print(f"  - {d}/  ({DATA_DIRS[d]})")
    if (ROOT / ENV_FILE).exists():
        print(f"  - {ENV_FILE}  (passwords; start.sh creates new ones)")
    print("  - this project's containers\n")
    try:
        return input("Delete all of this? (y/N): ").strip().lower() == "y"
    except EOFError:
        return False


def main():
    parser = argparse.ArgumentParser(description="Reset the platform to a fresh installation.")
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = parser.parse_args()

    if not args.yes and not confirm():
        print("Cancelled. Nothing was deleted.")
        return 1

    print("Stopping containers...")
    try:
        stop_containers()
    except ResetError as e:
        print(f"❌ Could not stop the containers: {e}\nNothing was deleted.")
        return 1

    print("Deleting data...")
    try:
        delete_data()
        create_fresh_dirs()
        leftovers = find_leftovers()
    except (ResetError, OSError) as e:
        print(f"❌ The reset is incomplete: {e}\nFix the problem and run this script again.")
        return 1
    if leftovers:
        print("❌ The reset is incomplete. These still exist:")
        for path in leftovers[:20]:
            print(f"  - {path}")
        return 1

    print("✅ Reset complete: all project data and credentials are gone.")
    print("Start the platform with ./start.sh (Linux / macOS) or .\\start.bat (Windows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
