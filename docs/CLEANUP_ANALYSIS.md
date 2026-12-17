# Resetting the platform to a fresh installation

`scripts/comprehensive_cleanup.py` returns the platform to the state it was in before its first start. It is meant for testing, for example to try a new Docker image the way a new user would.

> **This permanently deletes all images, annotations, trained models and passwords of the project.** To keep them, make a backup first (see [MANAGING_MULTIPLE_PROJECTS.md](../MANAGING_MULTIPLE_PROJECTS.md)).

## Usage

```bash
python3 scripts/comprehensive_cleanup.py
./start.sh          # Windows: .\start.bat
```

The script lists what it will delete and asks for confirmation; `--yes` skips the question. It needs Docker to be running, but not `sudo`. It exits with code 0 only if the reset is complete.

## What it does

1. **Stops and removes the containers** (`docker compose down`). Files that exist only inside the app container, such as the class configuration and training logs, disappear with it. If this step fails, the script stops and nothing is deleted.
2. **Deletes the data:**

   | Path | Contents |
   |---|---|
   | `label-studio-data/` | Label Studio database, users and projects |
   | `s3-data/` | images and annotations |
   | `models/checkpoints/` | trained models and the test split |
   | `models/brush_cache/`, `models/saved_models/` | cached masks, models from older versions (if present) |
   | `.env` | Label Studio password and storage key |

3. **Creates the empty folders** a new installation starts with.
4. **Checks the result** and lists anything that could not be deleted.

It does not start the platform. `start.sh` / `start.bat` does that, so the first start is tested as well: new passwords are generated and the GPU is detected.

## What is kept

- The code, the compose files and the start scripts
- Docker images. The next start uses the local copy of the app image if there is one. To test the published image, run `docker compose pull` before starting

## Notes

- **Why a container deletes the files:** on Linux, files written by the containers belong to root or to Label Studio's user, so your own user cannot delete them. The script uses the small BusyBox image that the platform already needs.
- **Only this folder is reset.** Other projects in other folders are not affected.
- **`.env` and `label-studio-data/` belong together:** Label Studio stores its password in its database at first start. Deleting only one of them leaves a login that does not work.
