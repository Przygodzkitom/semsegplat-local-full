"""
Held-out test split, shared by training and evaluation.

The split is kept between training runs. When annotations are added, it is topped
up to the target fraction using only images added since the previous run, so an
image that was already used for training does not move into the test set.

Each trained model also stores its own test images in its config file
("test_image_keys"), so it can always be evaluated on images it never saw.
"""

import json
import os
import random
from datetime import datetime

TEST_SPLIT_FILE = "/app/models/checkpoints/test_split.json"
TEST_FRACTION = 0.1


def load_split(path):
    """Read a split file. Returns {} if it is missing or unreadable."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"⚠️ Could not read test split {path}: {e}")
        return {}


def build_split(annotated_keys, previous=None, fraction=TEST_FRACTION):
    """Return the split for the currently annotated images, extending `previous`."""
    previous = previous or {}
    annotated = sorted(set(annotated_keys))
    if not annotated:
        raise ValueError("No annotated images")

    # Images stay reserved even if their annotation is currently missing
    reserved = list(dict.fromkeys(previous.get('test_image_keys', [])))
    present = [k for k in reserved if k in set(annotated)]
    # Split files written by older versions have no 'known_image_keys'
    known = set(previous.get('known_image_keys', [])) | set(reserved)

    target = max(1, int(len(annotated) * fraction))
    needed = target - len(present)
    if needed > 0:
        candidates = [k for k in annotated if k not in known]
        if not candidates and not present:
            # Nothing left to evaluate on and no new images: draw from all of them
            candidates = annotated
        added = random.sample(candidates, min(needed, len(candidates)))
        reserved += added
        present += added

    return {
        'created_at': previous.get('created_at') or datetime.now().isoformat(),
        'updated_at': datetime.now().isoformat(),
        'test_image_keys': reserved,
        'known_image_keys': sorted(known | set(annotated)),
        'total_annotated': len(annotated),
        'test_fraction': round(len(present) / len(annotated), 3),
    }


def save_split(split, path):
    """Write the split through a temporary file so a crash cannot truncate it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, 'w') as f:
        json.dump(split, f, indent=2)
    os.replace(tmp, path)


def resolve_test_keys(model_config, split_path=TEST_SPLIT_FILE):
    """Choose the images to evaluate a model on.

    Returns (keys, warning). keys is None when there is no held-out set and all
    annotated images have to be used; in that case warning explains why the
    scores are unreliable, otherwise it is None.
    """
    if 'test_image_keys' in model_config:
        keys = model_config['test_image_keys']
        if keys:
            return set(keys), None
        return None, ("This model was trained without a held-out test set. The evaluation uses "
                      "its training images, so the scores are likely too high.")

    # Models from older versions have no recorded list: use the current test set
    keys = load_split(split_path).get('test_image_keys')
    if keys:
        return set(keys), None
    return None, ("No held-out test set was found. The evaluation uses all annotated images, including "
                  "training images, so the scores are likely too high.")
