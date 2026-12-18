"""Where recordings and training captures are written."""
import re
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ROOT / "outputs" / "recordings"
DATASET = ROOT / "ml" / "dataset" / "recordings"


def safe_name(text, fallback="item"):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(text)).strip("-")[:40] or fallback


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]


def save_capture(label, participant, samples):
    """samples: [(t, world, image, aspect)] raw landmarks from one take."""
    folder = DATASET / safe_name(participant, "p1")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{label}_{stamp()}.npz"
    t, world, image, aspect = zip(*samples)
    np.savez_compressed(path, t=np.array(t), world=np.array(world), image=np.array(image),
                        aspect=aspect[-1], label=label, participant=safe_name(participant, "p1"))
    return path


def dataset_summary():
    counts = {}
    for path in DATASET.rglob("*.npz"):
        label = path.stem.split("_")[0]
        counts.setdefault(path.parent.name, {}).setdefault(label, 0)
        counts[path.parent.name][label] += 1
    return counts
