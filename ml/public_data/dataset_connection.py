"""Connect to the three public datasets, check what they really contain, and hand over videos.

Each connection has two methods:
    check()        -> Status: can we use it, and what is inside (checked, not assumed)
    iter_videos()  -> yields Clip objects, one video at a time, with its label and participant

UTD-MHAD is read straight from its web server: only the videos of the mapped actions are fetched,
one at a time, into a temporary file that is deleted right after its landmarks are extracted.
NTU RGB+D needs signed access, so it only works from a local folder you were given permission for.
OpenThermalAction is checked on Hugging Face and used only if it exists and its labels can be verified.
"""
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ml.public_data import config
from ml.public_data.remote_zip import RangeNotSupported, open_remote_zip

VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".webm"}


@dataclass
class Clip:
    dataset: str        # "utd", "ntu", ...
    clip_id: str        # unique name, used for caching
    label: str          # RigVerse action name
    participant: str    # e.g. "utd_s3" - the split keeps every participant on one side only
    path: Path          # a video file OpenCV can open


@dataclass
class Status:
    dataset: str
    usable: bool
    message: str
    details: dict = field(default_factory=dict)

    def show(self):
        mark = "OK " if self.usable else "-- "
        print(f"\n[{mark}] {self.dataset}\n      {self.message}")
        for key, value in self.details.items():
            print(f"      {key}: {value}")


# =========================================================================== UTD-MHAD
UTD_NAME = re.compile(r"a(\d+)_s(\d+)_t(\d+)_color\.avi$", re.IGNORECASE)


class UTDMHAD:
    key = "utd"

    def __init__(self):
        self.archive = self.remote = self.url = None
        self.members = []  # (zip member name, action number, subject, trial)

    def _connect(self):
        if self.archive is not None:
            return
        errors = []
        for url in config.UTD["rgb_zip"]:
            try:
                print(f"  Connecting to {url} ...")
                self.archive, self.remote = open_remote_zip(url)
                self.url = url
                break
            except (OSError, RangeNotSupported, ValueError) as exc:  # URLError is an OSError
                errors.append(f"{url}: {exc}")
        if self.archive is None:
            raise ConnectionError("UTD-MHAD could not be reached:\n    " + "\n    ".join(errors))
        for name in self.archive.namelist():
            match = UTD_NAME.search(name)
            if match:
                self.members.append((name, *map(int, match.groups())))

    def check(self):
        try:
            self._connect()
        except ConnectionError as exc:
            return Status(config.UTD["name"], False, str(exc))
        actions = Counter(a for _, a, _, _ in self.members)
        subjects = sorted({s for _, _, s, _ in self.members})
        mapped = {config.UTD["labels"][a]: actions[a] for a in config.UTD["labels"]}
        other = [n for n in self.archive.namelist() if not n.endswith("/") and not UTD_NAME.search(n)]
        usable = len(subjects) >= 3 and all(mapped.values())
        size_mb = sum(self.archive.getinfo(n).file_size for n, a, _, _ in self.members
                      if a in config.UTD["labels"]) / 1e6
        return Status(config.UTD["name"], usable,
                      f"Streaming from {self.url} ({self.remote.size / 1e9:.2f} GB archive, "
                      f"only ~{size_mb:.0f} MB of it is needed)",
                      {"videos in archive": len(self.members),
                       "action numbers found": f"{min(actions)}..{max(actions)} ({len(actions)} actions)",
                       "subjects": ", ".join(f"s{s}" for s in subjects),
                       "videos per mapped action": mapped,
                       "RigVerse actions NOT in this dataset":
                           [a for a in config.TARGET_ACTIONS if a not in mapped],
                       "unrecognised files": len(other),
                       "header bytes downloaded so far": f"{self.remote.bytes_downloaded / 1e3:.0f} kB"})

    def iter_videos(self, skip=(), limit_per_label=None):
        """Yield one Clip at a time. `skip`: clip ids already processed (they are not downloaded)."""
        self._connect()
        taken = Counter()
        wanted = [m for m in sorted(self.members, key=lambda m: (m[1], m[2], m[3]))
                  if m[1] in config.UTD["labels"]]
        with tempfile.TemporaryDirectory(prefix="rigverse_utd_") as folder:
            for name, action, subject, trial in wanted:
                label = config.UTD["labels"][action]
                if limit_per_label and taken[label] >= limit_per_label:
                    continue
                taken[label] += 1
                clip_id = f"utd_a{action}_s{subject}_t{trial}"
                if clip_id in skip:
                    continue
                path = Path(folder) / Path(name).name
                try:
                    path.write_bytes(self.archive.read(name))
                except (OSError, ConnectionError, zipfile.BadZipFile) as exc:  # after all retries
                    print(f"  ! could not fetch {name}: {exc} (run again later to retry it)")
                    continue
                yield Clip("utd", clip_id, label, f"utd_s{subject}", path)
                path.unlink(missing_ok=True)


# =========================================================================== NTU RGB+D 60
NTU_NAME = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})", re.IGNORECASE)


class NTURGBD:
    key = "ntu"

    def __init__(self, local_dir=None):
        self.local_dir = Path(local_dir) if local_dir else None

    def _videos(self):
        for path in sorted(self.local_dir.rglob("*")):
            match = NTU_NAME.search(path.name)
            if path.suffix.lower() in VIDEO_SUFFIXES and match:
                yield path, int(match[3]), int(match[5])  # path, person, action

    def check(self):
        if self.local_dir is None:
            return Status(config.NTU["name"], False,
                          "Needs a ROSE Lab account and a signed release agreement, so it cannot be "
                          "streamed. Skipped.",
                          {"how to get it": f"request access at {config.NTU['page']}",
                           "then": "python -m ml.public_data.run_pipeline extract --ntu-dir <folder with *_rgb.avi>",
                           "would add": sorted(set(config.NTU["labels"].values()))})
        if not self.local_dir.is_dir():
            return Status(config.NTU["name"], False, f"Folder not found: {self.local_dir}")
        found = list(self._videos())
        mapped = Counter(config.NTU["labels"][a] for _, _, a in found if a in config.NTU["labels"])
        people = {p for _, p, a in found if a in config.NTU["labels"]}
        return Status(config.NTU["name"], bool(mapped) and len(people) >= 3,
                      f"Local copy at {self.local_dir}",
                      {"NTU videos found": len(found), "videos per mapped action": dict(mapped),
                       "people with mapped actions": len(people)})

    def iter_videos(self, skip=(), limit_per_label=None):
        taken = Counter()
        for path, person, action in self._videos():
            label = config.NTU["labels"].get(action)
            if not label or (limit_per_label and taken[label] >= limit_per_label):
                continue
            taken[label] += 1
            clip_id = "ntu_" + path.stem
            if clip_id not in skip:
                yield Clip("ntu", clip_id, label, f"ntu_p{person:03d}", path)


# =========================================================================== Hugging Face
class OpenThermalAction:
    key = "hf"

    def check(self):
        headers = {"User-Agent": "RigVerse-dataset-reader/1.0"}
        if os.environ.get("HF_TOKEN"):  # only needed for a dataset you were personally granted
            headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
        try:
            with urllib.request.urlopen(urllib.request.Request(config.HF["api"], headers=headers),
                                        timeout=30) as response:
                info = json.load(response)
        except urllib.error.HTTPError as exc:
            reason = {401: "not public (Hugging Face answers 401 for missing or private repos)",
                      403: "gated, and access has not been granted to this account",
                      404: "not found"}.get(exc.code, f"HTTP {exc.code}")
            return Status(config.HF["name"], False, f"{config.HF['repo']} is {reason}. Skipped.",
                          {"note": "issai publishes OpenThermalPose / OpenThermalPose2 (pose keypoints on "
                                   "thermal images, no action labels), which cannot train these six actions"})
        except OSError as exc:
            return Status(config.HF["name"], False, f"Hugging Face could not be reached: {exc}")
        files = [s["rfilename"] for s in info.get("siblings", [])]
        kinds = Counter(Path(f).suffix.lower() or "(none)" for f in files)
        # The dataset exists: show its structure, but do not train on it until its labels are read
        # from its own documentation and written into config.HF["labels"].
        return Status(config.HF["name"], bool(config.HF["labels"]),
                      "Found. Its structure is listed below; it is not used for training until its label "
                      "map is verified and added to config.HF['labels'] (thermal video, not RGB).",
                      {"files": len(files), "file types": dict(kinds), "first files": files[:10],
                       "gated": info.get("gated"), "license": info.get("cardData", {}).get("license")})

    def iter_videos(self, skip=(), limit_per_label=None):
        return iter(())


def all_datasets(ntu_dir=None):
    return [UTDMHAD(), NTURGBD(ntu_dir), OpenThermalAction()]
