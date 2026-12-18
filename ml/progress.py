"""Progress of feature extraction and training, written to a file the dashboard reads."""
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import psutil

FILE = "status.json"


def read(data):
    """{stage: {state, done, total, message, updated}}; a stage whose process died counts as failed."""
    try:
        stages = json.loads((Path(data) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    for stage in stages.values():
        if stage["state"] == "running" and not psutil.pid_exists(stage["pid"]):
            stage.update(state="failed", message="Stopped before it finished")
    return stages


class Stage:
    def __init__(self, data, name):
        self.data, self.name = Path(data), name

    def write(self, state, message, done=0, total=0):
        stages = read(self.data)
        stages[self.name] = {"state": state, "done": done, "total": total, "message": message,
                             "updated": datetime.now().isoformat(timespec="seconds"), "pid": os.getpid()}
        self.data.mkdir(parents=True, exist_ok=True)
        temp = self.data / f"{FILE}.tmp"
        temp.write_text(json.dumps(stages, indent=1), encoding="utf-8")
        try:
            temp.replace(self.data / FILE)
        except PermissionError:  # Windows: the dashboard is reading it; the next update will land
            if state != "running":
                (self.data / FILE).write_text(json.dumps(stages, indent=1), encoding="utf-8")

    def update(self, done, total, message):
        print(f"[{done}/{total}] {message}", flush=True)
        self.write("running", message, done, total)

    def finish(self, message):
        print(message, flush=True)
        self.write("done", message)


@contextmanager
def stage(data, name):
    """Report the stage as failed if anything, including sys.exit, stops it early."""
    current = Stage(data, name)
    current.write("running", "Starting")
    try:
        yield current
    except BaseException as exc:
        current.write("failed", str(exc) or type(exc).__name__)
        raise
