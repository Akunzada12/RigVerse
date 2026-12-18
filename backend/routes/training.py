"""Training dashboard: what has been recorded, how processing is going, and buttons to run each step."""
import os
import re
import subprocess
import sys
import threading
from collections import Counter
from typing import Literal
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.routes.pose import LOCAL_HOSTS
from backend.services.action_recognition import ACTIONS
from backend.utils import storage
from ml import build_features, progress, train

router = APIRouter(prefix="/api/training")
SCRIPTS = {"record": "collect.py", "features": "build_features.py", "train": "train.py"}
current = {"name": None, "process": None}
lock = threading.Lock()
NOISE = re.compile(r"(INFO|WARNING): |[IW]\d{4} ")  # MediaPipe start-up messages


class Job(BaseModel):
    job: Literal["record", "features", "train"]
    participant: str = ""


def log_path():
    return build_features.DATA / "job.log"


@router.get("/overview")
def overview():
    clips = build_features.inventory(build_features.DATA)
    sessions = {}
    for label, participant, session in clips:
        sessions.setdefault((participant, session), Counter())[label] += 1
    plan = train.plan_split(clips)
    process = current["process"]
    code = process.poll() if process else None
    log = log_path().read_text(encoding="utf-8", errors="replace").splitlines() if process else []
    log = [line for line in log if line.strip() and not NOISE.match(line)]
    return {"actions": ACTIONS, "needed": train.NEEDED, "clips": len(clips),
            "sessions": [{"participant": p, "session": s, "counts": [c[a] for a in ACTIONS]}
                         for (p, s), c in sorted(sessions.items())],
            "split_by": plan["by"], "coverage": plan["coverage"], "problems": plan["problems"],
            "stages": progress.read(build_features.DATA),
            "job": {"name": current["name"], "running": process is not None and code is None,
                    "failed": bool(code), "log": log[-12:]}}


@router.post("/run")
def run(request: Request, body: Job):
    origin = request.headers.get("origin")
    if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
        raise HTTPException(403, "Only the RigVerse pages on this computer can start jobs.")
    command = [sys.executable, str(storage.ROOT / "ml" / SCRIPTS[body.job])]
    if body.job == "record":
        participant = storage.safe_name(body.participant, "").lower()
        if participant in ("", "item"):
            raise HTTPException(400, "Enter a person ID first, using letters and numbers.")
        command += ["--participant", participant]
    with lock:
        if current["process"] and current["process"].poll() is None:
            raise HTTPException(409, "Another step is still running.")
        log_path().parent.mkdir(parents=True, exist_ok=True)
        with log_path().open("wb") as log:
            current.update(name=body.job, process=subprocess.Popen(
                command, cwd=storage.ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}))
    return {"started": body.job}
