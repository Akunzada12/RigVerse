"""Characters, saved recordings, BVH export and status."""
import json

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from backend.services.action_recognition import current_model
from backend.services.pose_detection import MODEL_PATH
from backend.services.rigging import load_characters
from backend.utils import storage
from backend.utils.bvh import to_bvh

router = APIRouter(prefix="/api")
REPORT_PATH = storage.ROOT / "ml" / "models" / "report.json"


class Pose(BaseModel):
    root: list[float] = Field(min_length=3, max_length=3)
    bones: dict[str, list[float]]


class Frame(Pose):
    t: float
    action: str = "unknown"
    basic: Pose | None = None  # the same moment without exaggeration


class Clip(BaseModel):
    name: str = "take"
    character: str
    frames: list[Frame] = Field(min_length=2, max_length=20000)


def check(clip):
    if clip.character not in load_characters():
        raise HTTPException(400, "Unknown character")
    times = [f.t for f in clip.frames]
    if times != sorted(times) or times[-1] - times[0] > 900:
        raise HTTPException(400, "Frame times must increase and span at most 15 minutes")


@router.get("/status")
def status(request: Request):
    bundle = current_model(request.app.state)
    return {"pose_model": MODEL_PATH.exists(),
            "action_model": None if not bundle else {"name": bundle["name"], "source": bundle["data_source"]},
            "characters": {k: {"name": v["name"], "style": v["style"], "color": v["colors"]["shirt"]}
                           for k, v in load_characters().items()},
            "dataset": storage.dataset_summary()}


@router.get("/model-report")
def model_report():
    """Random Forest / SVM / KNN comparison written by ml/train.py, or null before training."""
    return json.loads(REPORT_PATH.read_text()) if REPORT_PATH.is_file() else None


@router.get("/recordings")
def recordings():
    return sorted((p.stem for p in storage.RECORDINGS.glob("*.json")), reverse=True)


@router.post("/recordings")
def save_recording(clip: Clip):
    check(clip)
    storage.RECORDINGS.mkdir(parents=True, exist_ok=True)
    name = f"{storage.safe_name(clip.name)}_{storage.stamp()}"
    (storage.RECORDINGS / f"{name}.json").write_text(clip.model_dump_json(exclude_none=True))
    return {"name": name}


@router.get("/recordings/{name}")
def load_recording(name: str):
    path = storage.RECORDINGS / f"{name}.json"
    if path.resolve().parent != storage.RECORDINGS.resolve() or not path.is_file():
        raise HTTPException(404, "Recording not found")
    return json.loads(path.read_text())


@router.post("/export/bvh")
def export_bvh(clip: Clip):
    check(clip)
    text = to_bvh(clip.character, [f.model_dump() for f in clip.frames])
    return Response(text, media_type="text/plain",
                    headers={"Content-Disposition": 'attachment; filename="rigverse.bvh"'})
