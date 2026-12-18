# RigVerse

Webcam-driven 3D cartoon character animation: MediaPipe pose, action recognition
(Random Forest / SVM / KNN), proportion-preserving retargeting onto three rigged characters,
action-aware exaggeration, and a Three.js studio with recording and export.

## Quick start (Windows)

1. Install **Python 3.11** from python.org (tick *Add python.exe to PATH*).
2. Unzip, open the `RigVerse` folder and double-click `setup.bat` (once, needs internet).
3. Double-click `run.bat`, then open http://localhost:8000 in Chrome or Edge.

macOS / Linux: `./setup.sh`, then `./run.sh`.

Manual steps, from the project folder:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_model.py
python -m uvicorn backend.main:app --port 8000
```

In PowerShell, if `activate` is blocked, use `.venv\Scripts\python` in place of `python`.

## Using the studio

- **Start camera** uses your webcam. Stand far enough back to show your whole body.
- **Calibrate posture** if the character leans while you stand straight.
- **Test motions** drive the character with generated movement, no camera needed.
- **Upload a video** animates a recorded clip (first 2 minutes).
- The timeline fills in each recognised action as it happens. After recording, drag across it to scrub.
- **Compare with basic transfer** shows the character twice: plain motion transfer beside the
  cartoon-enhanced version. It works live, on recordings and on uploaded videos.
- **Tracking** shows FPS, round trip, detection time, and the server's CPU and memory use.
- The **Training** tab compares Random Forest, SVM and KNN from the last `ml/train.py` run.
- **Record** (R), then **Play** (Space), **Export** (GLB, BVH, WebM, JSON) or **Save take**. Saved takes
  are in the **Takes** tab.

## Training on your own webcam recordings

Open http://localhost:8000/training.html, or use the commands. Stop the studio camera first.

1. **Record:** `python ml/collect.py --participant p1`. Press 1 walking, 2 waving, 3 clapping, 4 jumping,
   5 squatting, 6 idle. After a 3 second countdown it records 10 seconds (`--seconds` changes this).
   Esc cancels, U deletes the last clip, Q quits. Keep your whole body in view, and vary your distance,
   angle and speed.
2. **Extract features:** `python ml/build_features.py` finds 33 landmarks per frame and writes
   `ml/dataset/features.csv`, one row per 1.5 second window.
3. **Train:** `python ml/train.py` updates the CSV, compares Random Forest, SVM and KNN, and saves all three
   in `ml/models/`. The best one becomes `action_model.joblib`; reload the studio page to use it.

Each run of the recorder is one session. **Every action needs at least 3 sessions.** Training refuses to run
with less, because a fair test would be impossible. Ideally record 8 or more people, each with their own
person ID, and get their consent. To remove a clip, delete its video in `ml/dataset/videos/`.

### How the test stays honest

- Windows overlap, so a random split would put near-copies in both training and test. Instead whole people
  are held out when at least 3 people recorded every action, otherwise whole sessions.
- The model is chosen by cross-validation inside the training part. The held-out part is only used for the
  reported accuracy, precision, recall and F1, in `ml/models/report.md`.
- Results split by session say little about new people. The report says which split was used.
- With few people or sessions the scores vary a lot. Report how many there were.

`ml/train.py` never uses generated data. If the studio shows "Demo classifier, trained on synthetic data", you
still have the old demo model, and its scores mean nothing. Your first training replaces it. `ml/synthetic.py`
remains only for the studio's test motions and the automated tests.
### Public datasets

| Dataset | Covers | Missing |
|---|---|---|
| UTD-MHAD | wave, clap, walk (in place), squat | jump, idle |
| NTU RGB+D 60 | clap, wave, jump | squat, idle, single-person walking |
| NTU RGB+D 120 | adds squat (A080) | idle, single-person walking |

Neither has an idle class, so record that yourself. Follow each dataset's terms of use.

**Training straight from the dataset links (no full download):** `ml/public_data/` streams only the
needed UTD-MHAD videos from the web, trains and compares Random Forest, SVM and KNN with a split by
participant, and saves `.pkl` models, the scaler, the label encoder and comparison graphs. See
[ml/public_data/README.md](ml/public_data/README.md).

```
python -m pip install -r requirements-ml.txt
python -m ml.public_data.run_pipeline all
```

```
python ml/extract_landmarks.py --videos PATH_TO_UTD_RGB --format utd
python ml/extract_landmarks.py --videos PATH_TO_NTU_RGB --format ntu
python ml/train.py
```

## System evaluation

`python ml/evaluate.py --video clip.mp4` compares plain motion transfer with the enhanced
pipeline on the same landmarks (latency, FPS, limb alignment, bone length, smoothness, CPU, RAM).
It writes `outputs/evaluation.md`. User feedback must be gathered from people.

## Testing each module

| Module | Check |
|---|---|
| Webcam + pose detection | `python scripts/webcam_opencv.py` (33 landmarks, press Q) |
| Features, retargeting, enhancement | `pytest tests/test_motion.py` |
| API, video upload, capture, classifier, export | `pytest tests/test_app.py` |
| Recorder, dataset, training, dashboard | `pytest tests/test_training.py` |

Install test tools first: `pip install -r requirements-dev.txt`.

## Characters and manual rig correction

The three GLB characters are already built. To fix skin weights, open
`blender/character_files/<name>.blend` in Blender 5.0 or newer, edit in Weight Paint mode, save, then:

```
blender -b --python blender/rig_generator.py -- --export-only max
```

To regenerate all characters (this **overwrites** manual edits), change `config/characters.json`
and run `blender -b --python blender/rig_generator.py`. The bpy package also works, in its own
environment (`requirements-blender.txt`).

## Structure

```
backend/   main.py, routes/ (pose, video, animation, training), services/ (pose_detection,
           feature_extraction, action_recognition, rigging, retargeting, exaggeration, pipeline)
frontend/  index.html, css/, js/ (app, webcam, three-scene, animation, timeline), assets/characters/
ml/        collect.py, build_features.py, train.py, progress.py, evaluate.py, extract_landmarks.py,
           synthetic.py, dataset/, models/
blender/   rig_generator.py, skinning.py, character_files/
config/    characters.json
```

Differences from the planned structure: the studio is one page plus the training dashboard, and `pipeline.py` and
`synthetic.py` were added. Frames are captured by the browser and decoded with OpenCV in Python.

## Limits

One person, no fingers or face, three fixed humanoids. A single camera estimates depth poorly, so
forward and backward limb movement is less accurate than sideways movement. Jumping and squatting
need visible feet. Calibration applies to the live camera, not uploaded videos. BVH and GLB carry body
motion only.

## Troubleshooting

- *Camera blocked or busy:* allow it in the browser's address bar; close Zoom, Teams or Camera.
- *Pose model missing:* `python scripts/download_model.py`.
- *Port 8000 in use:* change the port in the run command and open that port.
- *Old action model will not load:* delete `ml/models/action_model.joblib` and train again.

Three.js (MIT licence) and the Archivo font (SIL Open Font License) are included in `frontend/vendor/`.
