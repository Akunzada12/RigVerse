# Training RigVerse on public datasets

This module trains the RigVerse action recogniser straight from public dataset links. It compares
Random Forest, SVM and KNN, keeps each person in only one of train, validation or test, and saves
the best model in a form the studio can load.

## What each dataset gives (checked on 18 Dec 2026)

| Dataset | Access | Used? | RigVerse actions it contains |
|---|---|---|---|
| **UTD-MHAD** (RGB.zip, 1.11 GB, 861 videos, 8 subjects) | Free download; cite the ICIP 2015 paper | **Yes, streamed** | waving (a3), clapping (a4), walking in place (a23), squatting (a27) |
| **NTU RGB+D 60** | ROSE Lab account plus a signed release agreement | Only from a local folder you were granted | clapping (A010), waving (A023), jumping (A027) |
| **issai/OpenThermalAction** (Hugging Face) | The repository is not public: the API answers 401 | No | Unknown. Nothing is assumed |

- **Jumping** and **idle** are in no freely accessible dataset. UTD's *jogging in place* (a22) is not
  jumping, so it is not relabelled. To cover those two actions, record them in the studio
  (`ml/collect.py`, then `ml/build_features.py`) and add `--include-webcam`, or use NTU once you
  have access.
- UTD walking is *walking in place*. It matches a webcam user walking on the spot better than
  walking across the room.
- The pipeline never downloads RGB.zip in full. It reads the ZIP's table of contents (about 90 kB)
  with HTTP range requests. It then fetches only the 126 videos of the four mapped actions (about
  180 MB), one at a time, into a temporary file that is deleted once its landmarks are saved.

## Folder structure

```
RigVerse/
├── requirements-ml.txt              requirements.txt + matplotlib + seaborn
├── ml/
│   ├── public_data/
│   │   ├── config.py                URLs, verified label maps, paths, split sizes
│   │   ├── remote_zip.py            seekable HTTP file: read single files out of a remote ZIP
│   │   ├── dataset_connection.py    UTD-MHAD (streamed), NTU RGB+D (local), Hugging Face check
│   │   ├── feature_extraction.py    MediaPipe Pose Landmarker Lite -> landmarks -> window features
│   │   ├── train_models.py          clean, split by participant, tune, train, save .pkl files
│   │   ├── evaluate_models.py       metrics, confusion matrices, comparison graphs, report
│   │   └── run_pipeline.py          command line: check / extract / train / all / install
│   ├── public_data_cache/           (created) landmarks/<dataset>/<clip>.npz, features.csv
│   └── models/public/               (created) the trained output, listed below
└── tests/test_public_data.py
```

The features come from the same code the studio runs live (`backend/services/feature_extraction.py`).
A model trained here therefore sees the same 210 numbers per 1.5 second window as it does in the
app:

- **36 normalized coordinates.** Each is the window mean of a key joint's position, centred on the
  hips, scaled by torso length and turned to face the camera.
- **8 joint angles.** The window means of the elbow, knee, shoulder and hip angles.
- **49 movement speeds.** The mean frame-to-frame change of every coordinate, angle and distance.
- **117 movement patterns over time.** The spread and range over the window, hip and ankle rise and
  drop, and left-right correlations.

## Output (`ml/models/public/`)

| File | What it is |
|---|---|
| `best_model.pkl` | the model with the best **validation** F1. Its input is scaled features and its output is a label number |
| `scaler.pkl` | `StandardScaler`, fitted on training participants only |
| `label_encoder.pkl` | `LabelEncoder`: label number to action name |
| `random_forest.pkl`, `svm.pkl`, `knn.pkl` | all three trained models |
| `rigverse_action_model.joblib` | scaler plus best model in one file, in the studio's format |
| `model_metadata.json` | classes, missing actions, feature names, participants per split, settings |
| `metrics.json`, `report.md` | accuracy, precision, recall, F1, per-action scores, confusion matrices |
| `figures/*.png` | model comparison, confusion matrices, per-action F1, validation vs test |

```python
import joblib
scaler, model, encoder = (joblib.load(f"ml/models/public/{f}.pkl")
                          for f in ("scaler", "best_model", "label_encoder"))
action = encoder.inverse_transform(model.predict(scaler.transform(features)))  # features: (n, 210)
```

The `.pkl` files are written with joblib, so load them with `joblib.load`. Only load model files
you trained yourself.

## Running it in VS Code

1. **File > Open Folder** and choose the `RigVerse` folder.
2. Press **Ctrl+Shift+P**, choose **Python: Select Interpreter**, then pick `.venv` (Python 3.11).
   If there is no `.venv` yet, run `setup.bat` once.
3. Open a terminal with **Terminal > New Terminal** and install the graph libraries once:
   ```
   .venv\Scripts\python -m pip install -r requirements-ml.txt
   ```
4. Make sure the pose model exists: `.venv\Scripts\python scripts/download_model.py`
5. Run the steps. Always run them from the RigVerse folder, and always with `-m`:
   ```
   .venv\Scripts\python -m ml.public_data.run_pipeline check              # what each dataset contains
   .venv\Scripts\python -m ml.public_data.run_pipeline extract --limit 2  # 2-minute test run
   .venv\Scripts\python -m ml.public_data.run_pipeline extract            # all 126 videos, about 25 min
   .venv\Scripts\python -m ml.public_data.run_pipeline train              # train, compare, save, graphs
   ```
   Or do everything at once with `... run_pipeline all`. If the connection drops, run the same
   command again: finished videos are cached and are not fetched twice.
6. Open `ml/models/public/report.md` and the PNGs in `ml/models/public/figures/`.
7. Optional: make the studio use this model with `... run_pipeline install`, then reload the page.
   The previous model is kept as `ml/models/action_model.backup.joblib`. A UTD-only model knows only
   four actions. With the studio's confidence threshold, idle or jumping will often show as
   *unknown*, or as the nearest of the four. Train with `--include-webcam` first for all six.
8. Tests: `.venv\Scripts\python -m pytest tests/test_public_data.py`

Other options: `--ntu-dir D:\nturgb+d_rgb` uses a local NTU copy. `--include-webcam` adds your
studio recordings. To try OpenThermalAction, set `HF_TOKEN` if you have been granted access to it.
Then read its card and add a verified label map to `config.HF["labels"]`. Until then it is only
listed, never trained on.

## Honest evaluation

- **By participant.** UTD's 8 subjects are split as 5 for training, 1 for validation and 2 for testing.
  Every action appears in all three parts.
- **Validation for choices, test for scores.** Settings are tuned and the best model is chosen on the
  validation subject. All three are then refitted on train plus validation and scored once on the
  two test subjects.
- **Small numbers.** With 2 test people, scores move by several points between splits. Report the
  number of participants alongside the scores.
