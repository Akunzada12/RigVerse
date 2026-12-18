# 🎭 RigVerse
### Webcam-Driven 3D Character Animation & Motion Recognition

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Three.js-3D%20Studio-black?logo=threedotjs&logoColor=white" alt="Three.js">
  <img src="https://img.shields.io/badge/MediaPipe-Pose%20Detection-4285F4?logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/Machine%20Learning-RF%20%7C%20SVM%20%7C%20KNN-orange" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Blender-5.0%2B-E87D0D?logo=blender&logoColor=white" alt="Blender">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey" alt="Platforms">
</p>

**RigVerse** is a real-time webcam-driven 3D character animation system that transforms human movements into animated 3D cartoon characters.

It uses **MediaPipe Pose** for human body landmark detection and machine learning algorithms to recognize actions such as walking, waving, clapping, jumping, squatting, and idling.

Recognized movements are transferred onto three rigged 3D characters using proportion-preserving motion retargeting and action-aware exaggeration.

The interactive Three.js studio provides live animation, video processing, motion comparison, recording, playback, and export capabilities.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎥 Live Webcam Tracking | Detects full-body movements through a webcam. |
| 🦴 Pose Estimation | Uses MediaPipe to detect 33 body landmarks. |
| 🤖 Action Recognition | Compares Random Forest, SVM, and KNN classifiers. |
| 🧍 3D Character Animation | Animates three pre-built rigged humanoid characters. |
| 🔄 Motion Retargeting | Transfers human movement while preserving character proportions. |
| 🎨 Action-Aware Exaggeration | Enhances recognized movements for cartoon-style animation. |
| 🎬 Video Upload | Animates uploaded videos, with a maximum processing duration of two minutes. |
| 📊 Motion Timeline | Displays recognized actions and supports timeline scrubbing. |
| ⚖️ Motion Comparison | Compares basic motion transfer with cartoon-enhanced animation. |
| 📹 Recording | Records animation takes directly in the studio. |
| 📦 Export | Exports animation as GLB, BVH, WebM, and JSON. |
| 📈 Performance Tracking | Displays FPS, latency, detection time, CPU, and memory usage. |
| 🧪 ML Training Dashboard | Compares classifier performance and training results. |

---

## 🖥️ Technology Stack

### Frontend
- HTML5
- CSS3
- JavaScript
- Three.js
- Web APIs

### Backend
- Python 3.11
- FastAPI
- Uvicorn
- OpenCV

### Computer Vision
- MediaPipe Pose
- 33 body landmarks
- OpenCV video processing

### Machine Learning
- Scikit-learn
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- NumPy
- Pandas
- Joblib

### 3D Animation
- Three.js
- Blender 5.0+
- GLB character models
- Skeleton-based animation
- Motion retargeting

---

## 🚀 Quick Start (Windows)

### Prerequisites

Install the following:

- Python 3.11
- Google Chrome or Microsoft Edge
- Webcam
- Internet connection for initial setup

### 1. Download the Project

Download or clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Open the project folder:

```bash
cd RigVerse
```

### 2. Install Dependencies

Double-click:

```text
setup.bat
```

This script prepares the Python virtual environment, installs dependencies, and downloads the required pose model.

Run it once during initial setup.

### 3. Start RigVerse

Double-click:

```text
run.bat
```

Open your browser:

**http://localhost:8000**

Use Chrome or Edge and allow webcam access when prompted.

---

## 🛠️ Manual Installation

If you prefer installing everything manually, open PowerShell or Command Prompt inside the project directory.

### Step 1: Create a Virtual Environment

```bash
py -3.11 -m venv .venv
```

### Step 2: Activate the Environment

```bash
.venv\Scripts\activate
```

If PowerShell blocks activation, use the virtual environment's Python executable directly:

```bash
.venv\Scripts\python -m pip install -r requirements.txt
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Pose Model

```bash
python scripts/download_model.py
```

### Step 5: Start the Backend

```bash
python -m uvicorn backend.main:app --port 8000
```

Open:

```text
http://localhost:8000
```

### macOS / Linux

```bash
./setup.sh
./run.sh
```

---

## 🎮 Using the RigVerse Studio

The main studio provides an interactive environment for controlling and evaluating 3D character animation.

| Control | Function |
|---|---|
| **Start Camera** | Starts webcam-based body tracking. |
| **Calibrate Posture** | Corrects character leaning when standing straight. |
| **Test Motions** | Generates test movements without using a webcam. |
| **Upload Video** | Animates an uploaded video (first two minutes). |
| **Compare with Basic Transfer** | Displays basic and cartoon-enhanced animation side by side. |
| **Tracking** | Displays system performance metrics. |
| **Training** | Shows machine learning classifier comparisons. |
| **Record (R)** | Starts recording an animation. |
| **Play (Space)** | Plays a recorded animation. |
| **Export** | Exports the animation in supported formats. |
| **Save Take** | Saves the current animation take. |

### Motion Timeline

The timeline displays recognized actions throughout the recording.

After recording:
- Drag across the timeline to scrub through the animation.
- Inspect recognized actions.
- Review different movement segments.

### Performance Tracking

The tracking panel displays:

- Frames per second (FPS)
- Round-trip latency
- Pose detection time
- Server CPU utilization
- Server memory usage

---

## 🧠 Machine Learning: Action Recognition

RigVerse uses three supervised machine learning algorithms to recognize human actions.

1. Random Forest
2. Support Vector Machine (SVM)
3. K-Nearest Neighbors (KNN)

### Supported Actions

| Label | Action |
|---|---|
| 1 | Walking |
| 2 | Waving |
| 3 | Clapping |
| 4 | Jumping |
| 5 | Squatting |
| 6 | Idle |

MediaPipe detects 33 body landmarks in each frame. The extracted landmark information is transformed into numerical features for machine learning.

The feature extraction process creates one feature row for each 1.5-second movement window.

The three classifiers are trained and evaluated, and their performance is compared. The best-performing model is saved as:

```text
ml/models/action_model.joblib
```

The studio reloads the action model when the page is refreshed.

---

## 🏋️ Training on Your Own Webcam Recordings

RigVerse supports training with your own webcam recordings.

Open the training dashboard:

**http://localhost:8000/training.html**

Stop the studio camera before starting data collection.

### Step 1: Record Training Data

Run:

```bash
python ml/collect.py --participant p1
```

A three-second countdown begins before recording.

Use the following keys:

| Key | Action |
|---|---|
| 1 | Walking |
| 2 | Waving |
| 3 | Clapping |
| 4 | Jumping |
| 5 | Squatting |
| 6 | Idle |
| U | Delete last clip |
| Esc | Cancel |
| Q | Quit |

The default recording duration is 10 seconds per clip.

To change it:

```bash
python ml/collect.py --participant p1 --seconds 15
```

### Step 2: Extract Features

Run:

```bash
python ml/build_features.py
```

This process:
- Extracts 33 MediaPipe body landmarks.
- Processes recorded videos.
- Generates numerical movement features.
- Creates 1.5-second feature windows.
- Saves the dataset to `ml/dataset/features.csv`.

### Step 3: Train the Classifiers

Run:

```bash
python ml/train.py
```

The training process:
- Updates the feature dataset.
- Trains Random Forest, SVM, and KNN.
- Compares model performance.
- Evaluates the selected model.
- Saves trained models.
- Generates a performance report.

The output is stored in:

```text
ml/models/
```

Important generated files include:

```text
action_model.joblib
report.md
```

### Training Requirements

- Every action requires at least three recording sessions.
- A recording session is one complete recorder run.
- Ideally, collect recordings from at least eight different participants.
- Each participant should have a unique participant ID.
- Keep your full body visible.
- Record movements at different distances, angles, and speeds.
- Obtain participants' consent before recording.

To remove a recording, delete its video from:

```text
ml/dataset/videos/
```

---

## 📊 Model Evaluation and Data Splitting

RigVerse uses a participant-aware or session-aware evaluation strategy to reduce data leakage.

### Why Not Use a Random Split?

Movement windows from the same recording can be very similar.

A random split may place nearly identical windows in both training and testing datasets, producing misleading accuracy.

RigVerse therefore:

- Holds out complete participants when sufficient participant coverage exists.
- Otherwise, holds out complete recording sessions.
- Uses cross-validation inside the training portion for model selection.
- Keeps the held-out test portion for final performance reporting.

### Evaluation Metrics

The training report includes:

- Accuracy
- Precision
- Recall
- F1-score
- Evaluation split information
- Number of participants and sessions

The report is generated at:

```text
ml/models/report.md
```

**Important:** Results from a session-based split do not necessarily demonstrate generalization to completely new people. Always report the actual split strategy and dataset size.

---

## 🌐 Public Datasets

RigVerse supports using public human action recognition datasets.

| Dataset | Available Actions | Missing Actions |
|---|---|---|
| UTD-MHAD | Wave, clap, walk in place, squat | Jump, idle |
| NTU RGB+D 60 | Clap, wave, jump | Squat, idle, single-person walking |
| NTU RGB+D 120 | Includes squat (A080), clap, wave, jump | Idle, single-person walking |

Neither dataset provides an idle class, so idle recordings must be collected separately.

Follow the terms and licensing conditions of each dataset.

### Train Directly from Public Dataset Links

RigVerse includes a pipeline for streaming the required UTD-MHAD videos without downloading the complete dataset.

Install the ML dependencies:

```bash
python -m pip install -r requirements-ml.txt
```

Run the complete pipeline:

```bash
python -m ml.public_data.run_pipeline all
```

The pipeline:
- Retrieves the required public data.
- Extracts pose-based features.
- Uses participant-based data splitting.
- Trains Random Forest, SVM, and KNN.
- Saves trained models and supporting files.
- Generates comparison graphs.

For additional information, see:

`ml/public_data/README.md`

### Extract Features from Local Dataset Videos

For UTD RGB videos:

```bash
python ml/extract_landmarks.py --videos PATH_TO_UTD_RGB --format utd
```

For NTU RGB videos:

```bash
python ml/extract_landmarks.py --videos PATH_TO_NTU_RGB --format ntu
```

Then train:

```bash
python ml/train.py
```

---

## 🎭 3D Character Animation

RigVerse includes three pre-built rigged humanoid characters.

The animation pipeline transfers human movement to the selected character.

### Motion Retargeting

The retargeting system:
- Uses detected human pose landmarks.
- Maps human body movement to character skeletons.
- Preserves character proportions.
- Maintains limb alignment.
- Supports different character body proportions.

### Action-Aware Exaggeration

The cartoon enhancement pipeline applies action-specific movement adjustments.

It aims to make movements more expressive while retaining the original action.

### Basic vs Enhanced Comparison

The studio provides a side-by-side comparison:

- Basic motion transfer
- Cartoon-enhanced motion transfer

The comparison works with live webcam tracking, recordings, and uploaded videos.

---

## 🎨 Character Rigging and Manual Corrections

The three character models are already created.

To manually correct skin weights:

1. Open Blender 5.0 or newer.
2. Open the required character file from:

```text
blender/character_files/
```

3. Switch to Weight Paint mode.
4. Correct the skin weights.
5. Save the `.blend` file.

### Export a Corrected Character

Run:

```bash
blender -b --python blender/rig_generator.py -- --export-only max
```

### Regenerate All Characters

Modify:

```text
config/characters.json
```

Then run:

```bash
blender -b --python blender/rig_generator.py
```

**Warning:** Regenerating characters overwrites manual edits. Back up your Blender files before running this command.

The Blender Python package can also be used in its own environment:

```text
requirements-blender.txt
```

---

## 📈 System Evaluation

RigVerse provides a system-level evaluation pipeline to compare basic motion transfer with the enhanced animation pipeline.

Run:

```bash
python ml/evaluate.py --video clip.mp4
```

The evaluation compares both pipelines using the same input landmarks.

### Evaluation Parameters

| Metric | Purpose |
|---|---|
| Latency | Measures processing delay. |
| FPS | Measures animation processing speed. |
| Limb Alignment | Evaluates body-to-character movement alignment. |
| Bone Length | Checks proportion preservation. |
| Smoothness | Evaluates motion consistency. |
| CPU Usage | Measures processor utilization. |
| RAM Usage | Measures memory consumption. |

The generated report is saved to:

```text
outputs/evaluation.md
```

User feedback should also be collected from real participants to evaluate animation quality and usability.

---

## 🧪 Testing

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run individual test suites:

### Webcam and Pose Detection

```bash
python scripts/webcam_opencv.py
```

Detects 33 body landmarks. Press `Q` to exit.

### Motion Processing and Retargeting

```bash
pytest tests/test_motion.py
```

### API, Video Upload, Capture, Classifier, and Export

```bash
pytest tests/test_app.py
```

### Recorder, Dataset, Training, and Dashboard

```bash
pytest tests/test_training.py
```

### Run All Tests

```bash
pytest
```

---

## 📁 Project Structure

```text
RigVerse/
│
├── backend/
│   ├── main.py
│   ├── routes/
│   │   ├── pose.py
│   │   ├── video.py
│   │   ├── animation.py
│   │   └── training.py
│   │
│   └── services/
│       ├── pose_detection.py
│       ├── feature_extraction.py
│       ├── action_recognition.py
│       ├── rigging.py
│       ├── retargeting.py
│       ├── exaggeration.py
│       └── pipeline.py
│
├── frontend/
│   ├── index.html
│   ├── training.html
│   ├── css/
│   ├── js/
│   │   ├── app.js
│   │   ├── webcam.js
│   │   ├── three-scene.js
│   │   ├── animation.js
│   │   └── timeline.js
│   │
│   ├── assets/
│   │   └── characters/
│   │
│   └── vendor/
│
├── ml/
│   ├── collect.py
│   ├── build_features.py
│   ├── train.py
│   ├── progress.py
│   ├── evaluate.py
│   ├── extract_landmarks.py
│   ├── synthetic.py
│   │
│   ├── public_data/
│   ├── dataset/
│   │   ├── videos/
│   │   └── features.csv
│   │
│   └── models/
│
├── blender/
│   ├── rig_generator.py
│   ├── skinning.py
│   └── character_files/
│
├── config/
│   └── characters.json
│
├── scripts/
│   ├── download_model.py
│   └── webcam_opencv.py
│
├── outputs/
│
├── tests/
│   ├── test_motion.py
│   ├── test_app.py
│   └── test_training.py
│
├── requirements.txt
├── requirements-ml.txt
├── requirements-dev.txt
├── requirements-blender.txt
├── setup.bat
├── run.bat
├── setup.sh
├── run.sh
└── README.md
```

---

## ⚠️ Limitations

RigVerse currently has the following limitations:

- Supports one person at a time.
- Tracks body movement, not individual fingers.
- Does not perform facial animation.
- Uses three fixed humanoid characters.
- A single webcam estimates depth less accurately than sideways movement.
- Forward and backward limb movement may be less accurate.
- Jumping and squatting require clearly visible feet.
- Calibration applies to live webcam tracking, not uploaded videos.
- BVH and GLB exports contain body motion only.
- Animation accuracy depends on camera quality, lighting, recording angle, and training data.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| Webcam blocked | Allow camera access in Chrome or Edge. |
| Camera already in use | Close Zoom, Teams, or Windows Camera. |
| Pose model missing | Run `python scripts/download_model.py`. |
| Port 8000 already in use | Start Uvicorn on another port. |
| Action model fails to load | Remove `ml/models/action_model.joblib` and retrain. |
| PowerShell activation blocked | Use `.venv\Scripts\python` directly. |
| Poor pose detection | Improve lighting and keep your full body visible. |
| Training refuses to start | Ensure every action has at least three recording sessions. |

---

## 📜 Licenses and Third-Party Assets

RigVerse uses third-party technologies and assets.

- **Three.js:** MIT License
- **Archivo Font:** SIL Open Font License
- **MediaPipe:** Follow the applicable Google MediaPipe license.
- **Scikit-learn:** BSD 3-Clause License
- **OpenCV:** Apache 2.0 License for current releases.
- **Public datasets:** Follow the respective dataset usage terms.

Check individual licenses before redistributing the project or its assets.

---

## 👨‍💻 Development Notes

RigVerse is designed as a modular system that combines:

- Computer vision
- Human pose estimation
- Supervised machine learning
- 3D character animation
- Motion retargeting
- Real-time visualization
- Model evaluation

The goal is to make human movement recognition and 3D character animation interactive, accessible, and extensible.

---

<p align="center">
  <b>RigVerse — Bring Human Movement to Life.</b>
  <br>
  Built with Python, MediaPipe, Machine Learning, Blender, and Three.js.
</p>
