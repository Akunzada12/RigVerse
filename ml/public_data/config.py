"""Settings shared by every step of the public-dataset pipeline.

Every label map below was checked against the dataset's own documentation. Actions that a dataset
does not contain are simply absent: nothing is guessed or relabelled to fill a gap.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # the RigVerse folder
CACHE_DIR = ROOT / "ml" / "public_data_cache"       # landmarks + features (small, re-creatable)
LANDMARK_DIR = CACHE_DIR / "landmarks"
FEATURES_CSV = CACHE_DIR / "features.csv"
OUTPUT_DIR = ROOT / "ml" / "models" / "public"      # trained models, scaler, encoder, report
FIGURE_DIR = OUTPUT_DIR / "figures"
APP_MODEL = ROOT / "ml" / "models" / "action_model.joblib"   # the file the RigVerse studio loads

# The six actions RigVerse animates (same names the backend uses).
TARGET_ACTIONS = ["walking", "waving", "clapping", "jumping", "squatting", "idle"]

# ---------------------------------------------------------------- UTD-MHAD
# Page:  https://personal.utdallas.edu/~kehtar/UTD-MHAD.html  (www.utdallas.edu/~kehtar/... redirects here)
# Files: "a{action}_s{subject}_t{trial}_color.avi", 27 actions, 8 subjects, 4 trials, 640x480 @ ~30 fps.
# Free download, no registration. Cite: C. Chen, R. Jafari, N. Kehtarnavaz, "UTD-MHAD: A Multimodal
# Dataset for Human Action Recognition Utilizing a Depth Camera and a Wearable Inertial Sensor", ICIP 2015.
UTD = {
    "name": "UTD-MHAD",
    "page": "https://personal.utdallas.edu/~kehtar/UTD-MHAD.html",
    "rgb_zip": [  # tried in order; both serve the same 1.1 GB file and support HTTP range requests
        "https://personal.utdallas.edu/~kehtar/UTD-MAD/RGB.zip",
        "https://www.utdallas.edu/~kehtar/UTD-MAD/RGB.zip",
    ],
    # Official action numbers -> RigVerse action. From the dataset page:
    #   (3) right hand wave, (4) two hand front clap, (23) walking in place, (27) squat (two arms stretch out)
    # Not mapped on purpose: (22) jogging in place is not jumping; there is no idle class.
    "labels": {3: "waving", 4: "clapping", 23: "walking", 27: "squatting"},
}

# ---------------------------------------------------------------- NTU RGB+D 60
# Page: https://rose1.ntu.edu.sg/dataset/actionRecognition/
# Needs a ROSE Lab account and a signed release agreement (non-commercial research), so it cannot be
# streamed. Once access is granted, pass the folder with the downloaded RGB videos via --ntu-dir.
# Files: "S{setup}C{camera}P{person}R{replication}A{action}_rgb.avi".
NTU = {
    "name": "NTU RGB+D 60",
    "page": "https://rose1.ntu.edu.sg/dataset/actionRecognition/",
    # A010 clapping, A023 hand waving, A027 jump up. NTU 60 has no squat, idle or single-person walk.
    "labels": {10: "clapping", 23: "waving", 27: "jumping"},
}

# ---------------------------------------------------------------- Hugging Face
HF = {
    "name": "OpenThermalAction (Hugging Face)",
    "repo": "issai/OpenThermalAction",
    "api": "https://huggingface.co/api/datasets/issai/OpenThermalAction",
    "labels": {},  # unknown until the dataset can actually be inspected; never assumed
}

# ---------------------------------------------------------------- splitting and training
RANDOM_SEED = 42
TEST_FRACTION = 0.25        # share of participants held out for the final test
VALIDATION_FRACTION = 0.15  # share of participants used to tune and choose the model
