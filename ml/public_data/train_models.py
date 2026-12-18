"""Prepare the feature table, split it by participant, then tune and train RF, SVM and KNN.

Honest-evaluation rules followed here:
  * Every participant is in exactly ONE of train / validation / test. Windows of one video overlap
    and one person moves the same way in every take, so a random row split would leak.
  * The scaler is fitted on training rows only.
  * Hyper-parameters and the "best" model are chosen on the validation participants.
  * The test participants are used once, at the end, only to report the scores.
"""
import json
import shutil
from datetime import datetime

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from backend.services.feature_extraction import feature_names
from ml.public_data import config
from ml.public_data.feature_extraction import META

MODELS = {
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             random_state=config.RANDOM_SEED, n_jobs=-1),
                      {"max_depth": [None, 12], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.3]}),
    # Calibration gives the SVM the probabilities the studio needs for its confidence threshold.
    "SVM": (CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"), ensemble=False),
            {"estimator__C": [1, 10, 100], "estimator__gamma": ["scale", 0.003]}),
    "KNN": (KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]}),
}


def file_name(model_name):
    return model_name.lower().replace(" ", "_")


# ------------------------------------------------------------------------------- data preparation
def prepare(table):
    """Clean the table and keep only actions that enough different people performed."""
    before = len(table)
    table = table.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_names()).reset_index(drop=True)
    if len(table) < before:
        print(f"  Removed {before - len(table)} windows with missing values.")
    people = table.groupby("label")["participant"].nunique()
    too_few = sorted(people[people < 3].index)
    if too_few:
        print(f"  Dropped {too_few}: fewer than 3 participants, so it cannot appear in train, "
              "validation AND test.")
        table = table[~table["label"].isin(too_few)].reset_index(drop=True)
    if table["label"].nunique() < 2:
        raise SystemExit("At least two actions with 3+ participants each are needed to train a classifier.")
    return table


def split_by_participant(table):
    """Return (train, validation, test) row indices. Every class must appear in every part."""
    participants = np.array(sorted(table["participant"].unique()))
    n = len(participants)
    n_test = max(1, round(n * config.TEST_FRACTION))
    n_val = max(1, round(n * config.VALIDATION_FRACTION))
    if n - n_test - n_val < 1:
        raise SystemExit(f"Only {n} participants: need at least 3 for train, validation and test.")
    labels = set(table["label"])
    covers = lambda group: set(table.loc[table["participant"].isin(group), "label"]) == labels
    rng = np.random.default_rng(config.RANDOM_SEED)
    for _ in range(2000):
        order = rng.permutation(participants)
        test, val, train = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]
        if covers(test) and covers(val) and covers(train):
            part = lambda group: np.flatnonzero(table["participant"].isin(group).to_numpy())
            return part(train), part(val), part(test), {"train": sorted(train), "validation": sorted(val),
                                                        "test": sorted(test)}
    raise SystemExit("No participant split puts every action in train, validation and test. "
                     "Record or add more people per action.")


# ------------------------------------------------------------------------------- training
def tune(name, X_train, y_train, X_val, y_val):
    """Try every setting in the model's grid; keep the one with the best validation macro-F1."""
    base, grid = MODELS[name]
    results = []
    for params in ParameterGrid(grid):
        model = clone(base).set_params(**params).fit(X_train, y_train)
        score = f1_score(y_val, model.predict(X_val), average="macro", zero_division=0)
        results.append((score, params))
        print(f"      {name:<13} {str(params):<62} validation F1 = {score:.3f}")
    best_score, best_params = max(results, key=lambda r: r[0])
    return best_params, best_score


def train_all(table):
    """Tune, choose and fit the three models. Returns a dict with everything evaluation needs."""
    table = prepare(table)
    train, val, test, groups = split_by_participant(table)
    tr, va, te = (set(groups[k]) for k in ("train", "validation", "test"))
    assert not (tr & va or tr & te or va & te), "a participant is in more than one split"

    X = table[feature_names()].to_numpy(float)
    encoder = LabelEncoder().fit(table["label"])
    y = encoder.transform(table["label"])

    print(f"\n  Participants  train: {len(groups['train'])}  validation: {len(groups['validation'])}  "
          f"test: {len(groups['test'])}")
    print(f"  Windows       train: {len(train)}  validation: {len(val)}  test: {len(test)}")
    print(f"  Actions       {list(encoder.classes_)}\n")

    # 1) tune on train -> validation, with a scaler that has only seen training rows
    tune_scaler = StandardScaler().fit(X[train])
    Xt, Xv = tune_scaler.transform(X[train]), tune_scaler.transform(X[val])
    chosen = {}
    for name in MODELS:
        print(f"  Tuning {name} ...")
        params, score = tune(name, Xt, y[train], Xv, y[val])
        tuned = clone(MODELS[name][0]).set_params(**params).fit(Xt, y[train])
        chosen[name] = {"params": params, "validation_f1": score, "validation_pred": tuned.predict(Xv)}
    best = max(chosen, key=lambda n: chosen[n]["validation_f1"])
    print(f"\n  Best on validation: {best} (F1 {chosen[best]['validation_f1']:.3f})")

    # 2) refit every model on train + validation, then predict the untouched test participants once
    fit_rows = np.concatenate([train, val])
    scaler = StandardScaler().fit(X[fit_rows])
    fitted = {}
    for name, info in chosen.items():
        print(f"  Final fit: {name}")
        fitted[name] = clone(MODELS[name][0]).set_params(**info["params"]).fit(scaler.transform(X[fit_rows]),
                                                                              y[fit_rows])
    Xs_test = scaler.transform(X[test])
    return {"table": table, "encoder": encoder, "scaler": scaler, "models": fitted, "chosen": chosen,
            "best": best, "groups": groups, "y_val": y[val], "y_test": y[test],
            "test_pred": {n: m.predict(Xs_test) for n, m in fitted.items()},
            "windows": {"train": len(train), "validation": len(val), "test": len(test)},
            "fit_rows": fit_rows, "X": X, "y": y}


# ------------------------------------------------------------------------------- saving
def app_bundle(result, name):
    """A model the RigVerse studio can load: raw feature vector in, action name out."""
    model = clone(MODELS[name][0]).set_params(**result["chosen"][name]["params"])
    rows = result["fit_rows"]
    pipeline = Pipeline([("scaler", result["scaler"]), ("model", model)])
    # The scaler is already fitted, so only the classifier is fitted here (on the action names).
    model.fit(result["scaler"].transform(result["X"][rows]), result["encoder"].inverse_transform(result["y"][rows]))
    return {"model": pipeline, "name": f"{name} (public datasets)", "data_source": "real",
            "sklearn": sklearn.__version__}


def save(result, out=config.OUTPUT_DIR):
    """Write the .pkl files and metadata. Returns the paths written."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in result["models"].items():
        joblib.dump(model, out / f"{file_name(name)}.pkl", compress=3)
        written.append(out / f"{file_name(name)}.pkl")
    for target, obj in [("best_model.pkl", result["models"][result["best"]]),
                        ("scaler.pkl", result["scaler"]), ("label_encoder.pkl", result["encoder"]),
                        ("rigverse_action_model.joblib", app_bundle(result, result["best"]))]:
        joblib.dump(obj, out / target, compress=3)
        written.append(out / target)
    table = result["table"]
    metadata = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "best_model": result["best"],
        "classes": list(result["encoder"].classes_),
        "missing_rigverse_actions": [a for a in config.TARGET_ACTIONS if a not in result["encoder"].classes_],
        "feature_names": feature_names(),
        "datasets": sorted(table["dataset"].unique()),
        "participants": result["groups"],
        "windows": result["windows"],
        "chosen_parameters": {n: c["params"] for n, c in result["chosen"].items()},
        "sklearn_version": sklearn.__version__,
        "how_to_use": "X = scaler.transform(features); label = label_encoder.inverse_transform(best_model.predict(X))",
    }
    (out / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    written.append(out / "model_metadata.json")
    return written


def install_to_app(out=config.OUTPUT_DIR):
    """Make the studio use the public-dataset model. The current model is kept as a backup."""
    source = out / "rigverse_action_model.joblib"
    if not source.is_file():
        raise SystemExit("Train first: python -m ml.public_data.run_pipeline train")
    if config.APP_MODEL.is_file():
        backup = config.APP_MODEL.with_name("action_model.backup.joblib")
        shutil.copy2(config.APP_MODEL, backup)
        print(f"  Previous studio model backed up to {backup}")
    temp = config.APP_MODEL.with_suffix(".tmp")  # the running server may load the model at any moment
    shutil.copy2(source, temp)
    temp.replace(config.APP_MODEL)
    print(f"  Installed {source.name} as {config.APP_MODEL}. Reload the studio page to use it.")
