"""Train and compare Random Forest, SVM and KNN on your own recordings.

    python ml/train.py

Updates ml/dataset/features.csv first, then keeps whole people (or, with fewer than 3 people, whole
recording sessions) out of training and tests on them. The best model by cross-validation on the
training part is the one RigVerse uses. Only real recordings are used; there is no fallback.
"""
import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.action_recognition import ACTIONS  # noqa: E402
from ml import build_features, progress  # noqa: E402

MODEL_DIR = ROOT / "ml" / "models"
NEEDED = 3  # one group to test on, and two to cross-validate with


def models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
        "SVM": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=10), ensemble=False)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
    }


def plan_split(clips):
    """Decide what to keep apart, from (label, participant, session) of every clip or window.

    Splits by person when every action was done by at least 3 people, otherwise by session.
    Returns {by, coverage: {action: number of people or sessions}, problems}.
    """
    people, sessions = defaultdict(set), defaultdict(set)
    for label, participant, session in clips:
        people[label].add(participant)
        sessions[label].add((participant, session))
    by = "participant" if all(len(people[a]) >= NEEDED for a in ACTIONS) else "session"
    coverage = {a: len((people if by == "participant" else sessions)[a]) for a in ACTIONS}
    problems = [f"{a.capitalize()}: {n} of {NEEDED} sessions recorded" for a, n in coverage.items() if n < NEEDED]
    return {"by": by, "coverage": coverage, "problems": problems}


def hold_out(y, groups):
    """Put about a quarter of the groups aside for testing, with every action on both sides.

    Only looks at which actions each group contains, never at model scores.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    for seed in range(42, 542):
        train, test = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(y, y, groups))
        if set(y[test]) == set(y) and all(len(set(groups[train][y[train] == a])) >= 2 for a in set(y)):
            return train, test
    sys.exit("No fair test split is possible: no session or person covers enough actions. "
             "Record all six actions in each session.")


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f}


def save_model(model, name, path):
    temp = path.with_suffix(".tmp")  # the running server may load the model at any moment
    joblib.dump({"model": model, "name": name, "data_source": "real", "sklearn": sklearn.__version__},
                temp, compress=3)
    temp.replace(path)


def train(table, stage, out=MODEL_DIR):
    """Evaluate and save the three models. Returns the report."""
    plan = plan_split(zip(table["label"], table["participant"], table["session"]))
    if plan["problems"]:
        sys.exit(f"Not enough recordings to train and test fairly. Every action needs {NEEDED} separate "
                 "sessions in which you were tracked. " + "; ".join(plan["problems"]))
    X = table.drop(columns=build_features.META).to_numpy(float)
    y = table["label"].to_numpy(str)
    groups = table["participant"].to_numpy(str)
    if plan["by"] == "session":
        groups = (table["participant"] + "/" + table["session"].astype(str)).to_numpy(str)
    fit, test = hold_out(y, groups)
    assert not set(groups[fit]) & set(groups[test])
    cv = GroupKFold(n_splits=min(5, len(np.unique(groups[fit]))))

    report = {"created": datetime.now().isoformat(timespec="seconds"), "data_source": "real",
              "split_by": plan["by"], "subject_independent": plan["by"] == "participant",
              "participants": int(table["participant"].nunique()),
              "groups_train": sorted(set(groups[fit])), "groups_test": sorted(set(groups[test])),
              "clips_train": int(table["clip"].iloc[fit].nunique()),
              "clips_test": int(table["clip"].iloc[test].nunique()),
              "windows_train": len(fit), "windows_test": len(test), "models": {}}
    fitted = {}
    for n, (name, model) in enumerate(models().items()):
        stage.update(n, 3, f"Training {name}")
        cv_pred = cross_val_predict(model, X[fit], y[fit], cv=cv, groups=groups[fit])
        fitted[name] = model.fit(X[fit], y[fit])
        report["models"][name] = {"cv": scores(y[fit], cv_pred), "test": scores(y[test], model.predict(X[test]))}

    best = max(report["models"], key=lambda n: report["models"][n]["cv"]["f1"])
    predicted = fitted[best].predict(X[test])
    p, r, f, support = precision_recall_fscore_support(y[test], predicted, labels=ACTIONS, zero_division=0)
    report.update(best=best, labels=ACTIONS,
                  confusion_matrix=confusion_matrix(y[test], predicted, labels=ACTIONS).tolist(),
                  per_action={a: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                  "windows": int(support[i])} for i, a in enumerate(ACTIONS)})

    out.mkdir(parents=True, exist_ok=True)
    for name, model in fitted.items():
        save_model(model, name, out / f"{name.lower().replace(' ', '_')}.joblib")
    save_model(fitted[best], best, out / "action_model.joblib")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(to_markdown(report))
    return report


def to_markdown(report):
    what = "people" if report["subject_independent"] else "recording sessions"
    lines = ["# Action recognition results", "",
             f"Real recordings from {report['participants']} participant(s). Tested on {what} the models never "
             f"saw: {', '.join(report['groups_test'])}.",
             f"Training: {report['clips_train']} clips, {report['windows_train']} windows. "
             f"Test: {report['clips_test']} clips, {report['windows_test']} windows.", ""]
    if not report["subject_independent"]:
        lines += ["**Not subject independent.** Fewer than 3 people recorded every action, so the same person can "
                  "be in training and test. Expect lower scores on someone new.", ""]
    lines += ["Precision, recall and F1 are averaged over the six actions (macro).", "",
              "| Model | CV acc | CV F1 | Test acc | Test precision | Test recall | Test F1 |",
              "|---|---|---|---|---|---|---|"]
    for name, m in report["models"].items():
        cv, te = m["cv"], m["test"]
        lines.append(f"| {name} | {cv['accuracy']:.3f} | {cv['f1']:.3f} | {te['accuracy']:.3f} | "
                     f"{te['precision']:.3f} | {te['recall']:.3f} | {te['f1']:.3f} |")
    labels = report["labels"]
    lines += ["", f"Selected by CV F1: **{report['best']}**", "", "Test confusion matrix (rows = true):", "",
              "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    lines += [f"| {a} | " + " | ".join(map(str, row)) + " |" for a, row in zip(labels, report["confusion_matrix"])]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=build_features.DATA)
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    with progress.stage(args.data, "train") as stage:
        stage.update(0, 3, "Updating features")
        table = build_features.build(args.data)
        report = train(table, stage, args.out)
        print(to_markdown(report))
        stage.finish(f"{report['best']} was selected and is now used by RigVerse")


if __name__ == "__main__":
    main()
