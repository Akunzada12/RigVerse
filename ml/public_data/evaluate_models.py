"""Score the three models on the held-out test participants and draw the comparison graphs.

Writes to ml/models/public/:
    metrics.json, report.md
    figures/model_comparison.png      accuracy, precision, recall, F1 per model (test)
    figures/confusion_matrices.png    one matrix per model (test, rows = true action)
    figures/per_action_f1.png         F1 of every action, per model (test)
    figures/validation_vs_test.png    F1 on validation (used to choose) vs test (reported)
"""
import json

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)

from ml.public_data import config  # noqa: E402
from ml.public_data.feature_extraction import describe_features  # noqa: E402

# Colour-blind-checked categorical slots 1-3 (blue, orange, aqua), one per model, always in this order.
MODEL_COLORS = {"Random Forest": "#257de0", "SVM": "#f47230", "KNN": "#00b894"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p),
            "recall": float(r), "f1": float(f)}


def style():
    sns.set_theme(style="white", rc={
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 150})


def plot_comparison(metrics, path):
    names, keys = list(metrics), ["accuracy", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    width = 0.8 / len(names)
    x = np.arange(len(keys))
    for i, name in enumerate(names):
        values = [metrics[name]["test"][k] for k in keys]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, values, width * 0.92,
                      color=MODEL_COLORS.get(name), label=name, edgecolor="white", linewidth=1)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color=INK_2)
    ax.set_xticks(x, ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score on test participants")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Model comparison on unseen participants", loc="left")
    ax.legend(frameon=False, ncol=len(names), loc="upper left", bbox_to_anchor=(0, -0.1))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(matrices, classes, path):
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.6 * len(matrices), 4.4))
    for ax, (name, matrix) in zip(np.atleast_1d(axes), matrices.items()):
        matrix = np.asarray(matrix)
        share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        labels = np.array([[f"{share[i, j]:.0%}\n({matrix[i, j]})" for j in range(len(classes))]
                           for i in range(len(classes))])
        sns.heatmap(share, annot=labels, fmt="", cmap=SEQUENTIAL, vmin=0, vmax=1, cbar=False, square=True,
                    linewidths=2, linecolor="white", xticklabels=classes, yticklabels=classes, ax=ax,
                    annot_kws={"fontsize": 8})
        ax.set_title(name, loc="left")
        ax.set_xlabel("Predicted action")
        ax.set_ylabel("True action")
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle("Confusion matrices, test participants (share of each true action, count)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_per_action(per_action, classes, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    names = list(per_action)
    width = 0.8 / len(names)
    x = np.arange(len(classes))
    for i, name in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * width, [per_action[name][c]["f1"] for c in classes],
               width * 0.92, color=MODEL_COLORS.get(name), label=name, edgecolor="white", linewidth=1)
    ax.set_xticks(x, classes)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 on test participants")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Which actions each model recognises", loc="left")
    ax.legend(frameon=False, ncol=len(names), loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_val_vs_test(metrics, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    names = list(metrics)
    y = np.arange(len(names))
    for i, name in enumerate(names):
        v, t = metrics[name]["validation"]["f1"], metrics[name]["test"]["f1"]
        ax.plot([v, t], [i, i], color=GRID, linewidth=2, zorder=1)
        ax.scatter([v], [i], s=70, facecolor="white", edgecolor=MODEL_COLORS.get(name), linewidth=2, zorder=2)
        ax.scatter([t], [i], s=70, color=MODEL_COLORS.get(name), edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"test {t:.2f}", (t, i), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8, color=INK_2)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.set_xlabel("Macro F1   (hollow = validation, used for choosing;  filled = test, reported)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Validation vs test F1", loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def evaluate(result, out=config.OUTPUT_DIR):
    """Compute every metric, write metrics.json, report.md and the four figures. Returns the metrics."""
    encoder = result["encoder"]
    classes = list(encoder.classes_)
    ids = list(range(len(classes)))
    y_test = result["y_test"]
    metrics, matrices, per_action = {}, {}, {}
    for name, pred in result["test_pred"].items():
        metrics[name] = {"validation": scores(result["y_val"], result["chosen"][name]["validation_pred"]),
                         "test": scores(y_test, pred), "parameters": result["chosen"][name]["params"]}
        matrices[name] = confusion_matrix(y_test, pred, labels=ids).tolist()
        p, r, f, s = precision_recall_fscore_support(y_test, pred, labels=ids, zero_division=0)
        per_action[name] = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                "windows": int(s[i])} for i, c in enumerate(classes)}

    out.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    style()
    plot_comparison(metrics, config.FIGURE_DIR / "model_comparison.png")
    plot_confusions(matrices, classes, config.FIGURE_DIR / "confusion_matrices.png")
    plot_per_action(per_action, classes, config.FIGURE_DIR / "per_action_f1.png")
    plot_val_vs_test(metrics, config.FIGURE_DIR / "validation_vs_test.png")

    summary = {"best_model": result["best"], "selected_by": "validation macro F1", "classes": classes,
               "missing_rigverse_actions": [a for a in config.TARGET_ACTIONS if a not in classes],
               "participants": result["groups"], "windows": result["windows"],
               "features": describe_features(), "models": metrics, "confusion_matrices": matrices,
               "per_action": per_action}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "report.md").write_text(to_markdown(summary, result), encoding="utf-8")
    return summary


def to_markdown(s, result):
    classes = s["classes"]
    best = s["best_model"]
    lines = ["# RigVerse action recognition: public-dataset training", "",
             f"Datasets: {', '.join(sorted(result['table']['dataset'].unique()))}. "
             f"Actions learned: {', '.join(classes)}."]
    if s["missing_rigverse_actions"]:
        lines.append(f"**Not covered by the available data: {', '.join(s['missing_rigverse_actions'])}.** "
                     "The model cannot recognise these; add them with your own studio recordings.")
    g = s["participants"]
    lines += ["", "## Split (by participant, no person in two parts)", "",
              f"- Train: {', '.join(g['train'])} ({s['windows']['train']} windows)",
              f"- Validation: {', '.join(g['validation'])} ({s['windows']['validation']} windows): used to "
              "tune settings and pick the best model",
              f"- Test: {', '.join(g['test'])} ({s['windows']['test']} windows): used once, for the scores below",
              "", "## Features (per 1.5 s window)", ""]
    lines += [f"- {k}: {v}" for k, v in s["features"].items()]
    lines += ["", "## Results on test participants", "",
              "Precision, recall and F1 are macro averages over the actions.", "",
              "| Model | Val F1 | Test accuracy | Test precision | Test recall | Test F1 |", "|---|---|---|---|---|---|"]
    for name, m in s["models"].items():
        t = m["test"]
        mark = " (selected)" if name == best else ""
        lines.append(f"| {name}{mark} | {m['validation']['f1']:.3f} | {t['accuracy']:.3f} | {t['precision']:.3f} | "
                     f"{t['recall']:.3f} | {t['f1']:.3f} |")
    lines += ["", f"## {best}: confusion matrix (rows = true action)", "",
              "| | " + " | ".join(classes) + " |", "|---" * (len(classes) + 1) + "|"]
    lines += [f"| {c} | " + " | ".join(map(str, row)) + " |" for c, row in zip(classes, s["confusion_matrices"][best])]
    lines += ["", f"## {best}: per-action report", "", "```",
              classification_report(result["y_test"], result["test_pred"][best], labels=list(range(len(classes))),
                                    target_names=classes, zero_division=0, digits=3), "```", "",
              "Chosen settings: " + "; ".join(f"{n}: {m['parameters']}" for n, m in s["models"].items()), "",
              "Figures: figures/model_comparison.png, figures/confusion_matrices.png, "
              "figures/per_action_f1.png, figures/validation_vs_test.png", "",
              "With few test participants these scores vary noticeably between splits; quote the number of "
              "participants alongside them."]
    return "\n".join(lines) + "\n"


def print_summary(s):
    print("\n  Test results (participants never seen in training):")
    print(f"  {'Model':<15}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    for name, m in s["models"].items():
        t = m["test"]
        flag = "  <- selected on validation" if name == s["best_model"] else ""
        print(f"  {name:<15}{t['accuracy']:>10.3f}{t['precision']:>11.3f}{t['recall']:>9.3f}{t['f1']:>8.3f}{flag}")
