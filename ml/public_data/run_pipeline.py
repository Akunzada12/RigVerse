"""RigVerse public-dataset training pipeline. Run from the RigVerse folder:

    python -m ml.public_data.run_pipeline check      # connect to every dataset, show what it contains
    python -m ml.public_data.run_pipeline extract    # stream mapped videos -> landmarks -> features.csv
    python -m ml.public_data.run_pipeline train      # split, tune, train RF/SVM/KNN, evaluate, save
    python -m ml.public_data.run_pipeline all        # all three steps

Useful options:
    --limit N           only N videos per action (quick test run, e.g. --limit 4)
    --ntu-dir PATH      a local NTU RGB+D folder you have been granted access to
    --include-webcam    add your own studio recordings (ml/dataset/features.csv), e.g. for jumping/idle
    --install           after training, make the RigVerse studio use the new model (old one is backed up)
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from backend.services.pose_detection import MODEL_PATH, ModelMissing  # noqa: E402
from ml.public_data import config  # noqa: E402
from ml.public_data.dataset_connection import all_datasets  # noqa: E402


def banner(text):
    print("\n" + "=" * 78 + f"\n  {text}\n" + "=" * 78)


def check(args):
    banner("Step 1 - checking the datasets")
    usable = []
    for dataset in all_datasets(args.ntu_dir):
        status = dataset.check()
        status.show()
        if status.usable:
            usable.append(dataset)
    if not usable:
        raise SystemExit("\nNo dataset can be used right now. Check your internet connection and try again.")
    print(f"\n  Usable: {', '.join(type(d).__name__ for d in usable)}")
    return usable


def extract(args, usable=None):
    from ml.public_data import feature_extraction as fx

    if not MODEL_PATH.exists():
        raise SystemExit(f"Pose model missing ({MODEL_PATH}). Run: python scripts/download_model.py")
    usable = usable if usable is not None else check(args)
    banner("Step 2 - MediaPipe Pose Landmarker Lite: landmarks and movement features")
    for dataset in usable:
        print(f"\n  {type(dataset).__name__}: fetching only the mapped action videos, one at a time")
        start = time.time()
        try:
            new, failed = fx.extract_dataset(dataset, args.limit)
        except ModelMissing as exc:
            raise SystemExit(str(exc))
        except ConnectionError as exc:
            print(f"  ! Connection lost: {exc}\n    Run the same command again: finished videos are kept.")
            new, failed = 0, 0
        remote = getattr(dataset, "remote", None)
        fetched = f", {remote.bytes_downloaded / 1e6:.0f} MB fetched" if remote else ""
        print(f"  {new} new videos processed, {failed} failed, {time.time() - start:.0f} s{fetched}")

    print("\n  Computing movement features ...")
    table, empty = fx.build_table()
    if empty:
        print(f"  {len(empty)} videos had no usable movement (person not tracked long enough): "
              f"{', '.join(empty[:8])}{' ...' if len(empty) > 8 else ''}")
    if table.empty:
        raise SystemExit("No features could be computed. Nobody was tracked in any video.")
    fx.save_table(table)
    print(f"  Saved {config.FEATURES_CSV}")
    print(f"  {len(table)} windows, {table['clip'].nunique()} videos, {table['participant'].nunique()} participants")
    print("  Windows per action:", table["label"].value_counts().to_dict())
    print("  Feature groups:", fx.describe_features())
    return table


def train(args):
    from ml.public_data import evaluate_models, feature_extraction as fx, train_models

    banner("Step 3 - training and comparing Random Forest, SVM and KNN")
    if not config.FEATURES_CSV.is_file():
        raise SystemExit("No features yet. Run: python -m ml.public_data.run_pipeline extract")
    table = pd.read_csv(config.FEATURES_CSV)
    if args.include_webcam:
        webcam = fx.load_webcam_features()
        if webcam is None:
            print("  --include-webcam: no ml/dataset/features.csv yet (record with ml/collect.py, then run "
                  "ml/build_features.py). Continuing with public data only.")
        else:
            print(f"  Added {len(webcam)} windows from your studio recordings: "
                  f"{webcam['label'].value_counts().to_dict()}")
            table = pd.concat([table, webcam], ignore_index=True)
    missing = [a for a in config.TARGET_ACTIONS if a not in set(table["label"])]
    if missing:
        print(f"  Note: no data for {missing}. These actions are left out, not invented.")

    result = train_models.train_all(table)
    written = train_models.save(result)
    summary = evaluate_models.evaluate(result)
    evaluate_models.print_summary(summary)

    print(f"\n  Best model (chosen on validation): {result['best']}")
    print("  Saved:")
    for path in written + [config.OUTPUT_DIR / "metrics.json", config.OUTPUT_DIR / "report.md"]:
        print(f"    {path.relative_to(ROOT)}")
    for png in sorted(config.FIGURE_DIR.glob("*.png")):
        print(f"    {png.relative_to(ROOT)}")
    if args.install:
        train_models.install_to_app()
    else:
        print("\n  The studio still uses its current model. To switch, add --install "
              "(or: python -m ml.public_data.run_pipeline install).")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # show progress at once, even when output goes to a file
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "extract", "train", "all", "install"])
    parser.add_argument("--limit", type=int, default=None, help="videos per action (for a quick test)")
    parser.add_argument("--ntu-dir", type=Path, default=None, help="local NTU RGB+D video folder")
    parser.add_argument("--include-webcam", action="store_true", help="add ml/dataset/features.csv")
    parser.add_argument("--install", action="store_true", help="make the studio use the trained model")
    args = parser.parse_args()
    try:
        if args.step == "check":
            check(args)
        elif args.step == "extract":
            extract(args)
        elif args.step == "train":
            train(args)
        elif args.step == "install":
            from ml.public_data.train_models import install_to_app
            install_to_app()
        else:
            extract(args, check(args))
            train(args)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command again to continue; finished videos are kept.")


if __name__ == "__main__":
    main()
