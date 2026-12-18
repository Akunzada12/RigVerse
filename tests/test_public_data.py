"""Public-dataset pipeline: remote ZIP streaming, participant split, training, saving, app compatibility.

Random features are used here only to test the code, always in temporary folders."""
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.services.feature_extraction import feature_names
from ml.public_data import config, evaluate_models, train_models
from ml.public_data.dataset_connection import UTD_NAME
from ml.public_data.feature_extraction import META
from ml.public_data.remote_zip import RemoteFile, open_remote_zip


@pytest.fixture
def zip_server():
    """A local web server that serves one ZIP file and honours Range requests."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("RGB/a3_s1_t1_color.avi", b"wave" * 5000)
        archive.writestr("RGB/a27_s2_t4_color.avi", b"squat" * 3000)
    blob = buffer.getvalue()
    served = []

    drop = {"next_big_read": False}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start, end = self.headers["Range"].split("=")[1].split("-")
            start, end = int(start), min(int(end), len(blob) - 1)
            served.append(end - start + 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            if drop["next_big_read"] and end - start > 1000:  # connection lost half way, once
                drop["next_big_read"] = False
                self.wfile.write(blob[start:start + (end - start) // 2])
                self.close_connection = True
                return
            self.wfile.write(blob[start:end + 1])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/RGB.zip", blob, served, drop
    server.shutdown()


def test_remote_zip_retries_a_dropped_connection(zip_server, monkeypatch):
    url, _, _, drop = zip_server
    monkeypatch.setattr("ml.public_data.remote_zip.time.sleep", lambda s: None)
    archive, _ = open_remote_zip(url, block_size=4096)
    drop["next_big_read"] = True
    assert archive.read("RGB/a3_s1_t1_color.avi") == b"wave" * 5000
    assert drop["next_big_read"] is False  # the drop really happened, and was retried


def test_remote_zip_reads_one_member_without_the_rest(zip_server):
    url, blob, served, _ = zip_server
    archive, remote = open_remote_zip(url, block_size=4096)
    assert remote.size == len(blob)
    assert archive.read("RGB/a27_s2_t4_color.avi") == b"squat" * 3000
    assert remote.bytes_downloaded < len(blob)  # the other video was never fetched
    assert isinstance(remote, RemoteFile)


def test_utd_label_map_has_no_invented_actions():
    assert config.UTD["labels"] == {3: "waving", 4: "clapping", 23: "walking", 27: "squatting"}
    assert UTD_NAME.search("RGB/a23_s8_t4_color.avi").groups() == ("23", "8", "4")
    assert "jumping" not in config.UTD["labels"].values() and "idle" not in config.UTD["labels"].values()


def fake_table(people=8, labels=("waving", "clapping", "walking", "squatting"), windows=12):
    rng = np.random.default_rng(1)
    names = feature_names()
    rows = []
    for p in range(people):
        for k, label in enumerate(labels):
            for w in range(windows):
                rows.append([label, f"utd_s{p + 1}", "utd", f"utd_a{k}_s{p + 1}", w * 0.5,
                             *(rng.normal(size=len(names)) + 2.0 * k)])
    return pd.DataFrame(rows, columns=META + names)


def test_split_keeps_each_participant_in_one_part():
    table = fake_table()
    train, val, test, groups = train_models.split_by_participant(table)
    assert not set(groups["train"]) & set(groups["test"])
    assert not set(groups["validation"]) & set(groups["test"])
    assert not set(groups["train"]) & set(groups["validation"])
    assert len(train) + len(val) + len(test) == len(table)
    for rows in (train, val, test):
        assert set(table["label"].iloc[rows]) == set(table["label"])


def test_actions_with_too_few_people_are_dropped_not_kept():
    table = pd.concat([fake_table(), fake_table(people=2, labels=("jumping",))], ignore_index=True)
    assert "jumping" not in set(train_models.prepare(table)["label"])


def test_train_save_evaluate_and_app_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FIGURE_DIR", tmp_path / "figures")
    result = train_models.train_all(fake_table())
    train_models.save(result, tmp_path)
    summary = evaluate_models.evaluate(result, tmp_path)

    for name in ("best_model", "scaler", "label_encoder", "random_forest", "svm", "knn"):
        assert (tmp_path / f"{name}.pkl").is_file()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4
    assert summary["best_model"] in train_models.MODELS
    assert summary["missing_rigverse_actions"] == ["jumping", "idle"]

    # The bundle works the way backend/services/action_recognition.py uses it.
    bundle = joblib.load(tmp_path / "rigverse_action_model.joblib")
    vector = fake_table(people=1).loc[0, feature_names()].to_numpy(float)
    probs = bundle["model"].predict_proba(vector[None])[0]
    assert probs.shape == (4,) and abs(probs.sum() - 1) < 1e-6
    assert set(bundle["model"].classes_) == {"waving", "clapping", "walking", "squatting"}
    assert bundle["data_source"] == "real" and bundle["name"]

    # The separate files give the same answer: scaler -> best model -> label encoder.
    scaler, model, encoder = (joblib.load(tmp_path / f) for f in ("scaler.pkl", "best_model.pkl",
                                                                   "label_encoder.pkl"))
    label = encoder.inverse_transform(model.predict(scaler.transform(vector[None])))[0]
    assert label in encoder.classes_
