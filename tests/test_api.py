"""API tests: auth, prediction, history, frontend and observability endpoints."""
import json
import logging

import main
from app_logging import JsonFormatter
from conftest import STRONG_PW


# ── health / version ──────────────────────────────────────────
def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["num_classes"] == 38


def test_ready_checks_model_and_db(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready"}


def test_version_exposes_build_and_model(client):
    body = client.get("/version").json()
    assert body["app_version"] == "test"
    assert body["pod"]
    assert body["model"]["num_classes"] == 38
    assert len(body["model"]["sha"]) == 12


def test_frontend_is_served(client):
    assert "KrishiAI" in client.get("/").text
    js = client.get("/static/app.js").text
    assert "loadBuildBadge" in js
    assert "127.0.0.1" not in js, "frontend must use same-origin URLs to work behind k8s"


# ── auth ──────────────────────────────────────────────────────
def test_register_then_login(client):
    payload = {"username": "ravi", "email": "ravi@example.com",
               "password": STRONG_PW, "confirm_password": STRONG_PW}
    assert client.post("/register", json=payload).status_code == 200
    r = client.post("/login", json={"username": "ravi", "password": STRONG_PW})
    assert r.status_code == 200
    assert r.json()["access_token"]


def test_duplicate_username_rejected(client):
    payload = {"username": "dup_user", "email": "dup1@example.com",
               "password": STRONG_PW, "confirm_password": STRONG_PW}
    assert client.post("/register", json=payload).status_code == 200
    payload["email"] = "dup2@example.com"
    assert client.post("/register", json=payload).status_code == 409


def test_weak_password_rejected(client):
    r = client.post("/register", json={"username": "weak", "email": "weak@example.com",
                                       "password": "password", "confirm_password": "password"})
    assert r.status_code == 422


def test_wrong_password_rejected(client):
    r = client.post("/login", json={"username": "nobody", "password": "Wrong@123"})
    assert r.status_code == 401


def test_language_preference_saved(client, auth_headers):
    r = client.post("/language", json={"language": "hi"}, headers=auth_headers)
    assert r.status_code == 200


# ── prediction ────────────────────────────────────────────────
def test_predict_requires_auth(client, leaf_png):
    r = client.post("/predict", files={"file": ("leaf.png", leaf_png, "image/png")})
    assert r.status_code == 401


def test_predict_returns_well_formed_result(client, auth_headers, leaf_png):
    r = client.post("/predict", files={"file": ("leaf.png", leaf_png, "image/png")}, headers=auth_headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["predicted_class"] in main.state.class_names
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top3"]) == 3
    confs = [t["confidence"] for t in body["top3"]]
    assert confs == sorted(confs, reverse=True)
    assert body["top3"][0]["class"] == body["predicted_class"]
    assert body["is_healthy"] == ("healthy" in body["predicted_class"].lower())
    if not body["is_healthy"]:
        assert body["treatment"] is not None, "every disease must come with a treatment"


def test_predict_rejects_non_image(client, auth_headers):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")}, headers=auth_headers)
    assert r.status_code == 400


def test_predict_rejects_corrupt_image(client, auth_headers):
    r = client.post("/predict", files={"file": ("x.png", b"not really a png", "image/png")}, headers=auth_headers)
    assert r.status_code == 400


def test_history_records_scans(client, auth_headers, leaf_png):
    client.post("/predict", files={"file": ("leaf.png", leaf_png, "image/png")}, headers=auth_headers)
    r = client.get("/history", headers=auth_headers)
    assert r.status_code == 200
    scans = r.json()
    assert len(scans) == 1
    assert scans[0]["predicted_class"] in main.state.class_names


# ── observability ─────────────────────────────────────────────
def test_prediction_emits_structured_log(client, auth_headers, leaf_png, caplog):
    with caplog.at_level(logging.INFO, logger="krishiai"):
        client.post("/predict", files={"file": ("leaf.png", leaf_png, "image/png")}, headers=auth_headers)
    events = [r for r in caplog.records if getattr(r, "event", None) == "prediction"]
    assert events, "prediction must be logged for the Kibana dashboard"
    doc = json.loads(JsonFormatter().format(events[0]))
    for key in ("@timestamp", "level", "app_version", "pod", "prediction"):
        assert key in doc
    for key in ("class", "crop", "confidence", "low_confidence", "inference_ms"):
        assert key in doc["prediction"]


def test_split_class():
    assert main.split_class("Tomato___Late_blight") == ("Tomato", "Late blight")
    assert main.split_class("Corn_(maize)___healthy") == ("Corn (maize)", "healthy")
