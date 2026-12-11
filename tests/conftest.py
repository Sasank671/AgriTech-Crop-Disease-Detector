"""Test fixtures.

The suite runs against a throwaway SQLite file instead of Postgres, so it needs
no external services and runs the same in Jenkins, Docker and on a laptop.
The real ONNX model is loaded, so predictions are exercised end to end.
"""
import io
import os
import uuid

import numpy as np
import pytest
from PIL import Image

os.environ["DATABASE_URL"] = "sqlite:///./test_krishiai.db"
os.environ.setdefault("SECRET_KEY", "test-secret-key-that-is-at-least-32-bytes-long")
os.environ.setdefault("APP_VERSION", "test")

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402

STRONG_PW = "Krishi@2026"


@pytest.fixture(scope="session")
def client():
    if os.path.exists("test_krishiai.db"):
        os.remove("test_krishiai.db")
    with TestClient(main.app) as c:   # context manager runs the lifespan (loads model, creates tables)
        yield c
    os.remove("test_krishiai.db")


@pytest.fixture
def auth_headers(client):
    name = f"farmer_{uuid.uuid4().hex[:8]}"
    r = client.post("/register", json={
        "username": name, "email": f"{name}@example.com",
        "password": STRONG_PW, "confirm_password": STRONG_PW,
    })
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def leaf_png() -> bytes:
    """A synthetic green 'leaf' with brown spots: enough to drive the full pipeline."""
    rng = np.random.default_rng(42)
    img = np.zeros((320, 320, 3), dtype=np.uint8)
    img[..., 1] = rng.integers(90, 170, size=(320, 320))
    img[..., 0] = rng.integers(20, 60, size=(320, 320))
    for _ in range(25):
        y, x = rng.integers(20, 300, size=2)
        img[y - 6:y + 6, x - 6:x + 6] = (110, 70, 30)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()
