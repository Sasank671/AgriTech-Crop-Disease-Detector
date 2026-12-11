"""Model + data contract tests (fast; the full MLOps gate is scripts/validate_model.py)."""
import io
import json

import numpy as np
from PIL import Image

import main


def test_preprocess_shape_and_normalisation():
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (120, 200, 80)).save(buf, format="JPEG")
    x = main.preprocess_image(buf.getvalue())
    assert x.shape == (1, 3, main.IMAGE_SIZE, main.IMAGE_SIZE)
    assert x.dtype == np.float32
    assert abs(float(x.mean())) < 3


def test_softmax_is_a_distribution():
    p = main.softmax(np.array([2.0, 1.0, 0.1, -5.0]))
    assert np.isclose(p.sum(), 1.0)
    assert (p >= 0).all()


def test_every_disease_class_has_a_treatment():
    classes = json.load(open("output/class_names.json"))
    treatments = json.load(open("treatments.json"))
    diseased = [c for c in classes if "healthy" not in c.lower()]
    missing = [c for c in diseased if c not in treatments]
    assert not missing, f"no treatment for: {missing}"
    unknown = [k for k in treatments if k not in classes]
    assert not unknown, f"treatments for classes the model does not know: {unknown}"


def test_severity_bands():
    assert main.get_severity(0.95)["level"] == "High"
    assert main.get_severity(0.70)["level"] == "Medium"
    assert main.get_severity(0.30)["level"] == "Low"
