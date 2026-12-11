#!/usr/bin/env python3
"""
MLOps quality gate: refuse to ship a model that is broken or worse than the bar.

Run by the Jenkins "Model Validation" stage before any image is pushed. If a
retrained model (output/model.onnx + metrics.json from train.py) is committed
and it misses a threshold, the pipeline stops and production keeps serving the
previous image.

Checks
  1. Contract   — model output size == class_names.json == metrics.num_classes,
                  input is [N, 3, 300, 300].
  2. Quality    — held-out test accuracy and macro-F1 (from train.py) above the bar.
  3. Fidelity   — ONNX export matches the PyTorch model (max |diff| from train.py).
  4. Coverage   — every disease class has a curated treatment, and no treatment
                  points at a class the model cannot predict.
  5. Sanity     — outputs are finite, softmax sums to 1, inference is deterministic.
  6. Latency    — mean CPU inference time under the budget.

Writes model_report.json (archived by Jenkins) and exits 1 on any failure.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent


def sha12(paths):
    h = hashlib.sha256()
    for p in paths:
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-accuracy", type=float, default=0.95)
    ap.add_argument("--min-f1", type=float, default=0.95)
    ap.add_argument("--max-onnx-diff", type=float, default=1e-3)
    ap.add_argument("--max-latency-ms", type=float, default=1500.0)
    ap.add_argument("--report", default="model_report.json")
    args = ap.parse_args()

    model_path = ROOT / "output/model.onnx"
    classes = json.loads((ROOT / "output/class_names.json").read_text())
    metrics = json.loads((ROOT / "output/metrics.json").read_text())
    treatments = json.loads((ROOT / "treatments.json").read_text())

    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out_dim = sess.get_outputs()[0].shape[-1]

    # 1. contract
    check("output size matches class list", out_dim == len(classes) == metrics.get("num_classes"),
          f"model={out_dim} class_names={len(classes)} metrics={metrics.get('num_classes')}")
    check("input shape is [N,3,300,300]", list(inp.shape[1:]) == [3, 300, 300], f"input={inp.shape}")

    # 2. quality
    acc, f1 = metrics.get("accuracy", 0), metrics.get("macro_f1", 0)
    check(f"test accuracy >= {args.min_accuracy}", acc >= args.min_accuracy, f"accuracy={acc}")
    check(f"macro F1 >= {args.min_f1}", f1 >= args.min_f1, f"macro_f1={f1}")

    # 3. export fidelity
    diff = metrics.get("onnx_torch_max_diff", float("inf"))
    check(f"ONNX vs PyTorch diff <= {args.max_onnx_diff}", diff <= args.max_onnx_diff, f"max_diff={diff}")

    # 4. treatment coverage
    diseased = [c for c in classes if "healthy" not in c.lower()]
    missing = [c for c in diseased if c not in treatments]
    orphan = [k for k in treatments if k not in classes]
    check("every disease has a treatment", not missing, f"missing={missing}")
    check("no orphan treatments", not orphan, f"orphan={orphan}")

    # 5. sanity + 6. latency
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 3, 300, 300)).astype(np.float32)
    sess.run(None, {inp.name: x})  # warm-up
    times, outs = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        outs.append(sess.run(None, {inp.name: x})[0][0])
        times.append((time.perf_counter() - t0) * 1000)
    logits = outs[0]
    e = np.exp(logits - logits.max())
    probs = e / e.sum()
    check("outputs are finite", np.isfinite(logits).all(), "no NaN/inf in logits")
    check("softmax sums to 1", abs(float(probs.sum()) - 1) < 1e-4, f"sum={probs.sum():.6f}")
    check("inference is deterministic", all(np.allclose(outs[0], o, atol=1e-5) for o in outs), "5 identical runs")
    mean_ms = float(np.mean(times))
    check(f"mean latency <= {args.max_latency_ms} ms", mean_ms <= args.max_latency_ms, f"mean={mean_ms:.1f} ms")

    passed = all(c["passed"] for c in checks)
    report = {
        "passed": passed,
        "model_sha": sha12([model_path, model_path.with_suffix(".onnx.data")]),
        "metrics": {k: metrics.get(k) for k in ("accuracy", "macro_f1", "num_classes", "total_test_images")},
        "latency_ms": round(mean_ms, 1),
        "checks": checks,
    }
    Path(args.report).write_text(json.dumps(report, indent=2))

    width = max(len(c["check"]) for c in checks)
    print(f"\nModel validation — sha {report['model_sha']}")
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['check']:<{width}}  {c['detail']}")
    print(f"\n{'MODEL ACCEPTED' if passed else 'MODEL REJECTED'} (report: {args.report})\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
