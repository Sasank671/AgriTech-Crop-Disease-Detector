#!/usr/bin/env python3
"""
Generate CPU load on /predict so the Kubernetes HPA scales the app out.

    python3 scripts/load_test.py --url http://localhost:30080 --workers 8 --seconds 120
    kubectl --context krishiai -n krishiai get hpa,pods -w     # in another terminal

Standard library only: registers a throwaway user, builds a PNG in memory and
fires concurrent prediction requests.
"""
import argparse
import json
import random
import struct
import threading
import time
import urllib.request
import uuid
import zlib


def make_png(w=300, h=300) -> bytes:
    rows = b"".join(b"\x00" + bytes(
        v for _ in range(w) for v in (random.randint(20, 70), random.randint(90, 180), random.randint(10, 50))
    ) for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def post_json(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:30080")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seconds", type=int, default=120)
    args = ap.parse_args()

    name = f"load_{uuid.uuid4().hex[:8]}"
    pw = "Load@Test2026"
    token = post_json(f"{args.url}/register", {"username": name, "email": f"{name}@example.com",
                                               "password": pw, "confirm_password": pw})["access_token"]
    png = make_png()
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"leaf.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + png + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": f"multipart/form-data; boundary={boundary}"}

    stats = {"ok": 0, "err": 0}
    pods = {}
    lock = threading.Lock()
    stop = time.time() + args.seconds

    def worker():
        while time.time() < stop:
            try:
                req = urllib.request.Request(f"{args.url}/predict", body, headers)
                with urllib.request.urlopen(req, timeout=30) as r:
                    r.read()
                with lock:
                    stats["ok"] += 1
            except Exception:
                with lock:
                    stats["err"] += 1

    def sample_pods():
        while time.time() < stop:
            try:
                with urllib.request.urlopen(f"{args.url}/version", timeout=3) as r:
                    p = json.load(r)["pod"]
                with lock:
                    pods[p] = pods.get(p, 0) + 1
            except Exception:
                pass
            time.sleep(0.5)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    threads.append(threading.Thread(target=sample_pods, daemon=True))
    for t in threads:
        t.start()
    while time.time() < stop:
        time.sleep(10)
        with lock:
            print(f"{time.strftime('%X')}  predictions ok={stats['ok']} errors={stats['err']}  pods seen={len(pods)}")
    for t in threads:
        t.join(timeout=35)
    print(f"done: {stats['ok']} predictions, {stats['err']} errors, served by {len(pods)} pods: {sorted(pods)}")


if __name__ == "__main__":
    main()
