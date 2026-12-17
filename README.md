# 🌿 KrishiAI — AgriTech Crop Disease Detector(Viva)

Upload a photo of a crop leaf → get the disease, a severity estimate, and a
**TNAU-sourced** pesticide treatment recommendation, in **English or Hindi**.

Built for farmer-facing use: bilingual UI, no English-literacy requirement, and
**deliberately no LLM** in the advice path — treatment text comes from a curated,
human-reviewable lookup table to eliminate hallucination risk in safety-critical
agricultural guidance.

## Highlights
- **EfficientNet-B3 (timm)** trained on the full **38-class PlantVillage** dataset
  — **99.8% test accuracy**, macro-F1 0.997.
- Exported to **ONNX** for fast CPU inference (served via ONNX Runtime).
- **FastAPI** backend with **JWT auth** and a **PostgreSQL** user + scan-history database.
- Bilingual (**English / हिंदी**) vanilla-JS frontend, including Hindi treatment
  instructions and severity (pesticide names & dosages stay in English by design).
- Per-user **scan history** — click any past scan to re-open its treatment.

## Tech stack
PyTorch · EfficientNet-B3 · FastAPI · ONNX · PostgreSQL · SQLAlchemy · JWT · JavaScript

**DevOps:** Git/GitHub · Jenkins · Docker / Compose · Docker Hub · Ansible (roles + Vault) · Kubernetes (HPA, rolling updates) · ELK (Filebeat, Logstash, Elasticsearch, Kibana)

## Project structure
```
.
├── main.py                # FastAPI backend (auth, /predict, /history, ONNX inference)
├── train.py               # EfficientNet-B3 trainer (Kaggle-ready) + ONNX export
├── treatments.json        # TNAU-sourced treatment lookup (EN + curated Hindi)
├── requirements.txt       # serving deps
├── requirements-train.txt # training deps
├── .env.example           # copy to .env (DATABASE_URL, SECRET_KEY)
├── app_logging.py         # structured JSON logging (→ ELK)
├── Dockerfile             # multi-stage: base → test → runtime
├── docker-compose.yml     # local stack: app + Postgres
├── Jenkinsfile            # CI/CD pipeline
├── tests/                 # pytest suite (API + model/data contracts)
├── scripts/               # validate_model.py (MLOps gate), load_test.py (HPA), zero_downtime_check.sh
├── ansible/               # deploy.yml + roles (cluster, elk, k8s_base, postgres, filebeat, krishiai_app) + Vault
├── elk/                   # ELK compose, Logstash pipeline, Kibana index template + dashboard
├── krishiai/              # frontend
│   ├── index.html
│   ├── app.js
│   └── style.css
└── output/                # model artifacts
    ├── model.onnx         # served model (+ model.onnx.data external weights)
    ├── class_names.json   # index → class name (must match the model)
    ├── metrics.json
    ├── confusion_matrix.png
    └── training_curves.png
```

## Setup
```bash
# 1. Install deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env          # then edit DATABASE_URL + SECRET_KEY

# 3. Create the database (Postgres must be running)
createdb krishiai             # tables are auto-created on first startup

# 4. Run
uvicorn main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000/** → register → pick language → upload a leaf image.

## Retraining (38 classes)
`train.py` is written to run on a **Kaggle GPU notebook**:
1. Add the `plantvillage-dataset` dataset, enable GPU + Internet.
2. `pip install timm onnx onnxscript onnxruntime`, then run `train.py`.
3. Copy `model.onnx`, `model.onnx.data`, `class_names.json`, `metrics.json` from
   `/kaggle/working/output/` into this repo's `output/`.

## Model performance
| Metric | Value |
|---|---|
| Test accuracy | 99.8% |
| Macro F1 | 0.997 |
| Classes | 38 |
| Test images | 5,431 |

---

## 🚀 DevOps / MLOps pipeline (CSE 816 — Software Production Engineering)

Every `git push` to `main` is built, tested, gated, containerised, published and
rolled out to Kubernetes with zero downtime — and every request and prediction
shows up in Kibana a few seconds later.

```mermaid
flowchart LR
  dev[git push] -->|GitHub webhook via ngrok| J[Jenkins pipeline]
  subgraph CI [Jenkins]
    J --> T1[Build test image] --> G[MLOps model gate] --> T2[pytest 20 tests] --> B[Build runtime image] --> P[Push to Docker Hub]
  end
  P --> A[Ansible deploy.yml<br/>roles + Vault secrets]
  A --> K
  subgraph K [Kubernetes · minikube]
    S[Service :30080] --> D1[krishiai pod]
    S --> D2[krishiai pod]
    H[HPA 2→4 pods] -.scales.-> D1
    D1 --> PG[(Postgres StatefulSet)]
    D2 --> PG
    FB[Filebeat DaemonSet]
  end
  D1 -. JSON logs .-> FB
  D2 -. JSON logs .-> FB
  FB --> LS[Logstash] --> ES[(Elasticsearch)] --> KB[Kibana dashboard]
```

### How each requirement is met

| Requirement | Where |
|---|---|
| **Version control** — Git + GitHub | this repo; webhook on push |
| **CI/CD** — Jenkins, GitHub hook trigger, declarative pipeline | [`Jenkinsfile`](Jenkinsfile) (`githubPush()` trigger) |
| **Automated tests** | [`tests/`](tests) — 20 pytest tests (auth, prediction, history, logging, data contracts), JUnit report in Jenkins |
| **Containerisation** — Docker + Compose | multi-stage [`Dockerfile`](Dockerfile) (base → test → slim non-root runtime); [`docker-compose.yml`](docker-compose.yml) (app + Postgres), [`elk/docker-compose.yml`](elk/docker-compose.yml) (ELK) |
| **Push to Docker Hub** | `sasank2305/krishiai:<build>` and `:latest` |
| **Configuration management** — Ansible | [`ansible/deploy.yml`](ansible/deploy.yml) with 6 roles: `cluster`, `elk`, `k8s_base`, `postgres`, `filebeat`, `krishiai_app` |
| **Orchestration** — Kubernetes | Deployment, Service, StatefulSet + PVC, DaemonSet, ConfigMap, Secret, PDB ([`ansible/roles/*/templates`](ansible/roles)) |
| **Monitoring & logging** — ELK | app writes structured JSON logs → Filebeat → Logstash ([pipeline](elk/logstash/pipeline/krishiai.conf)) → Elasticsearch → [Kibana dashboard](elk/kibana/dashboard.ndjson) |
| **Seamless updates** on refresh | rolling update `maxUnavailable: 0` + readiness gate + `preStop`; build number shown in the UI footer |
| ⭐ **Vault** | secrets in [`ansible/group_vars/all/vault.yml`](ansible/group_vars/all/vault.yml) (Ansible Vault, AES-256); vault password stored as a Jenkins credential |
| ⭐ **Ansible roles** | one role per concern, each tagged so it can run alone (`--tags app`) |
| ⭐ **HPA** | `autoscaling/v2`, 2–4 pods at 60 % CPU, metrics-server enabled by Ansible |
| ⭐ **Live patching** | zero-downtime rolling update, verified by [`scripts/zero_downtime_check.sh`](scripts/zero_downtime_check.sh) |
| 🧠 **Domain: MLOps** | model quality gate in CI, model fingerprint on every prediction, model-monitoring dashboard (confidence, low-confidence drift signal, latency, disease mix) |
| 💡 **Innovation** | automatic rollback when a new build fails its smoke test · model gate blocks bad retrains before they reach Docker Hub · Kibana shows traffic per pod (HPA) and per build (rollouts) · bilingual farmer UI |

### Pipeline stages

1. **Checkout** — triggered by the GitHub webhook (`githubPush()`), with SCM polling as a fallback.
2. **Build test image** — `docker build --target test`.
3. **Model validation (MLOps gate)** — [`scripts/validate_model.py`](scripts/validate_model.py):
   checks output size = class list, test accuracy ≥ 95 %, macro-F1 ≥ 0.95, ONNX↔PyTorch fidelity,
   every disease has a treatment, finite/deterministic outputs, latency budget. A retrained model that
   misses the bar never ships. Report archived as `model_report.json`.
4. **Unit & API tests** — pytest inside the container, results published as JUnit.
5. **Build image** — slim, non-root runtime image tagged with the build number.
6. **Push to Docker Hub** — `sasank2305/krishiai:<build>` + `latest`.
7. **Deploy (Ansible)** — ensures minikube, ELK and the dashboard exist, renders Secrets from Vault,
   rolls out the new image, waits for the rollout, smoke-tests through the Service and
   **rolls back automatically** if the new build is unhealthy.

### Structured logs → Kibana

Each line the app writes is one JSON object (see [`app_logging.py`](app_logging.py)), e.g.

```json
{"@timestamp": "...", "level": "INFO", "event": "prediction", "app_version": "42", "pod": "krishiai-7d9f-abcde",
 "prediction": {"class": "Tomato___Late_blight", "crop": "Tomato", "disease": "Late blight",
                "confidence": 0.97, "low_confidence": false, "inference_ms": 61.2, "model_sha": "3177ebc0e312"}}
```

Logstash parses it under `app.*`, tags `low_confidence`, `disease_detected`, `security`, `slow_request`
and indexes into `krishiai-logs-YYYY.MM.dd`. The **KrishiAI — Application & Model Monitoring**
dashboard (imported automatically by Ansible) shows scans, average confidence and latency, diseases
detected, scans per crop, requests by HTTP status, requests per pod, low-confidence predictions over
time, traffic per build, auth/security events, farmer language and a warnings/errors log.

### URLs

| What | URL |
|---|---|
| App (Kubernetes) | http://localhost:30080 |
| Kibana | http://localhost:5601 → Dashboards → *KrishiAI — Application & Model Monitoring* |
| Jenkins | http://localhost:8080 |
| App via Compose (optional) | http://localhost:8001 |

### One-time setup

Prerequisites: Docker Desktop (give it **≥ 6 GB RAM**: Settings → Resources), `minikube`, `kubectl`,
Jenkins (with the Git, GitHub, Pipeline, Docker Pipeline, Credentials Binding and JUnit plugins), `python3`, `ngrok`.

1. **Jenkins credentials** (Manage Jenkins → Credentials → *Global*):
   - `dockerhub-creds` — *Username with password* for Docker Hub.
   - `krishiai-vault-pass` — *Secret file*: upload `~/.ansible/krishiai-vault-pass`.
2. **Jenkins job**: New Item → *Pipeline* → name `krishiai` →
   tick **GitHub hook trigger for GITScm polling** → Pipeline *from SCM* → Git →
   `https://github.com/Sasank671/AgriTech-Crop-Disease-Detector.git`, branch `*/main`, script path `Jenkinsfile`.
3. **Webhook**: run `ngrok http 8080`, then on GitHub → Settings → Webhooks → *Add webhook*:
   `https://<your-ngrok-domain>/github-webhook/`, content type `application/json`, *just the push event*.

Without Jenkins, the same deploy runs by hand:
```bash
python3 -m venv ~/.cache/krishiai/ansible-venv
~/.cache/krishiai/ansible-venv/bin/pip install -r ansible/requirements.txt
~/.cache/krishiai/ansible-venv/bin/ansible-galaxy collection install -r ansible/requirements.yml
cd ansible && ~/.cache/krishiai/ansible-venv/bin/ansible-playbook deploy.yml -e image_tag=latest \
    --vault-password-file ~/.ansible/krishiai-vault-pass
```

### Demo script (viva)

1. **CI/CD + seamless update** — start `scripts/zero_downtime_check.sh` in a terminal, change something
   visible (e.g. the headline in `krishiai/index.html`), `git commit && git push`. Jenkins runs all stages;
   the checker prints `serving build N+1` with `failed=0`; refresh http://localhost:30080 to see the change
   and the new build number in the footer badge.
2. **Kibana** — open the dashboard: new predictions, latency and the *Traffic by build* panel showing
   the hand-over between builds.
3. **HPA** — `python3 scripts/load_test.py --seconds 120` and watch
   `kubectl --context krishiai -n krishiai get hpa,pods -w` scale from 2 to 4 pods; the *Requests per pod*
   panel in Kibana spreads out.
4. **Auto-rollback** — `-e image_tag=does-not-exist` (or a build whose `/ready` fails) → Ansible rolls back
   and the old build keeps serving.
5. **Vault** — `ansible-vault view ansible/group_vars/all/vault.yml` (needs the vault password);
   the file in git is AES-256 ciphertext.

### Security notes

- No credential is committed: DB password and JWT key are Ansible-Vault encrypted and become a Kubernetes Secret at deploy time; Docker Hub and Vault passwords are Jenkins credentials.
- Containers run as a non-root user with all Linux capabilities dropped.
- ELK runs with security disabled because it is a single-machine demo bound to `127.0.0.1` (Logstash's Beats port is the only one opened beyond localhost); enable `xpack.security` with TLS for any shared deployment.

## Data & credits
- Dataset: [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (38-class color set).
- Treatments: [TNAU Agritech Portal](https://agritech.tnau.ac.in/).
