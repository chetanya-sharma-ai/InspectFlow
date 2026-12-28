# InspectFlow

Local visual anomaly inspection workbench built around normal-only patch embeddings, deterministic memory-bank subsampling, exact nearest-neighbor scoring, and a containerized React + FastAPI + PostgreSQL stack.

> **Status:** Complete local MVP (Milestones M1–M6) evaluated once on MVTec AD **`bottle`**. Offline ML artifacts are kept strictly separate from online inference and excluded from Git.

## Demo Video

[![Watch the InspectFlow demo](https://img.youtube.com/vi/bvrErTxDCq0/hqdefault.jpg)](https://www.youtube.com/watch?v=bvrErTxDCq0)


### 2. AI-Generated Cinematic Project Explainer

A professionally edited, AI-generated cinematic presentation showcasing InspectFlow, its computer vision approach, machine learning architecture, anomaly detection workflow, and technical capabilities.

[![InspectFlow – AI-Generated Cinematic Explainer](https://img.youtube.com/vi/8GDedSKUChg/maxresdefault.jpg)](https://www.youtube.com/watch?v=8GDedSKUChg)

**▶ [Watch the AI-Generated Project Explainer on YouTube](https://youtu.be/8GDedSKUChg)**

*This AI-generated video provides a cinematic visual overview of the project. Refer to the original developer demonstration and repository documentation for implementation details and actual functionality.*


## Problem & Solution

**Problem:** In manufacturing visual inspection, defective examples are rare, diverse, and expensive to collect or label. Standard supervised classifiers struggle when new defect modes appear, and naive pixel-difference baselines miss subtle structural defects.

**Solution:** InspectFlow trains only on **normal (`good`)** images. It extracts frozen multi-layer ResNet-18 patch embeddings into a versioned memory bank, scores query patches with chunked exact Euclidean nearest-neighbor distance, calibrates its decision threshold exclusively on held-out normal images, and serves an interactive web workbench with aligned heatmap overlays and persisted inspection history.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline ML Pipeline (ml/)"]
        D["MVTec AD bottle\n(local, gitignored)"] --> M["ml.manifest\nfit=167 | cal=42 | test=83"]
        M -->|fit only| F["Frozen ResNet-18\nlayer2 + layer3 -> 384-d"]
        F --> B["memory_bank.npy\n(13093, 384) + SHA-256"]
        M -->|cal only| C["ml.calibration\nq=0.99 -> threshold.json"]
        B --> C
        M -->|test once| E["ml.evaluation\nResNet-18 vs baseline"]
    end

    subgraph Runtime["Docker Compose Local Stack"]
        UI["React + TS + Vite\nNginx (:5173)"] -->|/api/* proxy| API["FastAPI Inference API\nCPU PyTorch (:8000)"]
        B -. read-only mount .-> API
        C -. read-only mount .-> API
        API --> DB[("PostgreSQL 16\nmodel_runs + inspections")]
    end
```

## Screenshots

### Inspection and heatmap

![InspectFlow flagged inspection with a synthetic input](docs/screenshots/03_inspect_flagged.png)

The flagged input is a synthetic drawing used to demonstrate live scoring and heatmaps. It is outside the MVTec benchmark and does not establish defect localization accuracy.

<details>
<summary>Normal inspection</summary>

![Normal bottle inspection](docs/screenshots/02_inspect_normal.png)

This example uses MVTec AD bottle training imagery. The score is below the calibrated threshold. Training imagery is shown for workflow illustration, not independent evaluation.

</details>

### Inspection history

![Inspection history with details](docs/screenshots/04_history_detail.png)

History stores inspection metadata, including scores, decisions and model versions.

<details>
<summary>Detailed system architecture</summary>

![InspectFlow architecture](docs/screenshots/01_architecture.png)

</details>

**Image attribution:** The normal inspection screenshot includes imagery from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by MVTec Software GmbH, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The screenshot adds a model heatmap overlay and dashboard context. The MVTec-derived imagery is shared for non-commercial demonstration under the same license.

## ML Pipeline & Evaluation Methodology

1. **Strict Split Discipline (`ml/dataset.py`, `ml/manifest.py`):**
   - MVTec AD `bottle` (`292` RGB images, `900×900`): `train/good` (`209`) is deterministically split (`seed=42`, `calibration_fraction=0.2`) into disjoint normal-only **`fit` (`167`)** and **`calibration` (`42`)** sets.
   - Official **`test/` (`83`)** images (`20` `good`, `20` `broken_large`, `22` `broken_small`, `21` `contamination`, with `63` aligned `900×900` ground-truth masks) remain strictly isolated for single-pass final evaluation.
2. **Feature Extraction (`ml/features.py`):**
   - Frozen `torchvision` ResNet-18 (`ResNet18_Weights.IMAGENET1K_V1`, `layer4`/`fc` dropped, permanently in eval mode).
   - Direct bilinear resize to `224×224` (no center crop, preserving edge anomalies) with ImageNet normalization.
   - Extracts `layer2` (`128×28×28`) and `layer3` (`256×14×14`), applies `3×3` local average pooling (`stride=1, padding=1`), bilinearly aligns `layer3` to `layer2` (`align_corners=False`), and concatenates into `784` patch embeddings of dimension `384` per image.
3. **Memory Bank (`ml/memory_bank.py`):**
   - Built exclusively from normal `fit` images (`167 × 784 = 130,928` total patches).
   - Deterministic random subsampling without replacement (`sampling_fraction=0.1`, `seed=42`) yields **`(13093, 384)` `float32`** (`~19.18 MiB`), saved with SHA-256 checksum and versioned `metadata.json`.
4. **Scoring & Heatmaps (`ml/scoring.py`):**
   - Chunked exact Euclidean distance (`torch.cdist`, `compute_mode="donot_use_mm_for_euclid_dist"`; `256×4096` float32 distance chunk buffer = **4 MiB** — this bounds only the pairwise distance buffer, *not* total process peak memory, which also includes the ~`19.18 MiB` memory bank, truncated ResNet-18 weights/activations, query embeddings, and Python/PyTorch overhead).
   - Image score = **max** patch distance; patch grid bilinearly upsampled (`align_corners=False`) back to original `(H, W)` for aligned heatmap overlay.
   - Strictly validates model-to-bank metadata compatibility before scoring.
5. **Threshold Calibration (`ml/calibration.py`):**
   - Uses held-out normal `calibration` images (`n=42`) only; configurable quantile (default `q=0.99`, NumPy `method="linear"` / Hyndman & Fan Type 7).
   - Flag rule: **`image_score > threshold`** (`score_gt_threshold`).
   - Saves versioned `threshold.json` bound to the bank SHA-256 and scoring config.
6. **Baseline Comparison (`ml/baseline.py`, `ml/evaluation.py`):**
   - Mean-image RGB template fit on `fit` (`image_size=224`), scored by `max` pixel mean-channel absolute difference, calibrated on `calibration` (`q=0.99`, `linear`).
   - Pure-NumPy tie-safe metrics including exact streaming Mann-Whitney U pixel AUROC for full-resolution `900×900` masks under low RAM.

## Benchmark Results (MVTec AD `bottle` Official Test Split)

Single-pass frozen evaluation on `n = 83` official test images (`20` normal, `63` anomalous; zero threshold or model tuning on test results):

| Metric | Mean-Image Baseline | Frozen ResNet-18 Patch NN |
| :--- | ---: | ---: |
| Image AUROC | `0.8619` | **`1.0000`** |
| Average Precision | `0.9600` | **`1.0000`** |
| Pixel AUROC (`900×900` masks) | `0.8417` | **`0.9822`** |
| Precision | `1.0000` | **`1.0000`** |
| Recall | `0.6190` | **`1.0000`** |
| F1 | `0.7647` | **`1.0000`** |
| False-Positive Rate (FPR) | `0.0000` | **`0.0000`** |
| Confusion (`TP / FP / TN / FN`) | `39 / 0 / 20 / 24` | **`63 / 0 / 20 / 0`** |
| Frozen threshold (`q=0.99`, `linear`) | `0.652510` | `1.595413` |
| Total CPU eval elapsed time (`83` images, incl. I/O & metrics) | `17.03s` | `204.87s` (~`2.47s`/image avg) |

*(Evaluation elapsed time covers batch image/mask disk loading, feature extraction, exact NN scoring, upsampling, and streaming pixel-AUROC calculation — it is **not** an isolated single-request API inference latency benchmark.)*

### Known Limitations

- **Single category:** Verified only on MVTec AD `bottle` (an object class with controlled lighting and alignment). Generalization to textures, cluttered scenes, or camera drift is untested.
- **Small calibration set (`n = 42`):** At `q = 0.99` (`linear`), the threshold index is `0.99 × 41 = 40.59`, governed mainly by the top 2 normal scores (`1/42 ≈ 2.4%` empirical granularity).
- **CPU compute cost & exact NN scaling:** Full 83-image offline evaluation took `204.87s` on CPU (~`2.47s`/image amortized, including I/O and pixel-AUROC computation) with `13,093` patches. Isolated online API inference latency has not been formally benchmarked; scaling to larger banks or higher throughput would benefit from GPU acceleration or approximate NN / coreset selection.
- **History storage scope:** Raw uploaded images and rendered heatmaps are **not** stored in PostgreSQL in this MVP—only metadata (`model_run_id`, `model_version`, `category`, `score`, `threshold`, `flagged`, `image_size`, `patch_grid`, `created_at`).
- **No auth / local MVP:** Designed for local loopback deployment (`127.0.0.1`), not hardened for public multi-tenant exposure.

## API Endpoints

All endpoints are served directly by FastAPI (`http://127.0.0.1:8000`) and proxied by Nginx/Vite at `/api/*` (`http://localhost:5173/api/*`).

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status (`ok`/`degraded`), supported/loaded categories, `database_configured`. |
| `GET` | `/models` | Configured categories with load status, fingerprinted `model_version` (`<backbone>-<bank_sha12>-cfg<cfg_sha12>-v<schema>`), `threshold`, `bank_sha256`, backbone metadata. |
| `POST` | `/inspections` | Multipart form upload (`category`, `image`). Returns `score`, `threshold`, `flagged`, `model_version`, base64 PNG heatmap, and persisted `inspection_id` (when DB is configured). Errors: `400` invalid/empty image, `404` unsupported category, `413` oversized upload, `503` missing/invalid artifacts or DB error. |
| `GET` | `/inspections` | Paginated inspection history (`limit` 1–100, `offset` ≥ 0, optional `category`), newest first. |
| `GET` | `/inspections/{id}` | Single persisted inspection metadata record (`404` if missing, `503` if DB unconfigured). |

## Dataset Licensing & Artifact Setup

- **MVTec AD Dataset:** InspectFlow does **not** include or auto-download MVTec AD. The official MVTec AD dataset is published under **CC BY-NC-SA 4.0** (non-commercial research/evaluation with attribution; verify current terms on MVTec's official page before publishing dataset images). Never commit datasets or generated artifacts to Git.
- **Required host artifacts** (mounted read-only into the backend container):

```text
artifacts/
├── memory_banks/bottle/
│   ├── memory_bank.npy        # float32 (13093, 384), SHA-256 verified
│   └── metadata.json          # schema v1 + fit sample IDs + backbone config
└── thresholds/bottle/
    └── threshold.json         # schema v1 + bank SHA-256 + calibration summary
```

- **Rebuild offline artifacts from a local MVTec AD extraction:**

```powershell
# 1. Manifest
python -m ml.manifest --dataset-root C:\path\to\mvtec_ad --category bottle --calibration-fraction 0.2 --seed 42 --output artifacts/manifests/bottle_manifest.json

# 2. Memory bank (fit split only)
python -m ml.memory_bank --manifest artifacts/manifests/bottle_manifest.json --dataset-root C:\path\to\mvtec_ad --weights IMAGENET1K_V1 --image-size 224 --sampling-fraction 0.1 --seed 42 --output-dir artifacts/memory_banks/bottle

# 3. Threshold calibration (calibration split only)
python -m ml.calibration --manifest artifacts/manifests/bottle_manifest.json --dataset-root C:\path\to\mvtec_ad --bank-dir artifacts/memory_banks/bottle --quantile 0.99 --quantile-method linear --output artifacts/thresholds/bottle/threshold.json
```

## Docker Compose Setup & Usage

1. Copy `.env.example` to `.env` (gitignored) and set local-only values for `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT`, and `DATABASE_URL`. Never commit `.env` or real credentials. *(Note: the `backend` container overrides `DATABASE_URL` to connect via the `postgres` service hostname; `.env`'s `DATABASE_URL` is used by host commands such as local `uvicorn` or host-side `alembic`.)*
2. Build and start PostgreSQL 16, FastAPI backend (CPU-only PyTorch), and React + Nginx frontend:

```powershell
docker compose up -d --build
```

3. Apply Alembic migrations (connects via the `postgres` service hostname):

```powershell
docker compose exec backend alembic upgrade head
```

4. Open the application:
   - **Frontend UI:** `http://localhost:5173` (Inspect & History pages)
   - **Backend OpenAPI Docs:** `http://127.0.0.1:8000/docs`
5. Stop containers while preserving PostgreSQL data (`inspectflow_postgres_data`):

```powershell
docker compose down
```

*(Avoid `docker compose down -v` unless you intentionally want to wipe the database volume.)*

## Local Development (Without Docker)

```powershell
# Backend (repo root, Python 3.12 venv; install CPU-only PyTorch to match Docker/local setup)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[api,dev]"
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Frontend (second PowerShell terminal; use npm.cmd if ExecutionPolicy blocks npm.ps1)
cd frontend
npm.cmd install
npm.cmd run dev
```

## Verification & Tests

| Suite | Command | Latest Verified Result |
| :--- | :--- | :--- |
| Python unit & API (SQLite) | `.\.venv\Scripts\pytest.exe -v` | **67 passed, 1 skipped** (live PG test skipped when `TEST_POSTGRES_URL` unset) |
| Live PostgreSQL integration | `$env:TEST_POSTGRES_URL="..."; pytest tests/test_postgres_integration.py -v` | **1 passed** (dedicated local test DB via Docker Compose) |
| Frontend tests (Vitest) | `cd frontend; npm.cmd run test` | **4 test files, 14 passed** |
| Frontend build (`tsc` + Vite) | `cd frontend; npm.cmd run build` | **Passed** (`dist/` production bundle) |
| Docker Compose E2E smoke | `http://127.0.0.1:5173` (`/`, `/api/health`, `/api/models`, `POST /api/inspections`, `GET /api/inspections`) | **Passed** (all 3 containers healthy, read-only artifact mounts confirmed) |

