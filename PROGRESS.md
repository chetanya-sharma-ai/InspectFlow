# InspectFlow Progress

## Milestones

- [x] **M1 — Environment, Scaffold, Dataset Loader & Manifest**
  - Python 3.12 `.venv` created and editable install configured via `pyproject.toml`
  - Minimal folders: `ml/`, `tests/`, `data/`, `artifacts/`
  - `.gitignore` excludes virtualenvs, datasets, generated artifacts, and secrets
  - Deterministic normal-only `fit` / `calibration` split with isolated official `test` set (`ml/dataset.py`)
  - Validated JSON manifest builder/loader and CLI (`ml/manifest.py`)
  - Unit tests using synthetic generated fixtures (`tests/`)
  - `README.md` setup instructions (no auto-download)
  - Real-dataset verification (2026-12-27, `C:\Users\sharm\Datasets\mvtec_ad\bottle`, `seed=42`, `calibration_fraction=0.2`):
    - Manifest written to `artifacts/manifests/bottle_manifest.json` (`total=292`: `fit=167`, `calibration=42`, `test=83` [`good=20`, `broken_large=20`, `broken_small=22`, `contamination=21`])
    - Verified `fit` and `calibration` are disjoint, normal-only (`label=0`, no masks), restricted to `bottle/train/good/`, and cover all 209 train images deterministically
    - Verified official `test/` images (83) and ground-truth masks (63) remain isolated under `bottle/test/` and `bottle/ground_truth/`, with zero overlap against `fit`/`calibration` and all files readable (`900x900` RGB images, `900x900` `L` masks)
    - `pytest -v`: **13 passed in 2.45s**
- [x] **M2A — Frozen ResNet-18 Feature Extraction & Normal Memory Bank**
  - Installed CPU PyTorch stack (`torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`) into `.venv`
  - Frozen `torchvision` ResNet-18 extractor with explicit `ResNet18_Weights.IMAGENET1K_V1` default (`ml/features.py`); drops `layer4`/`fc`, extracts `layer2` + `layer3`, applies `3×3` local average pooling, bilinear-aligns `layer3` to `layer2`, concatenates into 384-d patch embeddings
  - Normal-only `fit` patch memory bank builder, deterministic random subsampling without replacement (`np.random.default_rng`), safe `float32` `.npy` + versioned `metadata.json` persistence with SHA-256 integrity checks, and CLI (`ml/memory_bank.py`)
  - Focused lightweight unit tests (`tests/test_features.py`, `tests/test_memory_bank.py`) using `weights=None` and synthetic fixtures — `pytest -v`: **29 passed in 5.69s**
  - Real-dataset verification (2026-12-27, `C:\Users\sharm\Datasets\mvtec_ad\bottle`, `IMAGENET1K_V1`, `image_size=224`, `sampling_fraction=0.1`, `seed=42`):
    - Built strictly from `fit` split only (`167` normal images, `28×28` grid = `784` patches/image, `130,928` total patches; zero overlap with `calibration`/`test`)
    - Subsampled bank saved outside Git to `artifacts/memory_banks/bottle/` (ignored by `.gitignore`): `shape=(13093, 384)`, `float32`, `memory_bank.npy` = `20,110,976` bytes (~`19.18 MiB`, raw array `20,110,848` bytes), `metadata.json` = `7,443` bytes, elapsed `41.14s` (including one-time weight download)
    - Verified `load_memory_bank` round-trip, SHA-256 (`2befeab0e335e7cc94eb873d6700ff824f1f8699f2abbb895e52d4ee177e43a0`), finite values (`[0.0, 2.2595]`, mean L2 norm `4.2518`), and exact `fit`-only sample IDs
- [x] **M2B — Exact Nearest-Neighbor Scoring & Heatmap Generation**
  - Implemented `ml/scoring.py` reusing `load_memory_bank`, `preprocess_images`, and `ResNet18FeatureExtractor`
  - Chunked exact Euclidean NN distance computation (`torch.cdist` with `compute_mode="donot_use_mm_for_euclid_dist"`, avoiding quadratic-expansion cancellation); default chunk buffer `256×4096` float32 (**4 MiB**)
  - Returns `patch_scores` (`(H_p, W_p)`), `image_score` (max patch distance), and bilinearly upsampled `heatmap` (`align_corners=False`, original `(H, W)` dimensions)
  - Strict model-to-bank metadata compatibility validation (`weights`, `layers`, `image_size`, `pool_kernel_size`, `resize_mode`, `align_mode`, `align_target`, `embedding_dim`, `normalization`)
  - Focused tests in `tests/test_scoring.py` (known exact distances, chunked vs unchunked agreement, output shapes, invalid inputs, heatmap alignment, compatibility rejection) — `pytest -v`: **39 passed in 6.21s**
  - Official `test/` images not processed yet
- [x] **M2C — Normal-Only Threshold Calibration (CLI)**
  - Implemented `ml/calibration.py` reusing `AnomalyScorer.from_bank_dir` and saved `bottle` memory bank (`load_memory_bank`)
  - Strictly validates calibration-only normal records (`split == "calibration"`, `label == 0`, no masks, zero overlap with `fit`/`test` and bank `fit` IDs)
  - Configurable quantile threshold (default `q=0.99`, `method="linear"` / Hyndman & Fan Type 7), flag rule `image_score > threshold` (`score_gt_threshold`)
  - Saves versioned `threshold.json` (schema v1) with bank SHA-256/shape/dtype, category, quantile/method, calibration count & IDs, threshold, and full scoring config; rejects incompatible banks/configs
  - Synthetic tests in `tests/test_calibration.py` — `pytest -v`: **42 passed in 6.10s**
  - Real-dataset calibration (2026-12-27, `bottle` `calibration` split only, 42 images, zero `test/` images touched):
    - Saved to `artifacts/thresholds/bottle/threshold.json` (`8,702` bytes, ignored by `.gitignore`)
    - `threshold = 1.595413` (`q=0.99`, `linear`), `min=1.133335`, `p50=1.292403`, `p90=1.513492`, `p95=1.577009`, `max=1.603824`, `mean=1.321495`, `std=0.127910`, `1/42` flagged (`> threshold`), elapsed `99.9s`
- [x] **M2D-1 — Mean-Image Baseline & Evaluation Framework**
  - Implemented `ml/baseline.py` (normal-only `fit` mean RGB template, mean-channel absolute pixel difference scoring with `max` image aggregation and bilinear `align_corners=False` upsampling, normal-only `calibration` threshold, SHA-256 verified save/load)
  - Implemented `ml/evaluation.py` (pure-NumPy tie-safe image AUROC, average precision, precision/recall/F1, FPR, aligned pixel-level AUROC, missing-class `None` handling, schema v1 `evaluation.json` + `predictions.json` persistence under gitignored `artifacts/evaluations/`)
  - Added synthetic tests (`tests/test_baseline.py`, `tests/test_evaluation.py`) — `pytest -v`: **47 passed in 6.10s**
  - Existing ResNet-18 detector and calibrated threshold unchanged; official `test/` images not processed yet
- [x] **M2D-2 — Final Evaluation on Official Test Split**
  - Frozen single-pass evaluation on official MVTec AD `bottle` `test/` split (`83` images: `20` `good`, `20` `broken_large`, `22` `broken_small`, `21` `contamination`; aligned `900×900` masks; zero tuning on test results)
  - Updated `ml/evaluation.py` `compute_pixel_auroc` to exact streaming Mann-Whitney U (`float32` minority class) for low-RAM full-resolution evaluation
  - Mean-image baseline (`fit=167`, `cal=42`, `template_sha256=871279c3...`, `threshold=0.652510` @ `q=0.99` `linear`, eval `17.03s`):
    - Image AUROC **`0.8619`**, AP **`0.9600`**, Pixel AUROC **`0.8417`**
    - Precision **`1.0000`**, Recall **`0.6190`**, F1 **`0.7647`**, FPR **`0.0000`** (`TP=39, FP=0, TN=20, FN=24`)
  - Frozen ResNet-18 patch NN (`fit=167`, `cal=42`, `bank_sha256=2befeab0...`, `shape=(13093, 384)`, `threshold=1.595413` @ `q=0.99` `linear`, eval `204.87s`):
    - Image AUROC **`1.0000`**, AP **`1.0000`**, Pixel AUROC **`0.9822`**
    - Precision **`1.0000`**, Recall **`1.0000`**, F1 **`1.0000`**, FPR **`0.0000`** (`TP=63, FP=0, TN=20, FN=0`)
  - Artifacts saved under gitignored `artifacts/baselines/bottle/` and `artifacts/evaluations/{bottle_baseline,bottle_resnet18}/`
  - Full test suite verified after streaming pixel AUROC change (47 passed)
- [x] **M3A — Minimal FastAPI Inference Backend**
  - Added `backend/` package (`config.py`, `heatmap.py`, `registry.py`, `schemas.py`, `main.py`) and installed `fastapi`, `uvicorn`, `python-multipart`, `httpx` (`pyproject.toml` updated with `api` extra and `backend*` package discovery)
  - Endpoints: `GET /health`, `GET /models`, `POST /inspections` (multipart `category` + `image`)
  - Thread-safe load-once `ModelRegistry` reusing `AnomalyScorer.from_bank_dir` and `load_threshold_metadata` (validates bank/threshold compatibility); returns `score`, `threshold`, `flagged`, `comparison_rule`, `model_version`, and base64-encoded PNG heatmap
  - Explicit HTTP errors for unsupported categories (`404`), blank/empty/invalid images (`400`), oversized uploads (`413`), and missing/invalid artifacts (`503`)
  - Focused mock-scorer API tests (`tests/test_api.py`) — `pytest -v`: **51 passed in 5.08s** (1 benign Starlette `httpx`/`httpx2` deprecation warning)
  - Frozen models, calibrated thresholds, and official `test/` evaluation untouched; PostgreSQL and React deferred to M3B/M4
- [x] **M3B — PostgreSQL Persistence & Inspection History API**
  - Added SQLAlchemy 2.x + Alembic + `psycopg[binary]` v3 (`pyproject.toml` updated, `.env.example` added)
  - Schema (`backend/db.py`, `alembic/versions/0001_initial_schema.py`): `model_runs` (unique on `model_version`, `category`) and `inspections` (`model_run_id`, `model_version`, `category`, `score`, `threshold`, `flagged`, `comparison_rule`, `image_height`, `image_width`, `patch_grid_h`, `patch_grid_w`, `created_at` UTC); raw images and heatmaps are excluded from the database
  - Updated `backend/config.py`, `backend/schemas.py`, and `backend/main.py`: persists successful `POST /inspections` results when `DATABASE_URL` is configured, added `GET /inspections` (paginated, newest-first, optional `category` filter) and `GET /inspections/{id}` (`404` missing, `503` unconfigured DB)
  - Added `tests/test_db_api.py` covering Alembic `upgrade head`/`downgrade base`, no-blob schema check, persistence/retrieval, `model_runs` reuse, pagination, missing records, and unconfigured-DB `503`
  - **Test database note:** PostgreSQL is not installed locally (no `psql`, service, Docker, or `DATABASE_URL`), so migrations and persistence were tested against temporary **SQLite** databases only
  - `pytest -v`: **54 passed in 6.74s** (4 benign deprecation warnings)
  - Frozen models, calibrated thresholds, and official `test/` evaluation untouched; React and deployment deferred to M4+
- [x] **M4A — React + TypeScript Inspection Workbench (Vite)**
  - Scaffolded `frontend/` (React 19, TypeScript 5.7, Vite 6, Vitest + Testing Library + jsdom)
  - Added typed API client (`frontend/src/api/{types,client}.ts`) for `GET /health`, `GET /models`, and multipart `POST /inspections`
  - Built responsive `InspectPage` (`frontend/src/pages/InspectPage.tsx`, `frontend/src/index.css`) with category selector from `GET /models`, image upload/preview, score/threshold/flag decision readout, aligned original + PNG heatmap overlay, adjustable opacity slider, and loading/error states
  - Configured Vite dev proxy (`/api` → `http://127.0.0.1:8000`, override via `VITE_API_PROXY_TARGET`)
  - Documented Windows PowerShell run/test/build commands (using `npm.cmd`) in `README.md`
  - Frontend tests & build verified (`npm.cmd run test`: 7 passed; `vite/client` type ref added in `src/vite-env.d.ts` during M4B so `tsc --noEmit && vite build` passes cleanly)
  - ML models, thresholds, and official `test/` evaluation untouched
- [x] **M4B — Inspection History & Detail View (Frontend)**
  - Extended typed API client (`frontend/src/api/{types,client}.ts`) with `fetchInspections` (`GET /inspections` with `limit`, `offset`, optional `category`) and `fetchInspectionById` (`GET /inspections/{id}`)
  - Added shared formatting helpers (`frontend/src/utils/format.ts`) reused by `InspectPage` and `HistoryPage`
  - Built `HistoryPage` (`frontend/src/pages/HistoryPage.tsx`) with responsive table (`@container` stacked cards on narrow screens, sticky headers), timestamp/category/score/threshold/flagged status/model version columns, refresh button, pagination (`limit=10`), side detail panel calling `GET /inspections/{id}`, and loading/empty/error states
  - Added accessible `<nav aria-label="Primary">` switching between Inspect and History in `frontend/src/App.tsx` with `aria-current="page"` and hash sync (`#inspect` / `#history`)
  - Reused existing styles/tokens in `frontend/src/index.css`; fixed `ImportMeta.env` typing via `frontend/src/vite-env.d.ts`
  - Added focused tests (`client.test.ts` extended, `HistoryPage.test.tsx`, `App.test.tsx`)
  - `npm.cmd run test`: **4 files, 14 passed in 2.77s**
  - `npm.cmd run build` (`tsc --noEmit && vite build`): **passed in 603ms** (`dist/assets/index-*.js` 240.19 kB, CSS 12.24 kB)
  - Frozen ML models, thresholds, backend API, and official `test/` evaluation untouched
- [x] **M5A — Docker Compose & PostgreSQL Verification**
  - Added `docker-compose.yml` (`postgres:16-alpine`, env-driven `POSTGRES_*` placeholders, loopback `127.0.0.1` binding, named volume `inspectflow_postgres_data`, `pg_isready` healthcheck; no real credentials)
  - Updated `.env.example` with `POSTGRES_*` and `TEST_POSTGRES_URL` placeholders and documented Windows setup/migration/test commands in `README.md`
  - Added opt-in `tests/test_postgres_integration.py` (skipped unless `TEST_POSTGRES_URL` is set) covering Alembic `downgrade base`/`upgrade head`, persistence, retrieval, pagination, and `model_runs` reuse against a dedicated PostgreSQL test database
  - Existing SQLite tests remain intact and passing
  - **Live PostgreSQL verified:** **1 test passed** against the dedicated local PostgreSQL test database via Docker Compose
  - Local Python suite without `TEST_POSTGRES_URL`: `.\.venv\Scripts\pytest.exe -v` — **54 passed, 1 skipped, 4 warnings in 12.54s**
  - `frontend` `npm.cmd run test`: **4 files, 14 passed in 3.62s**; `npm.cmd run build`: **passed in 596ms**
  - Frozen ML models, calibrated thresholds, and official `test/` evaluation untouched
- [x] **M5B — Containerize Complete Local Application (Docker Compose)**
  - Added `.dockerignore`, `frontend/.dockerignore`, `backend/Dockerfile` (`python:3.12-slim`, CPU-only `torch`/`torchvision`, non-root `appuser`, `/health` check), `frontend/Dockerfile` (`node:22-alpine` build → `nginx:1.27-alpine` runtime), and `frontend/nginx.conf` (`/api/` → `http://backend:8000/` with `25m` upload limit and SPA fallback)
  - Extended `docker-compose.yml` preserving `postgres` and `inspectflow_postgres_data`; added `backend` (connects via `postgres` service hostname, mounts `artifacts/memory_banks` and `artifacts/thresholds` read-only, persists torch weights in `inspectflow_torch_cache`) and `frontend` (`http://localhost:5173`)
  - Documented required artifact paths, migration command, startup commands, and local URLs in `README.md`
  - Built images cleanly (`inspectflow-frontend` in `29s`, `inspectflow-backend` in `3m 31s`); `docker compose up -d` brought all 3 services healthy (`postgres`, `backend`, `frontend`)
  - Ran `docker compose exec -T backend alembic upgrade head` → `0001_initial_schema (head)`
  - End-to-end smoke test through `http://127.0.0.1:5173` passed: `/` `200`, `/api/health` `ok` (`bottle` loaded, `database_configured=true`), `/api/models` `ready`, `POST /api/inspections` using normal `fit` image `bottle/train/good/000.png` (`score=1.2021`, `threshold=1.5954`, `flagged=false`, `900×900` PNG heatmap, `inspection_id=1`), `GET /api/inspections` (`total=1`), and `GET /api/inspections/1` matched
  - Verified `/app/data` absent in backend container and both artifact mounts are read-only; frozen models, thresholds, and official `test/` evaluation untouched
- [x] **M6 — Smoke Tests, Polish & Final Documentation**
  - Rewrote `README.md` with problem & solution, Mermaid architecture diagram, ML pipeline & evaluation methodology, actual MVTec AD `bottle` benchmark results & honest limitations, API endpoint reference, dataset licensing (CC BY-NC-SA 4.0) & read-only artifact setup, Docker Compose usage, and verified test counts
  - Created `PORTFOLIO.md` with a 90-second demo video storyboard, permitted-image screenshot guide, 4 truthful quantified resume bullets, and a LinkedIn launch post draft
  - Verified all cited metrics directly against `artifacts/evaluations/{bottle_baseline,bottle_resnet18}/evaluation.json`
  - Application code, frozen ML models, calibrated thresholds, and official `test/` evaluation untouched
- [x] **M7 — Final Technical Correctness Review**
  - Fixed `build_model_version` collision risk in `backend/registry.py`: now computes a canonical SHA-256 config fingerprint (`<backbone>-<bank_sha12>-cfg<cfg_sha12>-v<schema>`) covering full `bank_sha256`, backbone metadata, semantic `scoring_config`, `comparison_rule`, `quantile`, `quantile_method`, sorted `calibration.sample_ids`, and exact `threshold` (excludes execution-only chunk tiling knobs `query_chunk_size`/`bank_chunk_size`)
  - Added conflict detection guard in `backend/db.py` (`get_or_create_model_run`) raising `ValueError` if an existing `(model_version, category)` row disagrees on `threshold`, `comparison_rule`, `bank_sha256`, `backbone_name`, or `backbone_weights`
  - Preserved existing DB history untouched (no migration needed; `model_version` stays `String(128)`); existing bottle artifacts compute `resnet18-2befeab0e335-cfg4730cc397da6-v1` (len `40`) read-only without modification
  - Added `tests/test_model_version.py` (13 tests) and updated `tests/test_api.py` and `tests/test_db_api.py` assertions
  - Fixed `README.md` (and aligned `PORTFOLIO.md`) to clarify that `4 MiB` is the pairwise distance chunk buffer (not total process peak RAM), distinguish total offline evaluation elapsed time from isolated inference latency, and match the CPU-only PyTorch local install command
  - Verification results: `.\.venv\Scripts\pytest.exe -v` (**67 passed, 1 skipped, 4 warnings in 20.48s**; `TEST_POSTGRES_URL` unset so live PG test skipped without touching app DB), frontend `npm.cmd run test` (**4 files, 14 passed in 6.85s**), `npm.cmd run build` (**passed in 1.64s**)
  - Frozen ML models, thresholds, benchmark results, and existing DB records untouched; official `test/` evaluation not rerun
- [x] **M8 — Final Portfolio Demonstration Kit**
  - Expanded `PORTFOLIO.md` with a 90-second recording script (exact screen actions + narration), 4-screenshot checklist with capture instructions (architecture diagram, normal inspection, flagged inspection with heatmap, history detail panel), MVTec AD CC BY-NC-SA 4.0 licensing/attribution guidance, and local Docker Compose demo reproduction steps (including post-M7 rebuild/versioning note)
  - Preserved resume bullets and LinkedIn announcement draft; no screenshots invented, nothing published, and no application code, ML artifacts, or official `test/` evaluation changed
- [x] **M9 — Final Internship Portfolio Materials**
  - Finalized ATS-friendly resume-ready project entry (4 verified bullets), AI/ML undergraduate LinkedIn announcement draft, GitHub repository description, and 15 relevant topics in `PORTFOLIO.md`
  - All cited metrics restricted to verified single-category MVTec AD `bottle` results and test counts; no code, ML artifacts, thresholds, or DB records changed; nothing published or pushed
- [x] **M10 — Interview Defense Guide**
  - Created `INTERVIEW_PREP.md` grounded in the actual codebase (`ml/`, `backend/`, `frontend/`, `tests/`, `alembic/`, `docker-compose.yml`) and measured results
  - Includes 30 technical Q&As across all 10 requested areas (each with source references and follow-up questions), 5 deep-understanding implementation questions, a 2-minute spoken project explanation, and a 7-day practice schedule
  - No application code, ML artifacts, thresholds, or DB records modified; nothing published, committed, or pushed

## Approved Technical Decisions

1. Start with MVTec AD `bottle`.
2. Split `train/good` deterministically into disjoint `fit` and `calibration` sets.
3. Reserve official `test/` exclusively for final evaluation.
4. Use frozen ResNet-18 `layer2` + `layer3` features.
5. Start with deterministic random bank sampling and exact nearest-neighbor scoring.
6. Calibrate anomaly threshold on held-out normal (`calibration`) images.
7. Keep offline ML separate from online inference.
8. Keep datasets and generated artifacts out of Git.
