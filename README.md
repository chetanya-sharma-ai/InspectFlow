# InspectFlow

Local MVP visual anomaly inspection workbench built around normal-only patch embeddings, deterministic random memory-bank sampling, and exact nearest-neighbor scoring.

> **Current status:** Milestone 1 (project scaffold, environment, dataset loader, manifest, and tests). The ML model, API, database, and frontend are not implemented yet.

## Approved Design Constraints

- First category: **MVTec AD `bottle`**
- Split discipline: normal `train/good` images are split deterministically into disjoint **`fit`** and **`calibration`** sets
- Strict evaluation isolation: official **`test/`** images are reserved exclusively for final evaluation
- Planned backbone (M2): frozen **ResNet-18** (`layer2` + `layer3` features)
- Planned scoring (M2): deterministic random bank sampling + exact nearest-neighbor scoring
- Planned threshold (M2/M3): calibrated on held-out normal (`calibration`) images
- Separation: offline ML (`ml/`) stays independent from future online inference (`backend/`) and UI (`frontend/`)
- Git hygiene: datasets (`data/`) and generated artifacts (`artifacts/`) are ignored by Git

## Local Setup (Windows PowerShell)

1. Create and activate a Python 3.12 virtual environment (recommended for PyTorch compatibility):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install the package and M1 dev dependencies:

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

*(Later in M2, ML dependencies will be installed with `pip install -e ".[ml,dev]"`.)*

## Manual Dataset Placement

InspectFlow does **not** download datasets automatically. Download the MVTec AD `bottle` category manually from the official MVTec AD source and extract it to:

```text
data/mvtec_ad/bottle/
├── train/good/*.png
├── test/good/*.png
├── test/<defect_type>/*.png
└── ground_truth/<defect_type>/*_mask.png
```

## Generate the Dataset Manifest

Once the dataset is in place, create the deterministic manifest (defaults: `category=bottle`, `calibration_fraction=0.2`, `seed=42`):

```powershell
python -m ml.manifest `
  --dataset-root data/mvtec_ad `
  --category bottle `
  --calibration-fraction 0.2 `
  --seed 42 `
  --output artifacts/manifests/bottle_manifest.json
```

The manifest stores POSIX relative paths, split configuration, summary counts, and enforces normal-only `fit` / `calibration` invariants.

## Run Tests

Tests use synthetic generated PNG fixtures under temporary directories and do not require downloading MVTec AD:

```powershell
pytest
```

## Run the Inspection Workbench (Windows PowerShell)

1. Start the FastAPI inference backend (from the repo root, with `.venv` active):

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

*(Optional: set `DATABASE_URL` in your environment using `.env.example` to persist inspections.)*

### Local PostgreSQL with Docker Compose

1. Copy `.env.example` to `.env` (gitignored) and set local-only values for `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT`, and `DATABASE_URL`. Never commit real credentials.

2. Start PostgreSQL (bound to `127.0.0.1` only) and verify it is healthy:

```powershell
docker compose up -d postgres
docker compose ps
```

3. Apply Alembic migrations against your database:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://<user>:<password>@127.0.0.1:5432/<db>"
alembic upgrade head
```

4. *(Optional)* Run the opt-in PostgreSQL integration test against a **dedicated empty test database** (it runs `downgrade base` and `upgrade head`, so never point it at an existing database):

```powershell
$env:TEST_POSTGRES_URL = "postgresql+psycopg://<user>:<password>@127.0.0.1:5432/inspectflow_test"
pytest tests/test_postgres_integration.py -v
```

If Docker is not yet installed on Windows, install Docker Desktop (e.g. `winget install Docker.DockerDesktop`) or native PostgreSQL 16 (`winget install PostgreSQL.PostgreSQL.16`), restart your shell, and re-run the commands above.

### Run Full Local Stack with Docker Compose

Required host model artifacts (mounted **read-only** into the backend container; MVTec datasets are never copied into images):

```text
artifacts/
├── memory_banks/bottle/
│   ├── memory_bank.npy
│   └── metadata.json
└── thresholds/bottle/
    └── threshold.json
```

1. Ensure `.env` exists (copied from `.env.example`, gitignored) with local-only PostgreSQL settings.
2. Build and start PostgreSQL, FastAPI backend (CPU-only PyTorch), and React frontend:

```powershell
docker compose up -d --build
```

3. Run Alembic migrations from the backend container (uses the `postgres` service hostname automatically):

```powershell
docker compose exec backend alembic upgrade head
```

4. Open the application:
   - Frontend UI (proxying `/api/*` → `http://backend:8000/`): `http://localhost:5173`
   - Backend API / OpenAPI docs: `http://127.0.0.1:8000/docs`

5. Check status or stop containers (preserves the `inspectflow_postgres_data` volume):

```powershell
docker compose ps
docker compose down
```

*(Never pass `-v` to `docker compose down` unless you intentionally want to delete the PostgreSQL volume.)*

### Run Locally Without Docker (Dev Servers)

1. Start the FastAPI inference backend (from the repo root, with `.venv` active): `uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload` (optionally set `DATABASE_URL`).
2. In a second PowerShell terminal, install frontend dependencies (first time only) and start the Vite dev server (proxies `/api/*` to `http://127.0.0.1:8000`):

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

*(Use `npm.cmd` on Windows if PowerShell execution policy blocks `npm.ps1`.)*

3. Open `http://localhost:5173`. Run frontend tests or production build with:

```powershell
cd frontend
npm.cmd run test
npm.cmd run build
```

## OneDrive Note

This workspace lives under `OneDrive`. Keep `.venv/`, `data/`, and `artifacts/` excluded from Git (already configured in `.gitignore`), and consider storing large datasets outside synced folders if sync slows down disk I/O (you can pass any external path via `--dataset-root`).
