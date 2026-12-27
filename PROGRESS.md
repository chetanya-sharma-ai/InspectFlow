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
- [ ] **M2 — Offline Feature Extraction, Memory Bank & Scoring (CLI)**
  - Frozen ResNet-18 `layer2` + `layer3` patch embeddings
  - Deterministic random memory-bank sampling
  - Exact nearest-neighbor scoring & heatmap generation
  - Threshold calibration on held-out normal (`calibration`) images
  - Final evaluation on official `test/` split (image & pixel AUROC)
- [ ] **M3 — FastAPI Backend & PostgreSQL**
- [ ] **M4 — React + TypeScript Inspection Workbench**
- [ ] **M5 — History, Runs & Threshold Tuning UI**
- [ ] **M6 — Smoke Tests, Polish & Final Documentation**

## Approved Technical Decisions

1. Start with MVTec AD `bottle`.
2. Split `train/good` deterministically into disjoint `fit` and `calibration` sets.
3. Reserve official `test/` exclusively for final evaluation.
4. Use frozen ResNet-18 `layer2` + `layer3` features.
5. Start with deterministic random bank sampling and exact nearest-neighbor scoring.
6. Calibrate anomaly threshold on held-out normal (`calibration`) images.
7. Keep offline ML separate from online inference.
8. Keep datasets and generated artifacts out of Git.
