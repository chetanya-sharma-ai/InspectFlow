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
- [ ] **M2B — Scoring, Threshold Calibration & Official Test Evaluation (CLI)**
  - Exact nearest-neighbor scoring & heatmap generation
  - Threshold calibration on held-out normal (`calibration`) images
  - Final evaluation on official `test/` split (image & pixel AUROC)
  - Note: install `scikit-learn` / `scipy` when starting M2B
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
