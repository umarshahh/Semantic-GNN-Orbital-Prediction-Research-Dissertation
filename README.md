# SemanticGNN — Notebook Pipeline

End-to-end research pipeline for cooperative satellite drag-anomaly detection using a Spatio-Temporal Graph Attention Network on OneWeb constellation TLE data.

---

## Pipeline Overview

```
NB01  →  NB02  →  NB03  →  NB04  →  NB05  →  NB06
Data     Graph    Drag     Model    Eval     Viz
Eng.    Const.   Sim.     Train    & Test   Figs
```

Each notebook writes all its outputs to `data/processed/`, `data/weights/`, or `data/results/` before the next notebook reads them. They must be run in order.

---

## Data Locations

> **Raw and processed data are not tracked in this repository** due to file size.

| Dataset | Description | Size (approx.) |
|---|---|---|
| `data/raw/tle_records_oneweb.csv` | 2.45 M raw TLE records for OneWeb constellation | ~300 MB |
| `data/processed/X_nominal.npy` | SGP4-propagated ECI state vectors (648 × 1440 × 6) | ~21 MB |
| `data/processed/perturbed/` | 48 drag-residual scenario arrays (float32) | ~1.3 GB |
| `data/weights/` | Model checkpoints (best + every-25-epoch saves) | ~250 MB |
| `data/results/predictions_*.npy` | Cached inference predictions (3 arrays) | ~500 MB |
| `data/results/figures/ch_figs/` | 35+ publication figures at 300 dpi | ~500 MB |

### 📁 OneDrive Download (Required)

The `data/raw/` and `data/processed/` folders (along with `data/weights/` and `data/results/`) are **too large to host on GitHub** and must be downloaded separately from OneDrive before running the notebooks:

**🔗 Download link:** [OneDrive — SemanticGNN Dataset & Artifacts](https://outlookuwicac-my.sharepoint.com/:f:/g/personal/st20328506_outlook_cardiffmet_ac_uk/IgAjnqhT7E2lTo0pTQ923bk6Acwlo9YiAj5XkQ97Ef8bF4w?e=n6Ju4m)

#### Setup instructions

1. Open the OneDrive link above and download the following folders:
   - `data/` — raw OneWeb TLE CSV
   - `processed/` — cleaned arrays, graph tensors, perturbed residuals

2. After download, place them under the repository root so the final layout matches:

   ```
   Semantic-GNN-Orbital-Prediction-Research-Dissertation/
   ├── data/
   │   ├── raw/
   │   ├── processed/
   └── notebooks/
   ```

3. All notebooks resolve paths relative to the repo root. If you mount the data elsewhere, update the `ROOT` / data path variables at the top of each notebook accordingly.

> ⚠️ Without downloading the `data/` folder from OneDrive, the notebooks will fail at the first `np.load` / `torch.load` call.

---

## Notebooks

### 01 — Data Engineering (`01_data_engineering.ipynb`)

Ingests the raw OneWeb TLE CSV, validates orbital elements with SGP4, deduplicates records, detects outliers via IQR, and groups satellites into 12 orbital planes using a RAAN tolerance of 1.0°. Stratifies planes into train / val / test splits to prevent data leakage. Computes per-feature statistics on the training split only.

| | |
|---|---|
| **Input** | `data/raw/tle_records_oneweb.csv` (2.45 M rows) |
| **Outputs** | `data/processed/oneweb_clean.parquet`, `orbital_planes_v2.csv`, `feature_stats_train.json`, `data_quality_report.json` |
| **Key constants** | `RAAN_TOLERANCE = 1.0°`, `SNAPSHOT_DATE = 2025-12-30`, `SEED = 42` |

---

### 02 — Graph Construction (`02_graph_construction.ipynb`)

Propagates 648 satellite trajectories for 24 hours at 60-second resolution using SGP4, producing a normalised (648 × 1440 × 6) ECI state-vector array. Builds a directed Leader→Follower graph (636 edges) with intra-plane topology. Generates per-split edge index tensors and node index maps to enforce split boundaries during message passing.

| | |
|---|---|
| **Input** | `orbital_planes_v2.csv`, `data_quality_report.json` |
| **Outputs** | `X_nominal.npy` (648 × 1440 × 6), `edge_index.pt`, `edge_index_{train,val,test}.pt`, `norad_id_order.npy`, `node_index_map.json` |
| **Key constants** | `N_STEPS = 1440`, `DT_SECONDS = 60`, `T_START = 2025-12-31 00:00 UTC` |

---

### 03 — Drag Simulation (`03_drag_simulation.ipynb`)

Simulates atmospheric drag perturbations across 4 amplitude magnitudes (−1×10⁻⁷ to −1×10⁻⁵ km/s²) for each of 12 orbital planes, generating 48 residual scenarios. Perturbation timing is staggered by mean anomaly so each follower encounters the drag blob after the leader, reflecting physical propagation delay. Outputs float32 residual arrays and a scenario manifest.

| | |
|---|---|
| **Input** | `X_nominal.npy`, `orbital_planes_v2.csv`, `node_index_map.json` |
| **Outputs** | `data/processed/perturbed/residual_{plane}_{amp}.npy` × 48, `scenario_manifest.json` (~1.3 GB total) |
| **Key constants** | `AMPLITUDES = [-1e-7, -5e-7, -1e-6, -1e-5]`, `SIGMA_STEPS = 10` |

---

### 04 — Model Training (`04_model_training.ipynb`)

Trains two models in parallel for 300 epochs:

- **SemanticGNN_Attention** — LSTM temporal encoder (32 hidden) + 2-layer Graph Attention Network (4 heads, 32 hidden).
- **BaselineModel** — identical LSTM encoder, no message-passing edges (ablation control).

Uses weighted MSE loss (10× drag-window upweighting), gradient accumulation over 4 scenarios, gradient clipping (norm 1.0), and a StepLR schedule (γ = 0.5 every 100 epochs). Residual arrays are pre-cached to GPU to eliminate CPU↔GPU transfer overhead.

| | |
|---|---|
| **Input** | `X_nominal.npy`, `edge_index_{train,val}.pt`, `node_index_map.json`, 48 residual files, `scenario_manifest.json` |
| **Outputs** | `data/weights/best_gnn.pth`, `data/weights/best_baseline.pth`, periodic checkpoints every 25 epochs, `training_log.csv`, `training_summary.json` |
| **Key hyperparameters** | `T_WINDOW = 60`, `EPOCHS = 300`, `LR = 1e-4`, `DRAG_WEIGHT = 10.0`, `GRAD_ACCUM_STEPS = 4` |

---

### 05 — Evaluation (`05_evaluation.ipynb`)

Runs sliding-window inference on 12 test-split scenarios and computes the drag-RMSE ratio (drag-window RMSE ÷ pre-drag RMSE) as the primary detection metric. Performs:

- **Wilcoxon signed-rank test** (one-sided, H₁: GNN > baseline) on per-satellite paired ratios.
- **Bootstrap 95% CI** on scenario-level RMSE differences.
- **Precision / Recall / F1** at detection threshold K = 2.0.
- **Anticipation gain** — how many timesteps before follower drag onset the GNN fires.
- **Ablation** — re-runs GNN weights without edges to isolate graph contribution.
- **Sensitivity sweep** — minimum detectable drag amplitude.

Predictions are cached to disk so subsequent analysis cells can skip inference.

| | |
|---|---|
| **Input** | `X_nominal.npy`, `edge_index_test.pt`, `best_gnn.pth`, `best_baseline.pth`, perturbed residuals |
| **Outputs** | `predictions_{gnn,baseline,ablation}.npy`, `rmse_table.csv`, `evaluation_results.json`, evaluation figures in `data/results/figures/` |
| **Key constants** | `T_WINDOW = 60`, `DETECTION_K = 2.0`, `PRE_DRAG_STEPS = 30`, `DRAG_WINDOW = 80` |

---

### 06 — Visualisations (`06_visualizations.ipynb`)

Generates 35+ publication-ready dissertation figures (300 dpi PNG) purely from saved artifacts — no model re-execution required. Figures are organised into 8 sections:

1. Conceptual & pipeline diagrams
2. Data engineering metrics (quality waterfall, split composition, feature distributions)
3. Graph topology (3-D orbital configuration, semantic vs. proximity edge comparison)
4. Drag simulation (multi-panel profiles, residual heatmaps, timing)
5. Model architecture (block diagram, GAT attention detail)
6. Training dynamics (convergence curves, gradient norms, LR schedule)
7. Evaluation results (error boxplots, confusion matrix, per-plane ratios)
8. Anticipation analysis (multi-plane time series, Wilcoxon test chart)

| | |
|---|---|
| **Input** | All artifacts from NB01–NB05 |
| **Outputs** | `data/results/figures/ch_figs/F3_*.png`, `M*.png` (35+ files), `figure_manifest.json` |

---

## Directory Structure

```
ResearchProject/               ← ROOT (Path('../../') from notebooks/)
├── data/
│   ├── raw/                   ← ⚠️  NOT in repo — see Drive link above
│   │   └── tle_records_oneweb.csv
│   ├── processed/             
│   │   ├── orbital_planes_v2.csv
│   │   ├── X_nominal.npy
│   │   ├── edge_index*.pt
│   │   ├── node_index_map.json
│   │   ├── feature_stats_train.json
│   │   ├── data_quality_report.json
│   │   └── perturbed/         ← ~1.3 GB, 48 residual scenarios
│   ├── weights/               
│   │   ├── best_gnn.pth
│   │   └── best_baseline.pth
│   └── results/               
│       ├── evaluation_results.json
│       ├── rmse_table.csv
│       └── figures/ch_figs/
├── notebooks/              ← This folder
│   ├── 01_data_engineering.ipynb
│   ├── 02_graph_construction.ipynb
│   ├── 03_drag_simulation.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_evaluation.ipynb
│   ├── 06_visualizations.ipynb
│   ├── requirements.txt
│   └── README.md
└── src/                       ← Shared utilities (imported by notebooks)
```

---

## Installation

```bash
# 1. Clone the repo and enter the project
git clone https://github.com/umarshahh/SemanticGNN.git
cd SemanticGNN

# 2. Create a virtual environment (Python ≥ 3.10)
python3 -m venv .venv && source .venv/bin/activate

# 3. Install notebook dependencies
pip install -r requirements.txt

# 4. Install the local src package in editable mode
pip install -e .
```

For PyTorch + PyTorch Geometric with CUDA support, follow the install notes inside `requirements.txt`.

---

## Running the Pipeline

Run notebooks strictly in order:

```bash
# From the repo root
jupyter lab notebooks/v2/
```

Or execute headlessly:

```bash
pip install nbconvert
for nb in 01 02 03 04 05 06; do
  jupyter nbconvert --to notebook --execute notebooks/${nb}_*.ipynb \
    --output notebooks/${nb}_executed.ipynb
done
```

> NB03 generates ~1.3 GB of residual data. NB04 benefits significantly from a GPU; CPU training will be slow.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Plane-level train/val/test split | Prevents satellites from the same orbital plane appearing in multiple splits, eliminating topology leakage |
| Z-score stats from training split only | Ensures evaluation uses unseen normalisation statistics |
| Weighted MSE (10× drag window) | Prevents model from collapsing to zero predictions on imbalanced drag-event windows |
| GPU pre-caching of residuals | Eliminates repeated CPU↔GPU transfers during gradient accumulation |
| Disk-cached predictions in NB05 | Allows re-running analysis cells without re-executing slow sliding-window inference |
