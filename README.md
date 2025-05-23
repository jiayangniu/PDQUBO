# Project Overview

This repository provides a collection of scripts for:

* **Quantum and classical feature selection** using D-Wave Hybrid/QPU, Simulated Annealing, SGD, and Tabu Search
* **Data preprocessing** and **negative sampling** for recommendation datasets
* **Neural recommender training** (BPR-based) and **evaluation** (nDCG, Recall\@K, Hit\@K)
* **Feature-masking analysis** on DeepFM and FiBiNET models to measure impact on LogLoss and AUC

---

## Prerequisites

* **Python 3.8+**
* **Core libraries:** `numpy`, `pandas`, `torch`, `scikit-learn`, `tqdm`
* **DeepCTR-Torch** for DeepFM/FiBiNET:

  ```bash
  pip install deepctr-torch
  ```
* **D-Wave Ocean SDK** for quantum experiments:

  ```bash
  pip install dwave-ocean-sdk
  ```
* **Optional samplers:**

  * `neal` (SimulatedAnnealingSampler)
  * `dimod` (BinaryQuadraticModel, TabuSampler)
  * `dwave-system` (DWaveSampler, LeapHybridSampler)

---

## Connecting to D-Wave

1. **Install Ocean SDK**:

   ```bash
   pip install dwave-ocean-sdk
   ```

2. **Set your API token & endpoint**:

   ```bash
   export DWAVE_API_TOKEN="YOUR_API_TOKEN"
   export DWAVE_API_ENDPOINT="https://cloud.dwavesys.com/sapi"
   ```

3. **(Optional) Configure `~/.config/dwave/dwave.conf`**:

   ```ini
   [defaults]
   endpoint = https://cloud.dwavesys.com/sapi
   token    = YOUR_API_TOKEN
   solver   = advantage_system1
   ```

4. **Test connectivity** in Python:

   ```python
   from dwave.system import LeapHybridSampler
   sampler = LeapHybridSampler()
   print(sampler.solver.id)  # should display your solver name
   ```

---

## Folder Structure

```text
├── data/
│   ├── raw/                 # Original CSVs (URM.csv, 150_ICM.csv, 500_ICM.csv)
│   └── processed/           # Pickled and preprocessed datasets
│       ├── dataset_500.pkl
│       └── dataset_item_feature_500.pkl
│
├── scripts/                 # Standalone scripts
│   ├── data_negative_sampling.py       # Preprocessing & negative sampling
│   ├── run_hybrid_experiment.py        # D-Wave Hybrid sampling
│   ├── run_quantum_experiment.py       # QPU sampling via EmbeddingComposite
│   ├── run_simulated_annealing_experiment.py  # Simulated Annealing
│   ├── run_sgd_experiment.py           # Custom SGD sampler
│   ├── run_ts_experiment.py            # Tabu Search sampler
│   ├── train_recommender.py            # Neural recommender training (BPR)
│   ├── evaluate_utils.py               # Evaluation helper functions
│   ├── evaluate_and_aggregate_metrics.py  # Merge sampling results & compute metrics
│   ├── evaluate_sgd_metrics.py         # Evaluate SGD sampling results
│   ├── deepfm_feature_masking_evaluation.py  # Pairwise masking on DeepFM
│   ├── deepfm_individual_masking_evaluation.py  # Individual masking on DeepFM
│   ├── fibinet_individual_masking_evaluation.py  # Individual masking on FiBiNET
│   └── fibinet_pairwise_masking_evaluation.py    # Pairwise masking on FiBiNET
│
├── src/                          # Core modules
│   ├── models/                   # Model definitions (RecommenderSystem, etc.)
│   ├── utils/                    # Utility functions, metrics, loss, evaluation
│   └── training/                 # Training routines (train_model)
│
└── results/                      # Output CSVs of metrics and difference matrices
```

---

## Usage Examples

1. **Preprocess & negative sampling**:

   ```bash
   python scripts/data_negative_sampling.py  --raw-dir data/raw  --out-dir data/processed
   ```

2. **Run D-Wave Hybrid experiments**:

   ```bash
   python scripts/run_hybrid_experiment.py  --config configs/hybrid.yaml
   ```

3. **Train neural recommender**:

   ```bash
   python scripts/train_recommender.py  --data-dir data/processed  --save-dir saved_models
   ```

4. **Evaluate feature-masking**:

   ```bash
   python scripts/deepfm_feature_masking_evaluation.py  --model-dir saved_models
   ```

Adjust parameters and file paths via command-line options or by editing placeholders.

---

## Contact & License

* For questions on usage or D-Wave connection, reach out to the repository maintainer.
* Licensed under MIT. Feel free to adapt or extend for your own experiments.

