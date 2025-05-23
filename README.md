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

````text
├── ICM
│   ├── 150_ICM.csv
│   └── 500_ICM.csv
├── README.md
└── code
    ├── Quantum_annealing
    │   ├── QA_sample.py
    │   ├── SA_sample.py
    │   ├── SGD_sample.py
    │   ├── TS_sample.py
    │   └── hybrid_sample.py
    └── based model
        ├── CTR
        │   ├── DeepFM
        │   │   ├── CTR.py
        │   │   └── CTR_eval.py
        │   └── FiBiNET
        │       ├── CTR.py
        │       └── CTR_eval.py
        ├── KNN
        │   ├── calculated_nDCG_150.py
        │   └── calculated_nDCG_500.py
        ├── MLP
        │   ├── NN_sample_result.py
        │   ├── NN_sample_result_500_retrain.py
        │   ├── NN_sample_result_retrain.py
        │   ├── data
        │   │   ├── __pycache__
        │   │   │   ├── datasets.cpython-310.pyc
        │   │   │   ├── datasets.cpython-312.pyc
        │   │   │   └── datasets.cpython-38.pyc
        │   │   └── datasets.py
        │   ├── scripts
        │   │   ├── __pycache__
        │   │   │   └── train_model.cpython-310.pyc
        │   │   ├── conbination.py
        │   │   └── preprocess_data.py
        │   └── src
        │       ├── config.py
        │       ├── models
        │       │   ├── __pycache__
        │       │   │   ├── model.cpython-310.pyc
        │       │   │   ├── model.cpython-312.pyc
        │       │   │   └── model.cpython-38.pyc
        │       │   └── model.py
        │       ├── training
        │       │   ├── __pycache__
        │       │   │   ├── train.cpython-310.pyc
        │       │   │   ├── train.cpython-312.pyc
        │       │   │   └── train.cpython-38.pyc
        │       │   └── train.py
        │       └── utils
        │           ├── __pycache__
        │           │   ├── evaluate.cpython-310.pyc
        │           │   ├── evaluate.cpython-312.pyc
        │           │   ├── evaluate.cpython-38.pyc
        │           │   ├── loss_functions.cpython-310.pyc
        │           │   ├── loss_functions.cpython-312.pyc
        │           │   ├── loss_functions.cpython-38.pyc
        │           │   ├── metrics.cpython-310.pyc
        │           │   ├── metrics.cpython-312.pyc
        │           │   ├── metrics.cpython-38.pyc
        │           │   ├── utils.cpython-310.pyc
        │           │   ├── utils.cpython-312.pyc
        │           │   └── utils.cpython-38.pyc
        │           ├── evaluate.py
        │           ├── loss_functions.py
        │           ├── metrics.py
        │           └── utils.py
        └── NCF
            ├── NCF_sample_result.py
            ├── NCF_sample_result_150.py
            ├── data
            │   ├── __pycache__
            │   │   ├── datasets.cpython-310.pyc
            │   │   ├── datasets.cpython-312.pyc
            │   │   └── datasets.cpython-38.pyc
            │   └── datasets.py
            ├── scripts
            │   ├── __pycache__
            │   │   └── train_model.cpython-310.pyc
            │   ├── conbination.py
            │   └── preprocess_data.py
            └── src
                ├── __pycache__
                │   ├── config.cpython-310.pyc
                │   ├── config.cpython-312.pyc
                │   └── config.cpython-38.pyc
                ├── config.py
                ├── models
                │   ├── __pycache__
                │   │   ├── model.cpython-310.pyc
                │   │   ├── model.cpython-312.pyc
                │   │   └── model.cpython-38.pyc
                │   └── model.py
                ├── training
                │   ├── __pycache__
                │   │   ├── train.cpython-310.pyc
                │   │   ├── train.cpython-312.pyc
                │   │   └── train.cpython-38.pyc
                │   └── train.py
                └── utils
                    ├── __pycache__
                    │   ├── evaluate.cpython-310.pyc
                    │   ├── evaluate.cpython-312.pyc
                    │   ├── evaluate.cpython-38.pyc
                    │   ├── loss_functions.cpython-310.pyc
                    │   ├── loss_functions.cpython-312.pyc
                    │   ├── loss_functions.cpython-38.pyc
                    │   ├── metrics.cpython-310.pyc
                    │   ├── metrics.cpython-312.pyc
                    │   ├── metrics.cpython-38.pyc
                    │   ├── utils.cpython-310.pyc
                    │   ├── utils.cpython-312.pyc
                    │   └── utils.cpython-38.pyc
                    ├── evaluate.py
                    ├── loss_functions.py
                    ├── metrics.py
                    └── utils.py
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
````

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
