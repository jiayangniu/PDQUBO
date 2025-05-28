# Project Overview

This repository provides a collection of scripts for:

* **Quantum and classical feature selection** using D-Wave Hybrid/QPU, Simulated Annealing, SGD, and Tabu Search
* **Data preprocessing** and **negative sampling** for recommendation datasets
* **Neural recommender training** (BPR-based) and **evaluation** (nDCG, Recall\@K, Hit\@K)
* **Feature-masking analysis** on DeepFM and FiBiNET models to measure impact on LogLoss and AUC

---

The datasets

* **150ICM** and **500ICM**: Benchmark datasets adapted from the QuantumCLEF challenge [https://qclef.dei.unipd.it/].
* **Avazu**: [Avazu on Kaggle](https://www.kaggle.com/competitions/avazu-ctr-prediction).
* **Criteo**: [https://huggingface.co/datasets/criteo/CriteoClickLogs].

These datasets are preprocessed for feature selection and recommendation evaluation tasks.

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

3. **Test connectivity** in Python:

   ```python
   from dwave.system import LeapHybridSampler
   sampler = LeapHybridSampler()
   print(sampler.solver.id)  # should display your solver name
   ```
Note: Access to D-Wave quantum annealers requires valid credentials on the [D-Wave Leap platform](https://cloud.dwavesys.com/leap/).  
You can request usage permissions (including trial access) directly from D-Wave via the Leap portal.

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

````

## How to Run PDQUBO (CTR Task Example)

To fully execute the PDQUBO pipeline on a click-through rate (CTR) prediction task, follow these main steps:

### 1. Generate the QUBO Matrix

Begin by training the CTR prediction model (e.g., **DeepFM** or **FiBiNET**) using `CTR.py`.

- During this process, **counterfactual examples** are generated to assess feature influence.
- A **Q matrix** is then constructed to represent feature importance and interactions in QUBO form.
- To ensure reliable results, it is important to **tune the model parameters** until training is stable and the counterfactual outputs are consistent.

### 2. Perform Quantum Feature Selection

Once the Q matrix is ready, use one of the following scripts to perform feature selection:

- `QA_sample.py`: for **quantum annealing** only.
- `hybrid_sample.py`: for **hybrid quantum-classical optimization**.

These scripts solve the QUBO problem using D-Wave solvers and identify a relevant subset of features.

### 3. Evaluate the Model with Selected Features

After feature selection:

- Use `CTR_eval.py` to re-evaluate the model using **only the selected features**.
- This step computes metrics such as **nDCG**, **AUC**, and **Hit@K** to assess performance.

---

This three-stage workflow ensures that:

- Feature selection is **informed by model-aware counterfactual reasoning**.
- Optimization is performed using **quantum/hybrid solvers**.
- Evaluation is based on **practical recommender system metrics**.

> While this example focuses on CTR prediction, the same workflow applies to other tasks (e.g., NCF, MLP) within the repository.


