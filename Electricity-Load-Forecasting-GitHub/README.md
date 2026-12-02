# Electricity Load Forecasting

**Research paper:** *A Comparative Study of Machine Learning and Deep Learning Approaches for Short-Term Electricity Consumption Forecasting Using Hourly Time-Series Data*

**Author:** Ms. Vishakha N. Barot  
**Affiliation in manuscript:** Ph.D. Research Scholar, Department of Computer Science, Karnavati University, Gandhinagar, Gujarat, India.

## Overview

This repository contains the research manuscript, the experiment scripts supplied separately by the author, and the supplied machine-readable results.

The study compares forecasting configurations for 321 hourly electricity-consumption series. It uses a 168-hour input window to forecast 24 hours ahead, with a chronological training/validation/test design described in the manuscript.

## Repository structure

```text
Electricity-Load-Forecasting-GitHub/
├── README.md
├── paper/
│   └── Research_Paper.docx
├── src/
│   └── experiment_code/
│       ├── common.py
│       ├── base.py
│       ├── ml.py
│       ├── rf_ps.py
│       ├── analyze.py
│       └── README.txt
├── dataset/
│   └── README.md
├── results/
│   └── results.json
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Models represented in the supplied experiment code

- Seasonal naive benchmark
- Ordinary least squares (OLS), pooled and per-series
- Ridge regression, pooled and per-series
- Random forest, pooled and per-series
- Gradient boosting, pooled
- Multilayer perceptron (MLP), pooled

The manuscript states that LSTM, GRU, temporal convolutional network (TCN), and Transformer models were not trained in this reported version. They are not included as completed experiments in this repository.

## Reported headline results

The supplied `results.json` reports the following fleet-level metrics:

| Model | MAE (kW) |
|---|---:|
| Seasonal naive | 230.05 |
| Ridge (per-series) | 166.19 |
| MLP (pooled) | 162.30 |

See [`results/results.json`](results/results.json) for the supplied metrics and additional analysis. These are supplied experiment outputs, not a fresh run performed while packaging this repository.

## Dataset required to run the scripts

The raw dataset is **not included** in the uploaded experiment ZIP. The code expects the Monash hourly electricity dataset in TSF format.

Before running, obtain the dataset from its official source and review its licence/terms. Do not upload or redistribute the raw dataset unless its licence permits it.

### Important path configuration

In `src/experiment_code/common.py`, the dataset path is currently hard-coded as:

```python
/mnt/user-data/uploads/electricity_hourly_dataset.tsf
```

That path is specific to the original execution environment and will not normally exist on another computer or in GitHub Actions. Change it to the actual local path of your downloaded `.tsf` file before running the scripts. The scripts also expect the input series to match the dataset layout assumed by `common.py`.

## How to run

Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Then, after placing the dataset at the path configured in `common.py`, run from `src/experiment_code/` in this order:

```bash
python base.py
python ml.py
python rf_ps.py
python analyze.py
```

The scripts create intermediate pickle files (`res_base.pkl`, `res_ml.pkl`, and `res_rfps.pkl`) in the working directory and `analyze.py` writes `results.json`. Running the scripts may take time and requires sufficient memory and CPU resources.

## Reproducibility notes

- The supplied scripts and results are included as received, apart from placing them into the repository structure.
- The dataset is not bundled.
- The dataset path in `common.py` must be changed for the user's environment.
- Confirm the installed package versions and validate the results by rerunning the scripts before claiming independent reproduction.
- Do not describe LSTM, GRU, TCN, or Transformer as trained/evaluated models for this version.

## Citation

Use the final journal/conference citation and DOI only after publication details are confirmed. Do not invent publication metadata.
