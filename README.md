# Quantum Kernel Learning for Constipation Risk Stratification (NHANES 2005–2010)

Code and results for a controlled benchmark of three simulated eight-qubit quantum models
(fidelity-kernel QSVM, projected quantum kernel, data re-uploading VQC) against classical
models on the same inputs and sample sizes. The data are the public-use NHANES 2005–2010
files from the U.S. CDC; the pipeline downloads them itself.

## Contents

| Path | What it is |
|---|---|
| `code/constipation_quantum_ai.py` | Full pipeline: download, cohort, models, statistics, figures, ablations |
| `code/make_framework_figure.py` | Draws the study framework figure |
| `code/requirements.txt` | Package versions used for the reported run |
| `results/` | Every CSV/JSON output reported in the paper, plus the run log |

## Headline results (held-out test set, n = 3,547; 360 cases)

| Model | Inputs | AUROC (95% CI) |
|---|---|---|
| Logistic regression | 24 features, 10,640 records | 0.706 (0.679–0.733) |
| Random forest | 24 features, 10,640 records | 0.702 (0.675–0.729) |
| XGBoost | 24 features, 10,640 records | 0.702 (0.676–0.729) |
| Logistic regression (matched) | 8 inputs, 3,000 records | 0.684 (0.655–0.711) |
| RBF-SVM (matched) | 8 inputs, 3,000 records | 0.679 (0.649–0.706) |
| VQC (quantum) | 8 qubits, 3,000 records | 0.672 (0.644–0.701) |
| PQK-SVM (quantum) | 8 qubits, 3,000 records | 0.661 (0.632–0.690) |
| QSVM (quantum) | 8 qubits, 3,000 records | 0.656 (0.627–0.684) |
| XGBoost (matched) | 8 inputs, 3,000 records | 0.649 (0.621–0.678) |

The quantum models did not outperform input-matched classical models. The paper reports this
result and the analyses behind it (bandwidth and concentration, circuit depth, shot noise,
depolarizing noise, learning curves).

## Reproduce

Run from an empty working folder. Outputs go to `results/` and the raw files to `nhanes_raw/`
inside the working folder.

```powershell
pip install -r code/requirements.txt
python code/constipation_quantum_ai.py        # about 11 minutes on a laptop CPU
python code/make_framework_figure.py
```

Set `NHANES_DIR` or `OUT_DIR` to change where the raw files or outputs are written.
A GPU is used for the classical kernels when one is available; the quantum simulations run on CPU.

## Data

NHANES public-use files, cycles 2005–2006, 2007–2008 and 2009–2010, from the National Center
for Health Statistics: https://wwwn.cdc.gov/nchs/nhanes/

## Citation and license

Citation and license: to be added by the authors.
