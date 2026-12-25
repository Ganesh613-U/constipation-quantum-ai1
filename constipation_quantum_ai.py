# -*- coding: utf-8 -*-
"""
Quantum kernel learning for chronic constipation risk stratification
using the U.S. National Health and Nutrition Examination Survey (NHANES 2005-2010).

End-to-end, reproducible pipeline:
  1. Download NHANES 2005-2010 public-use files directly from the CDC.
  2. Build the analytic cohort and the constipation outcome
     (Bristol Stool Form Scale type 1/2 OR < 3 bowel movements per week).
  3. Train classical baselines (LR, RF, XGBoost, RBF-SVM).
  4. Train three quantum models simulated with PennyLane:
       - QSVM with a ZZ (IQP-type) fidelity quantum kernel,
       - projected quantum kernel (PQK) SVM,
       - data re-uploading variational quantum classifier (VQC).
  5. Evaluate on a held-out test set: AUROC, AUPRC, balanced accuracy,
     sensitivity, specificity, F1, Brier score, bootstrap CIs, DeLong tests,
     decision-curve analysis, calibration.
  6. Ablations: bandwidth / kernel concentration, circuit depth, training size,
     finite-shot and depolarising-noise robustness, permutation importance.

Run in Google Colab:
    !pip install pennylane xgboost
    !python constipation_quantum_ai.py
All outputs go to ./results (CSV/JSON) and ./figures (PNG/PDF).
"""

import os
import io
import sys
import json
import time
import warnings
import platform
import urllib.request

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, brier_score_loss,
                             confusion_matrix, f1_score)
from sklearn.calibration import calibration_curve

import xgboost as xgb
import pennylane as qml
import torch

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SEED = 2024
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # GPU used when available (Colab T4)
VQC_DEVICE = "cpu"   # PennyLane default.qubit keeps some tensors on CPU; running the VQC on cuda fails
NOISE_REPS = 10          # independent finite-shot realisations per configuration (was 2)

BASE = os.environ.get("OUT_DIR", os.getcwd())   # outputs are written relative to the working folder
DATA_DIR = os.environ.get("NHANES_DIR", os.path.join(BASE, "nhanes_raw"))
RES_DIR = os.path.join(BASE, "results")
FIG_DIR = os.path.join(BASE, "figures")
for d in (DATA_DIR, RES_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)

N_QUBITS = 8               # number of features fed to the quantum models
N_QUANTUM_TRAIN = 3000     # stratified training subsample for O(n^2) kernels
TEST_SIZE = 0.25
N_BOOT = 2000
CYCLES = [("2005", "D"), ("2007", "E"), ("2009", "F")]
FILES = ["DEMO", "BHQ", "BMX", "DR1TOT", "DPQ", "DIQ", "SMQ", "BPQ", "HUQ"]

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
LOG = []


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    LOG.append(line)


# ----------------------------------------------------------------------------
# 1. Data acquisition
# ----------------------------------------------------------------------------
def download_nhanes():
    for year, suf in CYCLES:
        for f in FILES:
            name = f"{f}_{suf}.xpt"
            path = os.path.join(DATA_DIR, name)
            if os.path.exists(path) and os.path.getsize(path) > 1000:
                continue
            urls = [f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}",
                    f"https://wwwn.cdc.gov/Nchs/Nhanes/{year}-{int(year)+1}/{f}_{suf}.XPT"]
            for u in urls:
                try:
                    urllib.request.urlretrieve(u, path)
                    log(f"downloaded {name}")
                    break
                except Exception as e:  # try next URL pattern
                    log(f"  failed {u}: {e}")


def read_xpt(f, suf):
    return pd.read_sas(os.path.join(DATA_DIR, f"{f}_{suf}.xpt"), format="xport", encoding=None)


def clean_codes(s, bad=(7, 9, 77, 99, 777, 999, 7777, 9999)):
    s = s.copy()
    s[s.isin(bad)] = np.nan
    return s


def build_cohort():
    frames = []
    for year, suf in CYCLES:
        demo = read_xpt("DEMO", suf)[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "INDFMPIR",
                                       "DMDEDUC2", "RIDEXPRG", "SDMVPSU", "SDMVSTRA", "WTMEC2YR"]]
        bhq = read_xpt("BHQ", suf)[["SEQN", "BHD050", "BHQ060"]]
        bmx = read_xpt("BMX", suf)[["SEQN", "BMXBMI", "BMXWAIST"]]
        dr = read_xpt("DR1TOT", suf)[["SEQN", "DR1DRSTZ", "WTDRD1", "DR1TKCAL", "DR1TPROT",
                                       "DR1TCARB", "DR1TSUGR", "DR1TFIBE", "DR1TTFAT",
                                       "DR1TCAFF", "DR1TALCO", "DR1TMOIS"]]
        dpq = read_xpt("DPQ", suf)
        diq = read_xpt("DIQ", suf)[["SEQN", "DIQ010"]]
        smq = read_xpt("SMQ", suf)[["SEQN", "SMQ020"]]
        bpq = read_xpt("BPQ", suf)[["SEQN", "BPQ020"]]
        huq = read_xpt("HUQ", suf)[["SEQN", "HUQ010"]]

        items = [f"DPQ0{i}0" for i in range(1, 10)]
        d9 = dpq[items].apply(lambda c: clean_codes(c, bad=(7, 9)))
        dpq = pd.DataFrame({"SEQN": dpq["SEQN"], "PHQ9": d9.sum(axis=1, min_count=9)})

        df = demo.merge(bhq, on="SEQN", how="inner")
        for t in (bmx, dr, dpq, diq, smq, bpq, huq):
            df = df.merge(t, on="SEQN", how="left")
        df["CYCLE"] = f"{year}-{int(year)+1}"
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    n0 = len(raw)

    # --- outcome --------------------------------------------------------------
    # BHQ060: Bristol type 1-7 (77 refused, 99 don't know); BHD050: bowel movements per week
    # (777 refused, 999 don't know). Value 7 is a valid answer in both items.
    bsfs = clean_codes(raw["BHQ060"], bad=(77, 99))
    freq = clean_codes(raw["BHD050"], bad=(777, 999, 7777, 9999))
    hard = bsfs.isin([1, 2])
    infreq = freq < 3
    known = bsfs.notna() & freq.notna()
    raw["CONSTIPATION"] = np.where(hard | infreq, 1, np.where(known, 0, np.nan))
    raw["CONSTIP_BSFS"] = np.where(bsfs.isin([1, 2]), 1, np.where(bsfs.notna(), 0, np.nan))

    flow = {"merged_BHQ_records": int(n0)}
    df = raw[raw["RIDAGEYR"] >= 20]
    flow["age_ge_20"] = int(len(df))
    df = df[df["RIDEXPRG"] != 1]
    flow["not_pregnant"] = int(len(df))
    df = df[df["CONSTIPATION"].notna()]
    flow["valid_outcome"] = int(len(df))

    # --- predictors -----------------------------------------------------------
    out = pd.DataFrame(index=df.index)
    out["Age"] = df["RIDAGEYR"]
    out["Female"] = (df["RIAGENDR"] == 2).astype(float)
    out["PIR"] = df["INDFMPIR"]
    out["Education"] = clean_codes(df["DMDEDUC2"])
    eth = df["RIDRETH1"]
    out["Eth_Mexican"] = (eth == 1).astype(float)
    out["Eth_OtherHisp"] = (eth == 2).astype(float)
    out["Eth_NHBlack"] = (eth == 4).astype(float)
    out["Eth_Other"] = (eth == 5).astype(float)
    out["BMI"] = df["BMXBMI"]
    out["Waist"] = df["BMXWAIST"]
    reliable = df["DR1DRSTZ"] == 1
    diet = {"Energy_kcal": "DR1TKCAL", "Protein_g": "DR1TPROT", "Carb_g": "DR1TCARB",
            "Sugar_g": "DR1TSUGR", "Fiber_g": "DR1TFIBE", "Fat_g": "DR1TTFAT",
            "Caffeine_mg": "DR1TCAFF", "Alcohol_g": "DR1TALCO"}
    for k, v in diet.items():
        out[k] = df[v].where(reliable)
    out["Moisture_L"] = (df["DR1TMOIS"] / 1000.0).where(reliable)
    out["PHQ9"] = df["PHQ9"]
    out["Diabetes"] = clean_codes(df["DIQ010"]).map({1: 1.0, 2: 0.0, 3: 1.0})
    out["Hypertension"] = clean_codes(df["BPQ020"]).map({1: 1.0, 2: 0.0})
    out["EverSmoker"] = clean_codes(df["SMQ020"]).map({1: 1.0, 2: 0.0})
    out["SelfRatedHealth"] = clean_codes(df["HUQ010"])

    y = df["CONSTIPATION"].astype(int).values
    meta = df[["SEQN", "CYCLE", "WTDRD1", "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "CONSTIP_BSFS"]].copy()
    return out.reset_index(drop=True), y, meta.reset_index(drop=True), flow


# ----------------------------------------------------------------------------
# 2. Metrics, statistics
# ----------------------------------------------------------------------------
def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return thr[np.argmax(tpr - fpr)]


def threshold_metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {"Sensitivity": sens, "Specificity": spec, "BalancedAcc": (sens + spec) / 2,
            "F1": f1_score(y, pred, zero_division=0),
            "PPV": tp / (tp + fp) if tp + fp else 0.0,
            "NPV": tn / (tn + fn) if tn + fn else 0.0}


def bootstrap_ci(y, s, fn, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].min() == y[b].max():
            continue
        vals.append(fn(y[b], s[b]))
    return np.percentile(vals, [2.5, 97.5])


def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1)
        i = k
    out = np.empty(n)
    out[j] = t + 1
    return out


def delong_test(y, s1, s2):
    """Two-sided DeLong test for correlated AUROCs (Sun & Xu, 2014 fast algorithm)."""
    order = np.argsort(-y)
    y = y[order]
    preds = np.vstack([s1[order], s2[order]])
    m = int(y.sum())
    n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_midrank(p) for p in pos])
    ty = np.array([_midrank(p) for p in neg])
    tz = np.array([_midrank(p) for p in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return aucs, z, p


def net_benefit(y, p, thresholds):
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def to_prob(scores_train, y_train, scores_test):
    """Platt scaling fitted on out-of-fold training scores."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(scores_train.reshape(-1, 1), y_train)
    return lr.predict_proba(scores_test.reshape(-1, 1))[:, 1]


# ----------------------------------------------------------------------------
# 3. Quantum circuits (PennyLane statevector simulation)
# ----------------------------------------------------------------------------
dev_state = qml.device("default.qubit", wires=N_QUBITS)


def zz_feature_map(x, reps):
    """Havlicek-type second-order Pauli-Z (ZZ / IQP) feature map; x has shape (..., n)."""
    n = N_QUBITS
    for _ in range(reps):
        for i in range(n):
            qml.Hadamard(wires=i)
        for i in range(n):
            qml.RZ(2.0 * x[..., i], wires=i)
        for i in range(n):
            j = (i + 1) % n
            phi = (np.pi - x[..., i]) * (np.pi - x[..., j])
            qml.IsingZZ(2.0 * phi, wires=[i, j])


def make_state_fn(reps):
    @qml.qnode(dev_state, interface="numpy")
    def circuit(x):
        zz_feature_map(x, reps)
        return qml.state()
    return circuit


def embed_states(X, reps=2, batch=512):
    """Return the 2^n-dimensional statevectors |phi(x)> for each row of X."""
    fn = make_state_fn(reps)
    out = []
    for i in range(0, len(X), batch):
        out.append(np.asarray(fn(X[i:i + batch])))
    S = np.vstack(out)
    return S.reshape(len(X), -1)


def fidelity_kernel(SA, SB):
    """k(x,x') = |<phi(x)|phi(x')>|^2."""
    return np.abs(SA.conj() @ SB.T) ** 2


def pauli_features(S):
    """Single-qubit reduced density matrix coordinates <X_k>,<Y_k>,<Z_k> from statevectors."""
    n = N_QUBITS
    psi = S.reshape((-1,) + (2,) * n)
    feats = []
    for k in range(n):
        a = np.moveaxis(psi, k + 1, 1).reshape(len(S), 2, -1)
        rho = np.einsum("bik,bjk->bij", a, a.conj())
        feats.append(2 * rho[:, 0, 1].real)          # <X>
        feats.append(-2 * rho[:, 0, 1].imag)         # <Y>
        feats.append((rho[:, 0, 0] - rho[:, 1, 1]).real)  # <Z>
    return np.stack(feats, axis=1)


def projected_kernel(FA, FB, gamma):
    """Projected quantum kernel (Huang et al., 2021): exp(-gamma * sum_k ||rho_k - rho_k'||_F^2)."""
    d2 = (FA ** 2).sum(1)[:, None] + (FB ** 2).sum(1)[None, :] - 2 * FA @ FB.T
    return np.exp(-gamma * 0.5 * np.maximum(d2, 0))


# --- variational quantum classifier -----------------------------------------
dev_vqc = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev_vqc, interface="torch", diff_method="backprop")
def vqc_circuit(x, weights):
    n_layers = weights.shape[0]
    for l in range(n_layers):                 # data re-uploading
        for i in range(N_QUBITS):
            qml.RY(x[..., i], wires=i)
        qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class VQC:
    """Data re-uploading VQC; the 8 single-qubit <Z_i> readouts feed a linear logit head.
    Design (3 layers, input scale 0.5) was fixed on a validation split drawn from the
    training data only; the test set was never used for this choice."""

    def __init__(self, n_layers=3, epochs=20, lr=0.03, batch=128, scale=0.5, seed=SEED):
        self.n_layers, self.epochs, self.lr, self.batch, self.seed = n_layers, epochs, lr, batch, seed
        self.scale = scale

    def _logits(self, xt):
        return self.head(torch.stack(vqc_circuit(xt, self.w), dim=1)).squeeze(-1)

    def fit(self, X, y):
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        shape = qml.StronglyEntanglingLayers.shape(n_layers=self.n_layers, n_wires=N_QUBITS)
        self.w = torch.nn.Parameter((0.1 * torch.randn(shape, generator=g, dtype=torch.float64)).to(VQC_DEVICE))
        self.head = torch.nn.Linear(N_QUBITS, 1).double().to(VQC_DEVICE)
        opt = torch.optim.Adam([self.w] + list(self.head.parameters()), lr=self.lr)
        Xt = torch.tensor(self.scale * X, dtype=torch.float64, device=VQC_DEVICE)
        yt = torch.tensor(y, dtype=torch.float64, device=VQC_DEVICE)
        pos_w = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float64, device=VQC_DEVICE)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
        self.history = []
        for ep in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            tot = 0.0
            for i in range(0, len(Xt), self.batch):
                idx = perm[i:i + self.batch]
                loss = lossf(self._logits(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            self.history.append(tot / len(Xt))
        return self

    def decision_function(self, X):
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 1024):
                xt = torch.tensor(self.scale * X[i:i + 1024], dtype=torch.float64, device=VQC_DEVICE)
                out.append(self._logits(xt).cpu().numpy())
        return np.concatenate(out)


# ----------------------------------------------------------------------------
# 4. Helpers for training with out-of-fold thresholds
# ----------------------------------------------------------------------------
def oof_scores_sklearn(make_model, X, y, n_splits=5, score="proba"):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    for tr, va in skf.split(X, y):
        m = make_model().fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1] if score == "proba" else m.decision_function(X[va])
    return oof


def oof_scores_kernel(K, y, C, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    for tr, va in skf.split(np.zeros(len(y)), y):
        m = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K[np.ix_(tr, tr)], y[tr])
        oof[va] = m.decision_function(K[np.ix_(va, tr)])
    return oof


def tune_kernel(K_by_param, y, Cs=(0.1, 1.0, 10.0), n_splits=3):
    best = (-1, None, None)
    grid = []
    for p, K in K_by_param.items():
        for C in Cs:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + 1)
            aucs = []
            for tr, va in skf.split(np.zeros(len(y)), y):
                m = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K[np.ix_(tr, tr)], y[tr])
                aucs.append(roc_auc_score(y[va], m.decision_function(K[np.ix_(va, tr)])))
            grid.append({"param": p, "C": C, "cv_auc": float(np.mean(aucs))})
            if np.mean(aucs) > best[0]:
                best = (np.mean(aucs), p, C)
    return best, grid


# ----------------------------------------------------------------------------
# 5. Main experiment
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    log(f"Python {sys.version.split()[0]} | numpy {np.__version__} | pennylane {qml.__version__} | "
        f"xgboost {xgb.__version__} | torch {torch.__version__} | {platform.platform()}")
    log(f"device: {DEVICE} | cuda device: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'none'}")
    download_nhanes()
    X_df, y, meta, flow = build_cohort()
    feats = list(X_df.columns)
    log(f"cohort: n={len(y)}, constipation={y.sum()} ({100*y.mean():.2f}%) | flow={flow}")
    X_df.assign(CONSTIPATION=y, CYCLE=meta["CYCLE"], SEQN=meta["SEQN"]).to_csv(
        os.path.join(RES_DIR, "analytic_cohort.csv"), index=False)

    # ---- descriptive table (survey-weighted prevalence + unweighted summaries)
    w = meta["WTMEC2YR"].values / 3.0
    wprev = float(np.sum(w * y) / np.sum(w))
    desc = []
    for f in feats:
        a, b = X_df.loc[y == 1, f], X_df.loc[y == 0, f]
        binary = set(X_df[f].dropna().unique()) <= {0.0, 1.0}
        if binary:
            p = stats.chi2_contingency(pd.crosstab(X_df[f], y))[1]
            desc.append({"Variable": f, "Constipation": f"{100*a.mean():.1f}%",
                         "No constipation": f"{100*b.mean():.1f}%", "p": p,
                         "Missing %": 100 * X_df[f].isna().mean()})
        else:
            p = stats.mannwhitneyu(a.dropna(), b.dropna()).pvalue
            desc.append({"Variable": f,
                         "Constipation": f"{a.median():.1f} [{a.quantile(.25):.1f}-{a.quantile(.75):.1f}]",
                         "No constipation": f"{b.median():.1f} [{b.quantile(.25):.1f}-{b.quantile(.75):.1f}]",
                         "p": p, "Missing %": 100 * X_df[f].isna().mean()})
    pd.DataFrame(desc).to_csv(os.path.join(RES_DIR, "table1_descriptives.csv"), index=False)

    # ---- split ----------------------------------------------------------------
    X = X_df.values.astype(float)
    Xtr, Xte, ytr, yte, mtr, mte = train_test_split(X, y, meta, test_size=TEST_SIZE,
                                                     stratify=y, random_state=SEED)
    log(f"train n={len(ytr)} ({ytr.sum()} cases) | test n={len(yte)} ({yte.sum()} cases)")

    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xtr_i, Xte_i = imp.transform(Xtr), imp.transform(Xte)
    sc = StandardScaler().fit(Xtr_i)
    Xtr_s, Xte_s = sc.transform(Xtr_i), sc.transform(Xte_i)

    # ---- feature selection for the quantum register (training data only) ----
    mi = mutual_info_classif(Xtr_i, ytr, random_state=SEED,
                             discrete_features=[set(np.unique(Xtr_i[:, j])) <= {0.0, 1.0}
                                                for j in range(Xtr_i.shape[1])])
    mi_df = pd.DataFrame({"feature": feats, "mutual_information": mi}).sort_values(
        "mutual_information", ascending=False)
    mi_df.to_csv(os.path.join(RES_DIR, "mutual_information_ranking.csv"), index=False)
    qsel = list(mi_df["feature"].values[:N_QUBITS])
    qidx = [feats.index(f) for f in qsel]
    log(f"quantum register features: {qsel}")

    # rank-based (quantile) transform -> [0, pi] to make angle encoding robust to skew
    def angle_encode(train, test):
        mm = MinMaxScaler(feature_range=(0, np.pi)).fit(train)
        return mm.transform(train), np.clip(mm.transform(test), 0, np.pi)

    from sklearn.preprocessing import QuantileTransformer
    qt = QuantileTransformer(n_quantiles=200, output_distribution="uniform",
                             random_state=SEED).fit(Xtr_i[:, qidx])
    Ztr_full, Zte = angle_encode(qt.transform(Xtr_i[:, qidx]), qt.transform(Xte_i[:, qidx]))

    # stratified subsample for quantum kernels (and matched classical models)
    sub, _ = train_test_split(np.arange(len(ytr)), train_size=N_QUANTUM_TRAIN,
                              stratify=ytr, random_state=SEED)
    sub = np.sort(sub)
    Zs, ys = Ztr_full[sub], ytr[sub]
    log(f"quantum training subsample: n={len(ys)} ({ys.sum()} cases)")

    results, scores_test, probs_test, extra = [], {}, {}, {}

    def record(name, family, inputs, ntrain, oof, s_test, y_oof, runtime, prob_test=None):
        thr = youden_threshold(y_oof, oof)
        m = threshold_metrics(yte, s_test, thr)
        auc = roc_auc_score(yte, s_test)
        ap = average_precision_score(yte, s_test)
        ci = bootstrap_ci(yte, s_test, roc_auc_score)
        ci_ap = bootstrap_ci(yte, s_test, average_precision_score)
        if prob_test is None:
            prob_test = to_prob(oof, y_oof, s_test)
        row = {"Model": name, "Family": family, "Inputs": inputs, "n_train": ntrain,
               "AUROC": auc, "AUROC_lo": ci[0], "AUROC_hi": ci[1],
               "AUPRC": ap, "AUPRC_lo": ci_ap[0], "AUPRC_hi": ci_ap[1],
               "Brier": brier_score_loss(yte, prob_test), "CV_AUROC": roc_auc_score(y_oof, oof),
               "Threshold": thr, "Runtime_s": runtime, **m}
        results.append(row)
        scores_test[name] = s_test
        probs_test[name] = prob_test
        log(f"{name:34s} AUROC={auc:.3f} [{ci[0]:.3f},{ci[1]:.3f}] AUPRC={ap:.3f} "
            f"BAcc={m['BalancedAcc']:.3f} ({runtime:.1f}s)")

    # ---- classical baselines, all features, full training set ----------------
    spw = (len(ytr) - ytr.sum()) / ytr.sum()
    classical = {
        "Logistic regression": lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        "Random forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                                        class_weight="balanced_subsample",
                                                        n_jobs=-1, random_state=SEED),
        "XGBoost": lambda: xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                                             subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                             reg_lambda=1.0, scale_pos_weight=spw,
                                             eval_metric="logloss", n_jobs=4, random_state=SEED),
    }
    for name, mk in classical.items():
        t = time.time()
        oof = oof_scores_sklearn(mk, Xtr_s, ytr)
        mdl = mk().fit(Xtr_s, ytr)
        s = mdl.predict_proba(Xte_s)[:, 1]
        record(name + " (all features)", "Classical", f"{len(feats)} features", len(ytr), oof, s, ytr,
               time.time() - t)
        if name == "XGBoost":
            extra["xgb_model"] = mdl

    # ---- matched comparison: same 8 encoded features, same subsample ----------
    t = time.time()
    def sqdist(A, B):
        return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0)
    d2 = sqdist(Zs, Zs)
    rbf_grid = {g: np.exp(-g * d2) for g in (0.01, 0.05, 0.1, 0.5)}
    (cv, g_rbf, C_rbf), _ = tune_kernel(rbf_grid, ys)
    rbf_grid = {g_rbf: rbf_grid[g_rbf]}
    Ktr = rbf_grid[g_rbf]
    Kte = np.exp(-g_rbf * sqdist(Zte, Zs))
    oof = oof_scores_kernel(Ktr, ys, C_rbf)
    svm = SVC(kernel="precomputed", C=C_rbf, class_weight="balanced").fit(Ktr, ys)
    record("RBF-SVM (matched)", "Classical", f"{N_QUBITS} features", len(ys), oof,
           svm.decision_function(Kte), ys, time.time() - t)
    extra["rbf"] = {"gamma": g_rbf, "C": C_rbf}

    for name, mk in [("Logistic regression (matched)", classical["Logistic regression"]),
                     ("XGBoost (matched)", classical["XGBoost"])]:
        t = time.time()
        oof = oof_scores_sklearn(mk, Zs, ys)
        s = mk().fit(Zs, ys).predict_proba(Zte)[:, 1]
        record(name, "Classical", f"{N_QUBITS} features", len(ys), oof, s, ys, time.time() - t)

    # ---- QSVM: fidelity kernel with bandwidth scaling ------------------------
    t = time.time()
    bandwidths = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0)
    states_tr, states_te, Kq = {}, {}, {}
    conc = []
    for bw in bandwidths:
        states_tr[bw] = embed_states(bw * Zs, reps=2)
        Kq[bw] = fidelity_kernel(states_tr[bw], states_tr[bw])
        off = Kq[bw][~np.eye(len(ys), dtype=bool)]
        conc.append({"bandwidth": bw, "offdiag_mean": float(off.mean()), "offdiag_var": float(off.var())})
    (cv, bw_q, C_q), grid_q = tune_kernel(Kq, ys)
    states_te[bw_q] = embed_states(bw_q * Zte, reps=2)
    Kq_te = fidelity_kernel(states_te[bw_q], states_tr[bw_q])
    oof_q = oof_scores_kernel(Kq[bw_q], ys, C_q)
    qsvm = SVC(kernel="precomputed", C=C_q, class_weight="balanced").fit(Kq[bw_q], ys)
    s_q = qsvm.decision_function(Kq_te)
    record("QSVM (ZZ fidelity kernel)", "Quantum", f"{N_QUBITS} qubits", len(ys), oof_q, s_q, ys,
           time.time() - t)
    extra["qsvm"] = {"bandwidth": bw_q, "C": C_q, "n_support": int(qsvm.n_support_.sum())}
    pd.DataFrame(grid_q).to_csv(os.path.join(RES_DIR, "qsvm_tuning_grid.csv"), index=False)

    # ---- Projected quantum kernel --------------------------------------------
    t = time.time()
    F_tr = {bw: pauli_features(states_tr[bw]) for bw in bandwidths}
    best_p, grid_p = (-1, None, None), []
    for bw in bandwidths:                      # tune one bandwidth at a time to bound memory
        Kp_bw = {(bw, g): projected_kernel(F_tr[bw], F_tr[bw], g) for g in (0.1, 0.5, 1.0, 2.0)}
        b, gr = tune_kernel(Kp_bw, ys)
        grid_p += gr
        if b[0] > best_p[0]:
            best_p = b
            Kp = {b[1]: Kp_bw[b[1]]}
        del Kp_bw
    cv, (bw_p, g_p), C_p = best_p
    if bw_p not in states_te:
        states_te[bw_p] = embed_states(bw_p * Zte, reps=2)
    F_te = pauli_features(states_te[bw_p])
    Kp_te = projected_kernel(F_te, F_tr[bw_p], g_p)
    oof_p = oof_scores_kernel(Kp[(bw_p, g_p)], ys, C_p)
    pqk = SVC(kernel="precomputed", C=C_p, class_weight="balanced").fit(Kp[(bw_p, g_p)], ys)
    record("PQK-SVM (projected kernel)", "Quantum", f"{N_QUBITS} qubits", len(ys), oof_p,
           pqk.decision_function(Kp_te), ys, time.time() - t)
    extra["pqk"] = {"bandwidth": bw_p, "gamma": g_p, "C": C_p}
    pd.DataFrame([{**r, "param": str(r["param"])} for r in grid_p]).to_csv(
        os.path.join(RES_DIR, "pqk_tuning_grid.csv"), index=False)
    del Kp

    # ---- VQC -----------------------------------------------------------------
    t = time.time()
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)   # 3 folds: VQC training is costly
    oof_v = np.zeros(len(ys))
    for k, (tr, va) in enumerate(skf.split(Zs, ys)):
        m = VQC().fit(Zs[tr], ys[tr])
        oof_v[va] = m.decision_function(Zs[va])
        log(f"  VQC fold {k+1}/3 val AUROC={roc_auc_score(ys[va], oof_v[va]):.3f}")
    vqc = VQC().fit(Zs, ys)
    record("VQC (data re-uploading)", "Quantum", f"{N_QUBITS} qubits", len(ys), oof_v,
           vqc.decision_function(Zte), ys, time.time() - t)
    extra["vqc_loss"] = vqc.history

    res = pd.DataFrame(results)
    res.to_csv(os.path.join(RES_DIR, "table2_model_performance.csv"), index=False)

    # ---- DeLong comparisons vs. QSVM -----------------------------------------
    dl = []
    ref = "QSVM (ZZ fidelity kernel)"
    for name in scores_test:
        if name == ref:
            continue
        aucs, z, p = delong_test(yte.astype(int), scores_test[ref], scores_test[name])
        dl.append({"Comparison": f"{ref} vs {name}", "AUROC_QSVM": aucs[0], "AUROC_other": aucs[1],
                   "Delta": aucs[0] - aucs[1], "z": z, "p": p})
    pd.DataFrame(dl).to_csv(os.path.join(RES_DIR, "table3_delong_tests.csv"), index=False)

    # ---- Ablation A: circuit depth (reps) at the chosen bandwidth --------------
    abl = []
    for reps in (1, 2, 3, 4):
        t = time.time()
        Str = embed_states(bw_q * Zs, reps=reps)
        Ste = embed_states(bw_q * Zte, reps=reps)
        K = fidelity_kernel(Str, Str)
        m = SVC(kernel="precomputed", C=C_q, class_weight="balanced").fit(K, ys)
        off = K[~np.eye(len(ys), dtype=bool)]
        abl.append({"reps": reps, "test_AUROC": roc_auc_score(yte, m.decision_function(fidelity_kernel(Ste, Str))),
                    "offdiag_var": float(off.var()), "runtime_s": time.time() - t})
    pd.DataFrame(abl).to_csv(os.path.join(RES_DIR, "ablation_depth.csv"), index=False)

    # ---- Ablation B: bandwidth -> concentration and test AUROC ---------------
    bw_rows = []
    for c in conc:
        bw = c["bandwidth"]
        Ste = states_te.get(bw)
        if Ste is None:
            Ste = embed_states(bw * Zte, reps=2)
        m = SVC(kernel="precomputed", C=C_q, class_weight="balanced").fit(Kq[bw], ys)
        bw_rows.append({**c, "test_AUROC": roc_auc_score(yte, m.decision_function(fidelity_kernel(Ste, states_tr[bw])))})
    pd.DataFrame(bw_rows).to_csv(os.path.join(RES_DIR, "ablation_bandwidth.csv"), index=False)

    # ---- Ablation C: noise robustness (finite shots, global depolarising) ----
    rng = np.random.default_rng(SEED)
    Ktr0, Kte0 = Kq[bw_q], Kq_te
    noise = []
    for shots in (None, 8192, 2048, 512, 128):
        for lam in (1.0, 0.9, 0.7, 0.5):
            aucs = []
            for rep in range(NOISE_REPS if shots else 1):
                Ktr_n = lam * Ktr0 + (1 - lam) / 2 ** N_QUBITS
                Kte_n = lam * Kte0 + (1 - lam) / 2 ** N_QUBITS
                if shots:
                    iu = np.triu_indices(len(ys), 1)
                    est = rng.binomial(shots, np.clip(Ktr_n[iu], 0, 1)) / shots
                    Ktr_n = np.eye(len(ys))
                    Ktr_n[iu] = est
                    Ktr_n = Ktr_n + Ktr_n.T - np.eye(len(ys))
                    Kte_n = rng.binomial(shots, np.clip(Kte_n, 0, 1)) / shots
                    # project the noisy Gram matrix onto the PSD cone
                    Kt = torch.tensor(Ktr_n, dtype=torch.float64, device=DEVICE)
                    ev, U = torch.linalg.eigh(Kt)
                    Ktr_n = ((U * ev.clamp(min=0)) @ U.T).cpu().numpy()
                m = SVC(kernel="precomputed", C=C_q, class_weight="balanced").fit(Ktr_n, ys)
                aucs.append(roc_auc_score(yte, m.decision_function(Kte_n)))
            noise.append({"shots": shots if shots else "exact", "lambda": lam,
                          "AUROC_mean": float(np.mean(aucs)), "AUROC_sd": float(np.std(aucs))})
            log(f"  noise shots={shots} lambda={lam}: AUROC={np.mean(aucs):.3f}")
    pd.DataFrame(noise).to_csv(os.path.join(RES_DIR, "ablation_noise.csv"), index=False)

    # ---- Control: full-information classical models on the same 3,000-record subsample
    # (separates the effect of information content from the effect of training-set size)
    spw_sub = (len(ys) - ys.sum()) / max(ys.sum(), 1)
    ctrl = []
    ctrl_models = {
        "Logistic regression (24 features, n=3000)":
            lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        "XGBoost (24 features, n=3000)":
            lambda: xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                                      subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                      reg_lambda=1.0, scale_pos_weight=spw_sub, eval_metric="logloss",
                                      random_state=SEED, device=DEVICE),
    }
    for name, mk in ctrl_models.items():
        mdl = mk().fit(Xtr_s[sub], ys)
        s_c = mdl.predict_proba(Xte_s)[:, 1]
        ci_c = bootstrap_ci(yte, s_c, roc_auc_score)
        ctrl.append({"model": name, "AUROC": roc_auc_score(yte, s_c), "AUROC_lo": ci_c[0],
                     "AUROC_hi": ci_c[1], "AUPRC": average_precision_score(yte, s_c)})
        log(f"  control {name}: AUROC={roc_auc_score(yte, s_c):.3f} [{ci_c[0]:.3f},{ci_c[1]:.3f}]")
    pd.DataFrame(ctrl).to_csv(os.path.join(RES_DIR, "control_fullinfo_3000.csv"), index=False)

    # ---- Ablation D: learning curve (QSVM vs matched RBF-SVM) -----------------
    lc = []
    for n in (250, 500, 1000, 2000, 3000):
        for rep in range(3 if n < 3000 else 1):
            if n < len(ys):
                ii, _ = train_test_split(np.arange(len(ys)), train_size=n, stratify=ys, random_state=SEED + rep)
            else:
                ii = np.arange(len(ys))
            mq = SVC(kernel="precomputed", C=C_q, class_weight="balanced").fit(Kq[bw_q][np.ix_(ii, ii)], ys[ii])
            mr = SVC(kernel="precomputed", C=C_rbf, class_weight="balanced").fit(rbf_grid[g_rbf][np.ix_(ii, ii)], ys[ii])
            lc.append({"n_train": n, "rep": rep,
                       "QSVM": roc_auc_score(yte, mq.decision_function(Kq_te[:, ii])),
                       "RBF-SVM": roc_auc_score(yte, mr.decision_function(Kte[:, ii]))})
    lc = pd.DataFrame(lc)
    lc.to_csv(os.path.join(RES_DIR, "ablation_learning_curve.csv"), index=False)

    # ---- Permutation importance (test AUROC drop) -----------------------------
    pim = []
    base_q = roc_auc_score(yte, s_q)
    for j, f in enumerate(qsel):
        drops = []
        for rep in range(5):
            Zp = Zte.copy()
            Zp[:, j] = rng.permutation(Zp[:, j])
            Kp_te_perm = fidelity_kernel(embed_states(bw_q * Zp, reps=2), states_tr[bw_q])
            drops.append(base_q - roc_auc_score(yte, qsvm.decision_function(Kp_te_perm)))
        pim.append({"feature": f, "model": "QSVM", "AUROC_drop": float(np.mean(drops)),
                    "sd": float(np.std(drops))})
    xg = extra["xgb_model"]
    base_x = roc_auc_score(yte, xg.predict_proba(Xte_s)[:, 1])
    for j, f in enumerate(feats):
        drops = []
        for rep in range(5):
            Xp = Xte_s.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base_x - roc_auc_score(yte, xg.predict_proba(Xp)[:, 1]))
        pim.append({"feature": f, "model": "XGBoost", "AUROC_drop": float(np.mean(drops)),
                    "sd": float(np.std(drops))})
    pim = pd.DataFrame(pim)
    pim.to_csv(os.path.join(RES_DIR, "permutation_importance.csv"), index=False)

    # ---- Sensitivity analysis: stool-form-only outcome (QSVM vs XGB matched) --
    sens_rows = []
    y_bsfs_tr = mtr["CONSTIP_BSFS"].values[sub]
    y_bsfs_te = mte["CONSTIP_BSFS"].values
    ok_tr, ok_te = ~np.isnan(y_bsfs_tr), ~np.isnan(y_bsfs_te)
    yb_tr, yb_te = y_bsfs_tr[ok_tr].astype(int), y_bsfs_te[ok_te].astype(int)
    Kb = Kq[bw_q][np.ix_(ok_tr, ok_tr)]
    mq = SVC(kernel="precomputed", C=C_q, class_weight="balanced").fit(Kb, yb_tr)
    sens_rows.append({"Outcome": "BSFS type 1-2 only", "Model": "QSVM",
                      "prevalence_test": float(yb_te.mean()),
                      "AUROC": roc_auc_score(yb_te, mq.decision_function(Kq_te[np.ix_(ok_te, ok_tr)]))})
    Kr = rbf_grid[g_rbf][np.ix_(ok_tr, ok_tr)]
    mr = SVC(kernel="precomputed", C=C_rbf, class_weight="balanced").fit(Kr, yb_tr)
    sens_rows.append({"Outcome": "BSFS type 1-2 only", "Model": "RBF-SVM (matched)",
                      "prevalence_test": float(yb_te.mean()),
                      "AUROC": roc_auc_score(yb_te, mr.decision_function(Kte[np.ix_(ok_te, ok_tr)]))})
    mx = classical["XGBoost"]().fit(Zs[ok_tr], yb_tr)
    sens_rows.append({"Outcome": "BSFS type 1-2 only", "Model": "XGBoost (matched)",
                      "prevalence_test": float(yb_te.mean()),
                      "AUROC": roc_auc_score(yb_te, mx.predict_proba(Zte[ok_te])[:, 1])})
    pd.DataFrame(sens_rows).to_csv(os.path.join(RES_DIR, "sensitivity_bsfs_outcome.csv"), index=False)

    # ---- Decision curve ------------------------------------------------------
    th = np.linspace(0.02, 0.40, 39)
    dca = {"threshold": th, "treat_all": net_benefit(yte, np.ones(len(yte)), th),
           "treat_none": np.zeros(len(th))}
    for name in ["Logistic regression (all features)", "XGBoost (all features)",
                 "RBF-SVM (matched)", "QSVM (ZZ fidelity kernel)", "PQK-SVM (projected kernel)",
                 "VQC (data re-uploading)"]:
        dca[name] = net_benefit(yte, probs_test[name], th)
    pd.DataFrame(dca).to_csv(os.path.join(RES_DIR, "decision_curve.csv"), index=False)

    # ---- Figures ---------------------------------------------------------------
    make_figures(res, scores_test, probs_test, yte, conc, bw_rows, abl, noise, lc, pim, dca,
                 extra, mi_df, qsel)

    summary = {"flow": flow, "n": int(len(y)), "cases": int(y.sum()), "prevalence": float(y.mean()),
               "weighted_prevalence": wprev, "n_train": int(len(ytr)), "n_test": int(len(yte)),
               "test_cases": int(yte.sum()), "quantum_features": qsel, "qsvm": extra["qsvm"],
               "pqk": extra["pqk"], "rbf": extra["rbf"], "runtime_min": (time.time() - t0) / 60,
               "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "pennylane": qml.__version__, "xgboost": xgb.__version__,
                            "torch": torch.__version__}}
    with open(os.path.join(RES_DIR, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    with open(os.path.join(RES_DIR, "run_log.txt"), "w") as fh:
        fh.write("\n".join(LOG))
    log(f"done in {(time.time()-t0)/60:.1f} min")


# ----------------------------------------------------------------------------
# 6. Figures
# ----------------------------------------------------------------------------
PAL = {"Classical": "#4C72B0", "Quantum": "#C44E52"}
LINE = {"Logistic regression (all features)": ("#4C72B0", "--"),
        "Random forest (all features)": ("#55A868", "--"),
        "XGBoost (all features)": ("#8172B2", "--"),
        "RBF-SVM (matched)": ("#64B5CD", "-."),
        "Logistic regression (matched)": ("#937860", ":"),
        "XGBoost (matched)": ("#DA8BC3", ":"),
        "QSVM (ZZ fidelity kernel)": ("#C44E52", "-"),
        "PQK-SVM (projected kernel)": ("#DD8452", "-"),
        "VQC (data re-uploading)": ("#CCB974", "-")}


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)


def make_figures(res, scores, probs, yte, conc, bw_rows, abl, noise, lc, pim, dca, extra, mi_df, qsel):
    # ROC + PR
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 3.1))
    for name, s in scores.items():
        c, ls = LINE[name]
        fpr, tpr, _ = roc_curve(yte, s)
        auc = roc_auc_score(yte, s)
        ax[0].plot(fpr, tpr, color=c, ls=ls, lw=1.2, label=f"{name} ({auc:.3f})")
        p, r, _ = precision_recall_curve(yte, s)
        ax[1].plot(r, p, color=c, ls=ls, lw=1.2)
    ax[0].plot([0, 1], [0, 1], color="grey", lw=0.6)
    ax[1].axhline(yte.mean(), color="grey", lw=0.6)
    ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="(a) ROC curves")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall curves")
    ax[0].legend(fontsize=5.6, loc="lower right", frameon=False)
    save(fig, "fig2_roc_pr")

    # Calibration
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for name in ["Logistic regression (all features)", "XGBoost (all features)",
                 "QSVM (ZZ fidelity kernel)", "PQK-SVM (projected kernel)", "VQC (data re-uploading)"]:
        c, ls = LINE[name]
        fp, mp = calibration_curve(yte, probs[name], n_bins=8, strategy="quantile")
        ax.plot(mp, fp, marker="o", ms=2.5, color=c, ls=ls, lw=1, label=name)
    lim = max(0.35, max(probs["XGBoost (all features)"].max(), 0.35))
    ax.plot([0, lim], [0, lim], color="grey", lw=0.6)
    ax.set(xlabel="Predicted probability", ylabel="Observed proportion", xlim=(0, 0.45), ylim=(0, 0.45))
    ax.legend(fontsize=5.5, frameon=False)
    save(fig, "fig5_calibration")

    # Decision curve
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.plot(dca["threshold"], dca["treat_all"], color="grey", lw=0.8, label="Treat all")
    ax.plot(dca["threshold"], dca["treat_none"], color="black", lw=0.8, label="Treat none")
    for k in dca:
        if k in LINE:
            c, ls = LINE[k]
            ax.plot(dca["threshold"], dca[k], color=c, ls=ls, lw=1.1, label=k)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", ylim=(-0.02, max(0.05, dca["treat_all"].max() + 0.03)))
    ax.legend(fontsize=5.3, frameon=False)
    save(fig, "fig6_decision_curve")

    # Bandwidth / concentration and depth
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.4))
    bw = pd.DataFrame(bw_rows)
    ax[0].loglog(bw["bandwidth"], bw["offdiag_var"], "o-", color="#C44E52", label="variance")
    a2 = ax[0].twinx()
    a2.semilogx(bw["bandwidth"], bw["offdiag_mean"], "s--", color="grey", ms=3, label="mean")
    a2.set_ylabel("Mean of off-diagonal $k$", color="grey")
    ax[0].set(xlabel="Bandwidth scaling $c$", ylabel="Var of off-diagonal $k$", title="(a) Kernel concentration")
    ax[1].semilogx(bw["bandwidth"], bw["test_AUROC"], "o-", color="#C44E52")
    ax[1].set(xlabel="Bandwidth scaling $c$", ylabel="Test AUROC", title="(b) Bandwidth", ylim=(0.5, 0.7))
    ab = pd.DataFrame(abl)
    ax[2].plot(ab["reps"], ab["test_AUROC"], "s-", color="#4C72B0")
    ax[2].set(xlabel="Feature-map repetitions $L$", ylabel="Test AUROC", title="(c) Circuit depth",
              ylim=(0.6, 0.7), xticks=list(ab["reps"]))
    fig.tight_layout()
    save(fig, "fig3_bandwidth_depth")

    # Noise + learning curve
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7))
    nz = pd.DataFrame(noise)
    for shots, mk in zip(["exact", 8192, 2048, 512, 128], ["o", "s", "^", "D", "v"]):
        d = nz[nz["shots"] == shots]
        ax[0].errorbar(d["lambda"], d["AUROC_mean"], yerr=d["AUROC_sd"], marker=mk, ms=3, lw=1,
                       capsize=2, label=f"shots={shots}")
    ax[0].invert_xaxis()
    ax[0].set(xlabel=r"Depolarising fidelity $\lambda$", ylabel="Test AUROC", title="(a) Noise robustness")
    ax[0].legend(fontsize=6, frameon=False)
    g = lc.groupby("n_train")[["QSVM", "RBF-SVM"]].agg(["mean", "std"]).fillna(0)
    for k, c in [("QSVM", "#C44E52"), ("RBF-SVM", "#64B5CD")]:
        ax[1].errorbar(g.index, g[(k, "mean")], yerr=g[(k, "std")], marker="o", ms=3, color=c, capsize=2, label=k)
    ax[1].set_xscale("log")
    ax[1].set_xticks(list(g.index))
    ax[1].set_xticklabels([str(v) for v in g.index])
    ax[1].minorticks_off()
    ax[1].set(xlabel="Training size", ylabel="Test AUROC", title="(b) Learning curve")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "fig4_noise_learning")

    # Importance
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 3.0))
    q = pim[pim.model == "QSVM"].sort_values("AUROC_drop")
    ax[0].barh(q["feature"], q["AUROC_drop"], xerr=q["sd"], color="#C44E52")
    ax[0].set(xlabel="Mean AUROC drop", title="(a) QSVM permutation importance")
    x = pim[pim.model == "XGBoost"].sort_values("AUROC_drop").tail(12)
    ax[1].barh(x["feature"], x["AUROC_drop"], xerr=x["sd"], color="#8172B2")
    ax[1].set(xlabel="Mean AUROC drop", title="(b) XGBoost permutation importance (top 12)")
    fig.tight_layout()
    save(fig, "fig7_importance")

    # Circuit diagrams (one repetition of the ZZ feature map; one VQC layer)
    @qml.qnode(qml.device("default.qubit", wires=N_QUBITS))
    def fm_draw(x):
        zz_feature_map(x, 1)
        return qml.state()
    fig, _ = qml.draw_mpl(fm_draw, decimals=None, style="black_white")(np.full(N_QUBITS, 0.5))
    save(fig, "figS2_zz_feature_map_circuit")

    @qml.qnode(qml.device("default.qubit", wires=N_QUBITS))
    def vqc_draw(x, w):
        for i in range(N_QUBITS):
            qml.RY(x[i], wires=i)
        qml.StronglyEntanglingLayers(w, wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
    w0 = np.zeros(qml.StronglyEntanglingLayers.shape(n_layers=1, n_wires=N_QUBITS))
    fig, _ = qml.draw_mpl(vqc_draw, decimals=None, style="black_white", level="device")(np.full(N_QUBITS, 0.5), w0)
    save(fig, "figS3_vqc_layer_circuit")

    # VQC loss
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(np.arange(1, len(extra["vqc_loss"]) + 1), extra["vqc_loss"], color="#CCB974", marker="o", ms=2)
    ax.set(xlabel="Epoch", ylabel="Weighted BCE loss")
    save(fig, "figS1_vqc_loss")


if __name__ == "__main__":
    main()
