# Draws Fig. 1 (study framework) of the manuscript. Run after constipation_quantum_ai.py.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.size": 7})
fig, ax = plt.subplots(figsize=(7.16, 2.75))
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")


def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec="#333333", lw=0.7))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=6.4, weight="bold")
    ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=5.3, linespacing=1.4)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 lw=0.8, color="#333333"))


box(0.5, 13, 19, 25, "NHANES 2005-2010",
    "Bowel health questionnaire\nDemographics, body size\n24-h dietary recall\nPHQ-9, comorbidities\n\n"
    "n = 14,187 adults\n1,440 constipated (10.2%)", "#EAF0F8")
box(23.5, 13, 19, 25, "Pre-processing",
    "Stratified 75/25 split\nMedian imputation\n24 predictors\nMutual-information rank\n"
    "Top 8 -> quantile -> [0, pi]\nBandwidth scaling c", "#F4F4F4")
box(46.5, 22, 22, 16, "Quantum models",
    "8 qubits, same 8 inputs\nQSVM: ZZ fidelity kernel\nPQK-SVM: projected kernel\nVQC: data re-uploading\n(statevector simulation)", "#FBEAEA")
box(46.5, 2, 22, 16, "Classical models",
    "LR, RF, XGBoost (24 features)\nMatched LR, XGBoost, RBF-SVM\n(same 8 inputs, n = 3,000)", "#EAF0F8")
box(72.5, 13, 27, 25, "Evaluation (held-out test)",
    "AUROC/AUPRC + bootstrap CI\nDeLong tests, calibration\nDecision-curve analysis\n"
    "Bandwidth, depth, shot noise,\ndepolarising noise,\nlearning curve,\npermutation importance", "#EEF6EC")
arrow(20.3, 25.5, 23.0, 25.5)
arrow(43.3, 28.5, 46.0, 30.0)
arrow(43.3, 22.5, 46.0, 10.0)
arrow(69.3, 30.0, 72.0, 28.0)
arrow(69.3, 10.0, 72.0, 18.0)

out = os.path.join(os.environ.get("OUT_DIR", os.getcwd()), "figures")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig1_framework.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(out, "fig1_framework.pdf"), bbox_inches="tight")
print("saved fig1_framework")


