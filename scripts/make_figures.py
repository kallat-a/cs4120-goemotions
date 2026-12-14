# makes the two figures in the report (saved to results/figures/)
# the numbers are copied from the notebook outputs and from scripts/tfidf_learning_curve.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

figures_dir = Path("results/figures")
figures_dir.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["font.size"] = 8
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#c2c2c2"
plt.rcParams["pdf.fonttype"] = 42

# same color for each model in both figures
colors = {"TF-IDF + LR": "#257de0", "BiLSTM": "#f47230", "DistilBERT": "#00b894"}

emotions = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"
]

# number of test examples for each emotion (same order as emotions)
test_counts = [504, 264, 198, 320, 351, 135, 153, 284, 83, 151, 267, 123, 37, 103, 78, 352, 6, 161,
               238, 23, 186, 16, 145, 11, 56, 156, 141, 1787]

# test F1 for each emotion, from the per-emotion results cell in each notebook
f1_scores = {
    "TF-IDF + LR": [0.623, 0.799, 0.421, 0.317, 0.294, 0.268, 0.353, 0.404, 0.439, 0.228, 0.316, 0.467,
                    0.301, 0.315, 0.636, 0.887, 0.462, 0.537, 0.753, 0.267, 0.511, 0.462, 0.285, 0.182,
                    0.639, 0.478, 0.426, 0.646],
    "BiLSTM": [0.6189, 0.7909, 0.4433, 0.2376, 0.2957, 0.2653, 0.3326, 0.5641, 0.4474, 0.1561, 0.2520,
               0.4444, 0.1818, 0.3149, 0.6203, 0.8997, 0.1739, 0.5474, 0.7932, 0.2034, 0.5753, 0.4800,
               0.1658, 0.2424, 0.6621, 0.4712, 0.4533, 0.6274],
    "DistilBERT": [0.678748, 0.820000, 0.493042, 0.373464, 0.387615, 0.395210, 0.383673, 0.561315,
                   0.503145, 0.322981, 0.400538, 0.505660, 0.464286, 0.384906, 0.625000, 0.896175,
                   0.000000, 0.591837, 0.807547, 0.270270, 0.532338, 0.454545, 0.238462, 0.000000,
                   0.675862, 0.506460, 0.522013, 0.688022],
}

# dev macro-F1 when training on 10%, 25%, 50% and 100% of the training data
percents = [10, 25, 50, 100]
learning_curves = {
    "TF-IDF + LR": [0.3519, 0.4038, 0.4334, 0.4648],
    "BiLSTM": [0.2039, 0.3036, 0.3776, 0.4390],
}

# figure 1: test F1 per emotion for all three models, sorted by DistilBERT's score
pairs = []
for i in range(len(emotions)):
    pairs.append((f1_scores["DistilBERT"][i], i))
pairs.sort()
order = []
for score, i in pairs:
    order.append(i)
tick_labels = []
for i in order:
    tick_labels.append(emotions[i] + " (" + str(test_counts[i]) + ")")

tfidf_heights = []
bilstm_heights = []
distilbert_heights = []
for i in order:
    tfidf_heights.append(f1_scores["TF-IDF + LR"][i])
    bilstm_heights.append(f1_scores["BiLSTM"][i])
    distilbert_heights.append(f1_scores["DistilBERT"][i])

figure, axis = plt.subplots(figsize=(6.5, 2.0))
bar_width = 0.8 / 3
positions = np.arange(len(order))
axis.bar(positions - bar_width, tfidf_heights, width=bar_width * 0.9, color=colors["TF-IDF + LR"], label="TF-IDF + LR")
axis.bar(positions, bilstm_heights, width=bar_width * 0.9, color=colors["BiLSTM"], label="BiLSTM")
axis.bar(positions + bar_width, distilbert_heights, width=bar_width * 0.9, color=colors["DistilBERT"], label="DistilBERT")
axis.set_xticks(range(len(order)))
axis.set_xticklabels(tick_labels, rotation=60, ha="right", fontsize=6.5)
axis.set_ylabel("Test F1")
axis.set_ylim(0, 1)
axis.set_xlim(-0.6, len(order) - 0.4)
axis.grid(axis="y", color="#e7e7e7", linewidth=0.6)
axis.set_axisbelow(True)
axis.legend(frameon=False, ncol=3, loc="upper left", fontsize=7)
figure.tight_layout()
figure.savefig(figures_dir / "per_emotion_f1.pdf")

# figure 2: learning curves
figure, axis = plt.subplots(figsize=(3.1, 1.4))
for model_name in learning_curves:
    axis.plot(percents, learning_curves[model_name], color=colors[model_name], linewidth=1.5,
              marker="o", markersize=3.5, label=model_name)
axis.set_xscale("log")
axis.set_xticks(percents)
axis.set_xticklabels(["10%", "25%", "50%", "100%"])
axis.minorticks_off()
axis.set_xlim(8, 125)
axis.set_ylim(0, 0.55)
axis.set_xlabel("Share of training data (log scale)")
axis.set_ylabel("Dev macro-F1")
axis.grid(axis="y", color="#e7e7e7", linewidth=0.6)
axis.set_axisbelow(True)
axis.legend(frameon=False, loc="lower right", fontsize=7)
figure.tight_layout()
figure.savefig(figures_dir / "learning_curve.pdf")
print("saved figures to", figures_dir)
