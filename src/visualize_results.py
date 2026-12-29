import ast
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS = Path("results")

df = pd.read_csv(
    RESULTS / "model_comparison.csv"
)

history = pd.read_csv(
    RESULTS / "training_history.csv"
)

sns.set_theme(style="whitegrid")

# 1. Comparaison des modèles
metrics = ["accuracy", "precision", "recall", "f1"]

ax = (df.set_index("model")[metrics] * 100).plot(
    kind="bar",
    figsize=(10, 6),
    color=["#2563eb", "#9333ea", "#eab308", "#16a34a"]
)

plt.title("Comparaison des modèles Deep Learning")
plt.ylabel("Performance (%)")
plt.xlabel("Modèle")
plt.ylim(0, 105)
plt.xticks(rotation=0)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=8)

plt.tight_layout()
plt.savefig(
    RESULTS / "model_comparison.png",
    dpi=200
)
plt.close()


# 2. Courbes d'apprentissage
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for model, group in history.groupby("model"):

    axes[0].plot(
        group["epoch"],
        group["train_loss"],
        marker="o",
        label=model
    )

    axes[1].plot(
        group["epoch"],
        group["val_f1"],
        marker="o",
        label=model
    )

axes[0].set_title("Training Loss")
axes[1].set_title("Validation F1-score")

for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend()

plt.tight_layout()
plt.savefig(
    RESULTS / "training_curves.png",
    dpi=200
)
plt.close()


# 3. Matrices de confusion
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for i, row in df.iterrows():

    matrix = ast.literal_eval(
        row["confusion_matrix"]
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legit", "Phish"],
        yticklabels=["Legit", "Phish"],
        ax=axes[i]
    )

    axes[i].set_title(row["model"].upper())
    axes[i].set_xlabel("Prédit")
    axes[i].set_ylabel("Réel")

plt.tight_layout()
plt.savefig(
    RESULTS / "confusion_matrices.png",
    dpi=200
)
plt.close()

print("Graphiques generes avec succes.")