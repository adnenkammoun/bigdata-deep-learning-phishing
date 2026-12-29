import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from models import PhishingModel

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 0.001

torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device :", device)


# 1. Chargement des vocabulaires
with open(DATA_DIR / "url_vocab.json",
          encoding="utf-8") as f:
    url_vocab = json.load(f)

with open(DATA_DIR / "text_vocab.json",
          encoding="utf-8") as f:
    text_vocab = json.load(f)


# 2. Création des DataLoaders
def create_loader(split, shuffle=False):

    with np.load(
        DATA_DIR / f"{split}_encoded.npz",
        allow_pickle=False
    ) as data:

        dataset = TensorDataset(
            torch.tensor(data["urls"]),
            torch.tensor(data["texts"]),
            torch.tensor(data["text_lengths"]),
            torch.tensor(data["labels"])
        )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


train_loader = create_loader("train", True)
val_loader = create_loader("val")
test_loader = create_loader("test")


# 3. Fonction d'évaluation
def evaluate(model, loader):

    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():

        for urls, texts, lengths, labels in loader:

            urls = urls.to(device)
            texts = texts.to(device)
            lengths = lengths.to(device)

            logits = model(urls, texts, lengths)

            probs = torch.sigmoid(logits)

            preds = (probs >= 0.5).long()

            predictions.extend(
                preds.cpu().numpy()
            )

            targets.extend(
                labels.numpy()
            )

    return {
        "accuracy": accuracy_score(targets, predictions),
        "precision": precision_score(
            targets, predictions, zero_division=0
        ),
        "recall": recall_score(
            targets, predictions, zero_division=0
        ),
        "f1": f1_score(
            targets, predictions, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=[0, 1]
        ).tolist()
    }


# 4. Entraînement
results = []
history = []

for mode in ["url", "text", "fusion"]:

    print("\n" + "=" * 50)
    print("MODELE :", mode.upper())
    print("=" * 50)

    model = PhishingModel(
        len(url_vocab),
        len(text_vocab),
        mode
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_f1 = -1
    best_state = None

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        sample_count = 0

        for urls, texts, lengths, labels in train_loader:

            urls = urls.to(device)
            texts = texts.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits = model(urls, texts, lengths)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            sample_count += labels.size(0)

        avg_loss = total_loss / sample_count

        val_metrics = evaluate(model, val_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {avg_loss:.4f} "
            f"| Val F1: {val_metrics['f1']:.4f}"
        )

        history.append({
            "model": mode,
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "val_f1": val_metrics["f1"]
        })

        # Conservation du meilleur modèle
        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

    model.load_state_dict(best_state)

    torch.save(
        best_state,
        MODEL_DIR / f"{mode}_model.pt"
    )

    # Evaluation finale
    metrics = evaluate(model, test_loader)

    print("\nRESULTATS TEST :")

    for key, value in metrics.items():
        print(key, ":", value)

    results.append({
        "model": mode,
        **metrics
    })

    pd.DataFrame(results).to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    pd.DataFrame(history).to_csv(
        RESULT_DIR / "training_history.csv",
        index=False
    )

    del model, optimizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\nEntrainement termine.")
print(pd.DataFrame(results))