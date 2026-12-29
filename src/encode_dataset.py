import re
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

DATA_DIR = Path("data/processed")

MAX_URL_LEN = 200
MAX_TEXT_LEN = 256
MAX_VOCAB_SIZE = 12000

PAD = 0
UNK = 1


# 1. Tokenisation des URL
def tokenize_url(url):
    return list(url)


# 2. Tokenisation du texte
def tokenize_text(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


# 3. Construction du vocabulaire
def build_vocab(sequences, tokenizer, max_size=None):

    counter = Counter()

    for sequence in sequences:
        counter.update(tokenizer(sequence))

    vocab = {
        "<PAD>": PAD,
        "<UNK>": UNK
    }

    limit = None if max_size is None else max_size - 2

    for token, count in counter.most_common(limit):
        if token not in vocab:
            vocab[token] = len(vocab)

    return vocab


# 4. Encoding + Padding + Truncation
def encode(sequence, tokenizer, vocab, max_length):

    tokens = tokenizer(sequence)[:max_length]

    ids = [vocab.get(token, UNK) for token in tokens]

    length = max(1, len(ids))

    ids += [PAD] * (max_length - len(ids))

    return ids, length


# 5. Lecture des données d'entraînement
train = pd.read_parquet(DATA_DIR / "train.parquet")

# Vocabulaire construit uniquement sur Train
url_vocab = build_vocab(
    train["url"],
    tokenize_url
)

text_vocab = build_vocab(
    train["text"],
    tokenize_text,
    MAX_VOCAB_SIZE
)

print("Taille vocabulaire URL :", len(url_vocab))
print("Taille vocabulaire texte :", len(text_vocab))


# 6. Sauvegarde des vocabulaires
with open(
    DATA_DIR / "url_vocab.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(url_vocab, f, ensure_ascii=False)

with open(
    DATA_DIR / "text_vocab.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(text_vocab, f, ensure_ascii=False)


# 7. Encodage des trois ensembles
for split in ["train", "val", "test"]:

    df = pd.read_parquet(
        DATA_DIR / f"{split}.parquet"
    )

    urls = []
    texts = []
    text_lengths = []

    for url in df["url"]:

        ids, _ = encode(
            url,
            tokenize_url,
            url_vocab,
            MAX_URL_LEN
        )

        urls.append(ids)

    for text in df["text"]:

        ids, length = encode(
            text,
            tokenize_text,
            text_vocab,
            MAX_TEXT_LEN
        )

        texts.append(ids)
        text_lengths.append(length)

    X_url = np.array(urls, dtype=np.int64)
    X_text = np.array(texts, dtype=np.int64)

    lengths = np.array(text_lengths, dtype=np.int64)
    y = df["label"].to_numpy(dtype=np.float32)

    # Sauvegarde des données numériques
    np.savez_compressed(
        DATA_DIR / f"{split}_encoded.npz",
        urls=X_url,
        texts=X_text,
        text_lengths=lengths,
        labels=y
    )

    print(f"\n=== {split.upper()} ===")
    print("URL :", X_url.shape)
    print("Textes :", X_text.shape)
    print("Labels :", y.shape)

print("\nEncodage terminé avec succès.")