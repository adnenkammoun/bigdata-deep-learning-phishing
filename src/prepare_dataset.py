from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Chargement des colonnes utiles
columns = [
    "Class",
    "URL",
    "FLD",
    "SSL",
    "translated_tf_text"
]

legit = pd.read_parquet(
    RAW_DIR / "Phish360_legit.parquet",
    columns=columns
)

phish = pd.read_parquet(
    RAW_DIR / "Phish360_phish.parquet",
    columns=columns
)

# 2. Fusion
df = pd.concat([legit, phish], ignore_index=True)

print("Nombre initial :", len(df))

# 3. Renommage
df = df.rename(columns={
    "URL": "url",
    "FLD": "domain",
    "SSL": "ssl",
    "translated_tf_text": "text"
})

# 4. Encodage des labels
df["label"] = df["Class"].map({
    "legit": 0,
    "phish": 1
})

# 5. Suppression des valeurs manquantes
df = df.dropna(
    subset=["url", "domain", "text", "label"]
).copy()

# Nettoyage des chaînes
df["url"] = df["url"].str.strip()
df["text"] = df["text"].str.strip()
df["domain"] = df["domain"].str.strip().str.lower()

# Suppression des chaînes vides
df = df[
    (df["url"] != "") &
    (df["text"] != "") &
    (df["domain"] != "")
].copy()

print("Après nettoyage :", len(df))

# 6. Suppression des URL contradictoires
conflicts = df.groupby("url")["label"].nunique()
conflicting_urls = conflicts[conflicts > 1].index

df = df[~df["url"].isin(conflicting_urls)]

print("URL contradictoires :", len(conflicting_urls))

# 7. Suppression des URL dupliquées
df = df.drop_duplicates(subset=["url"])

# Exclusion des textes identiques aux labels contradictoires
text_conflicts = df.groupby("text")["label"].nunique()
df = df[
    ~df["text"].isin(text_conflicts[text_conflicts > 1].index)
]

# Suppression des textes exactement identiques
df = df.drop_duplicates(subset=["text"])

print("Après dédoublonnage :", len(df))

# 8. Sélection finale
df["label"] = df["label"].astype(int)
df["ssl"] = df["ssl"].astype(int)

df = df[
    ["url", "text", "domain", "ssl", "label"]
].reset_index(drop=True)

# 9. Train : environ 70 %
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, temp_idx = next(
    splitter.split(df, groups=df["domain"])
)

train = df.iloc[train_idx].copy()
temp = df.iloc[temp_idx].copy()

# 10. Validation et Test : environ 15 % chacun
splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    splitter2.split(temp, groups=temp["domain"])
)

val = temp.iloc[val_idx].copy()
test = temp.iloc[test_idx].copy()

# 11. Vérification des domaines
assert set(train["domain"]).isdisjoint(val["domain"])
assert set(train["domain"]).isdisjoint(test["domain"])
assert set(val["domain"]).isdisjoint(test["domain"])

print("\nAucun domaine partagé entre les ensembles.")

# 12. Vérification des classes
for name, data in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    assert data["label"].nunique() == 2, (
        f"Une classe manque dans {name}"
    )

# 13. Sauvegarde des fichiers
for name, data in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    data.to_parquet(
        OUTPUT_DIR / f"{name}.parquet",
        index=False
    )

    print(f"\n=== {name.upper()} ===")
    print("Dimensions :", data.shape)
    print("Distribution :")
    print(data["label"].value_counts())

print("\nPreprocessing terminé avec succès.")