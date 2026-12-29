import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

columns = [
    "Class",
    "URL",
    "FLD",
    "SSL",
    "translated_tf_text",
    "trafilatura_text",
    "translated_bs_text",
    "BeautifulSoup_text",
    "html2text_text"
]

# 1. Chargement des colonnes utiles
legit = pd.read_parquet(
    DATA_DIR / "Phish360_legit.parquet",
    columns=columns
)

phish = pd.read_parquet(
    DATA_DIR / "Phish360_phish.parquet",
    columns=columns
)

# 2. Vérification des classes originales
print("\n=== LABELS ORIGINAUX ===")

print("Fichier Legit :")
print(legit["Class"].value_counts(dropna=False))

print("\nFichier Phish :")
print(phish["Class"].value_counts(dropna=False))

# 3. Fusion des deux fichiers
df = pd.concat([legit, phish], ignore_index=True)

print("\n=== DIMENSIONS ===")
print(df.shape)

# 4. Distribution des classes
print("\n=== DISTRIBUTION DES CLASSES ===")
print(df["Class"].value_counts(dropna=False))

# 5. Valeurs manquantes
print("\n=== VALEURS MANQUANTES ===")
print(df.isnull().sum())

# 6. Doublons
print("\n=== DOUBLONS ===")
print("Lignes dupliquées :", df.duplicated().sum())
print("URL dupliquées :", df["URL"].duplicated().sum())

# 7. Longueur des URL
df["url_length"] = df["URL"].fillna("").str.len()

print("\n=== LONGUEUR DES URL ===")
print(df["url_length"].describe())

# 8. Qualité des colonnes textuelles
print("\n=== QUALITÉ DES TEXTES ===")

text_columns = [
    "translated_tf_text",
    "trafilatura_text",
    "translated_bs_text",
    "BeautifulSoup_text",
    "html2text_text"
]

for col in text_columns:
    texts = df[col].fillna("").str.strip()

    print(f"\nColonne : {col}")
    print("Textes vides :", (texts == "").sum())
    print("Longueur moyenne :", round(texts.str.len().mean(), 2))

print("\n=== EDA TERMINÉE ===")
