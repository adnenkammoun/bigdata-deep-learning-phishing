from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("data/raw")

files = list(DATA_DIR.glob("*.parquet"))

if not files:
    print("Aucun fichier Parquet trouvé.")

for path in files:

    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata

    print("\n" + "=" * 60)
    print("Fichier :", path.name)
    print("=" * 60)

    print("Taille (Mo) :", round(path.stat().st_size / 1e6, 2))
    print("Nombre de lignes :", metadata.num_rows)
    print("Nombre de colonnes :", metadata.num_columns)
    print("Nombre de Row Groups :", metadata.num_row_groups)

    print("\nColonnes et types :")

    for field in parquet.schema_arrow:
        print(f"- {field.name} : {field.type}")